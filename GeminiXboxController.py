import os
import time
import numpy as np
import mujoco
import mujoco.viewer
import pygame


# ----------------------------------------------------------------------
# Math utilities for SE(3) controller
# ----------------------------------------------------------------------
def hat(omega):
    return np.array(
        [[0, -omega[2], omega[1]], [omega[2], 0, -omega[0]], [-omega[1], omega[0], 0]]
    )


def vee(omega_hat):
    return np.array([omega_hat[2, 1], omega_hat[0, 2], omega_hat[1, 0]])


def quat2mat(q):
    """Converts MuJoCo quaternion [w, x, y, z] into a 3x3 rotation matrix."""
    res = np.zeros(9)
    mujoco.mju_quat2Mat(res, q)
    return res.reshape(3, 3)


# ----------------------------------------------------------------------
# State Estimator
# ----------------------------------------------------------------------
class StateEstimator:
    def __init__(self, m, d, base_name="x2"):
        self.m = m
        self.d = d
        self.base_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, base_name)
        if self.base_id == -1:
            raise ValueError(f"No body named '{base_name}' in model.")

    @property
    def base_pos(self):
        return self.d.qpos[:3].copy()

    @property
    def base_quat(self):
        return self.d.qpos[3:7].copy()

    @property
    def R(self):
        return quat2mat(self.base_quat)

    @property
    def base_vel_lin_global(self):
        return self.d.qvel[:3].copy()

    @property
    def base_vel_ang_local(self):
        return self.d.qvel[3:6].copy()


# ----------------------------------------------------------------------
# Geometric SE(3) Tracking Controller
# ----------------------------------------------------------------------
class SE3Controller:
    def __init__(self, state_estimator):
        self.se = state_estimator
        self.m = 1.325  # Total mass in kg (0.325 base + 4 * 0.25 rotors)
        self.g = np.array([0, 0, -9.81])

        # Gains tuned for human controller reactivity
        self.k_pos, self.k_vel = 12.0, 4.5
        self.k_rot, self.k_omega = 25.0, 5.0
        self.base_I = np.diag([0.04, 0.04, 0.02])

    def tracking_waypoint(self, pos_des, vel_des, heading_des):
        pos = self.se.base_pos
        vel = self.se.base_vel_lin_global
        R = self.se.R
        omega = self.se.base_vel_ang_local

        acc_cmd = self.k_pos * (pos_des - pos) + self.k_vel * (vel_des - vel)
        T_cmd = self.m * acc_cmd - self.m * self.g

        # Total force along current body Z-axis
        f = np.dot(T_cmd, R[:, 2])

        zd = T_cmd / (np.linalg.norm(T_cmd) + 1e-6)
        heading_des = np.array(heading_des)
        if np.linalg.norm(np.cross(zd, heading_des)) < 1e-3:
            heading_des = np.array([1.0, 0.0, 0.0])
        heading_des /= np.linalg.norm(heading_des)
        yd = np.cross(zd, heading_des)
        yd /= np.linalg.norm(yd) + 1e-6
        xd = np.cross(yd, zd)
        Rd = np.column_stack([xd, yd, zd])

        err_rot = 0.5 * vee(Rd.T @ R - R.T @ Rd)
        err_omega = -omega
        M = (
            self.k_rot * err_rot
            + self.k_omega * err_omega
            + hat(omega) @ self.base_I @ omega
        )
        return f, M


# ----------------------------------------------------------------------
# Drone Class with Xbox Controller Input
# ----------------------------------------------------------------------
class XboxDrone:
    def __init__(self, xml_path=None):
        if xml_path is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            xml_path = os.path.join(script_dir, "skydio_x2", "scene_x2.xml")
            if not os.path.exists(xml_path):
                xml_path = os.path.join(script_dir, "scene_x2.xml")

        print(f"Loading MuJoCo scene from: {xml_path}")
        self.m = mujoco.MjModel.from_xml_path(xml_path)
        self.d = mujoco.MjData(self.m)
        self.est = StateEstimator(self.m, self.d)
        self.se3 = SE3Controller(self.est)

        # Analytical Quad-X allocation matrix derived directly from XML geometry:
        # Thrust1 (-0.14, -0.18), Thrust2 (0.14, -0.18), Thrust3 (-0.14, 0.18), Thrust4 (0.14, 0.18)
        # Torque gear constant = 0.02
        dx, dy, c_tau = 0.14, 0.18, 0.02
        A = np.array([
            [1.0,    1.0,    1.0,    1.0],      # Total Thrust
            [dy,     dy,    -dy,    -dy],       # Roll Moment (tx)
            [-dx,    dx,    -dx,     dx],       # Pitch Moment (ty)
            [c_tau, -c_tau, -c_tau,  c_tau]     # Yaw Moment (tz)
        ])
        self.inv_A = np.linalg.inv(A)

        # Initialize Pygame Joystick
        pygame.init()
        pygame.joystick.init()
        if pygame.joystick.get_count() < 1:
            raise RuntimeError(
                "No controller detected! Connect your Xbox controller via USB or Bluetooth."
            )

        self.joy = pygame.joystick.Joystick(0)
        self.joy.init()
        print(f"Connected Controller: {self.joy.get_name()}")

        # Dynamic axis mapping for cross-platform Pygame 2 support
        num_axes = self.joy.get_numaxes()
        if num_axes >= 6:
            self.AXIS_LS_X = 0
            self.AXIS_LS_Y = 1
            self.AXIS_RS_X = 2 if num_axes == 6 else 3
            self.AXIS_RS_Y = 3 if num_axes == 6 else 4
        else:
            self.AXIS_LS_X = 0
            self.AXIS_LS_Y = 1
            self.AXIS_RS_X = 2
            self.AXIS_RS_Y = 3

    def cal_motor_cmd(self, T, tx, ty, tz):
        cmd = np.array([T, tx, ty, tz])
        motors = self.inv_A @ cmd
        return np.clip(motors, 0.0, 13.0)  # Constrained by XML motor ctrlrange="0 13"

    def smooth_stick(self, val, threshold=0.10):
        """Expo-curve stick response for fine precision control."""
        if abs(val) < threshold:
            return 0.0
        sign = np.sign(val)
        scaled = (abs(val) - threshold) / (1.0 - threshold)
        return sign * (scaled ** 2)

    def run(self):
        target_pos = self.est.base_pos.copy()
        target_pos[2] = 1.0  # Takeoff height (1 meter)
        current_yaw = 0.0

        max_speed_xy = 2.5   # m/s
        max_speed_z = 1.5    # m/s
        max_yaw_rate = 1.5   # rad/s

        with mujoco.viewer.launch_passive(self.m, self.d) as vw:
            vw.opt.frame = mujoco.mjtFrame.mjFRAME_BODY

            while vw.is_running():
                dt = self.m.opt.timestep
                pygame.event.pump()

                # Mode 2 RC Pilot Mapping:
                # Left Stick: Y = Throttle (Height), X = Yaw Rate (Turn)
                # Right Stick: Y = Pitch (Fwd/Back), X = Roll (Left/Right)
                throttle_cmd = self.smooth_stick(-self.joy.get_axis(self.AXIS_LS_Y))
                yaw_cmd      = self.smooth_stick(self.joy.get_axis(self.AXIS_LS_X))
                pitch_cmd    = self.smooth_stick(-self.joy.get_axis(self.AXIS_RS_Y))
                roll_cmd     = self.smooth_stick(self.joy.get_axis(self.AXIS_RS_X))

                # 1. Update Heading Angle
                current_yaw += yaw_cmd * max_yaw_rate * dt
                heading_des = np.array([np.cos(current_yaw), np.sin(current_yaw), 0.0])

                # 2. Compute Direction Vectors relative to heading
                fwd_vec = np.array([np.cos(current_yaw), np.sin(current_yaw), 0.0])
                right_vec = np.array([np.sin(current_yaw), -np.cos(current_yaw), 0.0])

                # 3. Calculate Target World Velocities
                vel_cmd_world = (
                    (pitch_cmd * max_speed_xy) * fwd_vec
                    + (roll_cmd * max_speed_xy) * right_vec
                    + np.array([0.0, 0.0, throttle_cmd * max_speed_z])
                )

                # 4. Advance Target Waypoint
                if np.linalg.norm(vel_cmd_world) > 1e-3:
                    target_pos += vel_cmd_world * dt
                else:
                    # Settle waypoint toward actual position when hands off sticks
                    target_pos[:2] = 0.95 * target_pos[:2] + 0.05 * self.est.base_pos[:2]

                target_pos[2] = max(0.15, target_pos[2])  # Floor limit

                # 5. Compute SE(3) Control Commands
                f, M = self.se3.tracking_waypoint(
                    pos_des=target_pos,
                    vel_des=vel_cmd_world,
                    heading_des=heading_des,
                )

                # 6. Actuate Motors
                motors = self.cal_motor_cmd(f, *M)
                self.d.ctrl[:4] = motors

                mujoco.mj_step(self.m, self.d)
                vw.sync()

                time.sleep(dt)


if __name__ == "__main__":
    drone = XboxDrone()
    drone.run()