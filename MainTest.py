import os
import time
import numpy as np
import mujoco
import mujoco.viewer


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
        self.m = 1.325  # Total drone mass in kg
        self.g = np.array([0, 0, -9.81])

        # Controller gains tuned for hover stabilization
        self.k_pos, self.k_vel = 12.0, 4.0
        self.k_rot, self.k_omega = 30.0, 6.0
        self.base_I = np.diag([0.06, 0.04, 0.02])

    def tracking_waypoint(self, pos_des, heading_des):
        pos = self.se.base_pos
        vel = self.se.base_vel_lin_global
        R = self.se.R
        omega = self.se.base_vel_ang_local

        # Position tracking error -> Desired thrust vector
        acc_cmd = self.k_pos * (pos_des - pos) - self.k_vel * vel
        T_cmd = self.m * acc_cmd - self.m * self.g
        T_body = R.T @ T_cmd
        f = T_body[2]  # Total thrust force along body Z-axis

        # Orientation frame construction
        zd = T_cmd / (np.linalg.norm(T_cmd) + 1e-6)
        heading_des = np.array(heading_des)
        if np.linalg.norm(np.cross(zd, heading_des)) < 1e-3:
            heading_des = np.array([1.0, 0.0, 0.0])
        heading_des /= np.linalg.norm(heading_des)
        yd = np.cross(zd, heading_des)
        yd /= np.linalg.norm(yd) + 1e-6
        xd = np.cross(yd, zd)
        Rd = np.column_stack([xd, yd, zd])

        # Angular rate control error
        err_rot = 0.5 * vee(R.T @ Rd - Rd.T @ R)
        err_omega = -omega
        M = (
            self.k_rot * err_rot
            + self.k_omega * err_omega
            + hat(omega) @ self.base_I @ omega
        )
        return f, M


# ----------------------------------------------------------------------
# Drone Runner (1 Meter Autonomous Takeoff)
# ----------------------------------------------------------------------
class DroneTest:
    def __init__(self, xml_path=None):
        # Bulletproof path detection: relative to where this script file lives
        if xml_path is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            xml_path = os.path.join(script_dir, "skydio_x2", "scene_x2.xml")
            
            # Fallback if XML is in the root directory rather than 'skydio_x2'
            if not os.path.exists(xml_path):
                xml_path = os.path.join(script_dir, "scene_x2.xml")

        print(f"Loading MuJoCo scene from: {xml_path}")
        self.m = mujoco.MjModel.from_xml_path(xml_path)
        self.d = mujoco.MjData(self.m)
        self.est = StateEstimator(self.m, self.d)
        self.se3 = SE3Controller(self.est)

    def cal_motor_cmd(self, T, tx, ty, tz):
        # Allocation matrix mapping total thrust & moments to individual motor forces
        dx, dy, k = 0.14, 0.18, 0.1
        g = 4.0
        f1 = (T - tx / dx + ty / dy + tz / k) / g
        f2 = (T - tx / dx - ty / dy - tz / k) / g
        f3 = (T + tx / dx + ty / dy - tz / k) / g
        f4 = (T + tx / dx - ty / dy + tz / k) / g
        return np.clip([f1, f2, f3, f4], 0, None)

    def run(self):
        # Step 1 Target: 0m X, 0m Y, 1.0m altitude
        target_pos = np.array([0.0, 0.0, 1.0])
        target_heading = np.array([1.0, 0.0, 0.0])

        with mujoco.viewer.launch_passive(self.m, self.d) as vw:
            vw.opt.frame = mujoco.mjtFrame.mjFRAME_BODY
            vw.opt.flags[mujoco.mjtVisFlag.mjVIS_ACTUATOR] = True

            while vw.is_running():
                # Compute thrust & moment commands from SE(3) controller
                f, M = self.se3.tracking_waypoint(target_pos, target_heading)

                # Convert thrust & moment commands to 4 motor PWM values
                motors = self.cal_motor_cmd(f, *M)
                self.d.ctrl[:4] = motors

                # Step physics simulation forward
                mujoco.mj_step(self.m, self.d)
                vw.sync()

                time.sleep(self.m.opt.timestep)


# ----------------------------------------------------------------------
# Entry Point
# ----------------------------------------------------------------------
if __name__ == "__main__":
    drone = DroneTest()
    drone.run()