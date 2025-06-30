import time
import numpy as np
import mujoco
import mujoco.viewer
from simple_pid import PID
import transformations as tf
import pygame


# ----------------------------------------------------------------------
# Utility functions for SE(3) controller
# ----------------------------------------------------------------------
def hat(omega):
    return np.array(
        [[0, -omega[2], omega[1]], [omega[2], 0, -omega[0]], [-omega[1], omega[0], 0]]
    )


def vee(omega_hat):
    return np.array([omega_hat[2, 1], omega_hat[0, 2], omega_hat[1, 0]])


# ----------------------------------------------------------------------
# State estimation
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
        return tf.quaternion_matrix(self.base_quat)[:3, :3]

    @property
    def base_vel_lin_global(self):
        return self.d.qvel[:3].copy()

    @property
    def base_vel_ang_local(self):
        return self.d.qvel[3:6].copy()


# ----------------------------------------------------------------------
# SE(3) controller
# ----------------------------------------------------------------------
class SE3Controller:
    def __init__(self, state_estimator, user_cmd=None):
        self.se = state_estimator
        self.user_cmd = user_cmd
        self.m = 1.325
        self.g = np.array([0, 0, -9.81])
        self.k_pos, self.k_vel = 10.0, 2.0
        self.k_rot, self.k_omega = 30.0, 6.0
        self.base_I = np.diag([0.06, 0.04, 0.02])

    def tracking_waypoint(
        self,
        pos_des,
        heading_des,
        vel_des=None,
        acc_des=None,
        omega_des_local=None,
        omega_dot_des_local=None,
    ):
        vel_des = np.zeros(3) if vel_des is None else vel_des
        acc_des = np.zeros(3) if acc_des is None else acc_des
        omega_des_local = np.zeros(3) if omega_des_local is None else omega_des_local
        omega_dot_des_local = (
            np.zeros(3) if omega_dot_des_local is None else omega_dot_des_local
        )

        pos = self.se.base_pos
        vel = self.se.base_vel_lin_global
        R = self.se.R
        omega = self.se.base_vel_ang_local

        acc_cmd = self.k_pos * (pos_des - pos) + self.k_vel * (vel_des - vel) + acc_des
        T_cmd = self.m * acc_cmd - self.m * self.g
        T_body = R.T @ T_cmd
        f = T_body[2]

        zd = T_cmd / (np.linalg.norm(T_cmd) + 1e-6)
        heading_des = np.array(heading_des)
        if np.linalg.norm(np.cross(zd, heading_des)) < 1e-3:
            heading_des = np.array([1.0, 0.0, 0.0])
        heading_des /= np.linalg.norm(heading_des)
        yd = np.cross(zd, heading_des)
        yd /= np.linalg.norm(yd) + 1e-6
        xd = np.cross(yd, zd)
        Rd = np.column_stack([xd, yd, zd])

        err_rot = 0.5 * vee(R.T @ Rd - Rd.T @ R)
        err_omega = omega_des_local - omega
        M = (
            self.k_rot * err_rot
            + self.k_omega * err_omega
            + hat(omega) @ self.base_I @ omega
        )
        return f, M


# ----------------------------------------------------------------------
# Drone class with joystick control
# ----------------------------------------------------------------------
class Drone:
    def __init__(self, xml_path="skydio_x2/scene_x2.xml"):
        self.m = mujoco.MjModel.from_xml_path(xml_path)
        self.d = mujoco.MjData(self.m)
        self.est = StateEstimator(self.m, self.d)
        self.se3 = SE3Controller(self.est)

        # Initialize pygame and joystick
        pygame.init()
        pygame.joystick.init()
        if pygame.joystick.get_count() < 1:
            print("No joystick detected!")
            exit(1)
        self.joy = pygame.joystick.Joystick(0)
        self.joy.init()
        print(f"Joystick connected: {self.joy.get_name()}")

    def cal_motor_cmd(self, T, tx, ty, tz):
        dx, dy, k = 0.14, 0.18, 0.1
        g = 4.0
        f1 = (T - tx / dx + ty / dy + tz / k) / g
        f2 = (T - tx / dx - ty / dy - tz / k) / g
        f3 = (T + tx / dx + ty / dy - tz / k) / g
        f4 = (T + tx / dx - ty / dy + tz / k) / g
        return np.clip([f1, f2, f3, f4], 0, None)

    def __call__(self, dt):
        pygame.event.pump()  # update joystick state

        # Read joystick axes
        left_x = self.joy.get_axis(0)  # Left stick X (left/right)
        left_y = -self.joy.get_axis(1)  # Left stick Y (forward/backward, inverted)
        right_y = -self.joy.get_axis(3)  # Right stick Y (up/down, inverted)

        # Buttons LB/RB
        lb = self.joy.get_button(4)  # LB
        rb = self.joy.get_button(5)  # RB

        # Deadzone filtering
        def deadzone(value, threshold=0.1):
            return value if abs(value) > threshold else 0.0

        vx = deadzone(left_x) * 16.0  # 1.0 m/s max lateral
        vy = deadzone(left_y) * 16.0  # 1.0 m/s max forward
        vz = deadzone(right_y) * 10  # 0.5 m/s max vertical

        yaw_rate = (rb - lb) * 0.3  # 1 rad/s yaw

        vel_cmd = np.array([vx, vy, vz])

        # Heading based on current yaw (keep it level)
        current_yaw = tf.euler_from_quaternion(self.est.base_quat)[2]
        heading = [np.cos(current_yaw), np.sin(current_yaw), 0]

        # Move towards velocity command (feed desired next pos to SE3)
        pos_des = self.est.base_pos + vel_cmd * dt

        f, M = self.se3.tracking_waypoint(
            pos_des=pos_des,
            heading_des=heading,
            omega_des_local=np.array([0, 0, yaw_rate]),
        )
        motor = self.cal_motor_cmd(f, *M)
        self.d.ctrl[:4] = motor

    def run(self):
        with mujoco.viewer.launch_passive(self.m, self.d) as vw:
            vw.opt.frame = mujoco.mjtFrame.mjFRAME_BODY
            vw.opt.flags[mujoco.mjtVisFlag.mjVIS_ACTUATOR] = True
            while vw.is_running():
                dt = self.m.opt.timestep
                self(dt)
                mujoco.mj_step(self.m, self.d)
                vw.sync()
                time.sleep(dt)


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------
if __name__ == "__main__":
    drone = Drone()
    drone.run()
