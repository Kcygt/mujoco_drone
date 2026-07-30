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
# Dynamic Movement Primitive (DMP) Generator
# ----------------------------------------------------------------------
# ----------------------------------------------------------------------
# Dynamic Movement Primitive (DMP) Generator
# ----------------------------------------------------------------------
class DMP3D:
    def __init__(self, n_bfs=30, alpha_y=25.0, beta_y=6.25, alpha_s=1.0):
        self.n_bfs = n_bfs
        self.alpha_y = alpha_y
        self.beta_y = beta_y
        self.alpha_s = alpha_s

        # Basis function centers spaced evenly along canonical phase s in [0, 1]
        self.c = np.exp(-self.alpha_s * np.linspace(0, 1, self.n_bfs))
        # Widths of basis functions
        self.h = 1.0 / (np.diff(self.c) ** 2)
        self.h = np.append(self.h, self.h[-1])

        self.w = np.zeros((3, self.n_bfs))
        self.y0 = np.zeros(3)
        self.goal = np.zeros(3)
        self.tau = 1.0

    def fit_waypoints(self, start, waypoints, goal, tau=5.0, dt=0.01):
        """
        Fits DMP weights to pass through start -> 3 intermediate waypoints -> goal.
        """
        self.y0 = np.array(start, dtype=float)
        self.goal = np.array(goal, dtype=float)
        self.tau = float(tau)

        # 1. Construct target minimum-jerk reference path through points
        all_pts = np.vstack([self.y0, waypoints, self.goal])
        num_seg = len(all_pts) - 1
        steps_per_seg = int((self.tau / num_seg) / dt)

        path_list = []
        for i in range(num_seg):
            p_start, p_end = all_pts[i], all_pts[i + 1]
            t = np.linspace(0, 1, steps_per_seg)
            # Minimum jerk polynomial: 10t^3 - 15t^4 + 6t^5
            s = 10 * (t**3) - 15 * (t**4) + 6 * (t**5)
            
            # Using np.outer fixes the array shape broadcasting issue
            seg = p_start[:, None] + np.outer(p_end - p_start, s)
            path_list.append(seg.T)

        demo_y = np.vstack(path_list)
        N = len(demo_y)

        # Calculate velocity and acceleration of reference trajectory
        demo_dy = np.gradient(demo_y, axis=0) / dt
        demo_ddy = np.gradient(demo_dy, axis=0) / dt

        # 2. Extract forcing terms f_target from reference trajectory
        t_vec = np.linspace(0, self.tau, N)
        s_vec = np.exp(-self.alpha_s * t_vec / self.tau)

        f_target = np.zeros((N, 3))
        for i in range(N):
            f_target[i] = (
                (self.tau**2) * demo_ddy[i]
                - self.alpha_y * (self.beta_y * (self.goal - demo_y[i]) - self.tau * demo_dy[i])
            )

        # 3. Solve for weights w using Linear Least Squares
        for i in range(N):
            psi = np.exp(-self.h * (s_vec[i] - self.c) ** 2)
            gamma = psi / (np.sum(psi) + 1e-10)
            phase_fac = s_vec[i] * (self.goal - self.y0)

            for d in range(3):
                denom = np.sum(gamma * (phase_fac[d] ** 2))
                if abs(denom) > 1e-6:
                    self.w[d] += (gamma * phase_fac[d] * f_target[i, d]) / N

    def step(self, y, dy, s, dt):
        """
        Step the DMP dynamical system forward by dt.
        """
        psi = np.exp(-self.h * (s - self.c) ** 2)
        f = (np.dot(self.w, psi) / (np.sum(psi) + 1e-10)) * s * (self.goal - self.y0)

        # Acceleration from mass-spring-damper attractor + forcing term
        ddy = (self.alpha_y * (self.beta_y * (self.goal - y) - self.tau * dy) + f) / (self.tau**2)

        # Euler step
        dy_next = dy + ddy * dt
        y_next = y + dy_next * dt

        # Canonical phase decay step
        s_next = s - (self.alpha_s / self.tau) * s * dt

        return y_next, dy_next, ddy, max(0.0, s_next)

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
        self.m = 1.325  # Drone mass in kg
        self.g = np.array([0, 0, -9.81])

        # Gains tuned for dynamic trajectory tracking
        self.k_pos, self.k_vel = 20.0, 6.0
        self.k_rot, self.k_omega = 35.0, 7.0
        self.base_I = np.diag([0.06, 0.04, 0.02])

    def tracking_waypoint(self, pos_des, vel_des, acc_des, heading_des):
        pos = self.se.base_pos
        vel = self.se.base_vel_lin_global
        R = self.se.R
        omega = self.se.base_vel_ang_local

        # Position + Velocity + Feedforward Acceleration tracking
        acc_cmd = self.k_pos * (pos_des - pos) + self.k_vel * (vel_des - vel) + acc_des
        T_cmd = self.m * acc_cmd - self.m * self.g
        T_body = R.T @ T_cmd
        f = T_body[2]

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
# Drone Runner (DMP Waypoint Navigation)
# ----------------------------------------------------------------------
class DroneTest:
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

        # Initialize DMP
        self.dmp = DMP3D(n_bfs=40)

    def cal_motor_cmd(self, T, tx, ty, tz):
        dx, dy, k = 0.14, 0.18, 0.1
        g = 4.0
        f1 = (T - tx / dx + ty / dy + tz / k) / g
        f2 = (T - tx / dx - ty / dy - tz / k) / g
        f3 = (T + tx / dx + ty / dy - tz / k) / g
        f4 = (T + tx / dx - ty / dy + tz / k) / g
        return np.clip([f1, f2, f3, f4], 0, None)

    def run(self):
        start_pos = np.array([0.0, 0.0, 0.1])
        
        # --------------------------------------------------------------
        # Define 3 Intermediate Target Points & Final Goal
        # --------------------------------------------------------------
        waypoints = np.array([
            [0.0, 0.0, 1.0],   # Waypoint 1: Take off straight up to 1m
            [1.5, 1.0, 1.2],   # Waypoint 2: Fly forward & right
            [-1.0, 2.0, 1.5],  # Waypoint 3: Loop left & higher
        ])
        final_goal = np.array([0.0, 3.0, 1.0])  # Final target position

        tau_duration = 8.0  # Total trajectory duration in seconds
        
        print("Fitting DMP to target waypoints...")
        self.dmp.fit_waypoints(start_pos, waypoints, final_goal, tau=tau_duration)

        # DMP State variables
        y_dmp = start_pos.copy()
        dy_dmp = np.zeros(3)
        s_dmp = 1.0
        heading_des = np.array([1.0, 0.0, 0.0])

        with mujoco.viewer.launch_passive(self.m, self.d) as vw:
            vw.opt.frame = mujoco.mjtFrame.mjFRAME_BODY
            vw.opt.flags[mujoco.mjtVisFlag.mjVIS_ACTUATOR] = True

            while vw.is_running():
                dt = self.m.opt.timestep

                # Step the DMP forward to get desired trajectory targets
                y_dmp, dy_dmp, ddy_dmp, s_dmp = self.dmp.step(y_dmp, dy_dmp, s_dmp, dt)

                # Compute thrust & moment commands from SE(3) controller
                f, M = self.se3.tracking_waypoint(
                    pos_des=y_dmp,
                    vel_des=dy_dmp,
                    acc_des=ddy_dmp,
                    heading_des=heading_des
                )

                # Send motor outputs to MuJoCo actuators
                motors = self.cal_motor_cmd(f, *M)
                self.d.ctrl[:4] = motors

                mujoco.mj_step(self.m, self.d)
                vw.sync()

                time.sleep(dt)


if __name__ == "__main__":
    drone = DroneTest()
    drone.run()