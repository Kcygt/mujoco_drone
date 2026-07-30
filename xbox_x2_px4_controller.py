import time
import numpy as np
import pygame
import mujoco
import mujoco.viewer


# ============================================================
# Math utilities
# ============================================================

def vee(M):
    """Extracts the 3D vector from a 3x3 skew-symmetric matrix."""
    return np.array([
        M[2, 1],
        M[0, 2],
        M[1, 0]
    ])


def quat_to_rot(q):
    """Converts a MuJoCo quaternion [w, x, y, z] to a 3x3 rotation matrix."""
    out = np.zeros(9)
    mujoco.mju_quat2Mat(out, q)
    return out.reshape(3, 3)


def clamp(x, lo, hi):
    return np.minimum(np.maximum(x, lo), hi)


def wrap_angle(a):
    return np.arctan2(np.sin(a), np.cos(a))


# ============================================================
# State Estimator
# ============================================================

class StateEstimator:
    def __init__(self, model, data):
        self.m = model
        self.d = data
        self.body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "x2")

    @property
    def pos(self):
        return self.d.qpos[:3].copy()

    @property
    def quat(self):
        return self.d.qpos[3:7].copy()

    @property
    def R(self):
        return quat_to_rot(self.quat)

    @property
    def vel_world(self):
        return self.d.qvel[:3].copy()

    @property
    def omega_body(self):
        # Local angular velocity in body frame
        return self.d.qvel[3:6].copy()


# ============================================================
# RC Input
# ============================================================

class RCInput:
    def __init__(self, joystick, expo=0.35, deadband=0.08):
        self.joy = joystick
        self.expo = expo
        self.deadband = deadband

    def shape(self, x):
        if abs(x) < self.deadband:
            return 0.0
        x_norm = np.sign(x) * ((abs(x) - self.deadband) / (1.0 - self.deadband))
        return self.expo * (x_norm ** 3) + (1.0 - self.expo) * x_norm

    def read(self):
        pygame.event.pump()
        return {
            "roll": self.shape(self.joy.get_axis(3)),
            "pitch": self.shape(-self.joy.get_axis(4)),
            "yaw": self.shape(self.joy.get_axis(0)),
            "throttle": self.shape(-self.joy.get_axis(1))
        }


# ============================================================
# Velocity Controller
# ============================================================

class VelocityController:
    def __init__(self):
        self.k_xy = 3.0
        self.k_z = 4.0
        self.max_angle = np.deg2rad(35.0)

    def update(self, vel_cmd_body, state):
        vel_body = state.R.T @ state.vel_world
        error = vel_cmd_body - vel_body

        acc_body = np.array([
            self.k_xy * error[0],
            self.k_xy * error[1],
            self.k_z * error[2]
        ])

        roll_des = clamp(acc_body[1] / 9.81, -self.max_angle, self.max_angle)
        pitch_des = clamp(-acc_body[0] / 9.81, -self.max_angle, self.max_angle)

        return roll_des, pitch_des


# ============================================================
# Geometric Attitude Controller SO(3)
# ============================================================

class AttitudeController:
    def __init__(self):
        self.kR = np.diag([8.0, 8.0, 4.0])
        self.kW = np.diag([0.25, 0.25, 0.15])
        self.I = np.diag([0.006, 0.006, 0.012])

    def desired_rotation(self, roll, pitch, yaw):
        cr, sr = np.cos(roll), np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw), np.sin(yaw)

        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])

        return Rz @ Ry @ Rx

    def update(self, state, roll_des, pitch_des, yaw_des):
        R = state.R
        Rd = self.desired_rotation(roll_des, pitch_des, yaw_des)

        # Correct geometric error vector in body frame: eR = 1/2 * vee(Rd^T * R - R^T * Rd)
        eR = 0.5 * vee(Rd.T @ R - R.T @ Rd)
        eW = state.omega_body

        torque = (
            - self.kR @ eR
            - self.kW @ eW
            + np.cross(eW, self.I @ eW)
        )
        return torque


# ============================================================
# Motor Mixer
# ============================================================

class MotorMixer:
    def __init__(self):
        self.arm_x = 0.14
        self.arm_y = 0.18
        self.yaw_coeff = 0.02
        self.min_motor = 0.0
        self.max_motor = 13.0

    def mix(self, thrust, torque):
        tx, ty, tz = torque

        m1 = thrust / 4 - tx / (4 * self.arm_y) - ty / (4 * self.arm_x) + tz / (4 * self.yaw_coeff)
        m2 = thrust / 4 - tx / (4 * self.arm_y) + ty / (4 * self.arm_x) - tz / (4 * self.yaw_coeff)
        m3 = thrust / 4 + tx / (4 * self.arm_y) - ty / (4 * self.arm_x) - tz / (4 * self.yaw_coeff)
        m4 = thrust / 4 + tx / (4 * self.arm_y) + ty / (4 * self.arm_x) + tz / (4 * self.yaw_coeff)

        motors = np.array([m1, m2, m3, m4])
        return np.clip(motors, self.min_motor, self.max_motor)


# ============================================================
# Altitude Controller
# ============================================================

class AltitudeController:
    def __init__(self):
        self.mass = 1.325
        self.g = 9.81
        self.kz = 3.5
        self.hover = 3.2495625

    def update(self, throttle_cmd, state):
        vz = state.vel_world[2]
        vz_des = throttle_cmd * 2.0
        error = vz_des - vz

        acceleration = self.g + self.kz * error
        thrust_force = self.mass * acceleration

        motor_thrust = (thrust_force / (self.mass * self.g)) * self.hover
        return motor_thrust


# ============================================================
# Main Drone Manager
# ============================================================

class XboxDrone:
    def __init__(self, xml_path="skydio_x2/scene_x2.xml"):
        print(f"Loading model: {xml_path}")
        self.m = mujoco.MjModel.from_xml_path(xml_path)
        self.d = mujoco.MjData(self.m)

        self.state = StateEstimator(self.m, self.d)
        self.vel_ctrl = VelocityController()
        self.att_ctrl = AttitudeController()
        self.alt_ctrl = AltitudeController()
        self.mixer = MotorMixer()

        # Pygame Joystick Initialization
        pygame.init()
        pygame.joystick.init()
        if pygame.joystick.get_count() == 0:
            raise RuntimeError("No Xbox controller detected.")

        self.joy = pygame.joystick.Joystick(0)
        self.joy.init()
        print(f"Connected Controller: {self.joy.get_name()}")

        self.rc = RCInput(self.joy)
        self.yaw = 0.0
        self.max_velocity = np.array([3.0, 3.0, 2.0])

    def run(self):
        dt = self.m.opt.timestep

        with mujoco.viewer.launch_passive(self.m, self.d) as viewer:
            print("Flight controller active.")

            while viewer.is_running():
                step_start = time.time()

                # Read controller inputs
                rc = self.rc.read()

                # Yaw integration
                self.yaw = wrap_angle(self.yaw + rc["yaw"] * 2.0 * dt)

                # Velocity targets in Body Frame
                vel_cmd = np.array([
                    rc["pitch"] * self.max_velocity[0],
                    rc["roll"] * self.max_velocity[1],
                    rc["throttle"] * self.max_velocity[2]
                ])

                # Velocity to Attitude mapping
                roll_des, pitch_des = self.vel_ctrl.update(vel_cmd, self.state)

                # Control calculations
                torque = self.att_ctrl.update(self.state, roll_des, pitch_des, self.yaw)
                thrust = self.alt_ctrl.update(rc["throttle"], self.state)

                # Motor mixing & control application
                motors = self.mixer.mix(thrust, torque)
                self.d.ctrl[:4] = motors

                # Step physics
                mujoco.mj_step(self.m, self.d)
                viewer.sync()

                # Real-time synchronization lock
                elapsed = time.time() - step_start
                if elapsed < dt:
                    time.sleep(dt - elapsed)


if __name__ == "__main__":
    drone = XboxDrone()
    drone.run()