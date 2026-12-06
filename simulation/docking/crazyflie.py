"""Crazyflie 2.1 actuation and on-board control, as flown on hardware. [sync_paper 3.1, 3.2]

On the real vehicle the NMPC does not command torques: it sends an attitude/thrust setpoint
(roll, pitch, yaw-rate, thrust) over the radio, and the stock firmware closes the attitude
and rate loops at 500 Hz and mixes them to four motor commands. This module reproduces that
chain so the simulation exercises the controller that will actually fly:

  * geometry / limits of the CF2.1 (crazyflie-firmware, platform_defaults_cf2.h):
    ARM_LENGTH = 0.046 m (centre to motor), THRUST_MAX = 0.12 N per motor,
    THRUST2TORQUE = 0.0069929 m (yaw reaction torque per newton of thrust);
  * motor i at (x_i, y_i) = ARM/sqrt(2) (+-1, +-1), X configuration, firmware order
    M1 front-right, M2 back-right, M3 back-left, M4 front-left; M1/M3 produce +yaw torque;
  * the firmware PID attitude controller (attitude_pid_controller.c, default gains of
    platform_defaults_cf2.h): attitude PI (kp 6, ki 3, i-limit 20 deg) -> body-rate PID
    (kp 250, ki 500, kd 2.5, i-limit 33.3) for roll/pitch; yaw kp 6 ki 1 kd 0.35 -> rate
    kp 120 ki 16.7. Units as in the firmware: degrees, deg/s, and "PWM" (0..65535) outputs;
  * the legacy mixer (power_distribution_quadrotor.c): m = T -+ r/2 +- p/2 +- yaw, then
    capping: if a motor exceeds 65535 all four are lowered by the excess (torque kept,
    collective sacrificed), lower clamp 0;
  * battery-compensated thrust: a motor command c in [0, 65535] produces c/65535 THRUST_MAX.

Signs here are in the simulation's frame (x forward, y left, z up; roll/pitch right-handed
about x/y, our ZYX Euler angles). The firmware's own pitch sign differs from this
convention; `cflib_setpoint` documents the conversion that must be bench-checked (props
off) before the first flight.

Not modelled: the gyro/accelerometer low-pass filters of the sensor driver (a 30 Hz
first-order filter on the rate-loop D term stands in), int16 truncation, and the
firmware's estimator (the simulation's noisy attitude estimate is used).
"""
from __future__ import annotations

import numpy as np

ARM_LENGTH = 0.046
THRUST_MAX = 0.12
THRUST2TORQUE = 0.0069928948992470565
PWM_MAX = 65535.0
_A = ARM_LENGTH / np.sqrt(2.0)
MOTOR_XY = np.array([[_A, -_A], [-_A, -_A], [-_A, _A], [_A, _A]])   # M1..M4
YAW_SIGN = np.array([1.0, -1.0, 1.0, -1.0])
# wrench [T, tau_x, tau_y, tau_z] = ALLOC @ f  (tau = r x f e3 = (y f, -x f, 0) + yaw)
ALLOC = np.vstack([np.ones(4), MOTOR_XY[:, 1], -MOTOR_XY[:, 0], YAW_SIGN * THRUST2TORQUE])
ALLOC_INV = np.linalg.inv(ALLOC)
# firmware mixer signs per motor for the roll/pitch/yaw outputs (in our convention: a
# positive output produces a positive torque about x / y / z)
MIX = np.column_stack([np.sign(MOTOR_XY[:, 1]) / 2, -np.sign(MOTOR_XY[:, 0]) / 2, YAW_SIGN])


def cap_motor_forces(f: np.ndarray, f_max: float = THRUST_MAX) -> np.ndarray:
    """Firmware capping: lower all motors by the excess of the highest one, clamp at 0."""
    excess = f.max() - f_max
    if excess > 0:
        f = f - excess
    return np.clip(f, 0.0, f_max)


def mix_wrench(T: float, tau: np.ndarray, f_max: float = THRUST_MAX) -> np.ndarray:
    """Ideal allocation of a collective thrust [N] and body torque [N m] to the four motors,
    with the firmware's capping (used by the SO(3) cascade on the per-motor plant)."""
    return cap_motor_forces(ALLOC_INV @ np.r_[T, tau], f_max)


def thrust_to_cmd(f_motor: float) -> float:
    return f_motor / THRUST_MAX * PWM_MAX


class _Pid:
    """crazyflie-firmware pid.c: P + clamped I + D on the error, optional D low-pass."""

    def __init__(self, kp, ki, kd, ilim, dt, d_cutoff_hz=None, out_lim=None):
        self.kp, self.ki, self.kd, self.ilim, self.dt = kp, ki, kd, ilim, dt
        self.out_lim = out_lim
        self.i = 0.0
        self.prev = None
        self.d = 0.0
        self.a = None if d_cutoff_hz is None else 1.0 - np.exp(-2 * np.pi * d_cutoff_hz * dt)

    def update(self, err: float) -> float:
        self.i = float(np.clip(self.i + err * self.dt, -self.ilim, self.ilim))
        d = 0.0 if self.prev is None else (err - self.prev) / self.dt
        self.prev = err
        self.d = d if self.a is None else self.d + self.a * (d - self.d)
        out = self.kp * err + self.ki * self.i + self.kd * self.d
        return out if self.out_lim is None else float(np.clip(out, -self.out_lim, self.out_lim))


class CfPid:
    """Stock firmware attitude + rate PID (500 Hz) and legacy mixer with capping.

    step(roll_d, pitch_d, aT_d, euler, gyro, mass) -> motor forces [N] (4,)
    euler = (roll, pitch, yaw) [rad] of the on-board estimate, gyro = body rates [rad/s].
    yawrate_d None: the yaw attitude PID holds yaw_d = 0 (Categories 2-3). yawrate_d [rad/s]:
    yaw in rate mode, as cflib send_setpoint / Crazyswarm2 cmd_vel_legacy fly it: the yaw
    attitude PID is bypassed and the setpoint feeds the yaw-rate PID [sync_paper 4.1]."""

    def __init__(self, dt: float = 0.002, f_max: float = THRUST_MAX):
        lim = 32767.0                                   # int16 output of the rate PIDs
        self.att = [_Pid(6.0, 3.0, 0.0, 20.0, dt), _Pid(6.0, 3.0, 0.0, 20.0, dt),
                    _Pid(6.0, 1.0, 0.35, 360.0, dt)]
        self.rate = [_Pid(250.0, 500.0, 2.5, 33.3, dt, 30.0, lim),
                     _Pid(250.0, 500.0, 2.5, 33.3, dt, 30.0, lim),
                     _Pid(120.0, 16.7, 0.0, 166.7, dt, None, lim)]
        self.f_max = f_max

    def step(self, roll_d, pitch_d, aT_d, euler, gyro, mass, yawrate_d=None) -> np.ndarray:
        des = np.degrees([roll_d, pitch_d, 0.0])
        meas = np.degrees(euler)
        err = des - meas
        err[2] = (err[2] + 180.0) % 360.0 - 180.0
        rate_d = np.array([p.update(e) for p, e in zip(self.att, err)])
        if yawrate_d is not None:
            rate_d[2] = np.degrees(yawrate_d)
        out = np.array([p.update(e) for p, e in zip(self.rate, rate_d - np.degrees(gyro))])
        base = thrust_to_cmd(mass * aT_d / 4.0)
        cmd = base + MIX @ out                           # PWM-like motor commands
        return cap_motor_forces(cmd / PWM_MAX * self.f_max, self.f_max)


def cflib_setpoint(u: np.ndarray, mass: float, yaw: float = 0.0, yawrate: float = 0.0) -> dict:
    """NMPC input u = [phi, theta, a_T] (rad, rad, m/s^2) -> the arguments of
    cflib Commander.send_setpoint(roll [deg], pitch [deg], yawrate [deg/s], thrust [0..65535])
    for firmware with battery-compensated thrust (thrust = per-motor command).

    SIGN CHECK BEFORE FLIGHT: theta > 0 here tilts the thrust towards +x (nose down). The
    firmware's commander has historically used the opposite pitch sign; verify with the
    props off by sending pitch = +5 deg and reading stabilizer.pitch / the motor
    commands (front motors must speed up for nose-up), then set `pitch_sign` accordingly.
    yaw: the vehicle's current yaw [rad] (u is a world-frame tilt; see ground_station.py);
    yawrate [rad/s]. cflib takes yaw *rate*; the yaw loop closes on the ground station."""
    from .ground_station import tilt_to_firmware
    phi, theta = tilt_to_firmware(u, yaw)          # world tilt -> firmware yaw frame [4.1]
    thrust = int(np.clip(thrust_to_cmd(mass * float(u[2]) / 4.0), 0, PWM_MAX))
    return dict(roll=float(np.degrees(phi)), pitch=float(np.degrees(theta)), yawrate=float(np.degrees(yawrate)),
                thrust=thrust)
