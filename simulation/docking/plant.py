"""The simulated world: both vehicles, the wind, the downwash, the on-board sensors and the
chaser's on-board firmware (inner attitude loop). [sync_paper 4.3]

Everything here is what the *real* world provides on hardware. The ground-station side
(estimation, latency prediction, supervisor, NMPC) is ground_station.py, and the same
GroundStation runs against this Plant (sim.py, flight/sil.py) and against a real Crazyflie
(flight/cflib_link.py). The interface between them is the hardware interface:

  Plant -> ground station   a 100 Hz frame: motion-capture positions of both vehicles (and the
                            target's attitude), plus the chaser's on-board telemetry (attitude,
                            mean accelerometer, thrust model) -- `frame()`;
  ground station -> Plant   a setpoint (roll, pitch [rad, firmware yaw frame], collective
                            thrust acceleration [m/s^2], yaw rate [rad/s] or None = hold yaw 0)
                            -- `actuate()`.

Plant (cf2.xml / scene*.xml): rigid bodies, per-motor CF2.1 actuation with motor lag and
capping [3.1] (or ideal thrust + torque, Category 2), quadratic body drag (MuJoCo fluid model,
relative to the wind) plus linear rotor drag, a kinematic or free-flying target [3.3], the
chaser's downwash on it [3.4], and a physical (colliding) obstacle. [1.6-1.8, 2.1, 2.11]
Sensors [2.6]: positions (motion capture, 100 Hz), accelerometer, gyro and on-board attitude
(500 Hz), all with additive noise; motion-capture dropouts [3.6].
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from . import dynamics as dyn
from .config import Config
from .crazyflie import MOTOR_XY, CfPid, mix_wrench
from .environment import GustWind, KinematicTarget, QuadTarget, downwash_wrench, rotor_drag_force
from .estimation import MotorModel
from .sensing import BurstDropout

ROOT = Path(__file__).resolve().parent.parent
SCENE = ROOT / "scene.xml"                       # kinematic (mocap) target, Categories 1-2
SCENE_QUAD = ROOT / "scene_quad_target.xml"      # free-flying target [3.3]


def load_model(cfg: Config | None = None):
    """MuJoCo model for cfg (target model; plant mismatch for robustness tests)."""
    quad = cfg is not None and cfg.target_model == "quad"
    model = mujoco.MjModel.from_xml_path(str(SCENE_QUAD if quad else SCENE))
    if cfg is not None and (cfg.plant_mass_scale != 1.0 or cfg.plant_thrust_scale != 1.0):
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cf2")
        model.body_mass[cid] *= cfg.plant_mass_scale
        model.body_inertia[cid] *= cfg.plant_mass_scale
        for n in ("body_thrust", "motor1", "motor2", "motor3", "motor4"):
            model.actuator_gainprm[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n), 0] *= \
                cfg.plant_thrust_scale
    return model, mujoco.MjData(model)


def thrust_limit(model, mass: float) -> float:
    """Max collective-thrust acceleration of the NMPC [m/s^2] [sync_paper 1.8]: the ideal
    actuator's 0.35 N. On the per-motor plant (4 x 0.12 N = 0.48 N) this leaves 27 % of the
    thrust in reserve for attitude control [3.1]."""
    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "body_thrust")
    return float(model.actuator_ctrlrange[aid, 1] / mass)


def _skew_exp(w: np.ndarray) -> np.ndarray:
    """Rotation matrix exp([w]x) (Rodrigues)."""
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def _vee_err(R_d: np.ndarray, R: np.ndarray) -> np.ndarray:
    """SO(3) attitude error e_R = 1/2 vee(R_d^T R - R^T R_d) (Lee et al. 2010), body frame."""
    E = R_d.T @ R - R.T @ R_d
    return 0.5 * np.array([E[2, 1], E[0, 2], E[1, 0]])


def _euler_zyx(R: np.ndarray) -> tuple[float, float, float]:
    return (float(np.arctan2(R[2, 1], R[2, 2])), float(-np.arcsin(np.clip(R[2, 0], -1, 1))),
            float(np.arctan2(R[1, 0], R[0, 0])))


def attitude_torque(cfg: Config, u_cmd, R_hat, om_hat, J) -> np.ndarray:
    """Inner attitude loop [sync_paper 2.9]. cascade: SO(3) angle error -> body-rate command
    omega_d = -e_R / tau_rp -> rate loop torque = J k_rate (omega_d - omega) + omega x J omega
    (closed loop ~ the first-order lag tau_rp of the NMPC model; desired yaw 0).
    pd: the Category-1 PD on ZYX Euler angles (saturates: kp = 200 vs a +-1 command range)."""
    if cfg.attitude_ctrl == "cascade":
        R_d = dyn.R_from_euler_zyx(u_cmd[0], u_cmd[1], 0.0)
        om_d = -_vee_err(R_d, R_hat) / cfg.tau_rp
        return J * cfg.k_rate * (om_d - om_hat) + np.cross(om_hat, J * om_hat)
    roll, pitch, yaw = _euler_zyx(R_hat)
    return 1e-3 * np.array([cfg.kp_att * (u_cmd[0] - roll) - cfg.kd_att * om_hat[0],
                            cfg.kp_att * (u_cmd[1] - pitch) - cfg.kd_att * om_hat[1],
                            cfg.kp_yaw * (0.0 - yaw) - cfg.kd_yaw * om_hat[2]])


def actuator_gear(model) -> np.ndarray:
    M = mujoco.mjtObj
    return np.array([model.actuator_gear[mujoco.mj_name2id(model, M.mjOBJ_ACTUATOR, n), 3 + i]
                     for i, n in enumerate(("x_moment", "y_moment", "z_moment"))])


def target_motor_xy():
    return MOTOR_XY


class Plant:
    """Both vehicles, the environment, the sensors and the chaser's firmware (see module doc).

    Per simulation step (h = model timestep, 2 ms), in this order:
        environment()  wind, target controller, downwash, rotor drag;
        sense()        on-board sensors (500 Hz);
        frame(step)    on estimator steps: the 100 Hz frame sent to the ground station;
        accumulate()   on-board averaging of the accelerometer / thrust between frames;
        actuate(sp)    firmware inner loop on the active setpoint, physics step.
    """

    def __init__(self, cfg: Config, seed: int, model=None, data=None):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.sens_rng = np.random.default_rng(seed + 10_000)  # sensor noise: own stream, so that the
        if model is None:                                       # wind realisation is the same for
            model, data = load_model(cfg)                       # every estimator variant of a seed
        self.cat3_rng = np.random.default_rng(seed + 20_000)  # dropouts, target attitude noise
        self.model, self.data = model, data
        M = mujoco.mjtObj
        self.chaser_id = mujoco.mj_name2id(model, M.mjOBJ_BODY, "cf2")
        self.target_body = mujoco.mj_name2id(model, M.mjOBJ_BODY, "target_cf2")
        self.obstacle_body = mujoco.mj_name2id(model, M.mjOBJ_BODY, "obstacle")
        self.quad_target = cfg.target_model == "quad"
        if self.quad_target and model.body_mocapid[self.target_body] >= 0:
            raise ValueError("target_model='quad' needs load_model(cfg) (scene_quad_target.xml)")
        self.acc_adr = model.sensor_adr[mujoco.mj_name2id(model, M.mjOBJ_SENSOR, "body_linacc")]
        self.mass_nom = float(model.body_mass[self.chaser_id]) / cfg.plant_mass_scale  # what the controller knows
        self.J = model.body_inertia[self.chaser_id].copy() / cfg.plant_mass_scale
        if cfg.u_max is None:
            cfg = cfg.with_(u_max=thrust_limit(model, self.mass_nom))
        self.cfg = cfg
        self.a_thr_id = mujoco.mj_name2id(model, M.mjOBJ_ACTUATOR, "body_thrust")
        self.ctrl_max = model.actuator_ctrlrange[self.a_thr_id, 1]
        self.gear = actuator_gear(model)
        self.motors = [mujoco.mj_name2id(model, M.mjOBJ_ACTUATOR, f"motor{i}") for i in range(1, 5)]
        self.use_motors = cfg.plant_actuation == "motors"
        if cfg.attitude_ctrl == "cf_pid" and not self.use_motors:
            raise ValueError("attitude_ctrl='cf_pid' drives the motors: needs plant_actuation='motors'")
        self.h = model.opt.timestep

    def setup(self):
        """Create the wind and the target (after __init__, as in Categories 2-3)."""
        cfg, model, data = self.cfg, self.model, self.data
        self.wind = GustWind(cfg, self.rng)
        if self.quad_target:
            self.target = QuadTarget(cfg, model, data, self.wind.w, np.random.default_rng(self.seed + 30_000))
        else:
            self.target = KinematicTarget(cfg, self.wind.w)
            self.mocap_id = model.body_mocapid[self.target_body]                  # [sync_paper 1.14]
        return self

    def initial_fixes(self):
        """First motion-capture fixes of the target and the chaser (filter initialisation)."""
        zt = self.target.p + self.sens_rng.normal(0.0, self.cfg.meas_noise_std, 3)
        zc = self.cfg.arr("p_chaser0") + self.sens_rng.normal(0.0, self.cfg.meas_noise_std, 3)
        return zt, zc

    def start(self):
        cfg, model, data = self.cfg, self.model, self.data
        self.motor = MotorModel(cfg.tau_t, cfg.g)                # on-board thrust model
        self.pid = CfPid(self.h) if cfg.attitude_ctrl == "cf_pid" else None
        self.drop_c = BurstDropout(cfg.dropout_rate, cfg.dropout_burst, self.cat3_rng)
        self.drop_t = BurstDropout(cfg.dropout_rate, cfg.dropout_burst, self.cat3_rng)
        data.qpos[0:3] = cfg.p_chaser0
        if cfg.chaser_yaw0_deg:
            data.qpos[3:7] = [np.cos(np.radians(cfg.chaser_yaw0_deg) / 2), 0, 0,
                              np.sin(np.radians(cfg.chaser_yaw0_deg) / 2)]
        if self.use_motors:
            for a in self.motors:
                data.act[model.actuator_actadr[a]] = self.mass_nom * cfg.g / 4 / cfg.plant_thrust_scale
        else:
            data.act[0] = self.mass_nom * cfg.g / cfg.plant_thrust_scale    # motors spun up to hover
        if not self.quad_target:
            data.mocap_pos[self.mocap_id] = self.target.p
        mujoco.mj_forward(model, data)
        self.contact = {"obstacle": None, "target": None}       # time of the first contact
        self.target_grounded = None
        self.acc_w_sum, self.athr_sum, self.n_acc = np.zeros(3), np.zeros(3), 0
        self.sat_steps, self.dw_peak = 0, 0.0
        self.F_dw = np.zeros(3)
        self.step_count = 0
        self.w = np.zeros(3)
        return self

    # ----------------------------------------------------------------- world
    def environment(self, step: int, steps_per_est: int):
        cfg, model, data, target = self.cfg, self.model, self.data, self.target
        w = self.w = self.wind.step(self.h)
        model.opt.wind[:] = w
        if self.quad_target:
            if step % steps_per_est == 0:
                target.outer(data.time, cfg.est_dt, self.chaser_state())
            target.inner()
            tau_dw = np.zeros(3)
            if cfg.downwash:                                            # [3.4]
                T_C = float(np.sum(data.actuator_force[self.motors])) if self.use_motors else \
                    float(data.actuator_force[self.a_thr_id])
                self.F_dw, tau_dw = downwash_wrench(cfg, data.qpos[0:3], self.R_true, T_C,
                                                    target.p, target.R, target_motor_xy())
                self.dw_peak = max(self.dw_peak, float(np.linalg.norm(self.F_dw)))
            target.apply_wrench(w, self.F_dw, tau_dw)
        else:
            target.step(self.h, w)
            data.mocap_pos[self.mocap_id] = target.p
        if target.p[2] <= cfg.r_target + 1e-9 and self.target_grounded is None:
            self.target_grounded = float(data.time)
        data.qfrc_applied[0:3] = rotor_drag_force(cfg, self.R_true, data.qvel[0:3], w)

    def chaser_state(self):
        """What the (cooperative) target knows of the chaser: position, attitude and commanded
        collective thrust [N] (over the radio in an experiment) [sync_paper 4.8]."""
        return self.data.qpos[0:3].copy(), self.R_true.copy(), self.mass_nom * self.motor.a

    @property
    def R_true(self):
        return self.data.xmat[self.chaser_id].reshape(3, 3)

    def sense(self):
        """On-board sensors (500 Hz)."""
        c, rng, data = self.cfg, self.sens_rng, self.data
        self.R_hat = self.R_true @ _skew_exp(rng.normal(0.0, c.att_noise_std, 3))
        self.om_hat = data.qvel[3:6] + rng.normal(0.0, c.gyro_noise_std, 3)
        self.f_hat = data.sensordata[self.acc_adr:self.acc_adr + 3] + rng.normal(0.0, c.acc_noise_std, 3)

    def frame(self, step: int) -> dict:
        """The 100 Hz frame the ground station receives (before the motion-capture delay)."""
        c, n = self.cfg, self.n_acc
        fr = dict(step=step, t=float(self.data.time), n=n,
                  a_thr=self.athr_sum / n if n else None, acc=self.acc_w_sum / n if n else None,
                  zc=self.data.qpos[0:3] + self.sens_rng.normal(0.0, c.meas_noise_std, 3),
                  zt=self.target.p + self.sens_rng.normal(0.0, c.meas_noise_std, 3),
                  tilt=dyn.tilt_from_R(self.R_hat), aT=self.motor.a, yaw=dyn.yaw_from_R(self.R_hat))
        if self.quad_target:
            fr["RT"] = self.target.R @ _skew_exp(self.cat3_rng.normal(0.0, c.att_noise_std, 3))
        fr["lost_c"], fr["lost_t"] = self.drop_c.frame_lost(), self.drop_t.frame_lost()
        self.acc_w_sum[:], self.athr_sum[:], self.n_acc = 0.0, 0.0, 0
        return fr

    def accumulate(self):
        from .estimation import ChaserKF
        self.acc_w_sum += self.R_hat @ self.f_hat - self.cfg.g * dyn.E3
        self.athr_sum += ChaserKF.thrust_input(self.R_hat, self.motor.a, self.cfg.g)
        self.n_acc += 1

    def legacy_measurements(self):
        """Category-1 filter (10 Hz): target and chaser positions measured at the NMPC step."""
        zt = self.target.p + self.sens_rng.normal(0.0, self.cfg.meas_noise_std, 3)
        zc = self.data.qpos[0:3] + self.sens_rng.normal(0.0, self.cfg.meas_noise_std, 3)
        return zt, zc

    # -------------------------------------------------------------- firmware
    def actuate(self, sp):
        """Firmware inner loop (500 Hz) on the active setpoint sp = (roll, pitch, a_T, yawrate),
        then one physics step. yawrate None: the yaw attitude loop holds yaw 0 (Categories 2-3)."""
        cfg, model, data = self.cfg, self.model, self.data
        if self.use_motors:                                   # [3.1, 3.2]
            if self.pid is not None:
                f = self.pid.step(sp[0], sp[1], sp[2], _euler_zyx(self.R_hat), self.om_hat, self.mass_nom,
                                  yawrate_d=sp[3])
            else:
                tau = attitude_torque(cfg, sp, self.R_hat, self.om_hat, self.J)
                f = mix_wrench(self.mass_nom * sp[2], tau)
            data.ctrl[self.motors] = f
            self.sat_steps += int(f.max() >= 0.12 - 1e-9 or f.min() <= 1e-9)
        else:
            tau = attitude_torque(cfg, sp, self.R_hat, self.om_hat, self.J)
            data.ctrl[self.a_thr_id] = np.clip(self.mass_nom * sp[2], 0.0, self.ctrl_max)
            data.ctrl[1:4] = np.clip(tau / self.gear, -1.0, 1.0)
        mujoco.mj_step(model, data)
        self.motor.step(sp[2] if self.use_motors else data.ctrl[self.a_thr_id] / self.mass_nom, self.h)
        self.step_count += 1
        for i in range(data.ncon):                            # physical contacts [2.11]
            b1 = model.geom_bodyid[data.contact[i].geom1]
            b2 = model.geom_bodyid[data.contact[i].geom2]
            if self.chaser_id in (b1, b2):
                other = b2 if b1 == self.chaser_id else b1
                key = "obstacle" if other == self.obstacle_body else "target" if other == self.target_body else None
                if key and self.contact[key] is None:
                    self.contact[key] = float(data.time)

    # ---------------------------------------------------------- ground truth
    def port_truth(self, n_app):
        """Body-fixed docking port of the target and its velocity (ground truth)."""
        cfg, target = self.cfg, self.target
        R_Tt = target.R if self.quad_target else np.eye(3)
        r_port = R_Tt @ (-n_app * cfg.d_port)
        port = target.p + r_port
        v_port = target.v + (np.cross(R_Tt @ target.omega, r_port) if self.quad_target else 0.0)
        return port, v_port, R_Tt
