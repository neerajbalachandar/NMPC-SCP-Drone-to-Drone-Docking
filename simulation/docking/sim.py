"""Closed-loop MuJoCo simulation: NMPC (10 Hz) + estimator (100 Hz) + attitude loop (500 Hz)
on the CF2 model.

Plant (cf2.xml / scene.xml): rigid body, first-order motor lag on the collective thrust
(tau = 0.05 s), quadratic body drag (MuJoCo fluid model, relative to the wind) plus linear
rotor drag, a kinematic target that drifts with the wind, and a physical (colliding)
obstacle. [sync_paper 1.6-1.8, 2.1, 2.11]

Sensors [sync_paper 2.6]: position of both vehicles (motion capture, 100 Hz), the chaser's
accelerometer and gyro (500 Hz) and its onboard attitude estimate (500 Hz), all with
additive noise (Config). The controller never reads ground truth; it is logged for the
metrics only, and docking success (Eq. 20) is evaluated on it. [sync_paper 1.12, 1.13]

Runs headless by default (for Monte-Carlo); pass `viewer` (a mujoco.viewer handle) and
`draw` to watch it live.
"""
from __future__ import annotations

import time
from pathlib import Path

import mujoco
import numpy as np

from . import dynamics as dyn
from .config import Config
from .environment import GustWind, KinematicTarget, rotor_drag_force
from .estimation import ChaserKF, ChaserKFLegacy, MotorModel, TargetKF, TargetKFLegacy
from .planner import ScpNmpc

SCENE = Path(__file__).resolve().parent.parent / "scene.xml"
FALLBACK_CODES = {"none": 0, "shift": 1, "trim": 2}


def load_model():
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    return model, mujoco.MjData(model)


def thrust_limit(model, mass: float) -> float:
    """Max collective-thrust acceleration the actuator can produce [m/s^2]. [sync_paper 1.8]"""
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


def run_episode(cfg: Config, seed: int = 0, model=None, data=None, viewer=None, draw=None,
                realtime: bool = False, verbose: bool = False, paused=lambda: False) -> dict:
    """Run one episode. Pass the (model, data) a viewer was opened on to watch it live."""
    rng = np.random.default_rng(seed)
    sens_rng = np.random.default_rng(seed + 10_000)   # sensor noise: own stream, so that the
    if model is None:                                  # wind realisation is the same for every
        model, data = load_model()                     # estimator variant of a seed
    M = mujoco.mjtObj
    chaser_id = mujoco.mj_name2id(model, M.mjOBJ_BODY, "cf2")
    target_body = mujoco.mj_name2id(model, M.mjOBJ_BODY, "target_cf2")
    obstacle_body = mujoco.mj_name2id(model, M.mjOBJ_BODY, "obstacle")
    mocap_id = model.body_mocapid[target_body]                      # [sync_paper 1.14]
    acc_adr = model.sensor_adr[mujoco.mj_name2id(model, M.mjOBJ_SENSOR, "body_linacc")]
    mass = float(model.body_mass[chaser_id])
    J = model.body_inertia[chaser_id].copy()
    if cfg.u_max is None:
        cfg = cfg.with_(u_max=thrust_limit(model, mass))
    a_thr_id = mujoco.mj_name2id(model, M.mjOBJ_ACTUATOR, "body_thrust")
    ctrl_max = model.actuator_ctrlrange[a_thr_id, 1]
    gear = actuator_gear(model)

    n_app = cfg.arr("n_app") / np.linalg.norm(cfg.arr("n_app"))
    legacy = cfg.estimator == "legacy"
    planner = ScpNmpc(cfg)
    wind = GustWind(cfg, rng)
    target = KinematicTarget(cfg, wind.w)
    if legacy:
        kf_t = TargetKFLegacy(cfg, target.p, target.v_base)
        kf_c = ChaserKFLegacy(cfg, cfg.arr("p_chaser0"))
    else:
        kf_t = TargetKF(cfg, target.p + sens_rng.normal(0.0, cfg.meas_noise_std, 3))
        kf_c = ChaserKF(cfg, cfg.arr("p_chaser0") + sens_rng.normal(0.0, cfg.meas_noise_std, 3))
    motor = MotorModel(cfg.tau_t, cfg.g)

    data.qpos[0:3] = cfg.p_chaser0
    data.act[0] = mass * cfg.g                       # motors spun up to hover
    data.mocap_pos[mocap_id] = target.p
    mujoco.mj_forward(model, data)

    h = model.opt.timestep
    steps_per_nmpc = int(round(cfg.dt / h))
    steps_per_est = int(round(cfg.est_dt / h))
    u_cmd = np.array([0.0, 0.0, cfg.g])
    phase, hold, t_capture, success = 0, 0.0, None, False
    contact = {"obstacle": None, "target": None}       # time of the first contact
    target_grounded = None                             # time the target reached the floor
    acc_w_sum, athr_sum, n_acc = np.zeros(3), np.zeros(3), 0
    log = {k: [] for k in ["t", "p", "v", "p_hat", "v_hat", "d_hat", "aT_hat", "pT", "vT", "pT_hat",
                           "vT_hat", "att", "u", "phase", "wind", "plan_wall", "plan_solver",
                           "plan_iters", "plan_accepted", "plan_conv", "plan_trust", "plan_nu",
                           "plan_cost", "plan_status", "plan_fallback", "plan_normal_fb",
                           "plan_trim_clipped"]}
    plan_hist = []
    step = 0
    while data.time < cfg.t_max - 1e-9:
        t_step = time.perf_counter()
        if viewer is not None and paused():
            if not viewer.is_running():
                break
            viewer.sync()
            time.sleep(0.01)
            continue
        # ---------------- environment
        w = wind.step(h)
        model.opt.wind[:] = w
        target.step(h, w)
        if target.p[2] <= cfg.r_target + 1e-9 and target_grounded is None:
            target_grounded = float(data.time)
        data.mocap_pos[mocap_id] = target.p
        R_true = data.xmat[chaser_id].reshape(3, 3)
        data.qfrc_applied[0:3] = rotor_drag_force(cfg, R_true, data.qvel[0:3], w)

        # ---------------- sensors (500 Hz)
        R_hat = R_true @ _skew_exp(sens_rng.normal(0.0, cfg.att_noise_std, 3))
        om_hat = data.qvel[3:6] + sens_rng.normal(0.0, cfg.gyro_noise_std, 3)
        f_hat = data.sensordata[acc_adr:acc_adr + 3] + sens_rng.normal(0.0, cfg.acc_noise_std, 3)
        # ---------------- estimation (100 Hz) [sync_paper 2.6]
        if not legacy and step % steps_per_est == 0:
            if step > 0:
                a_thr = athr_sum / n_acc
                kf_c.predict(a_thr)
                kf_c.update_accel(acc_w_sum / n_acc, a_thr, n_acc)
                kf_t.predict()
            kf_c.update_position(data.qpos[0:3] + sens_rng.normal(0.0, cfg.meas_noise_std, 3))
            kf_t.update_position(target.p + sens_rng.normal(0.0, cfg.meas_noise_std, 3))
            acc_w_sum[:], athr_sum[:], n_acc = 0.0, 0.0, 0
        acc_w_sum += R_hat @ f_hat - cfg.g * dyn.E3
        athr_sum += ChaserKF.thrust_input(R_hat, motor.a, cfg.g)
        n_acc += 1

        # ---------------- NMPC outer loop (10 Hz)
        if step % steps_per_nmpc == 0:
            if legacy:  # Category-1 filter: 10 Hz, commanded acceleration as input
                kf_t.predict()
                kf_t.update_position(target.p + sens_rng.normal(0.0, cfg.meas_noise_std, 3))
                kf_c.predict(dyn.thrust_acc(u_cmd, cfg.g))
                kf_c.update_position(data.qpos[0:3] + sens_rng.normal(0.0, cfg.meas_noise_std, 3))
            phi_m, theta_m = dyn.tilt_from_R(R_hat)
            aT0 = u_cmd[2] if legacy else motor.a
            x0 = np.r_[kf_c.x[0:6], phi_m, theta_m, aT0, kf_c.x[6:9]]
            port_hat = kf_t.x[0:3] - n_app * cfg.d_port
            rel_hat = kf_c.x[0:3] - port_hat
            lateral = np.linalg.norm(rel_hat - (rel_hat @ n_app) * n_app)
            if phase == 0 and lateral < cfg.phase_switch_lateral:
                phase = 1
                if verbose:
                    print(f"[{data.time:5.2f}s] Phase 1 (cone) activated")

            u_cmd, info = planner.solve(x0, kf_t.x.copy(), phase)
            plan_hist.append(planner.plan()[:, 0:3].copy())

            # ---------------- log (NMPC rate)
            vals = dict(t=data.time, p=data.qpos[0:3].copy(), v=data.qvel[0:3].copy(),
                        p_hat=kf_c.x[0:3].copy(), v_hat=kf_c.x[3:6].copy(), d_hat=kf_c.x[6:9].copy(),
                        aT_hat=aT0, pT=target.p.copy(), vT=target.v.copy(), pT_hat=kf_t.x[0:3].copy(),
                        vT_hat=kf_t.x[3:6].copy(), att=np.array(_euler_zyx(R_true)), u=u_cmd.copy(),
                        phase=phase, wind=w.copy(), plan_wall=info.wall_time, plan_solver=info.solver_time,
                        plan_iters=info.iters, plan_accepted=info.accepted, plan_conv=info.converged,
                        plan_trust=info.trust_radius, plan_nu=info.max_nu, plan_cost=info.cost,
                        plan_status=info.status, plan_fallback=FALLBACK_CODES[info.fallback],
                        plan_normal_fb=info.normal_fallbacks, plan_trim_clipped=info.trim_clipped)
            for k, val in vals.items():
                log[k].append(val)

            # ---------------- docking success on ground truth (Eq. 20)
            port = target.p - n_app * cfg.d_port
            e_p = np.linalg.norm(data.qpos[0:3] - port)
            e_v = np.linalg.norm(data.qvel[0:3] - target.v)
            if phase == 1 and e_p <= cfg.eps_p and e_v <= cfg.eps_v:
                if hold == 0.0:
                    t_capture = data.time
                hold += cfg.dt
                if hold >= cfg.hold_time - 1e-9:
                    success = True
                    if verbose:
                        print(f"[{data.time:5.2f}s] DOCKED (capture at {t_capture:.2f}s, "
                              f"|e_p|={e_p:.3f} m, |e_v|={e_v:.3f} m/s)")
                    break
            else:
                hold, t_capture = 0.0, None
            if verbose and len(log["t"]) % 10 == 0:
                print(f"t={data.time:5.2f}s ph={phase} |p-port|={e_p:.3f} wall={1e3*info.wall_time:6.1f}ms "
                      f"solver={1e3*info.solver_time:5.1f}ms it={info.iters} {info.status} "
                      f"fallback={info.fallback}")

        # ---------------- inner attitude loop (500 Hz)
        tau = attitude_torque(cfg, u_cmd, R_hat, om_hat, J)
        data.ctrl[a_thr_id] = np.clip(mass * u_cmd[2], 0.0, ctrl_max)
        data.ctrl[1:4] = np.clip(tau / gear, -1.0, 1.0)
        mujoco.mj_step(model, data)
        motor.step(data.ctrl[a_thr_id] / mass, h)
        step += 1

        # ---------------- physical contacts [sync_paper 2.11]
        for i in range(data.ncon):
            b1 = model.geom_bodyid[data.contact[i].geom1]
            b2 = model.geom_bodyid[data.contact[i].geom2]
            if chaser_id in (b1, b2):
                other = b2 if b1 == chaser_id else b1
                key = "obstacle" if other == obstacle_body else "target" if other == target_body else None
                if key and contact[key] is None:
                    contact[key] = float(data.time)

        if viewer is not None:
            if not viewer.is_running():
                break
            if draw is not None:
                with viewer.lock():
                    draw(viewer, log, planner, target, cfg)
            viewer.sync()
            if realtime:
                dt_left = h - (time.perf_counter() - t_step)
                if dt_left > 0:
                    time.sleep(dt_left)

    out = {k: np.asarray(v) for k, v in log.items()}
    out["plans"] = np.asarray(plan_hist)
    out["meta"] = dict(seed=seed, success=success, t_capture=t_capture, contact=contact,
                       target_grounded=target_grounded,
                       t_end=float(data.time), cfg=cfg, n_app=n_app)
    return out
