"""Closed-loop MuJoCo simulation: NMPC (10 Hz) + attitude PD (500 Hz) on the CF2 model.

Runs headless by default (for Monte-Carlo); pass `viewer` (a mujoco.viewer handle) and
`draw` to watch it live. Ground truth and estimates are both logged; docking success
(Eq. 20) is evaluated on ground truth. [sync_paper 1.12, 1.13]
"""
from __future__ import annotations

import time
from pathlib import Path

import mujoco
import numpy as np

from . import dynamics as dyn
from .config import Config
from .environment import GustWind, KinematicTarget, rotor_drag_force
from .estimation import ChaserKF, TargetKF
from .planner import ScpNmpc

SCENE = Path(__file__).resolve().parent.parent / "scene.xml"


def load_model():
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    return model, mujoco.MjData(model)


def thrust_limit(model, mass: float) -> float:
    """Max collective-thrust acceleration the actuator can produce [m/s^2]. [sync_paper 1.8]"""
    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "body_thrust")
    return float(model.actuator_ctrlrange[aid, 1] / mass)


def run_episode(cfg: Config, seed: int = 0, model=None, data=None, viewer=None, draw=None,
                realtime: bool = False, verbose: bool = False, paused=lambda: False) -> dict:
    """Run one episode. Pass the (model, data) a viewer was opened on to watch it live."""
    rng = np.random.default_rng(seed)
    if model is None:
        model, data = load_model()
    chaser_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cf2")
    target_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_cf2")
    mocap_id = model.body_mocapid[target_body]                      # [sync_paper 1.14]
    mass = float(model.body_mass[chaser_id])
    if cfg.u_max is None:
        cfg = cfg.with_(u_max=thrust_limit(model, mass))
    ctrl_max = model.actuator_ctrlrange[0, 1]

    n_app = cfg.arr("n_app") / np.linalg.norm(cfg.arr("n_app"))
    planner = ScpNmpc(cfg)
    wind = GustWind(cfg, rng)
    target = KinematicTarget(cfg)
    kf_t = TargetKF(cfg, target.p, target.v_base)
    kf_c = ChaserKF(cfg, cfg.arr("p_chaser0"))

    data.qpos[0:3] = cfg.p_chaser0
    data.mocap_pos[mocap_id] = target.p
    mujoco.mj_forward(model, data)

    h = model.opt.timestep
    steps_per_nmpc = int(round(cfg.dt / h))
    u_cmd = np.array([0.0, 0.0, cfg.g])
    phase, hold, t_capture, success = 0, 0.0, None, False
    log = {k: [] for k in ["t", "p", "v", "p_hat", "v_hat", "d_hat", "pT", "vT", "pT_hat", "vT_hat",
                           "att", "u", "phase", "wind", "plan_wall", "plan_solver", "plan_iters",
                           "plan_accepted", "plan_conv", "plan_trust", "plan_nu", "plan_cost", "plan_status"]}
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
        data.mocap_pos[mocap_id] = target.p
        R_body = data.xmat[chaser_id].reshape(3, 3)
        data.qfrc_applied[0:3] = rotor_drag_force(cfg, R_body, data.qvel[0:3], w)

        roll, pitch, yaw = dyn.euler_from_quat(data.qpos[3:7])

        # ---------------- NMPC outer loop
        if step % steps_per_nmpc == 0:
            kf_t.predict()
            kf_t.update(target.p + rng.normal(0.0, cfg.meas_noise_std, 3))
            kf_c.predict(dyn.thrust_acceleration(u_cmd, cfg.g))
            kf_c.update(data.qpos[0:3] + rng.normal(0.0, cfg.meas_noise_std, 3))

            x0 = np.r_[kf_c.x[0:6], roll, pitch, u_cmd[2], kf_c.x[6:9]]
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
                        pT=target.p.copy(), vT=target.v.copy(), pT_hat=kf_t.x[0:3].copy(),
                        vT_hat=kf_t.x[3:6].copy(), att=np.array([roll, pitch, yaw]), u=u_cmd.copy(),
                        phase=phase, wind=w.copy(), plan_wall=info.wall_time, plan_solver=info.solver_time,
                        plan_iters=info.iters, plan_accepted=info.accepted, plan_conv=info.converged,
                        plan_trust=info.trust_radius, plan_nu=info.max_nu, plan_cost=info.cost,
                        plan_status=info.status)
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
                      f"solver={1e3*info.solver_time:5.1f}ms it={info.iters} {info.status}")

        # ---------------- inner attitude loop (PD on angle error, rate damping)
        om = data.qvel[3:6]
        tau_r = cfg.kp_att * (u_cmd[0] - roll) - cfg.kd_att * om[0]
        tau_p = cfg.kp_att * (u_cmd[1] - pitch) - cfg.kd_att * om[1]
        tau_y = cfg.kp_yaw * (0.0 - yaw) - cfg.kd_yaw * om[2]
        data.ctrl[0] = np.clip(mass * u_cmd[2], 0.0, ctrl_max)
        data.ctrl[1], data.ctrl[2], data.ctrl[3] = -tau_r, -tau_p, -tau_y
        mujoco.mj_step(model, data)
        step += 1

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
    out["meta"] = dict(seed=seed, success=success, t_capture=t_capture,
                       t_end=float(data.time), cfg=cfg, n_app=n_app)
    return out
