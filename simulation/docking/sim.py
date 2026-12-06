"""Closed-loop MuJoCo simulation: NMPC (10 Hz) + estimator (100 Hz) + attitude loop (500 Hz)
on the CF2 model.

Category 3 [sync_paper Part III] adds, each behind a Config switch (CAT2_METHODS turns all
of them off and reproduces Category 2 bit-for-bit):
  * per-motor CF2.1 actuation (cf2.xml motor1..4) and the stock firmware PID inner loop
    (crazyflie.py) [3.1, 3.2];
  * a free-flying target under its own controller, with attitude; the port is fixed to its
    body (scene_quad_target.xml, environment.QuadTarget) [3.3]; downwash on it [3.4];
  * motion-capture latency and burst dropouts, command latency, and the model-based
    prediction of x0 over the latency (sensing.py) [3.5, 3.6];
  * the geofence and the safety supervisor (safety.py) [3.7].

Plant (cf2.xml / scene.xml): rigid body, first-order motor lag on the collective thrust
(tau = 0.05 s), quadratic body drag (MuJoCo fluid model, relative to the wind) plus linear
rotor drag, a kinematic target that drifts with the wind, and a physical (colliding)
obstacle. [sync_paper 1.6-1.8, 2.1, 2.11]

Sensors [sync_paper 2.6]: position of both vehicles (motion capture, 100 Hz), the chaser's
accelerometer and gyro (500 Hz) and its onboard attitude estimate (500 Hz), all with
additive noise (Config). The controller never reads ground truth; it is logged for the
metrics only, and docking success (Eq. 20) is evaluated on it. [sync_paper 1.12, 1.13]

Category 4 [sync_paper Part IV] splits the loop into the world (plant.py: vehicles, sensors,
firmware) and the ground-station controller (ground_station.py), which is the code that runs on
the PC in an experiment (flight/). This file only wires them together, applies the network
delays and logs ground truth.

Runs headless by default (for Monte-Carlo); pass `viewer` (a mujoco.viewer handle) and
`draw` to watch it live.
"""
from __future__ import annotations

import time

import mujoco  # noqa: F401  (re-exported for callers)
import numpy as np

from .config import Config
from .ground_station import GroundStation
from .plant import (ROOT, SCENE, SCENE_QUAD, Plant, _euler_zyx, _skew_exp, _vee_err,  # noqa: F401
                    actuator_gear, attitude_torque, load_model, target_motor_xy, thrust_limit)
from .safety import DOCK
from .sensing import DelayLine

FALLBACK_CODES = {"none": 0, "shift": 1, "trim": 2}
LOG_KEYS = ["t", "p", "v", "p_hat", "v_hat", "d_hat", "aT_hat", "pT", "vT", "pT_hat", "vT_hat", "att", "u",
            "phase", "wind", "plan_wall", "plan_solver", "plan_iters", "plan_accepted", "plan_conv",
            "plan_trust", "plan_nu", "plan_cost", "plan_status", "plan_fallback", "plan_normal_fb",
            "plan_trim_clipped", "port", "vport", "attT", "mode", "dw_force", "lost_c", "lost_t", "u_app",
            "nT", "b3", "b3T", "yaw_err"]


def run_episode(cfg: Config, seed: int = 0, model=None, data=None, viewer=None, draw=None,
                realtime: bool = False, verbose: bool = False, paused=lambda: False,
                controller=None) -> dict:
    """Run one episode. Pass the (model, data) a viewer was opened on to watch it live.
    controller: a baseline (baselines.py) in place of the SCP-NMPC."""
    plant = Plant(cfg, seed, model, data)
    cfg = plant.cfg                                   # with u_max derived from the actuator
    n_app = cfg.arr("n_app") / np.linalg.norm(cfg.arr("n_app"))
    legacy = cfg.estimator == "legacy"
    if isinstance(controller, type):                 # a baseline class: build it for cfg
        controller = controller(cfg)
    plant.setup()
    if legacy:
        gs = GroundStation(cfg, plant.h, legacy_init=(plant.target.p, plant.target.v_base), controller=controller)
    else:
        zt0, zc0 = plant.initial_fixes()
        gs = GroundStation(cfg, plant.h, zt0, zc0, controller=controller)
    plant.start()
    planner, target, data = gs.planner, plant.target, plant.data

    steps_per_nmpc = int(round(cfg.dt / plant.h))
    steps_per_est = int(round(cfg.est_dt / plant.h))
    delay = DelayLine(int(round(cfg.mocap_delay / cfg.est_dt)))      # motion capture -> PC
    hold, t_capture, success = 0.0, None, False
    log = {k: [] for k in LOG_KEYS}
    plan_hist = []
    step = 0
    sp_app = gs.sp

    while data.time < cfg.t_max - 1e-9:
        t_step = time.perf_counter()
        if viewer is not None and paused():
            if not viewer.is_running():
                break
            viewer.sync()
            time.sleep(0.01)
            continue
        plant.environment(step, steps_per_est)
        plant.sense()
        # ---------------- ground-station estimation (100 Hz) [sync_paper 2.6, 3.5, 3.6]
        if not legacy and step % steps_per_est == 0:
            gs.on_frame(delay.push(plant.frame(step)))       # the frame that arrives now
        plant.accumulate()

        # ---------------- NMPC outer loop (10 Hz)
        if step % steps_per_nmpc == 0:
            if legacy:
                zt, zc = plant.legacy_measurements()
                from .dynamics import tilt_from_R
                gs.step(data.time, step, legacy_meas=(zt, zc, tilt_from_R(plant.R_hat)), verbose=verbose)
            else:
                gs.step(data.time, step, verbose=verbose)
            info, mode, phase = gs.info, gs.mode, gs.phase
            plan = planner.plan()          # None in BLIND (no plan until the position returns)
            plan_hist.append(plan[:, 0:3].copy() if plan is not None else np.full((cfg.N + 1, 3), np.nan))

            # ---------------- ground truth: body-fixed port of the target
            port, v_port, R_Tt = plant.port_truth(n_app)
            R_true = plant.R_true
            kf_c, kf_t = gs.kf_c, gs.kf_t
            yaw_c = _euler_zyx(R_true)[2]
            yaw_err = float(np.degrees(abs((yaw_c - _euler_zyx(R_Tt)[2] - np.radians(cfg.yaw_offset_deg)
                                            + np.pi) % (2 * np.pi) - np.pi)))
            # ---------------- log (NMPC rate)
            vals = dict(t=data.time, p=data.qpos[0:3].copy(), v=data.qvel[0:3].copy(),
                        p_hat=kf_c.x[0:3].copy(), v_hat=kf_c.x[3:6].copy(), d_hat=kf_c.x[6:9].copy(),
                        aT_hat=gs.aT0, pT=target.p.copy(), vT=target.v.copy(), pT_hat=kf_t.x[0:3].copy(),
                        vT_hat=kf_t.x[3:6].copy(), att=np.array(_euler_zyx(R_true)), u=gs.u_cmd.copy(),
                        phase=phase, wind=plant.w.copy(), plan_wall=info.wall_time, plan_solver=info.solver_time,
                        plan_iters=info.iters, plan_accepted=info.accepted, plan_conv=info.converged,
                        plan_trust=info.trust_radius, plan_nu=info.max_nu, plan_cost=info.cost,
                        plan_status=info.status, plan_fallback=FALLBACK_CODES[info.fallback],
                        plan_normal_fb=info.normal_fallbacks, plan_trim_clipped=info.trim_clipped,
                        port=port, vport=v_port, attT=np.array(_euler_zyx(R_Tt)), mode=mode,
                        dw_force=float(np.linalg.norm(plant.F_dw)), lost_c=data.time - gs.t_fix_c,
                        lost_t=data.time - gs.t_fix_t, u_app=np.asarray(sp_app[0:3], float), nT=R_Tt @ n_app,
                        b3=R_true[:, 2].copy(), b3T=R_Tt[:, 2].copy(), yaw_err=yaw_err)
            for k, val in vals.items():
                log[k].append(val)

            # ---------------- docking success on ground truth (Eq. 20; yaw with yaw_align [4.9])
            e_p = np.linalg.norm(data.qpos[0:3] - port)
            e_v = np.linalg.norm(data.qvel[0:3] - v_port)
            yaw_ok = (not cfg.yaw_align) or yaw_err <= cfg.eps_yaw_deg
            if mode == DOCK and phase == 1 and e_p <= cfg.eps_p and e_v <= cfg.eps_v and yaw_ok:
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

        # ---------------- command latency: the on-board setpoint [3.5]
        sp_app = gs.sp_at(step)
        plant.actuate(sp_app)
        step += 1

        if viewer is not None:
            if not viewer.is_running():
                break
            if draw is not None:
                with viewer.lock():
                    draw(viewer, log, planner, target, cfg)
            viewer.sync()
            if realtime:
                dt_left = plant.h - (time.perf_counter() - t_step)
                if dt_left > 0:
                    time.sleep(dt_left)

    out = {k: np.asarray(v) for k, v in log.items()}
    out["plans"] = np.asarray(plan_hist)
    sup = gs.sup
    out["meta"] = dict(seed=seed, success=success, t_capture=t_capture, contact=plant.contact,
                       target_grounded=plant.target_grounded, t_end=float(data.time), cfg=cfg, n_app=n_app,
                       supervisor_events=list(sup.events) if sup is not None else [],
                       n_aborts=sup.n_aborts if sup is not None else 0,
                       motor_sat_frac=plant.sat_steps / max(step, 1), dw_peak=plant.dw_peak)
    return out
