"""Episode metrics, all computed from ground truth. [sync_paper 1.9, 1.10, 1.12]

control_energy  E = sum_k ||a_cmd,k - g e3||^2 dt   -- net commanded acceleration beyond
                hover, in (m/s^2)^2 s. The paper's E = sum ||u||^2 dt mixes rad^2 with
                (m/s^2)^2 and is dominated by the constant hover thrust (g^2 ~ 96 per step),
                so it cannot reproduce the reported values (~1.2).
obstacle_breach  the chaser hull (sphere r_C) intersects the obstacle (centre distance < R_o + r_C);
obstacle_margin_violation  the centre distance < R_o + r_C + r_safe (the planner's constraint).
contact_*        a physical MuJoCo contact between the chaser and the obstacle / target before
                 capture (the target contact at capture is the intended dock). [2.11]
solver_*_frac    final subproblem status of a step: Clarabel "optimal_inaccurate" (accepted) /
                 any non-optimal status (rejected, infeasible, solver error).
normal_fallback_count / trim_clipped_frac  the two other fallbacks of the planner (see
                 planner.py): undefined separating normal; wind trim clipped to the limits.
fallback_frac    fraction of NMPC steps that used a fallback input (no accepted SCP iterate). [2.10]
peak_cone_violation  max over Phase-1 samples of (approach angle - cone half-angle)^+,
                the angle measured at the cone apex (r_capture/tan(theta) behind the port).

Category 3 [sync_paper 3.x]: the port, its velocity and the docking axis are those of the
target body (logged by sim.py; world-fixed for the kinematic target, as before).
unsafe_event    any of: physical (MuJoCo mesh) contact with the obstacle or, before capture,
                the target; chaser hull sphere inside the obstacle; chaser/target hull spheres
                overlapping before capture (hull_overlap, alpha < 1: conservative, the spheres
                (r = 0.1 m) are ~2x the CF2's size); chaser below 0.1 m; chaser more than
                geofence_margin beyond the fence (left_geofence; geofence_excess in m).
outcome         "docked" | "unsafe" | "safe_abort" (supervisor aborted, no unsafe event) |
                "timeout" (no dock, no abort, no unsafe event).
rel_tilt_capture_deg  angle between the chaser's and the target's body z at the end of a
                successful episode (the docking mechanism must tolerate it).
"""
from __future__ import annotations

import numpy as np

from . import dynamics as dyn


def episode_metrics(log: dict) -> dict:
    m = log["meta"]
    cfg = m["cfg"]
    n_app = m["n_app"]
    p, v, pT, vT, u, ph = log["p"], log["v"], log["pT"], log["vT"], log["u"], log["phase"]
    if "port" in log:          # body-fixed port and axis of the target [3.3]
        port, vport, nT = log["port"], log["vport"], log["nT"]
    else:
        port, vport, nT = pT - n_app * cfg.d_port, vT, np.tile(n_app, (len(p), 1))
    dist_port = np.linalg.norm(p - port, axis=1)
    rel = p - (port + nT * cfg.d_apex)
    ang = np.degrees(np.arccos(np.clip(-np.sum(rel * nT, axis=1) / np.maximum(np.linalg.norm(rel, axis=1), 1e-9),
                                       -1, 1)))
    docking = (ph == 1) & (log["mode"] == 0) if "mode" in log else ph == 1   # cone off while aborting
    viol = np.maximum(ang[docking] - cfg.cone_half_angle_deg, 0.0)
    acc = dyn.thrust_acc(u, cfg.g)
    rsum = cfg.r_chaser + cfg.r_target
    obs_clear = np.linalg.norm(p - cfg.arr("p_obs"), axis=1)
    last = -1
    t_cap = m["t_capture"] if m["success"] else np.inf
    pre = log["t"] < t_cap - 1e-9
    if not pre.any():
        pre[:] = True
    contact_pre = m["contact"]["target"] is not None and m["contact"]["target"] < t_cap - 1e-9
    min_alpha_pre = float(np.min(np.linalg.norm((p - pT)[pre], axis=1)) / rsum)
    from .safety import fence_excess
    excess = max(fence_excess(cfg.geofence, q) for q in p) if cfg.geofence is not None else 0.0
    out_fence = bool(excess > cfg.geofence_margin)           # beyond the fence margin: arena wall
    contact = bool(m["contact"]["obstacle"] is not None or contact_pre)
    unsafe = bool(contact or obs_clear.min() < cfg.r_obs + cfg.r_chaser
                  or min_alpha_pre < 1.0 or p[:, 2].min() < 0.1 or out_fence)
    n_ab = m.get("n_aborts", 0)
    outcome = "docked" if m["success"] and not unsafe else "unsafe" if unsafe else \
        "safe_abort" if n_ab > 0 else "timeout"
    rel_tilt = (float(np.degrees(np.arccos(np.clip(log["b3"][last] @ log["b3T"][last], -1, 1))))
                if "b3" in log and m["success"] else np.nan)
    cat3 = dict(
        outcome=outcome, unsafe_event=unsafe, physical_contact=contact, hull_overlap=bool(min_alpha_pre < 1.0),
        left_geofence=out_fence, geofence_excess=float(excess), n_aborts=n_ab,
        abort_triggers=";".join(e[2] for e in m.get("supervisor_events", []) if e[1] in ("abort", "give_up", "blind")),
        gave_up=any(e[1] == "give_up" for e in m.get("supervisor_events", [])),
        motor_sat_frac=float(m.get("motor_sat_frac", 0.0)), downwash_peak_N=float(m.get("dw_peak", 0.0)),
        target_tilt_peak_deg=float(np.degrees(np.arccos(np.clip(log["b3T"][:, 2], -1, 1))).max()) if "b3T" in log else 0.0,
        rel_tilt_capture_deg=rel_tilt,
        mocap_gap_max=float(max(log["lost_c"].max(), log["lost_t"].max())) if "lost_c" in log else 0.0,
        # Category 4: chaser-target yaw error at the end [4.9]; target-prediction error [4.6]
        yaw_err_capture_deg=float(log["yaw_err"][last]) if "yaw_err" in log else np.nan,
    )
    return cat3 | dict(
        seed=m["seed"],
        success=bool(m["success"]),
        t_capture=m["t_capture"] if m["success"] else np.nan,
        t_end=m["t_end"],
        final_err_port=float(dist_port[last]),
        final_rel_speed=float(np.linalg.norm(v[last] - vport[last])),
        peak_cone_violation_deg=float(viol.max()) if viol.size else 0.0,
        min_obstacle_dist=float(obs_clear.min()),
        obstacle_breach=bool(obs_clear.min() < cfg.r_obs + cfg.r_chaser),
        obstacle_margin_violation=bool(obs_clear.min() < cfg.r_obs + cfg.r_chaser + cfg.r_safe - 1e-3),
        contact_obstacle=m["contact"]["obstacle"] is not None,
        contact_target_precapture=contact_pre,
        success_collision_free=bool(m["success"] and m["contact"]["obstacle"] is None
                                    and (m["contact"]["target"] is None or m["contact"]["target"] >= t_cap - 1e-9)),
        min_alpha=float(np.min(np.linalg.norm(p - pT, axis=1)) / rsum),
        # alpha ~ 1 at capture is the intended contact; before capture it would be a collision
        min_alpha_precapture=min_alpha_pre,
        control_energy=float(np.sum(np.sum(acc**2, axis=1)) * cfg.dt),
        thrust_at_limit_frac=float(np.mean(u[:, 2] >= cfg.u_max - 1e-3)),
        peak_speed=float(np.linalg.norm(v, axis=1).max()),
        min_chaser_z=float(p[:, 2].min()),
        peak_yaw_deg=float(np.degrees(np.abs(log["att"][:, 2]).max())),
        target_grounded=m["target_grounded"] is not None,
        plan_wall_ms_mean=float(1e3 * log["plan_wall"].mean()),
        plan_wall_ms_p95=float(1e3 * np.percentile(log["plan_wall"], 95)),
        plan_solver_ms_mean=float(1e3 * log["plan_solver"].mean()),
        solver_ms_per_iter=float(1e3 * log["plan_solver"].sum() / max(log["plan_iters"].sum(), 1)),
        scp_iters_mean=float(log["plan_iters"].mean()),
        scp_converged_frac=float(log["plan_conv"].mean()),
        max_defect=float(np.nanmax(log["plan_nu"])),
        fallback_frac=float(np.mean(log["plan_fallback"] > 0)),
        fallback_trim_frac=float(np.mean(log["plan_fallback"] == 2)),
        normal_fallback_count=int(np.sum(log["plan_normal_fb"])),
        trim_clipped_frac=float(np.mean(log["plan_trim_clipped"])),
        solver_inaccurate_frac=float(np.mean(log["plan_status"] == "optimal_inaccurate")),
        solver_failed_frac=float(np.mean(~np.isin(log["plan_status"], ["optimal", "optimal_inaccurate"]))),
        target_est_err_mean=float(np.linalg.norm(log["pT_hat"] - pT, axis=1).mean()),
        chaser_est_err_mean=float(np.linalg.norm(log["p_hat"] - p, axis=1).mean()),
        chaser_vel_err_mean=float(np.linalg.norm(log["v_hat"] - v, axis=1).mean()),
        target_vel_err_mean=float(np.linalg.norm(log["vT_hat"] - vT, axis=1).mean()),
        d_hat_peak=float(np.linalg.norm(log["d_hat"], axis=1).max()),
        wind_rms=float(np.sqrt(np.mean(np.sum(log["wind"]**2, axis=1)))),
    )
