"""Episode metrics, all computed from ground truth. [sync_paper 1.9, 1.10, 1.12]

control_energy  E = sum_k ||a_cmd,k - g e3||^2 dt   -- net commanded acceleration beyond
                hover, in (m/s^2)^2 s. The paper's E = sum ||u||^2 dt mixes rad^2 with
                (m/s^2)^2 and is dominated by the constant hover thrust (g^2 ~ 96 per step),
                so it cannot reproduce the reported values (~1.2).
peak_cone_violation  max over Phase-1 samples of (approach angle - cone half-angle)^+,
                the angle measured at the cone apex (r_capture/tan(theta) behind the port).
"""
from __future__ import annotations

import numpy as np

from . import dynamics as dyn


def episode_metrics(log: dict) -> dict:
    m = log["meta"]
    cfg = m["cfg"]
    n_app = m["n_app"]
    p, v, pT, vT, u, ph = log["p"], log["v"], log["pT"], log["vT"], log["u"], log["phase"]
    port = pT - n_app * cfg.d_port
    dist_port = np.linalg.norm(p - port, axis=1)
    rel = p - (port + n_app * cfg.d_apex)
    ang = np.degrees(np.arccos(np.clip((-rel @ n_app) / np.maximum(np.linalg.norm(rel, axis=1), 1e-9), -1, 1)))
    viol = np.maximum(ang[ph == 1] - cfg.cone_half_angle_deg, 0.0)
    acc = np.array([dyn.thrust_acceleration(ui, cfg.g) for ui in u])
    rsum = cfg.r_chaser + cfg.r_target
    obs_clear = np.linalg.norm(p - cfg.arr("p_obs"), axis=1)
    last = -1
    t_cap = m["t_capture"] if m["success"] else np.inf
    pre = log["t"] < t_cap - 1e-9
    if not pre.any():
        pre[:] = True
    return dict(
        seed=m["seed"],
        success=bool(m["success"]),
        t_capture=m["t_capture"] if m["success"] else np.nan,
        t_end=m["t_end"],
        final_err_port=float(dist_port[last]),
        final_rel_speed=float(np.linalg.norm(v[last] - vT[last])),
        peak_cone_violation_deg=float(viol.max()) if viol.size else 0.0,
        min_obstacle_dist=float(obs_clear.min()),
        obstacle_breach=bool(obs_clear.min() < cfg.r_obs + cfg.r_safe - 1e-3),
        min_alpha=float(np.min(np.linalg.norm(p - pT, axis=1)) / rsum),
        # alpha ~ 1 at capture is the intended contact; before capture it would be a collision
        min_alpha_precapture=float(np.min(np.linalg.norm((p - pT)[pre], axis=1)) / rsum),
        control_energy=float(np.sum(np.sum(acc**2, axis=1)) * cfg.dt),
        thrust_at_limit_frac=float(np.mean(u[:, 2] >= cfg.u_max - 1e-3)),
        peak_speed=float(np.linalg.norm(v, axis=1).max()),
        plan_wall_ms_mean=float(1e3 * log["plan_wall"].mean()),
        plan_wall_ms_p95=float(1e3 * np.percentile(log["plan_wall"], 95)),
        plan_solver_ms_mean=float(1e3 * log["plan_solver"].mean()),
        solver_ms_per_iter=float(1e3 * log["plan_solver"].sum() / max(log["plan_iters"].sum(), 1)),
        scp_iters_mean=float(log["plan_iters"].mean()),
        scp_converged_frac=float(log["plan_conv"].mean()),
        max_defect=float(np.nanmax(log["plan_nu"])),
        target_est_err_mean=float(np.linalg.norm(log["pT_hat"] - pT, axis=1).mean()),
        chaser_est_err_mean=float(np.linalg.norm(log["p_hat"] - p, axis=1).mean()),
        wind_rms=float(np.sqrt(np.mean(np.sum(log["wind"]**2, axis=1)))),
    )
