"""Per-episode publication plots (same figure set as the AIM 2026 paper, Fig. 3), drawn from
GROUND-TRUTH states; estimates appear only in the estimation-error plot. [sync_paper 1.12]"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

STYLE = {
    "font.family": "serif", "font.size": 12, "axes.labelsize": 13, "xtick.labelsize": 11,
    "ytick.labelsize": 11, "legend.fontsize": 10, "lines.linewidth": 2, "axes.grid": True,
    "grid.alpha": 0.4, "grid.color": "#b0b0b0",
}
SINGLE_COL = (4.0, 3.2)


def _save(fig, out: Path, name: str):
    fig.tight_layout()
    fig.savefig(out / name, dpi=300, bbox_inches="tight")
    plt.close(fig)


def episode_plots(log: dict, out_dir: str | Path) -> Path:
    mpl.rcParams.update(STYLE)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    m = log["meta"]
    cfg, n_app = m["cfg"], m["n_app"]
    t, p, v, pT, u, ph = log["t"], log["p"], log["v"], log["pT"], log["u"], log["phase"]
    if "port" in log:     # body-fixed port and axis of the target [sync_paper 3.3]
        port, nT = log["port"], log["nT"]
    else:
        port, nT = pT - n_app * cfg.d_port, np.tile(n_app, (len(t), 1))
    apex = port + nT * cfg.d_apex
    t_dock = m["t_capture"] if m["success"] else None

    # 0. estimation error
    fig, ax = plt.subplots(figsize=SINGLE_COL)
    ax.plot(t, np.linalg.norm(log["pT_hat"] - pT, axis=1), "k-", label=r"target $\|p_T-\hat p_T\|$")
    ax.plot(t, np.linalg.norm(log["p_hat"] - p, axis=1), "b--", lw=1.5, label=r"chaser $\|p_C-\hat p_C\|$")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Estimation error (m)"); ax.legend()
    _save(fig, out, "0_estimation_error.png")

    # 1. 3D trajectory
    fig = plt.figure(figsize=(4.5, 4.5))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(*p.T, "b-", lw=3, label="Chaser (true)")
    ax.plot(*pT.T, "r-", lw=2, label="Target (true)")
    ax.plot(*p[0], "go", ms=6, label="Start")
    ax.plot(*port[-1], "r*", ms=10, label="Docking port")
    us, vs = np.mgrid[0:2 * np.pi:20j, 0:np.pi:10j]
    po = cfg.arr("p_obs")
    ax.plot_surface(po[0] + cfg.r_obs * np.cos(us) * np.sin(vs), po[1] + cfg.r_obs * np.sin(us) * np.sin(vs),
                    po[2] + cfg.r_obs * np.cos(vs), color="r", alpha=0.15, edgecolor="none")
    _cone_rays(ax, apex[-1], n_app, cfg.cone_half_angle, 0.8)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.05, 1.05))
    _save(fig, out, "1_3D_trajectory.png")

    # 2. control inputs
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(4.0, 4.5), sharex=True)
    a1.plot(t, np.degrees(u[:, 0]), "r-", label=r"Roll cmd $\phi$")
    a1.plot(t, np.degrees(u[:, 1]), "g-", label=r"Pitch cmd $\theta$")
    for s in (1, -1):
        a1.axhline(s * cfg.max_tilt_deg, color="k", ls="--", lw=1.5, label="Tilt limit" if s > 0 else None)
    a1.set_ylabel("Tilt (deg)"); a1.legend(loc="upper right")
    a2.plot(t, u[:, 2], "b-", label=r"Thrust cmd $a_T$")
    a2.axhline(cfg.u_max, color="k", ls="--", lw=1.5, label="Thrust limits")
    a2.axhline(cfg.u_min, color="k", ls="--", lw=1.5)
    a2.set_xlabel("Time (s)"); a2.set_ylabel(r"Thrust (m/s$^2$)"); a2.legend(loc="lower right")
    _save(fig, out, "2_control_inputs.png")

    # 3. speed
    fig, ax = plt.subplots(figsize=SINGLE_COL)
    ax.plot(t, np.linalg.norm(v, axis=1), color="purple", lw=2.5, label=r"$\|v_C\|_2$")
    ax.plot(t, np.linalg.norm(v - log["vT"], axis=1), color="purple", ls=":", lw=1.5, label=r"$\|v_C-v_T\|_2$")
    ax.axhline(cfg.v_max, color="k", ls="--", label=r"$V_{max}$")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Speed (m/s)"); ax.legend(loc="upper right")
    _save(fig, out, "3_velocity_norm.png")

    # 4. obstacle clearance
    d_obs = np.linalg.norm(p - po, axis=1)
    i = int(np.argmin(d_obs))
    fig, ax = plt.subplots(figsize=SINGLE_COL)
    ax.plot(t, d_obs, "r-")
    safe = cfg.r_obs + cfg.r_chaser + cfg.r_safe           # [sync_paper 2.5]
    ax.axhline(safe, color="k", lw=2.5, label=f"Safe boundary ({safe:.2f} m)")
    ax.axhline(cfg.r_obs + cfg.r_chaser, color="k", ls="--", lw=1.5,
               label=f"Hull contact ({cfg.r_obs + cfg.r_chaser:.2f} m)")
    ax.axhline(cfg.r_obs, color="k", ls=":", lw=1.5, label=f"Obstacle ({cfg.r_obs:.2f} m)")
    ax.plot(t[i], d_obs[i], "ko", ms=6, label=f"Min: {d_obs[i]:.3f} m")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Distance to obstacle (m)"); ax.legend()
    _save(fig, out, "4_obstacle_distance.png")

    # 6. approach angle (at the cone apex)
    rel = p - apex
    ang = np.degrees(np.arccos(np.clip(-np.sum(rel * nT, axis=1) / np.maximum(np.linalg.norm(rel, axis=1), 1e-9),
                                       -1, 1)))
    fig, ax = plt.subplots(figsize=SINGLE_COL)
    ax.plot(t, ang, "c-", label="Approach angle")
    ax.axhline(cfg.cone_half_angle_deg, color="r", ls="--", label=f"Cone ({cfg.cone_half_angle_deg:.0f}°)")
    if (ph == 1).any():
        ax.axvline(t[np.argmax(ph == 1)], color="gray", ls="-.", lw=1.2, label="Phase 1")
    if t_dock is not None:
        ax.axvline(t_dock, color="k", ls=":", lw=1.5, label="Capture")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Approach angle (deg)"); ax.legend(loc="upper right")
    _save(fig, out, "6_docking_cone_angle.png")

    # 8. distance to port
    fig, ax = plt.subplots(figsize=SINGLE_COL)
    ax.semilogy(t, np.maximum(np.linalg.norm(p - port, axis=1), 1e-4), "m-", lw=2.5, label="Distance to port")
    ax.axhline(cfg.eps_p, color="k", ls="--", label=rf"$\epsilon_p$ = {cfg.eps_p:.2f} m")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Distance (m)"); ax.legend()
    _save(fig, out, "8_distance_to_port.png")

    # 9. solver metrics
    k = np.arange(1, len(t) + 1)
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(4.0, 6.0), sharex=True)
    a1.plot(k, 1e3 * log["plan_wall"], "m-", label="NMPC step (wall)")
    a1.plot(k, 1e3 * log["plan_solver"], "b-", lw=1.2, label="Clarabel")
    a1.axhline(1e3 * cfg.dt, color="k", ls="--", lw=1.2, label="Real-time budget")
    a1.set_ylabel("Time (ms)"); a1.legend(fontsize=8)
    a2.semilogy(k, np.maximum(log["plan_nu"], 1e-12), "c-")
    a2.set_ylabel("Max defect")
    a3.plot(k, log["plan_trust"], "y-")
    a3.set_xlabel("NMPC step"); a3.set_ylabel("Trust radius")
    _save(fig, out, "9_solver_metrics.png")

    # 10. Category 3: target attitude, downwash, motion-capture gaps, supervisor mode
    if "attT" in log:
        fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(4.5, 6.0), sharex=True)
        a1.plot(t, np.degrees(log["attT"][:, 0]), "r-", lw=1.5, label="target roll")
        a1.plot(t, np.degrees(log["attT"][:, 1]), "g-", lw=1.5, label="target pitch")
        a1.set_ylabel("Angle (deg)"); a1.legend(fontsize=8)
        a2.plot(t, 1e3 * log["dw_force"] / 9.81, "b-", lw=1.5, label="downwash on target")
        a2.set_ylabel("Force (g)"); a2.legend(fontsize=8)
        a3.step(t, log["mode"], "k-", where="post", label="supervisor (0 dock, 1 abort, 2 give up, 3 blind)")
        a3.plot(t, 10 * log["lost_c"], "m:", lw=1.2, label="chaser fix age x10 (s)")
        a3.set_xlabel("Time (s)"); a3.set_ylabel("Mode"); a3.legend(fontsize=7)
        _save(fig, out, "10_real_world.png")
    return out


def _cone_rays(ax, apex, n_app, half_angle, length, n=8):
    from .config import docking_frame
    R = docking_frame(n_app)
    for a in np.linspace(0, 2 * np.pi, n, endpoint=False):
        d = R @ np.array([np.sin(half_angle) * np.cos(a), np.sin(half_angle) * np.sin(a), np.cos(half_angle)])
        end = apex + length * d
        ax.plot([apex[0], end[0]], [apex[1], end[1]], [apex[2], end[2]], "c-", alpha=0.6, lw=1)
