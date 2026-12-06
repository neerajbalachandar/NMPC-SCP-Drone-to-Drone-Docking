"""Seeded Monte-Carlo experiments (paper Table II, Fig. 5), computed from simulation data.

  python run_experiments.py --sweep cases --trials 10        # Case 1 + Case 2
  python run_experiments.py --sweep cone  --trials 10        # Fig. 5: cone half-angle
  python run_experiments.py --sweep wind  --trials 10        # Table II: wind gust sigma
  python run_experiments.py --sweep all   --trials 10 --workers 10
  python run_experiments.py --sweep robust --trials 10 --preset legacy --tag legacy_robust
  python run_experiments.py --sweep robust --set estimator='"legacy"' --tag abl_estimator
  python run_experiments.py --sweep cat3_ladder --trials 10      # Category 3, one change at a time
  python run_experiments.py --sweep robust --preset cat2 --tag cat2_plant   # Category-2 code

Outputs, per sweep, in --out/<tag or sweep>/: runs.csv (one row per episode), summary.md
(mean +- std per level), and a summary plot. Trial i uses seed i, so every number is
reproducible.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one core per episode
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import ast  # noqa: E402
import csv  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from docking import CASES, episode_metrics, run_episode  # noqa: E402
from docking.baselines import BASELINE_DT, CONTROLLERS, LMPC, RTI  # noqa: E402
from docking.config import CAT2_METHODS, CAT3_METHODS, LEGACY_METHODS  # noqa: E402

SWEEPS = {
    "cases": [("static", {}), ("linear", {})],
    "cone": [("static", {"cone_half_angle_deg": a}) for a in (10.0, 20.0, 30.0, 40.0)],
    "wind": [("static", {"wind_sigma": s}) for s in (0.1, 0.3, 0.5, 1.0, 1.5, 2.0)],
    # the ablation grid of sync_paper.md section 2: nominal, Case 2 and two gust levels
    "robust": [("static", {"wind_sigma": 0.1}), ("linear", {"wind_sigma": 0.1}),
               ("static", {"wind_sigma": 0.5}), ("static", {"wind_sigma": 1.0})],
}
_C2 = CAT2_METHODS
# Category 3 [sync_paper Part III]: the Category-2 code plus one more real-world element per
# rung (cumulative), and each element alone on the Category-2 code ("only_*").
_RUNGS = [
    ("V1_motors", dict(plant_actuation="motors")),
    ("V2_cf_pid", dict(attitude_ctrl="cf_pid", tau_rp=0.15)),
    ("V3_quad_target", dict(target_model="quad", port_on_target_body=True)),
    ("V4_downwash", dict(downwash=True)),
    ("V5_latency", dict(mocap_delay=0.01, cmd_delay=0.08, latency_comp=True)),
    ("V6_dropouts", dict(dropout_rate=0.05)),
    ("V7_supervisor", dict(supervisor=True, geofence=(-3.5, 3.5, -2.5, 2.5, 2.5))),
]
_GRID = [("static", {"wind_sigma": 0.1}), ("linear", {"wind_sigma": 0.1}),
         ("static", {"wind_sigma": 0.5}), ("static", {"wind_sigma": 1.0})]


def _ladder():
    out, acc = [], dict(_C2)
    for case, g in _GRID:
        out.append((case, {**_C2, **g}, f"V0_cat2 {case} wind_sigma={g['wind_sigma']}"))
    for name, ov in _RUNGS:
        acc = {**acc, **ov}
        for case, g in _GRID:
            out.append((case, {**acc, **g}, f"{name} {case} wind_sigma={g['wind_sigma']}"))
    return out


def _only():
    base = {**_C2, **_RUNGS[0][1], **_RUNGS[1][1]}           # motors + firmware PID (needs motors)
    rungs = [("only_quad_target", _RUNGS[2][1]), ("only_latency", _RUNGS[4][1]), ("only_dropouts", _RUNGS[5][1]),
             ("only_supervisor", _RUNGS[6][1])]
    out = []
    for name, ov in [("only_motors", _RUNGS[0][1])]:
        out += [(case, {**_C2, **ov, **g}, f"{name} {case} wind_sigma={g['wind_sigma']}") for case, g in _GRID]
    out += [(case, {**_C2, **base, **g}, f"only_motors_cf_pid {case} wind_sigma={g['wind_sigma']}") for case, g in _GRID]
    for name, ov in rungs:
        out += [(case, {**base, **ov, **g}, f"{name} {case} wind_sigma={g['wind_sigma']}") for case, g in _GRID]
    return out


SWEEPS.update({
    "cat3_ladder": _ladder(),
    "cat3_only": _only(),
    # downwash strength = chaser thrust / CF2 thrust (the size of the chaser), full Cat-3 stack
    "downwash": [(c, {"downwash_chaser_scale": k, "wind_sigma": s}, f"downwash_chaser_scale={k} {c} wind_sigma={s}")
                 for k in (0.0, 0.25, 0.5, 0.75, 1.0) for c, s in (("static", 0.1), ("static", 0.5))],
    "latency": [("static", {"cmd_delay": d, "latency_comp": lc, "wind_sigma": 0.5},
                 f"cmd_delay={d} latency_comp={lc}") for d in (0.0, 0.04, 0.08, 0.12, 0.16) for lc in (True, False)],
    "dropout": [("static", {"dropout_rate": r, "dropout_burst": b, "wind_sigma": 0.5},
                 f"dropout_rate={r} dropout_burst={b}") for r, b in ((0.0, 5.0), (0.05, 5.0), (0.1, 5.0),
                                                                    (0.2, 5.0), (0.05, 20.0), (0.1, 40.0))],
    # model mismatch: the controller assumes the nominal CF2 (27 g, nominal motors, tau_rp 0.15)
    "mismatch": [("static", {**ov, "wind_sigma": 0.5}, lab) for lab, ov in (
        ("nominal", {}), ("mass +10 %", {"plant_mass_scale": 1.1}), ("mass +20 %", {"plant_mass_scale": 1.2}),
        ("thrust -10 %", {"plant_thrust_scale": 0.9}), ("planner tau_rp=0.10", {"tau_rp": 0.10}),
        ("planner tau_rp=0.20", {"tau_rp": 0.20}), ("planner drag_model=0", {"drag_model": (0.0, 0.0, 0.0)}))],
    # supervisor stress tests (full stack): the target loses power; long motion-capture outages
    "stress": [(c, ov, lab) for lab, c, ov in (
        ("target power loss at 3 s", "static", {"target_fail_time": 3.0}),
        ("target power loss at 4 s", "static", {"target_fail_time": 4.0}),
        ("mocap outages 10 % x 0.4 s", "static", {"dropout_rate": 0.1, "dropout_burst": 40.0}),
        ("mocap outages 20 % x 0.6 s", "static", {"dropout_rate": 0.2, "dropout_burst": 60.0}),
        ("same, no supervisor", "static", {"dropout_rate": 0.2, "dropout_burst": 60.0, "supervisor": False}),
        ("target power loss, no supervisor", "static", {"target_fail_time": 3.0, "supervisor": False}))],
})
# Category 4 [sync_paper Part IV]
_K0 = dict(yaw_mode="rate", k_yaw=0.0)            # yaw never corrected (cflib yaw rate 0): worst case
_BASE_GRID = [("static", 0.1), ("linear", 0.1), ("static", 0.5)]
_MANOEUVRE = [("circle", "static"), ("weave", "linear")]
SWEEPS.update({
    # [4.1] the firmware flies roll/pitch in its own yaw frame
    "yaw_frame": [("static", {**_K0, "chaser_yaw0_deg": y, "yaw_frame_comp": comp},
                   f"yaw0={y:g}deg {'converted' if comp else 'NOT_converted'}")
                  for y in (0.0, 30.0, 90.0) for comp in (True, False)],
    # [4.7] baselines on the same plant, estimator, latency prediction and supervisor
    "baselines": [(c, {**ov, "wind_sigma": s}, f"{name} {c} wind_sigma={s}")
                  for name, ov in (("SCP-NMPC", {}), ("RTI_1iter", RTI), ("linear_MPC", LMPC),
                                   ("LQR", {"controller": "lqr"}), ("PID", {"controller": "pid"}))
                  for c, s in _BASE_GRID],
    # [4.6] manoeuvring target: predictor x cooperative downwash feed-forward
    "manoeuvre": [(c, {"target_motion": mo, "target_predictor": pr, "downwash_ff": ff},
                   f"{mo}_{pr}{'_ff' if ff else ''} {c} wind_sigma=0.1")
                  for mo, c in _MANOEUVRE for ff in (False, True) for pr in ("cv", "ca", "imm")],
    # [4.8] downwash feed-forward vs chaser size
    "downwash_ff": [("static", {"downwash_chaser_scale": k, "downwash_ff": ff, "wind_sigma": s},
                     f"scale={k}{'_ff' if ff else ''} static wind_sigma={s}")
                    for s in (0.1, 0.5) for k in (0.5, 0.75, 1.0) for ff in (False, True)],
    # [4.8] feed-forward model error (the wake model is +-30 % wrong), equal-size and half-size
    "ff_model_error": [("static", {"downwash_chaser_scale": k, "downwash_ff": True, "downwash_ff_gain": gn},
                        f"scale={k} ff_gain={gn}") for k in (0.5, 0.75) for gn in (0.7, 1.0, 1.3)],
    # [4.9] yaw alignment with a rotated / turning target (keyed latch: |yaw error| <= 10 deg)
    "yaw_align": [("linear", {"target_yaw0_deg": 45.0, "target_yaw_rate_deg": r, "yaw_align": al},
                   f"target_yaw_rate={r:g}deg/s {'align' if al else 'no_align'}")
                  for r in (0.0, 5.0, 10.0) for al in (False, True)],
})
# [4.7] the full controller comparison: every controller on six conditions (use --trials 20)
_CTRL = (("SCP-NMPC", {}), ("RTI_1iter", RTI), ("linear_MPC", LMPC), ("LQR", {"controller": "lqr"}),
         ("PID", {"controller": "pid"}))
_COND = (("static", "static", {"wind_sigma": 0.1}), ("linear", "linear", {"wind_sigma": 0.1}),
         ("static", "static", {"wind_sigma": 0.3}), ("static", "static", {"wind_sigma": 0.5}),
         ("static", "static", {"wind_sigma": 1.0}), ("static", "circle", {"wind_sigma": 0.1, "target_motion": "circle"}))
SWEEPS["compare"] = [(case, {**ov, **cv}, f"{name} {lab} wind_sigma={cv['wind_sigma']}")
                     for case, lab, cv in _COND for name, ov in _CTRL]
PRESETS = {"legacy": LEGACY_METHODS, "cat2": CAT2_METHODS, "cat3": CAT3_METHODS}
SUMMARY_KEYS = ["t_capture", "final_err_port", "final_rel_speed", "peak_cone_violation_deg",
                "min_obstacle_dist", "min_alpha_precapture", "control_energy", "peak_speed",
                "plan_wall_ms_mean", "plan_wall_ms_p95", "solver_ms_per_iter", "scp_iters_mean",
                "scp_converged_frac", "fallback_frac", "fallback_trim_frac", "normal_fallback_count",
                "trim_clipped_frac", "solver_inaccurate_frac", "solver_failed_frac", "obstacle_breach",
                "contact_obstacle", "contact_target_precapture", "success_collision_free",
                "target_grounded", "min_chaser_z", "peak_yaw_deg", "chaser_vel_err_mean", "target_vel_err_mean",
                "d_hat_peak", "unsafe_event", "physical_contact", "hull_overlap", "geofence_excess", "n_aborts", "gave_up", "left_geofence", "motor_sat_frac",
                "downwash_peak_N", "target_tilt_peak_deg", "rel_tilt_capture_deg", "mocap_gap_max",
                "yaw_err_capture_deg", "target_est_err_mean"]


def _job(args):
    case, overrides, seed = args
    ov = dict(overrides)
    ctl = ov.pop("controller", None)          # a baseline (baselines.py) runs at 50 Hz [4.7]
    if ctl is not None:
        ov["dt"] = BASELINE_DT
    cfg = CASES[case].with_(**ov)
    m = episode_metrics(run_episode(cfg, seed=seed, controller=CONTROLLERS[ctl] if ctl else None))
    m.update(case=case, **{f"set_{k}": v for k, v in overrides.items()})
    return m


def _split(level):
    """A level is (case, overrides) or (case, overrides, label)."""
    return level if len(level) == 3 else (*level, None)


def _label(case, ov, lab=None):
    return lab if lab is not None else case + "".join(f" {k}={v}" for k, v in ov.items())


def summarise(rows, levels, title, common_line=""):
    lines = [f"# {title}", "", f"{len(rows)} episodes. Mean ± std over successful episodes for "
             "t_capture; over all episodes otherwise (booleans: fraction of episodes).", ""]
    if common_line:
        lines += [common_line, ""]
    head = ["level", "success", "outcomes (docked/safe_abort/timeout/unsafe)"] + SUMMARY_KEYS
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    stats = {}
    for level in levels:
        lab = _label(*_split(level))
        sel = [r for r in rows if r["_level"] == lab]
        succ = [r for r in sel if r["success"]]
        oc = [sum(r.get("outcome") == o for r in sel) for o in ("docked", "safe_abort", "timeout", "unsafe")]
        cells = [lab, f"{len(succ)}/{len(sel)}", "/".join(map(str, oc)) if "outcome" in sel[0] else "–"]
        stats[lab] = {"success_rate": len(succ) / max(len(sel), 1)}
        for k in SUMMARY_KEYS:
            src = succ if k == "t_capture" else sel
            vals = np.array([r[k] for r in src], float)
            vals = vals[np.isfinite(vals)]
            if vals.size:
                cells.append(f"{vals.mean():.3f} ± {vals.std():.3f}")
                stats[lab][k] = (float(vals.mean()), float(vals.std()))
            else:
                cells.append("–")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n", stats


def plot_sweep(name, levels, stats, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from docking.plotting import SINGLE_COL, STYLE
    plt.rcParams.update(STYLE)
    key = {"cone": "cone_half_angle_deg", "wind": "wind_sigma"}.get(name)
    if key is None:
        return
    xs, mu, sd, sr = [], [], [], []
    for level in levels:
        case, ov, lab = _split(level)
        s = stats[_label(case, ov, lab)]
        xs.append(ov[key])
        m, d = s.get("t_capture", (np.nan, np.nan))
        mu.append(m); sd.append(d); sr.append(s["success_rate"])
    fig, ax = plt.subplots(figsize=SINGLE_COL)
    ax.errorbar(xs, mu, yerr=sd, fmt="bs-", ms=7, capsize=4, label="Time to dock (mean ± std)")
    top = np.nanmax(np.array(mu) + np.array(sd)) if np.isfinite(mu).any() else 10.0
    for x, m, r in zip(xs, mu, sr):
        if np.isfinite(m):
            ax.annotate(f"{100 * r:.0f}%", (x, m), textcoords="offset points", xytext=(6, 6), fontsize=9)
        else:  # no successful episode at this level
            ax.plot(x, top, "rx", ms=9, mew=2)
            ax.annotate("0% (no dock)", (x, top), textcoords="offset points", xytext=(-30, 8),
                        fontsize=9, color="r")
    ax.set_xlabel({"cone": "Docking cone half-angle (deg)", "wind": "Wind gust std σ (m/s)"}[name])
    ax.set_ylabel("Time to dock (s)")
    ax.set_xticks(xs)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / f"{name}_vs_dock_time.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def replot(folder: Path):
    with open(folder / "runs.csv") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            if k == "success":
                r[k] = v == "True"
            elif k not in ("_level", "case", "outcome", "abort_triggers"):
                try:
                    r[k] = float(v)
                except ValueError:
                    pass
    levels, seen = [], set()
    for r in rows:
        if r["_level"] not in seen:
            seen.add(r["_level"])
            ov = {k[4:]: r[k] for k in r if k.startswith("set_") and r[k] != ""
                  and f" {k[4:]}=" in r["_level"]}      # the sweep's own overrides only
            levels.append((r["case"], ov, r["_level"]))
    name = next((n for n, key in (("cone", "cone_half_angle_deg"), ("wind", "wind_sigma"))
                 if levels and key in levels[0][1] and levels[0][2] == _label(levels[0][0], levels[0][1])),
                folder.name)
    old = (folder / "summary.md").read_text().splitlines()
    md, stats = summarise(rows, levels, old[0][2:], next((ln for ln in old if ln.startswith("Common")), ""))
    (folder / "summary.md").write_text(md)
    plot_sweep(name, levels, stats, folder)
    print(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", choices=[*SWEEPS, "all"], default="cases")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "results" / "journal")
    ap.add_argument("--set", nargs="*", default=[], help="Config overrides, e.g. trust_mode='\"schedule\"'")
    ap.add_argument("--preset", choices=sorted(PRESETS), default=None,
                    help="named group of overrides (legacy = the Category-1 methods)")
    ap.add_argument("--tag", default=None, help="sub-folder name (default: sweep name)")
    ap.add_argument("--replot", type=Path, default=None,
                    help="rebuild summary.md and the plot of an existing sweep folder from runs.csv")
    a = ap.parse_args()
    common = {**(PRESETS[a.preset] if a.preset else {}),
              **{k: ast.literal_eval(v) for k, v in (s.split("=", 1) for s in a.set)}}
    if a.replot is not None:
        return replot(a.replot)

    for name in (SWEEPS if a.sweep == "all" else [a.sweep]):
        levels = SWEEPS[name]            # labels: the sweep's own overrides; runs: + common
        jobs = [(_split(lv)[0], {**common, **_split(lv)[1]}, seed) for lv in levels for seed in range(a.trials)]
        labels = [_label(*_split(lv)) for lv in levels for _ in range(a.trials)]
        print(f"[{name}] {len(jobs)} episodes on {a.workers} workers ...", flush=True)
        with Pool(a.workers) as pool:
            rows = pool.map(_job, jobs, chunksize=1)
        for lab, r in zip(labels, rows):
            r["_level"] = lab
        out = a.out / (f"{a.tag}_{name}" if a.tag and a.sweep == "all" else (a.tag or name))
        out.mkdir(parents=True, exist_ok=True)
        keys = sorted({k for r in rows for k in r})
        with open(out / "runs.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        common_line = ("Common overrides: " + ", ".join(f"{k}={v}" for k, v in common.items())) if common else ""
        md, stats = summarise(rows, levels, f"Sweep: {name}" + (f" ({a.tag})" if a.tag else ""), common_line)
        (out / "summary.md").write_text(md)
        plot_sweep(name, levels, stats, out)
        print(md, flush=True)


if __name__ == "__main__":
    main()
