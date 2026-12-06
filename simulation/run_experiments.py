"""Seeded Monte-Carlo experiments (paper Table II, Fig. 5), computed from simulation data.

  python run_experiments.py --sweep cases --trials 10        # Case 1 + Case 2
  python run_experiments.py --sweep cone  --trials 10        # Fig. 5: cone half-angle
  python run_experiments.py --sweep wind  --trials 10        # Table II: wind gust sigma
  python run_experiments.py --sweep all   --trials 10 --workers 10
  python run_experiments.py --sweep robust --trials 10 --preset legacy --tag legacy_robust
  python run_experiments.py --sweep robust --set estimator='"legacy"' --tag abl_estimator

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
from docking.config import LEGACY_METHODS  # noqa: E402

SWEEPS = {
    "cases": [("static", {}), ("linear", {})],
    "cone": [("static", {"cone_half_angle_deg": a}) for a in (10.0, 20.0, 30.0, 40.0)],
    "wind": [("static", {"wind_sigma": s}) for s in (0.1, 0.3, 0.5, 1.0, 1.5, 2.0)],
    # the ablation grid of sync_paper.md section 2: nominal, Case 2 and two gust levels
    "robust": [("static", {"wind_sigma": 0.1}), ("linear", {"wind_sigma": 0.1}),
               ("static", {"wind_sigma": 0.5}), ("static", {"wind_sigma": 1.0})],
}
PRESETS = {"legacy": LEGACY_METHODS}
SUMMARY_KEYS = ["t_capture", "final_err_port", "final_rel_speed", "peak_cone_violation_deg",
                "min_obstacle_dist", "min_alpha_precapture", "control_energy", "peak_speed",
                "plan_wall_ms_mean", "plan_wall_ms_p95", "solver_ms_per_iter", "scp_iters_mean",
                "scp_converged_frac", "fallback_frac", "fallback_trim_frac", "normal_fallback_count",
                "trim_clipped_frac", "solver_inaccurate_frac", "solver_failed_frac", "obstacle_breach",
                "contact_obstacle", "contact_target_precapture", "success_collision_free",
                "target_grounded", "min_chaser_z", "peak_yaw_deg", "chaser_vel_err_mean", "target_vel_err_mean",
                "d_hat_peak"]


def _job(args):
    case, overrides, seed = args
    cfg = CASES[case].with_(**overrides)
    m = episode_metrics(run_episode(cfg, seed=seed))
    m.update(case=case, **{f"set_{k}": v for k, v in overrides.items()})
    return m


def _label(case, ov):
    return case + "".join(f" {k}={v}" for k, v in ov.items())


def summarise(rows, levels, title, common_line=""):
    lines = [f"# {title}", "", f"{len(rows)} episodes. Mean ± std over successful episodes for "
             "t_capture; over all episodes otherwise (booleans: fraction of episodes).", ""]
    if common_line:
        lines += [common_line, ""]
    head = ["level", "success"] + SUMMARY_KEYS
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    stats = {}
    for case, ov in levels:
        lab = _label(case, ov)
        sel = [r for r in rows if r["_level"] == lab]
        succ = [r for r in sel if r["success"]]
        cells = [lab, f"{len(succ)}/{len(sel)}"]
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
    for case, ov in levels:
        s = stats[_label(case, ov)]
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
            elif k not in ("_level", "case"):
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
            levels.append((r["case"], ov))
    name = next((n for n, key in (("cone", "cone_half_angle_deg"), ("wind", "wind_sigma"))
                 if levels and key in levels[0][1]), folder.name)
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
        jobs = [(case, {**common, **ov}, seed) for case, ov in levels for seed in range(a.trials)]
        labels = [_label(case, ov) for case, ov in levels for _ in range(a.trials)]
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
