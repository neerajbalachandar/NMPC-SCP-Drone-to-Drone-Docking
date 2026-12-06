"""Overlay two or more wind sweeps (runs.csv of run_experiments.py) vs gust sigma: success
rate, "safe" docking rate (success, no physical contact before capture, peak cone violation
<= --cone-tol deg), and time to capture.

  python tools/compare_sweeps.py ../results/journal/category2/wind_cat1_methods \
      ../results/journal/category2/wind --labels "Category-1 methods" "Category-2" \
      --out ../results/journal/category2/wind_comparison.png
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from docking.plotting import STYLE  # noqa: E402


def load(folder: Path, cone_tol: float):
    rows = list(csv.DictReader(open(folder / "runs.csv")))
    out = {}
    for r in rows:
        s = float(r["set_wind_sigma"])
        ok = r["success"] == "True"
        # contacts were not simulated before Category 2: absent column -> no contact recorded
        cf = r.get("success_collision_free", r["success"]) == "True"
        safe = ok and cf and float(r["peak_cone_violation_deg"]) <= cone_tol
        out.setdefault(s, []).append((ok, safe, float(r["t_capture"]) if r["t_capture"] else np.nan))
    sig = np.array(sorted(out))
    rate = np.array([np.mean([a for a, _, _ in out[s]]) for s in sig])
    safe = np.array([np.mean([b for _, b, _ in out[s]]) for s in sig])
    t = [np.array([c for a, _, c in out[s] if a]) for s in sig]
    return sig, rate, safe, np.array([x.mean() if x.size else np.nan for x in t]), \
        np.array([x.std() if x.size else np.nan for x in t])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cone-tol", type=float, default=10.0)
    a = ap.parse_args()
    plt.rcParams.update(STYLE)
    fig, (ax1, ax3, ax2) = plt.subplots(1, 3, figsize=(11.0, 3.6))
    styles = ["rs--", "bo-", "g^-", "kd-"]
    for f, lab, st in zip(a.folders, a.labels, styles):
        sig, rate, safe, mu, sd = load(f, a.cone_tol)
        ax1.plot(sig, 100 * rate, st, ms=6, label=lab)
        ax3.plot(sig, 100 * safe, st, ms=6, label=lab)
        ok = np.isfinite(mu)
        ax2.errorbar(sig[ok], mu[ok], yerr=sd[ok], fmt=st, ms=6, capsize=3, label=lab)
    ax1.set_xlabel("Wind gust std σ (m/s)"); ax1.set_ylabel("Docking success (%)")
    ax1.set_ylim(-5, 105)
    ax3.set_xlabel("Wind gust std σ (m/s)"); ax3.set_ylim(-5, 105)
    ax3.set_ylabel(f"Safe docking (%)\n(no contact, cone viol. ≤ {a.cone_tol:g}°)", fontsize=11)
    ax2.set_xlabel("Wind gust std σ (m/s)"); ax2.set_ylabel("Time to capture (s)")
    h, lab = ax1.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(lab), fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(a.out, dpi=300, bbox_inches="tight")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
