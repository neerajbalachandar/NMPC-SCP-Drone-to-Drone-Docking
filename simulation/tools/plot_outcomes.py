"""Episode outcomes per configuration, one panel per test condition (stacked bars, counts).

  python tools/plot_outcomes.py ../results/journal/category3/cat3_ladder \
      --out ../results/journal/category3/ladder_outcomes.png

Levels are labelled "<config> <case> wind_sigma=<s>" (run_experiments.py ladder sweeps): the
config is the bar, "<case> wind_sigma=<s>" the panel. Outcome classes: metrics.py.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from docking.plotting import STYLE  # noqa: E402

# status palette (good / warning / neutral / critical); label ink per fill
OUTCOMES = [("docked", "Docked", "#0aac23", "#ffffff"), ("safe_abort", "Safe abort", "#fbb315", "#0b0b0b"),
            ("timeout", "Timeout (no abort)", "#c2c2c2", "#0b0b0b"), ("unsafe", "Unsafe event", "#dc3c3d", "#ffffff")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.folder / "runs.csv")))
    data: OrderedDict = OrderedDict()
    for r in rows:
        cfg, cond = r["_level"].split(" ", 1)
        data.setdefault(cond, OrderedDict()).setdefault(cfg, []).append(r["outcome"])
    plt.rcParams.update(STYLE | {"axes.grid": False})
    conds = list(data)
    fig, axes = plt.subplots(1, len(conds), figsize=(3.0 * len(conds), 3.6), sharey=True)
    for ax, cond in zip(axes, conds):
        cfgs = list(data[cond])
        for i, cfg in enumerate(cfgs):
            left = 0
            for key, _, col, ink in OUTCOMES:
                n = data[cond][cfg].count(key)
                if n:
                    ax.barh(i, n, left=left, color=col, edgecolor="white", linewidth=1.5, height=0.72)
                    ax.text(left + n / 2, i, str(n), ha="center", va="center", fontsize=8, color=ink)
                left += n
        ax.set_yticks(range(len(cfgs)), [c.replace("_", " ") for c in cfgs])
        ax.invert_yaxis()
        n_max = max(len(v) for v in data[cond].values())
        ax.set_xlim(0, n_max)
        ax.set_xticks(range(0, n_max + 1, max(1, n_max // 2)))
        ax.set_xlabel("Episodes")
        ax.set_title(cond.replace("wind_sigma=", "σ = ").replace("static", "Static").replace("linear", "Linear")
                     + " m/s", fontsize=11)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c, _ in OUTCOMES]
    fig.legend(handles, [lab for _, lab, _, _ in OUTCOMES], loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(a.out, dpi=300, bbox_inches="tight")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
