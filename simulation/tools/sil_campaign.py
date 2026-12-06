"""Software-in-the-loop campaign of the flight runner [sync_paper 4.4]: real threads, real solve
times, wall clock. Not bit-reproducible (it depends on the machine and its load); run it
on an otherwise idle computer.

  python tools/sil_campaign.py --out ../results/journal/category4/sil --seeds 10 --parallel 4
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from docking.config import CASES  # noqa: E402

LEVELS = [("deadline 70 ms, budget 56 ms", 0.07, 0.056), ("deadline 70 ms, no budget", 0.07, None),
          ("deadline 50 ms, budget 40 ms", 0.05, 0.04), ("deadline 30 ms, budget 24 ms", 0.03, 0.024),
          ("deadline 30 ms, no budget", 0.03, None)]


def _one(args):
    from flight.runner import FlightRunner
    from flight.sim_link import SimLink
    label, deadline, budget, case, seed = args
    cfg = CASES[case].with_(scp_time_budget=budget)
    res = FlightRunner(cfg, SimLink(cfg, seed=seed, radio=cfg.cmd_delay - deadline), deadline=deadline,
                       verbose=False, budget="auto" if budget else None).run(20.0)
    tr = res.pop("truth")
    return dict(level=label, case=case, seed=seed, outcome=res["outcome"], t=round(res["t"], 3),
                ticks=res["ticks"], misses=res["misses"], miss_frac=res["misses"] / max(res["ticks"], 1),
                solve_ms_mean=res["solve_ms_mean"], solve_ms_max=res["solve_ms_max"], late=res["late_solves"],
                n_aborts=sum(e[1] == "abort" for e in res["supervisor_events"]), err_port=tr["err_port"],
                rel_speed=tr["rel_speed"], min_alpha=tr["min_alpha"],
                contact=any(v is not None for v in tr["contact"].values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--levels", type=int, nargs="*", default=None, help="indices into LEVELS (default: all)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    levels = [LEVELS[i] for i in a.levels] if a.levels else LEVELS
    jobs = [(lab, d, b, "static", s) for lab, d, b in levels for s in range(a.seeds)]
    with Pool(a.parallel) as p:
        rows = p.map(_one, jobs, chunksize=1)
    with open(a.out / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [f"# SIL campaign (flight runner + SimLink, wall clock, {a.parallel} runs in parallel)", "",
             "| level | docked / give-up / timeout | unsafe (alpha<1 or contact) | deadline misses | "
             "solve ms mean / max | t [s] (docked) | port error [cm] (docked) |", "|---|---|---|---|---|---|---|"]
    for lab, _, _ in levels:
        r = [x for x in rows if x["level"] == lab]
        d = [x for x in r if x["outcome"] == "docked"]
        oc = lambda o: sum(x["outcome"] == o for x in r)
        uns = sum(x["min_alpha"] < 1.0 or x["contact"] for x in r)
        lines.append(f"| {lab} | {oc('docked')} / {oc('give_up')} / {oc('timeout')} | {uns} | "
                     f"{100 * np.mean([x['miss_frac'] for x in r]):.1f} % | "
                     f"{np.mean([x['solve_ms_mean'] for x in r]):.1f} / {np.max([x['solve_ms_max'] for x in r]):.1f} | "
                     f"{np.mean([x['t'] for x in d]) if d else float('nan'):.2f} | "
                     f"{100 * np.mean([x['err_port'] for x in d]) if d else float('nan'):.1f} |")
    (a.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
