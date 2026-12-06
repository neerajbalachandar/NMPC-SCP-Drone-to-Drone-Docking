"""Run one docking episode.

  python run_case.py --case static              # Case 1 (paper Fig. 3), headless + plots
  python run_case.py --case linear --viewer     # Case 2 (paper Fig. 4) in the MuJoCo viewer
  python run_case.py --case static --cone-deg 20 --wind-sigma 0.5 --seed 3

SPACE pauses the viewer. Plots go to --out (default: runs/<case>_seed<seed>/).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from docking import CASES, episode_metrics, run_episode
from docking.plotting import episode_plots


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", choices=sorted(CASES), default="static")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cone-deg", type=float, default=None, help="docking cone half-angle")
    ap.add_argument("--wind-sigma", type=float, default=None, help="gust std per axis [m/s]")
    ap.add_argument("--viewer", action="store_true", help="open the live MuJoCo viewer")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    cfg = CASES[a.case]
    if a.cone_deg is not None:
        cfg = cfg.with_(cone_half_angle_deg=a.cone_deg)
    if a.wind_sigma is not None:
        cfg = cfg.with_(wind_sigma=a.wind_sigma)

    if a.viewer:
        import mujoco.viewer

        from docking.sim import load_model
        from docking.viz import draw_overlays

        state = {"paused": False}

        def on_key(keycode):
            if keycode == 32:  # SPACE
                state["paused"] = not state["paused"]
                print("PAUSED" if state["paused"] else "RESUMED")

        model, data = load_model()
        with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
            log = run_episode(cfg, seed=a.seed, model=model, data=data, viewer=viewer,
                              draw=draw_overlays, realtime=True, verbose=True,
                              paused=lambda: state["paused"])
    else:
        log = run_episode(cfg, seed=a.seed, verbose=True)

    metrics = episode_metrics(log)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()}, indent=1))
    if not a.no_plots:
        out = a.out or Path("runs") / f"{a.case}_seed{a.seed}"
        episode_plots(log, out)
        print(f"plots -> {out}/")


if __name__ == "__main__":
    main()
