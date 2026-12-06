"""Run one docking episode.

  python run_case.py --case static              # Case 1 (paper Fig. 3), headless + plots
  python run_case.py --case linear --viewer     # Case 2 (paper Fig. 4) in the MuJoCo viewer
  python run_case.py --case static --cone-deg 20 --wind-sigma 0.5 --seed 3
  python run_case.py --preset cat2              # the Category-2 code (every Cat-3 element off)
  python run_case.py --preset cat3              # the Category-3 code (every Cat-4 change off)
  python run_case.py --controller pid           # a baseline: pid | lqr | lmpc | rti (sync_paper 4.7)
  python run_case.py --set target_motion='"circle"' target_predictor='"imm"' downwash_ff=True
  python run_case.py --set downwash_chaser_scale=1.0 cmd_delay=0.12   # any Config field
  python run_case.py --set target_fail_time=3.0 --viewer              # supervisor stress test
  python run_case.py --case linear --wind-sigma 0.3 --video runs/linear.mp4   # record an MP4
  python run_case.py --video runs/slow.mp4 --video-speed 0.5 --camera wide     # slow motion

The default Config is the full Category-3 stack (sync_paper.md Part III). SPACE pauses the
viewer. Plots go to --out (default: runs/<case>_seed<seed>/).
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

from docking import CASES, episode_metrics, run_episode
from docking.baselines import BASELINE_DT, CONTROLLERS, LMPC, RTI
from docking.config import CAT2_METHODS, CAT3_METHODS, LEGACY_METHODS
from docking.plotting import episode_plots

PRESETS = {"cat2": CAT2_METHODS, "cat3": CAT3_METHODS, "legacy": LEGACY_METHODS}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", choices=sorted(CASES), default="static")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cone-deg", type=float, default=None, help="docking cone half-angle")
    ap.add_argument("--wind-sigma", type=float, default=None, help="gust std per axis [m/s]")
    ap.add_argument("--preset", choices=sorted(PRESETS), default=None,
                    help="cat3 = Category-3 code; cat2 = Category-2 code; legacy = Category-1 methods")
    ap.add_argument("--controller", choices=("scp", "rti", "lmpc", "lqr", "pid"), default="scp",
                    help="SCP-NMPC (default) or a baseline (sync_paper 4.7)")
    ap.add_argument("--set", nargs="*", default=[], help="Config overrides, e.g. cmd_delay=0.12 supervisor=False")
    ap.add_argument("--viewer", action="store_true", help="open the live MuJoCo viewer")
    ap.add_argument("--video", type=Path, default=None, help="record an MP4 (offscreen, no display needed)")
    ap.add_argument("--video-speed", type=float, default=1.0, help="playback speed, e.g. 0.5 = slow motion")
    ap.add_argument("--camera", choices=("follow", "wide"), default="follow", help="video camera")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    cfg = CASES[a.case]
    if a.preset:
        cfg = cfg.with_(**PRESETS[a.preset])
    if a.set:
        cfg = cfg.with_(**{k: ast.literal_eval(v) for k, v in (s.split("=", 1) for s in a.set)})
    if a.cone_deg is not None:
        cfg = cfg.with_(cone_half_angle_deg=a.cone_deg)
    if a.wind_sigma is not None:
        cfg = cfg.with_(wind_sigma=a.wind_sigma)
    controller = None
    if a.controller in ("rti", "lmpc"):
        cfg = cfg.with_(**(RTI if a.controller == "rti" else LMPC))
    elif a.controller in CONTROLLERS:
        cfg, controller = cfg.with_(dt=BASELINE_DT), CONTROLLERS[a.controller]

    if a.viewer:
        import mujoco.viewer

        from docking.sim import load_model
        from docking.viz import draw_overlays

        state = {"paused": False}

        def on_key(keycode):
            if keycode == 32:  # SPACE
                state["paused"] = not state["paused"]
                print("PAUSED" if state["paused"] else "RESUMED")

        model, data = load_model(cfg)
        with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
            log = run_episode(cfg, seed=a.seed, model=model, data=data, viewer=viewer,
                              draw=draw_overlays, realtime=True, verbose=True,
                              paused=lambda: state["paused"], controller=controller)
    elif a.video:
        from docking.sim import load_model
        from docking.viz import VideoRecorder, draw_overlays

        a.video.parent.mkdir(parents=True, exist_ok=True)
        model, data = load_model(cfg)
        rec = VideoRecorder(model, data, a.video, speed=a.video_speed, camera=a.camera)
        try:
            log = run_episode(cfg, seed=a.seed, model=model, data=data, viewer=rec,
                              draw=rec.draw(draw_overlays), verbose=True, controller=controller)
        finally:
            rec.close()
        print(f"video -> {a.video} ({rec.n_frames} frames, {a.video_speed:g}x speed)")
    else:
        log = run_episode(cfg, seed=a.seed, verbose=True, controller=controller)

    metrics = episode_metrics(log)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()}, indent=1))
    if log["meta"].get("supervisor_events"):
        print("supervisor events:", log["meta"]["supervisor_events"])
    if not a.no_plots:
        out = a.out or Path("runs") / f"{a.case}_seed{a.seed}"
        episode_plots(log, out)
        print(f"plots -> {out}/")


if __name__ == "__main__":
    main()
