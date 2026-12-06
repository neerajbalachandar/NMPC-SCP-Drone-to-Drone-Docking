"""Real-time flight runner: the GroundStation of the simulation, driven by wall-clock time,
with an asynchronous solve and a fixed command deadline. [sync_paper 4.4]

    python -m flight.runner --link sim                     # software-in-the-loop (MuJoCo, real time)
    python -m flight.runner --link sim --deadline 0.03     # SIL, tight deadline (misses -> supervisor)
    python -m flight.runner --link sim --budget 0          # no SCP time budget (more misses)
    python -m flight.runner --link cflib --chaser radio://0/80/2M/E7E7E7E7E7 \
        --target radio://0/80/2M/E7E7E7E7E8 --mocap optitrack --mocap-host 192.168.1.10
    python -m flight.runner --link ros2                    # Crazyswarm2 (inside a sourced ROS 2 workspace)

Timing (fixed-delay scheme). At every NMPC tick t_k (10 Hz) the solve starts in a worker
thread on the latest estimate; the main thread keeps receiving frames and streaming the
active setpoint. At t_k + deadline the runner sends
  * the new input if the solve has finished, else
  * the fallback (the next input of the previous plan, planner fallback F1), and logs a miss.
The command therefore always leaves at t_k + deadline and reaches the vehicle at
t_k + deadline + radio = t_k + cmd_delay: exactly the latency the GroundStation predicts the
state over (latency_comp). A finished-early solve is *held* until the deadline, so the
latency is constant rather than jittery. Frames that arrive during a solve are applied
after it (the estimator never changes under the solver's feet).

Safety on hardware, in addition to the supervisor (safety.py): the runner takes off and
flies to the start point with the firmware's high-level commander, hands over to the
setpoint stream, and lands (high-level) on GIVE_UP, on a long BLIND, at the end, or on an
exception; Ctrl-C (or ESC on the SIL viewer) is the emergency stop (motors off).
"""
from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path

import numpy as np

from docking.config import CASES
from docking.ground_station import GroundStation
from docking.safety import BLIND, DOCK, GIVE_UP


class FlightRunner:
    def __init__(self, cfg, link, deadline: float = 0.07, verbose: bool = True, budget="auto"):
        """budget "auto": SCP wall-time budget 0.8 x deadline unless cfg sets one; None: off."""
        self.link = link
        self.cfg = link.cfg if getattr(link, "cfg", None) is not None else cfg
        if self.cfg.scp_time_budget is None and budget == "auto":
            self.cfg = self.cfg.with_(scp_time_budget=0.8 * deadline)     # [4.2]
        c = self.cfg
        if deadline > c.cmd_delay + 1e-9:
            raise ValueError("deadline must be <= cmd_delay (cmd_delay = deadline + radio latency)")
        self.deadline = deadline
        self.verbose = verbose
        self.h = link.h
        zt0, zc0 = link.first_fixes()
        self.gs = GroundStation(c, self.h, zt0, zc0)
        self.stats = dict(ticks=0, misses=0, solve_ms=[], late_ms=[], frames=0)
        self.events = []

    def run(self, duration: float | None = None) -> dict:
        c, gs, link = self.cfg, self.gs, self.link
        duration = c.t_max if duration is None else duration
        link.prepare()                                  # hardware: take off, fly to the start
        t0 = link.now()
        tick = 0
        pending = []                                    # frames that arrived during a solve
        worker, result, t_tick, step_tick = None, {}, None, 0
        hold_dock, outcome, check = 0.0, "timeout", False
        try:
            while True:
                now = link.now() - t0
                if now >= duration:
                    break
                frames = link.poll()
                self.stats["frames"] += len(frames)
                if worker is None:
                    for fr in pending + frames:
                        gs.on_frame(fr)
                    pending = []
                else:
                    pending += frames
                # ---- start the solve of tick k
                if worker is None and now >= tick * c.dt and gs.fr is not None:
                    t_tick, step_tick = now, link.step_index(now)
                    fb = gs.fallback_input()
                    result = {}

                    def work(t=now, k=step_tick, res=result):
                        t_s = time.perf_counter()
                        res["u"] = gs.step(t, k, commit=False)
                        res["ms"] = 1e3 * (time.perf_counter() - t_s)

                    worker = threading.Thread(target=work, daemon=True)
                    worker.start()
                    tick += 1
                # ---- the deadline: send the new input or the fallback
                if worker is not None and t_tick is not None and now >= t_tick + self.deadline:
                    done = "u" in result
                    u = result["u"] if done else fb
                    if not done:
                        self.stats["misses"] += 1
                    gs.deadline_missed = not done           # the supervisor sees a miss as a fallback
                    gs.commit(step_tick, u)
                    link.send(gs.sp)
                    self.stats["ticks"] += 1
                    t_tick = None
                    if done:
                        worker = None
                        self.stats["solve_ms"].append(result["ms"])
                        check = True
                if worker is not None and t_tick is None and not worker.is_alive():
                    if "ms" in result:
                        self.stats["late_ms"].append(result["ms"])
                    worker = None                       # a late solve: kept as warm start only
                link.keepalive(gs.sp)
                # ---- end conditions, once per tick (on estimates: what hardware knows)
                if check:
                    check = False
                    port = gs.planner.port_from_target(gs.x_tar[0:3])
                    e_p = np.linalg.norm(gs.x0[0:3] - port)
                    e_v = np.linalg.norm(gs.x0[3:6] - gs.x_tar[3:6])
                    ok = gs.mode == DOCK and gs.phase == 1 and e_p <= c.eps_p and e_v <= c.eps_v
                    hold_dock = hold_dock + c.dt if ok else 0.0
                    if hold_dock >= c.hold_time:
                        outcome = "docked"
                        break
                    if gs.mode == GIVE_UP or (gs.mode == BLIND and now - gs.t_fix_c > 2.0):
                        outcome = "give_up" if gs.mode == GIVE_UP else "blind"
                        break
                link.sleep(0.0005)
        except KeyboardInterrupt:
            outcome = "estop"
            link.estop()
            raise
        except Exception:
            outcome = "error"
            link.land()
            raise
        finally:
            if outcome not in ("estop", "error"):
                link.finish(outcome)                    # hardware: latch / land
        s = self.stats
        sm = np.array(s["solve_ms"]) if s["solve_ms"] else np.array([np.nan])
        return dict(outcome=outcome, t=link.now() - t0, ticks=s["ticks"], misses=s["misses"],
                    solve_ms_mean=float(np.nanmean(sm)), solve_ms_max=float(np.nanmax(sm)),
                    late_solves=len(s["late_ms"]), frames=s["frames"],
                    supervisor_events=list(gs.sup.events) if gs.sup is not None else [],
                    truth=link.truth() if hasattr(link, "truth") else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--link", choices=("sim", "cflib", "ros2"), default="sim")
    ap.add_argument("--case", choices=sorted(CASES), default="static")
    ap.add_argument("--deadline", type=float, default=0.07, help="solve deadline after the tick [s]")
    ap.add_argument("--budget", type=float, default=None,
                    help="SCP wall-time budget [s] (default 0.8 x deadline; 0 = iteration count only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--chaser", default="radio://0/80/2M/E7E7E7E7E7")
    ap.add_argument("--target", default=None, help="URI of the target (it hovers on its own controller)")
    ap.add_argument("--mocap", default="optitrack", help="motioncapture backend: vicon, optitrack, qualisys, vrpn, ...")
    ap.add_argument("--mocap-host", default="127.0.0.1")
    ap.add_argument("--pitch-sign", type=float, default=1.0, help="from the props-off sign check (sync_paper 17)")
    ap.add_argument("--set", nargs="*", default=[], help="Config overrides, e.g. cmd_delay=0.09")
    ap.add_argument("--log", type=Path, default=None)
    a = ap.parse_args()
    import ast
    cfg = CASES[a.case].with_(yaw_mode="rate")
    if a.set:
        cfg = cfg.with_(**{k: ast.literal_eval(v) for k, v in (s.split("=", 1) for s in a.set)})
    budget = 0.8 * a.deadline if a.budget is None else a.budget
    cfg = cfg.with_(scp_time_budget=budget if budget > 0 else None)      # [4.2]
    runner_budget = "auto" if budget > 0 else None
    if a.link == "sim":
        from .sim_link import SimLink
        link = SimLink(cfg, seed=a.seed, radio=cfg.cmd_delay - a.deadline)
    elif a.link == "cflib":
        from .cflib_link import CflibLink
        link = CflibLink(cfg, a.chaser, a.target, a.mocap, a.mocap_host, pitch_sign=a.pitch_sign)
    else:
        from .ros2_link import Ros2Link
        link = Ros2Link(cfg)
    res = FlightRunner(cfg, link, deadline=a.deadline, budget=runner_budget).run(a.duration)
    for k, v in res.items():
        print(f"{k:18s} {v}")
    if a.log:
        np.save(a.log, res, allow_pickle=True)


if __name__ == "__main__":
    main()
