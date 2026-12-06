"""Software-in-the-loop link: the simulated Plant (plant.py) advanced in *wall-clock* time,
so that the FlightRunner's threads, solve times and deadline misses are real. [sync_paper 4.4]

The physics catches up to the wall clock whenever the runner polls (500 Hz steps), the
100 Hz frames pass the motion-capture delay line, and a setpoint sent at wall time t
becomes active at t + radio. Ground truth is available for the report (truth()).
"""
from __future__ import annotations

import time

import numpy as np

from docking.plant import Plant
from docking.sensing import DelayLine


class SimLink:
    def __init__(self, cfg, seed: int = 0, radio: float = 0.01):
        self.plant = Plant(cfg, seed)
        self.cfg = self.plant.cfg
        self.plant.setup()
        self._fixes = self.plant.initial_fixes()
        self.plant.start()
        self.h = self.plant.h
        self.spe = int(round(self.cfg.est_dt / self.h))
        self.delay = DelayLine(int(round(self.cfg.mocap_delay / self.cfg.est_dt)))
        self.n_radio = int(round(radio / self.h))
        self.queue = []                                # (step at which active, setpoint)
        self.sp = (0.0, 0.0, self.cfg.g, 0.0 if self.cfg.yaw_mode == "rate" else None)
        self.t0 = None
        self.n_app = self.cfg.arr("n_app") / np.linalg.norm(self.cfg.arr("n_app"))
        self.min_alpha = np.inf

    # ------------------------------------------------------------- link API
    def first_fixes(self):
        return self._fixes

    def prepare(self):
        self.t0 = time.perf_counter()

    def now(self) -> float:
        return time.perf_counter()

    def step_index(self, t_rel: float) -> int:
        return int(t_rel / self.h)

    def poll(self) -> list:
        """Advance the physics to the wall clock; return the frames that arrived."""
        p, out = self.plant, []
        target = int((time.perf_counter() - self.t0) / self.h)
        while p.step_count < target:
            k = p.step_count
            p.environment(k, self.spe)
            p.sense()
            if k % self.spe == 0:
                out.append(self.delay.push(p.frame(k)))
            p.accumulate()
            while self.queue and self.queue[0][0] <= k:
                self.sp = self.queue.pop(0)[1]
            p.actuate(self.sp)
            d = np.linalg.norm(p.data.qpos[0:3] - p.target.p) / (self.cfg.r_chaser + self.cfg.r_target)
            self.min_alpha = min(self.min_alpha, d)
        return out

    def send(self, sp):
        self.queue.append((self.plant.step_count + self.n_radio, sp))

    def keepalive(self, sp):
        pass                                           # the simulated firmware has no watchdog

    def sleep(self, s):
        time.sleep(s)

    def finish(self, outcome):
        pass

    def land(self):
        pass

    def estop(self):
        pass

    def truth(self) -> dict:
        port, v_port, _ = self.plant.port_truth(self.n_app)
        p = self.plant
        return dict(err_port=float(np.linalg.norm(p.data.qpos[0:3] - port)),
                    rel_speed=float(np.linalg.norm(p.data.qvel[0:3] - v_port)),
                    contact=dict(p.contact), min_alpha=float(self.min_alpha), sim_time=float(p.data.time))
