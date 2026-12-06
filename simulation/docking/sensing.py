"""Off-board sensing imperfections: latency and motion-capture dropouts. [sync_paper 3.5, 3.6]

On hardware the NMPC runs on a ground PC. Everything it uses (motion-capture poses of both
vehicles, the chaser's IMU/attitude telemetry) reaches it `mocap_delay` late, and its
command reaches the vehicle `cmd_delay` after the measurement it was computed from
(solve time + radio). Motion capture also loses frames, in bursts (occlusion), especially
when the chaser hovers over the target.
"""
from __future__ import annotations

from collections import deque

import numpy as np


class DelayLine:
    """Fixed integer-step delay: push one item per step, get the item pushed n steps ago
    (the oldest available one during the first n steps)."""

    def __init__(self, n: int):
        self.n = max(int(n), 0)
        self.buf: deque = deque(maxlen=self.n + 1)

    def push(self, item):
        self.buf.append(item)
        return self.buf[0]


class BurstDropout:
    """Gilbert-Elliott two-state loss process per motion-capture frame: stationary loss
    rate `rate`, mean burst length `burst` frames. rate = 0 disables it."""

    def __init__(self, rate: float, burst: float, rng: np.random.Generator):
        self.rng = rng
        self.lost = False
        if rate <= 0:
            self.p_gb = self.p_bg = 0.0
        else:
            self.p_bg = 1.0 / max(burst, 1.0)
            self.p_gb = rate * self.p_bg / (1.0 - rate)

    def frame_lost(self) -> bool:
        u = self.rng.random()
        self.lost = (u >= self.p_bg) if self.lost else (u < self.p_gb)
        return self.lost
