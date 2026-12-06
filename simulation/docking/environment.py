"""Disturbance environment: wind field and target motion. [sync_paper 1.6, 1.7]

Wind is an air *velocity* w(t) [m/s], uniform in space, modelled as a first-order
Gauss-Markov (Ornstein-Uhlenbeck) process -- the first-order Dryden gust form:
    dw = -(w - w_mean)/tau dt + S sqrt(2/tau) dW,  S = diag(sigma, sigma, sigma*ratio_z),
(stationary std sigma horizontally and sigma*ratio_z vertically, MIL-F-8785C low altitude),
discretised exactly, initialised from its stationary distribution and bounded by
||w|| <= wind_max. It acts on the vehicles physically:
  * chaser: MuJoCo fluid drag on the relative air velocity (model.opt.wind; quadratic,
    from cf2.xml density/viscosity) + linear rotor drag  F = R K R^T (w - v)  (Forster 2015);
  * target (kinematic, distressed): its velocity follows v_base + gain * w through a
    first-order lag (time constant target_wind_tau). A body with mass is moved by the wind
    through drag, so its velocity cannot jump with every gust sample, as the instantaneous
    v_T = v_base + gain * w of Category 1 did. [sync_paper 2.14]
"""
from __future__ import annotations

import numpy as np

from .config import Config


class GustWind:
    def __init__(self, cfg: Config, rng: np.random.Generator):
        self.cfg, self.rng = cfg, rng
        self.mean = cfg.arr("wind_mean")
        self.sig = cfg.wind_sigma * np.array([1.0, 1.0, cfg.wind_sigma_z_ratio])
        self.w = self._bound(self.mean + self.sig * rng.standard_normal(3))

    def _bound(self, w):
        n = np.linalg.norm(w)
        return w if n <= self.cfg.wind_max else w * (self.cfg.wind_max / n)

    def step(self, h: float) -> np.ndarray:
        c = self.cfg
        a = np.exp(-h / c.wind_tau)
        self.w = self.mean + a * (self.w - self.mean) + self.sig * np.sqrt(1 - a * a) * \
            self.rng.standard_normal(3)
        self.w = self._bound(self.w)
        return self.w


class KinematicTarget:
    def __init__(self, cfg: Config, wind0: np.ndarray | None = None):
        self.cfg = cfg
        self.p = cfg.arr("p_target0").copy()
        self.v_base = cfg.arr("v_target_base")
        self.v = self.v_base.copy()
        if wind0 is not None:     # start in equilibrium with the initial wind
            self.v = self.v + cfg.target_wind_gain * wind0

    def step(self, h: float, wind: np.ndarray):
        v_ss = self.v_base + self.cfg.target_wind_gain * wind
        tau = self.cfg.target_wind_tau
        v_new = v_ss + (self.v - v_ss) * np.exp(-h / tau) if tau > 0 else v_ss
        self.p = self.p + 0.5 * (self.v + v_new) * h
        self.v = v_new
        if self.p[2] < self.cfg.r_target:      # the target cannot sink through the floor [2.15]
            self.p[2] = self.cfg.r_target
            self.v[2] = max(self.v[2], 0.0)


def rotor_drag_force(cfg: Config, R_body: np.ndarray, v: np.ndarray, wind: np.ndarray) -> np.ndarray:
    K = np.diag([cfg.rotor_drag_xy, cfg.rotor_drag_xy, cfg.rotor_drag_z])
    return R_body @ K @ R_body.T @ (wind - v)
