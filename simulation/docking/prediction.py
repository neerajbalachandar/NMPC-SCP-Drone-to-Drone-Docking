"""Target predictors for manoeuvring targets [sync_paper 4.6].

The Category 1-3 target filter is constant velocity (CV, estimation.TargetKF): right for a
hovering or drifting target, but it lags a target that turns. Two alternatives, both on
position measurements at 100 Hz, with state x = [p, v, a] (9):

  TargetKFCA  constant acceleration driven by white jerk (intensity kf_target_qj);
  TargetIMM   interacting multiple model (Blom & Bar-Shalom 1988) mixing CV (a = 0) and CA,
              with switching probability imm_p_switch per second. It behaves like CV while
              the target holds its velocity and like CA while it manoeuvres.

The planner extrapolates [p, v, a] with an acceleration that decays over
target_acc_horizon (planner.target_prediction): a manoeuvre is not held for 2.5 s.
"""
from __future__ import annotations

import numpy as np

from .config import Config


def _ca_FQ(h: float, qj: float):
    f = np.array([[1, h, h * h / 2], [0, 1, h], [0, 0, 1]])
    q = qj * np.array([[h**5 / 20, h**4 / 8, h**3 / 6], [h**4 / 8, h**3 / 3, h**2 / 2], [h**3 / 6, h**2 / 2, h]])
    return _axes(f), _axes(q)


def _cv_FQ(h: float, qa: float, q_acc_small: float = 1e-4):
    f = np.array([[1, h, 0], [0, 1, 0], [0, 0, 0]])                   # a is reset to 0
    q = np.array([[qa * h**3 / 3, qa * h**2 / 2, 0], [qa * h**2 / 2, qa * h, 0], [0, 0, q_acc_small]])
    return _axes(f), _axes(q)


def _axes(m3: np.ndarray) -> np.ndarray:
    """Per-axis 3x3 (p, v, a) block -> 9x9 on the state ordering [p(3), v(3), a(3)]."""
    return np.kron(m3, np.eye(3))


class _Base:
    H = np.hstack([np.eye(3), np.zeros((3, 6))])

    def planner_state(self) -> np.ndarray:
        return self.x.copy()

    def predict_ahead(self, t: float) -> np.ndarray:
        """Constant-acceleration extrapolation over a short t (latency compensation)."""
        p, v, a = self.x[0:3], self.x[3:6], self.x[6:9]
        return np.r_[p + v * t + 0.5 * a * t * t, v + a * t, a]


class TargetKFCA(_Base):
    def __init__(self, cfg: Config, p0, h: float | None = None):
        h = cfg.est_dt if h is None else h
        self.F, self.Q = _ca_FQ(h, cfg.kf_target_qj)
        self.x = np.r_[np.asarray(p0, float), np.zeros(6)]
        self.P = np.diag([cfg.meas_noise_std**2 * 4] * 3 + [cfg.kf_target_P0_vel] * 3 + [1.0] * 3)
        self.R = np.eye(3) * cfg.meas_noise_std**2

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update_position(self, z):
        S = self.H @ self.P @ self.H.T + self.R
        K = np.linalg.solve(S, self.H @ self.P).T
        self.x = self.x + K @ (np.asarray(z) - self.H @ self.x)
        I_KH = np.eye(9) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T


class TargetIMM(_Base):
    def __init__(self, cfg: Config, p0, h: float | None = None):
        h = cfg.est_dt if h is None else h
        self.models = [_cv_FQ(h, cfg.kf_target_qa), _ca_FQ(h, cfg.kf_target_qj)]
        x0 = np.r_[np.asarray(p0, float), np.zeros(6)]
        P0 = np.diag([cfg.meas_noise_std**2 * 4] * 3 + [cfg.kf_target_P0_vel] * 3 + [1.0] * 3)
        self.xs = [x0.copy(), x0.copy()]
        self.Ps = [P0.copy(), P0.copy()]
        self.mu = np.array([0.9, 0.1])
        p = min(cfg.imm_p_switch * h, 0.5)
        self.Pi = np.array([[1 - p, p], [p, 1 - p]])
        self.R = np.eye(3) * cfg.meas_noise_std**2
        self._combine()

    def _combine(self):
        self.x = self.mu[0] * self.xs[0] + self.mu[1] * self.xs[1]
        self.P = sum(m * (P + np.outer(x - self.x, x - self.x)) for m, x, P in zip(self.mu, self.xs, self.Ps))

    def predict(self):
        c = self.Pi.T @ self.mu                                  # predicted mode probabilities
        w = self.Pi * self.mu[:, None] / np.maximum(c[None, :], 1e-300)   # w[i, j] = P(i | j)
        xs0, Ps0 = [], []
        for j in range(2):                                       # mixing
            xj = w[0, j] * self.xs[0] + w[1, j] * self.xs[1]
            Pj = sum(w[i, j] * (self.Ps[i] + np.outer(self.xs[i] - xj, self.xs[i] - xj)) for i in range(2))
            xs0.append(xj)
            Ps0.append(Pj)
        for j, (F, Q) in enumerate(self.models):
            self.xs[j] = F @ xs0[j]
            self.Ps[j] = F @ Ps0[j] @ F.T + Q
        self.mu = c
        self._combine()

    def update_position(self, z):
        z = np.asarray(z, float)
        lik = np.zeros(2)
        for j in range(2):
            S = self.H @ self.Ps[j] @ self.H.T + self.R
            r = z - self.H @ self.xs[j]
            K = np.linalg.solve(S, self.H @ self.Ps[j]).T
            self.xs[j] = self.xs[j] + K @ r
            I_KH = np.eye(9) - K @ self.H
            self.Ps[j] = I_KH @ self.Ps[j] @ I_KH.T + K @ self.R @ K.T
            lik[j] = np.exp(-0.5 * r @ np.linalg.solve(S, r)) / np.sqrt(np.linalg.det(2 * np.pi * S))
        mu = self.mu * np.maximum(lik, 1e-300)
        self.mu = mu / mu.sum()
        self.mu = np.clip(self.mu, 1e-6, 1.0)
        self.mu /= self.mu.sum()
        self._combine()
