"""Linear Kalman filters (paper Sec. II-D, Eq. 8-9). Both are linear KFs (no EKF is needed:
the models are linear); Table I's "EKF" label should read "KF". [sync_paper 1.5]"""
from __future__ import annotations

import numpy as np

from .config import Config


class _KF:
    def __init__(self, x0, P0, F, B, Q, H, R):
        self.x, self.P, self.F, self.B, self.Q, self.H, self.R = x0, P0, F, B, Q, H, R

    def predict(self, u=None):
        self.x = self.F @ self.x + (self.B @ u if u is not None else 0.0)
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z):
        S = self.H @ self.P @ self.H.T + self.R
        K = np.linalg.solve(S, self.H @ self.P).T
        self.x = self.x + K @ (z - self.H @ self.x)
        I_KH = np.eye(len(self.x)) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T  # Joseph form (symmetric, PSD)


class TargetKF(_KF):
    """Constant-velocity model, state [p, v] (6)."""

    def __init__(self, cfg: Config, p0, v0):
        dt = cfg.dt
        F = np.eye(6)
        F[0:3, 3:6] = dt * np.eye(3)
        Q = np.diag([cfg.kf_target_Q[0]] * 3 + [cfg.kf_target_Q[1]] * 3)
        H = np.hstack([np.eye(3), np.zeros((3, 3))])
        super().__init__(np.r_[p0, v0].astype(float), np.eye(6) * cfg.kf_target_P0, F, None, Q, H,
                         np.eye(3) * cfg.kf_target_R)


class ChaserKF(_KF):
    """State [p, v, d] (9): d is the lumped disturbance acceleration fed to the NMPC.
    Input: the commanded net acceleration (thrust direction minus gravity)."""

    def __init__(self, cfg: Config, p0):
        dt = cfg.dt
        F = np.eye(9)
        F[0:3, 3:6] = dt * np.eye(3)
        F[0:3, 6:9] = 0.5 * dt**2 * np.eye(3)
        F[3:6, 6:9] = dt * np.eye(3)
        B = np.zeros((9, 3))
        B[0:3] = 0.5 * dt**2 * np.eye(3)
        B[3:6] = dt * np.eye(3)
        qp, qv, qd = cfg.kf_chaser_Q
        Q = np.diag([qp] * 3 + [qv] * 3 + [qd] * 3)
        H = np.hstack([np.eye(3), np.zeros((3, 6))])
        x0 = np.zeros(9)
        x0[0:3] = p0
        super().__init__(x0, np.eye(9) * cfg.kf_chaser_P0, F, B, Q, H, np.eye(3) * cfg.kf_chaser_R)
