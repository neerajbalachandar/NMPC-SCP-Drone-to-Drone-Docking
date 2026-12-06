"""State estimation (paper Sec. II-D, Eq. 8-9). All filters are linear KFs. [sync_paper 1.5]

Chaser [sync_paper 2.6]: state [p, v, d] (9), run at the estimator rate (100 Hz), fusing
  * position (motion capture), z_p = p + n_p;
  * the accelerometer, rotated to the world frame with the measured attitude:
        z_a = R_hat f_meas - g e3 = a_thr - K v + d + n_a,
    where a_thr = a_T_hat b3_hat - g e3 is the thrust acceleration that was actually
    produced: measured thrust direction b3_hat and a_T_hat from the known first-order motor
    model driven by the commands (MotorModel), not the command itself.
  The prediction uses the same a_thr as a known input and integrates v' = a_thr - K v + d
  exactly over the sample (K: identified drag, see dynamics.py).  d is a random walk.
  The accelerometer makes d (and v) directly observable, so d no longer has to be inferred
  from double-differentiated position, which is what made the 10 Hz position-only filter of
  the paper lag and, at high wind, diverge.

Target: constant-velocity model with continuous white-acceleration noise q_a (the
  discretised Q of a Wiener-process acceleration model), run at 100 Hz on position
  measurements. Without a velocity prior it starts at v = 0 with a broad covariance.
  [sync_paper 2.6, O7]

ChaserKFLegacy / TargetKFLegacy are the Category-1 filters (10 Hz, position only, commanded
acceleration as input, Table I tuning). They are kept only so the ablation in sync_paper.md can be rerun.
"""
from __future__ import annotations

import numpy as np

from .config import Config
from .dynamics import E3, _phi1


class _KF:
    def __init__(self, x0, P0, F, B, Q):
        self.x, self.P, self.F, self.B, self.Q = x0, P0, F, B, Q

    def predict(self, u=None):
        self.x = self.F @ self.x + (self.B @ u if u is not None else 0.0)
        self.P = self.F @ self.P @ self.F.T + self.Q

    def planner_state(self) -> np.ndarray:
        """[p, v] of a target filter (planner input)."""
        return self.x[0:6].copy()

    def predict_ahead(self, t: float) -> np.ndarray:
        """Constant-velocity extrapolation of [p, v] over t (latency compensation) [3.5]."""
        x = self.x[0:6].copy()
        x[0:3] = x[0:3] + t * x[3:6]
        return x

    def update(self, z, H, R):
        S = H @ self.P @ H.T + R
        K = np.linalg.solve(S, H @ self.P).T
        self.x = self.x + K @ (z - H @ self.x)
        I_KH = np.eye(len(self.x)) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T  # Joseph form (symmetric, PSD)


def _wna_Q(q: float, h: float) -> np.ndarray:
    """Discrete process noise of a white-noise-acceleration model (per axis 2x2)."""
    return q * np.array([[h**3 / 3, h**2 / 2], [h**2 / 2, h]])


class MotorModel:
    """First-order collective-thrust model a_T' = (a_cmd - a_T)/tau_t, integrated exactly
    at the inner-loop rate. The planner's initial thrust state and the chaser KF both use
    it (on hardware the same model runs on the commanded PWM)."""

    def __init__(self, tau_t: float, a0: float):
        self.tau, self.a = tau_t, a0

    def step(self, a_cmd: float, h: float) -> float:
        self.a = a_cmd + (self.a - a_cmd) * np.exp(-h / self.tau)
        return self.a


class TargetKF(_KF):
    """Constant-velocity model, state [p, v] (6)."""

    def __init__(self, cfg: Config, p0, v0=None, h: float | None = None):
        h = cfg.est_dt if h is None else h
        F = np.eye(6)
        F[0:3, 3:6] = h * np.eye(3)
        Q = np.kron(_wna_Q(cfg.kf_target_qa, h), np.eye(3))
        P0 = np.diag([cfg.meas_noise_std**2 * 4] * 3 + [cfg.kf_target_P0_vel] * 3)
        v0 = np.zeros(3) if v0 is None else np.asarray(v0, float)
        super().__init__(np.r_[p0, v0].astype(float), P0, F, None, Q)
        self.H = np.hstack([np.eye(3), np.zeros((3, 3))])
        self.R = np.eye(3) * cfg.meas_noise_std**2

    def update_position(self, z):
        self.update(z, self.H, self.R)


class ChaserKF(_KF):
    """State [p, v, d] (9) with drag-aware exact discretisation; see module docstring."""

    def __init__(self, cfg: Config, p0, h: float | None = None):
        h = cfg.est_dt if h is None else h
        K = cfg.arr("drag_model")
        self.K = K
        E = np.exp(-K * h)
        p1 = _phi1(K, h)
        pd = np.where(K > 1e-9, (h - p1) / np.maximum(K, 1e-12), 0.5 * h * h)
        F = np.eye(9)
        F[0:3, 3:6] = np.diag(p1)
        F[0:3, 6:9] = np.diag(pd)
        F[3:6, 3:6] = np.diag(E)
        F[3:6, 6:9] = np.diag(p1)
        B = np.vstack([np.diag(pd), np.diag(p1), np.zeros((3, 3))])
        Q = np.zeros((9, 9))
        Q[0:6, 0:6] = np.kron(_wna_Q(cfg.kf_chaser_qv, h), np.eye(3))   # ordering [p(3), v(3)]
        Q[6:9, 6:9] = cfg.kf_chaser_qd * h * np.eye(3)
        x0 = np.zeros(9)
        x0[0:3] = p0
        P0 = np.diag([cfg.meas_noise_std**2 * 4] * 3 + [cfg.kf_chaser_P0_vel] * 3 + [cfg.kf_chaser_P0_d] * 3)
        super().__init__(x0, P0, F, B, Q)
        self.Hp = np.hstack([np.eye(3), np.zeros((3, 6))])
        self.Rp = np.eye(3) * cfg.meas_noise_std**2
        self.Ha = np.hstack([np.zeros((3, 3)), -np.diag(K), np.eye(3)])
        self.Ra = np.eye(3) * cfg.acc_noise_std**2
        self.g = cfg.g

    @staticmethod
    def thrust_input(R_hat: np.ndarray, aT_hat: float, g: float) -> np.ndarray:
        return aT_hat * R_hat[:, 2] - g * E3

    def update_position(self, z):
        self.update(z, self.Hp, self.Rp)

    def update_accel(self, acc_world_mean: np.ndarray, a_thr: np.ndarray, n_avg: int):
        """acc_world_mean: mean over n_avg raw samples of R_hat f_meas - g e3."""
        self.update(acc_world_mean - a_thr, self.Ha, self.Ra / n_avg)


class TargetKFLegacy(_KF):
    """Category-1 target filter: 10 Hz, initialised at the nominal velocity, Table I tuning."""

    def __init__(self, cfg: Config, p0, v0):
        dt = cfg.dt
        F = np.eye(6)
        F[0:3, 3:6] = dt * np.eye(3)
        super().__init__(np.r_[p0, v0].astype(float), np.eye(6) * 0.1, F, None,
                         np.diag([0.01] * 3 + [0.1] * 3))
        self.H = np.hstack([np.eye(3), np.zeros((3, 3))])
        self.R = np.eye(3) * 0.01

    def update_position(self, z):
        self.update(z, self.H, self.R)


class ChaserKFLegacy(_KF):
    """Category-1 filter: 10 Hz, position only, commanded acceleration as input."""

    def __init__(self, cfg: Config, p0):
        dt = cfg.dt
        F = np.eye(9)
        F[0:3, 3:6] = dt * np.eye(3)
        F[0:3, 6:9] = 0.5 * dt**2 * np.eye(3)
        F[3:6, 6:9] = dt * np.eye(3)
        B = np.zeros((9, 3))
        B[0:3] = 0.5 * dt**2 * np.eye(3)
        B[3:6] = dt * np.eye(3)
        qp, qv, qd = cfg.kf_legacy_Q
        x0 = np.zeros(9)
        x0[0:3] = p0
        super().__init__(x0, np.eye(9) * 0.1, F, B, np.diag([qp] * 3 + [qv] * 3 + [qd] * 3))
        self.Hp = np.hstack([np.eye(3), np.zeros((3, 6))])
        self.Rp = np.eye(3) * cfg.kf_legacy_R

    def update_position(self, z):
        self.update(z, self.Hp, self.Rp)


def make_target_filter(cfg: Config, zt0):
    """Target filter for cfg.target_predictor [sync_paper 4.6]."""
    if cfg.target_predictor == "cv":
        return TargetKF(cfg, zt0)
    from .prediction import TargetIMM, TargetKFCA
    return TargetKFCA(cfg, zt0) if cfg.target_predictor == "ca" else TargetIMM(cfg, zt0)
