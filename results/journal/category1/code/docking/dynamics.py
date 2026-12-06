"""Reduced-order NMPC model (paper Eq. 2-4) and its linearisation (Eq. 5-6).

State x = [p(3), v(3), phi, theta, a_T, d(3)]  (12)
Input u = [phi_cmd, theta_cmd, a_cmd]         (3)

d is a *lumped disturbance acceleration* [m/s^2] estimated online by the chaser KF. It
captures wind drag plus any unmodelled force; the physical wind (a velocity, m/s) lives
only in the simulator (see environment.py). [sync_paper 1.6]
"""
from __future__ import annotations

import numpy as np

NX, NU = 12, 3


def f(x: np.ndarray, u: np.ndarray, g: float, tau_rp: float, tau_t: float) -> np.ndarray:
    phi, theta, aT = x[6], x[7], x[8]
    d = x[9:12]
    return np.array([
        x[3], x[4], x[5],
        aT * np.sin(theta) + d[0],
        -aT * np.sin(phi) * np.cos(theta) + d[1],
        aT * np.cos(phi) * np.cos(theta) - g + d[2],
        (u[0] - phi) / tau_rp,
        (u[1] - theta) / tau_rp,
        (u[2] - aT) / tau_t,
        0.0, 0.0, 0.0,
    ])


def jacobians(x: np.ndarray, tau_rp: float, tau_t: float) -> tuple[np.ndarray, np.ndarray]:
    phi, theta, aT = x[6], x[7], x[8]
    sp, cp_, st, ct = np.sin(phi), np.cos(phi), np.sin(theta), np.cos(theta)
    A = np.zeros((NX, NX))
    A[0, 3] = A[1, 4] = A[2, 5] = 1.0
    A[3, 7] = aT * ct
    A[3, 8] = st
    A[4, 6] = -aT * cp_ * ct
    A[4, 7] = aT * sp * st
    A[4, 8] = -sp * ct
    A[5, 6] = -aT * sp * ct
    A[5, 7] = -aT * cp_ * st
    A[5, 8] = cp_ * ct
    A[6, 6] = A[7, 7] = -1.0 / tau_rp
    A[8, 8] = -1.0 / tau_t
    A[3:6, 9:12] = np.eye(3)
    B = np.zeros((NX, NU))
    B[6, 0] = B[7, 1] = 1.0 / tau_rp
    B[8, 2] = 1.0 / tau_t
    return A, B


def discretize(xbar, ubar, dt, g, tau_rp, tau_t):
    """Forward-Euler affine model x_{k+1} = Ad x_k + Bd u_k + c  (paper Eq. 6)."""
    A, B = jacobians(xbar, tau_rp, tau_t)
    fx = f(xbar, ubar, g, tau_rp, tau_t)
    Ad = np.eye(NX) + dt * A
    Bd = dt * B
    c = dt * (fx - A @ xbar - B @ ubar)
    return Ad, Bd, c


def step(x, u, dt, g, tau_rp, tau_t):
    """Nonlinear discrete map consistent with discretize()."""
    return x + dt * f(x, u, g, tau_rp, tau_t)


def thrust_acceleration(u: np.ndarray, g: float) -> np.ndarray:
    """World-frame net acceleration commanded by u = [phi, theta, a_T] (gravity included)."""
    phi, theta, aT = u
    return np.array([aT * np.sin(theta), -aT * np.sin(phi) * np.cos(theta),
                     aT * np.cos(phi) * np.cos(theta) - g])


def wind_trim(d: np.ndarray, g: float) -> np.ndarray:
    """Equilibrium input [phi, theta, a_T] that cancels gravity and the disturbance d:
    a_T * dir(phi, theta) = g e3 - d.  Penalising deviation from this trim instead of from
    zero attitude removes the steady-state offset under wind. [sync_paper 1.3]"""
    req = np.array([-d[0], -d[1], g - d[2]])
    aT = float(np.linalg.norm(req))
    theta = float(np.arcsin(np.clip(req[0] / aT, -1.0, 1.0)))
    phi = float(np.arctan2(-req[1], req[2]))
    return np.array([phi, theta, aT])


def euler_from_quat(q: np.ndarray) -> tuple[float, float, float]:
    """MuJoCo quaternion (w, x, y, z) -> roll, pitch, yaw (ZYX)."""
    w, x, y, z = q
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return float(roll), float(pitch), float(yaw)
