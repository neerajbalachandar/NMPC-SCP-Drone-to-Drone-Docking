"""Reduced-order NMPC model (paper Eq. 2-4), its exact discretisation and linearisation.

State x = [p(3), v(3), phi, theta, a_T, d(3)]  (12)
Input u = [phi_cmd, theta_cmd, a_cmd]         (3)

Continuous model
    p'   = v
    v'   = a_T b3(phi, theta) - g e3 - K v + d
    att' = (u - att) / tau,   att = [phi, theta, a_T],  tau = [tau_rp, tau_rp, tau_t]
    d'   = 0
b3 is the body z-axis (thrust direction) in the world frame for the ZYX (yaw-pitch-roll)
convention at zero yaw:  b3 = Ry(theta) Rx(phi) e3 = [cos(phi) sin(theta), -sin(phi),
cos(phi) cos(theta)].  The inner attitude loop uses the same convention, and the
measured (phi, theta) are extracted from the measured b3, so the model is exact for any
yaw. [sync_paper 2.2]

K = diag(k_xy, k_xy, k_z) is a linear aerodynamic drag identified from the plant (rotor
drag + body drag, tools/identify_plant.py) and d is the remaining disturbance
acceleration (mostly K w, w = wind velocity), estimated online. [sync_paper 2.13]

Discretisation [sync_paper 2.1]: the input is held constant over each sample (ZOH), as it
is applied. The lags and the drag are linear, so they are integrated exactly; the only
nonlinear term, a_T b3(att(s)), is integrated along the exact lag trajectory
att(s) = u + (att_k - u) exp(-s/tau) with Gauss-Legendre quadrature. The forward-Euler map
of the paper (Eq. 6) is kept as scheme="euler" for comparison only: with dt = 0.1 s and
tau_t = 0.05 s it maps the thrust lag to a_{k+1} = 2 a_cmd - a_k (a pole at -1).
"""
from __future__ import annotations

import numpy as np

NX, NU = 12, 3
E3 = np.array([0.0, 0.0, 1.0])


# ----------------------------------------------------------------- kinematics
def thrust_dir(phi, theta):
    """b3(phi, theta), vectorised over leading dimensions."""
    cp_, sp, ct, st = np.cos(phi), np.sin(phi), np.cos(theta), np.sin(theta)
    return np.stack([cp_ * st, -sp, cp_ * ct], axis=-1)


def thrust_acc(att: np.ndarray, g: float) -> np.ndarray:
    """a_T b3(phi, theta) - g e3 for att = [..., (phi, theta, a_T)]."""
    return att[..., 2:3] * thrust_dir(att[..., 0], att[..., 1]) - g * E3


def thrust_acc_jac(att: np.ndarray) -> np.ndarray:
    """d(a_T b3)/d(phi, theta, a_T), shape (..., 3, 3), rows = world axis."""
    phi, theta, aT = att[..., 0], att[..., 1], att[..., 2]
    cp_, sp, ct, st = np.cos(phi), np.sin(phi), np.cos(theta), np.sin(theta)
    J = np.zeros(att.shape[:-1] + (3, 3))
    J[..., 0, 0], J[..., 0, 1], J[..., 0, 2] = -aT * sp * st, aT * cp_ * ct, cp_ * st
    J[..., 1, 0], J[..., 1, 2] = -aT * cp_, -sp
    J[..., 2, 0], J[..., 2, 1], J[..., 2, 2] = -aT * sp * ct, -aT * cp_ * st, cp_ * ct
    return J


def tilt_from_R(R: np.ndarray) -> tuple[float, float]:
    """(phi, theta) of the model from a body-to-world rotation matrix: b3 = R e3."""
    b3 = R[:, 2]
    return float(-np.arcsin(np.clip(b3[1], -1.0, 1.0))), float(np.arctan2(b3[0], b3[2]))


def R_from_euler_zyx(phi: float, theta: float, psi: float) -> np.ndarray:
    """R = Rz(psi) Ry(theta) Rx(phi)."""
    cf, sf, ct, st, cs, ss = np.cos(phi), np.sin(phi), np.cos(theta), np.sin(theta), np.cos(psi), np.sin(psi)
    return np.array([[cs * ct, cs * st * sf - ss * cf, cs * st * cf + ss * sf],
                     [ss * ct, ss * st * sf + cs * cf, ss * st * cf - cs * sf],
                     [-st, ct * sf, ct * cf]])


def yaw_from_R(R: np.ndarray) -> float:
    return float(np.arctan2(R[1, 0], R[0, 0]))


def wind_trim(d: np.ndarray, g: float, K: np.ndarray | None = None,
              v_ref: np.ndarray | None = None) -> np.ndarray:
    """Equilibrium input [phi, theta, a_T] that holds velocity v_ref (default 0) against
    gravity, drag and the disturbance d:  a_T b3 = g e3 + K v_ref - d.  [sync_paper 1.3]"""
    req = g * E3 - d
    if K is not None and v_ref is not None:
        req = req + K * v_ref
    aT = float(np.linalg.norm(req))
    b3 = req / aT
    return np.array([-np.arcsin(np.clip(b3[1], -1.0, 1.0)), np.arctan2(b3[0], b3[2]), aT])


def f(x: np.ndarray, u: np.ndarray, g: float, tau: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Continuous-time model (used by the tests)."""
    return np.r_[x[3:6], thrust_acc(x[6:9], g) - K * x[3:6] + x[9:12], (u - x[6:9]) / tau, np.zeros(3)]


# ----------------------------------------------------------- discretisation
def _phi1(k, h):
    """int_0^h exp(-k s) ds, elementwise, k >= 0."""
    k = np.asarray(k, float)
    return np.where(k > 1e-9, -np.expm1(-k * h) / np.maximum(k, 1e-12), h)


class DiscreteModel:
    """x_{k+1} = F(x_k, u_k) and its affine linearisation, vectorised over the horizon.

    Both schemes share one affine structure, which the planner parametrises:
        p+   = p + c_pv*v + c_pd*d + Gp_att att + Gp_u u + cp
        v+   = c_vv*v + c_vd*d + Gv_att att + Gv_u u + cv
        att+ = lag*att + (1 - lag)*u
        d+   = d
    (c_*, lag: constant vectors; G*: per-step 3x3; cp, cv: per-step affine terms).
    """

    def __init__(self, dt: float, g: float, tau, K, scheme: str = "zoh", n_quad: int = 5):
        self.dt, self.g, self.scheme = dt, g, scheme
        self.tau = np.asarray(tau, float)
        self.K = np.asarray(K, float)
        h, K = dt, self.K
        if scheme == "zoh":
            E = np.exp(-K * h)
            p1 = _phi1(K, h)
            self.c_pv, self.c_vv, self.c_vd = p1, E, p1
            self.c_pd = np.where(K > 1e-9, (h - p1) / np.maximum(K, 1e-12), 0.5 * h * h)
            self.lag = np.exp(-h / self.tau)
            xg, wg = np.polynomial.legendre.leggauss(n_quad)
            s = 0.5 * h * (xg + 1.0)
            w = 0.5 * h * wg
            r = h - s
            self.Wv = w[:, None] * np.exp(-np.outer(r, K))                 # (q, 3) per world axis
            self.Wp = w[:, None] * np.stack([_phi1(K, ri) for ri in r])   # (q, 3)
            self.e_att = np.exp(-np.outer(s, 1.0 / self.tau))              # (q, 3) per att comp.
        elif scheme == "euler":
            self.c_pv, self.c_pd = np.full(3, h), np.zeros(3)
            self.c_vv, self.c_vd = 1.0 - K * h, np.full(3, h)
            self.lag = 1.0 - h / self.tau
        else:
            raise ValueError(scheme)

    # nonlinear map ---------------------------------------------------------
    def step(self, X: np.ndarray, U: np.ndarray) -> np.ndarray:
        X, U = np.asarray(X, float), np.asarray(U, float)
        p, v, att, d = X[..., 0:3], X[..., 3:6], X[..., 6:9], X[..., 9:12]
        if self.scheme == "zoh":
            atts = U[..., None, :] + (att - U)[..., None, :] * self.e_att    # (..., q, 3)
            acc = thrust_acc(atts, self.g)                                    # (..., q, 3)
            Iv = np.sum(self.Wv * acc, axis=-2)
            Ip = np.sum(self.Wp * acc, axis=-2)
        else:
            a0 = thrust_acc(att, self.g)
            Iv, Ip = self.dt * a0, np.zeros_like(a0)
        out = np.empty_like(X)
        out[..., 0:3] = p + self.c_pv * v + self.c_pd * d + Ip
        out[..., 3:6] = self.c_vv * v + self.c_vd * d + Iv
        out[..., 6:9] = self.lag * att + (1.0 - self.lag) * U
        out[..., 9:12] = d
        return out

    # affine linearisation ----------------------------------------------------
    def linearise(self, X: np.ndarray, U: np.ndarray):
        """For X (N, 12), U (N, 3): returns Gp_att, Gp_u, Gv_att, Gv_u (N, 3, 3), cp, cv (N, 3)."""
        att = X[:, 6:9]
        N = X.shape[0]
        if self.scheme == "zoh":
            atts = U[:, None, :] + (att - U)[:, None, :] * self.e_att       # (N, q, 3)
            acc = thrust_acc(atts, self.g)
            J = thrust_acc_jac(atts)                                          # (N, q, 3, 3)
            Ja = J * self.e_att[None, :, None, :]                             # d/d att0
            Ju = J * (1.0 - self.e_att)[None, :, None, :]                     # d/d u
            Gv_att = np.einsum("qi,nqij->nij", self.Wv, Ja)
            Gv_u = np.einsum("qi,nqij->nij", self.Wv, Ju)
            Gp_att = np.einsum("qi,nqij->nij", self.Wp, Ja)
            Gp_u = np.einsum("qi,nqij->nij", self.Wp, Ju)
            Iv = np.sum(self.Wv * acc, axis=1)
            Ip = np.sum(self.Wp * acc, axis=1)
        else:
            Gv_att = self.dt * thrust_acc_jac(att)
            Gv_u = Gp_att = Gp_u = np.zeros((N, 3, 3))
            Iv, Ip = self.dt * thrust_acc(att, self.g), np.zeros((N, 3))
        lin = lambda G1, G2: np.einsum("nij,nj->ni", G1, att) + np.einsum("nij,nj->ni", G2, U)
        cp = Ip - lin(Gp_att, Gp_u)
        cv = Iv - lin(Gv_att, Gv_u)
        return Gp_att, Gp_u, Gv_att, Gv_u, cp, cv
