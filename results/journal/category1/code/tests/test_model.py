"""Consistency checks for the NMPC model and subproblem. Run: python -m pytest tests"""
import numpy as np
import pytest

from docking import STATIC
from docking import dynamics as dyn
from docking.planner import ScpNmpc

CFG = STATIC.with_(u_max=12.96)
RNG = np.random.default_rng(0)


def _rand_state():
    x = RNG.normal(size=12)
    x[6:8] *= 0.3
    x[8] = 9.81 + RNG.normal()
    x[9:12] *= 0.3
    return x


def test_jacobians_match_finite_differences():
    x, u = _rand_state(), np.array([0.1, -0.2, 10.0])
    A, B = dyn.jacobians(x, CFG.tau_rp, CFG.tau_t)
    eps = 1e-6
    f0 = dyn.f(x, u, CFG.g, CFG.tau_rp, CFG.tau_t)
    A_fd = np.column_stack([(dyn.f(x + eps * e, u, CFG.g, CFG.tau_rp, CFG.tau_t) - f0) / eps for e in np.eye(12)])
    B_fd = np.column_stack([(dyn.f(x, u + eps * e, CFG.g, CFG.tau_rp, CFG.tau_t) - f0) / eps for e in np.eye(3)])
    assert np.allclose(A, A_fd, atol=1e-4) and np.allclose(B, B_fd, atol=1e-4)


def test_wind_trim_is_equilibrium():
    d = np.array([0.4, -0.7, 0.2])
    u = dyn.wind_trim(d, CFG.g)
    x = np.r_[np.zeros(6), u, d]
    assert np.allclose(dyn.f(x, u, CFG.g, CFG.tau_rp, CFG.tau_t)[3:9], 0.0, atol=1e-12)


def test_vectorised_subproblem_equals_euler_linearisation():
    pl = ScpNmpc(CFG)
    N = CFG.N
    Xr = np.array([_rand_state() for _ in range(N + 1)])
    Ur = np.column_stack([RNG.normal(size=(N, 2)) * 0.2, 9.81 + RNG.normal(size=N)])
    pT = np.tile([1.0, 0.0, 1.0], (N + 1, 1))
    pl._set_linearisation(Xr, Ur, pT)
    X = np.array([_rand_state() for _ in range(N + 1)])
    U = np.column_stack([RNG.normal(size=(N, 2)) * 0.2, 9.81 + RNG.normal(size=N)])
    pl.V["X"].value, pl.V["U"].value, pl.V["nu"].value = X, U, np.zeros((N, 12))
    expected = np.array([dyn.discretize(Xr[k], Ur[k], CFG.dt, CFG.g, CFG.tau_rp, CFG.tau_t)[0] @ X[k]
                         + dyn.discretize(Xr[k], Ur[k], CFG.dt, CFG.g, CFG.tau_rp, CFG.tau_t)[1] @ U[k]
                         + dyn.discretize(Xr[k], Ur[k], CFG.dt, CFG.g, CFG.tau_rp, CFG.tau_t)[2]
                         for k in range(N)])
    dyn_cons = pl.prob.constraints[1:5]   # position, velocity, attitude/thrust, disturbance rows
    for con, sl in zip(dyn_cons, [slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12)]):
        residual = con.args[0].value - con.args[1].value   # lhs - rhs with nu = 0
        assert np.allclose(X[1:, sl] - residual, expected[:, sl], atol=1e-9)


def test_subproblem_is_dpp():
    assert ScpNmpc(CFG).prob.is_dpp()
