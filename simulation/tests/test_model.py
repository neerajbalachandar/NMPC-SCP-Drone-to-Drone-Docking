"""Consistency checks for the NMPC model, its discretisation, the subproblem and the
estimator. Run: python -m pytest tests"""
import numpy as np
import pytest

from docking import STATIC
from docking import dynamics as dyn
from docking.estimation import ChaserKF
from docking.planner import ScpNmpc

CFG = STATIC.with_(u_max=12.96)
TAU = np.array([CFG.tau_rp, CFG.tau_rp, CFG.tau_t])
K = CFG.arr("drag_model")
RNG = np.random.default_rng(0)


def _rand_state():
    x = RNG.normal(size=12)
    x[6:8] *= 0.3
    x[8] = 9.81 + RNG.normal()
    x[9:12] *= 0.3
    return x


def _rand_input(n=None):
    shape = (3,) if n is None else (n, 3)
    u = RNG.normal(size=shape) * np.array([0.2, 0.2, 1.0])
    u[..., 2] += 9.81
    return u


def _rk4_flow(x, u, h, n=400):
    """Reference: continuous model integrated with RK4, input held (ZOH)."""
    f = lambda z: dyn.f(z, u, CFG.g, TAU, K)
    dt = h / n
    for _ in range(n):
        k1 = f(x); k2 = f(x + dt / 2 * k1); k3 = f(x + dt / 2 * k2); k4 = f(x + dt * k3)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def test_thrust_jacobian_matches_finite_differences():
    att = np.array([0.2, -0.3, 10.0])
    J = dyn.thrust_acc_jac(att)
    eps = 1e-6
    J_fd = np.column_stack([(dyn.thrust_acc(att + eps * e, CFG.g) - dyn.thrust_acc(att - eps * e, CFG.g)) / (2 * eps)
                            for e in np.eye(3)])
    assert np.allclose(J, J_fd, atol=1e-6)


def test_thrust_direction_is_body_z_for_any_yaw():
    """[2.2] The model's (phi, theta) extracted from R reproduce b3 = R e3 exactly, for any yaw."""
    for _ in range(20):
        phi, theta, psi = RNG.uniform(-0.6, 0.6), RNG.uniform(-0.6, 0.6), RNG.uniform(-np.pi, np.pi)
        R = dyn.R_from_euler_zyx(phi, theta, psi)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
        ph, th = dyn.tilt_from_R(R)
        assert np.allclose(dyn.thrust_dir(ph, th), R[:, 2], atol=1e-12)
        if abs(psi) < 1e-12:
            assert np.allclose([ph, th], [phi, theta])
    R0 = dyn.R_from_euler_zyx(0.3, -0.2, 0.0)
    assert np.allclose(dyn.tilt_from_R(R0), [0.3, -0.2])


def test_zoh_step_is_exact_flow():
    """[2.1] The ZOH map equals the continuous flow (RK4 reference) to quadrature accuracy;
    forward Euler is off by orders of magnitude and its thrust lag overshoots."""
    m = dyn.DiscreteModel(CFG.dt, CFG.g, TAU, K, scheme="zoh")
    me = dyn.DiscreteModel(CFG.dt, CFG.g, TAU, K, scheme="euler")
    for _ in range(5):
        x, u = _rand_state(), _rand_input()
        ref = _rk4_flow(x, u, CFG.dt)
        assert np.max(np.abs(m.step(x, u) - ref)) < 1e-7
        assert np.max(np.abs(me.step(x, u) - ref)) > 1e-3
    assert np.allclose(me.lag[2], 1 - CFG.dt / CFG.tau_t) and me.lag[2] == pytest.approx(-1.0)


def test_linearisation_matches_finite_differences():
    for scheme in ("zoh", "euler"):
        m = dyn.DiscreteModel(CFG.dt, CFG.g, TAU, K, scheme=scheme)
        N = 4
        X = np.array([_rand_state() for _ in range(N)])
        U = _rand_input(N)
        Gp_att, Gp_u, Gv_att, Gv_u, cp, cv = m.linearise(X, U)
        F = m.step(X, U)
        # affine model reproduces F at the reference point
        assert np.allclose(X[:, 0:3] + m.c_pv * X[:, 3:6] + m.c_pd * X[:, 9:12]
                           + np.einsum("nij,nj->ni", Gp_att, X[:, 6:9]) + np.einsum("nij,nj->ni", Gp_u, U) + cp,
                           F[:, 0:3], atol=1e-10)
        assert np.allclose(m.c_vv * X[:, 3:6] + m.c_vd * X[:, 9:12]
                           + np.einsum("nij,nj->ni", Gv_att, X[:, 6:9]) + np.einsum("nij,nj->ni", Gv_u, U) + cv,
                           F[:, 3:6], atol=1e-10)
        eps = 1e-6
        for j in range(3):
            dX = np.zeros_like(X); dX[:, 6 + j] = eps
            dU = np.zeros_like(U); dU[:, j] = eps
            fd_a = (m.step(X + dX, U) - m.step(X - dX, U)) / (2 * eps)
            fd_u = (m.step(X, U + dU) - m.step(X, U - dU)) / (2 * eps)
            assert np.allclose(Gp_att[:, :, j], fd_a[:, 0:3], atol=1e-6)
            assert np.allclose(Gv_att[:, :, j], fd_a[:, 3:6], atol=1e-6)
            assert np.allclose(Gp_u[:, :, j], fd_u[:, 0:3], atol=1e-6)
            assert np.allclose(Gv_u[:, :, j], fd_u[:, 3:6], atol=1e-6)


def test_wind_trim_is_relative_equilibrium():
    d, vT = np.array([0.4, -0.7, 0.2]), np.array([0.15, 0.1, -0.05])
    u = dyn.wind_trim(d, CFG.g, K, vT)
    x = np.r_[np.zeros(3), vT, u, d]
    assert np.allclose(dyn.f(x, u, CFG.g, TAU, K)[3:9], 0.0, atol=1e-12)


@pytest.mark.parametrize("scheme", ["zoh", "euler"])
def test_vectorised_subproblem_equals_affine_model(scheme):
    cfg = CFG.with_(discretization=scheme)
    pl = ScpNmpc(cfg)
    N = cfg.N
    Xr = np.array([_rand_state() for _ in range(N + 1)])
    Ur = _rand_input(N)
    pT = np.tile([1.0, 0.0, 1.0], (N + 1, 1))
    pl._set_linearisation(Xr, Ur, pT)
    X = np.array([_rand_state() for _ in range(N + 1)])
    U = _rand_input(N)
    pl.V["X"].value, pl.V["U"].value, pl.V["nu"].value = X, U, np.zeros((N, 12))
    m = pl.model
    Gp_att, Gp_u, Gv_att, Gv_u, cp, cv = m.linearise(Xr[:N], Ur)
    lin = lambda Ga, Gu: np.einsum("nij,nj->ni", Ga, X[:N, 6:9]) + np.einsum("nij,nj->ni", Gu, U)
    expected = np.hstack([
        X[:N, 0:3] + m.c_pv * X[:N, 3:6] + m.c_pd * X[:N, 9:12] + lin(Gp_att, Gp_u) + cp,
        m.c_vv * X[:N, 3:6] + m.c_vd * X[:N, 9:12] + lin(Gv_att, Gv_u) + cv,
        m.lag * X[:N, 6:9] + (1 - m.lag) * U,
        X[:N, 9:12]])
    dyn_cons = pl.prob.constraints[1:5]   # position, velocity, attitude/thrust, disturbance rows
    for con, sl in zip(dyn_cons, [slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12)]):
        residual = con.args[0].value - con.args[1].value   # lhs - rhs with nu = 0
        assert np.allclose(X[1:, sl] - residual, expected[:, sl], atol=1e-9)


def test_subproblem_is_dpp():
    assert ScpNmpc(CFG).prob.is_dpp()
    assert ScpNmpc(CFG.with_(terminal_equilibrium=True)).prob.is_dpp()


def test_chaser_kf_recovers_disturbance_and_velocity():
    """[2.6] Synthetic flight with constant d: the position + accelerometer KF converges."""
    cfg = CFG
    rng = np.random.default_rng(1)
    h = cfg.est_dt
    kf = ChaserKF(cfg, np.zeros(3), h=h)
    d = np.array([0.3, -0.2, 0.1])
    p, v = np.zeros(3), np.zeros(3)
    for k in range(400):
        a_thr = np.array([0.5 * np.sin(0.02 * k), 0.3 * np.cos(0.03 * k), 0.0])
        a = a_thr - K * v + d
        v_new = v + h * a
        p = p + h * 0.5 * (v + v_new)
        v = v_new
        kf.predict(a_thr)
        kf.update_accel(a + rng.normal(0, cfg.acc_noise_std / np.sqrt(5), 3), a_thr, 1)
        kf.update_position(p + rng.normal(0, cfg.meas_noise_std, 3))
    assert np.linalg.norm(kf.x[6:9] - d) < 0.05
    assert np.linalg.norm(kf.x[3:6] - v) < 0.03
