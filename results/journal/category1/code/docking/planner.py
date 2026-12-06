"""SCP-based NMPC for drone-to-drone docking (paper Sec. III).

The convex subproblem (SOCP) is built ONCE, vectorised over the horizon, with cvxpy
Parameters (DPP); each SCP iteration only updates numbers and calls Clarabel. The original
code rebuilt and recompiled the problem every iteration (~1.6 s per NMPC step).
[sync_paper 1.10]

Subproblem at SCP iterate (X_ref, U_ref), k = 0..N-1 stage, N terminal:
  min  sum_k ||p_k - p_aim,k||_Q^2 + Qv||v_k - v_T||^2 + Qa||att_k - att_trim||^2
             + ||u_k - u_trim||_R^2 + rho_nu||nu_k||^2                          (Eq. 11)
       + ||p_N - p_aim,N||_Qf^2 + Qfv||v_N - v_T||^2 + Qfa||att_N - att_trim||^2 (Eq. 12)
       + rho_c sum sigma_cone + rho_alpha sum sigma_alpha + rho_u sum ||u_k - u_ref,k||^2
  s.t. x_0 = x_hat;  x_{k+1} = x_k + dt (f_k + A_k dx_k + B_k du_k) + nu_k       (Eq. 6, 14)
       ||x_k - x_ref,k||_inf <= r (k>=1),  ||u_k - u_ref,k||_inf <= r          (Eq. 13)
       |phi_cmd|,|theta_cmd| <= tilt_max,  u_min <= a_cmd <= u_max             (Eq. 15)
       ||v_k|| <= v_max                                                        (Eq. 16)
       ||p_k - p_apex,k|| cos(theta_dock) <= -n_app^T (p_k - p_apex,k) + sigma_cone,k (Eq. 17)
       alpha_lin,k >= alpha_min - sigma_alpha,k  (sphere-hull DCOL, linearised)  (Eq. 18)
       n_obs,k^T (p_k - p_o) >= R_o + r_safe                                   (Eq. 19)

Only the velocity rows of the model are nonlinear, so the linearisation is parametrised by
the 3x3 block dv/d(phi, theta, a_T) and an affine term per step; every other row is exact.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import cvxpy as cp
import numpy as np

from . import dynamics as dyn
from .config import Config, docking_frame

NX, NU = dyn.NX, dyn.NU


@dataclass
class PlanInfo:
    iters: int
    accepted: int
    converged: bool
    trust_radius: float
    cost: float
    delta: float
    solver_time: float      # sum of Clarabel solve times [s]
    wall_time: float        # whole NMPC step incl. linearisation and cvxpy overhead [s]
    max_nu: float           # max |x_{k+1} - F(x_k,u_k)| of the applied plan, k>=1
    min_alpha_plan: float
    status: str


def _chol_rows(diag_dock, n_app):
    """L with ||e||_Q^2 = ||e @ L||^2 for row vectors e, Q = R diag(q) R^T."""
    R = docking_frame(n_app)
    return R @ np.diag(np.sqrt(np.asarray(diag_dock, float)))


class ScpNmpc:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        if cfg.u_max is None:
            raise ValueError("cfg.u_max must be set (derive it from the actuator, see sim.py)")
        self.N = cfg.N
        self.n_app = cfg.arr("n_app") / np.linalg.norm(cfg.arr("n_app"))
        self.rsum = cfg.r_chaser + cfg.r_target
        self._build()
        self.X_ref = None
        self.U_ref = None
        self.r = cfg.trust_r0

    # ------------------------------------------------------------------ build
    def _build(self):
        c, N, dt = self.cfg, self.N, self.cfg.dt
        X = cp.Variable((N + 1, NX), name="X")
        U = cp.Variable((N, NU), name="U")
        nu = cp.Variable((N, NX), name="nu")
        s_cone = cp.Variable(N, nonneg=True, name="s_cone")
        s_alpha = cp.Variable(N, nonneg=True, name="s_alpha")

        P = {
            "x0": cp.Parameter(NX),
            "M": [cp.Parameter((N, 3)) for _ in range(3)],  # column j of dv/d(phi,theta,aT)
            "cv": cp.Parameter((N, 3)),                      # affine term of the velocity rows
            "X_ref": cp.Parameter((N + 1, NX)),
            "U_ref": cp.Parameter((N, NU)),
            "p_aim": cp.Parameter((N + 1, 3)),
            "apex": cp.Parameter((N, 3)),                    # cone apex for k = 1..N
            "v_T": cp.Parameter(3),
            "att_trim": cp.Parameter(2),
            "u_trim": cp.Parameter(NU),
            "rho_cone": cp.Parameter(nonneg=True),
            "n_obs": cp.Parameter((N, 3)),
            "rhs_obs": cp.Parameter(N),
            "n_col": cp.Parameter((N, 3)),
            "rhs_col": cp.Parameter(N),
            "r": cp.Parameter(nonneg=True),
        }
        Lq = _chol_rows(c.Q_pos, self.n_app)
        Lf = _chol_rows(c.Qf_pos, self.n_app)
        sqrtR = np.sqrt(np.asarray(c.R_u, float))
        ones_N = np.ones((N, 1))

        Xs, Xn = X[:N], X[1:]
        stage = (cp.sum_squares((Xs[:, 0:3] - P["p_aim"][:N]) @ Lq)
                 + c.Q_vel * cp.sum_squares(Xs[:, 3:6] - ones_N @ cp.reshape(P["v_T"], (1, 3), order="C"))
                 + c.Q_att * cp.sum_squares(Xs[:, 6:8] - ones_N @ cp.reshape(P["att_trim"], (1, 2), order="C"))
                 + cp.sum_squares((U - ones_N @ cp.reshape(P["u_trim"], (1, 3), order="C")) @ np.diag(sqrtR)))
        terminal = (cp.sum_squares((X[N, 0:3] - P["p_aim"][N]) @ Lf)
                    + c.Qf_vel * cp.sum_squares(X[N, 3:6] - P["v_T"])
                    + c.Qf_att * cp.sum_squares(X[N, 6:8] - P["att_trim"]))
        penalties = (c.rho_nu * cp.sum_squares(nu)
                     + P["rho_cone"] * cp.sum(s_cone)
                     + c.rho_alpha * cp.sum(s_alpha))
        cost_true = stage + terminal + penalties
        prox = c.rho_u * cp.sum_squares(U - P["U_ref"])

        att = Xs[:, 6:9]
        thrust_dir = sum(cp.multiply(P["M"][j], att[:, j:j + 1] @ np.ones((1, 3))) for j in range(3))
        inv_tau = np.array([1 / c.tau_rp, 1 / c.tau_rp, 1 / c.tau_t])
        cons = [
            X[0] == P["x0"],
            # position: exact (linear)
            Xn[:, 0:3] == Xs[:, 0:3] + dt * Xs[:, 3:6] + nu[:, 0:3],
            # velocity: linearised thrust direction + disturbance
            Xn[:, 3:6] == Xs[:, 3:6] + dt * (thrust_dir + Xs[:, 9:12]) + P["cv"] + nu[:, 3:6],
            # attitude / thrust first-order lags: exact (linear)
            Xn[:, 6:9] == att + dt * cp.multiply(U - att, np.ones((N, 1)) @ inv_tau[None]) + nu[:, 6:9],
            # disturbance constant over the horizon
            Xn[:, 9:12] == Xs[:, 9:12] + nu[:, 9:12],
            cp.abs(Xn - P["X_ref"][1:]) <= P["r"],
            cp.abs(U - P["U_ref"]) <= P["r"],
            cp.abs(U[:, 0:2]) <= c.max_tilt,
            U[:, 2] >= c.u_min,
            U[:, 2] <= c.u_max,
            cp.norm(Xn[:, 3:6], 2, axis=1) <= c.v_max,
            cp.sum(cp.multiply(P["n_obs"], Xn[:, 0:3]), axis=1) >= P["rhs_obs"],
            cp.sum(cp.multiply(P["n_col"], Xn[:, 0:3]), axis=1) >= P["rhs_col"] - self.rsum * s_alpha,
        ]
        rel = Xn[:, 0:3] - P["apex"]
        cons.append(np.cos(c.cone_half_angle) * cp.norm(rel, 2, axis=1) <= -(rel @ self.n_app) + s_cone)

        self.prob = cp.Problem(cp.Minimize(cost_true + prox), cons)
        assert self.prob.is_dpp(), "subproblem must be DPP for fast re-solves"
        self.V = dict(X=X, U=U, nu=nu, s_cone=s_cone, s_alpha=s_alpha)
        self.P = P
        self.cost_true = cost_true

    # ----------------------------------------------------------- geometry
    def target_prediction(self, x_tar_hat: np.ndarray) -> np.ndarray:
        """Constant-velocity prediction of the target centre for k = 0..N (Sec. II-D)."""
        k = np.arange(self.N + 1)[:, None]
        return x_tar_hat[0:3] + k * self.cfg.dt * x_tar_hat[3:6]

    def port_from_target(self, p_T: np.ndarray) -> np.ndarray:
        return p_T - self.n_app * self.cfg.d_port

    def apex_from_target(self, p_T: np.ndarray) -> np.ndarray:
        return self.port_from_target(p_T) + self.n_app * self.cfg.d_apex

    def _nonlinear_alpha(self, X: np.ndarray, pT: np.ndarray) -> np.ndarray:
        return np.linalg.norm(X[:, 0:3] - pT, axis=1) / self.rsum

    # ------------------------------------------------------------ evaluation
    def _defects(self, X, U):
        c = self.cfg
        return np.array([X[k + 1] - dyn.step(X[k], U[k], c.dt, c.g, c.tau_rp, c.tau_t)
                         for k in range(self.N)])

    def _true_cost(self, X, U, apex, pT) -> float:
        """Penalised nonlinear cost J(X, U): the subproblem objective without the proximal
        term, evaluated with the true-dynamics defects in place of nu and the exact
        (non-linearised) cone / collision violations in place of the slacks."""
        c = self.cfg
        rel = X[1:, 0:3] - apex
        cone_v = np.cos(c.cone_half_angle) * np.linalg.norm(rel, axis=1) + rel @ self.n_app
        alpha = self._nonlinear_alpha(X[1:], pT[1:])
        self.V["X"].value = X
        self.V["U"].value = U
        self.V["nu"].value = self._defects(X, U)
        self.V["s_cone"].value = np.maximum(cone_v, 0.0)
        self.V["s_alpha"].value = np.maximum(c.alpha_min - alpha, 0.0)
        return float(self.cost_true.value)

    # ------------------------------------------------------------------ solve
    def _initial_guess(self, x0, p_aim, u_trim):
        N = self.N
        X = np.zeros((N + 1, NX))
        for k in range(N + 1):
            a = k / N
            X[k, 0:3] = x0[0:3] + a * (p_aim[k] - x0[0:3])
            X[k, 1] += 0.5 * np.sin(np.pi * a)  # lateral bias to start around the obstacle
            X[k, 8] = u_trim[2]
            X[k, 9:12] = x0[9:12]
        X[0] = x0
        U = np.tile(u_trim, (N, 1))
        return X, U

    def solve(self, x0: np.ndarray, x_tar_hat: np.ndarray, phase: int) -> tuple[np.ndarray, PlanInfo]:
        t_wall = time.perf_counter()
        c, P = self.cfg, self.P

        pT = self.target_prediction(x_tar_hat)
        port = self.port_from_target(pT)
        apex = self.apex_from_target(pT)[1:]
        p_aim = port - self.n_app * (c.standoff if phase == 0 else 0.0)
        u_trim = dyn.wind_trim(x0[9:12], c.g)
        u_trim[2] = np.clip(u_trim[2], c.u_min, c.u_max)

        if self.X_ref is None:
            self.X_ref, self.U_ref = self._initial_guess(x0, p_aim, u_trim)
        else:  # shift the previous solution (receding-horizon warm start)
            self.X_ref = np.vstack([self.X_ref[1:], self.X_ref[-1:]])
            self.U_ref = np.vstack([self.U_ref[1:], u_trim[None]])
            self.X_ref[:, 9:12] = x0[9:12]   # disturbance estimate is constant over the horizon
            self.X_ref[0] = x0
            self.r = max(self.r, 0.5 * c.trust_r0)

        P["x0"].value = x0
        P["p_aim"].value = p_aim
        P["apex"].value = apex
        P["v_T"].value = x_tar_hat[3:6]
        P["att_trim"].value = u_trim[0:2]
        P["u_trim"].value = u_trim
        P["rho_cone"].value = c.rho_cone if phase == 1 else 0.0

        solver_time, accepted, delta, status, converged = 0.0, 0, np.inf, "not_run", False
        ratio = c.trust_mode == "ratio"
        J_ref = self._true_cost(self.X_ref, self.U_ref, apex, pT) if ratio else None
        it = 0
        for it in range(1, c.max_scp_iters + 1):
            self._set_linearisation(self.X_ref, self.U_ref, pT)
            P["r"].value = self.r
            try:
                self.prob.solve(solver=cp.CLARABEL)
                status = self.prob.status
            except cp.error.SolverError:
                status = "solver_error"
            if self.prob.solver_stats is not None and self.prob.solver_stats.solve_time:
                solver_time += self.prob.solver_stats.solve_time
            if status not in ("optimal", "optimal_inaccurate"):
                self.r = max(0.5 * self.r, c.trust_r_min)
                continue
            Xn, Un = self.V["X"].value.copy(), self.V["U"].value.copy()

            if ratio:  # SCvx-style acceptance and trust-region update [sync_paper 1.11]
                J_lin = float(self.cost_true.value)
                J_new = self._true_cost(Xn, Un, apex, pT)
                pred = J_ref - J_lin
                rho = 1.0 if pred <= 1e-9 * max(1.0, abs(J_ref)) else (J_ref - J_new) / pred
                if rho < 0.0:
                    self.r = max(0.5 * self.r, c.trust_r_min)
                    continue                       # reject: keep the reference, shrink
                if rho < 0.25:
                    self.r = max(0.5 * self.r, c.trust_r_min)
                elif rho > 0.7:
                    self.r = min(2.0 * self.r, c.trust_r_max)
                J_ref = J_new
            else:      # original schedule
                self.r = float(np.clip(1.1 * self.r, 0.1, c.trust_r_max))

            accepted += 1
            delta = float(np.max(np.abs(Xn - self.X_ref)))
            self.X_ref, self.U_ref = Xn, Un
            # Fig. 2 safety check: the *nonlinear* collision factor and obstacle clearance of
            # the plan must hold, otherwise re-linearise and replan.
            safe = (self._nonlinear_alpha(Xn[1:], pT[1:]).min() >= c.alpha_min - 1e-2 and
                    np.linalg.norm(Xn[1:, 0:3] - c.arr("p_obs"), axis=1).min()
                    >= c.r_obs + c.r_safe - 1e-2)
            if delta < c.scp_tol and safe:
                converged = True
                break

        defects = self._defects(self.X_ref, self.U_ref)
        info = PlanInfo(
            iters=it, accepted=accepted, converged=converged, trust_radius=self.r,
            cost=float(self.prob.value) if self.prob.value is not None else np.nan,
            delta=delta, solver_time=solver_time, wall_time=time.perf_counter() - t_wall,
            max_nu=float(np.max(np.abs(defects[1:]))),  # k=0 defect is the state jump
            min_alpha_plan=float(self._nonlinear_alpha(self.X_ref[1:], pT[1:]).min()),
            status=status,
        )
        return self.U_ref[0].copy(), info

    def _set_linearisation(self, Xr, Ur, pT):
        c, P, N = self.cfg, self.P, self.N
        phi, th, aT = Xr[:N, 6], Xr[:N, 7], Xr[:N, 8]
        sp, cph, st, ct = np.sin(phi), np.cos(phi), np.sin(th), np.cos(th)
        # J = d[ax, ay, az]/d[phi, theta, aT], rows = output axis, per step
        J = np.zeros((N, 3, 3))
        J[:, 0, 1], J[:, 0, 2] = aT * ct, st
        J[:, 1, 0], J[:, 1, 1], J[:, 1, 2] = -aT * cph * ct, aT * sp * st, -sp * ct
        J[:, 2, 0], J[:, 2, 1], J[:, 2, 2] = -aT * sp * ct, -aT * cph * st, cph * ct
        acc = np.column_stack([aT * st, -aT * sp * ct, aT * cph * ct - c.g])
        for j in range(3):
            P["M"][j].value = J[:, :, j]
        P["cv"].value = c.dt * (acc - np.einsum("kij,kj->ki", J, Xr[:N, 6:9]))
        P["X_ref"].value, P["U_ref"].value = Xr, Ur
        # obstacle (Eq. 19) and chaser-target collision (Eq. 18), linearised at X_ref
        p = Xr[1:, 0:3]
        n = _unit_rows(p - c.arr("p_obs"), fallback=np.array([0.0, 0.0, 1.0]))
        P["n_obs"].value = n
        P["rhs_obs"].value = n @ c.arr("p_obs") + c.r_obs + c.r_safe
        n = _unit_rows(p - pT[1:], fallback=-self.n_app)
        P["n_col"].value = n
        P["rhs_col"].value = np.einsum("ij,ij->i", n, pT[1:]) + self.rsum * c.alpha_min

    def plan(self) -> np.ndarray:
        return self.X_ref


def _unit_rows(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    nrm = np.linalg.norm(v, axis=1, keepdims=True)
    return np.where(nrm > 1e-6, v / np.maximum(nrm, 1e-12), fallback)
