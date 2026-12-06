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
  s.t. x_0 = x_hat;  x_{k+1} = F(x_ref,k, u_ref,k) + G_k (x_k - x_ref,k, u_k - u_ref,k) + nu_k
                     (exact ZOH discretisation, linearised; dynamics.py)  (Eq. 6, 14) [2.1]
       |x_k - x_ref,k| <= r s_x (k>=1), |u_k - u_ref,k| <= r s_u  (scaled)  (Eq. 13) [2.3]
       |phi_cmd|,|theta_cmd| <= tilt_max,  u_min <= a_cmd <= u_max             (Eq. 15)
       ||v_k|| <= v_max                                                        (Eq. 16)
       ||p_k - p_apex,k|| cos(theta_dock) <= -n_app^T (p_k - p_apex,k) + sigma_cone,k (Eq. 17)
       alpha_lin,k >= alpha_min - sigma_alpha,k  (sphere-hull DCOL, linearised)  (Eq. 18)
       n_obs,k^T (p_k - p_o) >= R_o + r_C + r_safe                              (Eq. 19) [2.5]
       z_k >= z_min                                                     (floor) [2.15]
       x_min <= x_k <= x_max, y_min <= y_k <= y_max, z_k <= z_max       (geofence) [3.7]

Target attitude [3.3]: with port_on_target_body the port offset and the docking axis are
taken in the target's body frame and rotated by its measured attitude R_T (held constant
over the horizon): port = p_T + R_T (-n_app d_port), axis n = R_T n_app. The cone axis is a
Parameter (the apex term enters through the precomputed n . apex, which keeps it DPP).

Only a_T b3(phi, theta) is nonlinear, so the linearisation is parametrised by four 3x3
blocks and two affine terms per step; every other coefficient is a constant.

Fallback [2.10]: if no SCP iteration of a step is accepted (solver failure or every step
rejected by the ratio test), the step applies the next input of the previous accepted
plan (shifted tail), for at most N consecutive steps; after that, or with no plan yet, the
wind/drag trim (hover relative to the target). Every fallback is logged (PlanInfo.fallback).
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
    delta: float            # scaled ||X - X_ref||_inf of the last accepted iterate
    solver_time: float      # sum of Clarabel solve times [s]
    wall_time: float        # whole NMPC step incl. linearisation and cvxpy overhead [s]
    max_nu: float           # max |x_{k+1} - F(x_k,u_k)| of the applied plan, k>=1
    min_alpha_plan: float
    status: str
    fallback: str           # "none" | "shift" | "trim" [2.10]
    normal_fallbacks: int   # linearisation rows whose separating normal was undefined [2.10]
    trim_clipped: bool      # wind trim exceeded the tilt / thrust limits and was clipped [2.10]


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
        self.n_app = cfg.arr("n_app") / np.linalg.norm(cfg.arr("n_app"))   # target body frame
        self.n_cur = self.n_app.copy()                                       # world frame, now
        self.port_off = -self.n_app * cfg.d_port
        self.rsum = cfg.r_chaser + cfg.r_target
        self.K = cfg.arr("drag_model")
        self.model = dyn.DiscreteModel(cfg.dt, cfg.g, [cfg.tau_rp, cfg.tau_rp, cfg.tau_t], self.K,
                                       scheme=cfg.discretization)
        sp, sv, sa, st = cfg.trust_scale
        sa = sa if sa > 0 else cfg.max_tilt
        self.s_x = np.array([sp] * 3 + [sv] * 3 + [sa, sa, st])
        self.s_u = np.array([sa, sa, st])
        self.clear_obs = cfg.r_obs + cfg.r_chaser + cfg.r_safe
        self._build()
        self.X_ref = None
        self.U_ref = None
        self.r = cfg.trust_r0
        self.n_fallback = 0
        self.n_normal_fb = 0

    # ------------------------------------------------------------------ build
    def _build(self):
        c, N, m = self.cfg, self.N, self.model
        X = cp.Variable((N + 1, NX), name="X")
        U = cp.Variable((N, NU), name="U")
        nu = cp.Variable((N, NX), name="nu")
        s_cone = cp.Variable(N, nonneg=True, name="s_cone")
        s_alpha = cp.Variable(N, nonneg=True, name="s_alpha")

        P = {
            "x0": cp.Parameter(NX),
            # columns j of the linearisation blocks: G[name][j] (N, 3), j = phi, theta, a_T
            "G": {k: [cp.Parameter((N, 3)) for _ in range(3)] for k in ("p_att", "p_u", "v_att", "v_u")},
            "cp": cp.Parameter((N, 3)),
            "cv": cp.Parameter((N, 3)),
            "X_ref": cp.Parameter((N + 1, NX)),
            "U_ref": cp.Parameter((N, NU)),
            "p_aim": cp.Parameter((N + 1, 3)),
            "apex": cp.Parameter((N, 3)),                    # cone apex for k = 1..N
            "v_T": cp.Parameter(3),                          # terminal (and cv: every stage)
            "att_trim": cp.Parameter(2),
            "u_trim": cp.Parameter(NU),
            "rho_cone": cp.Parameter(nonneg=True),
            "n_obs": cp.Parameter((N, 3)),
            "rhs_obs": cp.Parameter(N),
            "n_col": cp.Parameter((N, 3)),
            "rhs_col": cp.Parameter(N),
            "r": cp.Parameter(nonneg=True),
        }
        if c.port_on_target_body:
            P["n_ax"] = cp.Parameter(3)            # docking axis in the world frame
            P["apex_n"] = cp.Parameter(N)          # n_ax . apex_k
        Lq = _chol_rows(c.Q_pos, self.n_app)
        Lf = _chol_rows(c.Qf_pos, self.n_app)
        sqrtR = np.sqrt(np.asarray(c.R_u, float))
        ones_N = np.ones((N, 1))
        row = lambda vec: np.tile(np.asarray(vec, float), (N, 1))

        Xs, Xn = X[:N], X[1:]
        if c.target_predictor == "cv":
            v_stage = ones_N @ cp.reshape(P["v_T"], (1, 3), order="C")
        else:                                        # predicted target velocity per stage [4.6]
            P["v_Tk"] = cp.Parameter((N, 3))
            v_stage = P["v_Tk"]
        stage = (cp.sum_squares((Xs[:, 0:3] - P["p_aim"][:N]) @ Lq)
                 + c.Q_vel * cp.sum_squares(Xs[:, 3:6] - v_stage)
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

        att, d = Xs[:, 6:9], Xs[:, 9:12]
        bcast = np.ones((1, 3))

        def lin(name_att, name_u):
            G = P["G"]
            return (sum(cp.multiply(G[name_att][j], att[:, j:j + 1] @ bcast) for j in range(3))
                    + sum(cp.multiply(G[name_u][j], U[:, j:j + 1] @ bcast) for j in range(3)))

        cons = [
            X[0] == P["x0"],
            Xn[:, 0:3] == Xs[:, 0:3] + cp.multiply(Xs[:, 3:6], row(m.c_pv)) + cp.multiply(d, row(m.c_pd))
            + lin("p_att", "p_u") + P["cp"] + nu[:, 0:3],
            Xn[:, 3:6] == cp.multiply(Xs[:, 3:6], row(m.c_vv)) + cp.multiply(d, row(m.c_vd))
            + lin("v_att", "v_u") + P["cv"] + nu[:, 3:6],
            Xn[:, 6:9] == cp.multiply(att, row(m.lag)) + cp.multiply(U, row(1.0 - m.lag)) + nu[:, 6:9],
            Xn[:, 9:12] == d + nu[:, 9:12],
            cp.abs(Xn[:, 0:9] - P["X_ref"][1:, 0:9]) <= P["r"] * np.tile(self.s_x, (N, 1)),
            cp.abs(U - P["U_ref"]) <= P["r"] * row(self.s_u),
            cp.abs(U[:, 0:2]) <= c.max_tilt,
            U[:, 2] >= c.u_min,
            U[:, 2] <= c.u_max,
            cp.norm(Xn[:, 3:6], 2, axis=1) <= c.v_max,
            Xn[:, 2] >= c.z_min,                                   # floor [2.15]
            cp.sum(cp.multiply(P["n_obs"], Xn[:, 0:3]), axis=1) >= P["rhs_obs"],
            cp.sum(cp.multiply(P["n_col"], Xn[:, 0:3]), axis=1) >= P["rhs_col"] - self.rsum * s_alpha,
        ]
        if c.terminal_equilibrium:   # terminal set [2.12]
            cons += [X[N, 3:6] == P["v_T"], X[N, 6:9] == P["u_trim"]]
        if c.geofence is not None:   # arena fence [3.7]
            xl, xu, yl, yu, zu = c.geofence
            cons += [Xn[:, 0] >= xl, Xn[:, 0] <= xu, Xn[:, 1] >= yl, Xn[:, 1] <= yu, Xn[:, 2] <= zu]
        rel = Xn[:, 0:3] - P["apex"]
        if c.port_on_target_body:    # [3.3]
            cons.append(np.cos(c.cone_half_angle) * cp.norm(rel, 2, axis=1)
                        <= -(Xn[:, 0:3] @ P["n_ax"]) + P["apex_n"] + s_cone)
        else:
            cons.append(np.cos(c.cone_half_angle) * cp.norm(rel, 2, axis=1) <= -(rel @ self.n_app) + s_cone)

        self.prob = cp.Problem(cp.Minimize(cost_true + prox), cons)
        assert self.prob.is_dpp(), "subproblem must be DPP for fast re-solves"
        self.V = dict(X=X, U=U, nu=nu, s_cone=s_cone, s_alpha=s_alpha)
        self.P = P
        self.cost_true = cost_true

    # ----------------------------------------------------------- geometry
    def target_prediction(self, x_tar_hat: np.ndarray) -> np.ndarray:
        """Prediction of the target centre for k = 0..N (Sec. II-D): constant velocity, or with
        x_tar_hat = [p, v, a] (CA / IMM filters [4.6]) an acceleration that decays with
        time constant target_acc_horizon (a manoeuvre is not held for the whole horizon)."""
        k = np.arange(self.N + 1)[:, None]
        if len(x_tar_hat) < 9:
            return x_tar_hat[0:3] + k * self.cfg.dt * x_tar_hat[3:6]
        return x_tar_hat[0:3] + k * self.cfg.dt * x_tar_hat[3:6] + self._acc_gain()[:, None] * x_tar_hat[6:9]

    def _acc_gain(self):
        """int_0^t int_0^s exp(-r/T) dr ds at t = k dt (k = 0..N): position gain of a decaying a."""
        T, t = self.cfg.target_acc_horizon, np.arange(self.N + 1) * self.cfg.dt
        return T * t - T * T * (1.0 - np.exp(-t / T))

    def target_velocity_prediction(self, x_tar_hat: np.ndarray) -> np.ndarray:
        """Predicted target velocity for k = 0..N (consistent with target_prediction)."""
        if len(x_tar_hat) < 9:
            return np.tile(x_tar_hat[3:6], (self.N + 1, 1))
        T, t = self.cfg.target_acc_horizon, np.arange(self.N + 1) * self.cfg.dt
        return x_tar_hat[3:6] + (T * (1.0 - np.exp(-t / T)))[:, None] * x_tar_hat[6:9]

    def set_target_attitude(self, R_T: np.ndarray | None):
        """Body-fixed port and axis of the target at attitude R_T (None: world-fixed). [3.3]"""
        if R_T is None or not self.cfg.port_on_target_body:
            self.n_cur, self.port_off = self.n_app.copy(), -self.n_app * self.cfg.d_port
        else:
            self.n_cur = R_T @ self.n_app
            self.port_off = -self.n_cur * self.cfg.d_port

    def port_from_target(self, p_T: np.ndarray) -> np.ndarray:
        return p_T + self.port_off

    def apex_from_target(self, p_T: np.ndarray) -> np.ndarray:
        return self.port_from_target(p_T) + self.n_cur * self.cfg.d_apex

    def _nonlinear_alpha(self, X: np.ndarray, pT: np.ndarray) -> np.ndarray:
        return np.linalg.norm(X[:, 0:3] - pT, axis=1) / self.rsum

    # ------------------------------------------------------------ evaluation
    def _defects(self, X, U):
        return X[1:] - self.model.step(X[:-1], U)

    def _true_cost(self, X, U, apex, pT) -> float:
        """Penalised nonlinear cost J(X, U): the subproblem objective without the proximal
        term, evaluated with the true-dynamics defects in place of nu and the exact
        (non-linearised) cone / collision violations in place of the slacks."""
        c = self.cfg
        rel = X[1:, 0:3] - apex
        cone_v = np.cos(c.cone_half_angle) * np.linalg.norm(rel, axis=1) + rel @ self.n_cur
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
            X[k, 6:9] = u_trim
            X[k, 9:12] = x0[9:12]
        X[0] = x0
        U = np.tile(u_trim, (N, 1))
        return X, U

    def solve(self, x0: np.ndarray, x_tar_hat: np.ndarray, phase: int, R_T: np.ndarray | None = None,
              standoff: float | None = None) -> tuple[np.ndarray, PlanInfo]:
        """One NMPC step. R_T: measured target attitude [3.3]; standoff: aim this far beyond
        the port along the axis (overrides the phase standoff; the supervisor's abort point,
        always with the Phase-0 objective) [3.7]."""
        t_wall = time.perf_counter()
        c, P = self.cfg, self.P

        self.set_target_attitude(R_T)
        pT = self.target_prediction(x_tar_hat)
        port = self.port_from_target(pT)
        apex = self.apex_from_target(pT)[1:]
        if standoff is None:
            standoff = c.standoff if phase == 0 else 0.0
        p_aim = port - self.n_cur * standoff
        u_raw = dyn.wind_trim(x0[9:12], c.g, self.K, x_tar_hat[3:6])
        u_trim = u_raw.copy()
        u_trim[0:2] = np.clip(u_trim[0:2], -c.max_tilt, c.max_tilt)
        u_trim[2] = np.clip(u_trim[2], c.u_min, c.u_max)
        trim_clipped = bool(np.any(u_trim != u_raw))
        self.n_normal_fb = 0

        have_plan = self.X_ref is not None
        if not have_plan:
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
        if c.target_predictor == "cv":
            P["v_T"].value = x_tar_hat[3:6]
        else:
            vT = self.target_velocity_prediction(x_tar_hat)
            P["v_T"].value, P["v_Tk"].value = vT[-1], vT[:-1]
        P["att_trim"].value = u_trim[0:2]
        P["u_trim"].value = u_trim
        P["rho_cone"].value = c.rho_cone if phase == 1 else 0.0
        if c.port_on_target_body:
            P["n_ax"].value = self.n_cur
            P["apex_n"].value = apex @ self.n_cur

        solver_time, accepted, delta, status, converged = 0.0, 0, np.inf, "not_run", False
        ratio = c.trust_mode == "ratio"
        J_ref = self._true_cost(self.X_ref, self.U_ref, apex, pT) if ratio else None
        it = 0
        t_iter = 0.0
        for it in range(1, c.max_scp_iters + 1):
            # real-time budget [4.2]: do not start an iteration that would end after it
            if (c.scp_time_budget is not None and it > 1 and
                    time.perf_counter() - t_wall + t_iter > c.scp_time_budget):
                it -= 1
                status = status if accepted == 0 else "budget"
                break
            t_it0 = time.perf_counter()
            self._set_linearisation(self.X_ref, self.U_ref, pT, u_trim)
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
                t_iter = time.perf_counter() - t_it0
                continue
            Xn, Un = self.V["X"].value.copy(), self.V["U"].value.copy()

            if ratio:  # SCvx-style acceptance and trust-region update [sync_paper 1.11]
                J_lin = float(self.cost_true.value)
                J_new = self._true_cost(Xn, Un, apex, pT)
                pred = J_ref - J_lin
                rho = 1.0 if pred <= 1e-9 * max(1.0, abs(J_ref)) else (J_ref - J_new) / pred
                if rho < 0.0:
                    self.r = max(0.5 * self.r, c.trust_r_min)
                    status = "rejected"
                    t_iter = time.perf_counter() - t_it0
                    continue                       # reject: keep the reference, shrink
                if rho < 0.25:
                    self.r = max(0.5 * self.r, c.trust_r_min)
                elif rho > 0.7:
                    self.r = min(2.0 * self.r, c.trust_r_max)
                J_ref = J_new
            else:      # original schedule
                self.r = float(np.clip(1.1 * self.r, 0.1, c.trust_r_max))

            accepted += 1
            delta = float(np.max(np.abs(Xn[1:, 0:9] - self.X_ref[1:, 0:9]) / self.s_x))
            self.X_ref, self.U_ref = Xn, Un
            # Fig. 2 safety check: the *nonlinear* collision factor and obstacle clearance of
            # the plan must hold, otherwise re-linearise and replan.
            safe = (self._nonlinear_alpha(Xn[1:], pT[1:]).min() >= c.alpha_min - 1e-2 and
                    np.linalg.norm(Xn[1:, 0:3] - c.arr("p_obs"), axis=1).min() >= self.clear_obs - 1e-2)
            t_iter = time.perf_counter() - t_it0
            if delta < c.scp_tol and safe:
                converged = True
                break

        # ---- fallback [2.10]
        if accepted > 0:
            fallback, self.n_fallback = "none", 0
            u0 = self.U_ref[0].copy()
        else:
            self.n_fallback += 1
            if have_plan and self.n_fallback <= self.N:
                fallback, u0 = "shift", self.U_ref[0].copy()   # tail of the last accepted plan
            else:
                fallback, u0 = "trim", u_trim.copy()

        defects = self._defects(self.X_ref, self.U_ref)
        info = PlanInfo(
            iters=it, accepted=accepted, converged=converged, trust_radius=self.r,
            cost=float(self.prob.value) if self.prob.value is not None else np.nan,
            delta=delta, solver_time=solver_time, wall_time=time.perf_counter() - t_wall,
            max_nu=float(np.max(np.abs(defects[1:]))),  # k=0 defect is the state jump
            min_alpha_plan=float(self._nonlinear_alpha(self.X_ref[1:], pT[1:]).min()),
            status=status, fallback=fallback, normal_fallbacks=self.n_normal_fb,
            trim_clipped=trim_clipped,
        )
        return u0, info

    def _set_linearisation(self, Xr, Ur, pT, u_trim=None):
        c, P, N = self.cfg, self.P, self.N
        if c.linearization == "hover":     # linear MPC baseline [4.7]: dynamics about the trim
            Xh = Xr[:N].copy()
            Xh[:, 6:9] = u_trim
            Gp_att, Gp_u, Gv_att, Gv_u, cpa, cva = self.model.linearise(Xh, np.tile(u_trim, (N, 1)))
        else:
            Gp_att, Gp_u, Gv_att, Gv_u, cpa, cva = self.model.linearise(Xr[:N], Ur)
        for name, G in (("p_att", Gp_att), ("p_u", Gp_u), ("v_att", Gv_att), ("v_u", Gv_u)):
            for j in range(3):
                P["G"][name][j].value = G[:, :, j]
        P["cp"].value, P["cv"].value = cpa, cva
        P["X_ref"].value, P["U_ref"].value = Xr, Ur
        # obstacle (Eq. 19) and chaser-target collision (Eq. 18), linearised at X_ref
        p = Xr[1:, 0:3]
        n, nf1 = _unit_rows(p - c.arr("p_obs"), fallback=np.array([0.0, 0.0, 1.0]))
        P["n_obs"].value = n
        P["rhs_obs"].value = n @ c.arr("p_obs") + self.clear_obs
        n, nf2 = _unit_rows(p - pT[1:], fallback=-self.n_cur)
        self.n_normal_fb += nf1 + nf2
        P["n_col"].value = n
        P["rhs_col"].value = np.einsum("ij,ij->i", n, pT[1:]) + self.rsum * c.alpha_min

    def plan(self) -> np.ndarray:
        return self.X_ref


def _unit_rows(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Row-normalise; a row of (near) zero length -- reference point exactly at the obstacle
    or target centre, where the separating direction is undefined -- takes `fallback`."""
    nrm = np.linalg.norm(v, axis=1, keepdims=True)
    return np.where(nrm > 1e-6, v / np.maximum(nrm, 1e-12), fallback), int(np.sum(nrm <= 1e-6))
