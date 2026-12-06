"""Baseline controllers for the comparison of sync_paper 4.7. Same interface as ScpNmpc
(solve, set_target_attitude, port_from_target, n_cur, plan), so they run inside the same
GroundStation (estimation, latency prediction, supervisor) on the same plant:

  pid      the Crazyflie position-controller structure: position P -> velocity PI(D) ->
           acceleration -> (roll, pitch, thrust), velocity reference saturated at v_cap;
  lqr      infinite-horizon discrete LQR on the hover-linearised NMPC model (p, v, attitude
           lag), position error saturated at e_cap (else the far-field input is unrealistic);
  lmpc     linear MPC: the same convex subproblem as the SCP-NMPC, dynamics linearised once
           about the hover/wind trim, one solve per step, no trust region (preset LMPC);
  rti      SCP with one iteration per step (real-time iteration) (preset RTI).

pid and lqr cannot handle constraints online, so they follow hand-designed guidance: the
standoff point (Phase 0) or the port (Phase 1), via a waypoint beside the obstacle when the
straight line is blocked. They run at 50 Hz (cfg.dt = 0.02); the MPCs at 10 Hz.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.linalg import solve_discrete_are

from . import dynamics as dyn
from .config import Config
from .planner import PlanInfo

LMPC = dict(linearization="hover", max_scp_iters=1, trust_mode="schedule", trust_r0=1e3, trust_r_max=1e3)
RTI = dict(max_scp_iters=1)
BASELINE_DT = 0.02


def _info(t0):
    return PlanInfo(iters=0, accepted=1, converged=True, trust_radius=np.nan, cost=np.nan, delta=0.0,
                    solver_time=0.0, wall_time=time.perf_counter() - t0, max_nu=0.0, min_alpha_plan=np.nan,
                    status="optimal", fallback="none", normal_fallbacks=0, trim_clipped=False)


class _Guided:
    """Port geometry (as ScpNmpc) + waypoint guidance around the obstacle."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.n_app = cfg.arr("n_app") / np.linalg.norm(cfg.arr("n_app"))
        self.n_cur = self.n_app.copy()
        self.port_off = -self.n_app * cfg.d_port
        self.K = cfg.arr("drag_model")
        self.X_ref = None
        self.clear = cfg.r_obs + cfg.r_chaser + cfg.r_safe
        self.via_done = False

    def set_target_attitude(self, R_T):
        if R_T is None or not self.cfg.port_on_target_body:
            self.n_cur, self.port_off = self.n_app.copy(), -self.n_app * self.cfg.d_port
        else:
            self.n_cur = R_T @ self.n_app
            self.port_off = -self.n_cur * self.cfg.d_port

    def port_from_target(self, p_T):
        return p_T + self.port_off

    def plan(self):
        return None

    def aim(self, p, x_tar, phase, standoff):
        """Guidance: the point to go to now."""
        c = self.cfg
        if standoff is None:
            standoff = c.standoff if phase == 0 else 0.0
        goal = self.port_from_target(x_tar[0:3]) - self.n_cur * standoff
        po = c.arr("p_obs")
        d = goal - p
        L = np.linalg.norm(d)
        if L < 1e-9 or self.via_done:
            return goal
        s = np.clip((po - p) @ d / L**2, 0.0, 1.0)
        if np.linalg.norm(p + s * d - po) > self.clear + 0.05:          # line of sight clear
            return goal
        dh = np.array([d[0], d[1], 0.0])
        dh = dh / np.linalg.norm(dh) if np.linalg.norm(dh) > 1e-6 else np.array([1.0, 0.0, 0.0])
        perp = np.cross(dyn.E3, dh)                      # horizontal, across the line
        off = (p + s * d - po) @ perp
        side = perp * (np.sign(off) if abs(off) > 0.02 else 1.0)
        via = po + (self.clear + 0.25) * side
        if np.linalg.norm(p - via) < 0.25:
            self.via_done = True
            return goal
        return via

    def to_input(self, a_des):
        """Acceleration demand -> (phi, theta, a_T) with the tilt / thrust limits."""
        c = self.cfg
        req = a_des + c.g * dyn.E3
        tilt_max = np.tan(c.max_tilt) * max(req[2], 0.1)
        h = np.linalg.norm(req[0:2])
        if h > tilt_max:
            req[0:2] *= tilt_max / h
        aT = float(np.clip(np.linalg.norm(req), c.u_min, c.u_max))
        b3 = req / np.linalg.norm(req)
        return np.array([-np.arcsin(np.clip(b3[1], -1, 1)), np.arctan2(b3[0], b3[2]), aT])


class PidBaseline(_Guided):
    def __init__(self, cfg: Config, kp_pos=1.5, kv=4.0, ki_v=1.0, v_cap=1.0, v_cap_dock=0.3, i_lim=1.0):
        super().__init__(cfg)
        self.kp_pos, self.kv, self.ki_v, self.i_lim = kp_pos, kv, ki_v, i_lim
        self.v_cap, self.v_cap_dock = v_cap, v_cap_dock     # final approach: slow (tuned, 4.7)
        self.i = np.zeros(3)
        self.last_phase = 0

    def solve(self, x0, x_tar, phase, R_T=None, standoff=None):
        t0 = time.perf_counter()
        self.set_target_attitude(R_T)
        p, v = x0[0:3], x0[3:6]
        if phase != self.last_phase:                    # integrator reset at the phase switch
            self.i[:] = 0.0
            self.last_phase = phase
        e = self.aim(p, x_tar, phase, standoff) - p
        v_rel = self.kp_pos * e
        n = np.linalg.norm(v_rel)
        cap = self.v_cap_dock if (phase == 1 and standoff is None) else self.v_cap
        if n > cap:
            v_rel *= cap / n
        ev = v_rel + x_tar[3:6] - v
        self.i = np.clip(self.i + ev * self.cfg.dt, -self.i_lim, self.i_lim)
        a = self.kv * ev + self.ki_v * self.i + self.K * v          # drag feed-forward
        return self.to_input(a), _info(t0)


class LqrBaseline(_Guided):
    def __init__(self, cfg: Config, q_pos=4.0, q_vel=1.5, q_att=0.5, r_tilt=8.0, r_thr=0.3, e_cap=0.6):
        super().__init__(cfg)
        m = dyn.DiscreteModel(cfg.dt, cfg.g, [cfg.tau_rp, cfg.tau_rp, cfg.tau_t], self.K, scheme="zoh")
        x = np.zeros((1, dyn.NX))
        x[0, 8] = cfg.g
        u = np.array([[0.0, 0.0, cfg.g]])
        Gp_att, Gp_u, Gv_att, Gv_u, _, _ = m.linearise(x, u)
        A = np.zeros((9, 9))
        B = np.zeros((9, 3))
        A[0:3, 0:3] = np.eye(3)
        A[0:3, 3:6] = np.diag(m.c_pv)
        A[0:3, 6:9] = Gp_att[0]
        A[3:6, 3:6] = np.diag(m.c_vv)
        A[3:6, 6:9] = Gv_att[0]
        A[6:9, 6:9] = np.diag(m.lag)
        B[0:3] = Gp_u[0]
        B[3:6] = Gv_u[0]
        B[6:9] = np.diag(1.0 - m.lag)
        Q = np.diag([q_pos] * 3 + [q_vel] * 3 + [q_att] * 3)
        R = np.diag([r_tilt, r_tilt, r_thr])
        P = solve_discrete_are(A, B, Q, R)
        self.Kx = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        self.e_cap = e_cap

    def solve(self, x0, x_tar, phase, R_T=None, standoff=None):
        t0 = time.perf_counter()
        c = self.cfg
        self.set_target_attitude(R_T)
        p = x0[0:3]
        e = p - self.aim(p, x_tar, phase, standoff)
        n = np.linalg.norm(e)
        if n > self.e_cap:
            e *= self.e_cap / n
        trim = dyn.wind_trim(x0[9:12], c.g, self.K, x_tar[3:6])
        dx = np.r_[e, x0[3:6] - x_tar[3:6], x0[6:9] - trim]
        u = trim - self.Kx @ dx
        u[0:2] = np.clip(u[0:2], -c.max_tilt, c.max_tilt)
        u[2] = np.clip(u[2], c.u_min, c.u_max)
        return u, _info(t0)


CONTROLLERS = {"pid": PidBaseline, "lqr": LqrBaseline}
