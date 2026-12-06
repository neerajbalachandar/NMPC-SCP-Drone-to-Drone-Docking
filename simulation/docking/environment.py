"""Disturbance environment: wind field and target motion. [sync_paper 1.6, 1.7]

Wind is an air *velocity* w(t) [m/s], uniform in space, modelled as a first-order
Gauss-Markov (Ornstein-Uhlenbeck) process -- the first-order Dryden gust form:
    dw = -(w - w_mean)/tau dt + S sqrt(2/tau) dW,  S = diag(sigma, sigma, sigma*ratio_z),
(stationary std sigma horizontally and sigma*ratio_z vertically, MIL-F-8785C low altitude),
discretised exactly, initialised from its stationary distribution and bounded by
||w|| <= wind_max. It acts on the vehicles physically:
  * chaser: MuJoCo fluid drag on the relative air velocity (model.opt.wind; quadratic,
    from cf2.xml density/viscosity) + linear rotor drag  F = R K R^T (w - v)  (Forster 2015);
  * target (kinematic, distressed): its velocity follows v_base + gain * w through a
    first-order lag (time constant target_wind_tau). A body with mass is moved by the wind
    through drag, so its velocity cannot jump with every gust sample, as the instantaneous
    v_T = v_base + gain * w of Category 1 did. [sync_paper 2.14]
"""
from __future__ import annotations

import numpy as np

from .config import Config


class GustWind:
    def __init__(self, cfg: Config, rng: np.random.Generator):
        self.cfg, self.rng = cfg, rng
        self.mean = cfg.arr("wind_mean")
        self.sig = cfg.wind_sigma * np.array([1.0, 1.0, cfg.wind_sigma_z_ratio])
        self.w = self._bound(self.mean + self.sig * rng.standard_normal(3))

    def _bound(self, w):
        n = np.linalg.norm(w)
        return w if n <= self.cfg.wind_max else w * (self.cfg.wind_max / n)

    def step(self, h: float) -> np.ndarray:
        c = self.cfg
        a = np.exp(-h / c.wind_tau)
        self.w = self.mean + a * (self.w - self.mean) + self.sig * np.sqrt(1 - a * a) * \
            self.rng.standard_normal(3)
        self.w = self._bound(self.w)
        return self.w


class KinematicTarget:
    def __init__(self, cfg: Config, wind0: np.ndarray | None = None):
        self.cfg = cfg
        self.p = cfg.arr("p_target0").copy()
        self.v_base = cfg.arr("v_target_base")
        self.v = self.v_base.copy()
        if wind0 is not None:     # start in equilibrium with the initial wind
            self.v = self.v + cfg.target_wind_gain * wind0

    def step(self, h: float, wind: np.ndarray):
        v_ss = self.v_base + self.cfg.target_wind_gain * wind
        tau = self.cfg.target_wind_tau
        v_new = v_ss + (self.v - v_ss) * np.exp(-h / tau) if tau > 0 else v_ss
        self.p = self.p + 0.5 * (self.v + v_new) * h
        self.v = v_new
        if self.p[2] < self.cfg.r_target:      # the target cannot sink through the floor [2.15]
            self.p[2] = self.cfg.r_target
            self.v[2] = max(self.v[2], 0.0)


def rotor_drag_force(cfg: Config, R_body: np.ndarray, v: np.ndarray, wind: np.ndarray) -> np.ndarray:
    K = np.diag([cfg.rotor_drag_xy, cfg.rotor_drag_xy, cfg.rotor_drag_z])
    return R_body @ K @ R_body.T @ (wind - v)


# ----------------------------------------------------------------------------------------
# Category 3: downwash and the free-flying target  [sync_paper 3.3, 3.4]
# ----------------------------------------------------------------------------------------
def downwash_wrench(cfg: Config, p_C, R_C, T_C: float, p_T, R_T, motor_xy) -> tuple[np.ndarray, np.ndarray]:
    """Force and torque (world frame, about the target CoM) of the chaser's rotor wake on
    the target's four rotor disks. [sync_paper 3.4]

    Momentum model of a free turbulent jet: the wake carries the chaser's thrust T_C as
    momentum flux along -b3_C; its momentum-flux density is Gaussian across the jet,
        T_C / (pi s^2) exp(-rho^2 / s^2),   s(z) = s0 + k z,  s0 = 2 r_prop (all 4 disks),
    z the distance below the chaser along -b3_C and rho the distance from the jet axis.
    The flux intercepted by a target rotor disk (area pi r_prop^2) is transferred to it
    (gain eta = downwash_gain), scaled by downwash_chaser_scale: the wake is that of a
    chaser with this fraction of the simulated CF2's thrust -- the smaller chaser of the
    intended hardware (0.5: half the target's weight; 1.0: two equal CF2s, which does NOT
    dock under latency, sync_paper 3.4). k = downwash_spread = 0.085 reproduces the ~9 g measured
    between two Crazyflies 0.3 m apart (Shi et al., Neural-Swarm, ICRA 2020); at the docking
    port (0.21 m) the 27 g chaser then pushes the target down with ~0.08 N (30 % of its
    weight). The reverse effect (target wake on the chaser above it) is nil, and the
    ground effect of the target's top on the chaser, (r_prop / 4z)^2 ~ 1e-3, is neglected."""
    b3 = R_C[:, 2]
    r = cfg.downwash_r_prop
    s0, k = 2.0 * r, cfg.downwash_spread
    F, tau = np.zeros(3), np.zeros(3)
    for xy in motor_xy:
        arm = R_T @ np.array([xy[0], xy[1], 0.0])
        rel = p_T + arm - p_C
        z = -rel @ b3
        if z <= 0.0:
            continue
        sig = s0 + k * z
        rho2 = float(np.sum((rel + z * b3) ** 2))
        f = -cfg.downwash_gain * cfg.downwash_chaser_scale * T_C * (r * r / sig**2) * np.exp(-rho2 / sig**2) * b3
        F += f
        tau += np.cross(arm, f)
    return F, tau


class QuadTarget:
    """The target as a free-flying CF2.1 (scene_quad_target.xml) under its own control.
    [sync_paper 3.3]

    A *distressed* target that still flies: the stock firmware attitude/rate PID (CfPid) at
    500 Hz, an altitude hold (PID, 100 Hz), but only a weak horizontal velocity loop toward
    its nominal velocity v_base:
        a_xy = k_v (v_base - v) + K v_base,         (K: drag feed-forward)
    so that the wind, acting physically through drag, makes it drift: in steady state
    v = v_base + K/(k_v + K) w, which with k_v = K equals the gain 0.5 and time constant
    1/(k_v + K) ~ 1.5 s of the kinematic target of Category 2 -- now as a consequence of
    the target's dynamics, together with its attitude, which tilts the docking port.
    Its controller uses its own state (true state + attitude noise), not the chaser's.
    """

    def __init__(self, cfg: Config, model, data, wind0, rng: np.random.Generator):
        import mujoco
        from .crazyflie import CfPid
        self.cfg, self.model, self.data, self.rng = cfg, model, data, rng
        M = mujoco.mjtObj
        self.body = mujoco.mj_name2id(model, M.mjOBJ_BODY, "target_cf2")
        jnt = model.body_jntadr[self.body]
        self.qa, self.va = model.jnt_qposadr[jnt], model.jnt_dofadr[jnt]
        self.act = [mujoco.mj_name2id(model, M.mjOBJ_ACTUATOR, f"target_motor{i}") for i in range(1, 5)]
        self.mass = float(model.body_mass[self.body])
        self.K = cfg.arr("drag_model")
        self.v_base = cfg.arr("v_target_base")
        self.z_ref0 = float(cfg.p_target0[2])
        self.e_int = 0.0
        self.u = np.array([0.0, 0.0, cfg.g])
        self.yaw_ref = np.radians(cfg.target_yaw0_deg)
        self.pid = CfPid(model.opt.timestep)
        v0 = self.v_base.copy()
        v0[0:2] += cfg.target_wind_gain * np.asarray(wind0)[0:2]
        if cfg.target_motion != "drift":
            v0 = self.reference(0.0)[1]
        data.qpos[self.qa:self.qa + 3] = cfg.p_target0
        psi0 = np.radians(cfg.target_yaw0_deg)
        data.qpos[self.qa + 3:self.qa + 7] = [np.cos(psi0 / 2), 0, 0, np.sin(psi0 / 2)]
        data.qvel[self.va:self.va + 3] = v0
        for a in self.act:
            data.act[model.actuator_actadr[a]] = self.mass * cfg.g / 4

    @property
    def p(self):
        return self.data.qpos[self.qa:self.qa + 3].copy()

    @property
    def v(self):
        return self.data.qvel[self.va:self.va + 3].copy()

    @property
    def R(self):
        return self.data.xmat[self.body].reshape(3, 3).copy()

    @property
    def omega(self):
        return self.data.qvel[self.va + 3:self.va + 6].copy()   # body frame (free joint)

    def reference(self, t: float):
        """Position / velocity / acceleration reference of a manoeuvring target [4.6]:
        circle  a horizontal circle through p_target0 (radius R, speed V, counter-clockwise);
        weave   v_base plus a lateral sinusoid of amplitude R and peak speed V (S-turns)."""
        c, p0 = self.cfg, self.cfg.arr("p_target0")
        R, V = c.target_circle_radius, c.target_circle_speed
        w = V / R
        if c.target_motion == "circle":
            ctr = p0 - np.array([R, 0.0, 0.0])
            ph = w * t
            p = ctr + R * np.array([np.cos(ph), np.sin(ph), 0.0])
            v = V * np.array([-np.sin(ph), np.cos(ph), 0.0])
            a = -V * w * np.array([np.cos(ph), np.sin(ph), 0.0])
        else:
            p = p0 + self.v_base * t + np.array([0.0, R * np.sin(w * t), 0.0])
            v = self.v_base + np.array([0.0, V * np.cos(w * t), 0.0])
            a = np.array([0.0, -V * w * np.sin(w * t), 0.0])
        return p, v, a

    def outer(self, t: float, h: float, chaser=None):
        """100 Hz position/velocity loop -> attitude/thrust setpoint.
        drift (distressed, Categories 2-3): weak horizontal velocity loop + altitude hold;
        circle / weave: PD tracking of reference() + altitude hold [4.6].
        chaser = (p_C, R_C, T_C): with downwash_ff the target feeds forward the predicted wake
        force (cooperative docking; the ground station knows both vehicles) [4.8]."""
        c = self.cfg
        p, v = self.p, self.v
        a = np.zeros(3)
        if c.target_motion == "drift":
            a[0:2] = c.target_kv_xy * (self.v_base[0:2] - v[0:2]) + self.K[0:2] * self.v_base[0:2]
        else:
            pr, vr, ar = self.reference(t)
            a[0:2] = (c.target_kp_xy * (pr[0:2] - p[0:2]) + c.target_kd_xy * (vr[0:2] - v[0:2]) + ar[0:2]
                      + self.K[0:2] * vr[0:2])
        e = self.z_ref0 + self.v_base[2] * t - p[2]
        self.e_int = float(np.clip(self.e_int + e * h, -1.0, 1.0))
        a[2] = c.target_kp_z * e + c.target_kd_z * (self.v_base[2] - v[2]) + c.target_ki_z * self.e_int \
            + self.K[2] * self.v_base[2]
        if c.downwash_ff and chaser is not None:
            from .crazyflie import MOTOR_XY
            F, _ = downwash_wrench(c, chaser[0], chaser[1], chaser[2], p, self.R, MOTOR_XY)
            a -= c.downwash_ff_gain * F / self.mass
        req = a + c.g * np.array([0.0, 0.0, 1.0])
        if c.target_fail_time is not None and t >= c.target_fail_time:
            req = np.array([0.0, 0.0, c.target_fail_thrust * c.g])   # stress test: power loss
        aT = float(np.linalg.norm(req))
        phi = float(np.arcsin(np.clip(-req[1] / aT, -1, 1)))
        theta = float(np.arctan2(req[0], req[2]))
        lim = np.radians(20.0)
        self.u = np.array([np.clip(phi, -lim, lim), np.clip(theta, -lim, lim),
                           min(aT, 0.9 * 4 * 0.12 / self.mass)])
        self.yaw_ref = np.radians(c.target_yaw0_deg + c.target_yaw_rate_deg * t)

    def inner(self):
        """500 Hz firmware attitude loop -> motor commands. A target with a heading (target_yaw0_deg
        or a turn rate) flies yaw in rate mode, its tilt rotated into its yaw frame [4.1]."""
        from .plant import _euler_zyx, _skew_exp
        R_hat = self.R @ _skew_exp(self.rng.normal(0.0, self.cfg.att_noise_std, 3))
        om = self.omega + self.rng.normal(0.0, self.cfg.gyro_noise_std, 3)
        eul = _euler_zyx(R_hat)
        if self.cfg.target_yaw0_deg or self.cfg.target_yaw_rate_deg:
            from .ground_station import tilt_to_firmware, wrap
            roll, pitch = tilt_to_firmware(self.u, eul[2])
            rate = np.radians(self.cfg.target_yaw_rate_deg) + 2.0 * wrap(self.yaw_ref - eul[2])
            f = self.pid.step(roll, pitch, self.u[2], eul, om, self.mass, yawrate_d=rate)
        else:
            f = self.pid.step(self.u[0], self.u[1], self.u[2], eul, om, self.mass)
        self.data.ctrl[self.act] = f

    def apply_wrench(self, wind, F_extra=np.zeros(3), tau_extra=np.zeros(3)):
        """Rotor drag (as for the chaser) + external wrench (downwash), world frame, at the CoM."""
        self.data.xfrc_applied[self.body, 0:3] = rotor_drag_force(self.cfg, self.R, self.v, wind) + F_extra
        self.data.xfrc_applied[self.body, 3:6] = tau_extra
