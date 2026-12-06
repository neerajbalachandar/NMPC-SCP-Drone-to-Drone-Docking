"""Single source of truth for every simulation, estimation and NMPC parameter.

Values follow Table I of the AIM 2026 paper unless a comment says otherwise; every
deviation is justified in sync_paper.md (item numbers in brackets).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Config:
    # ------------------------------------------------------------------ timing
    dt: float = 0.1                 # NMPC sampling time [s]                       (Table I)
    N: int = 25                     # horizon steps, states x_0..x_N        (Table I) [1.5, 1.15]
    max_scp_iters: int = 4          # SCP iterations per NMPC step                 (Table I)
    scp_tol: float = 1e-3           # convergence tolerance on ||X - X_ref||_inf

    # ----------------------------------------------------------------- vehicle
    g: float = 9.81
    tau_rp: float = 0.1             # roll/pitch first-order time constant [s]
    tau_t: float = 0.05             # collective-thrust time constant [s]
    u_min: float = 2.0              # min collective thrust acceleration [m/s^2]   (Table I)
    u_max: float | None = None      # None -> derived from the MuJoCo actuator     [1.8]
    max_tilt_deg: float = 25.0      # (Table I)
    v_max: float = 5.0              # (Table I)

    # ---------------------------------------------------------------- scenario
    p_chaser0: tuple = (-2.5, 0.0, 1.5)
    p_target0: tuple = (1.0, 0.0, 1.0)
    v_target_base: tuple = (0.0, 0.0, 0.0)   # Case 2 uses (0.15, 0.10, 0.0)
    p_obs: tuple = (-1.0, 0.0, 1.25)
    r_obs: float = 0.4
    r_safe: float = 0.1             # clearance radius R_o + r_safe = 0.5 m        (Table I)

    # ------------------------------------------------------- docking geometry [1.1, 1.4]
    n_app: tuple = (0.0, 0.0, -1.0) # docking (approach) axis, target frame        (Table I)
    cone_half_angle_deg: float = 30.0
    r_chaser: float = 0.1           # convex (sphere) hull radii used by Eq. 18
    r_target: float = 0.1
    alpha_min: float = 1.05         # DCOL safety scaling; port sits at alpha = alpha_min
    r_capture: float = 0.05         # lateral capture tolerance of the mechanism at the port;
                                    # the cone apex sits r_capture/tan(theta) behind the port
    standoff: float = 0.2           # Phase-0 hold point: this far beyond the port along -n_app
    phase_switch_lateral: float = 0.15  # lateral (to axis) distance that activates Phase 1

    # ---------------------------------------------------------------- weights (Eq. 10-12)
    # [1.2] chosen by Monte-Carlo ablation (sync_paper.md): isotropic stage, axial-heavy terminal
    Q_pos: tuple = (2.0, 2.0, 2.0)  # stage, docking frame (lateral, lateral, axial)
    Qf_pos: tuple = (2000.0, 2000.0, 5000.0)  # terminal = 1000 * diag(2, 2, 5), docking frame
    Q_vel: float = 1.0              # on velocity relative to the target           [1.13]
    Q_att: float = 5.0              # on attitude relative to the wind trim        [1.3]
    R_u: tuple = (2.0, 2.0, 0.1)    # on input relative to the wind trim           [1.3]
    Qf_vel: float = 500.0
    Qf_att: float = 500.0
    rho_u: float = 2.0              # proximal term on ||u - u_ref||^2
    rho_nu: float = 1e5             # virtual control
    rho_cone: float = 100.0         # cone slack (L1)
    rho_alpha: float = 1e4          # collision (Eq. 18) slack (L1, ~exact penalty) [1.1]

    # ------------------------------------------------------------ trust region [1.11]
    trust_mode: str = "ratio"       # "ratio" (SCvx-style) or "schedule" (original x1.1)
    trust_r0: float = 2.0
    trust_r_min: float = 0.05
    trust_r_max: float = 3.0

    # -------------------------------------------------------------- estimation
    meas_noise_std: float = 0.01    # position measurement noise (chaser and target) [m]
    kf_chaser_P0: float = 0.1
    kf_chaser_Q: tuple = (0.05, 0.2, 0.5)    # (pos, vel, disturbance)         (Table I) [1.5]
    kf_chaser_R: float = 0.05
    kf_target_P0: float = 0.1
    kf_target_Q: tuple = (0.01, 0.1)         # (pos, vel)
    kf_target_R: float = 0.01

    # ---------------------------------------------------- wind / disturbance [1.6, 1.7]
    wind_sigma: float = 0.1         # horizontal gust standard deviation per axis [m/s]
    wind_sigma_z_ratio: float = 1 / 1.99  # sigma_w / sigma_u, MIL-F-8785C low-altitude Dryden
                                          # at h ~ 1 m: 1/(0.177 + 0.000823 h[ft])^0.4
    wind_tau: float = 2.0           # gust correlation time [s] (first-order Dryden / OU)
    wind_mean: tuple = (0.0, 0.0, 0.0)  # steady wind [m/s]
    wind_max: float = 2.5           # ||w|| bound [m/s]                            (Table I)
    target_wind_gain: float = 0.5   # target drift velocity = v_base + gain * w
    rotor_drag_xy: float = 5.57e-3  # linear rotor drag [N/(m/s)], CF2 (Forster 2015)
    rotor_drag_z: float = 6.25e-3

    # ------------------------------------------- docking success (Eq. 20) [1.12, 1.13, 1.17]
    eps_p: float = 0.05             # ||p_C - p_port|| [m]
    eps_v: float = 0.15             # ||v_C - v_T|| [m/s]
    hold_time: float = 0.5          # condition must hold continuously [s]
    t_max: float = 20.0             # episode timeout [s]

    # ------------------------------------------------------ inner attitude loop
    kp_att: float = 200.0
    kd_att: float = 50.0
    kp_yaw: float = 100.0
    kd_yaw: float = 25.0

    # ---------------------------------------------------------------- helpers
    def with_(self, **kw) -> "Config":
        return replace(self, **kw)

    @property
    def max_tilt(self) -> float:
        return float(np.radians(self.max_tilt_deg))

    @property
    def cone_half_angle(self) -> float:
        return float(np.radians(self.cone_half_angle_deg))

    @property
    def d_port(self) -> float:
        """Distance of the docking port (contact point of the two hulls, scaled by
        alpha_min) from the target centre along -n_app."""
        return self.alpha_min * (self.r_chaser + self.r_target)

    @property
    def d_apex(self) -> float:
        """Distance of the cone apex behind the port (into the target) along n_app."""
        return self.r_capture / np.tan(self.cone_half_angle)

    def arr(self, name: str) -> np.ndarray:
        return np.asarray(getattr(self, name), dtype=float)


STATIC = Config()
LINEAR = Config(v_target_base=(0.15, 0.10, 0.0))
CASES = {"static": STATIC, "linear": LINEAR}


def docking_frame(n_app: np.ndarray) -> np.ndarray:
    """Orthonormal basis whose 3rd column is the approach axis (-n_app, pointing from the
    target towards the approaching chaser). Columns 1-2 span the lateral plane."""
    a = -np.asarray(n_app, float)
    a = a / np.linalg.norm(a)
    helper = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = helper - a * (a @ helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    return np.column_stack([e1, e2, a])


def weight_matrix(diag_dock: tuple, n_app) -> np.ndarray:
    """World-frame weight matrix for a diagonal weight expressed in the docking frame."""
    R = docking_frame(np.asarray(n_app, float))
    return R @ np.diag(diag_dock) @ R.T
