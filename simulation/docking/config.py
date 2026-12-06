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
    scp_tol: float = 1e-2           # convergence: scaled ||X - X_ref||_inf (x / trust_scale) [2.3]
    est_dt: float = 0.01            # estimator rate (100 Hz: motion capture + IMU)  [2.6]
    # method switches; the non-default values reproduce the Category-1 methods for the
    # ablation in sync_paper.md section 2 only
    discretization: str = "zoh"     # "zoh" (exact, [2.1]) | "euler" (paper Eq. 6)
    estimator: str = "imu"          # "imu" (pos + accelerometer, 100 Hz) | "legacy" (10 Hz, pos only)
    attitude_ctrl: str = "cf_pid"   # "cf_pid" (Crazyflie firmware PID, [3.2]) | "cascade" (SO(3)
                                    # angle -> rate loop, [2.9]) | "pd" (Cat. 1)

    # ----------------------------------------------------------------- vehicle
    g: float = 9.81
    tau_rp: float = 0.15            # roll/pitch first-order time constant [s]; identified for the
                                    # firmware PID loop (tools/identify_plant.py) [3.2]; 0.1 for cascade
    tau_t: float = 0.05             # collective-thrust (motor) time constant [s]; the plant's
                                    # actuator filter in cf2.xml uses the same value   [2.1]
    u_min: float = 2.0              # min collective thrust acceleration [m/s^2]   (Table I)
    u_max: float | None = None      # None -> derived from the MuJoCo actuator     [1.8]
    max_tilt_deg: float = 25.0      # (Table I)
    v_max: float = 5.0              # (Table I)
    # linear drag of the prediction / estimation model, K = diag(kxy, kxy, kz) [1/s] [2.13]:
    # rotor drag (Forster 2015: 5.57e-3, 6.25e-3 N s/m over 0.027 kg = 0.206, 0.231) plus the
    # least-squares linear fit over 0-1.5 m/s of MuJoCo's quadratic body drag (0.113 v|v|,
    # 0.163 v|v| m/s^2, measured: tools/identify_plant.py). Set (0, 0, 0) to disable.
    drag_model: tuple = (0.33, 0.33, 0.42)

    # ---------------------------------------------------------------- scenario
    p_chaser0: tuple = (-2.5, 0.0, 1.5)
    p_target0: tuple = (1.0, 0.0, 1.0)
    v_target_base: tuple = (0.0, 0.0, 0.0)   # Case 2 uses (0.15, 0.10, 0.0)
    p_obs: tuple = (-1.0, 0.0, 1.25)
    r_obs: float = 0.4
    z_min: float = 0.2              # floor constraint on the chaser centre (r_C + 0.1 m)  [2.15]
    r_safe: float = 0.1             # margin between the chaser hull and the obstacle (Table I):
                                    # centre clearance R_o + r_C + r_safe = 0.6 m          [2.5]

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
    # terminal set [2.12]: x_N is a relative equilibrium (v_N = v_T, attitude/thrust at the
    # trim), i.e. the plan must end able to hold station on the target
    terminal_equilibrium: bool = False

    # ------------------------------------------------------------ trust region [1.11]
    trust_mode: str = "ratio"       # "ratio" (SCvx-style) or "schedule" (original x1.1)
    # per-variable scale of the trust region (position m, velocity m/s, angles rad (0 ->
    # max_tilt), thrust m/s^2): |x - x_ref| <= r * s, so r is dimensionless [2.3]
    trust_scale: tuple = (1.0, 1.0, 0.0, 2.0)
    trust_r0: float = 1.0
    trust_r_min: float = 0.02
    trust_r_max: float = 3.0

    # -------------------------------------------------------------- estimation
    # sensors [2.6] (noise std per raw sample; the IMU and attitude run at 500 Hz)
    meas_noise_std: float = 0.01    # position (motion capture, 100 Hz), chaser and target [m]
    acc_noise_std: float = 0.1      # accelerometer, incl. vibration [m/s^2]
    gyro_noise_std: float = 0.01    # [rad/s]
    att_noise_std: float = 0.005    # onboard attitude estimate, per axis [rad]
    # chaser KF [p, v, d]: R from the sensor noise above; continuous process noise
    kf_chaser_qv: float = 1e-3      # unmodelled acceleration, white [(m/s^2)^2 s]
    kf_chaser_qd: float = 0.1       # disturbance random walk [(m/s^2)^2 / s]
    kf_chaser_P0_vel: float = 0.01
    kf_chaser_P0_d: float = 0.1
    # target KF [p, v]: white-acceleration model (gusts move the target)
    kf_target_qa: float = 0.05      # [(m/s^2)^2 s]
    kf_target_P0_vel: float = 0.25  # v0 = 0 with a 0.5 m/s prior std [O7]
    # Category-1 chaser filter (estimator="legacy" only; Table I values)
    kf_legacy_Q: tuple = (0.05, 0.2, 0.5)
    kf_legacy_R: float = 0.05

    # ---------------------------------------------------- wind / disturbance [1.6, 1.7]
    wind_sigma: float = 0.1         # horizontal gust standard deviation per axis [m/s]
    wind_sigma_z_ratio: float = 1 / 1.99  # sigma_w / sigma_u, MIL-F-8785C low-altitude Dryden
                                          # at h ~ 1 m: 1/(0.177 + 0.000823 h[ft])^0.4
    wind_tau: float = 2.0           # gust correlation time [s] (first-order Dryden / OU)
    wind_mean: tuple = (0.0, 0.0, 0.0)  # steady wind [m/s]
    wind_max: float = 2.5           # ||w|| bound [m/s]                            (Table I)
    target_wind_gain: float = 0.5   # steady-state target drift velocity = v_base + gain * w
    target_wind_tau: float = 1.0    # first-order response of the target velocity to the wind [s]
                                    # (0 -> instantaneous, the Category-1 model)        [2.14]
    rotor_drag_xy: float = 5.57e-3  # linear rotor drag [N/(m/s)], CF2 (Forster 2015)
    rotor_drag_z: float = 6.25e-3

    # ------------------------------------------- docking success (Eq. 20) [1.12, 1.13, 1.17]
    eps_p: float = 0.05             # ||p_C - p_port|| [m]
    eps_v: float = 0.15             # ||v_C - v_T|| [m/s]
    hold_time: float = 0.5          # condition must hold continuously [s]
    t_max: float = 20.0             # episode timeout [s]

    # ------------------------------------------------------ inner attitude loop [2.9]
    # cascade: omega_d = -e_R / tau_rp (SO(3) error), torque = J k_rate (omega_d - omega)
    # + omega x J omega. With k_rate >= 4/tau_rp the closed loop is overdamped with mean
    # delay tau_rp, i.e. the first-order lag the NMPC model assumes.
    k_rate: float = 50.0            # rate-loop bandwidth [1/s]
    # "cf_pid" = the stock Crazyflie firmware attitude/rate PID + mixer (crazyflie.py), i.e.
    # the inner loop that actually flies on hardware [3.2]
    # Category-1 PD (attitude_ctrl="pd" only)
    kp_att: float = 200.0
    kd_att: float = 50.0
    kp_yaw: float = 100.0
    kd_yaw: float = 25.0

    # ------------------------------------------- Category 3: real-world translation [3.x]
    # plant
    plant_actuation: str = "motors"  # "motors": 4 CF2.1 rotors with lag, firmware capping, 0.12 N
                                     # each [3.1] | "body": ideal thrust + torque (Category 2)
    target_model: str = "quad"       # "quad": free-flying CF2.1 under its own controller, with
                                     # attitude [3.3] | "kinematic": mocap body (Category 2)
    target_kv_xy: float = 0.33       # weak horizontal velocity loop of the distressed target
    target_kp_z: float = 16.0        # its altitude hold (PID, 100 Hz)
    target_kd_z: float = 7.0
    target_ki_z: float = 8.0
    downwash: bool = True            # chaser wake on the target [3.4]
    downwash_gain: float = 1.0       # fraction of intercepted momentum flux transferred
    downwash_chaser_scale: float = 0.5  # chaser thrust / simulated CF2 thrust for the wake: the
                                     # smaller chaser (<= half the target's weight); 1.0 = equal
                                     # CF2 pair, which fails with latency [3.4]
    downwash_spread: float = 0.085   # jet growth ds/dz (calibrated: 9 g at 0.3 m, Neural-Swarm)
    downwash_r_prop: float = 0.0225  # CF2.1 propeller radius [m]
    target_fail_time: float | None = None  # stress test only: the target loses power at this
    target_fail_thrust: float = 0.6        #   time and keeps this fraction of hover thrust
    plant_mass_scale: float = 1.0    # robustness tests only: true chaser mass / nominal
    plant_thrust_scale: float = 1.0  # robustness tests only: true motor thrust / commanded
    # planner: the port and the docking axis are fixed to the target body (measured
    # attitude), not to the world [3.3]
    port_on_target_body: bool = True
    # timing and sensing [3.5, 3.6]
    mocap_delay: float = 0.01        # measurement -> ground-station latency [s]
    cmd_delay: float = 0.08          # measurement -> command applied on board [s] (solve
                                     # deadline 70 ms + radio 10 ms)
    latency_comp: bool = True        # predict x0 over mocap_delay + cmd_delay with the model
    dropout_rate: float = 0.05       # motion-capture frames lost (stationary rate, per body)
    dropout_burst: float = 5.0       # mean burst length [frames of 10 ms]
    # safety [3.7]: arena fence (x_min, x_max, y_min, y_max, z_max) as planner constraints
    # and supervisor trigger; supervisor thresholds (see safety.py)
    geofence: tuple | None = (-3.5, 3.5, -2.5, 2.5, 2.5)  # set to YOUR arena minus ~0.3 m
    geofence_margin: float = 0.3     # fence -> arena wall [m]: beyond fence + margin is unsafe
    supervisor: bool = True
    sup_fence_tol: float = 0.1       # chaser estimate this far beyond the fence -> abort [m]
    sup_max_age_c: float = 0.15
    sup_max_age_t: float = 0.30
    sup_blind_after: float = 0.50
    sup_max_fallback: int = 3
    sup_near: float = 0.5            # "close to the port" [m]
    sup_v_close: float = 1.0         # max approach speed along the axis when close [m/s]
    sup_alpha_abort: float = 1.0     # hull contact imminent: centre distance < this x (r_C + r_T)
    sup_lateral_abort: float = 0.1   # ... while this far off the docking axis [m] (2 r_capture)
    sup_target_tilt_deg: float = 30.0
    sup_target_speed: float = 1.5
    sup_abort_standoff: float = 0.6  # abort point above the port [m]
    sup_abort_reached: float = 0.15
    sup_hold_time: float = 1.0
    sup_max_aborts: int = 3

    # ------------------------------------------------ Category 4: essential + excellent [4.x]
    # yaw [4.1, 4.9]: the firmware flies roll/pitch in its own yaw frame and takes a yaw *rate*
    yaw_mode: str = "rate"           # "rate": yaw-rate setpoint closed on the ground station (as
                                     # cflib / Crazyswarm2 fly it) | "hold0": firmware holds yaw 0 (Cat. 3)
    yaw_frame_comp: bool = True      # rotate the NMPC's world-frame tilt into the firmware yaw frame
    k_yaw: float = 1.5               # yaw P gain on the ground station [1/s]
    yawrate_max: float = 1.0         # [rad/s]
    chaser_yaw0_deg: float = 0.0     # initial chaser yaw (tests of the yaw-frame conversion)
    yaw_align: bool = False          # align the chaser's yaw with the target's before capture [4.9]
    yaw_offset_deg: float = 0.0      # desired chaser yaw relative to the target's
    yaw_phase_tol_deg: float = 15.0  # yaw error that still allows Phase 1 (yaw_align only)
    eps_yaw_deg: float = 10.0        # yaw tolerance of a keyed latch at capture (yaw_align only)
    target_yaw0_deg: float = 0.0     # target heading (QuadTarget)
    target_yaw_rate_deg: float = 0.0 # target turning slowly [deg/s] (QuadTarget)
    # real-time budget of one NMPC step on the ground station [4.2]: stop iterating when the
    # next SCP iteration would end after it (None: iteration count only, reproducible)
    scp_time_budget: float | None = None
    # target motion and prediction [4.6]
    target_motion: str = "drift"     # "drift": distressed target (Cat. 2-3) | "circle" | "weave":
                                     # a manoeuvring target tracking a reference with its own PD
    target_circle_radius: float = 0.5
    target_circle_speed: float = 0.3  # [m/s]
    target_kp_xy: float = 4.0        # PD of a manoeuvring target
    target_kd_xy: float = 3.0
    target_predictor: str = "cv"     # "cv" constant velocity | "ca" constant acceleration |
                                     # "imm" interacting multiple model (CV + CA)
    kf_target_qj: float = 0.5        # CA filter: white-jerk intensity [(m/s^3)^2 s]
    imm_p_switch: float = 0.02       # IMM: model switching probability per second
    target_acc_horizon: float = 1.0  # CA prediction: acceleration decays with this time constant [s]
    # cooperative downwash compensation by the target [4.8]: the target feeds forward the
    # predicted wake force from the chaser's position and thrust (sent over the radio)
    downwash_ff: bool = True
    downwash_ff_gain: float = 1.0    # model-error test: feed-forward / true wake
    # baselines and solver variants [4.7]
    linearization: str = "plan"      # "plan": SCP about the previous plan | "hover": linear MPC
                                     # (dynamics linearised once about the trim)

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

# Category-2 plant and methods (sync_paper.md Part II): every Category-3 addition off. With
# this preset the code reproduces results/journal/category2 bit-for-bit.
CAT2_METHODS = dict(plant_actuation="body", attitude_ctrl="cascade", target_model="kinematic",
                    downwash=False, port_on_target_body=False, mocap_delay=0.0, cmd_delay=0.0,
                    latency_comp=False, dropout_rate=0.0, geofence=None, supervisor=False,
                    tau_rp=0.1, yaw_mode="hold0", downwash_ff=False)
# Category-3 code (sync_paper.md Part III): every Category-4 change off; reproduces
# results/journal/category3 bit-for-bit.
CAT3_METHODS = dict(yaw_mode="hold0", downwash_ff=False)
# The Category-1 methods (sync_paper.md, end of Category 1), for the ablation only: Euler
# discretisation, 10 Hz position-only KF, PD attitude loop, no drag in the model,
# unscaled trust region, obstacle clearance without the hull radius (0.5 m).
LEGACY_METHODS = dict(**CAT2_METHODS) | dict(discretization="euler", estimator="legacy", attitude_ctrl="pd",
                      drag_model=(0.0, 0.0, 0.0), trust_scale=(1.0, 1.0, 1.0, 1.0),
                      trust_r0=2.0, trust_r_min=0.05, scp_tol=1e-3, r_safe=0.0)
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

