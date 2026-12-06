"""The ground-station controller: estimation, latency prediction, safety supervisor, SCP-NMPC
and the setpoint sent to the vehicle. [sync_paper 4.3]

This is the code that runs on the PC in an experiment. It sees only what hardware provides
(plant.py: the 100 Hz frame of motion capture + on-board telemetry) and outputs the
firmware setpoint. sim.py runs it against the simulated Plant; flight/ runs the *same* class
against a real Crazyflie (cflib / Crazyswarm2) with an asynchronous solve and a deadline.

Setpoint [sync_paper 4.1]: the NMPC input u = [phi, theta, a_T] describes the thrust direction
b3 = Ry(theta) Rx(phi) e3 in the *world* frame at zero yaw. The firmware interprets roll and
pitch as ZYX Euler angles in its own yaw frame, b3 = Rz(psi) Ry(theta_fw) Rx(phi_fw) e3. With
yaw_frame_comp the setpoint is (phi_fw, theta_fw) = tilt(Rz(-psi_hat) b3(u)), exact for any
yaw; without it a vehicle at yaw psi tilts its thrust by the wrong rotation (at 90 deg, roll
and pitch swap). Yaw is commanded as a yaw *rate* (cflib send_setpoint / Crazyswarm2
cmd_vel_legacy), psi_rate = k_yaw wrap(psi_d - psi_hat), psi_d = 0 or, with yaw_align, the
target's yaw + yaw_offset [4.9]. yaw_mode = "hold0" reproduces Categories 2-3 (the firmware
holds yaw 0 itself; no conversion).
"""
from __future__ import annotations

import numpy as np

from . import dynamics as dyn
from .config import Config
from .estimation import ChaserKF, ChaserKFLegacy, TargetKF, TargetKFLegacy, make_target_filter
from .planner import ScpNmpc
from .safety import ABORT, BLIND, DOCK, GIVE_UP, Supervisor


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def tilt_to_firmware(u: np.ndarray, psi: float) -> tuple[float, float]:
    """World-frame tilt (phi, theta) of the NMPC -> firmware roll/pitch at yaw psi. [4.1]"""
    b = dyn.thrust_dir(u[0], u[1])
    c, s = np.cos(psi), np.sin(psi)
    b = np.array([c * b[0] + s * b[1], -s * b[0] + c * b[1], b[2]])       # Rz(-psi) b
    return float(-np.arcsin(np.clip(b[1], -1.0, 1.0))), float(np.arctan2(b[0], b[2]))


class GroundStation:
    def __init__(self, cfg: Config, h: float, zt0=None, zc0=None, legacy_init=None, controller=None):
        """cfg.u_max must be set. zt0, zc0: first motion-capture fixes (KF initialisation);
        legacy_init = (p_T, v_base) for the Category-1 filters. controller: a baseline
        (baselines.py) used in place of the SCP-NMPC, same interface as ScpNmpc.solve."""
        self.cfg = cfg
        self.legacy = cfg.estimator == "legacy"
        self.planner = controller if controller is not None else ScpNmpc(cfg)
        if self.legacy:
            self.kf_t = TargetKFLegacy(cfg, *legacy_init)
            self.kf_c = ChaserKFLegacy(cfg, cfg.arr("p_chaser0"))
        else:
            self.kf_t = make_target_filter(cfg, zt0)
            self.kf_c = ChaserKF(cfg, zc0)
        self.sup = Supervisor(cfg) if cfg.supervisor else None
        self.steps_per_est = int(round(cfg.est_dt / h))
        self.n_cmd_delay = int(round(cfg.cmd_delay / h))
        self.steps_per_nmpc = int(round(cfg.dt / h))
        self.lat_model = (dyn.DiscreteModel(cfg.est_dt, cfg.g, [cfg.tau_rp, cfg.tau_rp, cfg.tau_t],
                                            cfg.arr("drag_model"), scheme="zoh") if cfg.latency_comp else None)
        self.t_lat = cfg.mocap_delay + cfg.cmd_delay
        self.n_lat = int(round(self.t_lat / cfg.est_dt))
        self.u_cmd = np.array([0.0, 0.0, cfg.g])
        self.sp = self._setpoint(self.u_cmd, 0.0, 0.0)
        self.timeline = [(0, self.u_cmd.copy(), self.sp)]   # (first step, u, setpoint) incl. pending
        self.phase, self.mode, self.info = 0, DOCK, None
        self.t_fix_c = self.t_fix_t = 0.0
        self.RT_meas = np.eye(3)
        self.fr = None
        self.yaw_hat = 0.0
        self.psi_d = 0.0
        self.deadline_missed = False     # set by the flight runner; counts as a planner fallback [4.4]

    # ------------------------------------------------------------ estimation
    def on_frame(self, fr: dict):
        """A 100 Hz frame arrives (after the motion-capture delay). [2.6, 3.5, 3.6]"""
        self.fr = fr
        if fr["n"] > 0:
            self.kf_c.predict(fr["a_thr"])
            self.kf_c.update_accel(fr["acc"], fr["a_thr"], fr["n"])
            self.kf_t.predict()
        if not fr["lost_c"]:
            self.kf_c.update_position(fr["zc"])
            self.t_fix_c = fr["t"]
            self.yaw_hat = fr.get("yaw", 0.0)
        if not fr["lost_t"]:
            self.kf_t.update_position(fr["zt"])
            self.t_fix_t = fr["t"]
            if "RT" in fr:
                self.RT_meas = fr["RT"]

    # --------------------------------------------------------------- command
    def u_at(self, k: int) -> np.ndarray:
        """NMPC command active on board at simulation step k (past, present or already sent)."""
        return self._at(k)[1]

    def sp_at(self, k: int):
        """Firmware setpoint (roll, pitch, a_T, yawrate) active on board at step k."""
        return self._at(k)[2]

    def _at(self, k):
        e = self.timeline[0]
        for item in self.timeline:
            if item[0] <= k:
                e = item
            else:
                break
        return e

    def _setpoint(self, u, yaw_hat, psi_d):
        c = self.cfg
        if c.yaw_mode == "hold0":
            return (float(u[0]), float(u[1]), float(u[2]), None)
        roll, pitch = tilt_to_firmware(u, yaw_hat) if c.yaw_frame_comp else (float(u[0]), float(u[1]))
        rate = float(np.clip(c.k_yaw * wrap(psi_d - yaw_hat), -c.yawrate_max, c.yawrate_max))
        return (roll, pitch, float(u[2]), rate)

    def target_yaw(self) -> float:
        return dyn.yaw_from_R(self.RT_meas)

    # ------------------------------------------------------------------ step
    def step(self, t: float, step: int, legacy_meas=None, verbose: bool = False, commit: bool = True) -> np.ndarray:
        """One NMPC step at time t / simulation step `step`. Returns the NMPC input u; the
        setpoint it becomes is appended to the command timeline (active after cmd_delay)."""
        c, kf_c, kf_t, planner = self.cfg, self.kf_c, self.kf_t, self.planner
        if self.legacy:  # Category-1 filter: 10 Hz, commanded acceleration as input
            zt, zc, (phi_m, theta_m) = legacy_meas
            kf_t.predict()
            kf_t.update_position(zt)
            kf_c.predict(dyn.thrust_acc(self.u_cmd, c.g))
            kf_c.update_position(zc)
            aT0 = self.u_cmd[2]
        else:
            phi_m, theta_m = self.fr["tilt"]
            aT0 = self.fr["aT"]
        self.aT0 = aT0
        x0 = np.r_[kf_c.x[0:6], phi_m, theta_m, aT0, kf_c.x[6:9]]
        x_tar = kf_t.planner_state()
        if self.lat_model is not None:     # predict over the latency [3.5]
            k0 = self.fr["step"]
            for j in range(self.n_lat):
                x0 = self.lat_model.step(x0, self.u_at(k0 + j * self.steps_per_est))
            x_tar = kf_t.predict_ahead(self.t_lat)
        self.x0, self.x_tar = x0, x_tar
        quad = "RT" in (self.fr or {})
        R_T = self.RT_meas if (quad and c.port_on_target_body) else None
        planner.set_target_attitude(R_T)
        axis = -planner.n_cur                       # from the target towards the chaser
        port_hat = planner.port_from_target(x_tar[0:3])
        rel_hat = x0[0:3] - port_hat
        lateral = np.linalg.norm(rel_hat - (rel_hat @ axis) * axis)
        self.psi_d = wrap(self.target_yaw() + np.radians(c.yaw_offset_deg)) if c.yaw_align else 0.0
        yaw_err = abs(wrap(self.yaw_hat - self.psi_d))

        if self.sup is not None:                           # safety supervisor [3.7]
            s_in = dict(p_hat=x0[0:3], age_c=t - self.t_fix_c, age_t=t - self.t_fix_t,
                        last_fallback=(self.info is not None and self.info.fallback != "none") or self.deadline_missed,
                        dist_port=float(np.linalg.norm(rel_hat)), lateral=float(lateral), port_hat=port_hat,
                        alpha=float(np.linalg.norm(x0[0:3] - x_tar[0:3]) / (c.r_chaser + c.r_target)),
                        closing_speed=float(-(x0[3:6] - x_tar[3:6]) @ axis), phase=self.phase,
                        target_tilt_deg=float(np.degrees(np.arccos(np.clip(self.RT_meas[2, 2], -1, 1)))),
                        target_speed=float(np.linalg.norm(x_tar[3:6])),
                        dist_abort_point=float(np.linalg.norm(x0[0:3] - (port_hat + axis * c.sup_abort_standoff))))
            new_mode = self.sup.update(t, s_in)
            if new_mode != self.mode:
                if verbose:
                    print(f"[{t:5.2f}s] supervisor: {self.sup.events[-1][1]} ({self.sup.events[-1][2]})")
                if new_mode == DOCK:
                    self.phase = 0
                self.mode = new_mode
        yaw_ok = (not c.yaw_align) or yaw_err < np.radians(c.yaw_phase_tol_deg)
        if self.mode == DOCK and self.phase == 0 and lateral < c.phase_switch_lateral and yaw_ok:
            self.phase = 1
            if verbose:
                print(f"[{t:5.2f}s] Phase 1 (cone) activated")

        if self.mode == BLIND:     # no position: level, hover thrust from the disturbance estimate
            self.u_cmd = np.array([0.0, 0.0, float(np.clip(c.g - kf_c.x[8], c.u_min, c.u_max))])
            planner.X_ref = None          # replan from scratch when the position returns
        elif self.mode in (ABORT, GIVE_UP):
            self.u_cmd, self.info = planner.solve(x0, x_tar, 0, R_T, standoff=c.sup_abort_standoff)
        else:
            self.u_cmd, self.info = planner.solve(x0, x_tar, self.phase, R_T)
        if commit:
            self.commit(step, self.u_cmd)
        return self.u_cmd

    def commit(self, step: int, u: np.ndarray):
        """Record that u is sent now (step) and becomes active on board after cmd_delay. The
        simulation commits every solution; the flight runner commits what it actually sent
        at the deadline (the new solution, or the fallback if the solve was late) [4.2]."""
        self.u_cmd = np.asarray(u, float).copy()
        self.sp = self._setpoint(self.u_cmd, self.yaw_hat, self.psi_d)
        self.timeline.append((step + self.n_cmd_delay, self.u_cmd.copy(), self.sp))
        while len(self.timeline) > 2 and self.timeline[1][0] <= step - 2 * self.steps_per_nmpc:
            self.timeline.pop(0)

    def fallback_input(self) -> np.ndarray:
        """Input for a missed deadline: the next input of the last plan (planner fallback F1)."""
        U = getattr(self.planner, "U_ref", None)
        return U[1].copy() if U is not None and len(U) > 1 else self.u_cmd.copy()
