"""Hardware link: Crazyflie 2.1 over Crazyradio (cflib) + a motion-capture system
(`motioncapture`: vicon, optitrack, qualisys, vrpn, ...). [sync_paper 4.4]

UNTESTED ON HARDWARE (no vehicles in this review). Written against the cflib and
motioncapture APIs; go through sync_paper.md section 17 (hardware checklist) before the first
flight, starting props-off. pip install cflib motioncapture.

What it does
  * motion-capture thread: rigid bodies `chaser` and `target` (names: arguments); streams
    extpose to both vehicles (their on-board estimators) and assembles the 100 Hz frame of
    plant.py from the latest poses: positions, the target's attitude, the chaser's tilt and yaw
    (from motion capture), the chaser's accelerometer (log acc.x/y/z, body frame, g), and the
    collective thrust from the first-order motor model driven by the sent commands. A body
    not seen for > 15 ms is a lost frame (lost_c / lost_t), exactly as in the simulation.
  * prepare(): Kalman estimator + PID controller, high-level takeoff and go_to the start
    points (chaser at p_chaser0; the target hovers at p_target0 on its own controller).
  * send()/keepalive(): cflib Commander.send_setpoint(roll, pitch, yawrate, thrust), re-sent at
    >= 50 Hz (the firmware levels the vehicle after 500 ms without setpoints and stops the
    motors after 2 s).
  * downwash feed-forward [sync_paper 4.8] (cfg.downwash_ff and a target URI): after the
    hand-over the target is held at p_target0 with full-state setpoints (its on-board PID
    position controller) carrying the acceleration feed-forward a = -F_dw / m_T, with F_dw
    from the wake model, the chaser's pose and its commanded thrust. Streamed with the
    chaser's setpoints.
  * finish(): notify_setpoint_stop, then high-level land (both vehicles); estop(): stop setpoint
    (motors off) on both.
"""
from __future__ import annotations

import queue
import threading
import time

import numpy as np

from docking import dynamics as dyn
from docking.crazyflie import PWM_MAX, THRUST_MAX
from docking.estimation import MotorModel
from docking.ground_station import tilt_to_firmware


def _R_from_quat(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class CflibLink:
    def __init__(self, cfg, chaser_uri, target_uri=None, mocap="optitrack", mocap_host="127.0.0.1",
                 chaser_body="chaser", target_body="target", pitch_sign=1.0, mass=None, target_mass=0.027):
        import cflib.crtp
        from cflib.crazyflie import Crazyflie
        from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
        import motioncapture
        if cfg.u_max is None:
            cfg = cfg.with_(u_max=0.35 / (mass or 0.027))       # as plant.thrust_limit
        self.cfg, self.h = cfg, 0.002                           # step unit: 2 ms (as the simulation)
        self.mass = mass or 0.027                               # WEIGH IT (checklist item 1)
        self.pitch_sign = pitch_sign                            # from the props-off check (item 3)
        self.target_mass = target_mass
        self.poses = {}                                         # latest (p, R) per body
        cflib.crtp.init_drivers()
        self.scf = SyncCrazyflie(chaser_uri, cf=Crazyflie(rw_cache="./cache"))
        self.scf.open_link()
        self.cf = self.scf.cf
        self.tcf = None
        if target_uri:
            self.tscf = SyncCrazyflie(target_uri, cf=Crazyflie(rw_cache="./cache"))
            self.tscf.open_link()
            self.tcf = self.tscf.cf
        for c in filter(None, (self.cf, self.tcf)):
            c.param.set_value("stabilizer.estimator", "2")      # Kalman (fuses extpose)
            c.param.set_value("stabilizer.controller", "1")     # PID: the inner loop of sync_paper 3.2
            c.param.set_value("commander.enHighLevel", "1")
        self.mc = motioncapture.connect(mocap, {"hostname": mocap_host})
        self.names = (chaser_body, target_body)
        self.frames = queue.Queue()
        self.lock = threading.Lock()
        self.acc_body = np.zeros(3)
        self.motor = MotorModel(cfg.tau_t, cfg.g)
        self.u_sent = np.array([0.0, 0.0, cfg.g])
        self.sp = None
        self.t_send = 0.0
        self.t0 = None
        self.running = True
        self._start_log()
        threading.Thread(target=self._mocap_loop, daemon=True).start()
        self._fixes = None
        while self._fixes is None:                              # wait for both bodies
            time.sleep(0.05)

    # ---------------------------------------------------------- telemetry
    def _start_log(self):
        from cflib.crazyflie.log import LogConfig
        lg = LogConfig(name="acc", period_in_ms=10)
        for v in ("acc.x", "acc.y", "acc.z"):
            lg.add_variable(v, "float")
        lg.data_received_cb.add_callback(self._on_log)
        self.cf.log.add_config(lg)
        lg.start()

    def _on_log(self, ts, data, logconf):
        with self.lock:
            self.acc_body = np.array([data["acc.x"], data["acc.y"], data["acc.z"]]) * self.cfg.g

    def _mocap_loop(self):
        last = {n: (None, None, -1.0) for n in self.names}
        t_frame = None
        while self.running:
            self.mc.waitForNextFrame()
            t = time.perf_counter()
            for name, obj in self.mc.rigidBodies.items():
                if name in last:
                    q = obj.rotation
                    last[name] = (np.array(obj.position), _R_from_quat(q.x, q.y, q.z, q.w), t)
                    vehicle = self.cf if name == self.names[0] else self.tcf
                    if vehicle is not None:
                        vehicle.extpos.send_extpose(*obj.position, q.x, q.y, q.z, q.w)
            (pc, Rc, tc), (pt, Rt, tt) = last[self.names[0]], last[self.names[1]]
            self.poses = dict(c=(pc, Rc), t=(pt, Rt))
            if self._fixes is None and pc is not None and pt is not None:
                self._fixes = (pt, pc)
            if self.t0 is None or pc is None or pt is None:
                continue
            tr = t - self.t0
            if t_frame is None:
                t_frame = tr
            while tr >= t_frame:                                # 100 Hz frames
                with self.lock:
                    acc_w = Rc @ self.acc_body - self.cfg.g * dyn.E3
                aT = self.motor.step(self.u_sent[2], self.cfg.est_dt)
                self.frames.put(dict(step=int(t_frame / self.h), t=t_frame, n=1,
                                     a_thr=aT * Rc[:, 2] - self.cfg.g * dyn.E3, acc=acc_w, zc=pc, zt=pt,
                                     tilt=dyn.tilt_from_R(Rc), aT=aT, yaw=dyn.yaw_from_R(Rc), RT=Rt,
                                     lost_c=t - tc > 0.015, lost_t=t - tt > 0.015))
                t_frame += self.cfg.est_dt

    # ------------------------------------------------------------- link API
    def first_fixes(self):
        return self._fixes

    def prepare(self):
        c = self.cfg
        if self.tcf is not None:
            self.tcf.high_level_commander.takeoff(c.p_target0[2], 3.0)
            time.sleep(3.5)
            self.tcf.high_level_commander.go_to(*c.p_target0, 0.0, 3.0)
        self.cf.high_level_commander.takeoff(c.p_chaser0[2], 3.0)
        time.sleep(3.5)
        self.cf.high_level_commander.go_to(*c.p_chaser0, 0.0, 4.0)
        time.sleep(4.5)
        self.t0 = time.perf_counter()

    def now(self):
        return time.perf_counter()

    def step_index(self, t_rel):
        return int(t_rel / self.h)

    def poll(self):
        out = []
        while True:
            try:
                out.append(self.frames.get_nowait())
            except queue.Empty:
                return out

    def _send(self, sp):
        roll, pitch, aT, yawrate = sp
        thrust = int(np.clip(self.mass * aT / 4.0 / THRUST_MAX * PWM_MAX, 0, PWM_MAX))
        self.cf.commander.send_setpoint(np.degrees(roll), self.pitch_sign * np.degrees(pitch),
                                        np.degrees(yawrate or 0.0), thrust)
        self.t_send = time.perf_counter()

    def send(self, sp):
        self.sp = sp
        self.u_sent = np.array([0.0, 0.0, sp[2]])
        self._send(sp)

    def keepalive(self, sp):
        if self.sp is not None and time.perf_counter() - self.t_send > 0.02:
            self._send(self.sp)
            self._target_ff()

    def _target_ff(self):
        """Hold the target at p_target0 with the downwash acceleration feed-forward [4.8]."""
        if self.tcf is None or not self.cfg.downwash_ff or "c" not in self.poses or self.poses["c"][0] is None:
            return
        from docking.crazyflie import MOTOR_XY
        from docking.environment import downwash_wrench
        (pc, Rc), (pt, Rt) = self.poses["c"], self.poses["t"]
        F, _ = downwash_wrench(self.cfg, pc, Rc, self.mass * self.motor.a, pt, Rt, MOTOR_XY)
        acc = -self.cfg.downwash_ff_gain * F / self.target_mass
        self.tcf.commander.send_full_state_setpoint(list(self.cfg.p_target0), [0.0, 0.0, 0.0], list(acc),
                                                    [0.0, 0.0, 0.0, 1.0], 0.0, 0.0, 0.0)

    def sleep(self, s):
        time.sleep(s)

    def finish(self, outcome):
        self.land()

    def land(self):
        for c in filter(None, (self.cf, self.tcf)):
            c.commander.send_notify_setpoint_stop()
            c.high_level_commander.land(0.0, 3.0)
        time.sleep(3.5)
        self.running = False

    def estop(self):
        for c in filter(None, (self.cf, self.tcf)):
            c.commander.send_stop_setpoint()
        self.running = False


__all__ = ["CflibLink", "tilt_to_firmware"]
