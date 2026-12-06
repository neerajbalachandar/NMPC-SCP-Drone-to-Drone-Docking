"""Hardware link through Crazyswarm2 (ROS 2). [sync_paper 4.4]

UNTESTED (no ROS 2 / vehicles in this review). Same API as cflib_link.CflibLink, for labs
that already fly Crazyswarm2: its crazyflie_server owns the radios and motion capture
(motion_capture_tracking), so this node only subscribes and publishes:

  in   /poses                      motion_capture_tracking_interfaces/NamedPoseArray
       /<chaser>/acc               custom log topic (crazyflies.yaml: custom_topics, acc.x/y/z, 100 Hz)
  out  /<chaser>/cmd_vel_legacy    geometry_msgs/Twist: linear.y = roll [deg], linear.x = pitch
                                   [deg], angular.z = yaw rate [deg/s], linear.z = thrust (0..65535)
  srv  /<cf>/takeoff, /<cf>/go_to, /<cf>/land, /<cf>/notify_setpoints_stop, /all/emergency

The downwash feed-forward of the target (sync_paper 4.8) would go out as
/<target>/cmd_full_state with acc = -F_dw/m_T (the PID/Mellinger controllers use the
acceleration feed-forward); not wired here.
"""
from __future__ import annotations

import time

import numpy as np

from .cflib_link import _R_from_quat
from docking import dynamics as dyn
from docking.crazyflie import PWM_MAX, THRUST_MAX
from docking.estimation import MotorModel


class Ros2Link:
    def __init__(self, cfg, chaser="cf1", target="cf2", mass=0.027, pitch_sign=1.0):
        import rclpy
        from builtin_interfaces.msg import Duration
        from crazyflie_interfaces.msg import LogDataGeneric
        from crazyflie_interfaces.srv import GoTo, Land, NotifySetpointsStop, Takeoff
        from geometry_msgs.msg import Point, Twist
        from motion_capture_tracking_interfaces.msg import NamedPoseArray
        from std_srvs.srv import Empty
        self.m = dict(Duration=Duration, GoTo=GoTo, Land=Land, Takeoff=Takeoff, Point=Point, Twist=Twist,
                      Notify=NotifySetpointsStop, Empty=Empty)
        if cfg.u_max is None:
            cfg = cfg.with_(u_max=0.35 / mass)
        self.cfg, self.h, self.mass, self.pitch_sign = cfg, 0.002, mass, pitch_sign
        self.names = (chaser, target)
        rclpy.init()
        self.rclpy = rclpy
        self.node = rclpy.create_node("scp_nmpc_docking")
        self.pub = self.node.create_publisher(Twist, f"/{chaser}/cmd_vel_legacy", 10)
        self.node.create_subscription(NamedPoseArray, "/poses", self._on_poses, 10)
        self.node.create_subscription(LogDataGeneric, f"/{chaser}/acc", self._on_acc, 10)
        self.cli = {(n, s): self.node.create_client(t, f"/{n}/{s}") for n in self.names
                    for s, t in (("takeoff", Takeoff), ("go_to", GoTo), ("land", Land),
                                 ("notify_setpoints_stop", NotifySetpointsStop))}
        self.estop_cli = self.node.create_client(Empty, "/all/emergency")
        self.last = {n: (None, None, -1.0) for n in self.names}
        self.acc_body = np.zeros(3)
        self.motor = MotorModel(cfg.tau_t, cfg.g)
        self.aT_cmd = cfg.g
        self.frames, self.t0, self.t_frame, self.sp, self.t_send = [], None, None, None, 0.0
        while any(v[0] is None for v in self.last.values()):
            rclpy.spin_once(self.node, timeout_sec=0.1)

    def _on_poses(self, msg):
        t = time.perf_counter()
        for p in msg.poses:
            if p.name in self.last:
                q, x = p.pose.orientation, p.pose.position
                self.last[p.name] = (np.array([x.x, x.y, x.z]), _R_from_quat(q.x, q.y, q.z, q.w), t)
        (pc, Rc, tc), (pt, Rt, tt) = self.last[self.names[0]], self.last[self.names[1]]
        if self.t0 is None or pc is None or pt is None:
            return
        tr = t - self.t0
        self.t_frame = tr if self.t_frame is None else self.t_frame
        while tr >= self.t_frame:
            aT = self.motor.step(self.aT_cmd, self.cfg.est_dt)
            self.frames.append(dict(step=int(self.t_frame / self.h), t=self.t_frame, n=1,
                                    a_thr=aT * Rc[:, 2] - self.cfg.g * dyn.E3,
                                    acc=Rc @ self.acc_body - self.cfg.g * dyn.E3, zc=pc, zt=pt,
                                    tilt=dyn.tilt_from_R(Rc), aT=aT, yaw=dyn.yaw_from_R(Rc), RT=Rt,
                                    lost_c=t - tc > 0.015, lost_t=t - tt > 0.015))
            self.t_frame += self.cfg.est_dt

    def _on_acc(self, msg):
        self.acc_body = np.asarray(msg.values[0:3], float) * self.cfg.g

    def _call(self, name, srv, **kw):
        req = self.cli[(name, srv)].srv_type.Request()
        for k, v in kw.items():
            setattr(req, k, v)
        self.cli[(name, srv)].call_async(req)

    def _dur(self, s):
        return self.m["Duration"](sec=int(s), nanosec=int((s % 1) * 1e9))

    # ------------------------------------------------------------- link API
    def first_fixes(self):
        return self.last[self.names[1]][0], self.last[self.names[0]][0]

    def prepare(self):
        c = self.cfg
        for name, p0 in ((self.names[1], c.p_target0), (self.names[0], c.p_chaser0)):
            self._call(name, "takeoff", height=float(p0[2]), duration=self._dur(3.0))
        self.sleep(3.5)
        for name, p0 in ((self.names[1], c.p_target0), (self.names[0], c.p_chaser0)):
            self._call(name, "go_to", goal=self.m["Point"](x=float(p0[0]), y=float(p0[1]), z=float(p0[2])),
                       yaw=0.0, duration=self._dur(4.0))
        self.sleep(4.5)
        self.t0 = time.perf_counter()

    def now(self):
        return time.perf_counter()

    def step_index(self, t_rel):
        return int(t_rel / self.h)

    def poll(self):
        self.rclpy.spin_once(self.node, timeout_sec=0.0)
        out, self.frames = self.frames, []
        return out

    def _send(self, sp):
        roll, pitch, aT, yawrate = sp
        msg = self.m["Twist"]()
        msg.linear.y, msg.linear.x = float(np.degrees(roll)), float(self.pitch_sign * np.degrees(pitch))
        msg.angular.z = float(np.degrees(yawrate or 0.0))
        msg.linear.z = float(np.clip(self.mass * aT / 4.0 / THRUST_MAX * PWM_MAX, 0, PWM_MAX))
        self.pub.publish(msg)
        self.t_send = time.perf_counter()

    def send(self, sp):
        self.sp, self.aT_cmd = sp, sp[2]
        self._send(sp)

    def keepalive(self, sp):
        if self.sp is not None and time.perf_counter() - self.t_send > 0.02:
            self._send(self.sp)

    def sleep(self, s):
        t_end = time.perf_counter() + s
        while time.perf_counter() < t_end:
            self.rclpy.spin_once(self.node, timeout_sec=min(0.01, max(t_end - time.perf_counter(), 0.0)))

    def finish(self, outcome):
        self.land()

    def land(self):
        for n in self.names:
            self._call(n, "notify_setpoints_stop", remain_valid_millisecs=100)
            self._call(n, "land", height=0.0, duration=self._dur(3.0))
        self.sleep(3.5)

    def estop(self):
        self.estop_cli.call_async(self.m["Empty"].Request())
