"""Identify the plant quantities the NMPC model relies on, from the MuJoCo model itself.

  python tools/identify_plant.py

1. Drag: MuJoCo's fluid (body) drag at several airspeeds -> quadratic coefficient; plus the
   linear rotor drag of Config; least-squares linear coefficient over 0..1.5 m/s
   -> Config.drag_model.  [sync_paper 2.13]
2. Thrust lag: step response of the collective-thrust actuator -> tau_t.  [sync_paper 2.1]
3. Attitude response of the inner loop to roll steps from hover: time to 63 %, mean delay,
   and the least-squares first-order time constant over 0.6 s (-> Config.tau_rp) [2.9, 3.2]:
   firmware PID and SO(3) cascade on the per-motor CF2.1 plant (Category 3), cascade and
   Category-1 PD on the ideal body-wrench plant (Category 2).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from docking import STATIC  # noqa: E402
from docking import dynamics as dyn  # noqa: E402
from docking.crazyflie import CfPid, mix_wrench  # noqa: E402
from docking.sim import _euler_zyx, actuator_gear, attitude_torque, load_model  # noqa: E402


def drag(cfg):
    m, d = load_model()
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cf2")
    mass = m.body_mass[cid]
    d.qpos[0:3] = [0, 0, 1]
    vs = np.array([0.25, 0.5, 1.0, 1.5, 2.0])
    coef = []
    for ax in (0, 2):
        a = []
        for v in vs:
            d.qvel[:] = 0
            d.qvel[ax] = v
            mujoco.mj_forward(m, d)
            a.append(-d.qfrc_passive[ax] / mass)
        a = np.array(a)
        c2 = float(np.sum(a * vs**2) / np.sum(vs**4))           # a = c2 v|v|
        rel = np.max(np.abs(a - c2 * vs**2) / a)
        k_rotor = (cfg.rotor_drag_xy if ax == 0 else cfg.rotor_drag_z) / mass
        vv = np.linspace(0, 1.5, 301)
        k_lin = float(np.sum((k_rotor * vv + c2 * vv**2) * vv) / np.sum(vv**2))
        coef.append(k_lin)
        print(f"  axis {'xy' if ax == 0 else 'z '}: body drag {c2:.4f} v|v| m/s^2 (fit error {100 * rel:.2f} %),"
              f" rotor {k_rotor:.3f} v  ->  linear LS fit over 0-1.5 m/s: k = {k_lin:.3f} 1/s")
    print(f"  Config.drag_model = ({coef[0]:.2f}, {coef[0]:.2f}, {coef[1]:.2f})   (current {cfg.drag_model})")


def hover_sim(cfg, steps, u_of_t, record):
    m, d = load_model()
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cf2")
    mass, J, gear = m.body_mass[cid], m.body_inertia[cid].copy(), actuator_gear(m)
    motors = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"motor{i}") for i in range(1, 5)]
    d.qpos[0:3] = [0, 0, 1]
    if cfg.plant_actuation == "motors":
        for a in motors:
            d.act[m.actuator_actadr[a]] = mass * cfg.g / 4
    else:
        d.act[0] = mass * cfg.g
    mujoco.mj_forward(m, d)
    h = m.opt.timestep
    pid = CfPid(h)
    out = []
    for k in range(steps):
        u = u_of_t(k * h)
        R = d.xmat[cid].reshape(3, 3)
        om = d.qvel[3:6].copy()
        if cfg.plant_actuation == "motors":
            d.ctrl[motors] = (pid.step(u[0], u[1], u[2], _euler_zyx(R), om, mass) if cfg.attitude_ctrl == "cf_pid"
                              else mix_wrench(mass * u[2], attitude_torque(cfg, u, R, om, J)))
        else:
            tau = attitude_torque(cfg, u, R, om, J)
            d.ctrl[0] = np.clip(mass * u[2], 0, m.actuator_ctrlrange[0, 1])
            d.ctrl[1:4] = np.clip(tau / gear, -1, 1)
        mujoco.mj_step(m, d)
        out.append(record(m, d, cid, mass))
    return np.array(out), h


def first_order_fit(t, y, y_final):
    y = y / y_final
    t63 = float(t[np.argmax(y >= 1 - np.exp(-1))]) if (y >= 1 - np.exp(-1)).any() else np.nan
    tau_int = float(np.trapezoid(1 - y, t))                       # mean delay
    return t63, tau_int, float(y.max())


def ls_tau(t, y, y_final, horizon=0.6):
    """Least-squares first-order time constant of a unit-normalised step response."""
    sel = t <= horizon
    taus = np.linspace(0.03, 0.4, 371)
    err = [np.sum((y[sel] / y_final - (1 - np.exp(-t[sel] / tau))) ** 2) for tau in taus]
    return float(taus[int(np.argmin(err))])


def thrust_lag(cfg):
    a1 = cfg.g + 1.0
    acts = None

    def rec(m, d, cid, mass):          # collective thrust of the four motors [m/s^2]
        nonlocal acts
        if acts is None:
            acts = [m.actuator_actadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"motor{i}")]
                    for i in range(1, 5)]
        return float(np.sum(d.act[acts])) / mass

    y, h = hover_sim(cfg, 300, lambda t: np.array([0.0, 0.0, a1]), rec)
    t = (np.arange(len(y)) + 1) * h
    t63, ti, _ = first_order_fit(t, y - cfg.g, a1 - cfg.g)
    print(f"  thrust step: t63 = {t63:.3f} s, mean delay = {ti:.3f} s   (Config.tau_t = {cfg.tau_t})")


def attitude(cfg):
    for plant, ctrl in (("motors", "cf_pid"), ("motors", "cascade"), ("body", "cascade"), ("body", "pd")):
        c = cfg.with_(attitude_ctrl=ctrl, plant_actuation=plant)
        for step in (0.05, 0.2, np.radians(25)):
            y, h = hover_sim(c, 500, lambda t: np.array([step, 0.0, cfg.g / np.cos(step)]),
                             lambda m, d, cid, mass: dyn.tilt_from_R(d.xmat[cid].reshape(3, 3))[0])
            t = (np.arange(len(y)) + 1) * h
            t63, ti, peak = first_order_fit(t, y, step)
            print(f"  {plant:6s} {ctrl:7s} roll step {np.degrees(step):5.1f} deg: t63 = {t63:.3f} s, mean delay ="
                  f" {ti:.3f} s, overshoot = {100 * (peak - 1):5.1f} %, LS tau = {ls_tau(t, y, step):.3f} s"
                  f"   (Config.tau_rp = {cfg.tau_rp})")


if __name__ == "__main__":
    cfg = STATIC
    print("1. drag");        drag(cfg)
    print("2. thrust lag");  thrust_lag(cfg)
    print("3. attitude");    attitude(cfg)
