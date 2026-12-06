"""Category-4 components: yaw-frame setpoints, ground-station command timeline and deadline
fallback, CA / IMM target filters and prediction, baselines, the real-time budget, the
Category-3 preset, and the flight runner in software-in-the-loop. Run: python -m pytest tests"""
import csv
from pathlib import Path

import numpy as np
import pytest

from docking import CASES, STATIC, episode_metrics, run_episode
from docking import crazyflie as cf
from docking import dynamics as dyn
from docking.baselines import LqrBaseline, PidBaseline
from docking.config import CAT3_METHODS
from docking.ground_station import GroundStation, tilt_to_firmware
from docking.planner import ScpNmpc
from docking.prediction import TargetIMM, TargetKFCA

CFG = STATIC.with_(u_max=12.96)


@pytest.mark.parametrize("psi", [0.0, 0.5, np.pi / 2, -2.5])
def test_tilt_to_firmware_reproduces_thrust_direction(psi):
    """[4.1] Rz(psi) Ry(theta_fw) Rx(phi_fw) e3 must be the NMPC's world-frame b3."""
    u = np.array([0.2, -0.3, 9.81])
    r, p = tilt_to_firmware(u, psi)
    b3 = dyn.R_from_euler_zyx(r, p, psi)[:, 2]
    assert np.allclose(b3, dyn.thrust_dir(u[0], u[1]), atol=1e-12)
    if psi == np.pi / 2:      # at 90 deg yaw, roll and pitch swap roles
        assert abs(r - u[1]) < 0.05 and abs(p + u[0]) < 0.05


def test_cflib_setpoint_uses_yaw():
    sp0 = cf.cflib_setpoint(np.array([0.0, 0.1, 9.81]), 0.027, yaw=0.0)
    sp90 = cf.cflib_setpoint(np.array([0.0, 0.1, 9.81]), 0.027, yaw=np.pi / 2, yawrate=0.2)
    assert sp0["pitch"] == pytest.approx(np.degrees(0.1)) and sp0["roll"] == pytest.approx(0.0, abs=1e-9)
    assert abs(sp90["pitch"]) < 1e-6 and abs(sp90["roll"]) == pytest.approx(np.degrees(0.1), rel=1e-3)
    assert sp90["yawrate"] == pytest.approx(np.degrees(0.2))


def test_firmware_yaw_rate_mode():
    pid = cf.CfPid(0.002)
    f = pid.step(0.0, 0.0, 9.81, (0.0, 0.0, 0.0), np.zeros(3), 0.027, yawrate_d=0.5)
    assert (cf.ALLOC @ f)[3] > 0                    # positive yaw-rate demand -> +z torque


def test_ground_station_commit_and_fallback():
    gs = GroundStation(CFG, 0.002, np.array([1.0, 0, 1]), np.array([-2.5, 0, 1.5]))
    u1, u2 = np.array([0.1, 0.0, 10.0]), np.array([0.0, 0.1, 9.0])
    gs.commit(0, u1)
    gs.commit(50, u2)
    k = gs.n_cmd_delay
    assert np.allclose(gs.u_at(k - 1), [0, 0, CFG.g]) and np.allclose(gs.u_at(k), u1)
    assert np.allclose(gs.u_at(50 + k), u2)
    assert gs.sp_at(50 + k)[3] is not None          # yaw-rate setpoint (default yaw_mode="rate")
    gs.planner.U_ref = np.array([u1, u2, u1])
    assert np.allclose(gs.fallback_input(), u2)


def test_ca_filter_and_imm():
    """[4.6] CA recovers a constant acceleration; the IMM shifts to CA in a manoeuvre."""
    c = CFG
    rng = np.random.default_rng(0)
    a = np.array([0.3, -0.2, 0.0])
    ca, imm = TargetKFCA(c, np.zeros(3)), TargetIMM(c, np.zeros(3))
    mu_cv, a_hat = None, []
    for k in range(1, 400):
        t = k * c.est_dt
        z = (0.5 * a * (t - 2.0)**2 + np.array([0.4, 0, 0]) if k > 200 else np.array([0.2 * t, 0, 0])) \
            + rng.normal(0, c.meas_noise_std, 3)
        if k == 200:
            mu_cv = imm.mu[0]
        for f in (ca, imm):
            f.predict()
            f.update_position(z)
        if k > 300:
            a_hat.append(ca.x[6:9].copy())
    assert mu_cv > 0.5                                     # straight flight: mostly CV
    assert imm.mu[1] > 0.5                                 # accelerating: mostly CA
    assert np.allclose(np.mean(a_hat, axis=0), a, atol=0.1)      # 1 cm noise: a is noisy per sample


def test_planner_acceleration_prediction_and_dpp():
    pl = ScpNmpc(CFG.with_(target_predictor="imm"))
    assert pl.prob.is_dpp()
    x = np.r_[1.0, 0, 1, 0.2, 0, 0, 0.0, 0.3, 0]
    pT, vT = pl.target_prediction(x), pl.target_velocity_prediction(x)
    T = CFG.target_acc_horizon
    t = CFG.N * CFG.dt
    assert pT[-1, 1] == pytest.approx(0.3 * (T * t - T * T * (1 - np.exp(-t / T))))
    assert np.allclose(np.diff(pT, axis=0)[:, 1] / CFG.dt, 0.5 * (vT[1:, 1] + vT[:-1, 1]), atol=2e-3)
    u, info = pl.solve(np.r_[-1.0, 0, 1.5, 0, 0, 0, 0, 0, 9.81, 0, 0, 0], x, 0)
    assert info.accepted > 0


def test_scp_time_budget():
    pl = ScpNmpc(CFG.with_(scp_time_budget=1e-6, max_scp_iters=4))
    _, info = pl.solve(np.r_[-1.0, 0, 1.5, 0, 0, 0, 0, 0, 9.81, 0, 0, 0], np.r_[1.0, 0, 1, 0, 0, 0], 0)
    assert info.iters == 1 and info.accepted == 1


def test_baselines_stable_and_limited():
    c = CFG.with_(dt=0.02)
    lqr = LqrBaseline(c)
    m = dyn.DiscreteModel(c.dt, c.g, [c.tau_rp, c.tau_rp, c.tau_t], c.arr("drag_model"))
    assert lqr.Kx.shape == (3, 9) and m is not None
    pid = PidBaseline(c)
    u = pid.to_input(np.array([50.0, 0.0, 0.0]))
    assert abs(u[1]) <= c.max_tilt + 1e-9 and c.u_min <= u[2] <= c.u_max
    x0 = np.r_[-2.5, 0, 1.5, 0, 0, 0, 0, 0, 9.81, 0, 0, 0]
    for ctl in (lqr, pid):
        ctl.via_done = False
        aim = ctl.aim(x0[0:3], np.r_[1.0, 0, 1, 0, 0, 0], 0, None)
        assert abs(aim[1]) > 0.5                          # the obstacle blocks the line: waypoint


def test_cat3_preset_reproduces_category3():
    """With every Category-4 change off, the code reproduces results/journal/category3."""
    ref = Path(__file__).resolve().parents[2] / "results/journal/category3/cases/runs.csv"
    if not ref.exists():
        pytest.skip("Category-3 results not present")
    row = next(r for r in csv.DictReader(open(ref)) if r["case"] == "static" and r["seed"] == "0")
    m = episode_metrics(run_episode(CASES["static"].with_(**CAT3_METHODS), seed=0))
    for k in ("t_capture", "final_err_port", "control_energy", "min_obstacle_dist", "chaser_est_err_mean"):
        assert repr(m[k]) == row[k] or float(row[k]) == m[k], k


def test_flight_runner_sil():
    """[4.4] The flight runner (threads, deadline, wall clock) on the simulated plant: it docks
    on an idle machine; on a loaded one deadlines are missed and the supervisor may give up.
    Either way it must stay safe (no hull overlap, no contact)."""
    from flight.runner import FlightRunner
    from flight.sim_link import SimLink
    cfg = CASES["static"]
    res = FlightRunner(cfg, SimLink(cfg, seed=0, radio=0.01), deadline=0.07, verbose=False).run(12.0)
    tr = res["truth"]
    assert res["outcome"] in ("docked", "give_up", "timeout"), res
    assert tr["min_alpha"] > 1.0 and all(v is None for v in tr["contact"].values()), res
    if res["outcome"] == "docked":
        assert tr["err_port"] < 0.06
    else:                                    # only acceptable when the machine missed deadlines
        assert res["misses"] > 0, res
