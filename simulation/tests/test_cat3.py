"""Category-3 components: CF2.1 actuation and firmware PID, downwash, sensing, supervisor,
target-attitude port, and the Category-2 preset. Run: python -m pytest tests"""
import csv
from pathlib import Path

import numpy as np
import pytest

from docking import CASES, STATIC, episode_metrics, run_episode
from docking import crazyflie as cf
from docking import dynamics as dyn
from docking.config import CAT2_METHODS
from docking.environment import downwash_wrench
from docking.planner import ScpNmpc
from docking.safety import ABORT, BLIND, DOCK, GIVE_UP, Supervisor
from docking.sensing import BurstDropout, DelayLine

CFG = STATIC.with_(u_max=12.96)
MASS = 0.027


def test_allocation_and_capping():
    assert np.allclose(cf.ALLOC @ cf.ALLOC_INV, np.eye(4))
    T, tau = MASS * 9.81, np.array([1e-3, -5e-4, 2e-4])
    f = cf.mix_wrench(T, tau)
    assert np.allclose(cf.ALLOC @ f, np.r_[T, tau])                # unsaturated: exact
    f = cf.mix_wrench(0.46, np.array([4e-3, 0, 0]))                # saturates at the top
    assert f.max() == pytest.approx(cf.THRUST_MAX)
    w = cf.ALLOC @ f
    assert w[1] == pytest.approx(4e-3) and w[0] < 0.46             # torque kept, thrust cut


def test_firmware_pid_torque_signs():
    """A positive roll/pitch error must produce a positive torque about +x/+y (our frame)."""
    for axis, (r, p) in ((1, (0.1, 0.0)), (2, (0.0, 0.1))):
        pid = cf.CfPid(0.002)
        f = pid.step(r, p, 9.81, (0.0, 0.0, 0.0), np.zeros(3), MASS)
        w = cf.ALLOC @ f
        assert w[axis] > 0 and abs(w[3 - axis]) < 1e-9
        assert w[0] == pytest.approx(MASS * 9.81, rel=1e-6)


def test_cflib_setpoint():
    sp = cf.cflib_setpoint(np.array([0.1, -0.05, 9.81]), MASS)
    assert sp["roll"] == pytest.approx(np.degrees(0.1)) and sp["yawrate"] == 0.0
    assert sp["thrust"] == int(MASS * 9.81 / 4 / cf.THRUST_MAX * 65535)


def test_downwash_calibration_and_geometry():
    """[3.4] 9 g at 0.3 m below a 0.33 N chaser (Neural-Swarm), nothing beside or above it."""
    c = CFG.with_(downwash_chaser_scale=1.0)
    I = np.eye(3)
    F, tau = downwash_wrench(c, np.array([0, 0, 1.3]), I, 0.33, np.array([0, 0, 1.0]), I, cf.MOTOR_XY)
    assert -F[2] == pytest.approx(0.088, rel=0.03) and np.allclose(F[0:2], 0) and np.allclose(tau, 0, atol=1e-12)
    F, _ = downwash_wrench(c, np.array([0.5, 0, 1.3]), I, 0.33, np.array([0, 0, 1.0]), I, cf.MOTOR_XY)
    assert np.linalg.norm(F) < 1e-6
    F, _ = downwash_wrench(c, np.array([0, 0, 0.7]), I, 0.33, np.array([0, 0, 1.0]), I, cf.MOTOR_XY)
    assert np.linalg.norm(F) == 0.0
    F, tau = downwash_wrench(c, np.array([0.03, 0, 1.25]), I, 0.33, np.array([0, 0, 1.0]), I, cf.MOTOR_XY)
    assert tau[1] > 0          # wake on the +x rotors pushes them down: nose-down = +y torque
    F2, _ = downwash_wrench(CFG, np.array([0, 0, 1.3]), I, 0.33, np.array([0, 0, 1.0]), I, cf.MOTOR_XY)
    assert F2[2] == pytest.approx(CFG.downwash_chaser_scale * -0.088, rel=0.03)


def test_delay_line_and_dropouts():
    d = DelayLine(2)
    assert [d.push(i) for i in range(5)] == [0, 0, 0, 1, 2]
    bd = BurstDropout(0.1, 5.0, np.random.default_rng(0))
    lost = np.array([bd.frame_lost() for _ in range(200_000)])
    assert lost.mean() == pytest.approx(0.1, abs=0.01)
    starts = np.flatnonzero(np.diff(lost.astype(int)) == 1)
    assert lost.sum() / len(starts) == pytest.approx(5.0, rel=0.1)
    assert not any(BurstDropout(0.0, 5.0, np.random.default_rng(0)).frame_lost() for _ in range(1000))


def _state(**kw):
    s = dict(p_hat=np.zeros(3), port_hat=np.array([1.0, 0, 1.2]), age_c=0.0, age_t=0.0, last_fallback=False, dist_port=1.0, lateral=0.0,
             alpha=3.0, closing_speed=0.0, phase=0, target_tilt_deg=0.0, target_speed=0.0,
             dist_abort_point=0.05)
    s.update(kw)
    return s


def test_supervisor_abort_retry_giveup():
    c = CFG.with_(sup_max_aborts=1)
    sup = Supervisor(c)
    assert sup.update(0.0, _state()) == DOCK
    assert sup.update(0.05, _state(p_hat=np.array([0, 2.55, 1]))) == DOCK        # within tolerance
    assert sup.update(0.1, _state(p_hat=np.array([0, 3.0, 1]))) == ABORT          # fence
    assert sup.update(0.2, _state()) == ABORT
    assert sup.update(0.2 + c.sup_hold_time, _state()) == DOCK                   # retry
    assert sup.update(1.5, _state(alpha=0.9, lateral=0.2)) == GIVE_UP            # contact, 2nd abort
    assert [e[2] for e in sup.events] == ["fence", "retry", "contact"]
    assert sup.update(2.0, _state(age_c=1.0)) == BLIND                           # position lost
    assert sup.update(2.1, _state()) == GIVE_UP                                  # give-up is final
    assert sup.update(9.0, _state()) == GIVE_UP
    sup = Supervisor(c)
    assert sup.update(0.0, _state(alpha=0.9, lateral=0.02)) == DOCK              # aligned: docking
    for k in range(c.sup_max_fallback - 1):
        assert sup.update(0.1 * k, _state(last_fallback=True)) == DOCK
    assert sup.update(1.0, _state(last_fallback=True)) == ABORT
    sup = Supervisor(c)
    assert sup.update(0.0, _state(port_hat=np.array([0, -2.6, 1.2]))) == ABORT       # target out
    assert sup.events[-1][2] == "target_out"


def test_port_and_cone_follow_target_attitude():
    pl = ScpNmpc(CFG)
    R = dyn.R_from_euler_zyx(0.2, -0.1, 0.4)
    pl.set_target_attitude(R)
    pT = np.array([1.0, 0.0, 1.0])
    assert np.allclose(pl.port_from_target(pT), pT + R[:, 2] * CFG.d_port)
    assert np.allclose(pl.n_cur, -R[:, 2])
    pl.set_target_attitude(None)
    assert np.allclose(pl.port_from_target(pT), pT + np.array([0, 0, CFG.d_port]))
    assert pl.prob.is_dpp()
    u, info = pl.solve(np.r_[-1.0, 0, 1.5, 0, 0, 0, 0, 0, 9.81, 0, 0, 0], np.r_[pT, 0, 0, 0], 0, R)
    assert info.accepted > 0 and np.all(np.abs(u[0:2]) <= CFG.max_tilt + 1e-6)


def test_cat2_preset_reproduces_category2():
    """With every Category-3 element off, the code reproduces results/journal/category2."""
    ref = Path(__file__).resolve().parents[2] / "results/journal/category2/cases/runs.csv"
    if not ref.exists():
        pytest.skip("Category-2 results not present")
    row = next(r for r in csv.DictReader(open(ref)) if r["case"] == "static" and r["seed"] == "0")
    m = episode_metrics(run_episode(CASES["static"].with_(**CAT2_METHODS), seed=0))
    for k in ("t_capture", "final_err_port", "control_energy", "min_obstacle_dist", "chaser_est_err_mean"):
        assert repr(m[k]) == row[k] or float(row[k]) == m[k], k
