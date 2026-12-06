"""Baseline: the ORIGINAL AIM 2026 paper code, run headless with ground-truth logging.

The planner classes are loaded verbatim from the paper commit (git `c99cd11`, branch `master`:
mujoco/SCP_static_final_2.py lines 1-178, mujoco/SCP_linear_final.py lines 1-186); the
physics, estimators and termination logic below are copied from the same scripts with only
the viewer and plots removed. Used for the "baseline" columns of sync_paper.md.

  python tools/baseline_aim2026.py static 0 0.1     # case, seed, wind sigma (old units)
  python tools/baseline_aim2026.py --batch out.jsonl  # the full batch used in sync_paper.md
"""
import json
import subprocess
import sys
import time
import types
from pathlib import Path

import mujoco
import numpy as np

PAPER_COMMIT = "c99cd11"
REPO = Path(__file__).resolve().parents[2]
SCENE = str(REPO / "simulation" / "scene.xml")


def _load_class(path, n_lines):
    code = subprocess.run(["git", "-C", str(REPO), "show", f"{PAPER_COMMIT}:{path}"],
                          check=True, capture_output=True, text=True).stdout
    mod = types.ModuleType(path)
    exec("\n".join(code.splitlines()[:n_lines]), mod.__dict__)
    return mod.DroneNMPC


StaticNMPC = _load_class("mujoco/SCP_static_final_2.py", 178)
LinearNMPC = _load_class("mujoco/SCP_linear_final.py", 186)


def run(case, seed, wind_sigma=0.1, theta_deg=30.0, t_max=20.0):
    np.random.seed(seed)
    model = mujoco.MjModel.from_xml_path(SCENE)
    data = mujoco.MjData(model)
    MASS, G, DT = 0.027, 9.81, 0.1
    if case == "static":
        planner = StaticNMPC(dt=DT, N=25)
        Qe = np.eye(9) * 0.05; Qe[3:6, 3:6] = np.eye(3) * 0.2; Qe[6:9, 6:9] = np.eye(3) * 0.5
        v_base = np.zeros(3)
    else:
        planner = LinearNMPC(dt=DT, N=15)
        Qe = np.eye(9) * 0.05; Qe[3:6, 3:6] = np.eye(3) * 0.1; Qe[6:9, 6:9] = np.eye(3) * 0.005
        v_base = np.array([0.15, 0.10, 0.0])
    planner.THETA = np.radians(theta_deg)

    P_tar = np.eye(6) * 0.1; Q_tar = np.eye(6) * 0.01; Q_tar[3:6, 3:6] = np.eye(3) * 0.1; R_tar = np.eye(3) * 0.01
    F_tar = np.eye(6); F_tar[0:3, 3:6] = np.eye(3) * DT
    P = np.eye(9) * 0.1; R = np.eye(3) * 0.05
    A = np.eye(9); A[0:3, 3:6] = DT * np.eye(3); A[0:3, 6:9] = 0.5 * DT**2 * np.eye(3); A[3:6, 6:9] = DT * np.eye(3)
    B = np.zeros((9, 3)); B[0:3] = 0.5 * DT**2 * np.eye(3); B[3:6] = DT * np.eye(3)
    H6 = np.zeros((3, 6)); H6[:, :3] = np.eye(3); H9 = np.zeros((3, 9)); H9[:, :3] = np.eye(3)

    p_T = np.array([1.0, 0.0, 1.0]); v_T = np.zeros(3)
    xt = np.zeros(6); xt[:3] = p_T
    if case == "linear":
        xt[3:6] = v_base
    xh = np.zeros(9); xh[:3] = [-2.5, 0, 1.5]
    data.qpos[0:3] = xh[:3]; mujoco.mj_forward(model, data)
    u_acc = np.zeros(3); last = -DT; tr, tp, ta = 0.0, 0.0, G; phase = 0; aT = G
    wind = np.zeros(3); timer = 0.0
    log = dict(t=[], p=[], v=[], pT=[], vT=[], ph=[], u=[], solve=[])
    result = dict(case=case, seed=seed, sigma=wind_sigma, theta=theta_deg, success=False, t_dock=None)
    while data.time < t_max:
        wind += np.random.normal(0, wind_sigma, 3) * model.opt.timestep
        wind = np.clip(wind, -2.5, 2.5)
        if case == "static":
            v_T = v_T * 0.995 + wind * model.opt.timestep
        else:
            v_T = v_base + wind * 0.5
        p_T = p_T + v_T * model.opt.timestep
        data.mocap_pos[0] = p_T
        data.qfrc_applied[0:3] = MASS * wind
        pos = data.qpos[0:3].copy(); q = data.qpos[3:7]; om = data.qvel[3:6]
        w_, x_, y_, z_ = q
        roll = np.arctan2(2 * (w_ * x_ + y_ * z_), 1 - 2 * (x_**2 + y_**2))
        pitch = np.arcsin(np.clip(2 * (w_ * y_ - z_ * x_), -1, 1))
        yaw = np.arctan2(2 * (w_ * z_ + x_ * y_), 1 - 2 * (y_**2 + z_**2))
        if data.time - last >= DT:
            z = p_T + np.random.normal(0, 0.01, 3)
            xt, P_tar = F_tar @ xt, F_tar @ P_tar @ F_tar.T + Q_tar
            S = H6 @ P_tar @ H6.T + R_tar; K = P_tar @ H6.T @ np.linalg.inv(S); xt = xt + K @ (z - H6 @ xt); P_tar = (np.eye(6) - K @ H6) @ P_tar
            z = pos + np.random.normal(0, 0.01, 3)
            xh, P = A @ xh + B @ u_acc, A @ P @ A.T + Qe
            S = H9 @ P @ H9.T + R; K = P @ H9.T @ np.linalg.inv(S); xh = xh + K @ (z - H9 @ xh); P = (np.eye(9) - K @ H9) @ P
            s12 = np.r_[xh[:6], roll, pitch, aT, xh[6:9]]
            if phase == 0 and np.linalg.norm(xh[:2] - xt[:2]) < 0.15:
                phase = 1
            t0 = time.perf_counter()
            if case == "static":
                u, *_ = planner.solve(s12, xt[:3], phase, is_first_step=last < 0)
            else:
                u, *_ = planner.solve(s12, xt, phase, is_first_step=last < 0)
            log["solve"].append(time.perf_counter() - t0)
            tr, tp, ta = u
            u_acc = np.array([ta * np.sin(tp), -ta * np.sin(tr) * np.cos(tp), ta * np.cos(tr) * np.cos(tp) - G])
            aT = ta; last = data.time
            for k, val in zip(["t", "p", "v", "pT", "vT", "ph", "u"], [data.time, pos, data.qvel[0:3].copy(), p_T.copy(), v_T.copy(), phase, u.copy()]):
                log[k].append(val)
            d3 = np.linalg.norm(xh[:3] - xt[:3]); vn = np.linalg.norm(xh[3:6])
            if phase == 1 and d3 < 0.21 and vn < 0.15:
                timer += DT
                if timer >= 0.5:
                    result.update(success=True, t_dock=data.time); break
            else:
                timer = 0.0
        ur = 200 * (tr - roll) + 50 * (-om[0]); up = 200 * (tp - pitch) + 50 * (-om[1]); uy = 100 * (-yaw) + 25 * (-om[2])
        data.ctrl[0] = np.clip(MASS * ta, 0, 0.35); data.ctrl[1] = -ur; data.ctrl[2] = -up; data.ctrl[3] = -uy
        mujoco.mj_step(model, data)
    L = {k: np.array(v) for k, v in log.items()}
    rel = L["p"] - L["pT"]; d = np.linalg.norm(rel, axis=1)
    ph1 = L["ph"] == 1
    ang = np.degrees(np.arccos(np.clip(rel[:, 2] / np.maximum(d, 1e-9), -1, 1)))
    result.update(
        final_dist_to_target_centre=float(d[-1]),
        min_dist_to_target_centre=float(d.min()),
        final_rel_speed=float(np.linalg.norm(L["v"][-1] - L["vT"][-1])),
        min_obstacle_clearance=float(np.min(np.linalg.norm(L["p"] - np.array([-1, 0, 1.25]), axis=1))),
        peak_cone_angle_phase1=float(ang[ph1].max()) if ph1.any() else None,
        peak_cone_violation_phase1=float(max(0.0, ang[ph1].max() - theta_deg)) if ph1.any() else None,
        thrust_cmd_max=float(L["u"][:, 2].max()),
        solve_ms_mean=float(1e3 * L["solve"].mean()), solve_ms_max=float(1e3 * L["solve"].max()),
        n_steps=int(len(L["t"])),
    )
    return result


def _batch_job(args):
    return run(*args)


if __name__ == "__main__":
    if sys.argv[1] == "--batch":
        from multiprocessing import Pool
        jobs = [(c, s, 0.1) for s in range(10) for c in ("static", "linear")]
        jobs += [("static", s, sg) for sg in (0.5, 1.0) for s in range(5)]
        with Pool(10) as pool, open(sys.argv[2], "w") as fh:
            for r in pool.imap(_batch_job, jobs):
                fh.write(json.dumps(r) + "\n")
    else:
        case, seed = sys.argv[1], int(sys.argv[2])
        sigma = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
        print(json.dumps(run(case, seed, sigma)))
