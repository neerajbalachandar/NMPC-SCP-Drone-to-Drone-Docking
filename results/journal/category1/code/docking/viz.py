"""Live MuJoCo viewer overlays: executed path (red), SCP plan (green), target path (yellow),
docking cone at its apex (cyan)."""
from __future__ import annotations

import mujoco
import numpy as np

from .config import docking_frame


def _line(viewer, a, b, rgba, width):
    scn = viewer.user_scn
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), np.zeros(9),
                        np.asarray(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, float(width),
                         np.asarray(a, np.float64), np.asarray(b, np.float64))
    scn.ngeom += 1


def _polyline(viewer, pts, rgba, width):
    for a, b in zip(pts[:-1], pts[1:]):
        _line(viewer, a, b, rgba, width)


def draw_overlays(viewer, log, planner, target, cfg, history=200):
    viewer.user_scn.ngeom = 0
    if log["p"]:
        _polyline(viewer, log["p"][-history:], (1, 0, 0, 1), 2)
        _polyline(viewer, log["pT"][-history:], (1, 1, 0, 1), 3)
    if planner.X_ref is not None:
        _polyline(viewer, planner.X_ref[:, 0:3], (0, 1, 0, 1), 4)
    n_app = cfg.arr("n_app") / np.linalg.norm(cfg.arr("n_app"))
    apex = target.p - n_app * cfg.d_port + n_app * cfg.d_apex
    R = docking_frame(n_app)
    th = cfg.cone_half_angle
    for a in np.linspace(0, 2 * np.pi, 10, endpoint=False):
        d = R @ np.array([np.sin(th) * np.cos(a), np.sin(th) * np.sin(a), np.cos(th)])
        _line(viewer, apex, apex + 1.0 * d, (0, 1, 1, 0.4), 2)
