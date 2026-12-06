"""Live MuJoCo viewer overlays: executed path (red), SCP plan (green), target path (yellow),
docking cone at its apex (cyan; tilts with the target in Category 3)."""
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
    if log.get("port"):            # body-fixed port and axis of the target [sync_paper 3.3]
        n_app = np.asarray(log["nT"][-1])
        apex = np.asarray(log["port"][-1]) + n_app * cfg.d_apex
    else:
        apex = target.p - n_app * cfg.d_port + n_app * cfg.d_apex
    R = docking_frame(n_app)
    th = cfg.cone_half_angle
    for a in np.linspace(0, 2 * np.pi, 10, endpoint=False):
        d = R @ np.array([np.sin(th) * np.cos(a), np.sin(th) * np.sin(a), np.cos(th)])
        _line(viewer, apex, apex + 1.0 * d, (0, 1, 1, 0.4), 2)


class VideoRecorder:
    """Offscreen stand-in for the live viewer: run_episode(viewer=rec, draw=rec.draw(draw_overlays))
    renders the same scene and overlays to an MP4 via ffmpeg (no display needed).

    camera: "follow" keeps chaser and target in frame; "wide" is a fixed view of the arena.
    speed: playback speed (0.5 = half-speed slow motion)."""

    def __init__(self, model, data, path, fps=30, speed=1.0, width=1280, height=720, camera="follow"):
        import subprocess
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, height)
        self.model, self.data, self.path = model, data, str(path)
        self.renderer = mujoco.Renderer(model, height, width)
        self.user_scn = mujoco.MjvScene(model, maxgeom=2000)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.azimuth, self.cam.elevation = 125.0, -18.0
        self.mode = camera
        self.dt_frame, self.t_next = speed / fps, 0.0
        self.chaser = model.body("cf2").id
        names = [model.body(i).name for i in range(model.nbody)]
        self.target = model.body(next(n for n in names if n.startswith("target"))).id
        self._look = None
        self.n_frames = 0
        self.proc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
             "-r", str(fps), "-i", "-", "-vf", "tpad=stop_mode=clone:stop_duration=1.5", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", self.path],
            stdin=subprocess.PIPE)

    # --- the parts of the viewer interface run_episode uses
    def is_running(self):
        return True

    def lock(self):
        import contextlib
        return contextlib.nullcontext()

    def due(self):
        return self.data.time + 1e-9 >= self.t_next

    def draw(self, fn):
        """Wrap an overlay function so it only runs on frames that are recorded."""
        return lambda viewer, *a: fn(viewer, *a) if self.due() else None

    def sync(self):
        if not self.due():
            return
        self.t_next += self.dt_frame
        pc, pt = self.data.xpos[self.chaser], self.data.xpos[self.target]
        if self.mode == "wide":
            self.cam.lookat[:] = (-0.3, 0.0, 1.0)
            self.cam.distance = 5.0
        else:
            look = 0.5 * (pc + pt)
            self._look = look if self._look is None else 0.9 * self._look + 0.1 * look   # smooth
            self.cam.lookat[:] = self._look
            self.cam.distance = float(np.clip(1.6 * np.linalg.norm(pc - pt) + 0.8, 1.0, 5.0))
        self.renderer.update_scene(self.data, self.cam)
        scn = self.renderer.scene
        for i in range(self.user_scn.ngeom):               # overlays (paths, plan, cone)
            if scn.ngeom >= scn.maxgeom:
                break
            g = self.user_scn.geoms[i]
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], g.type, g.size, g.pos, g.mat.flatten(), g.rgba)
            scn.ngeom += 1
        self.proc.stdin.write(self.renderer.render().tobytes())
        self.n_frames += 1

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()
        self.renderer.close()
