"""Safety supervisor for hardware experiments: abort-to-standoff, retry, give-up, blind
hover. [sync_paper 3.7]

The NMPC keeps the plan safe *if its inputs are right*. The supervisor watches the things
the NMPC cannot: stale or lost measurements, a planner that keeps failing, an approach that
has gone wrong close to the target, a target that is not in a dockable state, and the
flight-arena fence. It runs at the NMPC rate on estimates only (never ground truth).

Modes
  DOCK      normal two-phase docking (Phase 0 standoff, Phase 1 cone).
  ABORT     retreat to the abort point, `sup_abort_standoff` above the port along the
            docking axis (Phase-0 objective: no cone; obstacle, collision, floor and fence
            constraints stay active). After `sup_hold_time` s close to that point with no
            trigger active, docking is retried (DOCK, Phase 0).
  GIVE_UP   after `sup_max_aborts` aborts: stay at the abort point (operator lands it).
  BLIND     the chaser's own position is lost for > `sup_blind_after` s: level attitude
            and the hover thrust from the disturbance estimate (no position feedback),
            until position returns (then ABORT). On hardware: also trigger the landing.

Triggers (each logged by name, the first one wins):
  fence      estimated chaser position more than sup_fence_tol outside the geofence (the
             planner keeps the plan inside; this catches tracking overshoot / bad estimates);
  target_out the port is outside the geofence: the dock cannot happen inside the arena, so
             do not try (hold at the fence until the target comes back);
  pos_stale  chaser (target) motion-capture fix older than sup_max_age_c (_t) s;
  planner    a planner fallback (no accepted SCP iterate) for sup_max_fallback steps in a row;
  closing    within sup_near of the port: approach speed along the axis > sup_v_close;
  contact    the hulls are about to touch (centre distance < sup_alpha_abort (r_C + r_T))
             while the chaser is off the docking axis by more than sup_lateral_abort,
             i.e. it would hit the target's side instead of entering the port. (An earlier
             version aborted on "outside the cone within 0.5 m"; that fired far from any
             contact and cost docks in wind without preventing anything, sync_paper 3.7);
  target     target tilt > sup_target_tilt_deg or speed > sup_target_speed (not dockable).
"""
from __future__ import annotations

import numpy as np

from .config import Config

DOCK, ABORT, GIVE_UP, BLIND = 0, 1, 2, 3
MODE_NAMES = {DOCK: "dock", ABORT: "abort", GIVE_UP: "give_up", BLIND: "blind"}


def fence_excess(fence, p) -> float:
    """How far p lies outside the fence (x_min, x_max, y_min, y_max, z_max) [m]; 0 inside."""
    xl, xu, yl, yu, zu = fence
    return float(max(xl - p[0], p[0] - xu, yl - p[1], p[1] - yu, p[2] - zu, 0.0))


class Supervisor:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.mode = DOCK
        self.n_aborts = 0
        self.t_ok = None              # time since when the ABORT exit conditions hold
        self.fb_streak = 0
        self.gave_up = False
        self.events: list[tuple[float, str, str]] = []   # (t, new mode, trigger)

    def _trigger(self, s: dict) -> str | None:
        c = self.cfg
        if c.geofence is not None:
            if fence_excess(c.geofence, s["p_hat"]) > c.sup_fence_tol:
                return "fence"
            if fence_excess(c.geofence, s["port_hat"]) > 0.0:
                return "target_out"
        if s["age_c"] > c.sup_max_age_c or s["age_t"] > c.sup_max_age_t:
            return "pos_stale"
        if self.fb_streak >= c.sup_max_fallback:
            return "planner"
        if s["dist_port"] < c.sup_near:
            if s["closing_speed"] > c.sup_v_close:
                return "closing"
        if s["alpha"] < c.sup_alpha_abort and s["lateral"] > c.sup_lateral_abort:
            return "contact"
        if s["target_tilt_deg"] > c.sup_target_tilt_deg or s["target_speed"] > c.sup_target_speed:
            return "target"
        return None

    def update(self, t: float, s: dict) -> int:
        """s: estimates at this NMPC step (see sim.py). Returns the mode for this step."""
        c = self.cfg
        self.fb_streak = self.fb_streak + 1 if s["last_fallback"] else 0
        if s["age_c"] > c.sup_blind_after:
            if self.mode != BLIND:
                self._go(t, BLIND, "pos_lost")
            return self.mode
        if self.mode == BLIND:                     # position is back: abort (or stay given up)
            self.n_aborts += 1
            self._go(t, GIVE_UP if (self.gave_up or self.n_aborts > c.sup_max_aborts) else ABORT, "pos_lost")
            self.t_ok = None
            return self.mode
        trig = self._trigger(s)
        if self.mode == DOCK:
            if trig is not None:
                self.n_aborts += 1
                self._go(t, GIVE_UP if self.n_aborts > c.sup_max_aborts else ABORT, trig)
                self.t_ok = None
        elif self.mode == ABORT:
            ok = trig in (None, "closing") and s["dist_abort_point"] < c.sup_abort_reached
            if ok:
                self.t_ok = t if self.t_ok is None else self.t_ok
                if t - self.t_ok >= c.sup_hold_time - 1e-9:
                    self._go(t, DOCK, "retry")
            else:
                self.t_ok = None
        return self.mode

    def _go(self, t, mode, why):
        self.gave_up = self.gave_up or mode == GIVE_UP      # final: never retried
        self.mode = mode
        self.events.append((float(t), MODE_NAMES[mode], why))
