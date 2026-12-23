"""Our planner's own last check, along the motion it commands (sim2-ownnav2, 12-22), behind ROPLAY_NAV_OWN=1.

sim2-ownnav's go_to lost 0/15 in the bench partly because the checks round it disagreed with it: the MPPI drives arcs
and turns near furniture (its map keeps 4.5 cm), while the loop's checks look along a straight strip (the watch, its
band sized for the robot's top speed, not the crawl commanded), hold anything within 0.15 m straight ahead (the plain
mode's hold gap) and refuse any turn faster than 0.1 rad/s with anything inside the 0.56 m turning circle (the turn
guard). Held at a door jamb the arc would have missed, the leg ended "held by our watch" (10 s); turned toward a lead-in
beside a table, the turn was zeroed and the MPPI waited on it.

Here one check replaces those three for our planner only (the loop asks `step.own_checks`; every other path unchanged):
- `swept_hit`: the footprint (+ SWEEP_MARGIN; the arms' width above the chassis) swept along the commanded (v, w) for
  the time it takes to stop from it (the command latency, the braking, CONFIRM sweeps), against the raw LiDAR points of
  the watch's band and the floor watch's low points (`points`). MIN_HITS inside at any step = a hit; points
  already inside the padded footprint at the start don't count (as watch.travel_to_contact);
- `limit`: the command kept if its sweep is clear, else the first clear of: half the speed, the turn alone, the drive
  alone, standing still;
- the loop's own forward watch stays (the last line, its MIN_POINTS / CONFIRM filter), but looks along the commanded
  arc (goto2.arc_fn) with a stop band for the speed commanded (`Hooks`): it then fires on what this check hasn't seen
  yet (a new thing), not on what the planner already drives round.
Safety (unchanged): the gate, stop word, dead-man, TwistLink watchdog, rear watch, seen-floor turn rule, overspeed.
"""

from __future__ import annotations

import logging
import math
from typing import Optional, Tuple

import numpy as np

from roplay.runtime.navigation.watch import CMD_LATENCY, CONFIRM, DECEL, FOOTPRINT, STOP_MARGIN

log = logging.getLogger("roplay.nav")

SWEEP_MARGIN = 0.03  # m round the footprint (the LiDAR's 2 cm sigma + 1 cm; the planner keeps 4.5 cm: this fires inside it)
MIN_HITS = 4  # points inside the swept footprint that hold (the watch's MIN_POINTS 8 let a corner meet a thin edge -- a
#               table leg, a glass panel's frame -- that gives the LiDAR fewer points: bench corner contacts at crawl)
MEM_MARGIN = 0.02  # m for the map's cells: a cell centre inside the footprint + 2 cm (the planner keeps 4.5 cm to cell centres;
#                    at 4.5 cm here the check held most moves the planner chose: bench 6/63 vs 34/97 without it)
MEM_R = 1.2  # m: the map's cells this near base_link are checked
ARM_SIDE = 0.344  # m: the carry pose's elbows (own_planner.ARM_SIDE): the swept width (the band is the whole body's)
ALPHA = 2.0  # rad/s^2: the turn's braking (own_planner.ALPHA, GUESS)
SWEEP_PERIOD = 0.1  # s per LiDAR sweep (the watch's CONFIRM sweeps)
STEP_M = 0.02  # m of travel between the swept poses
STEP_RAD = math.radians(2.0)  # rad of turn between them


def stop_time(v: float, w: float) -> float:
    """s from now until a command (v, w) is stopped: latency + CONFIRM sweeps + the braking of the slower axis."""
    return CMD_LATENCY + CONFIRM * SWEEP_PERIOD + max(abs(v) / DECEL, abs(w) / ALPHA)


BAND = (0.05, 1.80)  # m over the floor: the points checked (the whole body's: our planner's leg runs in the plain mode)
RANGE = 3.0  # m


def points(guard, self_mask=None) -> np.ndarray:
    """The raw obstacle points for the check (base frame xy): both LiDARs' newest sweeps in BAND within RANGE, the
    robot's own body dropped (`self_mask(p3) -> bool`, own_selfmask.SelfMask.inside: the realistic LiDAR's hits on the
    carried arms reach |y| 0.38, past perception.lidar.SELF_BOX's 0.34 -- guard.turn_points kept them, and a check
    marking "what held it" marked the robot's own arms into the planner's map), the tether box if it is on, and the
    floor watch's low points (the head depth: what the LiDARs miss)."""
    from roplay.perception.lidar import SELF_BOX, scan_to_base
    from roplay.runtime.navigation.watch import drop_tether

    w = guard.watch
    pts = [scan_to_base(sc, w.profile) for sc in (guard.scans() or []) if len(sc.points)]
    out = []
    if pts:
        p = np.vstack(pts)
        if w.tether:
            p = drop_tether(p, w.base_z)
        z = p[:, 2] + w.base_z
        keep = (z > BAND[0]) & (z < BAND[1]) & (np.hypot(p[:, 0], p[:, 1]) < RANGE)
        p, z = p[keep], z[keep]
        if self_mask is not None:
            own = self_mask(np.c_[p[:, :2], z])
        else:
            own = (np.abs(p[:, 0]) < SELF_BOX[0]) & (np.abs(p[:, 1]) < SELF_BOX[1])
        out.append(p[~own, :2])
    fl = getattr(guard, "floor", None)
    if fl is not None:
        try:
            f2 = fl.obstacles((1.0, 0.0), 0.0)
        except (RuntimeError, ValueError, OSError) as e:  # (no head frame now: the LiDARs alone)
            log.debug("own_watch: no floor points (%s)", e)
            f2 = None
        if f2 is not None and len(f2):
            out.append(np.asarray(f2, float).reshape(-1, 2)[:, :2])
    return np.vstack(out) if out else np.zeros((0, 2))


def swept_hit(pts: np.ndarray, v: float, w: float, margin: float = SWEEP_MARGIN,
              hits: Optional[list] = None, min_hits: int = MIN_HITS) -> Optional[float]:
    """m (or rad, a turn on the spot) along the command (v, w) at which MIN_HITS of `pts` (base frame xy) are inside
    the padded footprint; None: the sweep to a standstill is clear. `hits`: a list the points inside are put in."""
    p = np.asarray(pts, float).reshape(-1, 2)
    if len(p) < min_hits or (abs(v) < 1e-4 and abs(w) < 1e-4):
        return None
    f, b, sd = FOOTPRINT[0] + margin, FOOTPRINT[1] + margin, max(FOOTPRINT[2], ARM_SIDE) + margin
    start_in = (p[:, 0] < f) & (p[:, 0] > -b) & (np.abs(p[:, 1]) < sd)
    p = p[~start_in]
    reach = math.hypot(max(f, b), sd)
    T = stop_time(v, w)
    dist = abs(v) * T * 0.5 + abs(v) * (CMD_LATENCY + CONFIRM * SWEEP_PERIOD) * 0.5  # (braking: half the cruise)
    ang = abs(w) * T * 0.5 + abs(w) * (CMD_LATENCY + CONFIRM * SWEEP_PERIOD) * 0.5
    p = p[np.hypot(p[:, 0], p[:, 1]) < reach + dist + STOP_MARGIN]
    if len(p) < min_hits:
        return None
    n = max(1, int(math.ceil(max(dist / STEP_M, ang / STEP_RAD))))
    for k in range(1, n + 1):
        s = k / n
        th = math.copysign(ang * s, w) if abs(w) > 1e-6 else 0.0
        d = math.copysign(dist * s, v)
        if abs(w) > 1e-6 and abs(v) > 1e-6:  # (on the arc of curvature w / v)
            kap = w / v
            x, y = math.sin(kap * d) / kap, (1.0 - math.cos(kap * d)) / kap
            th = kap * d
        else:
            x, y = d, 0.0
        c, sn = math.cos(th), math.sin(th)
        qx = c * (p[:, 0] - x) + sn * (p[:, 1] - y)
        qy = -sn * (p[:, 0] - x) + c * (p[:, 1] - y)
        inside = (qx < f) & (qx > -b) & (np.abs(qy) < sd)
        if int(np.sum(inside)) >= min_hits:
            if hits is not None:
                hits.append(p[inside])
            return abs(d) if abs(v) > 1e-6 else abs(th)
    return None


def _clear(pts: np.ndarray, mem: Optional[np.ndarray], v: float, w: float, hits: Optional[list] = None) -> bool:
    if swept_hit(pts, v, w, hits=hits) is not None:
        return False
    return mem is None or swept_hit(mem, v, w, margin=MEM_MARGIN, hits=hits, min_hits=1) is None


def limit(pts: np.ndarray, v: float, w: float, hits: Optional[list] = None, mem: Optional[np.ndarray] = None
          ) -> Tuple[float, float, Optional[str]]:
    """(v, w, why held) -- the command if its sweep to a standstill is clear, else the first clear of half the speed,
    the turn alone, the drive alone, none (`why` then says what was dropped; `hits` gets the points the full command
    met). `mem`: the 3-D map's occupied cells near the base (base frame xy; one is enough, MEM_MARGIN): what the
    LiDARs can't see now -- the corners beside their mounts, a low box under the head's view -- but saw before."""
    if _clear(pts, mem, v, w, hits):
        return v, w, None
    for v2, w2, why in ((v * 0.5, w, "slowed"), (0.0, w, "turn only"), (v, 0.0, "drive only")):
        if (abs(v2) > 1e-4 or abs(w2) > 1e-4) and _clear(pts, mem, v2, w2):
            return v2, w2, why
    return 0.0, 0.0, "swept footprint hits"


class Hooks:
    """The loop's forward watch, for our planner's leg: along the commanded arc, its band for the speed commanded.
    install() / restore() round the leg (the watch's own defaults back after)."""

    def __init__(self, watch):
        self.watch = watch
        self.v = 0.0
        self.w = 0.0
        self._old = None

    def set(self, v: float, w: float) -> None:
        self.v, self.w = v, w

    def curvature(self) -> float:
        return self.w / self.v if self.v > 0.02 else 0.0

    def band(self, speed: float) -> float:
        """The watch's stop band for what we command (not the robot's top speed): stopping_distance + the latency."""
        from roplay.runtime.navigation.watch import stopping_distance

        v = max(0.0, self.v)
        return stopping_distance(v) + v * CMD_LATENCY

    def install(self) -> None:
        from roplay.runtime.navigation import goto2

        w = self.watch
        self._old = (w.distance_fn, w.stop_band)
        w.distance_fn = goto2.arc_fn(self.curvature)
        w.stop_band = self.band

    def restore(self) -> None:
        if self._old is not None:
            self.watch.distance_fn, self.watch.stop_band = self._old
            self._old = None


__all__ = ["Hooks", "limit", "points", "stop_time", "swept_hit"]
