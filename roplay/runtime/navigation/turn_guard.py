"""The turn guard for every velocity follower: does the footprint's swept area over the next moment of this twist
(an on-the-spot turn or an arc) reach an obstacle point? (nav-follow2, 12-17: the twin's follow with a box on the way
-- the watch stopped the base at the box, then `_follow_smart`, which had no turn guard, turned on the spot into it:
5-7 contacts per 10 seeds.)

The forward watch judges the straight strip ahead; this judges the turn. The base's pose is rolled out over
SWEEP_S (unicycle, v and w held), each obstacle point put into the base frame at SWEEP_N instants and tested against
the footprint grown by SWEEP_MARGIN. A point inside the bare footprint now is the robot's own (a cable, an arm
return) or already touching: left out, as `LidarGuard.turn_blocked` does. Hits need MIN_HITS points (a LiDAR speck
doesn't stop a turn). The follower's answer to a hit: no turn (w = 0) -- a turn on the spot then holds; the forward
watch still judges the straight part.
"""

from __future__ import annotations

import math
import os
from typing import Optional

import numpy as np

SWEEP_S = 0.8  # s of the twist rolled out: the turn's own stop (0.5 rad/s braked at ~2 rad/s^2: ~0.1 s) + a frame's age
#               + the next ticks' (the guard runs every tick; this is how far ahead it must see to stop in time)
SWEEP_MIN_ANGLE = math.radians(12)  # rad: at least this much of the turn is checked (a slow turn's corner still moves)
SWEEP_N = 8  # instants over the roll-out
SWEEP_MARGIN = 0.05  # m around the footprint (the watch's side margin)
MIN_HITS = 3  # obstacle points in the swept area to call it blocked
GUARD_ENV = "ROPLAY_NAV_TURN_GUARD"  # =0: no swept-turn guard (the before, for A/B in the twin: smooth_twin)


def enabled(env=None) -> bool:
    return (os.environ if env is None else env).get(GUARD_ENV, "1") != "0"


def sweep_hits(points_xy: Optional[np.ndarray], v: float, w: float, footprint=None, margin: float = SWEEP_MARGIN,
               horizon: float = SWEEP_S) -> int:
    """How many obstacle points (base frame x, y) the footprint (front, back, side from base_link; default
    watch.FOOTPRINT) grown by `margin` meets over the roll-out of (v, w), not counting points inside it now."""
    if points_xy is None or not len(points_xy) or abs(w) < 1e-6:
        return 0
    if footprint is None:
        from roplay.runtime.navigation.watch import FOOTPRINT as footprint
    f, b, sd = footprint
    p = np.asarray(points_xy, float)[:, :2]
    reach = math.hypot(max(f, b) + margin, sd + margin) + abs(v) * horizon
    p = p[np.hypot(p[:, 0], p[:, 1]) < reach + 0.05]
    now_in = (p[:, 0] < f) & (p[:, 0] > -b) & (np.abs(p[:, 1]) < sd)
    p = p[~now_in]
    if not len(p):
        return 0
    T = max(horizon, SWEEP_MIN_ANGLE / abs(w))
    hit = np.zeros(len(p), bool)
    for k in range(1, SWEEP_N + 1):
        t = T * k / SWEEP_N
        th = w * t
        x, y = ((v / w) * math.sin(th), (v / w) * (1 - math.cos(th))) if abs(v) > 1e-6 else (0.0, 0.0)
        c, s = math.cos(th), math.sin(th)
        dx, dy = p[:, 0] - x, p[:, 1] - y
        bx, by = c * dx + s * dy, -s * dx + c * dy
        hit |= (bx < f + margin) & (bx > -b - margin) & (np.abs(by) < sd + margin)
    return int(np.count_nonzero(hit))


def turn_blocked(points_xy: Optional[np.ndarray], v: float, w: float, **kw) -> bool:
    return sweep_hits(points_xy, v, w, **kw) >= MIN_HITS


__all__ = ["MIN_HITS", "SWEEP_S", "enabled", "sweep_hits", "turn_blocked"]
