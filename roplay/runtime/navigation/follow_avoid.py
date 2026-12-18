"""Follow-me's local step round something on the line to the person (nav-follow2, 12-17 run c: a 0.3 m box 0.4 m ahead
of the bumper, a bit off-centre, the person 2 m out behind it walking off -- the direct follower crawled at the
taper's 0.04 m/s / held for 10 s and lost them; the user: "it started going to the left, which was correct, but took a
bit, then it stopped". A person steps round at once.)

`detour(points, bearing)`: the heading (base frame, rad) nearest the person's bearing whose straight strip -- the
footprint turned to that heading, the watch's side margin -- is free for DETOUR_CLEAR m (past a box, room to come back
in), searched ±MAX_OFF in STEP; None: no such heading (a wall, a doorway: the planner's follow takes over).
`line_clear(points, bearing, need)`: the straight strip to the person is free for `need` m again (back to direct).
Pure: real_nav._follow_smart runs it on the turn guard's obstacle points (LiDAR + the floor watch's low ones).
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

DETOUR_CLEAR = 0.9  # m of free strip along the detour heading (a 0.3 m box passed with the footprint's 0.4 m front)
DETOUR_SIDE = 0.12  # m each side of the footprint on the detour (the watch keeps 0.05: a step round gives it room)
MAX_OFF = math.radians(75)  # rad either side of the person's bearing
STEP = math.radians(5)
LINE_NEED_MAX = 1.2  # m of free strip toward the person that ends the detour (or the gap to the stand-off, if less)
TURN_FIRST = 0.35  # rad: further off the detour heading than this, turn on the spot before driving


def _free(points: np.ndarray, heading: float, side: float = DETOUR_SIDE) -> float:
    """Free strip length along `heading` (base frame) for the footprint turned to it (inf: nothing in the way)."""
    from roplay.runtime.navigation.watch import strip_distance

    if points is None or not len(points):
        return math.inf
    c, s = math.cos(heading), math.sin(heading)
    p = np.asarray(points, float)[:, :2]
    q = np.c_[c * p[:, 0] + s * p[:, 1], -s * p[:, 0] + c * p[:, 1]]
    d = strip_distance(q, (1.0, 0.0), side_margin=side)
    return math.inf if d is None else d


def detour(points: Optional[np.ndarray], bearing: float, clear: float = DETOUR_CLEAR) -> Optional[float]:
    offs = sorted(np.arange(-MAX_OFF, MAX_OFF + 1e-9, STEP), key=lambda o: (abs(o), o))
    for o in offs:
        h = bearing + float(o)
        if _free(points, h) >= clear:
            return h
    return None


def line_clear(points: Optional[np.ndarray], bearing: float, need: float) -> bool:
    return _free(points, bearing) >= min(max(need, 0.0), LINE_NEED_MAX)


__all__ = ["DETOUR_CLEAR", "detour", "line_clear"]
