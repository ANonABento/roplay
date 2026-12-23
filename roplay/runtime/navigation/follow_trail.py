"""Follow the person's own trail, not the straight line to them (nav-fix1, 12-22; ROPLAY_FOLLOW_TRAIL=1, off by default).

Why (nav sim bench, follow_to_table, sim2-realism 12-22): straight at the person, the follower cuts every corner the
person walked round. Through a 0.80-0.95 m door it arrived at the jamb askew and stalled ~0.8 m before it (0/10); in
the ping pong room it cut the table's corner, under the 0.76 m top the LiDAR band (0.05-0.60 m) can't see, and the
vendor's 3-D check held it there for good. Where a person walked, a person fits: their trail is floor known clear (of
their own width) and it lines the base up with the door they went through.

`PersonTrail`: the person's track (odometry frame, follow's) kept as a polyline, a point each TRAIL_STEP of walking.
`aim(pose, person)`: the point to steer for -- None while the trail between the robot and the person is straight
within STRAIGHT_TOL (then the straight line is the trail: the follow is exactly as before), else the pure-pursuit
carrot LOOKAHEAD m on along the trail from the trail point nearest the base. The index only moves on (a trail that
loops back is not taken backwards); the base more than OFF_TRAIL_M off the trail (stepped round something) looks
for the nearest point again.

Also under the flag: follow uses the squeeze (smooth.Squeeze, ROPLAY_NAV_TIGHT's doorway code) through a narrow
passage on the way: a person's trail goes through doors.
"""

from __future__ import annotations

import math
import os
from typing import List, Optional, Tuple

import numpy as np

FLAG_ENV = "ROPLAY_FOLLOW_TRAIL"
TRAIL_STEP = 0.10  # m between trail points
LOOKAHEAD = 0.7  # m along the trail to the carrot (a 90 deg corner is cut by ~LOOKAHEAD / 3)
STRAIGHT_TOL = 0.15  # m: the trail this close to the straight line base -> person is that line
OFF_TRAIL_M = 0.6  # m: the base further than this off the trail: find the nearest point again
SEARCH_AHEAD = 40  # points (4 m) searched past the index for the nearest
MAX_POINTS = 2000  # (200 m of walking)


def trail_on() -> bool:
    return os.environ.get(FLAG_ENV, "0").strip().lower() in ("1", "true", "on", "yes")


class PersonTrail:
    def __init__(self) -> None:
        self.pts: List[Tuple[float, float]] = []
        self.i = 0  # the trail point nearest the base so far (only moves on)

    def add(self, xy: Optional[Tuple[float, float]]) -> None:
        """The person's position this tick (their track; None: unseen -- nothing added)."""
        if xy is None:
            return
        if not self.pts or math.dist(self.pts[-1], xy) >= TRAIL_STEP:
            self.pts.append((float(xy[0]), float(xy[1])))
            if len(self.pts) > MAX_POINTS:
                cut = len(self.pts) - MAX_POINTS
                self.pts, self.i = self.pts[cut:], max(0, self.i - cut)

    def _nearest(self, xy: Tuple[float, float]) -> int:
        P = np.asarray(self.pts)
        lo, hi = self.i, min(len(P), self.i + SEARCH_AHEAD)
        d = np.hypot(P[lo:hi, 0] - xy[0], P[lo:hi, 1] - xy[1])
        k = lo + int(np.argmin(d))
        if float(d[k - lo]) > OFF_TRAIL_M:  # (off the trail: the nearest anywhere ahead of the index)
            d2 = np.hypot(P[lo:, 0] - xy[0], P[lo:, 1] - xy[1])
            k = lo + int(np.argmin(d2))
        return k

    def aim(self, pose: Tuple[float, float, float], person: Optional[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
        """The point to steer for (module doc), or None: straight at the person."""
        if person is None or len(self.pts) < 3:
            return None
        self.i = self._nearest(pose[:2])
        rest = np.asarray(self.pts[self.i:] + [tuple(person)])
        a, b = np.asarray(pose[:2], float), np.asarray(person, float)
        ab = b - a
        L = float(np.hypot(*ab))
        if L < 1e-6:
            return None
        n = np.array([-ab[1], ab[0]]) / L
        if float(np.max(np.abs((rest - a) @ n))) <= STRAIGHT_TOL:
            return None
        # the carrot: LOOKAHEAD on along the trail from its point nearest the base
        acc, prev = 0.0, rest[0]
        if math.dist(pose[:2], prev) >= LOOKAHEAD:
            return float(prev[0]), float(prev[1])
        for q in rest[1:]:
            acc += float(np.hypot(*(q - prev)))
            if math.dist(pose[:2], q) >= LOOKAHEAD or acc >= LOOKAHEAD:
                return float(q[0]), float(q[1])
            prev = q
        return None


__all__ = ["FLAG_ENV", "PersonTrail", "trail_on"]
