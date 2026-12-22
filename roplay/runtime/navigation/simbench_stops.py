"""Stops and phantom stops for the nav sim bench's truth monitor (sim2-infra, 12-22; a part of simbench_world.Monitor).

A *stop*: the base, after moving faster than MOVE_V, slower than STOP_V with |wz| under WZ_DEAD for STOP_HOLD_S -- and
then moving again (the drive's final stop is its end, not a stop). A *phantom* stop: nothing was within the stop band
when it stopped -- the footprint could truly slide STOP_BAND (the station being driven to: TARGET_BAND) along the way
it was going, and no person within PERSON_BAND (follow stopping for its person is not a phantom). The bands are
guesses (GUESS): the watch's stop margins plus a little; the scorecard's bar is <= 1 phantom stop per 50 m.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

STOP_V, MOVE_V, STOP_HOLD_S = 0.02, 0.10, 0.3  # m/s, m/s, s
STOP_BAND, TARGET_BAND, PERSON_BAND = 0.50, 1.0, 1.5  # m (GUESS)
WZ_DEAD = 0.05  # rad/s (simbench_world.WZ_DEAD)
LOOKBACK_S = 0.3  # s before the stop's start whose motion gives its direction


class StopCounter:
    """Fed every truth sample by the Monitor (under its lock); reset with it."""

    def __init__(self, mon):
        self.mon = mon
        self.stops = self.phantoms = 0
        self.phantom_at: List[str] = []
        self._still_since: Optional[float] = None
        self._open: Optional[Tuple[bool, str]] = None  # (phantom?, where) of a stop not yet followed by motion
        self._moving = False

    def sample(self, t: float, pose, wz: float, c_person: float) -> None:
        w = self.mon.w
        with w.lock:
            v = math.hypot(w.vx, w.vy)
        if v > MOVE_V:
            if self._open is not None:
                self.stops += 1
                if self._open[0]:
                    self.phantoms += 1
                    self.phantom_at.append(self._open[1])
                self._open = None
            self._moving, self._still_since = True, None
            return
        if not self._moving or v > STOP_V or abs(wz) > WZ_DEAD:
            self._still_since = None
            return
        if self._still_since is None:
            self._still_since = t
            return
        if t - self._still_since < STOP_HOLD_S:
            return
        self._moving = False
        heading = self._heading_before(self._still_since)
        phantom = heading is not None and c_person > PERSON_BAND and self._band_free(pose, heading)
        self._open = (phantom, f"t={t - self.mon.t0:.1f} at {pose[0]:.2f},{pose[1]:.2f}")

    def _heading_before(self, t_still: float) -> Optional[float]:
        """The world direction the base was moving in before it stopped (None: it barely moved)."""
        old = [p for tt, p in self.mon._phist if t_still - LOOKBACK_S - 0.5 <= tt <= t_still]
        if len(old) < 2:
            return None
        p0, p1 = old[0], old[-1]
        if math.dist(p0[:2], p1[:2]) < 0.03:
            return None
        return math.atan2(p1[1] - p0[1], p1[0] - p0[0])

    def _band_free(self, pose, heading: float) -> bool:
        from roplay.runtime.navigation.simbench_world import fp_clear

        cats, tgt = self.mon.cats, self.mon.target
        rest = [s for s in cats["static"] if s.label != tgt] + cats["low"] + cats["person"]
        tgt_solids = [s for s in cats["static"] if tgt is not None and s.label == tgt]
        for band, solids in ((STOP_BAND, rest), (TARGET_BAND, tgt_solids)):
            if not solids:
                continue
            for k in range(1, 6):
                f = band * k / 5
                if fp_clear((pose[0] + f * math.cos(heading), pose[1] + f * math.sin(heading), pose[2]), solids) <= 0.0:
                    return False
        return True


__all__ = ["PERSON_BAND", "STOP_BAND", "StopCounter", "TARGET_BAND"]
