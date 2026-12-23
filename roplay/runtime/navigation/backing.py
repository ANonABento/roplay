"""Driving backwards while following (nav-follow2; design and safety argument: docs/research/nav_backing.md).

Behind the base the head camera can't see, and the rear Mid-360 misses low things near the base (its lowest ray is
~16 deg down: a 10 cm box is unseen inside ~0.9 m behind, and at the rear corners, where the sensor looks sideways,
inside ~2 m). So a reverse is allowed only over floor the base itself has just driven: the **trail** -- its centre's
odometry path, each point stamped, kept TRAIL_AGE_S -- plus what the rear watch sees standing up. `room(...)` is how far
straight back stays within TRAIL_OFF of trail points younger than TRAIL_AGE_S (the footprint behind base_link included:
FOOTPRINT[1] + the stopping distance must be on the trail too); off the trail only OFF_TRAIL_M (one small step, inside
what the rear LiDAR's band covers for anything that could trip the base).

Speeds: REV_MAX 0.15 m/s (half our 0.3 ceiling): the rear watch's stopping distance at 0.15 is 0.07 m (0.5 m/s^2 + the
0.1 s sweep), and a step back is a person's pace backing up. REV_MAX_GIVE_WAY for giving way to the followed person.
"""

from __future__ import annotations

import collections
import math
import os
from typing import Deque, Optional, Tuple

import numpy as np

REV_MAX = 0.15  # m/s: reversing ceiling (half the forward 0.3; the rear watch's strip is all we have behind)
TRAIL_STEP = 0.05  # m between trail points
TRAIL_AGE_S = 60.0  # s: trail floor older than this is not evidence (someone may have put something down since; within a
#                     minute of the base driving there, in a follow the person is in front of it: docs/research/nav_backing.md)
TRAIL_OFF = 0.12  # m: a reverse line point this close to the trail counts as driven (the trail is the centre's path; the
#                   footprint's 0.66 m width swept the floor round it -- 0.12 keeps the reverse inside that swath)
TRAIL_KEEP = 400  # points kept (20 m at TRAIL_STEP)
OFF_TRAIL_M = 0.10  # m a reverse may go beyond the trail (one small step: the rear watch's band covers what stands up)


class Trail:
    """The base centre's recent path (odometry frame), stamped."""

    def __init__(self):
        self.pts: Deque[Tuple[float, float, float]] = collections.deque(maxlen=TRAIL_KEEP)

    def add(self, t: float, pose) -> None:
        if not self.pts or math.dist(self.pts[-1][1:], pose[:2]) >= TRAIL_STEP:
            self.pts.append((t, float(pose[0]), float(pose[1])))

    def fresh(self, t: float) -> np.ndarray:
        a = np.asarray(self.pts, float).reshape(-1, 3)
        return a[a[:, 0] >= t - TRAIL_AGE_S, 1:] if len(a) else np.zeros((0, 2))

    def room(self, t: float, pose, footprint_back: Optional[float] = None, max_m: float = 3.0) -> float:
        """How far the base can reverse straight back with its rear edge (and everything it sweeps) on fresh trail
        floor (m; + OFF_TRAIL_M). 0: none."""
        if footprint_back is None:
            from roplay.runtime.navigation.watch import FOOTPRINT

            footprint_back = FOOTPRINT[1]
        tr = self.fresh(t)
        if not len(tr):
            return OFF_TRAIL_M
        # the one small step off the trail is measured from the trail, not granted again from every pose (nav-overnight:
        # with fewer than 2 trail points -- a follow that never drove forward -- every tick allowed OFF_TRAIL_M more and
        # a give-way backed 1.5 m blind onto a low box in the generated-room bench, procthor 0)
        off = max(0.0, float(np.min(np.hypot(tr[:, 0] - pose[0], tr[:, 1] - pose[1]))) - TRAIL_STEP)  # (sampling)
        if len(tr) < 2:
            return max(0.0, OFF_TRAIL_M - off)
        c, s = math.cos(pose[2]), math.sin(pose[2])
        d = 0.0
        # the rear edge's centre point must stay over driven floor: walk it back TRAIL_STEP at a time
        while d < max_m:
            q = d + footprint_back + TRAIL_STEP
            p = np.array([pose[0] - q * c, pose[1] - q * s])
            if float(np.min(np.hypot(tr[:, 0] - p[0], tr[:, 1] - p[1]))) > TRAIL_OFF:
                break
            d += TRAIL_STEP
        return d + OFF_TRAIL_M if d > 0.0 else max(0.0, OFF_TRAIL_M - off)


SEEN_ENV = "ROPLAY_GIVEWAY_SEEN"  # nav-giveway2: =1 a reverse may go over any floor with seen_sweep's evidence (seen
#                                  lately, seen clear, under the footprint, the start circle), not only the driven trail
#                                  + OFF_TRAIL_M; with none behind it holds (a glance back where a head pose sees it)
SEEN_DEFAULT = "0"
REAR_BLIND_LINE = "I can't back up any further: I haven't seen the floor behind me."
REAR_SAY_GAP_S = 20.0  # s between two of those lines (one per give-way, at most this often)


def seen_on(env=None) -> bool:
    return (os.environ if env is None else env).get(SEEN_ENV, SEEN_DEFAULT) == "1"


def reverse_speed(room: float, rear_gap: Optional[float], cap: float = REV_MAX) -> float:
    """The fastest reverse (m/s, >= 0) with `room` m of trail and `rear_gap` m free behind (the rear watch's strip
    distance; None: nothing seen): stops in what's left at 0.5 m/s^2 with the 0.1 s sweep + 5 cm."""
    left = room if rear_gap is None else min(room, rear_gap - 0.05)
    if left <= 0.0:
        return 0.0
    return min(cap, math.sqrt(2 * 0.5 * left) - 0.05)


def reverse_speed_lat(room: float, rear_gap: Optional[float], lat: float, brake: float = 0.5,
                      cap: float = REV_MAX) -> float:
    """nav-giveway2 (ROPLAY_GIVEWAY_SEEN=1): the fastest reverse that still stops in what's left when the base answers
    a command `lat` s late and brakes at `brake`: v * lat + v^2 / (2 brake) <= left. reverse_speed's sqrt(2 a left) -
    0.05 m/s assumes an instant answer; at the evidence's end the bench (0.15 s latency) overran it by 1-2 cm."""
    left = room if rear_gap is None else min(room, rear_gap - 0.05)
    if left <= 0.0:
        return 0.0
    return min(cap, brake * (-lat + math.sqrt(lat * lat + 2.0 * left / brake)))


__all__ = ["REV_MAX", "TRAIL_AGE_S", "Trail", "reverse_speed", "reverse_speed_lat", "seen_on"]
