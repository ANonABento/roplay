"""go_to, third version (nav-goto3, 12-18): the vendor drives the open middle, we drive the ends.
`ROPLAY_NAV_GOTO3=1` (off by default).

**Why** (docs/research/nav_simbench.md §8): in the generated rooms go_to reached 33 %. 23 of 48 gotos ended `blocked`
near the stand spot (our watch cancelling the vendor's 0.7 m/s drive at a box or the station's own corner, the vendor's
collision wait), and at the start / at its goal the vendor turns on the spot without anything checking the floor its
corners sweep (nav_simbench §10.7: the run-overs left in go_to are the vendor's own turns).

**The drive** (real_nav.RealNavDriver._goto3_leg):
1. **A handover pose** `handover()`: the stand-off backed HANDOVER_M (1.5 m) along its facing (the straight way in), or
   the nearest of HANDOVER_BACKS x HANDOVER_FANS that keeps arrive.STANDOFF_CLEAR from everything our LiDARs, the floor
   watch and the place's box show, facing the stand-off. Nearer than HANDOVER_SKIP to the stand-off already: no vendor
   leg at all.
2. **Our pre-turn**: the first heading of our own route there (the replanning core's planner on what the LiDARs and
   the floor watch see now) turned to on the spot by our velocity loop -- the turn guard and the seen-sweep check
   (seen_sweep.py) on it -- before normal_navi gets the goal, so the vendor's first move is no unchecked turn on the
   spot (it turns first only for more than ~30 deg off). Skipped under PRETURN_MIN.
3. **normal_navi to the handover** (its planner, its speed), with the goal's yaw facing the stand-off: it slows to its
   own goal (no cancel roll), out in the open.
4. **Our last metres** (`go_around`: the replanning core in the velocity mode, our 0.3 m/s ceiling, the squeeze for
   narrow spots, the floor watch's low boxes in its costmap, the ladder) to the lead-in (smart mode: it holds ~0.40 m
   short of a face) or the stand-off itself (plain mode, ROPLAY_NAV_PLAIN=1), then arrive's final approach as always.
   normal_navi refused / no path (a station behind a door narrower than its margin) / blocked on the way: the same,
   from where it stopped (backed off first when the blocker is just ahead).
"""

from __future__ import annotations

import math
import os
from typing import Optional, Sequence, Tuple

import numpy as np

from roplay.runtime.navigation.places import Pose, wrap

GOTO3_ENV = "ROPLAY_NAV_GOTO3"
HANDOVER_M = 1.5  # m before the stand-off where normal_navi hands over (the brief: the last ~1.5 m)
HANDOVER_BACKS = (1.5, 1.2, 1.8, 1.0)  # m tried back from the stand-off, in this order
HANDOVER_FANS = (0.0, 0.35, -0.35, 0.7, -0.7)  # rad off the straight way in, tried in this order per distance
HANDOVER_SKIP = 2.0  # m: the stand-off this near (straight) -> our drive alone (a vendor leg would be < 0.5 m)
PRETURN_MIN = math.radians(15)  # rad: a first heading further off than this is turned to by us first
PRETURN_LOOK = 0.6  # m along our route where its first heading is read (past the base's own cell's jog)
ROUTE_SWEEPS = 2  # LiDAR sweeps fed to the route planner before planning (its cells need costmap.HIT_MIN hits)
STRAIGHT_MAX = 2.2  # m: from the handover (or nearer) the way in is one straight leg of ours (drive_path) before any
#                     planning round things (HANDOVER_BACKS' farthest + the lead-in's spare)


def goto3_on(env=None) -> bool:
    return (os.environ if env is None else env).get(GOTO3_ENV, "") == "1"


def handover(target: Pose, obstacles: np.ndarray, clear: float, base_xy: Tuple[float, float]) -> Optional[Pose]:
    """normal_navi's goal before our last metres: the first of HANDOVER_BACKS x HANDOVER_FANS back from `target` (map,
    its heading = the facing in) whose point keeps `clear` from `obstacles` (map xy), facing the target. None: none
    clear (then our drive alone). `base_xy`: unused (kept for a nearest-first order later)."""
    from roplay.runtime.navigation.arrive import clearance

    back = target[2] + math.pi
    for d in HANDOVER_BACKS:
        for a in HANDOVER_FANS:
            x, y = target[0] + d * math.cos(back + a), target[1] + d * math.sin(back + a)
            if clearance((x, y), obstacles) < clear:
                continue
            return (x, y, math.atan2(target[1] - y, target[0] - x))
    return None


CORRIDOR_SIDE = 0.33 + 0.10  # m: the straight way in keeps this from anything, centre line to a point (our footprint's
#                              half width + 10 cm: the watch's 5 cm side margin, LiDAR noise and the leg's heading trims)
SPOT_SHIFTS = (0.0, 0.35, -0.35, 0.70, -0.70)  # m along a seen table's face the spot may move (goto2.SPOT_SHIFTS)
SHIFT_COST = 1.0  # m of handover distance-from-1.5 one metre of shift is worth ("the place's own spot first")
FAN_COST = 0.5  # per rad off the straight way in


def seg_clear(a, b, obstacles: np.ndarray) -> float:
    """The least distance from the segment a-b (map xy) to the obstacle points (inf: none)."""
    if obstacles is None or not len(obstacles):
        return math.inf
    a, b = np.asarray(a[:2], float), np.asarray(b[:2], float)
    ab = b - a
    L2 = float(ab @ ab)
    f = np.clip(((obstacles - a) @ ab) / L2, 0.0, 1.0) if L2 > 1e-12 else np.zeros(len(obstacles))
    q = a + f[:, None] * ab
    return float(np.min(np.hypot(*(obstacles - q).T)))


def way_in(spots, obstacles: np.ndarray, clear: float, corridor: float = CORRIDOR_SIDE):
    """The way in for go_to's last metres: over `spots` ((shift m, goal, the end our drive goes to, its stand-off) for
    the place's spot and the shifted ones), HANDOVER_BACKS x HANDOVER_FANS back from each stand-off, the cheapest
    handover whose point keeps `clear` from `obstacles` (map xy) AND whose straight line to the end keeps `corridor`
    from them (a low box on the way in -- the 12-18 bench's most common block -- is driven round before, not met).
    (goal, end, handover) or None. Points within 0.05 m of the end's own face line beyond it don't matter: the corridor
    ends at the end pose's centre (its footprint front reaches 0.40 m on: the place's face is farther, by the lead-in)."""
    from roplay.runtime.navigation.arrive import clearance

    best = None
    for shift, goal, end, so in spots:
        back = so[2] + math.pi
        for d in HANDOVER_BACKS:
            for a in HANDOVER_FANS:
                x, y = so[0] + d * math.cos(back + a), so[1] + d * math.sin(back + a)
                if clearance((x, y), obstacles) < clear or seg_clear((x, y), end, obstacles) < corridor:
                    continue
                cost = abs(d - HANDOVER_M) + SHIFT_COST * abs(shift) + FAN_COST * abs(a)
                if best is None or cost < best[0]:
                    best = (cost, goal, end, (x, y, math.atan2(end[1] - y, end[0] - x)))
    return None if best is None else best[1:]


def first_heading(route: Optional[Sequence[Tuple[float, float]]], pose: Pose, look: float = PRETURN_LOOK) -> Optional[float]:
    """The heading of a route's first `look` metres from the base (None: no route, or it ends nearer)."""
    if not route or len(route) < 2:
        return None
    walked, prev = 0.0, (pose[0], pose[1])
    for q in route[1:]:
        seg = math.dist(prev, q)
        if walked + seg >= look:
            return math.atan2(q[1] - pose[1], q[0] - pose[0])
        walked += seg
        prev = q
    q = route[-1]
    return math.atan2(q[1] - pose[1], q[0] - pose[0]) if math.dist(q, pose[:2]) > 0.2 else None


def needs_preturn(heading: Optional[float], pose: Pose, min_turn: float = PRETURN_MIN) -> bool:
    return heading is not None and abs(wrap(heading - pose[2])) > min_turn


__all__ = ["GOTO3_ENV", "HANDOVER_M", "HANDOVER_SKIP", "PRETURN_MIN", "first_heading", "goto3_on", "handover",
           "needs_preturn"]
