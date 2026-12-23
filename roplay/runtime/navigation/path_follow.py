"""Follow a planned path by velocity (twist) commands: what exploration drives with when we own the speed
(`RealNavDriver.drive_path` in the vendor's smart velocity mode, at our 0.3 m/s ceiling; the twin's kinematic base).

A pure-pursuit follower, driven like a unicycle (as `twin_drive` and the vendor's MPPI drive forward-facing):
- the base projects itself onto the path (never back past where it got) and steers for the point LOOKAHEAD further on;
- a target more than TURN_FIRST off is turned to on the spot first (no wide arcs into furniture beside the path);
- the speed is the least of the ceiling, what still stops at the path's end, and what still stops short of the nearest
  thing ahead (`room`, from our LiDAR watch), slowed by cos(heading error);
- at the end, the final heading (if one is asked), turned on the spot.
Pure function of (pose, room) per tick: no clock, no I/O, so the twin and the robot share it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from roplay.runtime.navigation.goto2 import room_speed
from roplay.runtime.navigation.base_limits import Limits
from roplay.runtime.navigation.places import Pose, wrap

LOOKAHEAD = 0.45  # m, the pursuit point ahead on the path (about the base's length: tracks a 0.1 m grid path's corners
#                   within a few cm without weaving)
TURN_FIRST = math.radians(35)  # rad: further off than this, turn on the spot before driving (twin_drive: 30 deg)
K_HEAD = 1.8  # 1/s turn rate per rad of heading error while driving (twin-tuned, as twin_drive.K_HEAD)
K_TURN = 2.0  # 1/s turn rate per rad when turning on the spot
END_POS = 0.04  # m: the path's end reached (inside base_limits.ARRIVE_POS 5 cm)
END_YAW = math.radians(3.0)  # rad: the final heading reached (base_limits.ARRIVE_YAW)
MIN_DRIVE = 0.04  # m/s: the slowest forward command short of stopping (below it the base doesn't roll: GUESS)
CORNER_TOL = 0.05  # m along the path from a sharp vertex: there (turned at on the spot)
ROOM_MARGIN = 0.05  # m kept to anything ahead on top of the braking distance (watch.STOP_MARGIN)


@dataclass
class Cmd:
    vx: float
    wz: float
    done: bool = False
    phase: str = "drive"  # drive / turn / final / done
    turn: float = 0.0  # rad still to turn on the spot (turn / final), for the caller's turn guard


class PathFollower:
    """Track `path` (map-frame (x, y) points, from where the base is) and end facing `goal_yaw` (None: as it is).

    A **sharp vertex** (the path turns there by more than TURN_FIRST) is driven to and turned at on the spot: the
    pursuit point never looks past it, the speed stops at it. So the base turns only where the planner put a vertex
    (explore.Planner keeps vertices where the footprint's corners clear a turn), never part-way along a leg."""

    def __init__(self, path: Sequence[Tuple[float, float]], lim: Limits, goal_yaw: Optional[float] = None,
                 end_pos: float = END_POS, turn_to: Optional[float] = None, sharp_at: Sequence[int] = ()):
        self.path: List[Tuple[float, float]] = [tuple(p) for p in path]  # type: ignore[misc]
        self.lim, self.goal_yaw, self.end_pos = lim, goal_yaw, end_pos
        # nav5: a turn on the spot, once begun, goes on until the heading error is under `turn_to` (None: until under
        # TURN_FIRST, as before). The replanning core lines up this closely before a doorway (7 cm a side)
        self.turn_to = turn_to
        self._turning = False
        self.seg = 0  # the segment the base was last projected on
        self.passed = 0  # sharp vertices up to this index are behind the base
        self.at_end = len(self.path) < 2
        self.sharp = {k for k in range(1, len(self.path) - 1) if self._turn_at(k) > TURN_FIRST}
        self.sharp |= {k for k in sharp_at if 0 < k < len(self.path) - 1}  # nav5: corners the caller wants turned on the spot

    def _turn_at(self, k: int) -> float:
        (ax, ay), (bx, by), (cx, cy) = self.path[k - 1], self.path[k], self.path[k + 1]
        return abs(wrap(math.atan2(cy - by, cx - bx) - math.atan2(by - ay, bx - ax)))

    def _project(self, x: float, y: float) -> Tuple[int, float, float]:
        """(segment index, fraction along it, distance) of the nearest point on the path at or after `seg`, never past
        the next sharp vertex not yet reached."""
        best = (self.seg, 0.0, math.inf)
        for i in range(self.seg, len(self.path) - 1):
            (ax, ay), (bx, by) = self.path[i], self.path[i + 1]
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy
            f = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / L2))
            d = math.hypot(ax + f * dx - x, ay + f * dy - y)
            if d < best[2] - 1e-9:
                best = (i, f, d)
            if i + 1 in self.sharp and i + 1 > self.passed:
                break
        return best

    def length(self) -> float:
        return path_length(self.path)

    def remaining(self, x: float, y: float) -> float:
        """Path length left from the base's projection to the end (m)."""
        return self._left(x, y, stop_at_sharp=False)

    def straight_left(self, x: float, y: float) -> float:
        """Path length left to the next sharp vertex or the end: what the base drives before it stops to turn (the
        speed's room and the watch's look-ahead: a wall beyond a corner isn't in the way)."""
        return self._left(x, y, stop_at_sharp=True)

    def _left(self, x: float, y: float, stop_at_sharp: bool) -> float:
        if len(self.path) < 2:
            return math.hypot(self.path[0][0] - x, self.path[0][1] - y) if self.path else 0.0
        i, f, _ = self._project(x, y)
        (ax, ay), (bx, by) = self.path[i], self.path[i + 1]
        left = (1 - f) * math.hypot(bx - ax, by - ay)
        for k in range(i + 1, len(self.path) - 1):
            if stop_at_sharp and k in self.sharp and k > self.passed:
                break
            left += math.dist(self.path[k], self.path[k + 1])
        return left

    def _target(self, x: float, y: float) -> Tuple[float, float]:
        i, f, _ = self._project(x, y)
        self.seg = i
        (ax, ay), (bx, by) = self.path[i], self.path[i + 1]
        seg_len = math.hypot(bx - ax, by - ay)
        if i + 1 in self.sharp and i + 1 > self.passed and (1 - f) * seg_len <= CORNER_TOL:
            self.passed = i + 1  # at the vertex: from here the next leg (turned to on the spot)
            return self._target(x, y)
        px, py = ax + f * (bx - ax), ay + f * (by - ay)
        need = LOOKAHEAD
        k = i
        cur = (px, py)
        while k < len(self.path) - 1:
            nxt = self.path[k + 1]
            d = math.dist(cur, nxt)
            if d >= need:
                t = need / d
                return cur[0] + t * (nxt[0] - cur[0]), cur[1] + t * (nxt[1] - cur[1])
            if k + 1 in self.sharp and k + 1 > self.passed:
                return nxt  # never look past a sharp vertex
            need -= d
            cur = nxt
            k += 1
        return self.path[-1]

    def step(self, pose: Pose, room: float = math.inf) -> Cmd:
        """One tick: the twist for the base at `pose`, `room` m free ahead (our watch; inf: nothing seen)."""
        x, y, th = pose
        if not self.at_end and self.path:
            end = self.path[-1]
            if math.hypot(end[0] - x, end[1] - y) <= self.end_pos and self.remaining(x, y) <= self.end_pos:
                self.at_end = True
        if self.at_end:
            if self.goal_yaw is None:
                return Cmd(0.0, 0.0, True, "done")
            err = wrap(self.goal_yaw - th)
            if abs(err) <= END_YAW:
                return Cmd(0.0, 0.0, True, "done")
            return Cmd(0.0, _clip(K_TURN * err, self.lim.wz), False, "final", err)
        tx, ty = self._target(x, y)
        err = wrap(math.atan2(ty - y, tx - x) - th)
        self._turning = abs(err) > TURN_FIRST or (self._turning and self.turn_to is not None and abs(err) > self.turn_to)
        if self._turning or math.hypot(tx - x, ty - y) < CORNER_TOL / 2:
            return Cmd(0.0, _clip(K_TURN * err, self.lim.wz), False, "turn", err)
        left = self.straight_left(x, y)
        v = min(self.lim.vx, self.lim.v_for_room(left), room_speed(self.lim, room - ROOM_MARGIN)) * math.cos(err)
        if left > CORNER_TOL and room > ROOM_MARGIN:
            v = max(v, MIN_DRIVE)
        return Cmd(v, _clip(K_HEAD * err, self.lim.wz), False, "drive")


def _clip(v: float, top: float) -> float:
    return max(-top, min(top, v))


def path_length(path: Sequence[Tuple[float, float]]) -> float:
    return sum(math.dist(a, b) for a, b in zip(path[:-1], path[1:]))


__all__ = ["Cmd", "PathFollower", "path_length"]
