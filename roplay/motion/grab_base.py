"""The grab's check of where the base really ended after its move (moved from roplay/motion/grab.py, which still
offers every name).
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Optional, Tuple

import numpy as np

from roplay.motion.grab_common import BASE_OFF_TOL
from roplay.motion.stance import Check, GripOption, Stance
from roplay.robot.interface import Robot


def base_moved(base_pose_then, now) -> Tuple[float, float, float]:
    """The base's move from base_pose_then to `now` (both x, y, yaw in the room), in base_pose_then's frame."""
    c, s = math.cos(base_pose_then[2]), math.sin(base_pose_then[2])
    ex, ey = now[0] - base_pose_then[0], now[1] - base_pose_then[1]
    yaw = (now[2] - base_pose_then[2] + math.pi) % (2 * math.pi) - math.pi
    return (c * ex + s * ey, -s * ex + c * ey, yaw)


def base_off(option: GripOption, planned, moved) -> float:
    """How far (m) the grab's waypoints sit from where the plan had them, seen from the robot: the base made the move
    `moved` instead of `planned` (both in the frame the waypoints were written in). The arm targets move by this
    relative to the arm (waypoints are fixed in the room)."""
    from roplay.motion.stance import shift_point

    return max((float(np.linalg.norm(shift_point(w.pos, moved) - shift_point(w.pos, planned))) for w in option.waypoints),
               default=0.0)


def after_base_move(robot: Robot, stance: Stance, option: GripOption, check: Check, base_pose_then, recheck=None,
                    replaying: bool = False) -> Tuple[Stance, Optional[Check], float]:
    """After the grab's base move: where the base really is (the twin's pose; on the robot its pose feedback,
    `base_pose()`: odometry composed with where it was put down) against the planned stance. Within BASE_OFF_TOL of
    the plan: carry on as planned. Further (the base's obstacle stop cut the move short, a slip, the real base's
    overshoot): the plan was verified for another spot, so it isn't run blind -- `recheck(moved)` checks the same grip
    from here (a new Check: the reach goes on from here), else (no recheck, a real run replaying the rehearsal's own
    reach, or it doesn't hold from here) (stance, None, off): stop, nothing else moved. Logged as `base_check`."""
    import time as _time

    if not hasattr(robot, "base_pose"):
        return stance, check, 0.0
    t0 = _time.perf_counter()
    now = robot.base_pose()
    moved = base_moved(base_pose_then, now)
    off = base_off(option, stance.shift, moved)
    rec = getattr(robot, "_record", lambda kind, **data: None)
    data = dict(planned=[round(float(v), 4) for v in stance.shift], moved=[round(float(v), 4) for v in moved],
                off_m=round(off, 4), tol_m=BASE_OFF_TOL)
    if off <= BASE_OFF_TOL:
        rec("base_check", **data, ok=True, ms=round((_time.perf_counter() - t0) * 1e3, 3))
        return stance, check, off
    if replaying or recheck is None:
        rec("base_check", **data, ok=False, replanned=False,
            why="a real run replays the rehearsal's reach: not from another spot" if replaying else "no recheck")
        return stance, None, off
    chk = recheck(moved)
    rec("base_check", **data, ok=False, replanned=chk is not None, ms=round((_time.perf_counter() - t0) * 1e3, 1))
    if chk is None:
        return stance, None, off
    return replace(stance, shift=tuple(float(v) for v in moved)), chk, off
