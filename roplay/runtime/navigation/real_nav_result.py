"""A drive's result (NavResult) and its small helpers (split out of real_nav.py, which re-exports them)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from roplay.runtime.navigation.places import Pose, wrap


# --- small pieces ---------------------------------------------------------------------------------------------------
def overspeed_stop(r) -> bool:
    """The drive (a NavResult) was ended by an overspeed guard (RealNavDriver._overspeed / go_to's)."""
    return r.status == "failed" and r.why.startswith("measured ") and " over " in r.why


@dataclass
class NavResult:
    status: str  # done / stopped / blocked / failed / refused
    why: str
    pose: Optional[Pose] = None
    off: Optional[Tuple[float, float]] = None  # m, rad from the goal (go_to)
    t: float = 0.0  # s from start
    max_speed: float = 0.0  # m/s measured from the map pose
    brake_m: float = 0.0  # m rolled after our cancel
    stop_ms: Optional[float] = None  # stop word / gate -> cancel_task (or zero twist) sent
    # how long the vendor's cancel_task call blocks: on the robot (12-15) ~0.9 s, though its log shows the drive
    # controller stopped 72 ms and the stop controller done 173 ms after the request (the rest is its post-cancel tidy-up)
    cancel_call_ms: Optional[float] = None
    fatal: bool = False
    events: List[str] = field(default_factory=list)
    # nav4 speed truth: per estimate (map by stamps / by read times / fitted, odometry): median and max while moving
    speeds: Dict[str, Dict[str, float]] = field(default_factory=dict)
    # 12-17: per poll of the drive (PoseWatch.drive_samples): t, the speed commanded and whether steady cruise, every
    # estimate, and the raw map / odometry reads with their stamps -- the runbook saves them to check offline
    samples: List[Dict[str, Any]] = field(default_factory=list)
    blocker: Optional[Tuple[float, float]] = None  # nav5: map xy of what held a blocked drive (go_around marks it)


def _off(pose: Pose, goal: Pose) -> Tuple[float, float]:
    return math.hypot(goal[0] - pose[0], goal[1] - pose[1]), abs(wrap(goal[2] - pose[2]))
