"""Arriving near furniture: the vendor's `normal_navi` to a **stand-off pose** it will plan to, then our own short
final approach to the place (nav4 step `arrive`; robot 12-15 finding 2).

**Why.** On the robot (12-15) `normal_navi` arrived within 1.4-3.6 cm in the open, but refused the last 0.44 m to
`home` with "No valid path": home is 0.57 m from a table edge. The vendor planner keeps its goal out of the costmap's
lethal zone around anything it sees.

**The margin, derived (not guessed).** The vendor's chassis footprint is an octagon of circumscribed radius 0.460 m
and its collision model inflates the base by 0.16 m (`robot_node.yaml`, docs/research/agibot_self_answers_1208.md §C2).
A planner that checks the footprint's circumscribed circle (yaw free at the goal) needs the goal's centre
0.46 + 0.16 = **0.62 m** from any obstacle. The one robot data point agrees: 0.57 m was refused (< 0.62). The
oriented-footprint alternative (front 0.39 + 0.16 = 0.55 m facing the table) would have taken 0.57 m, so it is ruled
out by that point. Our stand-off adds STANDOFF_MARGIN for what we can't see as the vendor does: its 5 cm costmap cells
(a cell's distance is off by up to one cell) and the Mid-360's ~2 cm range noise.

**The stand-off pose.** From the place's final pose, step back along its facing (the way it works) by STANDOFF_STEP
until the nearest obstacle is STANDOFF_CLEAR away; if backing doesn't clear it within STANDOFF_MAX_BACK (furniture
behind or beside), try the other directions round the final pose, the nearest clear one wins. The obstacles come from
what we know: a table place's anchor box, our LiDAR points at the stand spot (taught there, or seen on the way after a
"No valid path"), or the explored grid. The stand-off keeps the final pose's heading, so the approach is a straight
relative leg (the G2's wheels steer: it can slide sideways) with at most a heading trim.

**The final approach** (real_nav.RealNavDriver.approach): our velocity loop at APPROACH_SPEED in the vendor's plain
mode (PLAIN_MODE: the smart mode 2 stops ~0.40 m short of a box, robot 12-15, so it can't reach a stand spot 6 cm off
a table), the leg measured on the map pose at its start and then driven on the odometry (TF odom: smooth, no SLAM
scatter; its drift over < 1 m is mm), under our watch (obstacles past the leg's end don't count: the table itself), the
gate, the dead-man and the stop word. Then the LiDAR dock (`dock.py`) where the place has a table face.
"""

from __future__ import annotations

import math
import os
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np

from roplay.runtime.navigation.places import Pose, TableBox, wrap

# --- the vendor's planner margin (docs/research/agibot_self_answers_1208.md §C2, robot_node.yaml) ---------------------
VENDOR_CIRCUMSCRIBED_R = 0.460  # m, the chassis octagon's circumscribed radius
VENDOR_BASE_INFLATION = 0.16  # m, the collision model's inflation of the base
if abs(__import__("roplay.runtime.navigation.vendor_pad", fromlist=["x"]).base_inflation() - 0.16) > 1e-9:
    # nav-goto3: the robot's robot_node.yaml changed (ROPLAY_VENDOR_BASE_INFLATION; unset: 0.16 as above)
    from roplay.runtime.navigation.vendor_pad import base_inflation as _infl

    VENDOR_BASE_INFLATION = _infl()
VENDOR_GOAL_CLEAR = VENDOR_CIRCUMSCRIBED_R + VENDOR_BASE_INFLATION  # 0.62 m: robot 12-15 refused 0.57 (consistent)
COSTMAP_CELL = 0.05  # m, the vendor map's resolution (fake_vendor.GRID, the 12-08 map's grid_map.resolution)
LIDAR_RANGE_NOISE = 0.02  # m, Mid-360 range sigma (profile lidars.range_sigma_m; dock.INLIER's note)
STANDOFF_MARGIN = COSTMAP_CELL + LIDAR_RANGE_NOISE  # m kept on top of the vendor's margin
STANDOFF_CLEAR = VENDOR_GOAL_CLEAR + STANDOFF_MARGIN  # 0.69 m from the nearest obstacle to the stand-off's centre
STANDOFF_STEP = COSTMAP_CELL  # m between the candidates tried (one costmap cell)
STANDOFF_MAX_BACK = 1.0  # m: the farthest a stand-off may be from its place (beyond, the final leg is no short leg)
STANDOFF_DIRS = 16  # directions tried round the final pose when backing along its facing doesn't clear
SAME_POSE = 0.01  # m: a stand-off this close to the final pose is the final pose (no approach needed)

# --- the final approach ---------------------------------------------------------------------------------------------
PLAIN_MODE = 0  # request_chassis_control: plain remote control, no vendor collision check (navigation_plan_1211 §2,
#                 bt_tree/remote_control.xml; unconfirmed on the robot: runbook row A1 shows it in its events)
APPROACH_SPEED = 0.10  # m/s: a third of the 0.3 ceiling, as real_nav.BACKOFF_SPEED (our watch's stopping distance at
#                        0.1 m/s is 0.08 m: watch.stopping_distance)
APPROACH_WZ = 0.2  # rad/s: the heading trim's rate (0.4 x the 0.5 rad/s ceiling: a corner moves < 0.1 m/s)
APPROACH_POS = 0.005  # m: the approach ends within this of its goal (dock.DONE_POS: a dock step needs it too)
APPROACH_YAW = math.radians(0.3)  # rad: same (dock.DONE_YAW)
APPROACH_MIN_WZ = 0.02  # rad/s: the slowest heading trim (0.3 deg in < 0.3 s)
APPROACH_GAIN = 1.0  # 1/s: speed = gain x distance left, capped (slows over the last 10 cm: no overshoot at 0.1 m/s)
APPROACH_MIN_SPEED = 0.02  # m/s: the slowest useful command (real_nav.MIN_BACKOFF)
APPROACH_MAX = STANDOFF_MAX_BACK + 0.05  # m: a longer approach is refused (ARRIVE_POS of navigation on top)
ARRIVE_FINE_POS = 0.03  # m: the bar a stand-off arrival is judged by (user 12-15: 3 cm / 2 deg of the true stand spot)
ARRIVE_FINE_YAW = math.radians(2.0)
NO_PATH = "No valid path"  # the vendor's refusal for a goal inside its margin (robot 12-15)

ARRIVE_ENV = "ROPLAY_NAV_ARRIVE"  # "direct": normal_navi to the place itself (before nav4); "standoff" (default)
DIRECT, STANDOFF = "direct", "standoff"


def arrive_mode(env=None) -> str:
    v = (os.environ if env is None else env).get(ARRIVE_ENV, "").strip().lower()
    return DIRECT if v == DIRECT else STANDOFF


def box_outline(t: TableBox, step: float = COSTMAP_CELL) -> np.ndarray:
    """Points round a table box's footprint (map frame, (N, 2))."""
    hd, hl = t.depth / 2, t.length / 2
    u = np.arange(-hd, hd + 1e-9, step)
    v = np.arange(-hl, hl + 1e-9, step)
    loc = np.vstack([np.c_[u, np.full_like(u, hl)], np.c_[u, np.full_like(u, -hl)],
                     np.c_[np.full_like(v, hd), v], np.c_[np.full_like(v, -hd), v]])
    c, s = math.cos(t.yaw), math.sin(t.yaw)
    return np.c_[t.x + c * loc[:, 0] - s * loc[:, 1], t.y + s * loc[:, 0] + c * loc[:, 1]]


def clearance(xy: Sequence[float], obstacles: np.ndarray) -> float:
    """Distance from a floor point to the nearest obstacle point (inf: none)."""
    if obstacles is None or not len(obstacles):
        return math.inf
    return float(np.min(np.hypot(obstacles[:, 0] - xy[0], obstacles[:, 1] - xy[1])))


def standoff_pose(final: Pose, obstacles: np.ndarray, clear: float = STANDOFF_CLEAR,
                  max_back: float = STANDOFF_MAX_BACK, step: float = STANDOFF_STEP) -> Optional[Pose]:
    """The pose the vendor will plan to for a place at `final` (map frame), its heading kept: `final` itself when it
    is already `clear`; else the nearest point back along the facing that is; else the nearest clear point in any of
    STANDOFF_DIRS directions; None when nothing within `max_back` is clear (the place is boxed in)."""
    if clearance(final[:2], obstacles) >= clear:
        return tuple(final)  # type: ignore[return-value]
    back = final[2] + math.pi
    dirs = [back] + [back + k * 2 * math.pi / STANDOFF_DIRS * s for k in range(1, STANDOFF_DIRS // 2 + 1)
                     for s in (1, -1)][:STANDOFF_DIRS - 1]
    best: Optional[Tuple[float, int, Pose]] = None
    n = int(round(max_back / step))
    for rank, a in enumerate(dirs):
        for k in range(1, n + 1):
            d = k * step
            p = (final[0] + d * math.cos(a), final[1] + d * math.sin(a), final[2])
            if clearance(p[:2], obstacles) >= clear:
                if best is None or (d, rank) < best[:2]:
                    best = (d, rank, p)
                break
        if rank == 0 and best is not None:  # straight back works: the approach is a plain roll forward
            break
    return None if best is None else best[2]


def obstacles_near(points_map: Iterable[np.ndarray]) -> np.ndarray:
    """Stack obstacle point sets (map frame, (N, 2) each) into one."""
    got = [np.asarray(p, float)[:, :2] for p in points_map if p is not None and len(p)]
    return np.vstack(got) if got else np.zeros((0, 2))


def base_to_map(points_base: np.ndarray, pose: Pose) -> np.ndarray:
    """(N, 2+) base_link points -> map frame (N, 2), given base_link's map pose."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    p = np.asarray(points_base, float)
    return np.c_[pose[0] + c * p[:, 0] - s * p[:, 1], pose[1] + s * p[:, 0] + c * p[:, 1]]


FACE_BIN = 0.05  # m: bins across the face for its nearest points (near_face)
FACE_Q = 0.10  # the quantile of a bin's distances taken as the face there (the nearest surface; noise trimmed)
FACE_MIN_PTS = 3  # points a bin needs
FACE_MIN_BINS = 6  # bins (0.30 m of face) for a fit
FACE_OUTLIER = 0.03  # m off the first line: a bin dropped before the refit (a leg set back, a box on the floor)


def near_face(points_xy: np.ndarray, expect: float, tol: float, y_lo: float, y_hi: float
              ) -> Optional[Tuple[float, float, int]]:
    """The near face of what is ahead (base-frame xy points): per FACE_BIN across it (y_lo..y_hi) the FACE_Q quantile
    of x within expect +- tol, a line through those, refit without the bins off it. (distance from base_link along
    the face's normal, the normal's angle (rad, + = the face turned left), bins used) or None. The nearest surface, not
    a line through all: a table top's underside (seen from the LiDAR below it) and its legs (set back) are behind its
    edge, and they pulled a RANSAC line 2.6 cm in (room-1 twin 12-17)."""
    p = np.asarray(points_xy, float)
    p = p[(np.abs(p[:, 0] - expect) <= tol) & (p[:, 1] >= y_lo) & (p[:, 1] <= y_hi)]
    if len(p) < FACE_MIN_PTS * FACE_MIN_BINS:
        return None
    k = np.floor((p[:, 1] - y_lo) / FACE_BIN).astype(int)
    ys, xs = [], []
    for b in np.unique(k):
        sel = p[k == b]
        if len(sel) >= FACE_MIN_PTS:
            xs.append(float(np.quantile(sel[:, 0], FACE_Q)))
            ys.append(y_lo + (b + 0.5) * FACE_BIN)
    if len(xs) < FACE_MIN_BINS:
        return None
    ys_a, xs_a = np.asarray(ys), np.asarray(xs)
    A = np.c_[np.ones_like(ys_a), ys_a]
    coef = np.linalg.lstsq(A, xs_a, rcond=None)[0]
    keep = np.abs(xs_a - A @ coef) <= FACE_OUTLIER
    if keep.sum() < FACE_MIN_BINS:
        return None
    coef = np.linalg.lstsq(A[keep], xs_a[keep], rcond=None)[0]
    th = -math.atan(coef[1])  # x = d / cos(th) - y tan(th)
    return float(coef[0] * math.cos(th)), th, int(keep.sum())


def leg(pose: Pose, goal: Pose) -> Tuple[float, float, float]:
    """(dx, dy, dyaw) to the goal in the base frame at `pose`."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    gx, gy = goal[0] - pose[0], goal[1] - pose[1]
    return c * gx + s * gy, -s * gx + c * gy, wrap(goal[2] - pose[2])


__all__ = ["APPROACH_SPEED", "ARRIVE_ENV", "NO_PATH", "PLAIN_MODE", "STANDOFF_CLEAR", "VENDOR_GOAL_CLEAR", "arrive_mode",
           "base_to_map", "box_outline", "clearance", "leg", "standoff_pose"]
