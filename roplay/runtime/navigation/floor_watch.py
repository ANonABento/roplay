"""Low obstacles from the head depth camera, fused into the LiDAR watch's verdict (nav4 step `arrive`, item 2; robot
12-15 finding 3: a 21 cm box 0.75 m ahead gave both Mid-360s 7 points, the watch needs MIN_POINTS 8).

**What it does.** While the base drives (any mode: normal_navi, our velocity loops), every watch tick takes the newest
head depth frame as floor-frame points (base_link x / y, height over the floor), keeps the ones in the watch's height
band (lidar.OBSTACLE_BAND: what the base would hit; the floor and table tops excluded) within FLOOR_REACH ahead, drops
lone specks (FLOOR_CELL_MIN points in a FLOOR_CELL cell: depth noise and flying pixels at edges), and hands them to
`watch.ObstacleWatch.update` as `extra`: the strip test, the stopping distance and the CONFIRM sweeps are the LiDAR's own.

**The blind zone.** The camera can't see the floor right in front of the bumper (at DRIVE_HEAD_PITCH its view starts
`near_x` ahead of base_link). A box seen on the way in drops out of view as the base stops before it; without memory
the watch would read "clear" and drive on into it. So obstacle points are kept in the odometry frame (`odom()`:
TF odom, smooth) for FLOOR_MEMORY_S while they sit in the blind zone (nearer than the frame's own near edge, measured
from the floor points it saw, not from a model of the head), and replaced by what the camera sees wherever it sees.

**The head pitch while driving** (DRIVE_HEAD_PITCH): the smallest pitch whose view reaches the floor within the
stopping distance at our 0.3 m/s ceiling ahead of the bumper (so nothing can enter the stopping zone unseen), from the
twin camera's geometry (`floor_watch_twin.coverage`): 0.34 rad needed; home.py's head pitch 0.3535 rad already
meets it, so the drive pitch is that one (no head move between the home pose and driving: the arms-and-wheels rule
covers the head too). The head isn't moved by the watch; a frame at another pitch (a landmark look) still counts for
what it shows.

**Not modelled in the twin**: the robot's own arms / chest in the view (the chest carry holds the hands ~0.3 m ahead
at ~1 m: above the band, but they may hide floor: runbook row D1 checks the near edge on the robot), glossy floors,
black objects with no depth return (a hole in the depth is "unknown", treated as clear: the LiDAR still watches).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Deque, Optional, Sequence, Tuple

import collections

import numpy as np

from roplay.perception.lidar import OBSTACLE_BAND
from roplay.runtime.navigation.places import Pose
from roplay.runtime.navigation.watch import FOOTPRINT, SIDE_MARGIN, stopping_distance

# --- the head pose while driving -------------------------------------------------------------------------------------
HOME_HEAD_PITCH = 0.3535  # rad, home.py's head joint 3 (+ down): the pose the robot drives in
DRIVE_HEAD_PITCH = HOME_HEAD_PITCH  # rad: >= the 0.34 rad the twin coverage needs (module doc; floor_watch_twin)
CEILING_SPEED = 0.30  # m/s: the base ceiling the blind zone is sized for (base_limits.Limits.ceiling)

# --- the floor band ----------------------------------------------------------------------------------------------------
FLOOR_BAND = OBSTACLE_BAND  # m over the floor: the LiDAR watch's band (low things the LiDARs miss are in it too)
FLOOR_REACH = FOOTPRINT[0] + stopping_distance(0.7) + 0.5  # m ahead of base_link: the stopping distance at the vendor's
#                                                            0.7 m/s + half a metre (1.6 m); beyond, the LiDAR is enough
FLOOR_SIDE = FOOTPRINT[2] + SIDE_MARGIN + 0.25  # m each side: the strip + a quarter metre for diagonal legs
FLOOR_STRIDE = 4  # px each way: 640 x 400 -> 16k points (a 10 cm box at 1 m is ~100 of them)
FLOOR_CELL = 0.05  # m: speck filter grid (the vendor costmap's cell)
FLOOR_CELL_MIN = 3  # points in a cell to keep it (a flying pixel or a noise spike is 1-2)
FLOOR_LEVEL = FLOOR_BAND[0]  # m: points below this are floor (the near-edge measurement)
NEAR_Q = 0.02  # quantile of the floor points' x straight ahead = where the view of the floor starts
FRAME_MAX_AGE = 0.3  # s: an older depth frame is ignored (3 watch ticks; the head depth runs 15-30 Hz)
FLOOR_MEMORY_S = 5.0  # s an obstacle point is remembered in the blind zone (a stop + WATCH_HOLD_S 3 s + a margin)
MEMORY_MAX = 4000  # remembered points kept at most (the newest)

# (stamp in the driver's clock, floor-frame points (N, 3): base_link x / y, height over the floor) or None
FloorFrame = Tuple[float, np.ndarray]


def speck_filter(xy: np.ndarray, cell: float = FLOOR_CELL, min_pts: int = FLOOR_CELL_MIN) -> np.ndarray:
    """The points whose grid cell holds at least `min_pts` of them."""
    if not len(xy):
        return xy
    ij = np.floor(xy / cell).astype(np.int64)
    _, inv, counts = np.unique(ij, axis=0, return_inverse=True, return_counts=True)
    return xy[counts[inv.ravel()] >= min_pts]


def floor_split(points: np.ndarray, band: Tuple[float, float] = FLOOR_BAND, reach: float = FLOOR_REACH,
                side: float = FLOOR_SIDE) -> Tuple[np.ndarray, float]:
    """(obstacle xy in the band ahead, speck-filtered; where the camera's view of the floor starts ahead (m, inf: no
    floor seen straight ahead)) from one frame's floor-frame points."""
    p = np.asarray(points, float)
    if not len(p):
        return np.zeros((0, 2)), math.inf
    ahead = (p[:, 0] > 0.0) & (p[:, 0] < reach) & (np.abs(p[:, 1]) < side)
    p = p[ahead]
    h = p[:, 2]
    obs = speck_filter(p[(h > band[0]) & (h < band[1]), :2])
    floor = p[(h <= FLOOR_LEVEL) & (np.abs(p[:, 1]) < FOOTPRINT[2])]
    near = float(np.quantile(floor[:, 0], NEAR_Q)) if len(floor) else math.inf
    return obs, near


def _to_odom(xy: np.ndarray, o: Pose) -> np.ndarray:
    c, s = math.cos(o[2]), math.sin(o[2])
    return np.c_[o[0] + c * xy[:, 0] - s * xy[:, 1], o[1] + s * xy[:, 0] + c * xy[:, 1]]


def _from_odom(xy: np.ndarray, o: Pose) -> np.ndarray:
    c, s = math.cos(o[2]), math.sin(o[2])
    dx, dy = xy[:, 0] - o[0], xy[:, 1] - o[1]
    return np.c_[c * dx + s * dy, -s * dx + c * dy]


@dataclass
class FloorStats:
    frames: int = 0
    stale: int = 0  # ticks with no frame younger than FRAME_MAX_AGE
    seen: int = 0  # ticks with obstacle points (now or remembered)
    near_x: float = math.inf  # the last frame's near edge (m ahead of base_link)
    ms: Deque[float] = field(default_factory=lambda: collections.deque(maxlen=500))


class FloorWatch:
    """The head depth's low-obstacle points for the LiDAR watch. `source()` -> FloorFrame or None (no frame yet);
    `odom()` -> the odometry pose (None: no memory across the blind zone, said in `why_not()`); `clock` the driver's."""

    def __init__(self, source: Callable[[], Optional[FloorFrame]], odom: Optional[Callable[[], Optional[Pose]]] = None,
                 clock: Callable[[], float] = time.monotonic, max_age: float = FRAME_MAX_AGE):
        self.source, self.odom, self.clock, self.max_age = source, odom, clock, max_age
        self.stats = FloorStats()
        self._mem = np.zeros((0, 2))  # odom-frame xy
        self._mem_t = np.zeros(0)
        self._last_stamp = -math.inf

    def reset(self) -> None:
        """A new leg: the memory stays (a box is still there), only its age limit applies."""

    def why_not(self) -> Optional[str]:
        return None if self.odom is not None else "no odometry: obstacles in the blind zone aren't remembered"

    def obstacles(self, direction: Sequence[float] = (1.0, 0.0), speed: float = 0.0) -> np.ndarray:
        """Base-frame obstacle xy now: the newest frame's (shifted by what the base drove since it was taken) and the
        remembered ones in the blind zone."""
        t0 = time.perf_counter()
        now = self.clock()
        o = self.odom() if self.odom is not None else None
        got = None
        try:
            got = self.source()
        except Exception:  # noqa: BLE001 -- a failed read is a missing frame: the LiDAR watch goes on
            got = None
        fresh = got is not None and now - got[0] <= self.max_age
        if not fresh:
            self.stats.stale += 1
        out = np.zeros((0, 2))
        if fresh:
            stamp, pts = got
            obs, near = floor_split(pts)
            age = max(0.0, now - stamp)
            d = np.asarray(direction, float)
            n = float(np.hypot(*d))
            if n > 0 and len(obs):
                obs = obs - d / n * speed * age  # the base drove on since the frame
            if stamp > self._last_stamp:
                self.stats.frames += 1
                self._last_stamp = stamp
            self.stats.near_x = near
            out = obs
            if o is not None:
                self._remember(obs, o, now, near)
        if o is not None and len(self._mem):
            keep = now - self._mem_t <= FLOOR_MEMORY_S
            self._mem, self._mem_t = self._mem[keep], self._mem_t[keep]
            if len(self._mem):
                mem = _from_odom(self._mem, o)
                if fresh:  # what the camera sees now replaces the memory there
                    mem = mem[mem[:, 0] < self.stats.near_x]
                out = np.vstack([out, mem]) if len(out) else mem
        if len(out):
            self.stats.seen += 1
        self.stats.ms.append((time.perf_counter() - t0) * 1e3)
        return out

    def _remember(self, obs: np.ndarray, o: Pose, now: float, near: float) -> None:
        if len(self._mem):  # forget what's now in view (seen again below if still there)
            mem = _from_odom(self._mem, o)
            keep = mem[:, 0] < near
            self._mem, self._mem_t = self._mem[keep], self._mem_t[keep]
        if len(obs):
            self._mem = np.vstack([self._mem, _to_odom(obs, o)])[-MEMORY_MAX:]
            self._mem_t = np.r_[self._mem_t, np.full(len(obs), now)][-MEMORY_MAX:]


# --- sources ------------------------------------------------------------------------------------------------------------
def robot_source(frames: Callable[[], object], clock: Callable[[], float] = time.monotonic,
                 stride: int = FLOOR_STRIDE) -> Callable[[], Optional[FloorFrame]]:
    """The robot's: `frames()` -> perception.eyes.scene.HeadFrames (the head feed's newest depth + joints, as follow's
    tracker), lifted by table_eyes.head_points (the head FK at the frame's joints). Stamped when read (the feed's own
    stamp isn't passed through HeadFrames: the read time is late by the feed's latency, which only makes an obstacle
    look nearer)."""
    from roplay.runtime.navigation.table_eyes import head_points

    last = {"id": None, "out": None}

    def read() -> Optional[FloorFrame]:
        f = frames()
        if f is None:
            return None
        key = id(f.depths[0])
        if key != last["id"]:
            pts, _ = head_points(f, max_range=FLOOR_REACH + 2.0, stride=stride)
            last["id"], last["out"] = key, (clock(), pts)
        return last["out"]
    return read


def twin_source(sim, true_pose: Callable[[], Pose], clock: Callable[[], float], pitch: float = DRIVE_HEAD_PITCH,
                period: float = 1 / 15, stride: int = FLOOR_STRIDE) -> Callable[[], Optional[FloorFrame]]:
    """The house twin's: one head depth render (house_twin.HouseSim.look) at `pitch` every `period` of sim time (the
    head depth's 15 Hz), lifted to floor-frame points with the camera's pose in the base frame (as the head FK)."""
    last = {"t": -math.inf, "out": None}

    def read() -> Optional[FloorFrame]:
        now = clock()
        if now - last["t"] >= period:
            v = sim.look(true_pose(), 0.0, pitch)
            pos, R = v.cam_in_base()
            m = np.ones(v.depth.shape, bool)
            pts = v.points_cam(m, stride, max_range=FLOOR_REACH + 2.0) @ R.T + pos
            last["t"], last["out"] = now, (now, pts)
        return last["out"]
    return read




# --- wiring ---------------------------------------------------------------------------------------------------------------
FLOOR_ENV = "ROPLAY_NAV_FLOOR"  # "0": the head depth floor watch off (on by default where a head feed exists)


def floor_on(env=None) -> bool:
    import os

    return (os.environ if env is None else env).get(FLOOR_ENV, "1").strip() != "0"


def attach(driver, source: Callable[[], Optional[FloorFrame]]) -> Optional["FloorWatch"]:
    """Put a FloorWatch on a real_nav driver's LiDAR guard (its every check fuses it). None: no guard, or switched off
    by FLOOR_ENV."""
    if driver.guard is None or not floor_on():
        return None
    base = getattr(driver, "base", None)
    driver.guard.floor = FloorWatch(source, odom=base.pose if base is not None else None, clock=driver.clock)
    return driver.guard.floor


__all__ = ["DRIVE_HEAD_PITCH", "FLOOR_BAND", "FLOOR_ENV", "FLOOR_REACH", "FloorWatch", "attach", "floor_on", "floor_split",
           "robot_source", "speck_filter", "twin_source"]
