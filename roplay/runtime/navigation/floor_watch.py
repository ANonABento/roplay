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

WORKER_PERIOD = 0.1  # s between the robot source's background lifts (the watch's own 10 Hz, real_nav.WATCH_EVERY)
WORKER_IDLE_S = 1.0  # s without a watch read after which the background lift stops (no CPU while the base is parked)

# (stamp in the driver's clock, floor-frame points (N, 3): base_link x / y, height over the floor[, its floor_split]) or
# None. The split, when given, is floor_split(points) done by the source (robot: off the watch tick)
FloorFrame = Tuple  # (float, np.ndarray) or (float, np.ndarray, (np.ndarray, float))


def speck_filter(xy: np.ndarray, cell: float = FLOOR_CELL, min_pts: int = FLOOR_CELL_MIN) -> np.ndarray:
    """The points whose grid cell holds at least `min_pts` of them."""
    if not len(xy):
        return xy
    ij = np.floor(xy / cell).astype(np.int64)
    ij -= ij.min(0)
    span = ij.max(0) + 1
    key = ij[:, 0] * span[1] + ij[:, 1]  # one int per cell (12-17: np.unique(axis=0) was ~10x slower)
    if span[0] * span[1] <= 1 << 20:
        return xy[np.bincount(key)[key] >= min_pts]
    _, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
    return xy[counts[inv] >= min_pts]


TILT_FIX = True  # nav-follow2: heights measured from the floor the frame itself shows (floor_plane), not z = 0
TILT_BIN = 0.10  # m bins along x for the floor's level
TILT_Q = 0.20  # each bin's floor level: this low quantile of its heights (a box over part of a bin doesn't lift it)
TILT_MIN_PTS = 20  # points a bin needs
TILT_MAX_SLOPE = 0.10  # m per m: the most the floor may seem to tilt (head pitch calibration error ~5 deg at most)
TILT_MAX_OFF = 0.03  # m: the most the floor's level at the robot may seem off


def floor_plane(p: np.ndarray) -> np.ndarray:
    """The floor's apparent height under each point (base frame x, y, z) as the frame shows it: a line along x through
    each TILT_BIN's TILT_Q height quantile, robustly (Theil-Sen: the median of pairwise slopes, so a curb -- a step --
    doesn't tilt it), the slope and offset bounded (TILT_MAX_SLOPE, TILT_MAX_OFF). nav-follow2, 12-18 run 140957: with the
    head pitched to look at the person the floor read 0.02-0.09 m high at 1.0-1.6 m out (0.06-0.09 m per m: the head
    camera's pitch calibration), over the 0.05 m band -> remembered into the blind zone as low obstacles: a phantom
    0.4-0.7 m 'ahead' on 150 ticks in an empty room, the taper / hold / a detour while the person stood straight ahead.
    A real thing still has to stand FLOOR_BAND over the floor the frame shows next to it."""
    if not len(p):
        return np.zeros(0)
    x, z = p[:, 0], p[:, 2]
    near = z < 0.20  # floor candidates (the band's top is higher; a person / box is mostly above this)
    xs, zs = [], []
    for a in np.arange(0.0, float(x.max()) + TILT_BIN, TILT_BIN):
        m = near & (x >= a) & (x < a + TILT_BIN)
        if np.count_nonzero(m) >= TILT_MIN_PTS:
            xs.append(a + TILT_BIN / 2)
            zs.append(float(np.quantile(z[m], TILT_Q)))
    if len(xs) < 3:
        return np.zeros(len(p))
    xs_, zs_ = np.array(xs), np.array(zs)
    i, j = np.triu_indices(len(xs_), 1)
    b = float(np.clip(np.median((zs_[j] - zs_[i]) / (xs_[j] - xs_[i])), -TILT_MAX_SLOPE, TILT_MAX_SLOPE))
    a0 = float(np.clip(np.median(zs_ - b * xs_), -TILT_MAX_OFF, TILT_MAX_OFF))
    return a0 + b * x


def floor_split(points: np.ndarray, band: Tuple[float, float] = FLOOR_BAND, reach: float = FLOOR_REACH,
                side: float = FLOOR_SIDE) -> Tuple[np.ndarray, float]:
    """(obstacle xy in the band ahead, speck-filtered; where the camera's view of the floor starts ahead (m, inf: no
    floor seen straight ahead)) from one frame's floor-frame points."""
    p = np.asarray(points, float)
    if not len(p):
        return np.zeros((0, 2)), math.inf
    ahead = (p[:, 0] > 0.0) & (p[:, 0] < reach) & (np.abs(p[:, 1]) < side)
    p = p[ahead]
    h = p[:, 2] - floor_plane(p) if TILT_FIX else p[:, 2]
    obs = speck_filter(p[(h > band[0]) & (h < band[1]), :2])
    floor = p[(h <= FLOOR_LEVEL) & (np.abs(p[:, 1]) < FOOTPRINT[2])]
    near = float(np.quantile(floor[:, 0], NEAR_Q)) if len(floor) else math.inf
    return obs, near


def _cell_keys(xy: np.ndarray, cell: float = FLOOR_CELL) -> np.ndarray:
    """One int64 per FLOOR_CELL cell of odom-frame xy (nav-gaze's replace rule)."""
    ij = np.floor(np.asarray(xy, float).reshape(-1, 2) / cell).astype(np.int64) + (1 << 20)
    return (ij[:, 0] << 21) | ij[:, 1]


def _to_odom(xy: np.ndarray, o: Pose) -> np.ndarray:
    c, s = math.cos(o[2]), math.sin(o[2])
    return xy @ np.array([[c, s], [-s, c]]) + (o[0], o[1])  # (a matmul: np.c_ was most of the memory's cost, 12-17)


def _from_odom(xy: np.ndarray, o: Pose) -> np.ndarray:
    c, s = math.cos(o[2]), math.sin(o[2])
    return (xy - (o[0], o[1])) @ np.array([[c, -s], [s, c]])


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
        self._split_of = None  # the points array the cached split is of (a source hands the same one until a new frame)
        self._split_val: Tuple[np.ndarray, float] = (np.zeros((0, 2)), math.inf)
        # nav-gaze (nav_gaze.attach sets it): what a frame sees replaces the memory cell by cell where the frame really
        # saw the floor, not "everything nearer than its near edge" -- with the head turned or looking up, the near edge
        # straight ahead says nothing about the floor to the side, and the old rule forgot boxes there (twin 12-17)
        self.replace_seen = False
        self._seen_of = None
        self._seen_keys = np.zeros(0, np.int64)

    def _split(self, pts: np.ndarray) -> Tuple[np.ndarray, float]:
        """floor_split, once per frame (12-17: it ran again on every tick that saw the same frame)."""
        if pts is not self._split_of:
            self._split_val, self._split_of = floor_split(pts), pts
        return self._split_val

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
            stamp, pts = got[0], got[1]
            obs, near = got[2] if len(got) > 2 else self._split(pts)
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
            seen = self._seen(pts, o) if self.replace_seen and o is not None else None
            if o is not None:
                self._remember(obs, o, now, near, seen)
        else:
            seen = None
        if o is not None and len(self._mem):
            keep = now - self._mem_t <= FLOOR_MEMORY_S
            self._mem, self._mem_t = self._mem[keep], self._mem_t[keep]
            if len(self._mem):
                mem = _from_odom(self._mem, o)
                if fresh and seen is not None:  # (nav-gaze) the memory goes where this frame saw the floor
                    mem = mem[~np.isin(_cell_keys(self._mem), seen)]
                elif fresh:  # what the camera sees now replaces the memory there
                    mem = mem[mem[:, 0] < self.stats.near_x]
                out = np.vstack([out, mem]) if len(out) else mem
        if len(out):
            self.stats.seen += 1
        self.stats.ms.append((time.perf_counter() - t0) * 1e3)
        return out

    def _seen(self, pts: np.ndarray, o: Pose) -> np.ndarray:
        """The odom cells (keys) this frame saw the floor or something low in, within the floor region (once a frame)."""
        if pts is not self._seen_of:
            p = np.asarray(pts, float)
            keep = (p[:, 0] > 0.0) & (p[:, 0] < FLOOR_REACH) & (np.abs(p[:, 1]) < FLOOR_SIDE) & (p[:, 2] < FLOOR_BAND[1]) \
                if len(p) else np.zeros(0, bool)
            self._seen_keys = np.unique(_cell_keys(_to_odom(p[keep, :2], o))) if keep.any() else np.zeros(0, np.int64)
            self._seen_of = pts
        return self._seen_keys

    def _remember(self, obs: np.ndarray, o: Pose, now: float, near: float, seen: Optional[np.ndarray] = None) -> None:
        if len(self._mem):  # forget what's now in view (seen again below if still there)
            if seen is not None:
                keep = ~np.isin(_cell_keys(self._mem), seen)
            else:
                mem = _from_odom(self._mem, o)
                keep = mem[:, 0] < near
            self._mem, self._mem_t = self._mem[keep], self._mem_t[keep]
        if len(obs):
            self._mem = np.vstack([self._mem, _to_odom(obs, o)])[-MEMORY_MAX:]
            self._mem_t = np.r_[self._mem_t, np.full(len(obs), now)][-MEMORY_MAX:]


# --- sources ------------------------------------------------------------------------------------------------------------
def robot_source(frames: Callable[[], object], clock: Callable[[], float] = time.monotonic,
                 stride: int = FLOOR_STRIDE, worker: bool = True) -> Callable[[], Optional[FloorFrame]]:
    """The robot's: `frames()` -> perception.eyes.scene.HeadFrames (the head feed's newest depth + joints, as follow's
    tracker), lifted by table_eyes.head_points (the head FK at the frame's joints). Stamped when read (the feed's own
    stamp isn't passed through HeadFrames: the read time is late by the feed's latency, which only makes an obstacle
    look nearer).

    12-17 (the check's watch_ms p95 15.6 ms on the loaded Thor, the floor watch's lift the most of it): the lift and
    floor_split run once per new frame, and with `worker` (default) on a background thread at the watch's rate
    (LiftWorker), so a watch tick only picks up the newest result; a result older than FRAME_MAX_AGE is not used (the
    tick lifts inline then, as before)."""
    lift = _lifter(frames, clock, stride)
    return LiftWorker(lift, clock) if worker else lift


def _lifter(frames: Callable[[], object], clock: Callable[[], float], stride: int) -> Callable[[], Optional[FloorFrame]]:
    from roplay.runtime.navigation.table_eyes import head_points

    last = {"depth": None, "out": None}

    def read() -> Optional[FloorFrame]:
        f = frames()
        if f is None:
            return None
        depth = f.depths[0]
        if depth is not last["depth"]:  # (the array itself, not its id: a freed frame's id can come back)
            stamp = clock()
            pts, _ = head_points(f, max_range=FLOOR_REACH + 2.0, stride=stride)
            last["depth"], last["out"] = depth, (stamp, pts, floor_split(pts))
        return last["out"]
    return read


class LiftWorker:
    """A FloorFrame source that runs `read` (camera read + lift + split) on its own thread every `period` while the
    watch reads it, and hands the newest result to the watch tick. Nothing changes in what the watch sees: a result
    older than `max_age` on the driver's clock (a starved thread, the first read, after an idle stop) is replaced by an
    inline `read` on the tick, exactly the old path; the watch's own FRAME_MAX_AGE check still applies to the frame.
    The thread stops after `idle_s` without a read (parked: no CPU) and starts again on the next one."""

    def __init__(self, read: Callable[[], Optional[FloorFrame]], clock: Callable[[], float] = time.monotonic,
                 period: float = WORKER_PERIOD, idle_s: float = WORKER_IDLE_S, max_age: float = FRAME_MAX_AGE):
        import threading

        self.read_fn, self.clock, self.period, self.idle_s, self.max_age = read, clock, period, idle_s, max_age
        self._read_lock = threading.Lock()  # one read at a time (the lifter's cache, the camera)
        self._state = threading.Lock()
        self._latest: Optional[FloorFrame] = None
        self._polled = time.monotonic()
        self._thread: Optional[threading.Thread] = None
        self.inline = 0  # ticks that read inline (tests, stats)
        self.errors = 0

    def _read(self) -> Optional[FloorFrame]:
        with self._read_lock:
            got = self.read_fn()
        with self._state:
            if got is not None and (self._latest is None or got[0] >= self._latest[0]):
                self._latest = got
        return got

    def _run(self) -> None:
        import threading

        ev = threading.Event()
        while True:
            with self._state:
                if time.monotonic() - self._polled > self.idle_s:
                    self._thread = None
                    return
            try:
                self._read()
            except Exception:  # noqa: BLE001 -- a failed read is a missing frame (the tick reads inline then)
                self.errors += 1
            ev.wait(self.period)

    def __call__(self) -> Optional[FloorFrame]:
        import threading

        with self._state:
            self._polled = time.monotonic()
            got = self._latest
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="floor-lift", daemon=True)
                self._thread.start()
        if got is None or self.clock() - got[0] > self.max_age:
            self.inline += 1
            got = self._read()  # (raises as the old path did: FloorWatch counts it a missing frame)
        return got

    def stop(self) -> None:
        """Let the thread end now (tests): as if the watch went idle."""
        with self._state:
            self._polled = -math.inf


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
