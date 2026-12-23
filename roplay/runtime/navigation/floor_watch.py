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
TF odom, smooth) for FLOOR_MEMORY_S and forgotten where a later frame shows the floor (FloorWatch doc).

**No phantoms** (nav-floor-scorecard 12-17, docs/research/floor_scorecard.md; scripts/floor_scorecard.py scores every
change on the robot's recordings and a rendered twin): heights are measured from the floor each frame shows
(`fit_floor`), not from the head model's z = 0, and the frame is lifted with the head's joints at its exposure
(`JointLog`, HEAD_LAG_S: the joints read with a frame are ~0.14 s late, which tilted the floor 5 deg while the head
moved).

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
from typing import Callable, Deque, Dict, Optional, Sequence, Tuple

import collections

import numpy as np

from roplay.perception.lidar import OBSTACLE_BAND
from roplay.runtime.navigation.places import Pose
from roplay.runtime.navigation.watch import FOOTPRINT, SIDE_MARGIN, stopping_distance
from roplay.runtime.g2.swallowed import swallowed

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


TILT_FIX = True  # heights measured from the floor the frame itself shows (fit_floor), not from z = 0 of the head model

# --- the floor each frame shows (nav-floor-scorecard 12-17: docs/research/floor_scorecard.md) -------------------------
# The head model's floor is off by a camera rotation (the joints' latency during a head move: up to 0.09 m per m in
# the 12-17 recordings; the static calibration: ~0.7 deg roll, the floor ~1 cm low) and the floor itself may tilt a
# little. Each frame's floor is fitted as a plane z = a + bx x + by y (base frame): RANSAC over the points a bounded
# camera error could put on the floor (FIT_MAX_TILT / FIT_MAX_OFF), refined by least squares with a ridge toward the
# model's own floor (FIT_PRIOR_SD): a frame that sees only a sliver of floor (a person filling the view) can't tilt the
# plane far, so it can't lift the floor it does see into the band (the 048ae91 line fit did: 12-18 run 140957).
FIT_REACH = 3.0  # m from base_link: floor candidates out to here (the far floor pins the tilt)
FIT_SIDE = 2.0  # m each side
FIT_MAX_TILT = 0.12  # rad (7 deg): a head mount / calibration off by up to 5 deg pitch and 2 deg roll (the sim card's
#                      extrinsic errors), the joints' residual latency (<= 0.02 m/m, 12-17) and a floor 1 deg off
FIT_MAX_OFF = 0.04  # m: the camera height's error (+ the floor's ~1 cm reading low)
FIT_TOL = (0.012, 0.004)  # m: inlier band a + b r^2 (the head depth's noise grows ~ r^2: 2 / 4 / 11 mm at 1 / 1.5 / 2 m)
FIT_HYP = 32  # RANSAC hypotheses (+ the model's floor itself)
FIT_SAMPLE = 1200  # candidates at most (an even subsample; 2500 fitted the same within 1 mm at +1 ms a frame)
FIT_MIN_PTS = 60  # candidates needed to fit at all (fewer: the model's floor)
FIT_GOOD = 150  # inliers for a fit to be relied on (fewer: a frame looking up -- the sim card's 5 deg head error read
#                 a 67-inlier fit 4 deg off): then only what stands clear of any floor the error allows counts, and the
#                 frame doesn't clear the memory
FIT_PRIOR_SD = (0.02, 0.03)  # m, m/m: the ridge toward the model's floor (offset, slopes)
FIT_POINT_SD = 0.01  # m: one point's noise in the ridge (scaled by its inlier band)
MEM_TALL = FLOOR_BAND[1]  # m: a thing whose column rises past the band (a person's legs, a table leg, a wall) is the
#                          LiDARs' -- seen now, not remembered (12-17 real card: the memory of a person who had walked
#                          off, kept while the head looked after them, held the robot and was driven over 5 s later)
FLOOR_CONTRA_MIN = 1  # floor points in a memory cell (and no obstacle point in it or next to it) to forget it there
#                      (12-17 real card: 3 kept a person who had walked off for the full FLOOR_MEMORY_S -- a 5 cm cell
#                      1.4 m out holds 1-2 points at stride 4; a box's own cells are protected by its points)


@dataclass
class FloorFit:
    """The floor's height under base_link x, y as one frame shows it."""
    a: float = 0.0
    bx: float = 0.0
    by: float = 0.0
    n: int = 0  # inliers
    ok: bool = False  # fitted (False: the model's floor, z = 0)
    why: str = ""

    def at(self, x, y) -> np.ndarray:
        return self.a + self.bx * np.asarray(x) + self.by * np.asarray(y)


def fit_floor(p: np.ndarray, seed: int = 0) -> FloorFit:
    """The floor plane of one frame's floor-frame points (module notes above)."""
    p = np.asarray(p, float)
    if not len(p):
        return FloorFit(why="no points")
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    r = np.hypot(x, y)
    tmax = math.tan(FIT_MAX_TILT)
    cand = (x > 0.2) & (r < FIT_REACH) & (np.abs(y) < FIT_SIDE) & (np.abs(z) < FIT_MAX_OFF + tmax * r + 0.02)
    c = p[cand]
    if len(c) < FIT_MIN_PTS:
        return FloorFit(n=len(c), why="little floor in view")
    if len(c) > FIT_SAMPLE:
        c = c[np.linspace(0, len(c) - 1, FIT_SAMPLE).astype(np.int64)]
    rc = np.hypot(c[:, 0], c[:, 1])
    tol = FIT_TOL[0] + FIT_TOL[1] * rc * rc
    rng = np.random.default_rng(seed + len(c))
    P = c[rng.integers(0, len(c), (FIT_HYP, 3))]
    A = np.concatenate([np.ones((FIT_HYP, 3, 1)), P[:, :, :2]], -1)
    good = np.abs(np.linalg.det(A)) > 1e-4
    hyp = np.zeros((1, 3))  # the model's own floor is a hypothesis too
    if good.any():
        hyp = np.vstack([hyp, np.linalg.solve(A[good], P[good][:, :, 2:3])[:, :, 0]])
    off_max = FIT_MAX_OFF + 0.2 * tmax  # (a is at base_link; the camera's foot is ~0.2 m ahead)
    hyp = hyp[(np.abs(hyp[:, 0]) <= off_max) & (np.hypot(hyp[:, 1], hyp[:, 2]) <= tmax)]
    res = c[None, :, 2] - (hyp[:, 0:1] + hyp[:, 1:2] * c[None, :, 0] + hyp[:, 2:3] * c[None, :, 1])
    coef = hyp[int(np.argmax((np.abs(res) < tol).sum(1)))]
    inl = np.abs(c[:, 2] - (coef[0] + coef[1] * c[:, 0] + coef[2] * c[:, 1])) < tol
    lam = np.array([1 / FIT_PRIOR_SD[0] ** 2, 1 / FIT_PRIOR_SD[1] ** 2, 1 / FIT_PRIOR_SD[1] ** 2])
    for _ in range(2):
        if inl.sum() < 3:
            break
        q, w = c[inl], (FIT_POINT_SD * tol[inl] / FIT_TOL[0]) ** -2
        Aq = np.c_[np.ones(len(q)), q[:, 0], q[:, 1]]
        coef = np.linalg.solve(Aq.T @ (Aq * w[:, None]) + np.diag(lam), Aq.T @ (q[:, 2] * w))
        inl = np.abs(c[:, 2] - (coef[0] + coef[1] * c[:, 0] + coef[2] * c[:, 1])) < tol
    a, bx, by = (float(v) for v in coef)
    s = math.hypot(bx, by)
    why = ""
    if s > tmax:
        bx, by, why = bx * tmax / s, by * tmax / s, "tilt capped"
    if abs(a) > off_max:
        a, why = math.copysign(off_max, a), "offset capped"
    return FloorFit(a, bx, by, int(inl.sum()), True, why)


class FloorView:
    """One frame's floor watch reading: the obstacle xy in the band ahead (speck-filtered), where the floor view starts
    ahead (`near`, inf: no floor straight ahead), the floor points' xy (what this frame shows is free, for the memory),
    the floor fit, and whether the frame may clear the memory (`trusted`). Unpacks as (obs, near), floor_split's old
    tuple."""

    __slots__ = ("obs", "near", "floor_xy", "fit", "trusted", "tall")

    def __init__(self, obs: np.ndarray, near: float, floor_xy: Optional[np.ndarray] = None,
                 fit: Optional[FloorFit] = None, trusted: bool = True, tall: Optional[np.ndarray] = None):
        self.obs, self.near, self.floor_xy, self.fit, self.trusted = obs, near, floor_xy, fit, trusted
        self.tall = np.zeros(len(obs), bool) if tall is None else tall  # obs points of a thing taller than MEM_TALL

    def __iter__(self):
        return iter((self.obs, self.near))

    def __len__(self) -> int:
        return 2

    def __getitem__(self, i):
        return (self.obs, self.near)[i]


CAM_PIVOT = (0.2, 0.0, 1.55)  # m, base x / y / over the floor: the head camera, crouched (1.45) .. upright (1.75), for
#                               a source that doesn't give its camera (the levelling's pivot: 0.3 m off moves a point
#                               ~2 cm at a 5 deg error)


def level(p: np.ndarray, fit: "FloorFit", cam: Optional[Sequence[float]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """(xy, height over the floor) of points read with the head model off by the small rotation the floor fit shows:
    rotated about the camera so the fitted floor is level (a 5 deg pitch error also puts a box 1.6 m out ~15 cm too
    far / near: the plane alone fixes only the heights), the height the distance from the fitted floor."""
    c = np.asarray(cam if cam is not None else CAM_PIVOT, float)
    n = np.array([-fit.bx, -fit.by, 1.0])
    n /= np.linalg.norm(n)
    h = (p[:, 2] - fit.at(p[:, 0], p[:, 1])) * n[2]
    k = np.cross(n, [0.0, 0.0, 1.0])  # the rotation taking n to z (Rodrigues)
    s_, c_ = float(np.linalg.norm(k)), float(n[2])
    if s_ < 1e-9:
        return p[:, :2], h
    k /= s_
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + s_ * K + (1 - c_) * K @ K
    q = (p - c) @ R.T + c
    return q[:, :2], h


def floor_split(points: np.ndarray, band: Tuple[float, float] = FLOOR_BAND, reach: float = FLOOR_REACH,
                side: float = FLOOR_SIDE, trusted: bool = True, cam: Optional[Sequence[float]] = None) -> FloorView:
    """One frame's floor-frame points -> FloorView: heights over the floor this frame shows (fit_floor), the points in
    the band ahead (speck-filtered), the near edge of the floor view straight ahead, the floor's xy."""
    p = np.asarray(points, float)
    if not len(p):
        return FloorView(np.zeros((0, 2)), math.inf, np.zeros((0, 2)), None, trusted)
    fit = fit_floor(p) if TILT_FIX else None
    if fit is not None and fit.ok:
        xy, h = level(p, fit, cam)
        p = np.c_[xy, h]
    ahead = (p[:, 0] > 0.0) & (p[:, 0] < reach) & (np.abs(p[:, 1]) < side)
    p = p[ahead]
    h = p[:, 2] if fit is None or fit.ok else p[:, 2] - fit.at(p[:, 0], p[:, 1])
    lo = band[0]
    if fit is not None and (not fit.ok or fit.n < FIT_GOOD):  # too little floor to know where it is: only what stands
        c = np.asarray(cam if cam is not None else CAM_PIVOT, float)  # clear of any floor the head's error allows
        lo = band[0] + FIT_MAX_OFF + math.tan(FIT_MAX_TILT) * np.hypot(p[:, 0] - c[0], p[:, 1] - c[1])
        trusted = False
    obs = speck_filter(p[(h > lo) & (h < band[1]), :2])
    flat = (h <= FLOOR_LEVEL) & (h > -FLOOR_LEVEL)
    floor = p[flat & (np.abs(p[:, 1]) < FOOTPRINT[2])]
    near = float(np.quantile(floor[:, 0], NEAR_Q)) if len(floor) else math.inf
    tall = np.zeros(len(obs), bool)
    hi = p[(h > MEM_TALL) & (h < 2.2), :2]  # columns that rise past the band: a person, a table, a wall
    if len(obs) and len(hi):
        k_hi = np.unique(_cell_keys(hi))
        k_hi = k_hi[np.unique(_cell_keys(hi), return_counts=True)[1] >= FLOOR_CELL_MIN]
        if len(k_hi):
            tall = np.isin(_cell_keys(obs), _near_keys_of(_near_keys_of(k_hi)))  # (2 cells: a shoe ahead of its leg)
    return FloorView(obs, near, p[flat, :2], fit, trusted, tall)


def _cell_keys(xy: np.ndarray, cell: float = FLOOR_CELL) -> np.ndarray:
    """One int64 per FLOOR_CELL cell of odom-frame xy."""
    ij = np.floor(np.asarray(xy, float).reshape(-1, 2) / cell).astype(np.int64) + (1 << 20)
    return (ij[:, 0] << 21) | ij[:, 1]


def _near_keys_of(k: np.ndarray) -> np.ndarray:
    """Cell keys and their 8 neighbours."""
    return np.unique((k[:, None] + (np.array([-1, 0, 1])[:, None] * (1 << 21) + np.array([-1, 0, 1])).ravel()).ravel())


def _near_keys(xy: np.ndarray, cell: float = FLOOR_CELL) -> np.ndarray:
    """The cells of `xy` and their 8 neighbours (keys)."""
    return _near_keys_of(np.unique(_cell_keys(xy, cell)))


def _to_odom(xy: np.ndarray, o: Pose) -> np.ndarray:
    c, s = math.cos(o[2]), math.sin(o[2])
    return xy @ np.array([[c, s], [-s, c]]) + (o[0], o[1])  # (a matmul: np.c_ was most of the memory's cost, 12-17)


def _from_odom(xy: np.ndarray, o: Pose) -> np.ndarray:
    c, s = math.cos(o[2]), math.sin(o[2])
    return (xy - (o[0], o[1])) @ np.array([[c, -s], [s, c]])


MEM_CELL_CAP = 8  # remembered points kept per FLOOR_CELL cell (the newest)


@dataclass
class FloorStats:
    frames: int = 0
    stale: int = 0  # ticks with no frame younger than FRAME_MAX_AGE
    seen: int = 0  # ticks with obstacle points (now or remembered)
    near_x: float = math.inf  # the last frame's near edge (m ahead of base_link)
    ms: Deque[float] = field(default_factory=lambda: collections.deque(maxlen=500))
    fits: int = 0  # frames whose floor was fitted (else the model's floor)
    untrusted: int = 0  # frames that didn't clear the memory (the head moving with no exposure joints)
    fit_log: Deque[Tuple[float, float, float]] = field(default_factory=lambda: collections.deque(maxlen=300))

    def calib(self) -> Optional[Dict[str, float]]:
        """The floor's self-calibration over the last fitted frames: median offset (m) and slopes (m/m) vs the model's
        floor (logged in the summaries: a steady offset / roll here is the head model's own error)."""
        if not self.fit_log:
            return None
        a = np.array(self.fit_log)
        return {"n": len(a), "offset_m": round(float(np.median(a[:, 0])), 4), "slope_x": round(float(np.median(a[:, 1])), 4),
                "slope_y": round(float(np.median(a[:, 2])), 4), "fits": self.fits, "untrusted": self.untrusted}


class FloorWatch:
    """The head depth's low-obstacle points for the LiDAR watch. `source()` -> FloorFrame or None (no frame yet);
    `odom()` -> the odometry pose (None: no memory across the blind zone, said in `why_not()`); `clock` the driver's.

    The memory (`replace_seen`, default since nav-floor-scorecard): every low obstacle point seen is kept in the odometry
    frame (MEM_CELL_CAP newest per cell) for FLOOR_MEMORY_S -- handed on once a second frame saw something at that spot
    (a depth-noise blob of one frame never outlives its frame), not for a thing taller than the band (MEM_TALL: the
    LiDARs') -- and forgotten where a later frame shows the floor (at least
    FLOOR_CONTRA_MIN floor points in its cell, no obstacle point in it or next to it): a box under the view's near edge or
    beside a turned head stays; a phantom of one frame, a box taken away, a person who walked on go as soon as the floor
    there is seen again. replace_seen False: the old rule (remembered only nearer than the frame's near edge)."""

    def __init__(self, source: Callable[[], Optional[FloorFrame]], odom: Optional[Callable[[], Optional[Pose]]] = None,
                 clock: Callable[[], float] = time.monotonic, max_age: float = FRAME_MAX_AGE):
        self.source, self.odom, self.clock, self.max_age = source, odom, clock, max_age
        self.stats = FloorStats()
        self._mem = np.zeros((0, 2))  # odom-frame xy
        self._mem_t = np.zeros(0)
        self._mem_ok = np.zeros(0, bool)  # confirmed: seen in two frames (or more) at that spot
        self._last_stamp = -math.inf
        self._split_of = None  # the points array the cached split is of (a source hands the same one until a new frame)
        self._split_val: FloorView = FloorView(np.zeros((0, 2)), math.inf)
        self._remembered_of = None  # the view last put into the memory (once per frame)
        self._prev_keys = np.zeros(0, np.int64)  # the last frame's obstacle cells and their neighbours (odom)
        self._now_ok = np.zeros(0, bool)  # this frame's obstacle points seen at that spot by an earlier frame too
        self.replace_seen = True
        # nav-lowbox: called once per new trusted frame with (now, odom pose, FloorView) -- seen_sweep's seen-clear cells
        self.on_view: Optional[Callable[[float, Pose, "FloorView"], None]] = None

    def _split(self, pts: np.ndarray) -> FloorView:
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
        remembered ones."""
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
            view = got[2] if len(got) > 2 else self._split(pts)
            if not isinstance(view, FloorView):  # (a source's own (obs, near))
                view = FloorView(np.asarray(view[0], float).reshape(-1, 2), float(view[1]))
            obs, near = view.obs, view.near
            age = max(0.0, now - stamp)
            d = np.asarray(direction, float)
            n = float(np.hypot(*d))
            if n > 0 and len(obs):
                obs = obs - d / n * speed * age  # the base drove on since the frame
            new = stamp > self._last_stamp
            if new:
                self.stats.frames += 1
                self._last_stamp = stamp
                if view.fit is not None and view.fit.ok:
                    self.stats.fits += 1
                    self.stats.fit_log.append((view.fit.a, view.fit.bx, view.fit.by))
                if not view.trusted:
                    self.stats.untrusted += 1
            self.stats.near_x = near
            out = obs
            if o is not None:
                if self.replace_seen:
                    if new or view is not self._remembered_of:  # (once per frame: a source may hand the same points again)
                        self._confirm(obs, o)
                        self._remember_view(view, obs, o, now)
                        self._remembered_of = view
                        if self.on_view is not None and view.trusted:  # nav-lowbox: the seen-clear cells (seen_sweep)
                            try:
                                self.on_view(now, o, view)
                            except Exception as swx:  # noqa: BLE001 -- an observer never takes the watch down
                                swallowed("floor watch: on_view observer", swx, logger="roplay.nav")
                    if len(obs) and len(self._now_ok) == len(obs):
                        out = obs[self._now_ok]  # (a blob of one frame -- depth noise, a reflection -- isn't handed on)
                else:
                    self._remember(obs, o, now, near)
        if o is not None and len(self._mem):
            keep = now - self._mem_t <= FLOOR_MEMORY_S
            self._mem, self._mem_t, self._mem_ok = self._mem[keep], self._mem_t[keep], self._mem_ok[keep]
            if len(self._mem):
                mem = _from_odom(self._mem, o)
                if not self.replace_seen and fresh:  # (old rule) what the camera sees now replaces the memory there
                    mem = mem[mem[:, 0] < self.stats.near_x]
                if self.replace_seen:  # this frame's points + the confirmed memory (seen in two frames at least)
                    mem = mem[self._mem_ok]
                    out = np.vstack([out, mem]) if len(out) else mem
                else:
                    out = np.vstack([out, mem]) if len(out) else mem
        if len(out):
            self.stats.seen += 1
        self.stats.ms.append((time.perf_counter() - t0) * 1e3)
        return out

    def _confirm(self, obs: np.ndarray, o: Pose) -> None:
        """Which of this frame's obstacle points an earlier frame saw at that spot too (its cell or the next: the last
        frame's points, the memory's); the floor watch hands on only those (12-17 sim card: single-frame blobs of a
        glossy floor's short returns). Costs one frame's delay on a new thing (~0.1 s at the lift's 10 Hz: 3 cm at
        0.3 m/s; the stop's STOP_MARGIN is 5 cm)."""
        if not len(obs):
            self._now_ok, self._prev_keys = np.zeros(0, bool), np.zeros(0, np.int64)
            return
        k = _cell_keys(_to_odom(obs, o))
        known = self._prev_keys
        if len(self._mem):
            known = np.union1d(known, _near_keys_of(np.unique(_cell_keys(self._mem))))
        self._now_ok = np.isin(k, known)
        self._prev_keys = _near_keys_of(np.unique(k))

    def _remember_view(self, view: FloorView, obs: np.ndarray, o: Pose, now: float) -> None:
        """Forget the remembered points this frame contradicts (floor seen in their cell, nothing low in or next to it),
        then remember this frame's obstacle points (MEM_CELL_CAP newest per cell)."""
        if len(self._mem) and view.trusted and view.floor_xy is not None and len(view.floor_xy):
            fk, cnt = np.unique(_cell_keys(_to_odom(view.floor_xy, o)), return_counts=True)
            fk = fk[cnt >= FLOOR_CONTRA_MIN]
            if len(obs):
                fk = fk[~np.isin(fk, _near_keys(_to_odom(obs, o)))]
            keep = ~np.isin(_cell_keys(self._mem), fk)
            self._mem, self._mem_t, self._mem_ok = self._mem[keep], self._mem_t[keep], self._mem_ok[keep]
        if len(obs) and view.tall is not None and view.tall.any():
            obs = obs[~view.tall]  # (a tall thing is the LiDARs': seen now, not remembered)
        if len(obs):
            new = _to_odom(obs, o)
            ok_new = np.zeros(len(new), bool)
            if len(self._mem):  # a spot seen again (this cell or the next) is confirmed, both the old and the new points
                k_old, k_new = _cell_keys(self._mem), _cell_keys(new)
                ok_new = np.isin(k_new, _near_keys_of(np.unique(k_old)))
                self._mem_ok = self._mem_ok | np.isin(k_old, _near_keys_of(np.unique(k_new)))
            mem = np.vstack([self._mem, new])
            mt = np.r_[self._mem_t, np.full(len(obs), now)]
            mok = np.r_[self._mem_ok, ok_new]
            k = _cell_keys(mem)
            order = np.lexsort((-mt, k))  # by cell, the newest first
            ks = k[order]
            first = np.r_[True, ks[1:] != ks[:-1]]
            idx = np.arange(len(ks))
            rank = idx - np.maximum.accumulate(np.where(first, idx, 0))
            sel = np.sort(order[rank < MEM_CELL_CAP])
            self._mem, self._mem_t, self._mem_ok = mem[sel][-MEMORY_MAX:], mt[sel][-MEMORY_MAX:], mok[sel][-MEMORY_MAX:]

    def _remember(self, obs: np.ndarray, o: Pose, now: float, near: float) -> None:
        """(replace_seen False) forget what's now in view (nearer than the near edge is kept), remember this frame's."""
        if len(self._mem):
            keep = _from_odom(self._mem, o)[:, 0] < near
            self._mem, self._mem_t = self._mem[keep], self._mem_t[keep]
        if len(obs):
            self._mem = np.vstack([self._mem, _to_odom(obs, o)])[-MEMORY_MAX:]
            self._mem_t = np.r_[self._mem_t, np.full(len(obs), now)][-MEMORY_MAX:]
        self._mem_ok = np.ones(len(self._mem), bool)  # (the old rule: no confirmation)


# --- the head's joints at the frame's exposure (nav-floor-scorecard) --------------------------------------------------
# 12-17 recordings: the floor's tilt in a frame follows the head's pitch rate (-0.95 correlation): the joints read with
# a frame are ~0.14 s newer than its exposure (best fit 0.12-0.14 s on two runs; floor_card / floor_scorecard.md). At
# nav-gaze's 0.6 rad/s that is a 5 deg pitch error (the floor 2-9 cm "high" at 1-1.6 m) and a yaw error that puts an
# obstacle 10-15 cm to the side. A source that logs the head's joints (JointLog: head_feed.DepthFeed samples it at every
# read) hands each frame the joints at its exposure (`exposure_joints` on the HeadFrames); the lift uses those.
HEAD_LAG_S = 0.14  # s
HEAD_PITCH_J, HEAD_YAW_J = "idx13_head_joint3", "idx11_head_joint1"
HEAD_MOVING = 0.5  # rad/s: a head faster than this with no exposure joints -> the frame doesn't clear the memory


class JointLog:
    """The head's (pitch, yaw) over the last ~2 s, sampled at each read; `at(t)` interpolates (None outside the log)."""

    def __init__(self, keep: int = 256):
        self.t: Deque[float] = collections.deque(maxlen=keep)
        self.q: Deque[Tuple[float, float]] = collections.deque(maxlen=keep)

    def add(self, t: float, pitch: float, yaw: float) -> None:
        if self.t and t <= self.t[-1]:
            if t == self.t[-1]:
                self.q[-1] = (float(pitch), float(yaw))
            return
        self.t.append(float(t))
        self.q.append((float(pitch), float(yaw)))

    def add_joints(self, t: float, joints: Dict[str, float]) -> None:
        if joints and HEAD_PITCH_J in joints and HEAD_YAW_J in joints:
            self.add(t, joints[HEAD_PITCH_J], joints[HEAD_YAW_J])

    def at(self, t: float, slack: float = 0.05) -> Optional[Tuple[float, float]]:
        if not self.t or t < self.t[0] - slack or t > self.t[-1] + slack:
            return None
        ts = np.fromiter(self.t, float)
        q = np.array(self.q)
        return float(np.interp(t, ts, q[:, 0])), float(np.interp(t, ts, q[:, 1]))

    def rate(self, t: float, half: float = 0.1) -> Optional[float]:
        """rad/s of the head (the larger of pitch and yaw) round t."""
        a, b = self.at(t - half, slack=half), self.at(t + half, slack=half)
        if a is None or b is None:
            return None
        return max(abs(b[0] - a[0]), abs(b[1] - a[1])) / (2 * half)


def camera_xyz(f) -> Optional[np.ndarray]:
    """The head depth camera's position (base x / y, height over the floor) at a HeadFrames' joints (the floor
    levelling's pivot), or None."""
    try:
        from roplay.perception.camera import depth_reading
        from roplay.perception.eyes.scene import _Robot

        R = _Robot.get()
        return depth_reading(R.P, R.geo, "head_depth", f.joints).T[:3, 3] + [0.0, 0.0, R.base_z]
    except Exception:  # noqa: BLE001 -- the default pivot (CAM_PIVOT)
        return None


def exposure_frames(f):
    """`f` (a HeadFrames) with the joints at its exposure when its source logged them (`exposure_joints`), else as is;
    and whether they were."""
    ej = getattr(f, "exposure_joints", None)
    if not ej:
        return f, False
    from roplay.perception.eyes.scene import HeadFrames

    return HeadFrames(f.color, f.depths, ej, getattr(f, "name", ""), getattr(f, "twin", False)), True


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
            fe, fixed = exposure_frames(f)
            rate = getattr(f, "head_rate", None)
            pts, _ = head_points(fe, max_range=FLOOR_REACH + 2.0, stride=stride)
            trusted = fixed or rate is None or rate < HEAD_MOVING
            last["depth"], last["out"] = depth, (stamp, pts, floor_split(pts, trusted=trusted, cam=camera_xyz(fe)))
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


__all__ = ["DRIVE_HEAD_PITCH", "FLOOR_BAND", "FLOOR_ENV", "FLOOR_REACH", "HEAD_LAG_S", "FloorFit", "FloorView",
           "FloorWatch", "JointLog", "attach", "exposure_frames", "fit_floor", "floor_on", "floor_split", "robot_source",
           "speck_filter", "twin_source"]
