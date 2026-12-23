"""Obstacle stop: is anything low in the strip the base is about to sweep?

Runs on every LiDAR sweep while the base moves (the twin's drive loop calls it; on the robot the
same check runs beside the vendor's navigation and calls stop). Noise handling:
- robot body removed, only 0.05-0.6 m above the floor within 3 m (`obstacles_2d`);
- an obstacle needs MIN_POINTS points in the strip, and its distance is a low quantile of them,
  not the single nearest point (one noisy point never stops the robot, and a flat face 4 cm past
  the dock spot doesn't look closer than it is);
- it must be seen in CONFIRM sweeps in a row before the base stops, and clear for CONFIRM sweeps
  before it goes again.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from roplay.embodiment.profile import EmbodimentProfile
from roplay.perception.lidar import obstacles_2d, scan_to_base
from roplay.robot.interface import LidarScan

# Guesses until the real base is measured (calibration visit).
DECEL = 0.5  # m/s^2 the base can brake at
STOP_MARGIN = 0.05  # m kept to anything on top of the braking distance
SIDE_MARGIN = 0.05  # m added to each side of the footprint
MIN_POINTS = 8
QUANTILE = 0.10
CONFIRM = 2
# A planned short base move (a stance's re-dock, GrabPlanner._fit_stop) that this watch would stop before its end (it
# stops for anything nearer than what is left of the leg: move_room < 0) ends short -- in the twin STOP_MARGIN short of
# what's in the way, ~5 cm short (12-16, fry carton: -1.6 cm of room, cut 5 cm short). Such a move is planned shorter,
# to where it leaves this much room: its end error (the twin's 2 mm + 3 % of the move: 3-5 mm at 1 sigma for a 3-10 cm
# re-dock) and the strip distance's sweep-to-sweep wobble (~1 cm on a flat face) then don't reach the edge. A move that
# already ends clear (room >= 0) is left as planned: 0-2 cm of room was never cut short in 26 mobile twin picks
# (12-16, 6 such re-docks) and cutting those lost needed steps (demo-2 tray push). Planning only: the stop is unchanged.
END_SPARE = 0.02
FOOTPRINT = (0.40, 0.39, 0.33)  # m from base_link to the front, back, sides (venue.ROBOT_RADIUS note)
# The laptop's Ethernet tether, where it leaves the robot (back-right corner) and rises to a pulley: seen on the robot
# 12-15 as a 13-17 point line at base_link x -0.40..-0.49, y -0.29..-0.36, 0.43-0.46 m above the floor, moving with
# the robot. Ignored only with ROPLAY_NAV_TETHER=1 (supervised tests on the cable); box = those points + 3-5 cm.
TETHER_BOX = ((-0.53, -0.37), (-0.40, -0.25), (0.35, 0.60))  # base_link x, y (m); height above the floor (m)


def tether_on(env=None) -> bool:
    import os

    return (env if env is not None else os.environ).get("ROPLAY_NAV_TETHER", "") == "1"


def drop_tether(points_base: np.ndarray, base_z: float, box=TETHER_BOX) -> np.ndarray:
    """base_link points minus those inside the tether box (heights from the floor: z + base_z)."""
    (x0, x1), (y0, y1), (z0, z1) = box
    z = points_base[:, 2] + base_z
    inside = (points_base[:, 0] >= x0) & (points_base[:, 0] <= x1) & (points_base[:, 1] >= y0) & \
        (points_base[:, 1] <= y1) & (z >= z0) & (z <= z1)
    return points_base[~inside]


# nav-goto2: the time from our stop to the wheels braking (smooth.LAT_CMD, fitted to both robot stops we have; goto2.py).
# The watch's stop band had none: at the vendor's 0.7 m/s that is 0.105 m the base covers before it brakes. Added in
# ObstacleWatch.update on top of the default band (stopping_distance itself stays as it was: the floor watch's reach,
# the gaze's speed cap and the floor scorecard are sized from it). ROPLAY_NAV_CLEAR=0: off
CMD_LATENCY = 0.15  # s


def cmd_latency(env=None) -> float:
    import os

    return 0.0 if (env if env is not None else os.environ).get("ROPLAY_NAV_CLEAR", "1") == "0" else CMD_LATENCY


def stopping_distance(speed: float, sweep_period: float = 0.1) -> float:
    """Braking distance + margin + what the base covers while the stop is being confirmed."""
    return speed * speed / (2 * DECEL) + STOP_MARGIN + speed * sweep_period * CONFIRM


def travel_to_contact(points: np.ndarray, direction: Sequence[float], footprint=FOOTPRINT,
                      side_margin: float = SIDE_MARGIN) -> np.ndarray:
    """How far the footprint box (base frame, widened by `side_margin` at the sides) can slide
    along unit `direction` before touching each point; inf = never touches it (or is already
    alongside, inside the side margin)."""
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    fx, bx, sy = footprint
    lo = np.array([-bx, -sy - side_margin])
    hi = np.array([fx, sy + side_margin])
    # the box moving +d hits p  <=>  the ray p - t*d enters the box (slab method)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo - points) / -d
        t2 = (hi - points) / -d
    tmin, tmax = np.minimum(t1, t2), np.maximum(t1, t2)
    for k in range(2):  # moving parallel to an axis: inside that slab or never
        if abs(d[k]) < 1e-12:
            inside = (points[:, k] >= lo[k]) & (points[:, k] <= hi[k])
            tmin[:, k] = np.where(inside, -np.inf, np.inf)
            tmax[:, k] = np.where(inside, np.inf, -np.inf)
    enter, leave = tmin.max(axis=1), tmax.min(axis=1)
    # a point already inside the widened box is alongside (in the side margin): driving on doesn't
    # bring it closer, so it doesn't count (a point inside the footprint itself was filtered as robot)
    hit = (enter <= leave) & (enter >= 0)
    return np.where(hit, enter, np.inf)


def strip_distance(obstacles: np.ndarray, direction: Sequence[float],
                   footprint=FOOTPRINT, side_margin: float = SIDE_MARGIN) -> Optional[float]:
    """How far the base can go along `direction` (base frame) before touching an obstacle, or
    None if nothing is in its way. Robust: MIN_POINTS needed, a low quantile of their distances."""
    if not len(obstacles):
        return None
    t = travel_to_contact(obstacles, direction, footprint, side_margin)
    t = t[np.isfinite(t)]
    if len(t) < MIN_POINTS:
        return None
    return float(np.quantile(t, QUANTILE))


def _in_frame(obstacles: np.ndarray, pose: Sequence[float]) -> np.ndarray:
    """Base-frame xy seen from the base moved by pose (dx, dy, dyaw) in that frame."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    q = obstacles - np.array([pose[0], pose[1]])
    return np.stack([c * q[:, 0] + s * q[:, 1], -s * q[:, 0] + c * q[:, 1]], axis=1)


def move_room(obstacles: np.ndarray, shift: Sequence[float], footprint=FOOTPRINT,
              side_margin: float = SIDE_MARGIN) -> float:
    """How much room (m) a short straight base move of `shift` (dx, dy, dyaw: the base frame now, the turn blended in
    on the way as the twin drives it) leaves this watch past its end, from the obstacles seen now (base frame,
    `ObstacleWatch.obstacles`): the strip distance along the move (`strip_distance`, the same robust quantile) less
    what is left of it, at the start (heading now) and at the end (heading then). < 0: the watch stops the base
    before the end (it stops for anything nearer than what is left of the leg); inf: nothing in the way."""
    obstacles = np.asarray(obstacles, float)
    dx, dy, dyaw = (float(v) for v in shift)
    length = math.hypot(dx, dy)
    if length < 1e-6 or not len(obstacles):
        return math.inf  # (a turn on the spot: the watch has no direction to check, as on the real drive)
    # only points the footprint (any heading) can meet along this line can be in either strip: the rest never touch it
    # (travel_to_contact: inf), so leaving them out changes no distance -- it only saves the time (~14k points a sweep)
    ux, uy = dx / length, dy / length
    reach = math.hypot(max(footprint[0], footprint[1]), footprint[2] + side_margin) + 1e-6
    near = (np.abs(-uy * obstacles[:, 0] + ux * obstacles[:, 1]) <= reach) & \
        (ux * obstacles[:, 0] + uy * obstacles[:, 1] >= -reach)
    obstacles = obstacles[near]
    room = math.inf
    for s in (0.0, 1.0):
        yaw = s * dyaw
        c, s_ = math.cos(yaw), math.sin(yaw)
        u = (c * dx + s_ * dy, -s_ * dx + c * dy)  # the move's direction seen from the base at that point
        d = strip_distance(_in_frame(obstacles, (s * dx, s * dy, yaw)), u, footprint, side_margin)
        if d is not None:
            room = min(room, d - (1.0 - s) * length)
    return room


def move_end(obstacles: np.ndarray, shift: Sequence[float], need: float = 0.0, keep: float = END_SPARE,
             iters: int = 3) -> Tuple[float, float]:
    """Where this watch lets a short base move of `shift` end (move_room): (fraction of the translation to plan, the
    room the full move leaves). 1.0: the whole move leaves at least `need` (0: it ends before anything the watch
    stops for). Less: the watch would stop it before its end, so it is planned shorter, to where `keep` (END_SPARE)
    is left (0.0: no step along it at all). The turn stays whole (the twin finishes it where it stops; the real base
    turns after the translation)."""
    room = move_room(obstacles, shift)
    if room >= need:
        return 1.0, room
    dx, dy, dyaw = (float(v) for v in shift)
    length = math.hypot(dx, dy)
    f, r = 1.0, room
    for _ in range(iters):  # shorten by the shortfall until the end keeps `keep` (the room grows as the leg shrinks)
        f = max(0.0, f - (keep - r) / length)
        if f * length < 1e-3:
            return 0.0, room
        r = move_room(obstacles, (f * dx, f * dy, dyaw))
        if r >= keep - 1e-4:
            return f, room
    return 0.0, room


@dataclass
class Verdict:
    stop: bool
    distance: Optional[float]  # to the nearest obstacle in the strip, m (None = nothing there)
    low: bool = False  # the nearest one came from `extra` alone (the head depth's floor watch: low, under the LiDARs)


class ObstacleWatch:
    def __init__(self, profile: EmbodimentProfile, base_z: float, tether: Optional[bool] = None):
        self.profile, self.base_z = profile, base_z
        self.tether = tether_on() if tether is None else tether
        # nav-doorway: the strip's side margin and the stop band, per watch (a squeeze sets smooth.SQUEEZE_SIDE and
        # smooth.tight_stopping_distance while it runs in the vendor's plain mode; the defaults are the module's)
        self.side_margin = SIDE_MARGIN
        self.stop_band = stopping_distance
        # nav-goto2: (points (N, 2), direction, side_margin) -> the distance ahead, or None; None: the straight strip
        # (strip_distance). go_to's normal_navi sets an arc along the measured turn while it drives (goto2.arc_distance)
        self.distance_fn = None
        self.band: Optional[Tuple[float, float]] = None  # nav-goto3: the heights watched (None: lidar.OBSTACLE_BAND);
        #   the vendor's plain mode (ROPLAY_NAV_PLAIN=1) sets the whole body's (smooth.BODY_BAND): its 3-D check is off
        self.reset()

    def reset(self) -> None:
        """New leg: forget past sightings."""
        self._seen = 0
        self._clear = 0
        self.stopped = False
        self.last_extra: Optional[float] = None
        self.last_obstacles: Optional[np.ndarray] = None

    def obstacles(self, scans: Sequence[LidarScan]) -> np.ndarray:
        pts = [scan_to_base(s, self.profile) for s in scans if len(s.points)]
        if not pts:
            return np.zeros((0, 2))
        allp = np.vstack(pts)
        if self.tether:
            allp = drop_tether(allp, self.base_z)
        if self.band is not None:
            return obstacles_2d(allp, self.base_z, self.band)
        return obstacles_2d(allp, self.base_z)

    def update(self, scans: Sequence[LidarScan], direction: Sequence[float], speed: float,
               remaining: float, extra: Optional[np.ndarray] = None, obstacles: Optional[np.ndarray] = None) -> Verdict:
        """One sweep. `direction`: where the base is heading (base frame), `speed` m/s,
        `remaining`: how far the base still means to go on this leg. Obstacles past the leg's end
        (e.g. the table being docked at) don't count. `extra`: more base-frame obstacle xy (the head
        depth's low ones, floor_watch.py), tested on their own (MIN_POINTS of their own) and fused: the
        nearer distance of the two counts. `obstacles`: the LiDAR obstacle points already made (nav-fix1:
        watch_accum's sweeps of the last 0.4 s) instead of from `scans`."""
        dist, low = None, False
        self.last_obstacles = None
        if math.hypot(*direction) > 0:
            # (nav-smooth: the vendor-footprint gap reuses them)
            self.last_obstacles = self.obstacles(scans) if obstacles is None else obstacles
            dist_of = self.distance_fn or strip_distance
            dist = dist_of(self.last_obstacles, direction, side_margin=self.side_margin)
            if extra is not None and len(extra):
                d2 = dist_of(np.asarray(extra, float)[:, :2], direction, side_margin=self.side_margin)
                self.last_extra = d2
                if d2 is not None and (dist is None or d2 < dist):
                    dist, low = d2, True
        band = self.stop_band(speed)
        if self.stop_band is stopping_distance:  # (nav-goto2: the command latency; the squeeze's band has its own)
            band += max(0.0, speed) * cmd_latency()
        limit = min(band, remaining) if not self.stopped else remaining
        blocked = dist is not None and dist < limit
        if blocked:
            self._seen, self._clear = self._seen + 1, 0
        else:
            self._clear, self._seen = self._clear + 1, 0
        if not self.stopped and self._seen >= CONFIRM:
            self.stopped = True
        elif self.stopped and self._clear >= CONFIRM:
            self.stopped = False
        return Verdict(self.stopped, dist, low)
