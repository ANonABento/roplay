"""The LiDAR guard of the base driver: the watch on live sweeps for every drive (split out of real_nav.py, which
re-exports it)."""

from __future__ import annotations

import time
from typing import Callable, Optional, Sequence, Tuple

import numpy as np

from roplay.runtime.navigation.real_nav_settings import BARE_KTH, TURN_SWEEP_R
from roplay.runtime.navigation.real_nav_pose import Budget


class LidarGuard:
    """Our `watch.ObstacleWatch` on live LiDAR beside a base motion. `scans()` -> the newest sweeps (LidarScan list,
    sensor frame); `check(direction, speed, remaining)` -> Verdict (and its ms in the budget)."""

    def __init__(self, scans: Callable[[], Sequence], profile, base_z: float, budget: Budget):
        from roplay.runtime.navigation.watch import ObstacleWatch

        self.scans, self.budget = scans, budget
        self.watch = ObstacleWatch(profile, base_z)
        self.last_distance: Optional[float] = None
        self.last_low = False  # the last check's nearest obstacle was the floor watch's alone (a low one)
        self.empty = 0
        self.floor = None  # nav4: floor_watch.FloorWatch (the head depth's low obstacles), fused into every check
        self.last_floor: Optional[np.ndarray] = None  # nav5: the last check's floor points (base frame xy), for the costmap
        self.last_direction: Tuple[float, float] = (1.0, 0.0)
        self.last_extra_pts = None
        self.accum = None  # nav-fix1: watch_accum.SweepAccum (ROPLAY_NAV_WATCH_ACCUM=1): the sweeps of the last 0.4 s

    def ready(self) -> Optional[str]:
        got = self.scans()
        return None if got else "no LiDAR sweep: our obstacle watch can't run"

    def reset(self) -> None:
        self.watch.reset()

    def turn_blocked(self) -> Optional[float]:
        """Before a turn on the spot: the distance of the nearest obstacle point inside the footprint's turning circle
        (TURN_SWEEP_R, outside the footprint itself), or None (room to turn). MIN_POINTS needed, as the watch."""
        from roplay.runtime.navigation.watch import FOOTPRINT, MIN_POINTS

        t0 = time.perf_counter()
        pts = self.watch.obstacles(self.scans() or [])
        self.budget.add("turn_check_ms", (time.perf_counter() - t0) * 1e3)
        if not len(pts):
            return None
        r = np.hypot(pts[:, 0], pts[:, 1])
        f, b, sd = FOOTPRINT
        inside = (pts[:, 0] < f) & (pts[:, 0] > -b) & (np.abs(pts[:, 1]) < sd)
        near = r[(r < TURN_SWEEP_R) & ~inside]
        return float(np.quantile(near, 0.1)) if len(near) >= MIN_POINTS else None

    def turn_points(self) -> np.ndarray:
        """nav-follow2: the obstacle points a turn could sweep into, base frame xy: the LiDARs' (the watch's band) and
        the floor watch's last low ones."""
        t0 = time.perf_counter()
        pts = self.watch.obstacles(self.scans() or [])
        # the floor watch asked now (its newest frame + its memory, aged out), not `last_floor`: that is the last
        # *forward* check's snapshot, and with the base turning on the spot (no forward check) it stayed forever --
        # 12-18 clear_r1b: 12 s of 'turn' holds (47-59 s) on low points seen ahead at 46 s, the person at the robot's
        # left-rear out of the head's reach the whole time -> 'searching'
        fl = None
        if self.floor is not None:
            try:
                fl = self.floor.obstacles((1.0, 0.0), 0.0)
            except Exception:  # noqa: BLE001 -- no floor frame: the LiDAR's points alone
                fl = None
        if fl is not None and len(fl):
            f2 = np.asarray(fl, float).reshape(-1, 2)[:, :2]
            pts = np.vstack([pts, f2]) if len(pts) else f2
        self.budget.add("turn_check_ms", (time.perf_counter() - t0) * 1e3)
        return pts

    def check(self, direction: Tuple[float, float], speed: float, remaining: float):
        t0 = time.perf_counter()
        sc = self.scans()
        if not sc:
            self.empty += 1
        extra = None
        if self.floor is not None:
            t1 = time.perf_counter()
            extra = self.floor.obstacles(direction, speed)
            self.last_floor = extra
            self.budget.add("floor_watch_ms", (time.perf_counter() - t1) * 1e3)
        obs = self.accum.merge(sc or [], self.watch) if self.accum is not None else None
        v = self.watch.update(sc or [], direction, speed, remaining, extra, obstacles=obs)
        self.budget.add("watch_ms", (time.perf_counter() - t0) * 1e3)
        self.last_distance, self.last_low = v.distance, v.low
        self.last_direction, self.last_extra_pts = direction, extra
        return v

    def bare_gap(self) -> Optional[float]:
        """nav-smooth: the last check's distance ahead for the bare footprint (no side margin) by a near order statistic
        (the BARE_KTH-th nearest of at least MIN_POINTS contacts, not the watch's 10 % quantile: along a wall met at an
        angle the quantile reads 10-20 cm long): what the vendor's smart-mode hold sees -- a door jamb inside our 5 cm side
        margin doesn't hold it, a wall's nearest corner does. None: nothing in the way."""
        from roplay.runtime.navigation.watch import MIN_POINTS, travel_to_contact

        obs = self.watch.last_obstacles
        if obs is None:
            return self.last_distance
        pts = [obs] if len(obs) else []
        ex = self.last_extra_pts
        best = None
        for p in pts + ([np.asarray(ex, float)[:, :2]] if ex is not None and len(ex) else []):
            t = travel_to_contact(p, self.last_direction, side_margin=0.0)
            t = t[np.isfinite(t)]
            if len(t) >= MIN_POINTS:
                d = float(np.partition(t, BARE_KTH)[BARE_KTH])
                best = d if best is None else min(best, d)
        return best

    def what(self) -> str:
        """What the last check saw, in words for the person (user 12-15: say what blocks the way)."""
        return "something low" if self.last_low else "something"

    def costmap_points(self) -> Tuple[np.ndarray, np.ndarray]:
        """nav5: the newest sweeps for the replanning core's costmap, base frame xy: (obstacle points: explore's
        OBST_BAND -- what the base or its carried arms could touch, the robot's own box removed --, the other returns:
        free-space evidence). Within costmap.COSTMAP_RANGE."""
        from roplay.perception.lidar import SELF_BOX, scan_to_base
        from roplay.runtime.navigation.costmap import COSTMAP_RANGE
        from roplay.runtime.navigation.explore import OBST_BAND
        from roplay.runtime.navigation.watch import drop_tether

        w = self.watch
        pts = [scan_to_base(sc, w.profile) for sc in (self.scans() or []) if len(sc.points)]
        if not pts:
            return np.zeros((0, 2)), np.zeros((0, 2))
        p = np.vstack(pts)
        if w.tether:
            p = drop_tether(p, w.base_z)
        p = p[~((np.abs(p[:, 0]) < SELF_BOX[0]) & (np.abs(p[:, 1]) < SELF_BOX[1]))]
        h = p[:, 2] + w.base_z
        r = np.hypot(p[:, 0], p[:, 1])
        obst = (h > OBST_BAND[0]) & (h < OBST_BAND[1]) & (r < COSTMAP_RANGE)
        return p[obst, :2], p[~obst, :2]

    def held_points(self, distance: Optional[float], direction: Tuple[float, float] = (1.0, 0.0)) -> np.ndarray:
        """nav5: the obstacle points (LiDAR and floor) in the strip near a hit: what held the drive (the ladder marks
        them)."""
        from roplay.runtime.navigation.replan import strip_points

        pts = self.watch.obstacles(self.scans() or [])
        if self.last_floor is not None and len(self.last_floor):
            pts = np.vstack([pts, np.asarray(self.last_floor, float)[:, :2]])
        return strip_points(pts, distance, direction)
