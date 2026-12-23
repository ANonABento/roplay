"""Explore by itself: frontier exploration on a live 2-D occupancy grid, driven through `real_nav` (user 12-15: "does the
automatic map use lidar to figure out where to go? Not just a circle right?").

    ex = Explorer(driver, scans, profile, base_z, bound=(-5, 5, -5, 5))
    res = ex.run(cancel)          # spin, frontiers until none is left (or the bound / time budget), home

**The grid** (`OccGrid`): ours, from both Mid-360 sweeps and the map pose (the vendor's live map, if the GDK hands it
out while `start_mapping` runs, is a robot-day check: `vendor_grid`). Log-odds per GRID_RES cell. Each sweep:
- points in the base frame (profile mounts) -> the map frame with the pose **at the sweep's stamp** (interpolated in
  the pose history: at 0.5 rad/s a 0.1 s stale pose smears a wall 5 m away by 25 cm);
- a point OBST_BAND over the floor is an obstacle hit (what the base or its arms could touch; a lintel over the
  door isn't), a floor point is free-space evidence only;
- per AZ_BIN of azimuth round each sensor, the ray is free up to the nearest obstacle hit in that bin (or the farthest
  point of any kind), within MAP_RANGE; then the hits are marked occupied (hits win over free in one sweep);
- the base's own footprint is free (it stands there; the LiDARs can't see under it);
- an overhang cell (hit above OVERHANG_Z in STICKY_HITS sweeps, never below) stays occupied: a level ray passing
  under a table top doesn't clear the top.

**A frontier** = known-free cells next to unknown ones, 8-connected clusters of at least FRONTIER_MIN_M. For each:
- its goal = the cluster cell nearest its centroid, moved to the nearest cell the base can stand on (clearance from
  occupied cells over INFLATE, known free, reachable from the base);
- its gain = unknown area within GAIN_R of the cluster's centroid (m^2, an integral image: O(1) per frontier);
- its cost = the travel distance on the grid (one Dijkstra from the base per cycle: scipy's csgraph, with a soft
  extra cost near obstacles, SOFT_COST up to SOFT_R);
- pick the best gain / (cost + COST0); the current target is kept unless another beats it by HYSTERESIS.
A goal reached whose frontier stays (an unobservable gap: behind a sofa) or that the drive couldn't reach is
blacklisted within BLACKLIST_R.

**The drive** (`driver.drive_path`): velocity mode at our ceiling under every real_nav rule (dead-man, gate, LiDAR
watch, watchdog). On the way, `abort` ends the leg once the target's unknown area is mostly seen (GAIN_DONE), so the
robot doesn't drive to a frontier that has stopped being one -- but only where the base may turn (TURN_CLEAR): the next
leg starts with a turn on the spot (twin 12-15: a leg cut short beside a table's corner turned into it). A driver without velocity mode may be given legs by
`normal_navi` instead (`leg_mode="navi"`, supervised only: the vendor's 0.7 m/s).

**The end**: no reachable frontier worth GAIN_MIN, the time budget, or the bound (cells outside it are walls). Then
home on the grid's own path, facing home's yaw. Per planning cycle ms are kept (`budget`).
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from roplay.runtime.navigation.places import Pose, wrap
from roplay.runtime.g2.swallowed import swallowed

# --- the grid ---------------------------------------------------------------------------------------------------------
GRID_RES = 0.05  # m per cell (the vendor map's resolution, fake_vendor.GRID / the 12-08 map)
L_HIT, L_MISS = 0.85, -0.40  # log-odds per hit / per free pass (a hit outweighs two misses: a thin leg isn't erased)
L_MIN, L_MAX = -2.0, 3.5  # clamps (a door that opens later can still flip)
OCC_T, FREE_T = 0.6, -0.6  # occupied above / known free below
STICKY_HITS = 3  # sweeps with an overhang hit in a cell: occupied for the rest of the session, whatever passes under it
OVERHANG_Z = 0.50  # m over the floor: a hit above this with none below it in the cell is an overhang (a table top: a
#                    near-level ray from the 0.33 m LiDARs passes under it and would carve it free; the robot is 1.8 m
#                    tall. Twin 12-15: without it, turns clipped a table top's edge. A wall or a door jamb is hit low
#                    too, so its range-noise spill stays plain log-odds and a doorway stays open)
OBST_BAND = (0.05, 1.80)  # m over the floor: an obstacle hit (base top + carried arms ~1.8 m; the 2.05 m lintel isn't)
FLOOR_BAND = 0.05  # m: a point this low is the floor (free-space evidence)
AZ_BIN = math.radians(1.0)  # rad, the azimuth bins a sweep is carved in (the twin's ray spacing)
MAP_RANGE = 6.0  # m: rays carved this far (Mid-360 range sigma 2 cm; a 0.5 deg pose error is 5 cm here)
SELF_FREE = (0.40, 0.39, 0.33)  # m front, back, side: the base's footprint, free where it stands (watch.FOOTPRINT)
POSE_INTERP_MAX_S = 0.25  # s: a sweep stamped further than this from any pose sample uses the newest pose

# --- planning ---------------------------------------------------------------------------------------------------------
INFLATE = 0.42  # m clearance from occupied cells for the base's centre to drive past (the footprint's half-width 0.33
#                 + the watch's side margin 0.05 + 4 cm of grid and pose error)
TURN_CLEAR = 0.58  # m clearance where the base turns on the spot (path vertices, goals, home): the footprint's corners
#                    sweep 0.52 m (hypot(0.40, 0.33)) + 6 cm (twin 12-15: at 0.45 every contact was a turn at a corner)
SOFT_R = 0.90  # m: closer than this to an obstacle costs extra (paths keep to the middle of doorways and gaps)
SOFT_COST = 3.0  # extra cost per metre at the obstacle-side edge of INFLATE, falling to 0 at SOFT_R
UNKNOWN_CLEAR = 0.15  # m: a standing cell keeps this far from unknown cells (the watch sees them as it goes)
FRONTIER_MIN_M = 0.30  # m: a frontier shorter than this is noise (a gap between chair legs)
GAIN_R = 1.5  # m round a frontier's centroid where unknown area counts as its gain
GAIN_MIN = 0.4  # m^2: a frontier worth less than this isn't driven to (exploration ends when none is left)
GAIN_DONE = 0.25  # the target's gain fell under this fraction of what it was: seen on the way (the leg ends)
COST0 = 1.0  # m added to every travel cost (a frontier right beside the base isn't infinitely attractive)
HYSTERESIS = 1.3  # another frontier must score this many times the current target's to replace it
BLACKLIST_R = 0.6  # m round a goal given up on: no frontier goal there again
REACHED = 0.25  # m: at a goal; a frontier still there is unobservable from here (blacklisted)
ABORT_CHECK_S = 0.5  # s between two "seen yet?" checks of the target while driving
MAX_FAILS = 6  # drives that failed (blocked, no route) before exploration ends
LEG_MAX_M = 3.0  # m: a long path is driven in legs of at most this (the plan is redone with what was seen)
BACKOFF_M = 0.25  # m reversed after a blocked drive (the stopping strip 0.155 m at 0.3 m/s + 0.1)
APPROACH_M = 0.25  # m: a goal is driven into straight from this far behind it, facing it (a table's stand spot)
ROUTE_SNAP_M = 0.15  # m: a route ending further than this from where it was asked to (the nearest reachable cell) fails
SPIN_STEPS = 3  # turns of 360/SPIN_STEPS deg at the start (each a drive_path turn: the vendor mode's own limits)

# --- budgets ------------------------------------------------------------------------------------------------------------
BUDGET_S = 600.0  # s: one exploration's time budget (twin house: ~4 min)


# --- frames -------------------------------------------------------------------------------------------------------------
def to_map(points_base: np.ndarray, pose: Pose) -> np.ndarray:
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.c_[pose[0] + c * points_base[:, 0] - s * points_base[:, 1],
                 pose[1] + s * points_base[:, 0] + c * points_base[:, 1]]


class PoseHistory:
    """Recent map poses with their clock times: the pose at a sweep's stamp (interpolated)."""

    def __init__(self, keep: int = 64):
        self.t: List[float] = []
        self.p: List[Pose] = []
        self.keep = keep
        self.lock = threading.Lock()

    def add(self, t: float, pose: Pose) -> None:
        with self.lock:
            if self.t and t <= self.t[-1]:
                return
            self.t.append(t)
            self.p.append(pose)
            if len(self.t) > self.keep:
                del self.t[0], self.p[0]

    def at(self, t: float) -> Optional[Pose]:
        with self.lock:
            if not self.t:
                return None
            i = int(np.searchsorted(self.t, t))
            if i <= 0:
                return self.p[0] if self.t[0] - t <= POSE_INTERP_MAX_S else None
            if i >= len(self.t):
                return self.p[-1] if t - self.t[-1] <= POSE_INTERP_MAX_S else None
            t0, t1 = self.t[i - 1], self.t[i]
            a, b = self.p[i - 1], self.p[i]
        f = (t - t0) / max(t1 - t0, 1e-9)
        return a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), wrap(a[2] + f * wrap(b[2] - a[2]))


# --- the occupancy grid ---------------------------------------------------------------------------------------------------
class OccGrid:
    """Log-odds occupancy over the bound (x0, x1, y0, y1) in the map frame. Cell (i, j): x = x0 + (i + .5) res."""

    def __init__(self, bound: Tuple[float, float, float, float], res: float = GRID_RES):
        self.bound, self.res = bound, res
        self.x0, self.y0 = bound[0], bound[2]
        self.shape = (int(math.ceil((bound[1] - bound[0]) / res)), int(math.ceil((bound[3] - bound[2]) / res)))
        self.L = np.zeros(self.shape, np.float32)
        self.hi = np.zeros(self.shape, np.uint8)  # sweeps with a hit over OVERHANG_Z
        self.lo = np.zeros(self.shape, np.uint8)  # ... under it
        self.lock = threading.Lock()
        self.sweeps = 0

    # cells <-> metres
    def cell(self, xy: np.ndarray) -> np.ndarray:
        return np.floor((np.asarray(xy, float) - [self.x0, self.y0]) / self.res).astype(np.int64)

    def centre(self, ij) -> np.ndarray:
        return (np.asarray(ij, float) + 0.5) * self.res + [self.x0, self.y0]

    def inside(self, ij: np.ndarray) -> np.ndarray:
        return (ij[..., 0] >= 0) & (ij[..., 0] < self.shape[0]) & (ij[..., 1] >= 0) & (ij[..., 1] < self.shape[1])

    def _flat(self, ij: np.ndarray) -> np.ndarray:
        ij = ij[self.inside(ij)]
        return np.unique(ij[:, 0] * self.shape[1] + ij[:, 1])

    def integrate(self, origin: Tuple[float, float], pts_map: np.ndarray, heights: np.ndarray) -> None:
        """One sensor's sweep: its origin (map xy), its points (map xy) and their heights over the floor."""
        if not len(pts_map):
            return
        d = pts_map - origin
        rho = np.hypot(d[:, 0], d[:, 1])
        near = rho < MAP_RANGE
        d, rho, pts, h = d[near], rho[near], pts_map[near], heights[near]
        obst = (h > OBST_BAND[0]) & (h < OBST_BAND[1])
        nb = int(round(2 * math.pi / AZ_BIN))
        b = ((np.arctan2(d[:, 1], d[:, 0]) + math.pi) / AZ_BIN).astype(np.int64) % nb
        end = np.zeros(nb)
        np.maximum.at(end, b, rho)  # farthest return of any kind per bin ...
        o_min = np.full(nb, np.inf)
        np.minimum.at(o_min, b[obst], rho[obst])  # ... cut at the nearest obstacle hit
        end = np.where(np.isfinite(o_min), o_min - self.res, end)
        ang = (np.arange(nb) + 0.5) * AZ_BIN - math.pi
        steps = np.arange(0.0, MAP_RANGE, self.res * 0.5)
        live = end > 0
        S = steps[None, :]
        keep = S < end[live, None]
        fx = origin[0] + np.cos(ang[live])[:, None] * S
        fy = origin[1] + np.sin(ang[live])[:, None] * S
        free = self._flat(self.cell(np.c_[fx[keep], fy[keep]]))
        occ = self._flat(self.cell(pts[obst]))
        high = h[obst] > OVERHANG_Z
        occ_hi = self._flat(self.cell(pts[obst][high]))
        occ_lo = self._flat(self.cell(pts[obst][~high]))
        with self.lock:
            flat = self.L.reshape(-1)
            flat[free] = np.maximum(L_MIN, flat[free] + L_MISS)
            flat[occ] = np.minimum(L_MAX, flat[occ] + L_HIT)
            for arr, cells in ((self.hi, occ_hi), (self.lo, occ_lo)):
                a = arr.reshape(-1)
                a[cells] = np.minimum(255, a[cells].astype(np.int32) + 1).astype(np.uint8)
            self.sweeps += 1

    def clear_footprint(self, pose: Pose, footprint=SELF_FREE) -> None:
        f, b, s = footprint
        u, v = np.meshgrid(np.arange(-b, f, self.res / 2), np.arange(-s, s, self.res / 2), indexing="ij")
        cells = self._flat(self.cell(to_map(np.c_[u.ravel(), v.ravel()], pose)))
        with self.lock:
            flat = self.L.reshape(-1)
            flat[cells] = np.minimum(flat[cells], FREE_T - 0.1)
            self.hi.reshape(-1)[cells] = 0
            self.lo.reshape(-1)[cells] = 0

    def snapshot(self) -> np.ndarray:
        """The log-odds, with overhang cells (STICKY_HITS) at L_MAX."""
        with self.lock:
            L = self.L.copy()
            L[(self.hi >= STICKY_HITS) & (self.lo == 0)] = L_MAX
            return L

    def classes(self, L: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(free, occupied, unknown) masks; the bound's edge cells count as occupied (the room bound)."""
        L = self.snapshot() if L is None else L
        occ = L > OCC_T
        free = L < FREE_T
        occ[[0, -1], :] = True
        occ[:, [0, -1]] = True
        free &= ~occ
        return free, occ, ~(free | occ)

    def known_area(self) -> Dict[str, float]:
        free, occ, unk = self.classes()
        a = self.res ** 2
        return {"free_m2": float(free.sum() * a), "occupied_m2": float(occ.sum() * a), "unknown_m2": float(unk.sum() * a)}

    def to_dict(self, stride: int = 2) -> Dict[str, Any]:
        """For the console / a JSON log: classes at res x stride (0 unknown, 1 free, 2 occupied), row-major x."""
        free, occ, _ = self.classes()
        cls = np.zeros(self.shape, np.uint8)
        cls[free] = 1
        cls[occ] = 2
        sub = cls[::stride, ::stride]
        return {"origin": [self.x0, self.y0], "res": self.res * stride, "shape": list(sub.shape),
                "cells": "".join("0123"[int(v)] for v in sub.ravel())}


class MapBuilder:
    """Feeds the grid from the LiDARs at their rate, on its own thread: the newest sweep pair, each with the pose at
    its stamp. `on_pose(pose)` hooks (the landmark scheduler) get every pose it used."""

    def __init__(self, grid: OccGrid, scans: Callable[[], Sequence], pose: Callable[[], Optional[Pose]],
                 profile, base_z: float, clock: Callable[[], float] = time.monotonic,
                 wait: Optional[Callable[[threading.Event, float], bool]] = None, period: float = 0.1,
                 stamps_on_clock: bool = True):
        from roplay.perception.lidar import mount_transform

        self.grid, self.scans, self.pose, self.base_z, self.clock = grid, scans, pose, base_z, clock
        self.period, self.stamps_on_clock = period, stamps_on_clock
        self._wait = wait or (lambda ev, s: ev.wait(s))
        self.T = {n: mount_transform(profile, n) for n in profile.lidars}
        self.hist = PoseHistory()
        self.on_pose: List[Callable[[Pose], None]] = []
        self.ms: List[float] = []
        self._seen: Dict[str, float] = {}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "MapBuilder":
        self._thread = threading.Thread(target=self._run, name="explore-map", daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2.0)

    def _run(self) -> None:
        while not self._wait(self._stop, self.period / 2):
            try:
                self.update()
            except Exception as swx:  # noqa: BLE001 -- a bad sweep is skipped; the drive's own watch is what stops the base
                swallowed("explore: map update (pose / sweeps)", swx, logger="roplay.nav")

    def update(self) -> int:
        """Read the pose and the newest sweeps once; integrate the new ones. The number integrated."""
        p = self.pose()
        now = self.clock()
        if p is not None:
            self.hist.add(now, p)
            for f in self.on_pose:
                f(p)
        n = 0
        for sc in self.scans():
            if self._seen.get(sc.name) == sc.stamp:
                continue
            self._seen[sc.name] = sc.stamp
            at = self.hist.at(sc.stamp) if self.stamps_on_clock else (p if p is not None else None)
            if at is None:
                continue
            t0 = time.perf_counter()
            T = self.T[sc.name]
            pb = sc.points.astype(np.float64) @ T[:3, :3].T + T[:3, 3]
            h = pb[:, 2] + self.base_z
            self.grid.integrate(tuple(to_map(T[None, :2, 3], at)[0]), to_map(pb, at), h)
            self.ms.append((time.perf_counter() - t0) * 1e3)
            n += 1
        if p is not None:
            self.grid.clear_footprint(p)
        return n


# --- frontiers and the plan ------------------------------------------------------------------------------------------------
@dataclass
class Frontier:
    goal: Tuple[float, float]
    centroid: Tuple[float, float]
    size_m: float
    gain: float  # m^2 unknown near it
    cost: float  # m to drive
    score: float
    cells: int


@dataclass
class Plan:
    frontiers: List[Frontier]
    target: Optional[Frontier]
    path: Optional[List[Tuple[float, float]]]
    ms: float
    why: str = ""


class Planner:
    """Frontiers, their scores and the path to the best, on a grid snapshot (pure: no I/O)."""

    def __init__(self, grid: OccGrid):
        self.grid = grid
        self.blacklist: List[Tuple[float, float]] = []
        self.turn_ok: Optional[np.ndarray] = None

    def _costs(self, free: np.ndarray, occ: np.ndarray, unk: np.ndarray, start_ij):
        """Dijkstra from the start over standable cells: (dist m per cell, predecessor, standable mask)."""
        res = self.grid.res
        clear = ndimage.distance_transform_edt(~occ) * res
        unk_clear = ndimage.distance_transform_edt(~unk) * res
        stand = free & (clear > INFLATE) & (unk_clear > UNKNOWN_CLEAR)
        sx, sy = start_ij
        r = int(math.ceil(INFLATE / res)) + 1
        stand[max(0, sx - r):sx + r + 1, max(0, sy - r):sy + r + 1] |= free[max(0, sx - r):sx + r + 1,
                                                                             max(0, sy - r):sy + r + 1] & (
            clear[max(0, sx - r):sx + r + 1, max(0, sy - r):sy + r + 1] > INFLATE * 0.8)  # the base's own spot
        stand[sx, sy] = True
        soft = soft_cost(clear, INFLATE)
        D, pred, idx, nodes = grid_dijkstra(stand, soft, (sx, sy), res)
        self.turn_ok = stand & (clear > TURN_CLEAR)
        return D, pred, idx, nodes, stand

    def plan(self, pose: Pose, current: Optional[Frontier] = None) -> Plan:
        t0 = time.perf_counter()
        g = self.grid
        free, occ, unk = g.classes()
        start = tuple(int(v) for v in g.cell(np.array(pose[:2])))
        if not g.inside(np.array(start)):
            return Plan([], None, None, (time.perf_counter() - t0) * 1e3, "the base is outside the bound")
        D, pred, idx, (ii, jj), stand = self._costs(free, occ, unk, start)
        reach = np.isfinite(D)
        # frontier cells: free next to unknown (4-neighbours)
        unk_nb = ndimage.binary_dilation(unk, structure=ndimage.generate_binary_structure(2, 1))
        fr = free & unk_nb
        lab, k = ndimage.label(fr, structure=np.ones((3, 3)))
        out: List[Frontier] = []
        if k:
            sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, k + 1))
            cents = ndimage.center_of_mass(fr, lab, np.arange(1, k + 1))
            # nearest reachable cell the base can turn on, to any point (each goal is moved onto one)
            goal_ok = reach & self.turn_ok
            _, near_idx = ndimage.distance_transform_edt(~(goal_ok if goal_ok.any() else reach), return_indices=True)
            integ = np.pad(unk.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
            r = int(round(GAIN_R / g.res))
            for c in range(k):
                if sizes[c] * g.res < FRONTIER_MIN_M:
                    continue
                cells = np.argwhere(lab == c + 1)
                cen = np.array(cents[c])
                pick = cells[np.argmin(((cells - cen) ** 2).sum(1))]
                gi, gj = near_idx[0][tuple(pick)], near_idx[1][tuple(pick)]
                if not reach[gi, gj]:
                    continue
                goal = tuple(g.centre((gi, gj)))
                if any(math.dist(goal, b) < BLACKLIST_R for b in self.blacklist):
                    continue
                ci, cj = int(round(cen[0])), int(round(cen[1]))
                a0, a1 = max(0, ci - r), min(g.shape[0], ci + r + 1)
                b0, b1 = max(0, cj - r), min(g.shape[1], cj + r + 1)
                gain = float(integ[a1, b1] - integ[a0, b1] - integ[a1, b0] + integ[a0, b0]) * g.res ** 2
                if gain < GAIN_MIN:
                    continue
                cost = float(D[gi, gj])
                out.append(Frontier(goal, tuple(g.centre(cen)), float(sizes[c] * g.res), gain, cost,
                                    gain / (cost + COST0), int(sizes[c])))
        out.sort(key=lambda f: -f.score)
        target = out[0] if out else None
        if current is not None and target is not None:
            same = next((f for f in out if math.dist(f.goal, current.goal) < BLACKLIST_R), None)
            if same is not None and target.score < HYSTERESIS * same.score:
                target = same
        path = self.path_to(target.goal, D, pred, idx, (ii, jj), stand) if target is not None else None
        return Plan(out, target, path, (time.perf_counter() - t0) * 1e3, "" if target else "no frontier left")

    def path_to(self, goal_xy, D, pred, idx, nodes, stand) -> Optional[List[Tuple[float, float]]]:
        g = self.grid
        gi, gj = (int(v) for v in g.cell(np.array(goal_xy)))
        if not (0 <= gi < g.shape[0] and 0 <= gj < g.shape[1]) or not np.isfinite(D[gi, gj]):
            return None
        ii, jj = nodes
        k = int(idx[gi, gj])
        cells = []
        while k >= 0:
            cells.append((ii[k], jj[k]))
            k = int(pred[k])
        cells.reverse()
        return shorten([tuple(g.centre(c)) for c in cells], stand, g, self.turn_ok)

    def route(self, pose: Pose, goal_xy: Tuple[float, float]) -> Optional[List[Tuple[float, float]]]:
        """The grid path from the base to a point (home), or None."""
        g = self.grid
        free, occ, unk = g.classes()
        start = tuple(int(v) for v in g.cell(np.array(pose[:2])))
        D, pred, idx, nodes, stand = self._costs(free, occ, unk, start)
        gi, gj = (int(v) for v in g.cell(np.array(goal_xy)))
        if not g.inside(np.array([gi, gj])):
            return None
        if not np.isfinite(D[gi, gj]):  # the exact cell may sit in the inflation: the nearest reachable one
            reach = np.isfinite(D)
            _, near = ndimage.distance_transform_edt(~reach, return_indices=True)
            gi, gj = int(near[0][gi, gj]), int(near[1][gi, gj])
        path = self.path_to(tuple(g.centre((gi, gj))), D, pred, idx, nodes, stand)
        if path is not None and math.dist(path[-1], goal_xy) <= ROUTE_SNAP_M:
            path[-1] = tuple(goal_xy)  # (else it ends at the nearest reachable cell: the caller sees how far off)
        return path


def soft_cost(clear: np.ndarray, inflate: float = INFLATE) -> np.ndarray:
    """Per-cell cost factor: 1 in the open, up to 1 + SOFT_COST at `inflate` from an obstacle (paths keep to the
    middle of doorways and gaps)."""
    return 1.0 + SOFT_COST * np.clip((SOFT_R - clear) / (SOFT_R - inflate), 0.0, 1.0)


def grid_dijkstra(stand: np.ndarray, soft: np.ndarray, root_ij: Tuple[int, int], res: float):
    """Dijkstra over the 8-connected standable cells (no corner cutting), each step weighted by the mean `soft` of its
    two cells, from `root_ij` (which must be standable). Returns (D: cost per cell, inf where unreached; pred: the
    predecessor of each node toward the root; idx: node index per cell, -1 off the graph; nodes: (ii, jj))."""
    nx, ny = stand.shape
    idx = np.full(stand.shape, -1, np.int64)
    ii, jj = np.nonzero(stand)
    idx[ii, jj] = np.arange(len(ii))
    rows, cols, w = [], [], []
    for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
        a_i, a_j = ii, jj
        b_i, b_j = ii + di, jj + dj
        ok = (b_i >= 0) & (b_i < nx) & (b_j >= 0) & (b_j < ny)
        a_i, a_j, b_i, b_j = a_i[ok], a_j[ok], b_i[ok], b_j[ok]
        ok = stand[b_i, b_j]
        if di and dj:  # no corner cutting
            ok &= stand[a_i + di, a_j] & stand[a_i, a_j + dj]
        a_i, a_j, b_i, b_j = a_i[ok], a_j[ok], b_i[ok], b_j[ok]
        step = res * math.hypot(di, dj)
        cost = step * 0.5 * (soft[a_i, a_j] + soft[b_i, b_j])
        rows += [idx[a_i, a_j], idx[b_i, b_j]]
        cols += [idx[b_i, b_j], idx[a_i, a_j]]
        w += [cost, cost]
    n = len(ii)
    G = csr_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    dist, pred = dijkstra(G, directed=True, indices=int(idx[root_ij[0], root_ij[1]]), return_predecessors=True)
    D = np.full(stand.shape, np.inf)
    D[ii, jj] = dist
    return D, pred, idx, (ii, jj)


def shorten(path: List[Tuple[float, float]], stand: np.ndarray, g: OccGrid,
            turn_ok: Optional[np.ndarray] = None) -> List[Tuple[float, float]]:
    """Straight legs where the line between two path points stays on standable cells (fewer corners to turn at). A
    corner (a kept vertex) goes where the base can turn (`turn_ok`) whenever some vertex there joins up."""
    if len(path) <= 2:
        return path

    def turnable(p) -> bool:
        if turn_ok is None:
            return True
        ij = g.cell(np.array(p))
        return bool(turn_ok[ij[0], ij[1]])
    out = [path[0]]
    i, last = 0, len(path) - 1
    while i < last:
        j = last
        fallback = None
        while j > i + 1:
            if _line_ok(path[i], path[j], stand, g):
                if j == last or turnable(path[j]):
                    break
                fallback = j if fallback is None else fallback
            j -= 1
        if j == i + 1 and fallback is not None and not turnable(path[j]):
            j = fallback  # nowhere to turn joins up (a doorway): the longest straight leg
        out.append(path[j])
        i = j
    return out


def _line_ok(a, b, stand: np.ndarray, g: OccGrid) -> bool:
    n = int(math.dist(a, b) / (g.res * 0.5)) + 2
    xy = np.c_[np.linspace(a[0], b[0], n), np.linspace(a[1], b[1], n)]
    ij = g.cell(xy)
    if not np.all(g.inside(ij)):
        return False
    return bool(np.all(stand[ij[:, 0], ij[:, 1]]))


def clip_path(path: List[Tuple[float, float]], max_m: float) -> List[Tuple[float, float]]:
    """The first max_m metres of a path."""
    out, left = [path[0]], max_m
    for a, b in zip(path[:-1], path[1:]):
        d = math.dist(a, b)
        if d >= left:
            t = left / max(d, 1e-9)
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
            return out
        out.append(b)
        left -= d
    return out


# --- the explorer ------------------------------------------------------------------------------------------------------------
@dataclass
class ExploreResult:
    status: str  # done (no frontier left) / budget / stopped / failed
    why: str
    t: float
    legs: int
    travelled: float
    home_off: Optional[float]
    plan_ms: List[float] = field(default_factory=list)
    integrate_ms: List[float] = field(default_factory=list)
    events: List[str] = field(default_factory=list)


class Explorer:
    """Frontier exploration with a RealNavDriver-like driver (`pose()`, `drive_path(path, cancel, goal_yaw, abort)`).
    `scans()`: the LiDAR sweeps (LidarScan list, sensor frame); `bound`: the room bound in the map frame."""

    def __init__(self, driver, scans: Callable[[], Sequence], profile, base_z: float,
                 bound: Tuple[float, float, float, float], budget_s: float = BUDGET_S,
                 clock: Callable[[], float] = time.monotonic,
                 wait: Optional[Callable[[threading.Event, float], bool]] = None,
                 home: Optional[Pose] = None, log: Callable[[str], None] = print, stamps_on_clock: bool = True):
        self.driver, self.clock, self.log, self.budget_s = driver, clock, log, budget_s
        self._wait = wait or (lambda ev, s: ev.wait(s))
        self.grid = OccGrid(bound)
        self.planner = Planner(self.grid)
        self.builder = MapBuilder(self.grid, scans, self._pose, profile, base_z, clock, self._wait,
                                  stamps_on_clock=stamps_on_clock)
        self.home = home
        self.events: List[str] = []
        self.last_plan: Optional[Plan] = None
        self.plan_ms: List[float] = []
        self.travelled = 0.0

    def _pose(self) -> Optional[Pose]:
        try:
            return self.driver.pose()
        except ValueError:
            return None

    def _note(self, s: str) -> None:
        self.events.append(s)
        self.log(f"[explore] {s}")

    def _settle(self, cancel: threading.Event) -> None:
        """Let the map builder take the sweeps of where the base now stands."""
        for _ in range(3):
            self._wait(cancel, self.builder.period)
            self.builder.update()

    def _spin(self, cancel: threading.Event) -> Optional[str]:
        p = self._pose()
        if p is None:
            return "no map pose"
        for k in range(1, SPIN_STEPS + 1):
            r = self.driver.drive_path([p[:2]], cancel, goal_yaw=wrap(p[2] + 2 * math.pi * k / SPIN_STEPS))
            if r.status != "done":
                return f"{r.status}: {r.why}"
        return None

    def run(self, cancel: threading.Event) -> ExploreResult:
        t0 = self.clock()
        p0 = self._pose()
        if p0 is None:
            return ExploreResult("failed", "no map pose: not localised", 0.0, 0, 0.0, None)
        home = self.home or p0
        self.builder.start()
        legs, fails, current = 0, 0, None
        status, why = "done", ""
        try:
            self._settle(cancel)
            if (w := self._spin(cancel)) is not None:
                return self._end("stopped" if cancel.is_set() else "failed", f"the first look round: {w}", t0, legs,
                                 home, cancel, go_home=False)
            while True:
                if cancel.is_set():
                    status, why = "stopped", "cancelled"
                    break
                if self.clock() - t0 > self.budget_s:
                    status, why = "budget", f"the time budget ({self.budget_s:.0f} s) is used up"
                    break
                p = self._pose()
                if p is None:
                    status, why = "failed", "lost the map pose"
                    break
                plan = self.planner.plan(p, current)
                self.last_plan = plan
                self.plan_ms.append(plan.ms)
                if plan.target is None or plan.path is None:
                    status, why = "done", plan.why or "no reachable frontier left"
                    break
                tgt = plan.target
                if math.dist(p[:2], tgt.goal) < REACHED:
                    self._note(f"at ({tgt.goal[0]:.2f}, {tgt.goal[1]:.2f}) and its frontier stays: unobservable")
                    self.planner.blacklist.append(tgt.goal)
                    current = None
                    continue
                leg = clip_path(plan.path, LEG_MAX_M)
                self._note(f"plan {plan.ms:.0f} ms: {len(plan.frontiers)} frontiers, to ({tgt.goal[0]:.2f}, "
                           f"{tgt.goal[1]:.2f}) gain {tgt.gain:.1f} m^2 cost {tgt.cost:.1f} m, leg {len(leg)} points")
                gain0, last_check = tgt.gain, [self.clock()]

                def abort(pose: Pose, tgt=tgt, gain0=gain0, last_check=last_check) -> Optional[str]:
                    now = self.clock()
                    if now - last_check[0] < ABORT_CHECK_S or not self._can_turn(pose):
                        return None  # (the next leg starts with a turn: a leg ends only where the base can turn)
                    last_check[0] = now
                    left = self._gain_at(tgt.centroid)
                    return f"seen on the way ({left:.1f} of {gain0:.1f} m^2 unknown left)" if left < GAIN_DONE * gain0 \
                        else None

                r = self.driver.drive_path(leg, cancel, None, abort)
                legs += 1
                q = self._pose()
                if q is not None:
                    self.travelled += math.dist(p[:2], q[:2])
                if r.status in ("done", "replan"):
                    current = tgt if r.status == "done" and math.dist(leg[-1], tgt.goal) > REACHED else None
                    continue
                if r.status in ("stopped", "refused") or cancel.is_set():
                    status, why = ("stopped" if r.status == "stopped" else "failed"), f"drive {r.status}: {r.why}"
                    break
                fails += 1
                self.planner.blacklist.append(tgt.goal)
                self._note(f"drive {r.status} ({r.why}): frontier at ({tgt.goal[0]:.2f}, {tgt.goal[1]:.2f}) given up")
                self._unstick(r, cancel)
                current = None
                if fails >= MAX_FAILS:
                    status, why = "failed", f"{fails} drives failed"
                    break
            return self._end(status, why, t0, legs, home, cancel, go_home=status != "stopped")
        finally:
            self.builder.close()

    def _unstick(self, r, cancel: threading.Event) -> None:
        """After a drive ended blocked (something just ahead): back off BACKOFF_M, so the next plan isn't blocked too."""
        if r.status == "blocked" and hasattr(self.driver, "back_off"):
            b = self.driver.back_off(BACKOFF_M, cancel)
            self._note(f"back off: {b.status} ({b.why})")

    def _can_turn(self, pose: Pose) -> bool:
        """Is the base where the last plan said it may turn on the spot (Planner.turn_ok)?"""
        ok = self.planner.turn_ok
        if ok is None:
            return True
        ij = self.grid.cell(np.array(pose[:2]))
        return bool(self.grid.inside(ij)) and bool(ok[ij[0], ij[1]])

    def _gain_at(self, centroid: Tuple[float, float]) -> float:
        _, _, unk = self.grid.classes()
        ij = self.grid.cell(np.array(centroid))
        r = int(round(GAIN_R / self.grid.res))
        sub = unk[max(0, ij[0] - r):ij[0] + r + 1, max(0, ij[1] - r):ij[1] + r + 1]
        return float(sub.sum()) * self.grid.res ** 2

    def _end(self, status: str, why: str, t0: float, legs: int, home: Pose, cancel: threading.Event,
             go_home: bool) -> ExploreResult:
        self._note(f"exploration {status}: {why}")
        home_off = None
        if go_home:
            for _ in range(3):  # a long way home is driven in legs too (re-planned with what is seen)
                p = self._pose()
                if p is None:
                    break
                path = self.planner.route(p, home[:2])
                if path is None:
                    self._note("no route home on the grid")
                    break
                r = self.driver.drive_path(path, cancel, home[2])
                q = self._pose()
                if q is not None:
                    self.travelled += math.dist(p[:2], q[:2])
                if r.status != "done":
                    self._note(f"the way home: {r.status} ({r.why})")
                    if r.status in ("stopped", "refused"):
                        break
                    self._unstick(r, cancel)
                    continue
                break
            q = self._pose()
            home_off = math.dist(q[:2], home[:2]) if q is not None else None
        return ExploreResult(status, why, self.clock() - t0, legs, self.travelled, home_off, list(self.plan_ms),
                             list(self.builder.ms), self.events)


class GridNav:
    """Go to a map pose on our grid by velocity: the grid route, then `drive_path` to it facing the pose's yaw,
    re-planned up to `tries` times (a leg the watch stopped, a route the grid changed). find's drives, the way home."""

    def __init__(self, planner: Planner, driver, tries: int = 3):
        self.planner, self.driver, self.tries = planner, driver, tries

    def go(self, goal: Pose, cancel: threading.Event) -> str:
        status = "failed"
        for _ in range(self.tries):
            if cancel.is_set():
                return "stopped"
            try:
                p = self.driver.pose()
            except ValueError:
                return "failed"
            # a stand spot close to a table (0.46 m: places.STANDOFF) has no room to turn: route to a spot APPROACH_M
            # behind it, turn there, and drive the last bit straight in, already facing the goal's yaw
            pre = (goal[0] - APPROACH_M * math.cos(goal[2]), goal[1] - APPROACH_M * math.sin(goal[2]))
            path = self.planner.route(p, pre)
            if path is None or math.dist(path[-1], pre) > ROUTE_SNAP_M:  # (ends short of the approach spot: not gone)
                return "no route"
            r = self.driver.drive_path(path + [tuple(goal[:2])], cancel, goal[2])
            status = r.status
            if status in ("done", "stopped", "refused"):
                return status
            if status == "blocked" and hasattr(self.driver, "back_off"):
                self.driver.back_off(BACKOFF_M, cancel)
        return status


def standable(grid: OccGrid, clearance: float = TURN_CLEAR) -> Callable[[Pose], bool]:
    """A test on the grid as it is now: may the base stand (and turn) at this pose? (landmark stand spots)"""
    free, occ, _ = grid.classes()
    clear = ndimage.distance_transform_edt(~occ) * grid.res

    def ok(p: Pose) -> bool:
        ij = grid.cell(np.array(p[:2]))
        return bool(grid.inside(ij)) and bool(free[ij[0], ij[1]]) and float(clear[ij[0], ij[1]]) > clearance
    return ok


def vendor_grid(vendor) -> Optional[np.ndarray]:
    """The vendor's live occupancy grid while mapping, if `Map.get_map(id).grid_map` carries cell data (GUESS: a
    nav_msgs-like `.data`, -1 unknown / 0..100). None when it doesn't (then our own grid is the one; runbook row E1)."""
    try:
        gm = vendor.map.get_map(int(vendor.map_id())).grid_map
    except Exception:  # noqa: BLE001
        return None
    data = getattr(gm, "data", None)
    w, h = getattr(gm, "width", None), getattr(gm, "height", None)
    if data is None or not w or not h:
        return None
    try:
        return np.asarray(data, np.int16).reshape(int(h), int(w)).T
    except Exception:  # noqa: BLE001
        return None


__all__ = ["ExploreResult", "Explorer", "Frontier", "GridNav", "MapBuilder", "OccGrid", "Plan", "Planner", "clip_path",
           "grid_dijkstra", "soft_cost",
           "standable", "vendor_grid"]
