"""The replanning core's live costmap (nav5): a rolling window round the base, a static layer under it when there is a
map, live layers on top, and the cost of being near a wall.

    cm = LiveCostmap()                              # WINDOW_M square at GRID_RES, recentred as the base moves
    cm.static = StaticLayer(occ, x0, y0, res)       # optional: the vendor map grid / our explored grid (same frame)
    cm.add_lidar(t, pose, pts_base)                 # LiDAR obstacle points (base frame xy): rays carve free, hits stamp
    cm.add_floor(t, pose, pts_base, view)           # the head depth's low points (floor_watch), cleared in its own view
    cm.mark(xy, r, until)                           # a blocker the drive was held by (go around it)
    occ = cm.occupied(t, keep_out=[(x, y, r)])      # bool mask of the window; the followed person's disc left free

**Why layers.** The LiDAR rays pass over a 21 cm box (robot 12-15: 7 points, under the watch's 8), so the floor watch's
low points can't be erased by a LiDAR ray that passed above them: each layer is cleared only by its own sensor's view.

**Decay.** A cell hit by a sensor stays occupied until that sensor sees through it (a ray passes, or the floor view
covers it with no low point) or until DECAY_S without being hit again (out of view: behind the base, past the range).
Someone walking through clears behind them at the LiDAR's 10 Hz; a box seen once and then out of view is kept long enough
to drive round it.

**No map** (the ping pong room is unmapped): the window holds the live layers alone; unseen cells count as free (the
watch guards what the LiDAR hasn't seen yet, Nav2's allow_unknown). `seen` keeps which cells a ray ever carved, for
the lost-person search's frontiers.

**Wall cost** is the planner's (`explore.soft_cost`): paths keep to the middle of a doorway (the G2 is 0.66 m wide; a
0.8-0.9 m door leaves 7-12 cm a side).
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from roplay.runtime.navigation.explore import AZ_BIN, GRID_RES, to_map
from roplay.runtime.navigation.places import Pose

WINDOW_M = 8.0  # m: the window's side (LiDAR obstacle range COSTMAP_RANGE each way + room for a detour round a doorway)
FIT_MARGIN = 0.5  # m: a route's ends kept this far inside the window's edge (the inflation and the wall cost need room)
RECENTRE_M = 1.5  # m: the base this far off the window's centre -> the window moves (whole cells; the layers move too)
COSTMAP_RANGE = 4.0  # m: LiDAR points carved / stamped this far (the Mid-360's 2 cm range sigma; a 0.5 deg pose error
#                      is 3.5 cm here; beyond it the follow gap 1.2 m + a doorway's depth is already covered)
DECAY_S = 15.0  # s a hit stays without being seen again (out of view): a 3 m detour round it at our 0.3 m/s ceiling + 5 s
MARK_S = 30.0  # s a blocker mark (the drive held by something the sensors may not keep: low, or gone out of view) lasts
MARK_R = 0.30  # m: a mark's radius (the watch's quantile distance is the blocker's near face: a 21 cm box + 5 cm)
HIT_MIN = 2  # sweeps in a row a LiDAR cell must be hit to count (a single range-noise speck at a jamb, sigma 2 cm, would
#              shut a 0.8 m door: twin nav5); a carving ray resets the count
PERSON_CLEAR_R = 0.45  # m round the followed person's estimate kept free: a body ~0.5 m across with its arms (person_
#                        tracker.LIDAR_MAX_WIDE 0.8 / 2) + the track's scatter (~2-4 cm) -- else they block their own path


@dataclass
class StaticLayer:
    """A map's occupied cells (bool, [i, j] = x0 + (i + .5) res, y0 + (j + .5) res) in the drive's frame."""
    occ: np.ndarray
    x0: float
    y0: float
    res: float

    @classmethod
    def from_grid(cls, grid) -> "StaticLayer":
        """From an explore.OccGrid (its occupied class; the bound's edge cells are walls)."""
        _, occ, _ = grid.classes()
        return cls(occ, grid.x0, grid.y0, grid.res)


class LiveCostmap:
    """See the module doc. `cell` / `centre` / `inside` / `res` / `shape`: the window as an explore.OccGrid-like grid
    (so explore's line tests work on it)."""

    def __init__(self, res: float = GRID_RES, size_m: float = WINDOW_M, decay_s: float = DECAY_S,
                 centre: Tuple[float, float] = (0.0, 0.0)):
        self.res, self.decay_s = res, decay_s
        n = int(math.ceil(size_m / res))
        self.shape = (n, n)
        self.x0, self.y0 = centre[0] - n * res / 2, centre[1] - n * res / 2
        self.lidar = np.full(self.shape, -np.inf, np.float64)  # time of the last hit per cell, -inf: none
        self.floor = np.full(self.shape, -np.inf, np.float64)
        self.hits = np.zeros(self.shape, np.uint8)  # LiDAR hits in a row (HIT_MIN)
        self.seen = np.zeros(self.shape, bool)  # a ray (or the floor view) passed this cell at least once
        self.marks: List[Tuple[float, float, float, float]] = []  # (x, y, r, until)
        self.static: Optional[StaticLayer] = None
        self.lock = threading.Lock()

    # --- the grid --------------------------------------------------------------------------------------------------
    def cell(self, xy) -> np.ndarray:
        return np.floor((np.asarray(xy, float) - [self.x0, self.y0]) / self.res).astype(np.int64)

    def centre(self, ij) -> np.ndarray:
        return (np.asarray(ij, float) + 0.5) * self.res + [self.x0, self.y0]

    def inside(self, ij: np.ndarray) -> np.ndarray:
        ij = np.asarray(ij)
        return (ij[..., 0] >= 0) & (ij[..., 0] < self.shape[0]) & (ij[..., 1] >= 0) & (ij[..., 1] < self.shape[1])

    def _flat(self, ij: np.ndarray) -> np.ndarray:
        ij = ij[self.inside(ij)]
        return np.unique(ij[:, 0] * self.shape[1] + ij[:, 1])

    def recentre(self, xy: Tuple[float, float]) -> bool:
        """Move the window (whole cells) when `xy` is RECENTRE_M off its centre. True: it moved."""
        n = self.shape[0]
        cx, cy = self.x0 + n * self.res / 2, self.y0 + n * self.res / 2
        if abs(xy[0] - cx) <= RECENTRE_M and abs(xy[1] - cy) <= RECENTRE_M:
            return False
        return self._shift(xy)

    def fit(self, base: Tuple[float, float], goal: Tuple[float, float]) -> Tuple[float, float]:
        """Keep the base and (if it can) the goal inside the window, FIT_MARGIN from its edges: the window moves to
        their midpoint when the goal falls outside. Returns the goal, pulled in along the line from the base to the
        window's edge when the two are further apart than the window (the route then ends there and is planned again
        as the base moves on)."""
        half = self.shape[0] * self.res / 2 - FIT_MARGIN
        cx, cy = self.x0 + self.shape[0] * self.res / 2, self.y0 + self.shape[1] * self.res / 2
        if max(abs(goal[0] - cx), abs(goal[1] - cy), abs(base[0] - cx), abs(base[1] - cy)) > half:
            mx, my = (base[0] + goal[0]) / 2, (base[1] + goal[1]) / 2
            mx = min(max(mx, base[0] - half + RECENTRE_M), base[0] + half - RECENTRE_M)
            my = min(max(my, base[1] - half + RECENTRE_M), base[1] + half - RECENTRE_M)
            self._shift((mx, my))
            cx, cy = self.x0 + self.shape[0] * self.res / 2, self.y0 + self.shape[1] * self.res / 2
        dx, dy = goal[0] - base[0], goal[1] - base[1]
        f = 1.0
        for d, b, c in ((dx, base[0], cx), (dy, base[1], cy)):
            if abs(d) > 1e-9:
                edge = c + math.copysign(half, d)
                f = min(f, max(0.0, (edge - b) / d))
        return (base[0] + f * dx, base[1] + f * dy)

    def _shift(self, xy: Tuple[float, float]) -> bool:
        n = self.shape[0]
        cx, cy = self.x0 + n * self.res / 2, self.y0 + n * self.res / 2
        di = int(round((xy[0] - cx) / self.res))
        dj = int(round((xy[1] - cy) / self.res))
        if di == 0 and dj == 0:
            return False
        with self.lock:
            for name in ("lidar", "floor", "seen", "hits"):
                a = getattr(self, name)
                b = np.full_like(a, -np.inf if a.dtype == np.float64 else 0)
                si0, si1 = max(0, di), min(n, n + di)
                sj0, sj1 = max(0, dj), min(n, n + dj)
                if si0 < si1 and sj0 < sj1:
                    b[si0 - di:si1 - di, sj0 - dj:sj1 - dj] = a[si0:si1, sj0:sj1]
                setattr(self, name, b)
            self.x0 += di * self.res
            self.y0 += dj * self.res
        return True

    # --- sensors -----------------------------------------------------------------------------------------------------
    def add_lidar(self, t: float, pose: Pose, pts_base: np.ndarray, free_base: Optional[np.ndarray] = None,
                  max_range: float = COSTMAP_RANGE) -> None:
        """One LiDAR sweep's obstacle points (base frame xy, already in the obstacle band, the robot removed) and its
        other returns (`free_base`: the floor, things over the band, anything past the range: free-space evidence only,
        as explore's grid). Per AZ_BIN round the base the ray is carved free up to the nearest obstacle hit, or with
        none in that bin up to the farthest other return (capped at max_range; no return at all: nothing is cleared, a
        missing return is not free space); the hits are stamped `t`."""
        self.recentre(pose[:2])
        pts = np.asarray(pts_base, float).reshape(-1, 2)
        r = np.hypot(pts[:, 0], pts[:, 1])
        pts, r = pts[r < max_range], r[r < max_range]
        nb = int(round(2 * math.pi / AZ_BIN))
        near = np.full(nb, np.inf)
        if len(pts):
            az = np.arctan2(pts[:, 1], pts[:, 0]) + pose[2]
            b = ((az + math.pi) / AZ_BIN).astype(np.int64) % nb
            np.minimum.at(near, b, r)
        far = np.zeros(nb)
        if free_base is not None and len(free_base):
            fb = np.asarray(free_base, float).reshape(-1, 2)
            fr = np.minimum(np.hypot(fb[:, 0], fb[:, 1]), max_range + self.res)
            fbin = ((np.arctan2(fb[:, 1], fb[:, 0]) + pose[2] + math.pi) / AZ_BIN).astype(np.int64) % nb
            np.maximum.at(far, fbin, fr)
        end = np.where(np.isfinite(near), near, far)
        live = end > 0
        if not live.any():
            return
        ang = (np.nonzero(live)[0] + 0.5) * AZ_BIN - math.pi
        steps = np.arange(0.0, max_range, self.res * 0.5)[None, :]
        keep = steps < (end[live, None] - self.res)
        fx = pose[0] + np.cos(ang)[:, None] * steps
        fy = pose[1] + np.sin(ang)[:, None] * steps
        free = self._flat(self.cell(np.c_[fx[keep], fy[keep]]))
        hits = self._flat(self.cell(to_map(pts, pose))) if len(pts) else np.zeros(0, np.int64)
        with self.lock:
            self.lidar.reshape(-1)[free] = -np.inf
            self.hits.reshape(-1)[free] = 0
            self.seen.reshape(-1)[free] = True
            h = self.hits.reshape(-1)
            h[hits] = np.minimum(h[hits].astype(np.int32) + 1, 255).astype(np.uint8)
            self.lidar.reshape(-1)[hits[h[hits] >= HIT_MIN]] = t

    def add_floor(self, t: float, pose: Pose, pts_base: np.ndarray, view: Tuple[float, float, float]) -> None:
        """The head depth's low obstacle points (base frame xy) and the floor area it looked at (`view`: near x, far
        x, half width in the base frame): cells in the view with no point are cleared, the points stamped `t`."""
        self.recentre(pose[:2])
        near, far, side = view
        u, v = np.meshgrid(np.arange(near, far, self.res / 2), np.arange(-side, side, self.res / 2), indexing="ij")
        looked = self._flat(self.cell(to_map(np.c_[u.ravel(), v.ravel()], pose)))
        pts = np.asarray(pts_base, float).reshape(-1, 2)
        hits = self._flat(self.cell(to_map(pts, pose))) if len(pts) else np.zeros(0, np.int64)
        with self.lock:
            self.floor.reshape(-1)[looked] = -np.inf
            self.seen.reshape(-1)[looked] = True
            self.floor.reshape(-1)[hits] = t

    def mark(self, xy: Tuple[float, float], r: float = MARK_R, until: float = math.inf) -> None:
        self.marks.append((float(xy[0]), float(xy[1]), float(r), float(until)))

    # --- the mask the planner uses -------------------------------------------------------------------------------------
    def _static_crop(self) -> Optional[np.ndarray]:
        s = self.static
        if s is None:
            return None
        n0, n1 = self.shape
        xs = self.x0 + (np.arange(n0) + 0.5) * self.res
        ys = self.y0 + (np.arange(n1) + 0.5) * self.res
        i = np.floor((xs - s.x0) / s.res).astype(np.int64)
        j = np.floor((ys - s.y0) / s.res).astype(np.int64)
        oki = (i >= 0) & (i < s.occ.shape[0])
        okj = (j >= 0) & (j < s.occ.shape[1])
        out = np.zeros(self.shape, bool)
        out[np.ix_(oki, okj)] = s.occ[np.ix_(i[oki], j[okj])]
        return out

    def occupied(self, t: float, keep_out: Sequence[Tuple[float, float, float]] = ()) -> np.ndarray:
        """Occupied cells now: the static layer, live hits younger than decay_s, live marks; minus the discs in
        `keep_out` ((x, y, r): the followed person) for the LiDAR layer and the marks (a low box beside them stays)."""
        with self.lock:
            live = (t - self.lidar) < self.decay_s
            low = (t - self.floor) < self.decay_s
        self.marks = [m for m in self.marks if m[3] > t]
        xs = self.x0 + (np.arange(self.shape[0]) + 0.5) * self.res
        ys = self.y0 + (np.arange(self.shape[1]) + 0.5) * self.res
        for x, y, r, _ in self.marks:
            i0, i1 = np.searchsorted(xs, [x - r, x + r])
            j0, j1 = np.searchsorted(ys, [y - r, y + r])
            if i0 < i1 and j0 < j1:
                live[i0:i1, j0:j1] |= ((xs[i0:i1, None] - x) ** 2 + (ys[None, j0:j1] - y) ** 2) <= r * r
        for x, y, r in keep_out:
            live &= ((xs[:, None] - x) ** 2 + (ys[None, :] - y) ** 2) > r * r
        occ = live | low
        st = self._static_crop()
        if st is not None:
            occ |= st
        return occ


__all__ = ["COSTMAP_RANGE", "DECAY_S", "LiveCostmap", "MARK_R", "MARK_S", "PERSON_CLEAR_R", "StaticLayer", "WINDOW_M"]
