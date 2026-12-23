"""The turn guard for every velocity follower: does the footprint's swept area over the next moment of this twist
(an on-the-spot turn or an arc) reach an obstacle point? (nav-follow2, 12-17: the twin's follow with a box on the way
-- the watch stopped the base at the box, then `_follow_smart`, which had no turn guard, turned on the spot into it:
5-7 contacts per 10 seeds.)

The forward watch judges the straight strip ahead; this judges the turn. The base's pose is rolled out over
SWEEP_S (unicycle, v and w held), each obstacle point put into the base frame at SWEEP_N instants and tested against
the footprint grown by SWEEP_MARGIN. A point inside the bare footprint now is the robot's own (a cable, an arm
return) or already touching: left out, as `LidarGuard.turn_blocked` does. Hits need MIN_HITS points (a LiDAR speck
doesn't stop a turn). The follower's answer to a hit: no turn (w = 0) -- a turn on the spot then holds; the forward
watch still judges the straight part.
"""

from __future__ import annotations

import math
import os
from typing import Optional

import numpy as np

SWEEP_S = 0.8  # s of the twist rolled out: the turn's own stop (0.5 rad/s braked at ~2 rad/s^2: ~0.1 s) + a frame's age
#               + the next ticks' (the guard runs every tick; this is how far ahead it must see to stop in time)
SWEEP_MIN_ANGLE = math.radians(12)  # rad: at least this much of the turn is checked (a slow turn's corner still moves)
SWEEP_N = 8  # instants over the roll-out
SWEEP_MARGIN = 0.05  # m around the footprint (the watch's side margin)
MIN_HITS = 3  # obstacle points in the swept area to call it blocked
GUARD_ENV = "ROPLAY_NAV_TURN_GUARD"  # =0: no swept-turn guard (the before, for A/B in the twin: smooth_twin)


def enabled(env=None) -> bool:
    return (os.environ if env is None else env).get(GUARD_ENV, "1") != "0"


def _hit_mask(points_xy: Optional[np.ndarray], v: float, w: float, footprint=None, margin: float = SWEEP_MARGIN,
              horizon: float = SWEEP_S):
    """(points considered, which of them the roll-out of (v, w) meets) -- see sweep_hits."""
    if points_xy is None or not len(points_xy) or abs(w) < 1e-6:
        return np.zeros((0, 2)), np.zeros(0, bool)
    if footprint is None:
        from roplay.runtime.navigation.watch import FOOTPRINT as footprint
    f, b, sd = footprint
    p = np.asarray(points_xy, float)[:, :2]
    reach = math.hypot(max(f, b) + margin, sd + margin) + abs(v) * horizon
    p = p[np.hypot(p[:, 0], p[:, 1]) < reach + 0.05]
    now_in = (p[:, 0] < f) & (p[:, 0] > -b) & (np.abs(p[:, 1]) < sd)
    p = p[~now_in]
    hit = np.zeros(len(p), bool)
    if not len(p):
        return p, hit
    T = max(horizon, SWEEP_MIN_ANGLE / abs(w))
    for k in range(1, SWEEP_N + 1):
        t = T * k / SWEEP_N
        th = w * t
        x, y = ((v / w) * math.sin(th), (v / w) * (1 - math.cos(th))) if abs(v) > 1e-6 else (0.0, 0.0)
        c, s = math.cos(th), math.sin(th)
        dx, dy = p[:, 0] - x, p[:, 1] - y
        bx, by = c * dx + s * dy, -s * dx + c * dy
        hit |= (bx < f + margin) & (bx > -b - margin) & (np.abs(by) < sd + margin)
    return p, hit


def sweep_hits(points_xy: Optional[np.ndarray], v: float, w: float, **kw) -> int:
    """How many obstacle points (base frame x, y) the footprint (front, back, side from base_link; default
    watch.FOOTPRINT) grown by `margin` meets over the roll-out of (v, w), not counting points inside it now."""
    return int(np.count_nonzero(_hit_mask(points_xy, v, w, **kw)[1]))


def turn_blocked(points_xy: Optional[np.ndarray], v: float, w: float, **kw) -> bool:
    return sweep_hits(points_xy, v, w, **kw) >= MIN_HITS


__all__ = ["MIN_HITS", "SWEEP_S", "enabled", "sweep_hits", "turn_blocked"]


# --- the robot's own returns (nav-follow2, 12-18 R1 give-way run) -------------------------------------------------------
SELF_SKIN = 0.15  # m round the footprint where a return may be part of the robot (a cable, a hanging strap, an arm)
SELF_CELL = 0.02  # m, base-frame grid
SELF_WINDOW_S = 8.0  # s of sweeps judged
SELF_FRAC = 0.6  # a cell occupied in this share of them ...
SELF_MOVE_M, SELF_TURN = 0.3, 0.10  # ... while the base moved this far / turned this much: a world point at the
#                                     footprint's side (>= 0.33 m from base_link) shifts >= 3 cm (1.5 cells) in a 0.1 rad turn
SELF_EXTENT = 0.20  # m: the most a clump of the robot's own returns may span (a strap, a cable end, a hand)
SELF_SHIFT = 0.012  # m: its centroid may move this little between the two pose groups (LiDAR noise ~2 cm / sqrt(n))
SELF_KEEP_S = 120.0  # s a learned cell stays excluded after it was last confirmed under motion
SUSPECT_SKIN = 0.06  # m: a return this close to the footprint, there for SUSPECT_S at the same base-frame spot, may be ours
SUSPECT_S = 3.0  # s
PROBE_MAX = 0.12  # rad a probe turn may go on suspects alone (a world point 2 cm off the side is met only after ~0.3 rad)


def sweep_hit_points(points_xy: Optional[np.ndarray], v: float, w: float, **kw) -> np.ndarray:
    """The obstacle points the roll-out of (v, w) meets (sweep_hits' points)."""
    p, hit = _hit_mask(points_xy, v, w, **kw)
    return p[hit]


class SelfMask:
    """Returns that stay at the same spot in the base frame while the base drives or turns are the robot's own (or
    carried with it). 12-18 R1: a return at base (0.04-0.10, 0.34-0.37) m, 0.37-0.42 m high, in 60 % of the front LiDAR's
    sweeps all run (1-4 cm outside the footprint's side, 0.1 m from the sensor; not in the earlier runs: something
    hanging on the robot's left) -- the turn guard refused 621 of 783 turns on it, so the base never moved enough to tell.
    Hence the **probe**: a turn blocked only by *suspects* (returns within SUSPECT_SKIN of the footprint, at the same
    base-frame spot for SUSPECT_S) may go on for PROBE_MAX; if they keep their base-frame spot through it (SELF_TURN)
    they are the robot's own and `filter` leaves them out from then on; if they shift, they are the world: blocked."""

    def __init__(self, footprint=None):
        if footprint is None:
            from roplay.runtime.navigation.watch import FOOTPRINT as footprint
        self.fp = footprint
        self.hist: list = []  # (t, pose, set of cells)
        self.cells: dict = {}  # cell -> last confirmed t
        self.suspects: set = set()
        self.probe_from: Optional[float] = None
        self.probe_t = -math.inf

    def _near(self, p: np.ndarray, skin: float = SELF_SKIN) -> np.ndarray:
        f, b, sd = self.fp
        return (p[:, 0] < f + skin) & (p[:, 0] > -b - skin) & (np.abs(p[:, 1]) < sd + skin)

    def _cells(self, p: np.ndarray) -> set:
        return set(map(tuple, np.floor(p / SELF_CELL).astype(int))) if len(p) else set()

    def update(self, t: float, pose, points_xy: Optional[np.ndarray]) -> None:
        p = np.zeros((0, 2)) if points_xy is None else np.asarray(points_xy, float).reshape(-1, 2)[:, :2]
        p = p[self._near(p)] if len(p) else p
        self.hist.append((t, tuple(pose), self._cells(p), p))
        self.hist = [h for h in self.hist if t - h[0] <= SELF_WINDOW_S]
        self._learn(t)
        self.cells = {c: tc for c, tc in self.cells.items() if t - tc <= SELF_KEEP_S}
        recent = [h for h in self.hist if t - h[0] <= SUSPECT_S]
        if recent and t - self.hist[0][0] >= SUSPECT_S * 0.9:
            count: dict = {}
            for h in recent:
                for c in h[2]:
                    count[c] = count.get(c, 0) + 1
            self.suspects = {c for c, k in count.items() if k >= SELF_FRAC * len(recent)
                             and self._near(np.array([[(c[0] + 0.5) * SELF_CELL, (c[1] + 0.5) * SELF_CELL]]),
                                            SUSPECT_SKIN)[0]}
        else:
            self.suspects = set()

    def _learn(self, t: float) -> None:
        """A compact clump of skin returns (<= SELF_EXTENT across, clear of the skin region's edge: a wall alongside
        runs on past it and slides along itself, so it never qualifies) whose centroid stays put (<= SELF_SHIFT) between
        the sweeps from where the window began and those from SELF_MOVE_M / SELF_TURN away is the robot's own. (A world
        clump 0.33 m+ out shifts >= 3 cm in a 0.1 rad turn; a cell-occupancy vote can't tell -- a short strap-sized
        world thing turned along its own length kept most of its cells.)"""
        from scipy import ndimage

        if len(self.hist) < 6:
            return
        poses = np.array([h[1] for h in self.hist], float)
        far = (np.hypot(poses[:, 0] - poses[0, 0], poses[:, 1] - poses[0, 1]) >= SELF_MOVE_M) | \
            (np.abs(np.unwrap(poses[:, 2]) - poses[0, 2]) >= SELF_TURN)
        if np.count_nonzero(far) < 3 or np.count_nonzero(~far) < 3:
            return
        allp = [h[3] for h in self.hist if len(h[3])]
        if not allp:
            return
        P = np.vstack(allp)
        f, b, sd = self.fp
        lo = np.array([-b - SELF_SKIN, -sd - SELF_SKIN])
        shape = (int(np.ceil((f + b + 2 * SELF_SKIN) / SELF_CELL)) + 1, int(np.ceil((2 * sd + 2 * SELF_SKIN) / SELF_CELL)) + 1)
        g = np.zeros(shape, bool)
        ij = np.clip(np.floor((P - lo) / SELF_CELL).astype(int), 0, np.array(shape) - 1)
        g[ij[:, 0], ij[:, 1]] = True
        lab, n = ndimage.label(g, structure=np.ones((3, 3)))
        for k in range(1, n + 1):
            cells = np.argwhere(lab == k)
            ext = (cells.max(0) - cells.min(0) + 1) * SELF_CELL
            if max(ext) > SELF_EXTENT or cells.min(0).min() <= 0 or np.any(cells.max(0) >= np.array(shape) - 1):
                continue
            c0, c1 = lo + cells.min(0) * SELF_CELL - SELF_CELL, lo + (cells.max(0) + 1) * SELF_CELL + SELF_CELL

            def centroid(idx):
                q = [h[3][np.all((h[3] >= c0) & (h[3] <= c1), axis=1)] for i, h in enumerate(self.hist) if idx[i]]
                q = [x for x in q if len(x)]
                return (np.vstack(q).mean(0), len(q)) if q else (None, 0)
            a, na = centroid(~far)
            z, nz = centroid(far)
            if a is None or z is None or na < SELF_FRAC * np.count_nonzero(~far) or nz < SELF_FRAC * np.count_nonzero(far):
                continue
            if float(np.hypot(*(a - z))) <= SELF_SHIFT:
                for c in cells:
                    cx, cy = lo + (c + 0.5) * SELF_CELL
                    self.cells[(int(np.floor(cx / SELF_CELL)), int(np.floor(cy / SELF_CELL)))] = t

    def _in(self, p: np.ndarray, cells) -> np.ndarray:
        ij = np.floor(p[:, :2] / SELF_CELL).astype(int)
        out = np.zeros(len(p), bool)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                out |= np.array([(a + dx, b + dy) in cells for a, b in ij], bool) if len(p) else out
        return out

    def filter(self, points_xy: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if points_xy is None or not len(points_xy) or not self.cells:
            return points_xy
        p = np.asarray(points_xy, float)
        return p[~(self._in(p, self.cells) & self._near(p))]

    def probe(self, t: float, pose, hits: np.ndarray) -> bool:
        """May a turn blocked by `hits` go on as a probe (every hit a suspect; within PROBE_MAX of where it began)?"""
        if not len(hits) or not self.suspects or not bool(np.all(self._in(np.asarray(hits, float), self.suspects))):
            return False
        if self.probe_from is None or t - self.probe_t > 2.0:
            self.probe_from = float(pose[2])
        self.probe_t = t
        d = math.atan2(math.sin(pose[2] - self.probe_from), math.cos(pose[2] - self.probe_from))
        return abs(d) <= PROBE_MAX
