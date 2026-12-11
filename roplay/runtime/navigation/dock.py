"""Dock at a table by LiDAR: find its front edge, then roll in with short precise base moves.

Navigation stops a few cm off. Docking measures the table itself: the low LiDAR points in front
form a straight line (the table's front face). Fit it robustly (RANSAC, then least squares on the
inliers, over a few sweeps), get the distance and angle to it, and -- when the line's extent
matches the table's length -- where the table's middle is. Then `shift_base` there and measure
again, up to MAX_STEPS times.

If the face isn't seen (legs only, a tablecloth, someone in the way) the robot falls back to
navigation's idea of the stand spot and says so in the result.

Only a face near where navigation expects it counts (EXPECT_TOL): behind a wire shelf (thin
posts, a few truss bands) the wall is the straightest, densest thing in view, and fitting it asked
for a 0.68 m "dock" (2026-12-02, demo_booth_shelf).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from roplay.perception.lidar import mount_transform, obstacles_2d, scan_to_base
from roplay.robot.interface import Robot

SWEEPS = 3  # merged per measurement (noise: ~2 cm per point -> mm on the line)
RANSAC_ITERS = 200
INLIER = 0.03  # m (range noise ~2 cm per point)
MIN_INLIERS = 150
LENGTH_TOL = 0.06  # m: line extent must match the table length this well to trust the ends
DONE_POS = 0.005  # m
DONE_YAW = math.radians(0.3)
MAX_STEPS = 3
LOOK = (0.2, 1.6, 1.0)  # m: points ahead from x = 0.2 to 1.6, |y| < 1.0 (base frame)
SEG_BIN = 0.04  # m: bins along the face for splitting it into pieces
SEG_STEP = 0.012  # m: a depth step bigger than this starts a new piece (a bin set back 2 cm)
END_Q = 0.01  # quantile for the face's ends (noise smears single points past them)
EXPECT_TOL = 0.10  # m: a face further than this from the expected distance isn't the table (a wall behind it;
#                   0.15 let a table beside the shelf, 14 cm nearer, pull the fit sideways)


@dataclass
class EdgeFit:
    normal: np.ndarray  # unit, base frame, from the robot toward the table
    distance: float  # base_link -> the face along `normal`
    angle: float  # heading error: the face's normal vs the base's x axis (rad)
    centre: Optional[float]  # table middle along the face from the foot of the perpendicular (left +)
    inliers: int
    rms: float
    length: float
    angle_sigma: float = 0.0  # rad: how far `angle` can be off (from the scatter of the face's bins)


@dataclass
class DockResult:
    ok: bool
    steps: int
    fits: List[EdgeFit] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


def _line(q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(centroid, normal toward the face, along-face unit (left +)) by least squares."""
    c = q.mean(axis=0)
    w, v = np.linalg.eigh(np.cov((q - c).T))  # 2x2: the face runs along the biggest spread
    t = v[:, -1]
    n = np.array([-t[1], t[0]])
    if n @ c < 0:
        n = -n
    t = np.array([-n[1], n[0]])  # n rotated +90 deg: left of the robot when n points ahead
    return c, n, t


def _segments(s: np.ndarray, r: np.ndarray) -> List[Tuple[float, float]]:
    """Pieces of the face at one depth: bins along it, split where the depth steps or a gap opens
    (a bin next to the table, a gap between two tables)."""
    edges = np.arange(s.min(), s.max() + SEG_BIN, SEG_BIN)
    idx = np.digitize(s, edges) - 1
    med = [float(np.median(r[idx == i])) if (idx == i).sum() >= 5 else None for i in range(len(edges) - 1)]
    out, cur, last = [], None, None
    for i, m in enumerate(med):
        if m is None or (last is not None and abs(m - last) > SEG_STEP):
            if cur is not None:
                out.append(cur)
            cur = None if m is None else [edges[i], edges[i + 1]]
        elif cur is None:
            cur = [edges[i], edges[i + 1]]
        else:
            cur[1] = edges[i + 1]
        last = m
    if cur is not None:
        out.append(cur)
    return [(a, b) for a, b in out]


def fit_edge(points_xy: np.ndarray, table_length: Optional[float] = None,
             expect_centre: float = 0.0, rng: Optional[np.random.Generator] = None,
             expect_distance: Optional[float] = None, expect_tol: float = EXPECT_TOL,
             origins: Optional[np.ndarray] = None) -> Optional[EdgeFit]:
    """The table's straight front face from 2-D base-frame points, or None.
    RANSAC finds the dominant line; it is split into pieces at depth steps and gaps; the piece that
    matches the table length (else the one nearest `expect_centre`) is refit on its own.
    `expect_distance`: roughly how far ahead the face should be (navigation's stand spot): only
    points within EXPECT_TOL of it are used, and a face outside that is no face.
    `origins`: each point's sensor position (x, y, base frame). Range noise lies along the ray, so
    at the face's ends -- seen at a slant -- it smears points past the end; with origins, the ends
    are measured on the points slid back along their rays onto the fitted face."""
    rng = rng or np.random.default_rng(0)
    x0, x1, wy = LOOK
    keep = (points_xy[:, 0] > x0) & (points_xy[:, 0] < x1) & (np.abs(points_xy[:, 1]) < wy)
    if expect_distance is not None:
        keep &= np.abs(points_xy[:, 0] - expect_distance) < expect_tol
    p = points_xy[keep]
    o = None if origins is None else np.asarray(origins, float)[keep]
    if len(p) < MIN_INLIERS:
        return None
    best = None
    for _ in range(RANSAC_ITERS):
        a, b = p[rng.choice(len(p), 2, replace=False)]
        t = b - a
        if np.linalg.norm(t) < 0.1:
            continue
        n = np.array([-t[1], t[0]]) / np.linalg.norm(t)
        inl = np.abs((p - a) @ n) < INLIER
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < MIN_INLIERS:
        return None
    q = p[best]
    c, n, t = _line(q)
    s, r = q @ t, q @ n
    segs = _segments(s, r)
    if not segs:
        return None
    L = [b - a for a, b in segs]
    if table_length is not None and min(abs(x - table_length) for x in L) < LENGTH_TOL + SEG_BIN:
        k = int(np.argmin([abs(x - table_length) for x in L]))
    else:
        k = int(np.argmin([0.0 if a <= expect_centre <= b else min(abs(a - expect_centre), abs(b - expect_centre))
                           for a, b in segs]))
    a, b = segs[k]
    q = q[(s >= a) & (s <= b)]
    if len(q) < MIN_INLIERS:
        return None
    # the line from the piece minus its end bins (they can hold a neighbour's points), the ends
    # from the whole piece
    sq = q @ t
    core = q[(sq > a + SEG_BIN) & (sq < b - SEG_BIN)] if b - a > 4 * SEG_BIN else q
    c, n, t = _line(core if len(core) >= MIN_INLIERS else q)
    # the first line went through the neighbour too, and its band clipped the noisy face unevenly:
    # re-pick the face's points from everything around the refit line, a couple of times
    lo_s, hi_s = a + SEG_BIN, b - SEG_BIN
    for _ in range(2):
        band = 2.5 * max(float(((core - c) @ n).std()), 0.005)
        ps = p @ t
        core = p[(np.abs((p - c) @ n) < band) & (ps > lo_s) & (ps < hi_s)]
        if len(core) < MIN_INLIERS:
            break
        c, n, t = _line(core)
    if len(core) >= MIN_INLIERS:
        c2, n2, t2 = _line_by_bins(core, c, n, t)
        # keep the per-piece line only if it still runs through the face's points (with two faces in
        # the band -- a wire shelf's bottom deck band and the one above -- it can fall between them)
        if (np.abs((core - c2) @ n2) < INLIER).sum() >= 0.8 * len(core):
            c, n, t = c2, n2, t2
    ps = p @ t
    on = (np.abs((p - c) @ n) < INLIER) & (ps > a) & (ps < b)  # ends: to a bin (+-2 cm) at a flush neighbour
    if on.sum() < MIN_INLIERS:
        return None
    q = p[on]
    s = q @ t
    if o is not None:  # each point slid along its own ray onto the face: no smear past the ends
        oq = o[on]
        ray = q - oq
        den = ray @ n
        ok = np.abs(den) > 1e-6
        lam = np.where(ok, (float(n @ c) - oq @ n) / np.where(ok, den, 1.0), 1.0)
        s = (oq + lam[:, None] * ray) @ t
    lo, hi = np.quantile(s, [END_Q, 1 - END_Q])
    length = float(hi - lo) / (1 - 2 * END_Q)
    centre = None
    if table_length is not None and abs(length - table_length) < LENGTH_TOL:
        centre = float((lo + hi) / 2)
    if expect_distance is not None and abs(float(n @ c) - expect_distance) > expect_tol:
        return None
    return EdgeFit(normal=n, distance=float(n @ c), angle=float(math.atan2(n[1], n[0])), centre=centre,
                   inliers=len(q), rms=float(((q - c) @ n).std()), length=length, angle_sigma=_angle_sigma(q, c, n, t))


def _bins(q: np.ndarray, c: np.ndarray, n: np.ndarray, t: np.ndarray):
    """(along, depth) medians of each SEG_BIN-long piece of the face with >= 5 points, line frame."""
    s, r = (q - c) @ t, (q - c) @ n
    edges = np.arange(s.min(), s.max() + SEG_BIN, SEG_BIN)
    idx = np.digitize(s, edges) - 1
    out = [(float(np.median(s[idx == i])), float(np.median(r[idx == i]))) for i in range(len(edges) - 1)
           if (idx == i).sum() >= 5]
    return np.array(out).T if out else np.zeros((2, 0))


def _line_by_bins(q: np.ndarray, c: np.ndarray, n: np.ndarray, t: np.ndarray):
    """The face's line with every piece of it counting once: a post's hundreds of points (or a
    wire shelf's few rods) don't tilt it toward their end. Returns (point, normal, along)."""
    bs, br = _bins(q, c, n, t)
    if len(bs) < 3:
        return c, n, t
    slope, icpt = np.polyfit(bs, br, 1)
    t2 = t + slope * n
    t2 /= np.linalg.norm(t2)
    n2 = np.array([t2[1], -t2[0]])
    if n2 @ n < 0:
        n2 = -n2
    t2 = np.array([-n2[1], n2[0]])
    return c + icpt * n, n2, t2


def _angle_sigma(q: np.ndarray, c: np.ndarray, n: np.ndarray, t: np.ndarray) -> float:
    """Uncertainty of the face's angle. The points' errors aren't independent (a post or a rod
    gives hundreds of points with one error), so each SEG_BIN-long piece of the face counts once:
    its median depth off the line, over how far apart the pieces are along the face."""
    bs, br = _bins(q, c, n, t)
    if len(bs) < 3:
        return math.radians(5.0)
    A = np.vstack([bs - bs.mean(), np.ones_like(bs)]).T
    coef, *_ = np.linalg.lstsq(A, br, rcond=None)
    resid = br - A @ coef
    spread = float(np.sqrt(((bs - bs.mean()) ** 2).sum()))
    return float(np.sqrt((resid ** 2).sum() / max(1, len(bs) - 2)) / max(spread, 1e-6))


def measure(robot: Robot, base_z: float, table_length: Optional[float],
            expect_centre: float = 0.0, expect_distance: Optional[float] = None,
            expect_tol: float = EXPECT_TOL) -> Optional[EdgeFit]:
    pts, orig = [], []
    for k in range(SWEEPS):
        if k:
            robot.wait(1.0 / max(s.rate_hz for s in robot.profile.lidars.values()))
        for name in robot.profile.lidars:
            xy = obstacles_2d(scan_to_base(robot.lidar_scan(name), robot.profile), base_z)
            pts.append(xy)
            orig.append(np.broadcast_to(mount_transform(robot.profile, name)[:2, 3], xy.shape))
    return fit_edge(np.vstack(pts), table_length, expect_centre, expect_distance=expect_distance,
                    expect_tol=expect_tol, origins=np.vstack(orig))


def dock_step(fit: EdgeFit, standoff: float, side_guess: float = 0.0) -> Tuple[float, float, float]:
    """(dx, dy, dyaw) in the base frame that puts base_link `standoff` from the face, square to it,
    and centred on the table -- on its measured middle, else on `side_guess` (navigation's)."""
    n = fit.normal
    t = np.array([-n[1], n[0]])
    side = fit.centre if fit.centre is not None else side_guess
    goal = (fit.distance - standoff) * n + side * t
    return float(goal[0]), float(goal[1]), fit.angle


def scan_dock(robot: Robot, base_z: float, standoff: float, table_length: Optional[float],
              fallback: Optional[Tuple[float, float, float]] = None) -> DockResult:
    """Dock at the table in front. `fallback`: navigation's (dx, dy, dyaw) to the stand spot, base
    frame -- used for the side position when the table's ends can't be told apart, and for
    everything if the face can't be seen. Squares up by turning on the spot first, then rolls in
    straight (turning while rolling swings the front corners toward the table)."""
    res = DockResult(ok=False, steps=0)
    side, measured_side = 0.0, False
    expect = None  # how far ahead the face should be (from navigation's stand spot), then from the last fit
    if fallback is not None:  # navigation's guess of the stand spot along the face
        a = fallback[2]
        side = -math.sin(a) * fallback[0] + math.cos(a) * fallback[1]
        expect = standoff + math.cos(a) * fallback[0] + math.sin(a) * fallback[1]
    for _ in range(MAX_STEPS + 2):
        fit = measure(robot, base_z, table_length, side, expect_distance=expect)
        if fit is None:
            res.notes.append("table front not seen by the LiDAR")
            if fallback is not None and not res.steps:
                robot.shift_base(*fallback)
                res.notes.append("docked on navigation's stand spot instead")
            return res
        res.fits.append(fit)
        if fit.centre is not None:
            side = fit.centre  # measured middle: keep it (ends are clearest from further back)
            measured_side = True
        if fit.centre is None and not measured_side and not any("ends" in n for n in res.notes):
            res.notes.append(f"table ends not clear (face {fit.length:.2f} m long): side position from navigation")
        dx, dy, dyaw = dock_step(fit, standoff, side if fit.centre is None else fit.centre)
        # a turn smaller than the fit can tell apart from noise isn't worth a step: a thin wire shelf's
        # face (posts, rods) has ~1 deg of scatter, and squaring up to that noise used every step
        # with no step left for the roll sideways (2026-12-02: 37 mm off after 4 turns)
        yaw_tol = max(DONE_YAW, 2.0 * fit.angle_sigma)
        if abs(dyaw) < yaw_tol:
            dyaw = 0.0
        if math.hypot(dx, dy) < DONE_POS and abs(dyaw) < DONE_YAW:
            res.ok = True
            return res
        if res.steps >= MAX_STEPS + 1:
            res.notes.append(f"still {math.hypot(dx, dy) * 1e3:.0f} mm / {math.degrees(dyaw):.1f} deg off")
            res.ok = math.hypot(dx, dy) < 3 * DONE_POS and abs(dyaw) < 3 * DONE_YAW
            return res
        if abs(dyaw) > DONE_YAW:
            robot.shift_base(0.0, 0.0, dyaw)  # square up first
            side = math.cos(dyaw) * side  # roughly; re-measured next
            expect = fit.distance if expect is not None else None
        else:
            robot.shift_base(dx, dy, 0.0)
            side -= dy  # the guess moves with the base
            expect = fit.distance - float(fit.normal @ np.array([dx, dy])) if expect is not None else None
        res.steps += 1
    return res
