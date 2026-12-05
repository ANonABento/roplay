"""Fit an upright superquadric (sim/superquadric.py) to what depth saw of one item: the shape tier
between the primitives and the extruded points blob (docs/research/landscape/detection_to_twin.md,
recommendation 2). CPU only: ~30 ms per item on the Mac (400 points, 6 starts): runs on the Thor per look.

- Mirror completion: one view sees the front of an item; its hidden back is taken as the front turned
  half way round the item's vertical centre line (mirror_complete says why that and not the plane
  mirror alone). The centre: halfway along the line of sight between the nearest and farthest seen
  point (the head looks down on items: their tops run to the back), then again about the fitted one.
- The fit: centre x, y, yaw, half sizes ax, ay, az and roundness e1, e2 by least squares on the radial
  distance (scipy least_squares, soft-l1 so stray mask points don't drag it), from a few starts
  (squarish, a can, an ellipsoid). Upright, its bottom on the surface; the height starts at the top
  face's (as for the primitives) and may rise a few mm to a rounded top's crown.
- Never too small: the fitted shape is then grown in x / y (and slid a few mm) until it holds every seen
  point but the worst SEEN_TRIM %, to the depth noise -- the twin's mesh included (MESH_SAG). If that
  takes more than GROW_MAX, it is not this item's shape (stray points in the mask): None, and the eyes
  keep the extruded points.
- The residual: `fit_rms`, the seen points' rms radial distance to the fitted surface -- what decides
  between the tiers (objects.choose_superquadric) and goes into the item's pose spread
  (eyes/physics.pose_std); `rms` the same to the grown one.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np

from roplay.sim.superquadric import E_MAX, E_MIN, MESH_SAG, item_frame, radial_distance

MAX_PTS = 400  # points the fit uses (a random subset of a bigger cloud: same answer, ms instead of 100s)
STARTS = ((0.2, 0.2), (0.2, 1.0), (1.0, 1.0))  # roundness the fit starts from (squarish, a can, an ellipsoid), per yaw
MAX_NFEV = 100  # least-squares evaluations per start
X_SCALE = np.array([0.01, 0.01, 0.2, 0.01, 0.01, 0.2, 0.2, 0.005])  # the parameters' typical steps (m, rad, -)
GROW_PTS = 5000  # points the never-too-small grow checks (closed form: cheap)
SEEN_TRIM = 1.0  # % of the seen points the grown shape may leave out (stray mask points, as the box's trim)
GROW_SLACK = 0.002  # m a seen point may stick out of the mesh (depth noise: ~2 mm at our range; the box takes
#                     its sides from trimmed percentiles the same way)
GROW_SHIFT = 0.008  # m: how far the grow may slide the centre to hold the seen points with less growth
GROW_MAX = 1.6  # the grow never takes a side past this x the fitted one (a stray blob is no part of it)


def mirror_complete(p: np.ndarray, eye: Optional[np.ndarray], centre: Optional[np.ndarray] = None) -> np.ndarray:
    """The seen points plus their mirror image through the item's vertical centre line: the hidden back
    from the seen front. The centre (x, y; None: from the points) is halfway between the nearest and
    the farthest seen point along the horizontal line of sight (the head looks down on items: their
    tops run to the back) and in the middle of the silhouette across it.

    A plane mirror about the vertical plane through that centre facing the camera (the textbook
    completion) is exact only for an item square to the view: a cube turned 23 deg came out with a
    rounded footprint (e2 0.57) and 98 x 88 mm for 74 x 74. The plane mirror followed by the mirror
    about the line of sight's own vertical plane -- a half turn about the vertical centre line -- is
    the upright superquadric's own symmetry at any yaw, so that is what is used (the front's mirror
    across the line of sight is near the front itself: the two differ only for a turned item)."""
    if len(p) < 3:
        return p
    if centre is None:
        if eye is None:
            return p
        dv = p[:, :2].mean(0) - np.asarray(eye, float)[:2]
        nrm = float(np.linalg.norm(dv))
        if nrm < 1e-6:
            return p
        dv /= nrm
        side = np.array([-dv[1], dv[0]])
        along, across = p[:, :2] @ dv, p[:, :2] @ side
        (alo, ahi), (clo, chi) = np.percentile(along, [2, 98]), np.percentile(across, [2, 98])
        centre = (alo + ahi) / 2 * dv + (clo + chi) / 2 * side
    m = p.copy()
    m[:, :2] = 2 * np.asarray(centre, float)[:2] - p[:, :2]
    return np.r_[p, m]


def _pca_yaw(xy: np.ndarray) -> float:
    c = np.cov((xy - xy.mean(0)).T)
    w, v = np.linalg.eigh(c)
    a = v[:, int(np.argmax(w))]
    return float(math.atan2(a[1], a[0]))


def fit_superquadric(p: np.ndarray, surface_z: float, top: float, eye: Optional[np.ndarray] = None,
                     yaw0: Optional[float] = None, seed: int = 0) -> Optional[Dict]:
    """An upright superquadric round one item's points `p` (N, 3; floor frame), standing on `surface_z`,
    `top` tall (the top face's height above it). `eye`: the camera position (mirror completion).
    `yaw0`: a starting yaw (the top face's rectangle; None: the footprint's main axis).

    Returns pose (x, y, z centre, yaw), extents (full x, y, z: 2 x the half sizes), roundness (e1, e2),
    rms (m: the seen points to the grown surface), fit_rms (to the fitted one, before growing), grown
    (the x / y factor the never-too-small rule applied), or None (too few points, no fit, or none
    within GROW_MAX of the fitted one holds the seen points)."""
    from scipy.optimize import least_squares

    if len(p) < 20 or top < 0.005:
        return None
    rng = np.random.default_rng(seed)
    seen = p if len(p) <= MAX_PTS else p[rng.choice(len(p), MAX_PTS, replace=False)]
    seen = seen[(seen[:, 2] > surface_z + 0.002) & (seen[:, 2] < surface_z + top + 0.01)]  # the table, noise above the top
    if len(seen) < 20:
        return None
    az0 = top / 2  # the top face's height; the fit may raise it to a rounded top's crown (bottom on the surface)

    def unpack(x):
        return x[0], x[1], x[2], (abs(x[3]), abs(x[4]), x[7]), x[5], x[6]

    best, centre = None, None
    for _ in range(2):  # completed about the seen centre, then again about the fitted one
        q = mirror_complete(seen, eye, centre)

        def res(x):
            cx, cy, yaw, half, e1, e2 = unpack(x)
            return radial_distance(item_frame(q, (cx, cy, surface_z + half[2]), yaw), half, e1, e2)

        if best is not None:  # the second round starts from the first's answer only
            starts = [best.x]
        else:
            starts = []
            for yaw in [yaw0 if yaw0 is not None else _pca_yaw(q[:, :2])]:  # the top face's sides, else the main axis
                loc = item_frame(q, (0.0, 0.0, 0.0), yaw)
                lo, hi = np.percentile(loc[:, :2], [1, 99], axis=0)
                c_loc = (lo + hi) / 2
                c, s = math.cos(yaw), math.sin(yaw)
                cx, cy = c * c_loc[0] - s * c_loc[1], s * c_loc[0] + c * c_loc[1]
                hx, hy = max(0.004, (hi[0] - lo[0]) / 2), max(0.004, (hi[1] - lo[1]) / 2)
                starts += [np.array([cx, cy, yaw, hx, hy, e1, e2, az0]) for e1, e2 in STARTS]
        span = float(np.ptp(q[:, :2], axis=0).max())
        c0 = q[:, :2].mean(0)
        best_r = None
        for x0 in starts:
            lb = [c0[0] - span, c0[1] - span, x0[2] - math.pi / 2, 0.003, 0.003, E_MIN, E_MIN, az0 - 0.002]
            ub = [c0[0] + span, c0[1] + span, x0[2] + math.pi / 2, span + 0.01, span + 0.01, E_MAX, E_MAX, az0 + 0.006]
            x0 = np.clip(x0, np.array(lb) + 1e-9, np.array(ub) - 1e-9)
            try:
                r = least_squares(res, x0, bounds=(lb, ub), loss="soft_l1", f_scale=0.004, max_nfev=MAX_NFEV,
                                  x_scale=X_SCALE, ftol=1e-4, xtol=1e-4)
            except Exception:  # noqa: BLE001 -- a degenerate cloud: try the next start
                continue
            if best_r is None or r.cost < best_r.cost:
                best_r = r
        if best_r is None:
            return None
        best = best_r
        centre = best.x[:2]
    cx, cy, yaw, half, e1, e2 = unpack(best.x)
    cz = surface_z + half[2]
    loc = item_frame(seen, (cx, cy, cz), yaw)
    held = p if len(p) <= GROW_PTS else p[rng.choice(len(p), GROW_PTS, replace=False)]
    held = item_frame(held[held[:, 2] > surface_z + 0.002], (cx, cy, cz), yaw)
    fit_rms = _trimmed_rms(radial_distance(loc, half, e1, e2))
    grown, half, (dx, dy) = _grow(held, half, e1, e2)
    if grown is None:
        return None  # no shape near the fitted one holds what was seen: not this item's shape
    c, s_ = math.cos(yaw), math.sin(yaw)
    cx, cy = cx + c * dx - s_ * dy, cy + s_ * dx + c * dy
    loc = loc - [dx, dy, 0.0]
    yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2
    return dict(pose=(float(cx), float(cy), float(cz), float(yaw)), extents=tuple(float(2 * h) for h in half),
                roundness=(round(float(e1), 3), round(float(e2), 3)),
                rms=_trimmed_rms(radial_distance(loc, half, e1, e2)), fit_rms=fit_rms, grown=round(float(grown), 3))


def _trimmed_rms(d: np.ndarray) -> float:
    d2 = d ** 2
    if len(d2) >= 50:
        d2 = d2[d2 <= np.percentile(d2, 100 - SEEN_TRIM)]
    return float(np.sqrt(np.mean(d2)))


def _need(loc: np.ndarray, half, e1: float, e2: float) -> float:
    """The footprint factor k (ax, ay together; the height is measured) the shape needs to hold all but
    SEEN_TRIM % of the points `loc` (item frame) to within GROW_SLACK. Each point is first moved
    GROW_SLACK - MESH_SAG in toward the axis and down from the top / up from the bottom (the depth noise
    it may stick out by; MESH_SAG for the twin's mesh, whose facets lie that much inside the smooth
    surface at most); a point still above the top is left out (its height is the top face's, settled, as
    a box's). Then k in closed form: with A the footprint term and B the height term of F at k = 1,
    F_k = k^(-2/e1) A + B <= 1 <=> k >= (A / (1 - B))^(e1/2)."""
    ax, ay, az = (float(h) for h in half)
    give = max(0.0, GROW_SLACK - MESH_SAG)
    r = np.linalg.norm(loc[:, :2], axis=1)
    xy = loc[:, :2] * (np.maximum(0.0, r - give) / np.maximum(r, 1e-12))[:, None]
    z = np.abs(loc[:, 2]) - give
    keep = z < az
    xy, z = xy[keep], np.clip(z[keep], 0.0, None)
    if not len(z):
        return 1.0
    A = ((np.abs(xy[:, 0]) / ax) ** (2.0 / e2) + (np.abs(xy[:, 1]) / ay) ** (2.0 / e2)) ** (e2 / e1)
    B = (z / az) ** (2.0 / e1)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        k = np.where(B < 1.0, (A / np.maximum(1.0 - B, 1e-12)) ** (e1 / 2.0), np.where(A > 0, 1e6, 0.0))
    k = np.minimum(k, 1e6)  # a point at the very top off the axis: never held (a percentile of inf is nan)
    return float(np.percentile(k, 100 - SEEN_TRIM)) if len(k) >= 50 else float(k.max())


def _grow(loc: np.ndarray, half, e1: float, e2: float):
    """The smallest grow (_need) that holds the seen points, the shape's centre free to slide up to
    GROW_SHIFT in its own x / y (the fit's centre is a few mm off on a one-sided view: growing about it
    would grow both sides for one). Returns (k, half sizes, (dx, dy) in the item frame), k None past
    GROW_MAX."""
    ax, ay, az = (float(h) for h in half)
    steps = np.linspace(-GROW_SHIFT, GROW_SHIFT, 2 * int(round(GROW_SHIFT / 0.002)) + 1)
    best = (_need(loc, half, e1, e2), 0.0, 0.0)
    if best[0] > 1.0:
        for dx in steps:
            for dy in steps:
                k = _need(loc - [dx, dy, 0.0], half, e1, e2)
                if k < best[0] - 1e-6 or (abs(k - best[0]) <= 1e-6 and math.hypot(dx, dy) < math.hypot(*best[1:])):
                    best = (k, float(dx), float(dy))
    k, dx, dy = best
    k = max(1.0, k)
    if not k <= GROW_MAX:
        return None, (ax, ay, az), (0.0, 0.0)
    return k, (ax * k, ay * k, az), (dx, dy)
