"""Item size and coarse shape from one frame: metric 3-D points of the item's visible surface -> a cylinder
fit and a box fit (each with its residual), a shape class, and three dimensions.

Input is a point map (H x W x 3, metres, camera frame; from a metric depth model such as MoGe-2, or from a depth
image via `depth_to_points`) and the item's mask. One view sees only the near side, so the hidden side comes from
the fitted primitive (a cylinder's far half, a box's far faces) and, when the item rests on a seen support plane,
from the plane (the item reaches down to it). Protrusions the primitive does not explain (a handle) stay in the
dimensions because the visible points are kept alongside the primitive.

Pure numpy / scipy. No per-object cases: every threshold below is a named constant with its reason.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares

ShapeClass = Literal["round", "boxy", "irregular"]

# --- constants (each with its reason) --------------------------------------------------------------------------
EDGE_ERODE_PX = 2  # depth at a mask's edge mixes item and background ("flying pixels"); 2 px drops that rim
DEPTH_EDGE_MAX_SLOPE = 11.4  # tan(85 deg): between neighbouring pixels, depth changing more than 11.4 x the sideways
#                              step is a jump between surfaces (or a face too grazing to measure), not a surface
COMPONENT_REACH = 1.0  # a separate piece of the mask belongs to the item only if its depth is within one item
#                        width (the largest piece's sideways size) of the largest piece's depth range
MIN_POINTS = 50  # fewer valid points than this cannot constrain a 5-parameter cylinder plus a box
MAX_FIT_POINTS = 1500  # fits are subsampled to this many points: keeps one item under ~1 s on a laptop core
CYL_POLISH_STARTS = 2  # cylinder starts polished against the closed surface; the rest end in the same optimum or worse
EXTENT_TRIM_PERCENT = 0.5  # extents use the 0.5th..99.5th percentile: stray depth points live in the last 0.5 %;
#                             costs ~1 % of a side when points are spread evenly along it
LOSS_SCALE_M = 0.003  # robust-loss scale of the cylinder fit: a few mm is depth noise, more is a cap or a handle
CYL_INLIER_LOSS_SCALES = 2.0  # points within 2 loss scales (6 mm) of the robust cylinder take part in its final polish
MIN_RADIUS_M = 0.003  # thinner than a pencil lead is not an item the gripper handles; keeps the fit bounded
CYL_MAX_RADIUS_RATIO = 1.1  # a cylinder's radius may be at most 1.1 x the half-width seen across its axis (outline
#                             included): one view shows almost half the circumference, so a larger radius means the
#                             "cylinder" is really a flat face (a plane is a cylinder of infinite radius)
ROUND_WIN_RATIO = 0.7  # "round" needs the cylinder's residual under 0.7 x the box's: a cylinder claims a hidden half
#                        nobody saw, so when the two fit about equally the box (seen extent only) is the safer twin
BOX_YAW_STEP_DEG = 2.0  # box yaw search step about a face normal; 2 deg changes a 10 cm side by < 0.1 mm
FACE_RANSAC_ITERS = 200  # tries for the item's dominant flat face; 200 finds a face holding 20 % of points
FACE_INLIER_M = 0.003  # a point within 3 mm of a face plane belongs to it (same scale as depth noise)
PLANE_RANSAC_ITERS = 300  # tries for the support plane in the ring around the item
PLANE_INLIER_M = 0.005  # ring points within 5 mm of the plane count as table
PLANE_MIN_INLIER_FRACTION = 0.5  # under half the ring on one plane = no trustworthy table (clutter, a hand)
RING_GAP_PX = 6  # the ring starts this far outside the mask: skips the item's own blurred depth edge
RING_WIDTH_FRACTION = 0.5  # ring width as a share of the mask's larger side: wide enough to see table, not walls
RING_MIN_WIDTH_PX = 12  # floor on the ring width for small masks
RESTING_GAP_M = 0.015  # the item rests on the plane if its lowest points are within 1.5 cm of it
#                        (1.5 cm covers the rim lost to edge erosion plus plane error); farther = held in the air
IRREGULAR_REL_RESIDUAL = 0.06  # neither primitive fits if the better RMS residual exceeds 6 % of the item's size
#                                (the side of the cube with its box's volume): on a 7 cm item that is 4 mm,
#                                above depth noise and below a handle or spout
PRIMITIVE_SURFACE_POINTS = 1500  # samples of the fitted primitive's surface used to fill in the hidden side
RNG_SEED = 0  # all sampling is seeded: the same frame gives the same numbers


@dataclass(frozen=True)
class Plane:
    """n . p + d = 0, unit n pointing to the side the camera is on (so heights above it are positive)."""

    normal: np.ndarray
    d: float
    inlier_fraction: float

    def height(self, points: np.ndarray) -> np.ndarray:
        return points @ self.normal + self.d


@dataclass(frozen=True)
class PrimitiveFit:
    kind: Literal["cylinder", "box"]
    dims_m: tuple[float, float, float]  # sorted, largest first (a cylinder is diameter, diameter, height)
    residual_m: float  # RMS distance of the visible points to the primitive's closed surface
    pose: np.ndarray  # 4 x 4, camera_from_primitive; a cylinder's axis is its z, a box's sides are x, y, z
    size_m: tuple[float, float, float]  # in the primitive's own axes: (diameter, diameter, height) or (x, y, z)

    @property
    def volume_m3(self) -> float:
        if self.kind == "cylinder":
            return float(np.pi * (self.size_m[0] / 2) ** 2 * self.size_m[2])
        return float(np.prod(self.size_m))


@dataclass(frozen=True)
class ItemEstimate:
    dims_m: tuple[float, float, float]  # sorted, largest first; visible points plus the primitive's hidden side
    shape_class: ShapeClass
    cylinder: PrimitiveFit
    box: PrimitiveFit
    rel_residual_cylinder: float  # residual / item size (side of the cube with the box fit's volume)
    rel_residual_box: float
    n_points: int
    resting: bool  # a support plane was given and the item reaches it
    notes: tuple[str, ...] = field(default_factory=tuple)
    dims_round_m: tuple[float, float, float] = (0.0, 0.0, 0.0)  # the dimensions if the hidden side is the cylinder's
    dims_boxy_m: tuple[float, float, float] = (0.0, 0.0, 0.0)  # ... if it is the box's (both kept: the class is a weak call)
    centroid_m: tuple[float, float, float] = (0.0, 0.0, 0.0)  # mean of the seen points, camera frame
    plane_distance_m: float | None = None  # camera to the support plane, when one was seen (resting or not)

    @property
    def primitive(self) -> PrimitiveFit:
        """The primitive the dimensions were completed with (the box for an irregular item)."""
        return self.cylinder if self.shape_class == "round" else self.box


# --- points from a frame ---------------------------------------------------------------------------------------
def depth_to_points(depth_m: np.ndarray, K: tuple[float, float, float, float]) -> np.ndarray:
    """H x W depth (metres along the optical axis) -> H x W x 3 camera-frame points. Invalid depth (<= 0, nan)
    gives nan points."""
    fx, fy, cx, cy = K
    h, w = depth_m.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    z = np.where(np.isfinite(depth_m) & (depth_m > 0), depth_m, np.nan).astype(np.float64)
    return np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=-1)


def erode(mask: np.ndarray, px: int) -> np.ndarray:
    return ndimage.binary_erosion(mask, iterations=px) if px > 0 else mask.astype(bool)


def depth_edges(points_map: np.ndarray, max_slope: float = DEPTH_EDGE_MAX_SLOPE) -> np.ndarray:
    """Pixels on a depth jump: towards a 4-neighbour, depth changes more than max_slope times the pixel's
    sideways footprint at that depth. A depth model smears such a jump over a few pixels ("bleeding" from the
    item into what is behind it)."""
    z = points_map[..., 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        rays = points_map[..., :2] / z[..., None]  # the pixel's direction: does not depend on its depth
    edge = np.zeros(z.shape, dtype=bool)
    for axis in (0, 1):
        dz = np.abs(np.diff(z, axis=axis))
        dr = np.linalg.norm(np.diff(rays, axis=axis), axis=-1)
        a = [slice(None)] * 2
        b = [slice(None)] * 2
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        with np.errstate(invalid="ignore"):
            steep = dz > max_slope * dr * np.minimum(z[tuple(a)], z[tuple(b)])  # nan compares False
        edge[tuple(a)] |= steep
        edge[tuple(b)] |= steep
    return edge


def _interior(points_map: np.ndarray, mask: np.ndarray, erode_px: int) -> np.ndarray:
    """The item's own pixels: at least erode_px from the mask's outline and from any depth jump inside it, and,
    of the connected pieces that leaves, the largest plus any piece at a depth the largest could reach (a piece
    farther off than the largest piece is wide is background showing through a sloppy mask, or a hand in front)."""
    finite = np.isfinite(points_map).all(axis=-1)
    inner = erode(mask.astype(bool) & finite & ~depth_edges(points_map), erode_px)
    labels, n = ndimage.label(inner)
    if n <= 1:
        return inner
    sizes = ndimage.sum_labels(inner, labels, index=np.arange(1, n + 1))
    main = int(np.argmax(sizes)) + 1
    pm = points_map[labels == main]
    reach = COMPONENT_REACH * float(max(np.ptp(pm[:, 0]), np.ptp(pm[:, 1])))
    z_lo, z_hi = float(pm[:, 2].min()) - reach, float(pm[:, 2].max()) + reach
    z_med = ndimage.median(points_map[..., 2], labels, index=np.arange(1, n + 1))
    keep = np.nonzero((z_med >= z_lo) & (z_med <= z_hi))[0] + 1
    return np.isin(labels, keep)


def item_points(points_map: np.ndarray, mask: np.ndarray, erode_px: int = EDGE_ERODE_PX) -> np.ndarray:
    """The item's visible surface: finite points under the mask, kept away from its outline and from depth
    jumps (see `_interior`). Raises ValueError if fewer than MIN_POINTS are left: the item is too small or too
    thin in this image to measure."""
    m = _interior(points_map, mask, erode_px)
    if m.sum() < MIN_POINTS:
        raise ValueError(f"only {int(m.sum())} usable pixels under the mask (need {MIN_POINTS})")
    return points_map[m].astype(np.float64)


def rim_points(points_map: np.ndarray, mask: np.ndarray, erode_px: int = EDGE_ERODE_PX) -> np.ndarray:
    """The mask pixels `item_points` left out, each moved along its own ray to the depth of the nearest interior
    pixel. Their depth is a guess (held flat: extrapolating it amplifies exactly the smeared depth these pixels
    were dropped for), but their direction is exact, so they give back the width that erosion took off the
    item's outline. For extents only, never for fitting."""
    finite = np.isfinite(points_map).all(axis=-1)
    inner = _interior(points_map, mask, erode_px)
    rim = mask.astype(bool) & finite & ~inner
    if inner.sum() < MIN_POINTS or not rim.any():
        return np.zeros((0, 3))
    iy, ix = ndimage.distance_transform_edt(~inner, return_distances=False, return_indices=True)
    z = points_map[..., 2]
    p = points_map[rim].astype(np.float64)
    return p * (z[iy[rim], ix[rim]] / p[:, 2])[:, None]


def _ransac_plane(pts: np.ndarray, iters: int, inlier_m: float, rng: np.random.Generator):
    best_n, best_d, best_count = None, 0.0, -1
    if len(pts) < 3:
        return None, 0.0, 0
    idx = rng.integers(0, len(pts), size=(iters, 3))
    a, b, c = pts[idx[:, 0]], pts[idx[:, 1]], pts[idx[:, 2]]
    n = np.cross(b - a, c - a)
    norm = np.linalg.norm(n, axis=1)
    ok = norm > 1e-12
    n[ok] /= norm[ok, None]
    for i in np.nonzero(ok)[0]:
        d = -float(n[i] @ a[i])
        count = int((np.abs(pts @ n[i] + d) < inlier_m).sum())
        if count > best_count:
            best_n, best_d, best_count = n[i], d, count
    if best_n is None:
        return None, 0.0, 0
    inl = pts[np.abs(pts @ best_n + best_d) < inlier_m]
    c0 = inl.mean(axis=0)  # least-squares refit on the inliers
    n_ref = np.linalg.svd(inl - c0, full_matrices=False)[2][-1]
    return n_ref, -float(n_ref @ c0), best_count


def fit_support_plane(points_map: np.ndarray, mask: np.ndarray, exclude: np.ndarray | None = None) -> Plane | None:
    """The plane the item stands on, from the ring of pixels around its mask (other items' masks can be passed in
    `exclude`). None if the ring does not hold one clear plane."""
    mask = mask.astype(bool)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    side = max(ys.max() - ys.min(), xs.max() - xs.min()) + 1
    width = max(RING_MIN_WIDTH_PX, int(round(RING_WIDTH_FRACTION * side)))
    inner = ndimage.binary_dilation(mask, iterations=RING_GAP_PX)
    y0, y1 = max(0, ys.min() - RING_GAP_PX - width), min(mask.shape[0], ys.max() + RING_GAP_PX + width + 1)
    x0, x1 = max(0, xs.min() - RING_GAP_PX - width), min(mask.shape[1], xs.max() + RING_GAP_PX + width + 1)
    ring = np.zeros_like(mask)
    ring[y0:y1, x0:x1] = True  # a box-shaped ring: cheap, and the plane fit does not care about its outline
    ring &= ~inner & np.isfinite(points_map).all(axis=-1)
    if exclude is not None:
        ring &= ~exclude.astype(bool)
    pts = points_map[ring].astype(np.float64)
    if len(pts) < MIN_POINTS:
        return None
    rng = np.random.default_rng(RNG_SEED)
    if len(pts) > 4 * MAX_FIT_POINTS:
        pts = pts[rng.choice(len(pts), 4 * MAX_FIT_POINTS, replace=False)]
    n, d, count = _ransac_plane(pts, PLANE_RANSAC_ITERS, PLANE_INLIER_M, rng)
    if n is None or count / len(pts) < PLANE_MIN_INLIER_FRACTION:
        return None
    if d < 0:  # the camera is at the origin: its height n.0 + d must be positive
        n, d = -n, -d
    return Plane(normal=n, d=float(d), inlier_fraction=count / len(pts))


# --- primitives ------------------------------------------------------------------------------------------------
def _trimmed_range(x: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(x, [EXTENT_TRIM_PERCENT, 100.0 - EXTENT_TRIM_PERCENT])
    return float(lo), float(hi)


def _frame_from_axis(axis: np.ndarray) -> np.ndarray:
    """A right-handed 3 x 3 frame (columns x, y, z) whose z is `axis`."""
    z = axis / np.linalg.norm(axis)
    ref = np.eye(3)[int(np.argmin(np.abs(z)))]
    x = np.cross(ref, z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], axis=1)


def _pose(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def closed_cylinder_distance(local: np.ndarray, radius: float, z_lo: float, z_hi: float) -> np.ndarray:
    """Distance of points (in the cylinder's frame, axis = z through the origin) to its closed surface."""
    r = np.hypot(local[:, 0], local[:, 1])
    dr = r - radius
    dz = np.maximum(z_lo - local[:, 2], local[:, 2] - z_hi)  # > 0 outside the caps
    inside = (dr <= 0) & (dz <= 0)
    out = np.hypot(np.maximum(dr, 0.0), np.maximum(dz, 0.0))
    return np.where(inside, np.minimum(-dr, -dz), out)


def box_distance(local: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Distance of points (in the box's frame) to the surface of the box [lo, hi]."""
    below, above = lo - local, local - hi
    outside = np.maximum(np.maximum(below, above), 0.0)
    d_out = np.linalg.norm(outside, axis=1)
    d_in = np.minimum(-below, -above).min(axis=1)  # distance to the nearest face when inside
    return np.where(d_out > 0, d_out, np.maximum(d_in, 0.0))


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def _robust_cost(d: np.ndarray) -> float:
    """Mean bounded loss (arctan, scale LOSS_SCALE_M) of distances: how well most points fit, outliers capped."""
    return float(np.mean(np.arctan(np.square(d / LOSS_SCALE_M))))


class _CylinderProblem:
    """A cylinder near a starting axis: p = (axis tilt x, axis tilt y, centre x, centre y, radius) in a frame
    whose z is the starting axis."""

    def __init__(self, pts: np.ndarray, extent_pts: np.ndarray, width_pts: np.ndarray, axis0: np.ndarray, toward_cam: bool):
        self.pts, self.extent_pts = pts, extent_pts
        self.F = F = _frame_from_axis(axis0)
        local = pts @ F
        c2 = local[:, :2].mean(axis=0)
        wl = width_pts @ F
        (x_lo, x_hi), (y_lo, y_hi) = _trimmed_range(wl[:, 0]), _trimmed_range(wl[:, 1])
        half_width = max(x_hi - x_lo, y_hi - y_lo) / 2
        r_max = max(CYL_MAX_RADIUS_RATIO * half_width, 2 * MIN_RADIUS_M)
        r0 = min(max(half_width, MIN_RADIUS_M), r_max)
        if toward_cam:  # one view shows the near side: the axis lies behind the seen surface, away from the camera
            view = pts.mean(axis=0) @ F
            v2 = view[:2] / (np.linalg.norm(view[:2]) + 1e-12)
            c2 = c2 + v2 * r0 * (2 / np.pi)  # the centroid of a half-circle arc sits 2R/pi in front of the axis
        span = 4 * max(half_width, MIN_RADIUS_M)
        self.lb = np.array([-1.0, -1.0, c2[0] - span, c2[1] - span, MIN_RADIUS_M])  # tilt within 45 deg of the start
        self.ub = np.array([1.0, 1.0, c2[0] + span, c2[1] + span, r_max])
        self.p = np.clip(np.array([0.0, 0.0, c2[0], c2[1], r0]), self.lb + 1e-9, self.ub - 1e-9)

    def _unpack(self, p):
        axis = self.F @ np.array([p[0], p[1], 1.0])
        axis /= np.linalg.norm(axis)
        return axis, self.F @ np.array([p[2], p[3], 0.0]), p[4]

    def wall(self, p) -> np.ndarray:
        axis, centre, r = self._unpack(p)
        v = self.pts - centre
        return np.linalg.norm(v - np.outer(v @ axis, axis), axis=1) - r

    def closed(self, p):
        axis, centre, r = self._unpack(p)
        Fc = _frame_from_axis(axis)
        z_lo, z_hi = _trimmed_range(self.extent_pts @ axis)
        origin = centre - axis * (centre @ axis) + axis * (z_lo + z_hi) / 2
        h = z_hi - z_lo
        return closed_cylinder_distance((self.pts - origin) @ Fc, r, -h / 2, h / 2), Fc, origin, r, h

    def solve(self, closed_surface: bool) -> float:
        """One robust least-squares pass (bounded loss, so caps, handles and stray points do not pull the wall).
        Returns the robust cost against the closed surface."""
        fun = (lambda p: self.closed(p)[0]) if closed_surface else self.wall
        try:
            self.p = least_squares(fun, self.p, bounds=(self.lb, self.ub), loss="arctan", f_scale=LOSS_SCALE_M).x
        except ValueError:
            return float("inf")
        return _robust_cost(self.closed(self.p)[0])

    def polish_inliers(self) -> None:
        """Plain least squares on the points the robust passes left within CYL_INLIER_LOSS_SCALES of the surface:
        exact on clean data, and what sticks out (a handle) stays out."""
        inl = np.abs(self.closed(self.p)[0]) < CYL_INLIER_LOSS_SCALES * LOSS_SCALE_M
        if inl.sum() < MIN_POINTS:
            return
        try:
            self.p = least_squares(lambda p: self.closed(p)[0][inl], self.p, bounds=(self.lb, self.ub)).x
        except ValueError:
            pass

    def fit(self) -> PrimitiveFit:
        d, Fc, origin, r, h = self.closed(self.p)
        size = (float(2 * r), float(2 * r), float(h))
        return PrimitiveFit("cylinder", tuple(sorted(size, reverse=True)), _rms(d), _pose(Fc, origin), size)


def fit_cylinder(pts: np.ndarray, extent_pts: np.ndarray, width_pts: np.ndarray, axes: list[np.ndarray],
                 full_surface: bool) -> PrimitiveFit:
    """The best cylinder over several starting axes: the wall alone from every start, then the best
    CYL_POLISH_STARTS polished against the closed surface (caps included). Chosen by robust cost; the residual
    reported is the plain RMS to the closed surface."""
    problems = [_CylinderProblem(pts, extent_pts, width_pts, a, toward) for a in axes for toward in ((False,) if full_surface else (True, False))]
    scored = sorted(((pr.solve(closed_surface=False), i) for i, pr in enumerate(problems)))
    best = min(((problems[i].solve(closed_surface=True), i) for _, i in scored[:CYL_POLISH_STARTS]))
    if not np.isfinite(best[0]):
        raise ValueError("cylinder fit failed for every start")
    problems[best[1]].polish_inliers()
    return problems[best[1]].fit()


def _fit_box_about(pts: np.ndarray, extent_pts: np.ndarray, normal: np.ndarray) -> PrimitiveFit:
    F0 = _frame_from_axis(normal)
    best: tuple[float, float, PrimitiveFit] | None = None
    for yaw in np.deg2rad(np.arange(0.0, 90.0, BOX_YAW_STEP_DEG)):
        c, s = np.cos(yaw), np.sin(yaw)
        F = F0 @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        le = extent_pts @ F
        rng_ = np.array([_trimmed_range(le[:, k]) for k in range(3)])
        lo, hi = rng_[:, 0], rng_[:, 1]
        res = _rms(box_distance(pts @ F, lo, hi))
        size = tuple(float(x) for x in (hi - lo))
        vol = float(np.prod(hi - lo))
        key = (round(res, 4), vol)  # equal residual to 0.1 mm (one flat face fits any yaw): take the tighter box
        if best is None or key < best[:2]:
            fit = PrimitiveFit("box", tuple(sorted(size, reverse=True)), res, _pose(F, F @ ((lo + hi) / 2)), size)
            best = (key[0], key[1], fit)
    assert best is not None
    return best[2]


def _grown(prim: PrimitiveFit, extent_pts: np.ndarray) -> PrimitiveFit:
    """The fitted primitive, lengthened to the extent points (a cylinder along its axis only: its diameter is the
    fit's; a box along all three sides). Its residual stays the fit's."""
    R, t = prim.pose[:3, :3], prim.pose[:3, 3]
    local = (extent_pts - t) @ R
    lo, hi = np.array([_trimmed_range(local[:, k]) for k in range(3)]).T
    if prim.kind == "cylinder":
        size = (prim.size_m[0], prim.size_m[1], float(hi[2] - lo[2]))
        centre = np.array([0.0, 0.0, (lo[2] + hi[2]) / 2])
    else:
        size = tuple(float(x) for x in (hi - lo))
        centre = (lo + hi) / 2
    return PrimitiveFit(prim.kind, tuple(sorted(size, reverse=True)), prim.residual_m, _pose(R, t + R @ centre), size)


def primitive_surface(fit: PrimitiveFit, n: int = PRIMITIVE_SURFACE_POINTS, seed: int = RNG_SEED) -> np.ndarray:
    """n points on the primitive's closed surface, in the camera frame."""
    rng = np.random.default_rng(seed)
    if fit.kind == "cylinder":
        r, h = fit.size_m[0] / 2, fit.size_m[2]
        side, cap = 2 * np.pi * r * h, np.pi * r * r
        which = rng.random(n) < side / (side + 2 * cap)
        ang = rng.random(n) * 2 * np.pi
        rad = np.where(which, r, r * np.sqrt(rng.random(n)))
        z = np.where(which, (rng.random(n) - 0.5) * h, np.where(rng.random(n) < 0.5, -h / 2, h / 2))
        local = np.c_[rad * np.cos(ang), rad * np.sin(ang), z]
    else:
        s = np.asarray(fit.size_m)
        areas = np.array([s[1] * s[2], s[0] * s[2], s[0] * s[1]])
        ax = rng.choice(3, size=n, p=areas / areas.sum())
        local = (rng.random((n, 3)) - 0.5) * s
        local[np.arange(n), ax] = np.where(rng.random(n) < 0.5, -0.5, 0.5) * s[ax]
    return local @ fit.pose[:3, :3].T + fit.pose[:3, 3]


def _completed_dims(pts: np.ndarray, prim: PrimitiveFit) -> tuple[float, float, float]:
    """Extents of the visible points together with the primitive's surface, in the primitive's frame (for a
    cylinder: yaw about its axis chosen for the smallest footprint)."""
    allp = np.vstack([pts, primitive_surface(prim)])
    if prim.kind == "cylinder":
        return _fit_box_about(allp, allp, prim.pose[:3, 2]).dims_m
    return _box_extents(allp, prim.pose[:3, :3])


def _box_extents(pts: np.ndarray, F: np.ndarray) -> tuple[float, float, float]:
    le = pts @ F
    ext = [hi - lo for lo, hi in (_trimmed_range(le[:, k]) for k in range(3))]
    return tuple(sorted((float(e) for e in ext), reverse=True))  # type: ignore[return-value]


def estimate_item(points: np.ndarray, plane: Plane | None = None, rim: np.ndarray | None = None,
                  extra_axes: np.ndarray | None = None, full_surface: bool = False) -> ItemEstimate:
    """Size and coarse shape of an item from points on its surface (N x 3, metres).

    plane: the support plane if one was seen; used only when the item's lowest points reach it (`resting`).
    rim: `rim_points` of the same mask (outline pixels with guessed depth); widen extents, never used for fits.
    extra_axes: more candidate directions (rows) for the cylinder axis / box normal, e.g. a mesh's box axes.
    full_surface: the points cover the whole surface (a mesh sample), not one camera's view.
    """
    pts = np.asarray(points, dtype=np.float64)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < MIN_POINTS:
        raise ValueError(f"need at least {MIN_POINTS} finite points, got {len(pts)}")
    rng = np.random.default_rng(RNG_SEED)
    n_all = len(pts)
    if len(pts) > MAX_FIT_POINTS:
        pts = pts[rng.choice(len(pts), MAX_FIT_POINTS, replace=False)]
    notes: list[str] = []

    # support: what the primitives are fitted to and their residuals measured on (seen points, plus their
    # shadows on the plane when resting). extent: support plus the outline's rim points, for sizes only.
    support, extent_pts = pts, pts
    if rim is not None and len(rim):
        rim = np.asarray(rim, dtype=np.float64)
        if len(rim) > MAX_FIT_POINTS:
            rim = rim[rng.choice(len(rim), MAX_FIT_POINTS, replace=False)]
        extent_pts = np.vstack([pts, rim])
    seen_pts = extent_pts  # seen points with their outline, before any shadow points
    resting = False
    if plane is not None:
        h = plane.height(extent_pts)
        resting = bool(np.percentile(h, EXTENT_TRIM_PERCENT) < RESTING_GAP_M)
        if resting:  # the item reaches down to the plane under every seen point: add those "shadow" points
            keep = h > 0
            extent_pts = np.vstack([extent_pts, extent_pts[keep] - np.outer(h[keep], plane.normal)])
            hp = plane.height(pts)
            support = np.vstack([pts, pts[hp > 0] - np.outer(hp[hp > 0], plane.normal)])
        else:
            notes.append("plane seen but item not on it")

    pca = np.linalg.svd(pts - pts.mean(axis=0), full_matrices=False)[2]
    face_n, _, _ = _ransac_plane(pts, FACE_RANSAC_ITERS, FACE_INLIER_M, rng)
    candidates = list(pca)
    if face_n is not None:
        candidates.append(face_n)
    if resting and plane is not None:
        candidates.append(plane.normal)
    if extra_axes is not None:
        candidates.extend(np.asarray(extra_axes, dtype=np.float64))

    cylinder = _grown(fit_cylinder(pts, support, seen_pts, candidates, full_surface), extent_pts)
    box = _grown(min((_fit_box_about(pts, support, a) for a in candidates), key=lambda f: (round(f.residual_m, 4), f.volume_m3)),
                 extent_pts)

    size = float(np.cbrt(np.prod(np.maximum(box.dims_m, MIN_RADIUS_M))))
    rel_c, rel_b = cylinder.residual_m / size, box.residual_m / size
    dims_round, dims_boxy = _completed_dims(extent_pts, cylinder), _completed_dims(extent_pts, box)
    if min(rel_c, rel_b) > IRREGULAR_REL_RESIDUAL:
        shape: ShapeClass = "irregular"
        dims = box.dims_m
    elif rel_c < ROUND_WIN_RATIO * rel_b:
        shape = "round"
        dims = dims_round
    else:
        shape = "boxy"
        dims = dims_boxy
    c = pts.mean(axis=0)
    return ItemEstimate(dims_m=dims, shape_class=shape, cylinder=cylinder, box=box, rel_residual_cylinder=rel_c,
                        rel_residual_box=rel_b, n_points=n_all, resting=resting, notes=tuple(notes),
                        dims_round_m=dims_round, dims_boxy_m=dims_boxy, centroid_m=(float(c[0]), float(c[1]), float(c[2])),
                        plane_distance_m=None if plane is None else float(plane.d))


def estimate_from_frame(points_map: np.ndarray, mask: np.ndarray, use_plane: bool = True,
                        exclude: np.ndarray | None = None) -> ItemEstimate:
    """The whole per-frame path: mask -> visible points (+ the support plane from the ring around the mask)."""
    plane = fit_support_plane(points_map, mask, exclude) if use_plane else None
    return estimate_item(item_points(points_map, mask), plane, rim=rim_points(points_map, mask))
