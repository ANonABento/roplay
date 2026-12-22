"""The pieces a shape fit is made of: the top face and its outline, the box's and the cylinder's fit, an open top's
rim, widths from the silhouette and from the colour mask, the superquadric's choice, a mask as rays, depth's cover of a
mask (moved from roplay/perception/eyes/objects.py, which still offers every name). `fit_shape` itself, which puts them
together, stays in objects.py: tests set `objects._top_outline`, and it reads that name there.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree

from roplay.perception.eyes.objects_common import (ERODE_PX, HOLLOW_DROP, HOLLOW_IN, SIL_TRIM, SQUARE_TOP, SQ_GAIN,
                                                   SQ_PRIMITIVE, SQ_TOL, TOP_BAND, TOP_DENSE, TOP_FACE, TOP_MIN_PTS,
                                                   _main_blob, _min_rect)
from roplay.perception.eyes.scene import SceneView


# --- shape -------------------------------------------------------------------------------------------
def _circle(xy: np.ndarray) -> Tuple[float, float, float, float]:
    """Least-squares circle (Kasa, then a few Gauss-Newton steps): centre, radius, rms."""
    A = np.c_[2 * xy, np.ones(len(xy))]
    (cx, cy, k), *_ = np.linalg.lstsq(A, (xy ** 2).sum(1), rcond=None)
    r = math.sqrt(max(1e-9, k + cx * cx + cy * cy))
    c = np.array([cx, cy])
    for _ in range(10):
        d = xy - c
        dist = np.linalg.norm(d, axis=1) + 1e-12
        J = np.c_[-d / dist[:, None], -np.ones(len(xy))]
        res = dist - r
        step, *_ = np.linalg.lstsq(J, -res, rcond=None)
        c, r = c + step[:2], r + step[2]
    rms = float(np.sqrt(np.mean((np.linalg.norm(xy - c, axis=1) - r) ** 2)))
    return float(c[0]), float(c[1]), float(abs(r)), rms


def _squareness(xy: np.ndarray) -> float:
    """Footprint hull area / its smallest rectangle's area: ~0.79 for a round top (or the half disc a
    can's front shows), ~1 for a box's. The head looks down on items, so their tops are in view."""
    if len(xy) < 5:
        return 1.0
    try:
        hull = ConvexHull(xy)
    except Exception:
        return 1.0
    _, _, size = _min_rect(xy, trim=0.0)
    return float(hull.volume / max(1e-9, size[0] * size[1]))


def _top_face(p: np.ndarray, surface_z: float) -> Tuple[float, np.ndarray]:
    """Height of the top and the top face's points (x, y). The top is the 75th percentile of the
    points within TOP_BAND of the 98th: the 98th alone rides the depth noise above a flat top (a
    7.5 cm cube read 8.0, cans +3 mm). The face is its largest connected piece (1 cm links): a
    stray blob the mask took in at the same height doesn't stretch its outline."""
    h = p[:, 2] - surface_z
    band = h[h > float(np.percentile(h, 98)) - TOP_BAND]
    top = float(np.percentile(band, 75))
    T = p[np.abs(h - float(np.median(band))) < TOP_FACE, :2]
    if len(T) >= TOP_MIN_PTS:
        pairs = cKDTree(T).query_pairs(0.01, output_type="ndarray")
        g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(T), len(T)))
        _, lab = connected_components(g, directed=False)
        T = T[lab == np.bincount(lab).argmax()]
    return top, T


def _top_outline(T: np.ndarray, cell: float = 0.005) -> Tuple[Optional[str], float]:
    """"box" (a rectangle: its corners are there), "round" (a disc) or None (too few points, or not a
    face: a rim arc), from the top face's points; and the score (hull/rectangle - hull/circle: ~+0.36
    for a square, ~-0.21 for a disc)."""
    if len(T) < TOP_MIN_PTS:
        return None, 0.0
    try:
        hull = ConvexHull(T)
    except Exception:
        return None, 0.0
    area = float(hull.volume)
    _, a, size = _min_rect(T, trim=0.0)
    if min(size) < 0.01:
        return None, 0.0
    # a face fills its outline (a rim seen edge-on is an arc: its hull is empty inside)
    c, s = math.cos(a), math.sin(a)
    q = T @ np.array([[c, -s], [s, c]])
    lo = q.min(0)
    n = np.maximum(1, np.ceil((q.max(0) - lo) / cell).astype(int))
    occ = np.zeros(n, bool)
    ij = np.minimum(((q - lo) / cell).astype(int), n - 1)
    occ[ij[:, 0], ij[:, 1]] = True
    occ = ndimage.binary_closing(np.pad(occ, 1))[1:-1, 1:-1]
    if occ.sum() * cell * cell < TOP_DENSE * area:
        return None, 0.0
    _, _, r, _ = _circle(T[hull.vertices])
    score = area / float(size[0] * size[1]) - area / (math.pi * r * r)
    return ("box" if score > SQUARE_TOP else "round"), float(score)


def _rect_yaw(xy: np.ndarray, trim: float = 2.0) -> float:
    """Yaw of the smallest rectangle around xy, measured on `trim`..100-`trim` percentiles (a few
    stray points tilt the hull's rectangle: 11 deg on a real cube top). In [0, pi/2)."""
    best = (math.inf, 0.0)
    for a in np.radians(np.arange(0.0, 90.0, 1.0)):
        c, s = math.cos(a), math.sin(a)
        q = xy @ np.array([[c, -s], [s, c]])
        lo, hi = np.percentile(q, [trim, 100 - trim], axis=0)
        area = float(np.prod(hi - lo))
        if area < best[0]:
            best = (area, float(a))
    return best[1]


def _rect_at(xy: np.ndarray, a: float, trim: float = 1.5) -> Tuple[np.ndarray, float, np.ndarray]:
    """Rectangle around xy with its sides along yaw `a`: centre (2,), yaw (along the long side, in
    (-pi/2, pi/2]), size (2,), from `trim`..100-`trim` percentiles."""
    c, s = math.cos(a), math.sin(a)
    R = np.array([[c, s], [-s, c]])
    q = xy @ R.T
    lo, hi = np.percentile(q, trim, axis=0), np.percentile(q, 100 - trim, axis=0)
    centre = ((lo + hi) / 2) @ R
    size = hi - lo
    if size[0] < size[1]:
        a += math.pi / 2
        size = size[::-1]
    return centre, (a + math.pi / 2) % math.pi - math.pi / 2, size


def _box_rms(p: np.ndarray, centre: np.ndarray, yaw: float, half: np.ndarray, trim: float = 1.0) -> float:
    """rms distance of the points to the box's surface, the worst `trim` % left out (as its sides are:
    a few stray points the mask took in, 15 cm off, failed a real cube's fit)."""
    c, s = math.cos(yaw), math.sin(yaw)
    loc = (p - centre) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    q = np.abs(loc) - half
    outside = np.linalg.norm(np.maximum(q, 0), axis=1)
    inside = np.minimum(q.max(1), 0)
    d2 = (outside + inside) ** 2
    if trim > 0 and len(d2) >= 50:
        d2 = d2[d2 <= np.percentile(d2, 100 - trim)]
    return float(np.sqrt(np.mean(d2)))


def _cyl_rms(p: np.ndarray, c: np.ndarray, r: float, surface_z: float, top: float, trim: float = 1.0) -> float:
    """rms distance of the points to an upright cylinder's whole surface (side, top and bottom), the worst
    `trim` % left out (as _box_rms)."""
    dr = np.linalg.norm(p[:, :2] - np.asarray(c)[:2], axis=1) - r
    dz = np.abs(p[:, 2] - (surface_z + top / 2)) - top / 2
    d2 = (np.hypot(np.maximum(dr, 0), np.maximum(dz, 0)) + np.minimum(np.maximum(dr, dz), 0)) ** 2
    if trim > 0 and len(d2) >= 50:
        d2 = d2[d2 <= np.percentile(d2, 100 - trim)]
    return float(np.sqrt(np.mean(d2)))


def seen_through_top(p: np.ndarray, h: np.ndarray, top: float) -> float:
    """Share of the points more than HOLLOW_DROP under the top that lie inside the top band's outline (its hull,
    shrunk to HOLLOW_IN about the band's middle: a side's points sit on the outline's edge, and depth noise widens
    the top). From a camera above, a solid's top hides what is under it: points seen there mean the top is open (a
    cup, a bowl: depth sees the inside of the far wall) or clear. 0 when there is too little."""
    band = p[h > top - TOP_BAND, :2]
    low = p[h < top - HOLLOW_DROP, :2]
    if len(band) < 10 or len(low) < 10:
        return 0.0
    try:
        hull = ConvexHull(band)
    except Exception:
        return 0.0
    c = band.mean(0)
    # inside the shrunk hull: every edge's line (a x + b y + e <= 0 inside), moved in about c
    eq = hull.equations
    off = eq[:, 2] * HOLLOW_IN - (1 - HOLLOW_IN) * (eq[:, :2] @ c)
    return float(((low @ eq[:, :2].T + off) <= 0).all(1).mean())


def _rim_not_front(band: np.ndarray, eye: Optional[np.ndarray]) -> bool:
    """The top band's points (x, y) are not the front arc of a rim: their middle (across the line of sight) is not
    nearer the camera than their ends. An open top shows its far rim (and the near one, or not); a solid seen without
    its lid shows the front arc of its top edge, whose middle is the nearest part (a can's front half: the points
    under its rim lie inside the arc's hull just as a cup's inside does)."""
    c0 = band.mean(0)
    dv = c0 - (eye[:2] if eye is not None else np.zeros(2))
    dv /= max(1e-9, np.linalg.norm(dv))
    along, across = band @ dv, band @ np.array([-dv[1], dv[0]])
    lo, hi = np.percentile(across, [SIL_TRIM, 100 - SIL_TRIM])
    r, m = (hi - lo) / 2, (hi + lo) / 2
    mid, ends = np.abs(across - m) < 0.5 * r, np.abs(across - m) > 0.7 * r
    if mid.sum() < 5 or ends.sum() < 5:
        return False
    return bool(np.median(along[mid]) > np.median(along[ends]) - 0.5 * r)


def _rim_circle(band: np.ndarray, eye: Optional[np.ndarray], edge_m: float) -> Tuple[np.ndarray, float, float]:
    """An open top's rim from the top band's points (x, y): what depth sees of it is the far half (the near lip's
    inside is hidden, its outside often missed), so the radius is the band's width across the line of sight and the
    centre one radius in front of its back, then the centre by least squares with the radius held (as the cylinder
    from its front). Returns centre (2,), radius, rms."""
    c0 = band.mean(0)
    dv = c0 - (eye[:2] if eye is not None else np.zeros(2))
    dv /= max(1e-9, np.linalg.norm(dv))
    side = np.array([-dv[1], dv[0]])
    along, across = band @ dv, band @ side
    lo, hi = np.percentile(across, [SIL_TRIM, 100 - SIL_TRIM])
    r = (hi - lo) / 2 + edge_m
    c = (float(np.percentile(along, 100 - 5)) - r) * dv + (lo + hi) / 2 * side
    for _ in range(8):
        d = band - c
        dist = np.linalg.norm(d, axis=1) + 1e-12
        step, *_ = np.linalg.lstsq(-d / dist[:, None], -(dist - r), rcond=None)
        c = c + step
    rms = float(np.sqrt(np.mean((np.linalg.norm(band - c, axis=1) - r) ** 2)))
    return c, float(r), rms


def colour_width(sil: Tuple[np.ndarray, np.ndarray], centre: np.ndarray, eye: np.ndarray, z_lo: float, z_hi: float,
                 px_m: float = 0.0) -> Optional[Tuple[float, float]]:
    """The colour mask's width across the line of sight at the item (m) and its middle's offset across from `centre`
    (m, + to the left of the line of sight): its pixels' rays (`sil`: camera centre, unit directions) met with the
    upright plane through `centre` square to the line of sight, the hits between heights z_lo..z_hi only (the part
    depth missed). px_m: one pixel at the item, given back once (half a pixel at each edge: the outer pixels' centres
    are half a pixel in). None when too few rays hit that part."""
    o, d = sil
    dv = np.asarray(centre[:2], float) - np.asarray(eye[:2], float)
    dv /= max(1e-9, np.linalg.norm(dv))
    side = np.array([-dv[1], dv[0]])
    den = d[:, :2] @ dv
    ok = np.abs(den) > 1e-6
    t = np.where(ok, ((np.asarray(centre[:2]) - o[:2]) @ dv) / np.where(ok, den, 1.0), -1.0)
    q = o + t[:, None] * d
    sel = (t > 0) & (q[:, 2] >= z_lo) & (q[:, 2] <= z_hi)
    if sel.sum() < 20:
        return None
    s = (q[sel, :2] - np.asarray(centre[:2])) @ side
    lo, hi = np.percentile(s, [SIL_TRIM, 100 - SIL_TRIM])  # (the depth silhouette's trim: 12-11 mat, the 6.1 cm clear
    #                                                          bottle read 6.0-7.1 with it, 6.2-7.5 with 1 %)
    return float(hi - lo + px_m), float((lo + hi) / 2)


def colour_place(sil: Tuple[np.ndarray, np.ndarray], surface_z: float, top_z: float, eye: np.ndarray, start: np.ndarray,
                 px_m: float = 0.0) -> Optional[Tuple[np.ndarray, float]]:
    """(centre (x, y), width) of an upright thing standing on the surface from its colour mask alone (`sil`: its
    pixels' rays): its near bottom edge is where the mask's rays meet the table nearest the camera (every other pixel
    of it is higher, so it meets the table further on); its width across the line of sight is colour_width's; the
    centre is half the bottom's width behind that edge (as deep as it is wide), across at the mask's middle. `start`:
    a first guess of the centre (the line of sight). None when the mask gives too little."""
    o, d = sil
    down = d[:, 2] < -1e-6
    if down.sum() < 20:
        return None
    t = (surface_z - o[2]) / d[down, 2]
    on_table = o[:2] + t[:, None] * d[down, :2]
    c = np.asarray(start[:2], float)
    w = None
    for _ in range(3):
        dv = c - eye[:2]
        dv /= max(1e-9, np.linalg.norm(dv))
        side = np.array([-dv[1], dv[0]])
        whole = colour_width(sil, c, eye, surface_z, top_z, px_m)
        bottom = colour_width(sil, c, eye, surface_z, surface_z + 0.3 * (top_z - surface_z), px_m)
        if whole is None:
            return None
        w, off = whole
        wb = bottom[0] if bottom is not None else w
        near = float(np.percentile(on_table @ dv, 1))
        c = (near + wb / 2) * dv + (c @ side + off) * side
    return c, float(w)


SIL_KEEP = 1 - 2 * SIL_TRIM / 100  # share of an even spread's width its SIL_TRIM..100-SIL_TRIM percentiles span


def sil_width(lo: float, hi: float) -> float:
    """A silhouette's width from its SIL_TRIM and 100-SIL_TRIM percentiles across the line of sight. Seen from the
    front, an upright thing's points (or pixels) spread evenly across its width, so the trimmed span is SIL_KEEP of
    it (0.96: 2.6 mm short on a 6.6 cm can); the trim keeps the stray edge points out, this gives its bias back."""
    return (hi - lo) / SIL_KEEP


def over_top(sil: Tuple[np.ndarray, np.ndarray], p: np.ndarray, surface_z: float, top: float, top_xy: np.ndarray,
             eye: np.ndarray) -> float:
    """Share of the mask's rays (`sil`) that meet the upright plane through the thing (its top face's middle, else its
    points', square to the line of sight) over its top + 1 cm: what of the mask lies behind the thing, not on it
    (MASK_OVER_TOP). 0 when no ray meets the plane."""
    o, d = sil
    c = top_xy.mean(0) if len(top_xy) >= TOP_MIN_PTS else p[:, :2].mean(0)
    dv = c - np.asarray(eye[:2], float)
    dv /= max(1e-9, np.linalg.norm(dv))
    den = d[:, :2] @ dv
    ok = np.abs(den) > 1e-6
    t = np.where(ok, ((c - o[:2]) @ dv) / np.where(ok, den, 1.0), -1.0)
    z = o[2] + t * d[:, 2] - surface_z
    sel = t > 0
    return float((z[sel] > top + 0.01).mean()) if sel.any() else 0.0


def choose_superquadric(sq: Optional[Dict], prim_rms: Optional[float], tol: float) -> bool:
    """The fit criterion between the primitives and the superquadric (its fit_rms: seen points to the
    fitted surface, before the never-too-small grow). Kept when it fits within SQ_TOL x the primitives'
    limit and either no primitive fits, or it is no box / can itself (SQ_PRIMITIVE) and leaves under
    SQ_GAIN of the best primitive's whole-surface rms (two more numbers must buy a clearly better fit)."""
    if sq is None or not sq["fit_rms"] < SQ_TOL * tol:
        return False
    if prim_rms is None:
        return True
    e1, e2 = sq["roundness"]
    if e1 <= SQ_PRIMITIVE[0] and (e2 <= SQ_PRIMITIVE[0] or e2 >= SQ_PRIMITIVE[1]):
        return False  # square edges all round (a box) or square top and bottom with a round footprint (a can)
    return sq["fit_rms"] < SQ_GAIN * prim_rms


def mask_rays(view: SceneView, mask: Optional[np.ndarray]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """The mask's main blob as rays (camera centre (3,), unit directions (N, 3), floor frame): fit_shape's `sil`.
    None without a mask."""
    if mask is None or not mask.any():
        return None
    v, u = np.nonzero(_main_blob(mask))
    return view.pixel_rays(np.c_[u, v].astype(float))


def depth_cover(view: SceneView, mask: Optional[np.ndarray], p: np.ndarray) -> float:
    """Share of the mask's pixels (its main blob eroded ERODE_PX: edge pixels jump to the background) that a point of
    `p` falls on in the head colour image. ~0.9 when depth sees the thing the mask outlines; low when the mask holds
    what depth can't see (a clear body). 1.0 without a mask."""
    if mask is None or not mask.any() or not len(p):
        return 1.0
    m = _main_blob(mask)
    if m.sum() > 60:
        m = ndimage.binary_erosion(m, iterations=ERODE_PX)
    if not m.any():
        return 1.0
    H, W = m.shape
    uv = view.color_uv(p)
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    hit = np.zeros_like(m)
    hit[uv[ok, 1], uv[ok, 0]] = True
    return float((hit & m).sum() / m.sum())
