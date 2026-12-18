"""Object layer: what is in the space. 2-D masks lifted into the 3-D scene and matched to the scene
layer's raised regions (docs/vision_plan.md steps 3-5).

    scene = build_scene(frames)
    ov = look_objects(scene, seg)          # objects: points, shape, pose, extents, mask
    hits = find(ov, seg, "the red can")    # [Hit(oid, score, why)], best first; ties are kept
    meas = to_tabletop(ov)                 # what the rehearsal builds from (sim/tabletop.py)

Rules (from the plan):
- Prompts on a look come from geometry (each candidate region's box; a point per top when a region
  has two tops), never from text. Text only in `find` (and "bin" for the drop target).
- A mask is lifted to the cloud points whose colour pixel falls inside it (mask eroded 2 px so
  edge pixels that jump to the background stay out), above the surface.
- Several prompts giving the same mask -> one object (the bin's walls come out as several regions).
- A region no accepted mask explains stays in the scene layer as an obstacle. It's never picked.
- A prompt's mask more than MASK_OVER_BOX x its box took in something else: rejected. The robot's
  own bits (scene `robot_part`) and slivers (under MIN_FOOTPRINT both ways, unless lying low) are
  never prompted; "the smallest / tallest / nearest one" only offers things on the table the
  rehearsal gets (`on_twin_table`) within SWEEP_RANGE.
- Heights are above the plane under the object (the table is tilted a little), not its centre's.
- A text mask with no raised points (flat or clear) is placed where its bottom edge meets the
  surface (rays through the mask pixels onto the plane).
- Open tops and clear bodies (12-11 mat, docs/research/capture_1211.md P5): a top that is a rim, not a face, with
  depth seen down inside it is an open top (a cup): a cylinder of its rim, placed by the rim. A region depth sees
  only the top of (its lowest point UNSEEN_LOW up: a clear bottle's cap) is prompted with a box reaching down to the
  table; when depth then covers under COVER_MIN of the mask, the width comes from the mask (colour_width).
- Shape: an upright cylinder or a box only if it fits (rms < 4 mm); otherwise an upright superquadric
  (eyes/superquadric.py: mirror-completed, grown to hold every seen point) if it fits within SQ_TOL x
  that; otherwise the object stays as points, extruded down to the surface (too big, never too small). The top face's outline decides
  between them first: corners (a rectangle) -> no cylinder, and the box's yaw from that face; a
  disc lowers the curvature asked of the cylinder. Between a cylinder and a box that both fit, the better fit
  wins; a cylinder wider than the box's footprint (DIAGONAL: a box seen corner-on, its silhouette the diagonal) is
  no cylinder. The height is the top face's, not the noise above it.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree

from roplay.perception.eyes.scene import RaisedRegion, SceneView
from roplay.perception.eyes.segment import Mask, Segmenter
from roplay.storage.schemas import PerceivedObject

FIT_RMS = 0.004  # m: a primitive is kept only if its points are this close to its surface (+ 4 mm per
#                  metre of range, for depth noise)
MIN_MASK_SCORE = 0.3
MIN_OBJ_PTS = 25
SAME_MASK_IOU = 0.5
ERODE_PX = 2
SIL_TRIM = 2.0  # % of a silhouette's points trimmed at each side: real edges have stray points (0.5 % let
#                them in: cans read 58-78 mm and two failed the cylinder test)
EDGE_PX = 0.0  # depth pixels given back at each edge of a round thing's silhouette, on top of the trim's own bias
#                (sil_width). 12-12 (docs/research/eyes_fit_1212.md): the 2-98 % silhouette of the 12-11 mat's can
#                (6.6 cm, 36 views at 0.76-0.90 m) is 63.5 mm median = 0.96 x 66, exactly the trim's shrink of an
#                even spread; the old 1.0 px give-back (12-04) on top read 69-75 mm. 0: the trim's bias alone
RIM_EDGE_PX = 1.0  # the same for an open top's rim (_rim_circle): a thin lip seen edge-on at its sides loses more
#                    (the 12-11 paper cup, lip 9.1 cm, reads 8.1-9.3 with 1.0); the rim's points crowd its ends, so
#                    the trim costs it little
BOX_EDGE_PX = 0.0  # the same for a box's sides measured on its top face: the 7.5 cm cube (5 eyes looks + 2 a1/live,
#                    saved masks) reads 72.7-75.8 mm with 0, 75-78 with 0.5, 78-81 with 1 (the top face's near and
#                    side edges run on into the faces below: no depth jump, nothing dropped)
BIN_WORDS = ("bin", "box", "basket", "tray", "container")
TOP_BAND = 0.012  # m below the 98th-percentile height: the top face (and the noise above and below it)
TOP_FACE = 0.006  # m either side of the top face's median height: a point on the top face
TOP_MIN_PTS = 30
TOP_DENSE = 0.6  # share of the top outline's 5 mm cells with a point in them: a face, not a rim arc
SQ_TOL = 1.0  # x the primitives' limit: a superquadric is kept when its seen points are this close to it (the
#               same bar: 1.5 let a ring with a pole through it in as a 10 cm can at 9.6 mm, a blob in disguise)
SQ_GAIN = 0.85  # a superquadric replaces a fitting primitive only below this x the primitive's rms (both carry the
#                depth noise, ~2 mm: a rounded block left 2.6 mm to the box's 3.3, the cube ~3 to 3)
SQ_PRIMITIVE = (0.35, 0.85)  # roundness that is a primitive already: e1 (and e2) under the first: square edges;
#                              e2 over the second: a round footprint (items_1130: paper cups, whose open top no
#                              cylinder fits, came out e1 0.26-0.37, e2 0.86-1: a can with soft edges, kept a can)
SQ_MAX_SIZE = 0.30  # m: the superquadric is tried on things up to this across (the gripper's; not the bin, a wall)
CYL_OVER_BOX_TOP = 0.6  # a cylinder under a top that reads as a rectangle: only when its rms is under this x the box's
SQUARE_TOP = -0.02  # (hull / min rectangle) - (hull / circle) of the top face above this: corners, a box.
#                     Real looks: cans -0.07..-0.18, the 7.5 cm cube +0.02..+0.14 (12-04, both segmenters)
DIAGONAL = 1.15  # a cylinder this much wider than the box's longer side (both as the points give them: the cylinder's
#                  edge give-back taken off) can't be: its disc doesn't fit in the footprint the points cover. The
#                  silhouette was a box's diagonal (a square turned 45 deg shows sqrt 2 = 1.41 x its side). 12-11 mat:
#                  the cube 1.20-1.26 corner-on (L03, L09b); cans 0.9-1.14, but 1.17-1.23 at some 11-30 looks (their
#                  top's far edge short), where the cylinder fits 2x better than the box: hence DIAGONAL_FIT
DIAGONAL_FIT = 0.8  # ... and only when the cylinder doesn't fit clearly better (its rms >= this x the box's): cans
#                     0.33-0.67 (12-11 mat and 11-30), the corner-on cube 0.92-1.5
HOLLOW_DROP = 0.02  # m under the top: a point this low ...
HOLLOW_IN = 0.75  # ... inside the top band's outline shrunk to this (about its middle) is seen through the top
HOLLOW_SHARE = 0.2  # share of the low points seen through the top, with a top that is no face (_top_outline None: a
#                     rim): an open top. 12-11 mat (the outline shrunk to 0.75): the paper cup 0.25-0.87, its top a
#                     rim in every frame; cans, cubes, bottles, balls 0-0.12 under a face (an a1 can 0.45 at a steep
#                     look, under a round face). From a camera above, a solid's top hides what is under it
UNSEEN_LOW = 0.03  # m: the lowest point depth saw on a region this far over its surface: depth missed its lower part
#                    (a clear body under a cap, a black base): its prompt box reaches down to the table (_column_box)
OPEN_TOP_PCT = 98.0  # an open top's height: this percentile of its points' heights. A rim is a thin edge over a
#                     wall going down: the top face's 75th percentile of the top band sits on the inner wall under
#                     it (the 12-11 cup, 11.0 cm, read 10.2-10.5); the 98th reads 10.4-11.4
COLOUR_EDGE_PX = 0.0  # pixels given back to the colour mask's width (colour_width): SAM 3's mask edge already sits on
#                       or past the thing's edge (12-11 mat: the 6.1 cm clear bottle read 6.6-7.2 with 1 px given
#                       back; the can's mask, depth aside, 6.7-7.3 for 6.6), so nothing is given back
MASK_OVER_TOP = 0.5  # share of the mask's pixels whose rays pass over the thing's top at its centre: over this, the
#                      mask took in what lies behind it (a shadow: the 12-04 cube's mask, 0.66, read 9.7 cm), and its
#                      width is no measure of the thing. A clear bottle 0.07-0.10, a box seen from above ~0.37
SPLIT = True  # split_merged: one mask over two things standing together
COVER_MIN = 0.5  # share of the colour mask's pixels (eroded ERODE_PX) depth has a point of the thing on: under this,
#                  depth missed most of what the mask holds and the footprint comes from the mask (colour_place)


@dataclass
class SeenObject:
    oid: str
    points: np.ndarray  # (N, 3) floor frame, what depth saw of it
    mask: np.ndarray  # HxW bool, head colour image
    regions: List[int]  # scene regions it explains
    shape: str  # "cylinder" | "box" | "superquadric" | "points"
    pose: Tuple[float, float, float, float]  # centre x, y, z (floor frame) + yaw
    extents: Tuple[float, float, float]  # full x, y, z in its own frame
    fit_rms: float  # m, of the chosen shape (0 for points)
    score: float  # mask score 0..1
    surface_z: float  # height of the surface it stands on
    colour: Tuple[int, int, int] = (0, 0, 0)  # median RGB
    flat: bool = False  # a mask with no depth (clear, shiny or flat): placed from its footprint
    label: str = ""  # a name when something named it (find, VLM); "" = unnamed thing
    hull: Optional[np.ndarray] = None  # (K, 3) completed solid's hull vertices (for the twin)
    idx: Optional[np.ndarray] = None  # its points' indices in the scene's cloud (None: not from the cloud)
    about: Dict[str, Any] = field(default_factory=dict)  # the VLM's guesses (name, material, mass_g, rigid...)
    held: bool = False  # its outline meets a person's hand or body: in or at someone's hand (don't take it)
    robot_dist: Optional[float] = None  # m, median distance to the wrist / gripper bodies (worked out for small ones)
    occluded_by: List[str] = field(default_factory=list)  # nearer objects its outline runs into: part of it is
    #                        hidden, so its size is a lower bound and its centre is less sure (look again, or
    #                        pick what's in front first)
    roundness: Optional[Tuple[float, float]] = None  # shape "superquadric": (e1 vertical, e2 footprint), sim/superquadric.py
    fits: Dict[str, float] = field(default_factory=dict)  # each shape tried that fitted: its rms (m)

    def set_fit(self, f: Dict) -> None:
        """Take a fit_shape result (a refit after merging or carving)."""
        self.shape, self.pose, self.extents, self.fit_rms = f["shape"], f["pose"], f["extents"], f["rms"]
        self.hull, self.roundness, self.fits = f.get("hull"), f.get("roundness"), dict(f.get("fits") or {})

    @property
    def radius(self) -> float:
        return self.extents[0] / 2 if self.shape == "cylinder" else 0.5 * math.hypot(*self.extents[:2])

    def to_perceived(self, stamp: float = 0.0, station: Optional[str] = None) -> PerceivedObject:
        return PerceivedObject(object_id=self.oid, label=self.label or "thing", station=station,
                               pose=self.pose, extents=self.extents,
                               shape={"cylinder": "cylinder", "box": "box",
                                      "superquadric": "superquadric"}.get(self.shape, "unknown"),
                               roundness=self.roundness if self.shape == "superquadric" else None,
                               confidence=float(np.clip(self.score, 0, 1)), stamp=stamp, source="camera")


@dataclass
class ObjectView:
    scene: SceneView
    objects: List[SeenObject]
    enc: Any  # the segmenter's image encoding (reused by find)
    unexplained: List[int]  # scene region ids no object explains (obstacles)
    timings: Dict[str, float] = field(default_factory=dict)
    _uv: Optional[np.ndarray] = None
    people: Optional[np.ndarray] = None  # HxW bool: people (and their hands) in the head image, or None
    hands: Optional[np.ndarray] = None  # HxW bool: hands alone (what an object must touch to count as held)
    scenery: List[Tuple[SeenObject, str]] = field(default_factory=list)  # seen, not items (eyes/tidy.py): why
    tidy_note: Dict[str, Any] = field(default_factory=dict)  # what tidy merged and set aside
    checks: List[Dict[str, Any]] = field(default_factory=list)  # the look's self-checks (eyes/checks.py)
    zoom: Any = None  # (encoding, (u0, v0, u1, v1)) of the zoomed crop find's text head also reads (_zoom), once made
    zoom_tried: bool = False

    def get(self, oid: str) -> SeenObject:
        return next(o for o in self.objects if o.oid == oid)

    @property
    def bin(self) -> Optional[SeenObject]:
        return next((o for o in self.objects if o.label == "bin"), None)

    def obstacle_points(self) -> np.ndarray:
        regs = [r for r in self.scene.regions if r.rid in set(self.unexplained)]
        return np.concatenate([r.points for r in regs]) if regs else np.zeros((0, 3))


# --- lifting -----------------------------------------------------------------------------------------
def _cloud_uv(ov_or_view) -> np.ndarray:
    v = ov_or_view.scene if isinstance(ov_or_view, ObjectView) else ov_or_view
    return v.color_uv(v.cloud)


def lift(view: SceneView, uv_all: np.ndarray, mask: np.ndarray, min_height: float = 0.006, grow: int = -ERODE_PX
         ) -> np.ndarray:
    """Indices of cloud points inside the mask and above the work surface. grow < 0 erodes the mask
    (alone, its edge pixels jump to the background); grow > 0 dilates it, for when the points are
    also restricted to raised regions (the background is out already, and erosion would shave the
    silhouette: a 6.6 cm can lifted 5.3 cm wide)."""
    H, W = mask.shape
    if grow < 0 and mask.sum() > 60:
        m = ndimage.binary_erosion(mask, iterations=-grow)
    elif grow > 0:
        m = ndimage.binary_dilation(mask, iterations=grow)
    else:
        m = mask
    ok = (uv_all[:, 0] >= 0) & (uv_all[:, 0] < W) & (uv_all[:, 1] >= 0) & (uv_all[:, 1] < H)
    idx = np.flatnonzero(ok)
    idx = idx[m[uv_all[idx, 1], uv_all[idx, 0]]]
    s = view.work_surface
    if s is not None and len(idx):
        idx = idx[s.above(view.cloud[idx]) > min_height]
    return idx


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    i = np.logical_and(a, b).sum()
    return float(i / max(1, np.logical_or(a, b).sum()))


def _contains(a: np.ndarray, b: np.ndarray) -> float:
    """Share of b inside a."""
    return float(np.logical_and(a, b).sum() / max(1, b.sum()))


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


def _min_rect(xy: np.ndarray, trim: float = 1.5) -> Tuple[np.ndarray, float, np.ndarray]:
    """Smallest rectangle around xy: centre (2,), yaw, size (2,). The angle comes from the hull; the
    size from `trim`..100-`trim` percentiles in the rectangle's frame (depth noise would grow it)."""
    hull = xy[ConvexHull(xy).vertices] if len(xy) >= 3 else xy
    best = None
    for i in range(len(hull)):
        e = hull[(i + 1) % len(hull)] - hull[i]
        a = math.atan2(e[1], e[0])
        R = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
        p = hull @ R.T
        lo, hi = p.min(0), p.max(0)
        area = float(np.prod(hi - lo))
        if best is None or area < best[0]:
            best = (area, a, lo, hi, R)
    _, a, lo, hi, R = best
    if trim > 0:
        q = xy @ R.T
        lo, hi = np.percentile(q, trim, axis=0), np.percentile(q, 100 - trim, axis=0)
    centre = ((lo + hi) / 2) @ R
    size = hi - lo
    if size[0] < size[1]:  # yaw along the long side, in (-pi/2, pi/2]
        a += math.pi / 2
        size = size[::-1]
    a = (a + math.pi / 2) % math.pi - math.pi / 2
    return centre, a, size


_FX: Dict[str, float] = {}


def _depth_fx() -> float:
    """fx of the depth image's pixel grid (registered to colour: the colour camera's 305.5), from the profile
    alone (no robot model needed)."""
    from roplay.embodiment import load_profile
    from roplay.perception.camera import image_camera
    from roplay.perception.eyes.scene import PROFILE

    if PROFILE not in _FX:
        P = load_profile(PROFILE)
        _FX[PROFILE] = float(P.cameras[image_camera(P, "head_depth")].intrinsics[0])
    return _FX[PROFILE]


class NoWorkSurface(RuntimeError):
    """The look found no surface to work on (EYE-38): "I can't see the table". `checks`: the look's self-checks
    (eyes/checks.py), the S3 error among them."""

    def __init__(self, checks: Optional[List[Dict[str, Any]]] = None):
        self.checks = list(checks or [])
        super().__init__("I can't see the table: no work surface in this look")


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


def fit_shape(p: np.ndarray, surface_z: float, eye: Optional[np.ndarray] = None, edge_px: float = 0.0,
              depth_fx: Optional[float] = None, box_edge_px: Optional[float] = None, superquadric: bool = True,
              sil: Optional[Tuple[np.ndarray, np.ndarray]] = None, cover: float = 1.0,
              rim_edge_px: Optional[float] = None) -> Dict:
    """Shape of one object's points. `eye`: the camera's position (depth sees the side facing it).
    `edge_px`: pixels lost at each silhouette edge (the scene layer's flying-pixel filter drops one
    at every depth jump), given back to the width at the object's range; `box_edge_px` the same for
    a box's top-face sides (None: edge_px). depth_fx: fx of the depth image's pixel grid (None: the
    profile's, `_depth_fx` -- EYE-43: was a 305.5 literal, a trap for another camera).
    superquadric: try that tier too (False: the primitives or points only; a look tries it on its items
    once tidy has picked them, shape_tiers).
    sil: the colour mask's pixels as rays (camera centre, unit directions: mask_rays), or None; cover: the share of
    the mask's pixels depth has a point of this thing on (depth_cover). Under COVER_MIN the footprint comes from the
    mask (colour_place).
    Returns shape, pose, extents, rms, hull (points), roundness (superquadric), fits (each tier's rms)."""
    depth_fx = _depth_fx() if depth_fx is None else depth_fx
    rim_edge_px = edge_px if rim_edge_px is None else rim_edge_px
    h = p[:, 2] - surface_z
    top, top_xy = _top_face(p, surface_z)
    outline, _ = _top_outline(top_xy)  # the top's outline: a disc or a rectangle (the head looks down on items)
    out: Dict = {}
    surf_rms: Dict[str, float] = {}  # each passing primitive's rms to its whole surface (top included): the
    #                                  superquadric is weighed against these (a cylinder's own rms is its side's)
    # depth noise grows with range (~5 mm at 1 m on our head camera): the fit limit grows with it
    rng_m = float(np.linalg.norm(p.mean(0) - eye)) if eye is not None else 1.0
    tol = FIT_RMS + 0.004 * rng_m
    # upright cylinder, from what one view gives: the silhouette's width across the line of sight is
    # the diameter, the centre is one radius behind the nearest surface (a free circle fit on the
    # visible arc is unstable: 34 cm for a 3.3 cm can on live2). Then the arc must fit that circle,
    # and be curved (a flat face seen square-on has no depth to it).
    px_m = rng_m / depth_fx  # one depth pixel at the object's range
    # an open top (a cup, a bowl): depth sees down inside it, the far wall's inside, and often not the near wall's
    # outside, so the front-based cylinder below lands one radius too far (12-11 mat: the paper cup +14..+25 mm,
    # "points" 19 of 32). The rim it does see places it: a cylinder of the rim's width
    top_band = p[h > top - TOP_BAND, :2]
    open_top = outline is None and seen_through_top(p, h, top) > HOLLOW_SHARE and _rim_not_front(top_band, eye)
    if open_top:
        c, r, rms = _rim_circle(top_band, eye, rim_edge_px * px_m)
        top = float(np.percentile(h, OPEN_TOP_PCT))  # (the rim's edge, not the wall under it)
        if 0.012 < r < 0.09 and rms < tol:
            out["cylinder"] = dict(pose=(float(c[0]), float(c[1]), surface_z + top / 2, 0.0), extents=(2 * r, 2 * r, top),
                                   rms=rms)
            surf_rms["cylinder"] = rms
    band = p[(h > 0.2 * top) & (h < 0.8 * top)]
    if len(band) >= 20 and not open_top:  # (a top with corners: tried too, kept only when it fits far better than the box, below)
        c0 = band[:, :2].mean(0)
        dv = c0 - (eye[:2] if eye is not None else np.zeros(2))
        dv /= max(1e-9, np.linalg.norm(dv))
        side = np.array([-dv[1], dv[0]])
        along, across = band[:, :2] @ dv, band[:, :2] @ side
        lo, hi = np.percentile(across, [SIL_TRIM, 100 - SIL_TRIM])
        r_sil = sil_width(lo, hi) / 2 + edge_px * px_m
        mid = np.abs(across - (lo + hi) / 2) < r_sil / 2
        front = float(np.percentile(along[mid] if mid.sum() > 5 else along, 5))
        c = (front + r_sil) * dv + (lo + hi) / 2 * side
        for _ in range(8):  # radius held (the silhouette's), centre by least squares
            d = band[:, :2] - c
            dist = np.linalg.norm(d, axis=1) + 1e-12
            step, *_ = np.linalg.lstsq(-d / dist[:, None], -(dist - r_sil), rcond=None)
            c = c + step
        r = float(r_sil)  # a free radius drifts on the visible arc at range (7.7 cm for a 6.6 cm can at 1.2 m)
        res = np.linalg.norm(band[:, :2] - c, axis=1) - r
        rms = float(np.sqrt(np.mean(res ** 2)))
        depth = float(np.percentile(along, 95) - np.percentile(along, 5))
        # curved: the visible arc has depth (a flat face seen square-on has none). A disc-shaped top already
        # says round, so less is asked of the arc (the d30 tape can's arc read 11.9 mm deep for r 34)
        if 0.012 < r < 0.09 and rms < tol and depth > (0.25 if outline == "round" else 0.35) * r and _squareness(p[:, :2]) < 0.88:
            out["cylinder"] = dict(pose=(float(c[0]), float(c[1]), surface_z + top / 2, 0.0), extents=(2 * r, 2 * r, top),
                                   rms=rms)
            surf_rms["cylinder"] = _cyl_rms(p, c, r, surface_z, top)
    # box standing on the surface: smallest rectangle of the footprint (top face + sides seen)
    if len(p) >= 20:
        if outline == "box":  # its sides from the top face (the footprint's hull tilts on stray side points)
            cxy, yaw, size = _rect_at(p[:, :2], _rect_yaw(top_xy))
            size = size + 2 * (edge_px if box_edge_px is None else box_edge_px) * rng_m / depth_fx  # pixels lost at each edge
        else:
            cxy, yaw, size = _min_rect(p[:, :2])
        half = np.array([size[0] / 2, size[1] / 2, top / 2])
        centre = np.array([cxy[0], cxy[1], surface_z + top / 2])
        rms = _box_rms(p, centre, yaw, half)
        if rms < tol:
            out["box"] = dict(pose=(float(centre[0]), float(centre[1]), float(centre[2]), float(yaw)),
                              extents=(float(size[0]), float(size[1]), top), rms=rms)
            surf_rms["box"] = rms
    # A top with corners is no can (a cube's two faces arc enough to pass the cylinder's tests) -- unless the side
    # fits a circle far better than the points fit the box: the outline's call is marginal on a shiny or sparse top
    # (12-09, items_1130: blue / gold cans scored -0.01..+0.04 around SQUARE_TOP -0.02 and were boxes in half their
    # frames, cylinder 2.7-3.2 mm vs box 5.7-7.7 mm; cubes there: cylinder no better than the box)
    tried = {k: dict(extents=v["extents"], rms=v["rms"], pose=v["pose"]) for k, v in out.items()}
    can_top = "cylinder" in out and outline == "box" and "box" in out and out["cylinder"]["rms"] < CYL_OVER_BOX_TOP * out["box"]["rms"]
    if "cylinder" in out and outline == "box" and not can_top:
        del out["cylinder"], surf_rms["cylinder"]
    # A cylinder wider than the footprint the points cover is a box seen corner-on: the silhouette across the line of
    # sight is its diagonal (12-11 mat: the cube turned 45 deg at 0.94 m was a 7.9-8.3 cm "cylinder", its top too
    # sparse for the outline to see corners and its two faces a V that arcs enough)
    if "cylinder" in out and "box" in out and not open_top and out["cylinder"]["rms"] >= DIAGONAL_FIT * out["box"]["rms"] \
            and (out["cylinder"]["extents"][0] - 2 * edge_px * px_m) * SIL_KEEP > DIAGONAL * max(out["box"]["extents"][:2]):
        del out["cylinder"], surf_rms["cylinder"]
    fits = {k: round(float(v["rms"]), 5) for k, v in out.items()}
    kind = None
    if out:
        # the better fit wins (12-11 mat, P3: a 1.15 x slack toward the cylinder, and a round-looking top read as the
        # cylinder whatever the box's fit, made the corner-on cube a cylinder at 3.4 mm against the box's 3.05 and the
        # cube at A3 one at 3.6 against 2.2; the cans fit the cylinder 2-3 x better, 11-30's too)
        kind = min(out, key=lambda k: out[k]["rms"])
        if "cylinder" in out and (open_top or can_top):
            kind = "cylinder"  # (an open top's rim: a box would hug its far wall, not the thing)
    # the superquadric tier (eyes/superquadric.py): for what neither primitive fits, and for what one fits
    # only loosely (a rounded block passes the box test at 3-4 mm) when it fits markedly better and is not
    # itself a box or a can (choose_superquadric)
    sq = None
    small = float(np.ptp(p[:, :2], axis=0).max()) <= SQ_MAX_SIZE  # a hand-sized thing (not the bin, a wall)
    if superquadric and small and not open_top:  # (an open top: no solid fits its inside)
        from roplay.perception.eyes.superquadric import fit_superquadric

        sq = fit_superquadric(p, surface_z, top, eye, yaw0=_rect_yaw(top_xy) if outline == "box" else None)
        if sq is not None:
            fits["superquadric"] = round(float(sq["fit_rms"]), 5)
    # A superquadric wider than the footprint the points cover is the corner-on box again (DIAGONAL, as the cylinder's
    # veto above): the mirror completion took the diagonal of a cube seen corner-on for a side (12-11 mat, L03: the
    # 5.6 cm cube at 0.92 m a 5.7 x 7.2 superquadric at 2.4 mm against the 5.6 x 5.6 box's 3.2; the 12-12 robot cube a
    # rounded 64-77 mm shape). The box's rectangle holds the points, so a shape past 1.15 x its longer side isn't them
    if sq is not None and "box" in tried and max(sq["extents"][:2]) > DIAGONAL * max(tried["box"]["extents"][:2]):
        fits["superquadric_vetoed"] = fits.pop("superquadric", None)
        sq = None
    if choose_superquadric(sq, min(surf_rms.values(), default=None), tol):
        res = dict(shape="superquadric", pose=sq["pose"], extents=sq["extents"], rms=sq["fit_rms"], roundness=sq["roundness"])
    elif kind is not None:
        res = dict(shape=kind, **out[kind])
    else:  # points, extruded straight down to the surface (a solid that's never too small)
        base = p.copy()
        base[:, 2] = surface_z
        q = np.r_[p, base]
        lo, hi = q.min(0), q.max(0)
        res = dict(shape="points", pose=tuple(float(x) for x in (*((lo + hi) / 2), 0.0)), extents=tuple(float(x) for x in hi - lo),
                   rms=0.0)
        try:
            res["hull"] = q[ConvexHull(q).vertices]
        except Exception:  # flat or degenerate
            res["hull"] = None
    if sil is not None and eye is not None and cover < COVER_MIN and small and not open_top and res["shape"] != "superquadric" \
            and over_top(sil, p, surface_z, top, top_xy, eye) <= MASK_OVER_TOP:
        # depth saw little of what the colour mask holds (a clear bottle's body: 12-11 mat, it read as its 3.9 cm cap,
        # the body is 6.1): the width from the mask, the height depth's top; the centre under the top face depth saw.
        # Hand-sized things only (the bin's mask holds its inside too: depth covers 0.46 of it, 12-05)
        # (a cap, a lid: the mask's bottom edge on a clear base stops ~1 cm short of the table), else the mask's
        c = top_xy.mean(0) if len(top_xy) >= TOP_MIN_PTS else None
        if c is None:
            cp = colour_place(sil, surface_z, surface_z + top, eye, np.asarray(res["pose"][:2]), COLOUR_EDGE_PX * px_m)
            c = None if cp is None else cp[0]
        cw = None if c is None else colour_width(sil, c, eye, surface_z, surface_z + top, COLOUR_EDGE_PX * px_m)
        if cw is not None:
            (x, y), w = c, cw[0]
            kind = "cylinder" if res["shape"] == "cylinder" or outline == "round" else "box"
            res = dict(shape=kind, pose=(float(x), float(y), surface_z + top / 2, float(res["pose"][3]) if kind == "box" else 0.0),
                       extents=(w, w, top), rms=res["rms"], colour=dict(width=round(w, 4), cover=round(cover, 2)))
    res["fits"] = fits
    res["tried"] = tried
    res["open_top"] = open_top
    return res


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


def fit_seen(view: SceneView, p: np.ndarray, surface_z: float, mask: Optional[np.ndarray] = None,
             superquadric: bool = False) -> Dict:
    """fit_shape as a look does it: the head camera's eye, its edge give-backs and pixel size, the mask's rays and
    how much of the mask depth covers.
    On a tilted table (the work plane's tilt the twin builds, table_tilt) a thing standing on it is fitted in the
    table's frame (z along its normal: things stand along it), so its size is its own -- an upright box around a
    tilted bottle is ~h sin(tilt) too wide, and the twin, which stands it tilted, would count the tilt twice -- and
    its pose the centre of what stands there (`frame` says so)."""
    eye, sil, cover = view.T_color[:3, 3], mask_rays(view, mask), depth_cover(view, mask, p)
    R, o = _table_frame(view, p, surface_z)
    if R is not None:  # into the table's frame about the foot under the points (rows: p' = R^T (p - o) + o): the
        # plane is then level at the foot's height
        p, eye, surface_z = (p - o) @ R + o, (eye - o) @ R + o, float(o[2])
        sil = None if sil is None else ((sil[0] - o) @ R + o, sil[1] @ R)
    f = fit_shape(p, surface_z, eye, edge_px=EDGE_PX, depth_fx=_depth_fx(), box_edge_px=BOX_EDGE_PX,
                  superquadric=superquadric, sil=sil, cover=cover, rim_edge_px=RIM_EDGE_PX)
    if R is not None:  # back to the floor frame: the centre (and a points shape's hull); yaw about the normal kept
        c = (np.asarray(f["pose"][:3], float) - o) @ R.T + o
        f["pose"] = (float(c[0]), float(c[1]), float(c[2]), *f["pose"][3:])
        if f.get("hull") is not None:
            f["hull"] = (f["hull"] - o) @ R.T + o
        f["frame"] = dict(table_tilt_deg=round(float(np.degrees(np.arccos(min(1.0, R[2, 2])))), 2))
    return f


def _table_frame(view: SceneView, p: np.ndarray, surface_z: float) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """(R, o) for fitting points standing on the work plane in its frame: R turns +z to the plane's normal as the
    twin builds it (table_tilt: the trusted fit, else level), o the foot under the points' middle. (None, None): a
    level plane, or the points stand on something else (another surface's height under them)."""
    s = view.work_surface
    if s is None or not len(p):
        return None, None
    pitch, roll, _ = table_tilt(s)
    if not (pitch or roll):
        return None, None
    cxy = np.median(p[:, :2], axis=0)
    if abs(float(s.height_at(cxy)) - float(surface_z)) > TABLE_FRAME_Z_M:
        return None, None
    from roplay.sim.venue import quat_z_to, tilt_normal

    w, x, y, z = quat_z_to(tilt_normal(pitch, roll))  # (the twin's own turn of its tilted items)
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return R, np.array([cxy[0], cxy[1], float(s.height_at(cxy))])


TABLE_FRAME_Z_M = 0.01  # m: the surface under an item this close to the work plane's height there: it stands on it


def shape_tiers(ov: "ObjectView") -> List[str]:
    """The superquadric tier on a look's items (tidy's last step; the bin, scenery and things placed from
    their mask's footprint keep what they have): each is fitted again with it (fit_shape) and takes the
    superquadric where choose_superquadric does. Returns the oids that took it."""
    took = []
    for o in ov.objects:
        if o.label == "bin" or o.flat or o.points is None or len(o.points) < MIN_OBJ_PTS:
            continue
        if not (o.shape in ("box", "cylinder") or (o.shape == "points" and o.hull is not None)):
            continue  # a footprint-placed blob (a lying pipe's mask): its extents aren't its points'
        f = fit_seen(ov.scene, o.points, o.surface_z, o.mask, superquadric=True)
        o.fits = dict(f["fits"])
        if f["shape"] == "superquadric":
            o.set_fit(f)
            took.append(o.oid)
    return took


# --- the look ------------------------------------------------------------------------------------------
COLUMN_OTHERS = 0.1  # share of the column box's added part on other regions' points: something stands there (in
#                      front of it, in the image): the region's lower part is hidden, not clear; the box stays


def _column_box(view: SceneView, r: RaisedRegion, box: Tuple[int, int, int, int], uv_all: np.ndarray
                ) -> Tuple[int, int, int, int]:
    """The prompt box of a region depth saw only the top of (its lowest point UNSEEN_LOW over its surface: a clear
    bottle's cap, 12-11 mat): a standing thing reaches the table, so the box reaches down to where the column under
    its points meets the surface (the segmenter then masks the whole bottle, not the cap). Unchanged when the region
    is seen down to the table, or when the added part of the box is over other raised things that aren't under it
    (hidden behind them, not clear)."""
    p = r.points
    s = view.surfaces[r.surface]
    if not len(p) or float(np.percentile(s.above(p), 2)) <= UNSEEN_LOW:
        return box
    foot = p - np.outer(s.above(p), s.normal)  # dropped onto the surface along its normal
    uv = view.color_uv(foot)
    H, W = view.frames.color.shape[:2]
    col = (max(0, min(box[0], int(uv[:, 0].min()) - 3)), box[1], min(W - 1, max(box[2], int(uv[:, 0].max()) + 3)),
           min(H - 1, max(box[3], int(uv[:, 1].max()) + 3)))
    if col == box:
        return box
    # other raised things in the added part, not under this one's column (its own base, seen apart through a clear
    # body, is under it): something in front, which hides its lower part
    c = np.median(foot[:, :2], axis=0)
    reach = float(np.linalg.norm(foot[:, :2] - c, axis=1).max()) + 0.01
    others = np.concatenate([q.idx for q in view.regions if q.rid != r.rid and len(q.idx)] or [np.zeros(0, int)])
    others = others[np.linalg.norm(view.cloud[others, :2] - c, axis=1) > reach]
    q = uv_all[others]
    inside = lambda b: (q[:, 0] >= b[0]) & (q[:, 0] <= b[2]) & (q[:, 1] >= b[1]) & (q[:, 1] <= b[3])  # noqa: E731
    added = int(inside(col).sum() - inside(box).sum())
    area = (col[2] - col[0] + 1) * (col[3] - col[1] + 1) - (box[2] - box[0] + 1) * (box[3] - box[1] + 1)
    return box if added > COLUMN_OTHERS * max(1, area) else col


def _prompts(view: SceneView, uv_all: Optional[np.ndarray] = None
             ) -> List[Tuple[RaisedRegion, Tuple[int, int, int, int], List[Tuple[float, float]]]]:
    """One geometry prompt per candidate region (one per top when it has several)."""
    H, W = view.frames.color.shape[:2]
    out = []
    for r in view.regions:
        if not r.candidate or r.touches_robot >= 0.5 or not _footprint_ok(r.size, r.height):
            continue
        u0, v0, u1, v1 = r.box2d
        box = (max(0, u0 - 3), max(0, v0 - 3), min(W - 1, u1 + 3), min(H - 1, v1 + 3))
        box = _column_box(view, r, box, _cloud_uv(view) if uv_all is None else uv_all)
        if len(r.peaks) > 1:
            for x, y, ht in r.peaks:
                z = view.surfaces[r.surface].height + ht
                uv = view.color_uv(np.array([[x, y, z - 0.01]]))[0]
                out.append((r, box, [(float(uv[0]), float(uv[1]))]))
        else:
            out.append((r, box, []))
    return out


PERSON_WORDS = (("person", 0.5), ("hand", 0.5))  # phrase, min score: people are obstacles, never objects
PERSON_SHARE = 0.5  # an object this much inside a person mask is part of the person (an arm, a sleeve)
SWEEP_WORDS = (("small object", 0.5),)  # a catch-all for what geometry missed (flat, thin, dark, clear)
SWEEP_PX = (20, 4000)  # mask size in pixels for the sweep (smaller: noise; bigger: a table, a laptop)
LOW_OBJECT = 0.03  # m: an object this low may be seen only in part by depth; its mask's footprint decides
SWEEP_RANGE = 1.5  # m from the robot: past this, depth is too coarse to tell a flat thing from the table
MASK_OVER_BOX = 1.5  # a prompt's mask bigger than this x its (robust) box took in something else: rejected
MIN_FOOTPRINT = 0.015  # m: a thing standing up is at least this wide both ways (a thinner, taller sliver is a
#                        cable or an edge); lying things (under LOW_OBJECT tall) only need it one way


def _footprint_ok(size, height: float) -> bool:
    """A footprint a thing can have: >= MIN_FOOTPRINT both ways, or one way for a low lying thing (a pen)."""
    a, b = sorted(float(x) for x in size[:2])
    return a >= MIN_FOOTPRINT or (b >= MIN_FOOTPRINT and height <= LOW_OBJECT)


def _surface_under(view: SceneView, si: int, xy) -> float:
    """Height of surface `si`'s plane under (x, y): the table is tilted a little, and its centre's
    height is off by mm under an item near its edge."""
    s = view.surfaces[si]
    return float(-(s.d + s.normal[0] * xy[0] + s.normal[1] * xy[1]) / s.normal[2])


def look_objects(view: SceneView, seg: Segmenter, bin_words: Sequence[str] = ("container", "bin"),
                 person_words: Sequence[Tuple[str, float]] = PERSON_WORDS,
                 sweep_words: Sequence[Tuple[str, float]] = SWEEP_WORDS) -> ObjectView:
    t: Dict[str, float] = {}
    t0 = time.perf_counter()
    enc = seg.encode(view.frames.color)
    t["encode"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    uv_all = _cloud_uv(view)
    prompts = _prompts(view, uv_all)
    masks = seg.boxes(enc, [b for _, b, _ in prompts], [p for _, _, p in prompts]) if prompts else []
    t["masks"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    # accepted masks, merged when several prompts found the same thing
    groups: List[Tuple[Mask, List[int]]] = []
    for (reg, box, _), m in zip(prompts, masks):
        bw, bh = box[2] - box[0] + 1, box[3] - box[1] + 1
        if m.score < MIN_MASK_SCORE or not m.mask.any() or m.mask.sum() > MASK_OVER_BOX * bw * bh:
            continue
        for g in groups:
            if _iou(g[0].mask, m.mask) > SAME_MASK_IOU or _contains(g[0].mask, m.mask) > 0.8 or _contains(m.mask, g[0].mask) > 0.8:
                if m.mask.sum() > g[0].mask.sum():
                    g[0].mask, g[0].score, g[0].box = m.mask, max(m.score, g[0].score), m.box
                if reg.rid not in g[1]:
                    g[1].append(reg.rid)
                break
        else:
            groups.append((Mask(m.mask.copy(), m.score, m.box), [reg.rid]))
    objects: List[SeenObject] = []
    claimed: set = set()
    eye = view.T_color[:3, 3]
    H, W = view.frames.color.shape[:2]
    for m, rids in groups:
        # the regions this mask covers (most of their points inside it), plus the ones that prompted it
        for r in view.regions:
            if r.rid in rids or not r.candidate or not len(r.idx):
                continue
            uv = uv_all[r.idx]
            ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
            if ok.any() and m.mask[uv[ok, 1], uv[ok, 0]].mean() > 0.5:
                rids.append(r.rid)
        member = np.concatenate([view.regions[k].idx for k in rids])
        idx = np.intersect1d(lift(view, uv_all, m.mask, grow=2), member)  # inside the mask AND standing up
        idx = np.setdiff1d(idx, np.fromiter(claimed, int, len(claimed))) if claimed else idx
        if len(idx) < MIN_OBJ_PTS:
            continue
        claimed.update(idx.tolist())
        p = view.cloud[idx]
        sz = _surface_under(view, view.regions[rids[0]].surface, np.median(p[:, :2], axis=0))  # what it stands on, under it
        fit = fit_seen(view, p, sz, m.mask)
        objects.append(SeenObject(f"obj_{len(objects)}", p, m.mask, sorted(rids), fit["shape"], fit["pose"],
                                  fit["extents"], fit["rms"], m.score, sz,
                                  tuple(int(c) for c in np.median(view.colors[idx], axis=0)), hull=fit.get("hull"),
                                  roundness=fit.get("roundness"), fits=fit["fits"], idx=idx))
    if SPLIT:
        split_merged(view, objects)
    t["fuse"] = time.perf_counter() - t0

    # people: their arms and sleeves come up as raised regions; drop those (they stay obstacles, as
    # unexplained regions), and mark what a hand is on as held
    t0 = time.perf_counter()
    people = hands = None
    for w, min_score in person_words:
        for m in seg.text(enc, w, threshold=min_score):
            people = m.mask.copy() if people is None else (people | m.mask)
            if w == "hand":
                hands = m.mask.copy() if hands is None else (hands | m.mask)
    if people is not None:
        # held = at a hand (an arm passing over a can isn't holding it)
        near = ndimage.binary_dilation(hands, iterations=3) if hands is not None else np.zeros_like(people)
        keep = []
        for o in objects:
            n = int(o.mask.sum())
            if n and (o.mask & people).sum() > PERSON_SHARE * n:
                continue
            o.held = bool(n and int((o.mask & near).sum()) >= 8)
            keep.append(o)
        objects = keep
    t["people"] = time.perf_counter() - t0
    explained = {r for o in objects for r in o.regions}
    unexplained = [r.rid for r in view.regions if r.rid not in explained]
    ov = ObjectView(view, objects, enc, unexplained, t, uv_all, people, hands)

    # things depth barely sees (a lying black pipe peaks at 9 mm at 1.1 m, a flat car part at 3):
    # SAM 3's "small object" finds them (0.9); a mask nothing explains becomes an object, from its
    # raised points if it has some, else flat on the surface from its footprint
    t0 = time.perf_counter()
    for w, min_score in sweep_words:
        for m in seg.text(enc, w, threshold=min_score):
            m = Mask(_main_blob(m.mask), m.score, m.box, m.label)  # one thing per mask: a stray blob isn't part of it
            n = int(m.mask.sum())
            if not SWEEP_PX[0] <= n <= SWEEP_PX[1]:
                continue
            if people is not None and (m.mask & people).sum() > 0.3 * n:
                continue
            # a mask that holds a much smaller object whole (the raised end of a lying pipe) takes it in
            parts = [o for o in ov.objects if o.label != "bin" and _contains(m.mask, o.mask) > 0.8
                     and n > 2.5 * o.mask.sum()]
            others = [o for o in ov.objects if o not in parts]
            if any(_iou(o.mask, m.mask) > 0.3 or _contains(o.mask, m.mask) > 0.5 or _contains(m.mask, o.mask) > 0.5
                   for o in others):
                continue
            kept = ov.objects
            ov.objects = others
            o = _promote(ov, m)
            f = _flat_object(ov, m)
            if o is None or (f is not None and max(f.extents[:2]) > 1.5 * max(o.extents[:2])):
                # depth saw only part of it (the raised end of a lying pipe): the mask's footprint on
                # the table, with the height depth did measure (and its points, for the obstacle map)
                if f is not None and o is not None:
                    f.extents = (f.extents[0], f.extents[1], max(f.extents[2], o.extents[2]))
                    f.pose = (f.pose[0], f.pose[1], f.surface_z + f.extents[2] / 2, f.pose[3])
                    f.regions, f.idx = o.regions, o.idx
                o = f
            if o is None:
                ov.objects = kept
                continue
            if math.hypot(o.pose[0], o.pose[1]) > SWEEP_RANGE:
                ov.objects = kept  # too far to trust: leave what was there as it was
                continue
            o.regions = sorted(set(o.regions) | {r for q in parts for r in q.regions})
            o.score = m.score
            ov.objects.append(o)
    # low things depth saw only in part (a pipe lying flat: its raised middle): their mask's footprint
    # on the table is the better size. Only for low ones: a tall thing's silhouette cast onto the table
    # reaches far behind it.
    for i, o in enumerate(ov.objects):
        if o.flat or o.label == "bin" or o.extents[2] > LOW_OBJECT:
            continue
        f = _flat_object(ov, Mask(o.mask, o.score, (0, 0, 0, 0)))
        if f is not None and max(f.extents[:2]) > 1.5 * max(o.extents[:2]):
            o.extents = (f.extents[0], f.extents[1], o.extents[2])
            o.pose = (f.pose[0], f.pose[1], o.pose[2], f.pose[3])
            o.shape, o.hull, o.roundness = "points", None, None
    t["sweep"] = time.perf_counter() - t0
    explained = {r for o in ov.objects for r in o.regions}
    ov.unexplained = [r.rid for r in view.regions if r.rid not in explained]
    from roplay.perception.eyes.tidy import merge_fragments, tidy

    t0 = time.perf_counter()
    merged = merge_fragments(ov)  # pieces into their parent first: the bin's hollow is checked on the whole
    mark_occlusions(ov.objects, eye)
    t["merge"] = time.perf_counter() - t0

    # the drop target, by name, checked by geometry: a hollow (rim higher than its inside). SAM 3
    # scores this bin 0.31 for "bin" but 0.84 for "container" (live2), so both words, best wins.
    t0 = time.perf_counter()
    best: Dict[str, float] = {}
    for w in bin_words:
        for h in find(ov, seg, w):
            if h.oid:
                best[h.oid] = max(best.get(h.oid, 0.0), h.score)
    for oid, sc in sorted(best.items(), key=lambda kv: -kv[1]):
        if sc > 0.3 and hollow(ov.get(oid)):
            ov.get(oid).label = "bin"
            break
    t["bin"] = time.perf_counter() - t0
    # what matters: items on the work table within reach; the rest is scenery (its points stay obstacles)
    t0 = time.perf_counter()
    ov.tidy_note = tidy(ov)
    ov.tidy_note["merged"] = merged + ov.tidy_note["merged"]
    t["tidy"] = time.perf_counter() - t0
    return ov


def objects_from_masks(view: SceneView, masks: Dict[str, np.ndarray], bin_oid: Optional[str] = None,
                       flat: Sequence[str] = ()) -> ObjectView:
    """A look's objects again from its saved masks (record.py), no segmenter: each mask joins the regions it
    covers and lifts their points as `look_objects` does (oids kept; `bin_oid` labelled the bin; `flat`: the
    oids that were placed from their footprint). Not tidied: the caller runs `tidy` (to compare before/after)."""
    uv_all = _cloud_uv(view)
    H, W = view.frames.color.shape[:2]
    eye = view.T_color[:3, 3]
    objects: List[SeenObject] = []
    claimed: set = set()
    order = sorted(masks, key=lambda k: int(k.split("_")[1]) if k.split("_")[-1].isdigit() else 1 << 30)
    ov = ObjectView(view, objects, None, [], {}, uv_all)
    for oid in order:
        m = masks[oid]
        if oid in flat:
            f = _flat_object(ov, Mask(m, 1.0, (0, 0, 0, 0)))
            if f is not None:
                f.oid = oid
                objects.append(f)
            continue
        rids = []
        for r in view.regions:
            if not r.candidate or not len(r.idx):
                continue
            q = uv_all[r.idx]
            ok = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
            if ok.any() and m[q[ok, 1], q[ok, 0]].mean() > 0.5:
                rids.append(r.rid)
        if not rids:  # a text mask over part of a region (promoted): the regions it touches
            lifted = lift(view, uv_all, m, grow=1)
            rids = [r.rid for r in view.regions if r.candidate and len(r.idx) and np.isin(r.idx, lifted).any()]
        if not rids:
            continue
        member = np.concatenate([view.regions[k].idx for k in rids])
        idx = np.intersect1d(lift(view, uv_all, m, grow=2), member)
        idx = np.setdiff1d(idx, np.fromiter(claimed, int, len(claimed))) if claimed else idx
        if len(idx) < MIN_OBJ_PTS:
            continue
        claimed.update(idx.tolist())
        p = view.cloud[idx]
        sz = _surface_under(view, view.regions[rids[0]].surface, np.median(p[:, :2], axis=0))
        fit = fit_seen(view, p, sz, m)
        objects.append(SeenObject(oid, p, m, sorted(rids), fit["shape"], fit["pose"], fit["extents"], fit["rms"], 1.0,
                                  sz, tuple(int(c) for c in np.median(view.colors[idx], axis=0)), hull=fit.get("hull"),
                                  roundness=fit.get("roundness"), fits=fit["fits"], idx=idx, label="bin" if oid == bin_oid else ""))
    if SPLIT:
        split_merged(view, objects)
    explained = {r for o in objects for r in o.regions}
    ov.unexplained = [r.rid for r in view.regions if r.rid not in explained]
    mark_occlusions(objects, eye)
    return ov


SPLIT_MIN_PTS = 100  # points each part of a split needs (a 4 cm ball at 0.9 m shows ~250)
SPLIT_MIN_GAP = 0.03  # m between the two parts' centres (top down): two things, not two faces of one
SPLIT_TOP_STEP = 0.02  # m: the two parts' tops differ by this much (12-11 L06: the can 12 cm, the cube 5.6): one thing
#                        of one height (a sock, a lying flashlight) isn't cut in two by a split that happens to fit
SPLIT_COLUMN = 0.008  # m: a point's column (top down) for its column's top


def _column_top(p: np.ndarray, r: float = SPLIT_COLUMN) -> np.ndarray:
    """Each point's column's top: the highest point within r of it, top down."""
    tree = cKDTree(p[:, :2])
    return np.array([p[nb, 2].max() for nb in tree.query_ball_point(p[:, :2], r)])


def _two_means(xy: np.ndarray, iters: int = 15) -> np.ndarray:
    """0 / 1 labels of a 2-means split of the rows of xy (any number of columns; seeded at the two points farthest
    apart along the main axis)."""
    d = xy - xy.mean(0)
    ax = np.linalg.svd(d, full_matrices=False)[2][0]
    t = d @ ax
    c = np.array([xy[t.argmin()], xy[t.argmax()]])
    lab = np.zeros(len(xy), int)
    for _ in range(iters):
        lab = (np.linalg.norm(xy - c[1], axis=1) < np.linalg.norm(xy - c[0], axis=1)).astype(int)
        if lab.min() == lab.max():
            break
        c = np.array([xy[lab == 0].mean(0), xy[lab == 1].mean(0)])
    return lab


def split_merged(view: SceneView, objects: List[SeenObject]) -> List[str]:
    """One mask over two things standing together (SAM 3 gave one mask to a can and the cube pushed against it:
    12-11 mat L06, "points" 15 cm wide): an object no shape fits whose points split (top down and by their column's
    height) into two parts of two heights (SPLIT_TOP_STEP) that each fit a primitive (cylinder or box) is two objects;
    the mask is shared out by the nearer part's points. Only hand-sized things (SQ_MAX_SIZE). Appends the new
    objects; returns their oids."""
    new = []
    taken = {o.oid for o in objects}
    for o in list(objects):
        if o.shape != "points" or o.label == "bin" or o.flat or o.points is None or len(o.points) < 2 * SPLIT_MIN_PTS:
            continue
        p = o.points
        if float(np.ptp(p[:, :2], axis=0).max()) > SQ_MAX_SIZE:
            continue
        col = _column_top(p)
        lab = _two_means(np.c_[p[:, :2], col])  # top down and by how tall the column is: two things of two heights
        parts = [p[lab == k] for k in (0, 1)]
        if min(len(q) for q in parts) < SPLIT_MIN_PTS or \
                np.linalg.norm(parts[0][:, :2].mean(0) - parts[1][:, :2].mean(0)) < SPLIT_MIN_GAP or \
                abs(float(np.median(col[lab == 0])) - float(np.median(col[lab == 1]))) < SPLIT_TOP_STEP:
            continue
        # the mask shared out: each pixel to the part whose projected point is nearest
        uv = view.color_uv(p)
        vv, uu = np.nonzero(o.mask)
        near = cKDTree(uv).query(np.c_[uu, vv])[1]
        masks = []
        for k in (0, 1):
            m = np.zeros_like(o.mask)
            sel = lab[near] == k
            m[vv[sel], uu[sel]] = True
            masks.append(m)
        fits = [fit_seen(view, q, o.surface_z, m) for q, m in zip(parts, masks)]
        if any(f["shape"] not in ("cylinder", "box") for f in fits):
            continue
        idx = o.idx if o.idx is not None and len(o.idx) == len(p) else None
        k0 = 0 if len(parts[0]) >= len(parts[1]) else 1  # the bigger part keeps the oid
        for k in (k0, 1 - k0):
            f = fits[k]
            if k == k0:
                o.points, o.mask = parts[k], masks[k]
                o.idx = None if idx is None else idx[lab == k]
                o.set_fit(f)
                continue
            n = 0
            while f"obj_{n}" in taken:
                n += 1
            oid = f"obj_{n}"
            taken.add(oid)
            objects.append(SeenObject(oid, parts[k], masks[k], list(o.regions), f["shape"], f["pose"], f["extents"],
                                      f["rms"], o.score, o.surface_z, o.colour, hull=f.get("hull"),
                                      roundness=f.get("roundness"), fits=f["fits"],
                                      idx=None if idx is None else idx[lab == k]))
            new.append(oid)
    return new


def mark_occlusions(objects: Sequence[SeenObject], eye: np.ndarray, touch_px: int = 3, min_touch: int = 8) -> None:
    """`occluded_by`: another object's outline meets this one's (within `touch_px`) and that object is
    nearer the camera (by 2 cm+): there, this one's edge is the other's edge, so part of it may be cut
    off. Conservative: a far thing just touching a near one's outline is flagged too. (An angle test on
    the centres missed a half-hidden can: its own radius came out small because it was hidden.)"""
    for o in objects:
        o.occluded_by = []
    for a in objects:
        if not a.mask.any():
            continue
        grown = ndimage.binary_dilation(a.mask, iterations=touch_px)
        ra = float(np.linalg.norm(np.asarray(a.pose[:2]) - eye[:2]))
        for b in objects:
            if b is a or b.label == "bin" or not b.mask.any() or int((grown & b.mask).sum()) < min_touch:
                continue
            if float(np.linalg.norm(np.asarray(b.pose[:2]) - eye[:2])) < ra - 0.02:
                a.occluded_by.append(b.oid)


def hollow(o: SeenObject) -> bool:
    """A container seen from above: its inside is lower than its rim (or empty of points)."""
    if o.extents[0] < 0.08 or o.extents[1] < 0.08 or o.extents[2] < 0.03:
        return False
    cxy, yaw, size = _min_rect(o.points[:, :2])
    c, s = math.cos(yaw), math.sin(yaw)
    loc = (o.points[:, :2] - cxy) @ np.array([[c, -s], [s, c]])
    inner = (np.abs(loc) < size / 2 * 0.5).all(1)
    h = o.points[:, 2] - o.surface_z
    rim = float(np.percentile(h[~inner], 90)) if (~inner).sum() > 10 else 0.0
    # the inner half of the footprint is a quarter of its area: compare point densities, not counts
    dens_in, dens_ring = inner.sum() / 0.25, (~inner).sum() / 0.75
    if dens_in < 0.2 * dens_ring:  # seen inside is empty (its floor sits at the table: not raised)
        return rim > 0.03
    return float(np.median(h[inner])) < rim - 0.03


# --- find(phrase) ---------------------------------------------------------------------------------------
@dataclass
class Hit:
    oid: str
    score: float
    why: str
    far: str = ""  # oid "" only: the words name this thing, on the table but set aside as out of reach (never a pick)
    past_m: float = 0.0  # ... and how far past the arms' reach it lies


SUPERLATIVES = {
    "tallest": lambda o: o.extents[2], "tall": lambda o: o.extents[2],
    "shortest": lambda o: -o.extents[2], "short": lambda o: -o.extents[2],
    "biggest": lambda o: float(np.prod(o.extents)), "big": lambda o: float(np.prod(o.extents)),
    "largest": lambda o: float(np.prod(o.extents)), "large": lambda o: float(np.prod(o.extents)),
    "smallest": lambda o: -float(np.prod(o.extents)), "small": lambda o: -float(np.prod(o.extents)),
    "nearest": lambda o: -o.pose[0], "closest": lambda o: -o.pose[0],
    "farthest": lambda o: o.pose[0], "furthest": lambda o: o.pose[0],
    "leftmost": lambda o: o.pose[1], "left": lambda o: o.pose[1],
    "rightmost": lambda o: -o.pose[1], "right": lambda o: -o.pose[1],
}
GENERIC = {"one", "thing", "item", "object", "it", "that", "this", "stuff"}
RELATIONS = re.compile(r"\b(left of|right of|next to|behind|in front of|beside|near|on top of|under|between)\b")
TIE = 0.15  # two candidates closer than this in score: ask, don't guess


# SAM 3's text head also reads a zoomed crop around the objects (12-13, docs/research/eyes_naming_1213.md). It sees
# the 640 x 400 head image resized to 1008 x 1008, where an item is ~25 px: on the crop (the VLM's crop, grown to the
# frame's shape so nothing is stretched more than the frame) the same model found the toy mushroom in 9 of 16 phrases
# instead of 1, the flashlight 12 of 32 instead of 0, and no more things that aren't there (both keyed sets).
ZOOM_TEXT = True
ZOOM_GAIN = 1.4  # zoom only when the crop's sides are at most 1 / this of the frame's (else the frame is the crop)


LINKS = {"on", "at", "to", "in", "of", "side", "hand", "most"}  # 'the can on the right', 'on the left-hand side': no noun


COMMAND_WORDS = {"pick", "up", "grab", "take", "get", "give", "bring", "fetch", "me", "you", "could", "would"}
#  'pick that up', 'grab the cup', 'bring me the can': the asking, not the thing (SAM 3 was asked for "pick up")


def _words(phrase: str) -> List[str]:
    return [w for w in re.findall(r"[a-z']+", phrase.lower()) if w not in ("the", "a", "an", "please")
            and w not in COMMAND_WORDS]


def _noun(words: List[str]) -> Tuple[Optional[str], str]:
    """(the superlative, the words the segmenter is asked for): 'the item on the right' -> ('right', '')."""
    sup = next((w for w in words if w in SUPERLATIVES), None)
    return sup, " ".join(w for w in words if w != sup and w not in GENERIC and not (sup and w in LINKS))


def find(ov: ObjectView, seg: Segmenter, phrase: str, allow_new: bool = False, vlm=None) -> List[Hit]:
    """Objects the phrase means, best first. Order (plan step 5): the segmenter's text head ->
    geometry words in code -> (relations: the VLM, not here yet) -> two close scores = ask.
    Every hit with a score within TIE of the best is returned, so the caller can ask."""
    if RELATIONS.search(phrase.lower()):
        if vlm is None:
            return [Hit("", 0.0, "relation: needs the VLM (set-of-marks)")]
        from roplay.perception.eyes.vlm import choose

        return choose(ov, vlm, phrase)
    words = _words(phrase)
    sup, noun = _noun(words)
    pool = [o for o in ov.objects if (o.label != "bin" or any(w in BIN_WORDS for w in words)) and not o.held
            and not robot_part(ov, o)]
    scored: Dict[str, Tuple[float, str]] = {}
    far: Dict[str, float] = {}  # what the words name among the things set aside as out of reach: oid -> score
    if noun:
        H, W = ov.scene.frames.color.shape[:2]
        for m in _text_masks(ov, seg, noun):
            best, biou = None, 0.0
            for o in pool:
                j = max(_iou(o.mask, m.mask), _contains(m.mask, o.mask) * 0.9)
                if j > biou:
                    best, biou = o, j
            if best is not None and biou > 0.3:
                sc = m.score * min(1.0, biou / 0.6)
                if sc > scored.get(best.oid, (0, ""))[0]:
                    scored[best.oid] = (sc, f"'{noun}' {m.score:.2f}, overlap {biou:.2f}")
                continue
            f = _far_named(ov, m)  # named, and already set aside as out of reach: seen, said so, not offered
            if f is not None:
                far[f[0]] = max(far.get(f[0], 0.0), f[1])
                continue
            o = _promote(ov, m)  # named, and standing in a region nothing explained (clutter): an object now
            why = "promoted from an unexplained region"
            if o is None:  # named, inside a much bigger object (a can against a laptop): carve it out
                o, why = _carve(ov, m), "carved out of a bigger object"
            if o is None and allow_new and m.score >= 0.5:  # named, no raised points: flat or clear
                o, why = _flat_object(ov, m), "no depth: placed from its footprint"
            if o is not None:
                from roplay.perception.eyes.tidy import item_or_why, piece_of

                par = piece_of(ov, o)
                if par is not None:  # a piece of something already there (a sticker on the cube): that thing
                    if par in pool:
                        sc = m.score * 0.9
                        if sc > scored.get(par.oid, (0, ""))[0]:
                            scored[par.oid] = (sc, f"'{noun}' {m.score:.2f}, a piece of it ({why})")
                    continue
                why_not = item_or_why(ov, o)
                if why_not is not None:  # named, but scenery (off the table, out of reach, a sliver): not offered
                    ov.scenery.append((o, why_not))
                    if why_not == "out of reach":
                        far[o.oid] = max(far.get(o.oid, 0.0), float(m.score))
                    continue
                ov.objects.append(o)
                if not o.held:  # at someone's hand: seen, not offered
                    pool.append(o)
                    scored[o.oid] = (m.score * 0.9, f"'{noun}' {m.score:.2f}, {why}")
                mark_occlusions(ov.objects, ov.scene.T_color[:3, 3])  # a new object may hide, or be hidden
        cands = [ov.get(k) for k in scored]
        near_best = max((v[0] for v in scored.values()), default=0.0)
        if far and (not cands or max(far.values()) - TIE > near_best):
            # nothing within reach is it, something past it is: "I see it, it's too far" (no pick). Also when the
            # words fit a thing out of reach clearly better than anything within reach (a cup 0.88 far vs a sock
            # roll 0.42 near): the near one is a lookalike, not what was named. Every far match within TIE of the
            # best comes back (several cans out of reach: the caller still answers "too far", never picks)
            return _far_hits(ov, far, noun)
        if not cands and vlm is not None and not sup:
            # a name the text head doesn't know (a toy mushroom, a sock roll): the VLM picks a number
            return _vlm_named(ov, vlm, phrase, noun)
    else:  # "the tall one": any thing the hand could hold (a side within the widest opening: a robot fact)
        from roplay.perception.eyes.scene import _Robot

        grip = max(e.max_width_m for e in _Robot.get().P.end_effectors.values())
        # and one the rehearsal can build: on the table handed to the twin, near enough to trust, and
        # shaped like a thing (not a sliver of cable, not tape 2 m away)
        cands = [o for o in pool if min(o.extents[:2]) <= grip and o.label != "bin" and on_twin_table(ov, o)
                 and math.hypot(o.pose[0], o.pose[1]) <= SWEEP_RANGE and _footprint_ok(o.extents[:2], o.extents[2])]
        scored = {o.oid: (0.5, "any thing") for o in cands}
    if not cands:
        return []
    if sup:
        key = SUPERLATIVES[sup]
        vals = sorted(((key(o), o) for o in cands), key=lambda t: -t[0])
        best = vals[0]
        second = vals[1] if len(vals) > 1 else None
        hits = [Hit(best[1].oid, max(0.5, scored[best[1].oid][0]), f"{sup}: {scored[best[1].oid][1]}")]
        floor = 0.0 if sup in ("biggest", "big", "largest", "large", "smallest", "small") else 0.01  # m; volumes: relative only
        if second is not None and abs(best[0] - second[0]) < max(0.08 * abs(best[0]), floor):
            hits.append(Hit(second[1].oid, hits[0].score, f"{sup}, about the same: {scored[second[1].oid][1]}"))
        return hits
    hits = sorted((Hit(k, v[0], v[1]) for k, v in scored.items()), key=lambda h: -h.score)
    return [h for h in hits if h.score >= hits[0].score - TIE]


def _zoom(ov: ObjectView, seg: Segmenter):
    """(encoding, (u0, v0, u1, v1)) of a crop around the look's objects (within reach and out of it) for the text head,
    or None (off, a stand-in segmenter, no objects, or the crop is most of the frame). Made once per look, on the first
    phrase (kept on `ov`): one more image encoding per look."""
    if ov.zoom_tried:
        return ov.zoom
    ov.zoom_tried = True
    if not (ZOOM_TEXT and getattr(seg, "zoom_text", False) and ov.scene is not None):
        return None
    objs = [o for o in ov.objects if o.label != "bin" and o.mask is not None and o.mask.any()]
    objs += [o for o, why in ov.scenery if why == "out of reach" and o.mask is not None and o.mask.any()]
    if not objs:
        return None
    from roplay.perception.eyes.vlm import _crop_box

    color = ov.scene.frames.color
    H, W = color.shape[:2]
    u0, v0, u1, v1 = _crop_box(ov, objs)
    w, h = u1 - u0, v1 - v0
    if w * H > h * W:  # no more stretched than the frame (the model squares both): grow the shorter side
        h = min(H, int(math.ceil(w * H / W)))
    else:
        w = min(W, int(math.ceil(h * W / H)))
    cu, cv = (u0 + u1) / 2, (v0 + v1) / 2
    u0 = int(min(max(round(cu - w / 2), 0), W - w))
    v0 = int(min(max(round(cv - h / 2), 0), H - h))
    if w * ZOOM_GAIN > W or h * ZOOM_GAIN > H:
        return None
    ov.zoom = (seg.encode(np.ascontiguousarray(color[v0:v0 + h, u0:u0 + w])), (u0, v0, u0 + w, v0 + h))
    return ov.zoom


def _text_masks(ov: ObjectView, seg: Segmenter, noun: str) -> List[Mask]:
    """The text head's masks for `noun`, best first: on the whole frame and on the zoomed crop (_zoom), its masks put
    back in the frame. The same thing found in both comes back twice: find keeps the better score per object."""
    out = list(seg.text(ov.enc, noun))
    z = _zoom(ov, seg)
    if z is not None:
        enc, (u0, v0, u1, v1) = z
        H, W = ov.scene.frames.color.shape[:2]
        for m in seg.text(enc, noun):
            big = np.zeros((H, W), bool)
            big[v0:v1, u0:u1] = m.mask
            b = m.box
            out.append(Mask(big, m.score, (b[0] + u0, b[1] + v0, b[2] + u0, b[3] + v0), m.label))
    return sorted(out, key=lambda m: -m.score)


def _far_named(ov: ObjectView, m) -> Optional[Tuple[str, float]]:
    """(oid, score) of the thing set aside as out of reach that text mask `m` lies on (find's overlap rule), or None."""
    best, biou = None, 0.0
    for o, why in getattr(ov, "scenery", None) or []:
        if why != "out of reach" or o.mask is None or o.mask.shape != m.mask.shape:
            continue
        j = max(_iou(o.mask, m.mask), _contains(m.mask, o.mask) * 0.9)
        if j > biou:
            best, biou = o, j
    if best is None or biou <= 0.3:
        return None
    return best.oid, float(m.score * min(1.0, biou / 0.6))


def _vlm_named(ov: ObjectView, vlm, phrase: str, noun: str) -> List[Hit]:
    """The VLM's pick over the numbered image: first among what is within reach; only when that is nothing,
    among the things set aside as out of reach, and a pick there is the "I see it, it's too far" hit (never
    offered as a pick). Two asks, not one image with both: the wider crop made the near items harder to name."""
    from roplay.perception.eyes.vlm import choose

    hits = choose(ov, vlm, phrase)
    if hits:
        return hits
    beyond = [o for o, why in getattr(ov, "scenery", None) or []
              if why == "out of reach" and o.mask is not None and o.mask.any()]
    hits = choose(ov, vlm, phrase, beyond) if beyond else []
    return _far_hits(ov, {h.oid: h.score for h in hits}, noun) if hits else []


def _far_hits(ov: ObjectView, far: Dict[str, float], noun: str) -> List[Hit]:
    """The far hits for the things out of reach the words name ({oid: score}): every one within TIE of the best,
    best first (one thing: one hit, as before; two cans out of reach: both, so the grade / the caller sees a tie)."""
    top = max(far.values())
    return [_far_hit(ov, k, far, noun) for k in sorted(far, key=lambda k: -far[k]) if far[k] >= top - TIE]


def _far_hit(ov: ObjectView, oid: str, far: Dict[str, float], noun: str) -> Hit:
    """The hit for a named thing out of reach: no oid (nothing to pick), `far` = its id, `past_m` = how far past."""
    from roplay.perception.eyes.tidy import reach_gap

    o = next(x for x, _ in ov.scenery if x.oid == oid)
    past = max(0.0, reach_gap(np.asarray(o.pose[:3]), ov.scene.frames.joints))
    return Hit("", 0.0, f"out of reach: '{noun}' {far[oid]:.2f} is {oid}, {past * 100:.0f} cm past the arms' reach",
               far=oid, past_m=round(past, 3))


def robot_part(ov: ObjectView, o: SeenObject) -> bool:
    """A small object whose points sit (median) within ROBOT_PART_DIST of a wrist or gripper body: the
    robot's own cable, bracket or camera module (a text mask can take one in), never offered."""
    from roplay.perception.eyes.scene import ROBOT_PART_BODIES, ROBOT_PART_DIST, ROBOT_PART_PTS, _Robot

    if o.flat or not len(o.points) or len(o.points) >= ROBOT_PART_PTS or ov.scene is None:
        return False
    if o.robot_dist is None:
        d = _Robot.get().self_filter.distance(o.points, ov.scene.frames.joints, ROBOT_PART_BODIES)
        o.robot_dist = float(np.median(d))
    return o.robot_dist < ROBOT_PART_DIST


def twin_table_rect(ov: ObjectView) -> Optional[Dict[str, Any]]:
    """The table rectangle `to_tabletop` hands the rehearsal (obstacles.handed_rect of obstacles.table_rect: its
    keys, the table frame turned by `yaw`), or None (no work surface). The one rule for tidy, find and the
    hand-over (EYE-52: the duplicate fallback that rebuilt an unclipped rectangle is gone)."""
    from roplay.perception.eyes.obstacles import handed_rect

    s = ov.scene.work_surface if ov.scene is not None else None
    return None if s is None else handed_rect(ov.scene)


def on_twin_table(ov: ObjectView, o: SeenObject) -> bool:
    """Standing on the table the rehearsal gets: its base on the plane under it (tidy.on_work_plane: the
    plane at the item, not the table's centre height -- EYE-36) and its centre inside the handed rectangle
    (what `to_tabletop` keeps). No table known (no scene): True."""
    from roplay.perception.eyes.obstacles import rect_contains
    from roplay.perception.eyes.tidy import on_work_plane

    r = twin_table_rect(ov)
    if r is None:
        return True
    return on_work_plane(ov, o) and rect_contains(r, float(o.pose[0]), float(o.pose[1]))


def _new_oid(ov: ObjectView) -> str:
    used = [int(o.oid.split("_")[1]) for o in ov.objects if o.oid.startswith("obj_") and o.oid[4:].isdigit()]
    return f"obj_{max(used, default=-1) + 1}"


def _off_people(ov: ObjectView, idx: np.ndarray) -> np.ndarray:
    """Cloud indices not on a person (people stay obstacles, never become objects)."""
    if ov.people is None or not len(idx):
        return idx
    if ov._uv is None:
        ov._uv = _cloud_uv(ov.scene)
    H, W = ov.people.shape
    uv = ov._uv[idx]
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    on = np.zeros(len(idx), bool)
    on[ok] = ov.people[uv[ok, 1], uv[ok, 0]]
    return idx[~on]


def _at_hand(ov: ObjectView, mask: np.ndarray) -> bool:
    if ov.hands is None:
        return False
    return int((mask & ndimage.binary_dilation(ov.hands, iterations=3)).sum()) >= 8


def _promote(ov: ObjectView, m: Mask) -> Optional[SeenObject]:
    """A text mask over raised points no object owns yet (an unexplained region, or the unowned part
    of a region other objects took pieces of): those points become an object. Whatever else is in
    the region stays an obstacle."""
    view = ov.scene
    regs = [r for r in view.regions if r.candidate and len(r.idx)]
    if not regs:
        return None
    if ov._uv is None:
        ov._uv = _cloud_uv(view)
    member = np.concatenate([r.idx for r in regs])
    idx = np.intersect1d(lift(view, ov._uv, m.mask, grow=1), member)
    owned = [o.idx for o in ov.objects if o.idx is not None]
    claimed = np.concatenate(owned) if owned else np.zeros(0, int)
    idx = _off_people(ov, np.setdiff1d(idx, claimed))
    if len(idx) < MIN_OBJ_PTS:
        return None
    p = view.cloud[idx]
    rids = sorted({r.rid for r in regs if np.isin(r.idx, idx).any()})
    # what it stands on: the surface of the region holding most of its points (a thing on the floor
    # isn't on the table), its plane's height under the thing
    si = max(regs, key=lambda r: int(np.isin(r.idx, idx).sum())).surface
    sz = _surface_under(view, si, np.median(p[:, :2], axis=0))
    fit = fit_seen(view, p, sz, m.mask)
    o = SeenObject(_new_oid(ov), p, m.mask, rids, fit["shape"], fit["pose"], fit["extents"], fit["rms"],
                   m.score, sz, tuple(int(c) for c in np.median(view.colors[idx], axis=0)), hull=fit.get("hull"),
                   roundness=fit.get("roundness"), fits=fit["fits"], idx=idx, held=_at_hand(ov, m.mask))
    return o


def _carve(ov: ObjectView, m: Mask) -> Optional[SeenObject]:
    """The text mask lies inside one object at least 3x its size: its points leave that object and
    become their own (the rest keeps its shape refitted). Clutter that geometry merged, named apart."""
    host = next((o for o in ov.objects if o.idx is not None and o.label != "bin" and _contains(o.mask, m.mask) > 0.8
                 and o.mask.sum() > 3 * m.mask.sum()), None)
    if host is None:
        return None
    view = ov.scene
    if ov._uv is None:
        ov._uv = _cloud_uv(view)
    idx = np.intersect1d(lift(view, ov._uv, m.mask, grow=1), host.idx)
    rest = np.setdiff1d(host.idx, idx)
    if len(idx) < MIN_OBJ_PTS or len(rest) < MIN_OBJ_PTS:
        return None
    si = view.regions[host.regions[0]].surface if host.regions else view.surfaces.index(view.work_surface)
    sz = _surface_under(view, si, np.median(view.cloud[idx, :2], axis=0))
    f = fit_seen(view, view.cloud[idx], sz, m.mask)
    piece = SeenObject(_new_oid(ov), view.cloud[idx], m.mask, list(host.regions), f["shape"], f["pose"], f["extents"],
                       f["rms"], m.score, sz, tuple(int(c) for c in np.median(view.colors[idx], axis=0)),
                       hull=f.get("hull"), roundness=f.get("roundness"), fits=f["fits"], idx=idx,
                       held=_at_hand(ov, m.mask))
    from roplay.perception.eyes.tidy import FRAGMENT_SHARE, _piece_share

    if _piece_share(view, piece, host, {}) >= FRAGMENT_SHARE:
        return None  # a piece of the host by the tidy's rule 1 (a sticker on the cube, 12-11): nothing carved
    hz = _surface_under(view, si, np.median(view.cloud[rest, :2], axis=0))  # the host's surface, under each part
    hf = fit_seen(view, view.cloud[rest], hz, host.mask & ~m.mask)
    host.points, host.idx, host.mask = view.cloud[rest], rest, host.mask & ~m.mask
    host.set_fit(hf)
    host.surface_z = hz
    return piece


def _main_blob(mask: np.ndarray) -> np.ndarray:
    """The mask's largest connected piece (SAM 3 sometimes adds a speck far from the thing)."""
    from scipy import ndimage

    lab, k = ndimage.label(mask)
    return mask if k <= 1 else lab == 1 + int(np.argmax(np.bincount(lab.ravel())[1:]))


def _flat_object(ov: ObjectView, m: Mask) -> Optional[SeenObject]:
    """A mask with no depth: cast its pixels onto the work surface (clear cups, shiny cans, flat things)."""
    s = ov.scene.work_surface
    if s is None:
        return None
    mask = _main_blob(m.mask)  # one thing: a speck elsewhere in the mask would stretch the footprint
    v, u = np.nonzero(mask)
    if len(u) < 20:
        return None
    sel = np.linspace(0, len(u) - 1, min(len(u), 400)).astype(int)
    c, d = ov.scene.pixel_rays(np.c_[u[sel], v[sel]])
    denom = d @ s.normal
    tt = -(s.d + c @ s.normal) / np.where(np.abs(denom) < 1e-6, np.nan, denom)
    p = c + tt[:, None] * d
    p = p[np.isfinite(p).all(1) & (tt > 0)]
    if len(p) < 10 or not s.over(p[:, :2]).mean() > 0.5:
        return None
    # height: what depth did see under the mask (a lying pipe reads a few mm: thin, dark), at least 1 cm
    if ov._uv is None:
        ov._uv = _cloud_uv(ov.scene)
    under = lift(ov.scene, ov._uv, mask, min_height=-1.0, grow=0)
    h = float(np.percentile(s.above(ov.scene.cloud[under]), 95)) if len(under) >= 5 else 0.0
    h = max(0.01, h)
    cxy, yaw, size = _min_rect(p[:, :2], trim=1.0)
    sz = float(np.median(p[:, 2]))  # the plane under it (the footprint was cast onto it)
    return SeenObject(_new_oid(ov), p, m.mask, [], "points", (float(cxy[0]), float(cxy[1]), sz + h / 2, float(yaw)),
                      (float(size[0]), float(size[1]), h), 0.0, m.score, sz, flat=True,
                      held=_at_hand(ov, m.mask))


# --- the bin as the tub it is --------------------------------------------------------------------------
# Robot day 12-05: the bin went to the twin as its points' axis-aligned box (42 x 39 cm, yaw 0) standing
# straight down to the table; the real one is a 37.5 x 27.5 cm tub turned 30 deg whose walls slope in to
# the bottom, so at table level the box was 4-12 cm fatter, and a cube 2.6-3 cm "inside" its wall was shot
# out by the twin. fit_tub: the rim (outer top rectangle) is the smallest rectangle round the top band's
# points (turned as seen), grown to hold the bin's points; the bottom footprint comes from the walls seen
# below the rim's lip: each wall's points (away from the corners), their median distance to the rim's
# edge per height step, a line through those -> where it meets the table. The camera sees the inside of
# the far walls (that face + the wall's thickness is the outside) and the outside of the near ones.
# A wall with too few steps (hidden, behind an item) gives nothing; the bottom is the rim less the smallest
# inset of the walls that do (one tub, its walls lean alike); no wall at all: a box under the rim (too big,
# never too small).
TUB_TOP_BAND = 0.03  # m below the rim's top: the rim's points
TUB_BAND = 0.06  # m in from the rim's edge: a wall's points
TUB_ALONG = 0.7  # share of the wall's half-length (from its middle) used: the corners round off
TUB_LO, TUB_HI = 0.008, 0.75  # wall points from 8 mm over the table to 3/4 of the height (under the rim's lip)
TUB_STEP = 0.01  # m: height steps
TUB_STEP_PTS = 10  # points a step needs
TUB_MIN_STEPS = 4  # steps a wall needs (spanning >= TUB_MIN_SPAN)
TUB_MIN_SPAN = 0.035
TUB_MAX_RMS = 0.004  # m: a wall's line fit
TUB_MAX_LEAN = 0.4  # inset / height above this (22 deg) isn't a wall: not used
RIM_HOLD = 99.5  # % of the bin's points the rim holds (each side grown to its percentile)


def fit_tub(points: np.ndarray, surface_z: float, eye: np.ndarray, height: Optional[float] = None,
            wall: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """The bin as a tub from its depth points (floor frame): {centre, yaw, rim (x, y), height, bottom (x, y)
    or None (a box), walls: per wall what was fitted}. None if there are too few points for a rim.
    `height`: the bin's height (None: the points' 99th percentile); `wall`: its thickness (the twin's)."""
    from roplay.sim.venue import BIN_WALL

    wall = BIN_WALL if wall is None else wall
    p = np.asarray(points, float)
    if len(p) < 50:
        return None
    z = p[:, 2] - surface_z
    h = float(height) if height else float(np.percentile(z, 99))
    top = z > float(np.percentile(z, 99)) - TUB_TOP_BAND
    if top.sum() < 30:
        return None
    cxy, yaw, size = _min_rect(p[top, :2], trim=1.0)
    c, s = math.cos(yaw), math.sin(yaw)
    d = p[:, :2] - cxy
    uv = np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]]
    # grown to hold the bin's points (a rim corner a trim cut, a lip lower than the band)
    lo = np.minimum(-size / 2, np.percentile(uv, 100 - RIM_HOLD, axis=0))
    hi = np.maximum(size / 2, np.percentile(uv, RIM_HOLD, axis=0))
    mid = (lo + hi) / 2
    cxy = cxy + np.array([c * mid[0] - s * mid[1], s * mid[0] + c * mid[1]])
    uv -= mid
    half = (hi - lo) / 2
    de = np.asarray(eye[:2], float) - cxy
    euv = np.array([c * de[0] + s * de[1], -s * de[0] + c * de[1]])
    walls: Dict[str, Dict[str, Any]] = {}
    used: List[float] = []  # the insets of the walls that gave one
    for name, k, sg in (("+x", 0, 1), ("-x", 0, -1), ("+y", 1, 1), ("-y", 1, -1)):
        w = sg * uv[:, k]  # out through this wall
        o = uv[:, 1 - k]
        outer = bool(sg * euv[k] > half[k])  # the camera is outside this wall: it sees its outer face
        sel = (np.abs(o) < TUB_ALONG * half[1 - k]) & (w > half[k] - TUB_BAND) & (z > TUB_LO) & (z < TUB_HI * h)
        zs, ws = [], []
        for z0 in np.arange(TUB_LO, TUB_HI * h, TUB_STEP):
            kk = sel & (z >= z0) & (z < z0 + TUB_STEP)
            if kk.sum() >= TUB_STEP_PTS:
                zs.append(float(np.median(z[kk])))
                ws.append(float(np.median(w[kk])) - half[k])
        rec: Dict[str, Any] = {"face": "outer" if outer else "inner", "steps": len(zs), "points": int(sel.sum())}
        walls[name] = rec
        if len(zs) < TUB_MIN_STEPS or zs[-1] - zs[0] < TUB_MIN_SPAN:
            rec["used"] = False
            continue
        A = np.c_[np.ones(len(zs)), zs]
        (c0, slope), *_ = np.linalg.lstsq(A, np.asarray(ws), rcond=None)
        rms = float(np.sqrt(np.mean((A @ [c0, slope] - ws) ** 2)))
        foot = float(c0) + (0.0 if outer else wall)  # the outer face where it meets the table, from the rim's edge
        inset = max(0.0, -foot)
        ok = rms < TUB_MAX_RMS and slope > -0.05 and inset < TUB_MAX_LEAN * h
        rec.update(slope=round(float(slope), 4), inset=round(inset, 4), rms=round(rms, 4), used=bool(ok))
        if ok:
            used.append(inset)
    if not used:
        bottom, how = None, "no wall seen well enough: a box under the rim"
    else:
        # the smallest inset of the walls seen, all round (one tub, its walls lean alike): the fattest
        # bottom they allow. A near wall's outside reads deeper (12-05: 4-5 cm, its foot rounds in to the
        # table) than the far walls' insides (1-2 cm): the bottom never comes out smaller than any wall says
        ins = min(used)
        names = [n for n, r in walls.items() if r.get("used")]
        how = f"smallest inset of the walls seen ({', '.join(names)})"
        bottom = (float(max(2 * half[0] - 2 * ins, 4 * wall)), float(max(2 * half[1] - 2 * ins, 4 * wall)))
    return {"centre": (float(cxy[0]), float(cxy[1])), "yaw": float(yaw), "rim": (float(2 * half[0]), float(2 * half[1])),
            "height": h, "bottom": bottom, "how": how, "walls": walls}


def bin_meas(b: SeenObject, eye: np.ndarray):
    """The bin for the twin (sim/tabletop.BinMeas): the tub fitted to its points (fit_tub; its height the
    object's), else (too few points, placed flat) its box as before."""
    from roplay.sim.tabletop import BinMeas

    f = None if b.flat or b.points is None else fit_tub(b.points, b.surface_z, eye, height=b.extents[2])
    if f is None:
        return BinMeas(x=b.pose[0], y=b.pose[1], size=(b.extents[0], b.extents[1], b.extents[2]), z=b.surface_z,
                       yaw=b.pose[3])
    return BinMeas(x=f["centre"][0], y=f["centre"][1], size=(f["rim"][0], f["rim"][1], f["height"]), z=b.surface_z,
                   yaw=f["yaw"], bottom=f["bottom"],
                   fit={"how": f["how"], "walls": f["walls"],
                        "box_was": [round(float(v), 4) for v in (*b.pose[:2], *b.extents, b.pose[3])]})


# --- hand-over to the rehearsal ------------------------------------------------------------------------
BIN_RIM_SLACK = 0.02  # m: what lies in the bin and rises no more than this over its rim isn't an obstacle either


def in_bin_rim(b, x: float, y: float) -> bool:
    """Is (x, y) (a seen object's centre) inside the bin's rim (its outer top rectangle, BinMeas `b`)?"""
    c, s_ = math.cos(b.yaw), math.sin(b.yaw)
    u, v = c * (x - b.x) + s_ * (y - b.y), -s_ * (x - b.x) + c * (y - b.y)
    return abs(u) < b.size[0] / 2 and abs(v) < b.size[1] / 2


TILT_MIN_POINTS = 2000  # the table plane's inliers below this: its tilt isn't trusted, the twin's top goes in level
TILT_MAX_RESIDUAL_M = 0.006  # m: the plane's robust residual above this (a cloth's folds, a warped top): level
TILT_MAX_DEG = 8.0  # deg: a fitted tilt past this is a bad fit, not a table things stand on: level (said)


def table_tilt(s) -> Tuple[float, float, Dict[str, Any]]:
    """The work plane's tilt for the twin's table (TableMeas.pitch / roll, rad, robot frame) and how it was got:
    the fitted plane's normal when the fit is trusted (points, residual, tilt within the limits above), else level
    (0, 0) with the reason. The twin models what was measured: any table, tilted or not, no scene rule."""
    from roplay.sim.venue import tilt_from_normal

    n = getattr(s, "normal", None)
    if n is None:
        return 0.0, 0.0, {"why": "level: no fitted table plane"}
    n = np.asarray(n, float)
    npts, res = int(getattr(s, "n_points", 0) or 0), float(getattr(s, "residual_m", 0.0) or 0.0)
    tilt = float(np.degrees(np.arccos(min(1.0, abs(float(n[2]) / max(1e-9, float(np.linalg.norm(n))))))))
    fit = dict(points=npts, residual_mm=round(res * 1e3, 2), fitted_tilt_deg=round(tilt, 2))
    why = None
    if npts < TILT_MIN_POINTS:
        why = f"{npts} plane points (< {TILT_MIN_POINTS})"
    elif res > TILT_MAX_RESIDUAL_M:
        why = f"plane residual {res * 1e3:.1f} mm (> {TILT_MAX_RESIDUAL_M * 1e3:.0f} mm)"
    elif tilt > TILT_MAX_DEG:
        why = f"fitted tilt {tilt:.1f} deg (> {TILT_MAX_DEG:.0f} deg: a bad fit)"
    if why is not None:
        return 0.0, 0.0, {"why": f"level: the plane fit isn't trusted ({why})", **fit}
    pitch, roll = tilt_from_normal(n)
    return pitch, roll, {"how": "the eyes' fitted table plane", **fit}


def to_tabletop(ov: ObjectView, named: Optional[Dict[str, str]] = None, side: Sequence[SceneView] = (),
                timings: Optional[Dict[str, float]] = None):
    """The scene the rehearsal and RealG2's mirror build from (`sim/tabletop.py`): cylinders, boxes and
    upright superquadrics (dims its full size, `roundness` its exponents; the twin collides with its
    convex mesh); a `points` object goes in as its extruded box (too big, never too small). The bin:
    the tub fitted to its points (bin_meas).
    Each item's mass / friction come with a spread and their source (eyes/physics.py: catalogue by
    name, the VLM's guess, or the default); `named` = {oid: the person's words} for the item they named.

    The table is clipped to what was seen of it (eyes/obstacles.table_rect: not over a wall or past
    its edge); everything else seen within reach -- walls, things on the floor, items off the table or
    past it, the part of the table left out -- goes in as static boxes (`obstacles`), and the head view
    goes in `views` so the rehearsal keeps out of the space it didn't see (sim/keepout.py).

    side: looks of the same scene with the head turned (eyes/sweep.py, same torso and arms): what they
    see joins the obstacles and their cameras join `views` -- always both (a view without its obstacles
    would call space free that holds something).

    timings: a dict to fill with this step's stage times (items, obstacles, keepout views), or None."""
    from roplay.perception.eyes.obstacles import head_view, scene_obstacles, table_rect
    from roplay.perception.eyes.sweep import view_source
    from roplay.perception.eyes.physics import item_physics, pose_std
    from roplay.sim.tabletop import BinMeas, ItemMeas, TableMeas, TabletopMeas
    from roplay.storage.item_memory import ItemMemory, signature

    memory = ItemMemory.default()  # None: off, or nothing remembered yet (then every item as before)

    from roplay.perception.eyes.checks import look_checks
    from roplay.perception.eyes.obstacles import handed_rect, rect_contains, table_meas_args, twin_has_yaw
    from roplay.perception.eyes.tidy import on_work_plane

    t = timings if timings is not None else {}
    t0 = time.perf_counter()
    # a look from a camera pose the head calibration never saw: every item's position spread widens
    # (physics.OUTSIDE_CALIB_XY; scene.look_health, the same test checks.py warns on)
    outside_calib = bool((getattr(ov.scene, "health", None) or {}).get("calib_outside"))
    s = ov.scene.work_surface
    if s is None:  # (EYE-38: was a TypeError on rect["near_x"]) -- an honest answer, checks and all
        ov.checks = look_checks(ov)
        raise NoWorkSurface(ov.checks)
    rect = table_rect(ov.scene)
    hand = handed_rect(ov.scene, rect)  # what the twin gets: the yawed table, or square until TableMeas.yaw (B2)
    args = table_meas_args(hand)
    if not twin_has_yaw():
        args.pop("yaw", None)
    table = TableMeas(height=s.height, near_edge_seen=rect["near_edge_seen"], **args)
    pitch, roll, tilt_fit = table_tilt(s)  # the top tilted as the eyes measured it (12-15), else level and why
    table = table.model_copy(update=dict(pitch=pitch, roll=roll, tilt_fit=tilt_fit,
                                         **({"height": s.height_at(table.centre())} if pitch or roll else {})))
    b = ov.bin
    if b is not None:
        bin_ = bin_meas(b, ov.scene.T_color[:3, 3])
    else:  # none seen: a 1 cm placeholder out of the way (the format needs a bin), marked absent (EYE-39) -- never a
        # drop target: the drop check says "unchecked", the brain / rehearsal must say "I can't see the bin" (B2/B4)
        bin_ = BinMeas(x=0.0, y=-1.5, size=(0.01, 0.01, 0.01),
                       fit={"absent": True, "how": "no bin seen: a placeholder out of the way, not a drop target"})
    items, handed = [], []  # handed: cloud indices of what goes in as an item or the bin (not obstacles)
    in_bin: List[str] = []
    dropped: List[Dict[str, Any]] = []  # (EYE-37) every object not handed over as an item, and why
    for o in ov.objects:
        if o is b:
            continue
        if not on_work_plane(ov, o):  # things on the floor (the format puts items on the table: they'd float);
            # the plane under the item, not the table's centre height (EYE-36)
            dropped.append(dict(oid=o.oid, why="not on the work plane", at=[round(float(v), 3) for v in o.pose[:2]],
                                base_off_m=round(float(o.surface_z - s.height_at(o.pose[:2])), 3)))
            continue
        if b is not None and in_bin_rim(bin_, o.pose[0], o.pose[1]):
            # inside the bin's rim: in the bin, not on the table (a bin standing on the table has its floor at the
            # table's height, so what lies in it passed the test above: twin 12-06, the can just dropped was seen as
            # a "thing" on the table, standing in the bin, and the next rehearsal put it there twice). Not an item
            # to pick; what of it rises over the rim (BIN_RIM_SLACK) stays an obstacle
            in_bin.append(o.oid)
            if o.idx is not None and o.surface_z + float(o.extents[2]) <= bin_.z + bin_.size[2] + BIN_RIM_SLACK:
                handed.append(o.idx)
            continue
        if not rect_contains(hand, float(o.pose[0]), float(o.pose[1])):
            # past the table we hand over (the next table, same height): it would float there. Said, not silent
            # (EYE-37): checks.py S1 counts it when it stands on the plane inside the plane's outline
            dropped.append(dict(oid=o.oid, why="outside the twin table", at=[round(float(v), 3) for v in o.pose[:2]],
                                **({"yaw_dropped_deg": hand["yaw_dropped"]} if "yaw_dropped" in hand else {})))
            continue
        rgba = [c / 255 for c in o.colour] + [1.0]
        cyl = o.shape == "cylinder"
        sq = o.shape == "superquadric" and o.roundness is not None
        shape, dims = ("cylinder", [o.extents[0] / 2, o.extents[2]]) if cyl else ("box", list(o.extents))
        about = o.about or {}
        # a superquadric's physics as its bounding box's (the default tier's mass: the heavy side); an item the
        # robot has handled before: what it measured (item memory, matched by these names and the look)
        names = [o.label, (named or {}).get(o.oid, ""), about.get("name", "")]
        ph = item_physics(names, about, shape, dims, memory=memory, sig=signature(shape, dims, rgba))
        items.append(ItemMeas(name=o.oid, kind=o.label or "thing", shape="superquadric" if sq else shape, dims=dims,
                              roundness=list(o.roundness) if sq else None, x=o.pose[0], y=o.pose[1],
                              yaw=0.0 if cyl else o.pose[3], rgba=rgba, mass=ph.mass, friction=ph.friction,
                              mass_std=ph.mass_std, friction_std=ph.friction_std,
                              pose_std=pose_std(o.shape, o.fit_rms, bool(o.occluded_by), o.flat, outside_calib),
                              physics_source=ph.source, physics_note=ph.note,
                              aka=[n for n in dict.fromkeys(names) if n and n != "thing"] or None,
                              memory_id=ph.memory_id))
        if o.idx is not None:
            handed.append(o.idx)
    meas = TabletopMeas(table=table, bin=bin_, items=items)
    if b is not None and b.idx is not None:
        handed.append(b.idx)
    t["items"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    boxes, note = scene_obstacles(ov.scene, meas, explained=np.concatenate(handed) if handed else None, more=side)
    note["table_clipped"] = rect["clipped"]
    note["table_rect"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rect.items()
                          if k in ("near_x", "far_x", "y0", "y1", "yaw", "coverage", "rule", "extended_m")}
    if "yaw_dropped" in hand:
        note["table_handed"] = {k: round(float(hand[k]), 4) for k in ("near_x", "far_x", "y0", "y1")}
        note["table_handed"]["why"] = f"the table is turned {hand['yaw_dropped']:+.1f} deg; the twin takes no yaw yet (B2): square"
    if in_bin:
        note["in_bin"] = in_bin  # seen inside the bin's rim: not items on the table
    if dropped:
        note["dropped"] = dropped
    if b is None:
        note["absent"] = ["bin"]
    meas.obstacles, meas.obstacle_note = boxes, note
    ov.checks = look_checks(ov, meas)  # (S1 with the hand-over's drops, S2, S3) into the scene file too
    note["checks"] = ov.checks
    t["obstacles"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    meas.views = [head_view(ov.scene)] + [head_view(v, view_source(v.frames)) for v in side]
    t["keepout_views"] = time.perf_counter() - t0
    return meas
