"""What the eyes' object layer shares: its numbers, a seen object and a look's objects (SeenObject, ObjectView), lifting
a mask to the cloud, mask overlap, the smallest rectangle, the depth image's fx, footprint and surface helpers (moved
from roplay/perception/eyes/objects.py, which still offers every name).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

from roplay.perception.eyes.scene import SceneView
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


def _main_blob(mask: np.ndarray) -> np.ndarray:
    """The mask's largest connected piece (SAM 3 sometimes adds a speck far from the thing)."""
    from scipy import ndimage

    lab, k = ndimage.label(mask)
    return mask if k <= 1 else lab == 1 + int(np.argmax(np.bincount(lab.ravel())[1:]))
