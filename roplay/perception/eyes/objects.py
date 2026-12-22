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

The file was split on 12-22 (no behaviour change). `fit_shape` / `fit_seen` / `shape_tiers`, `look_objects`,
`objects_from_masks`, `split_merged`, `find`, `_promote` and `_carve` are here; the rest is in modules beside it, and
every name this module had is still importable from it:
  objects_common    the numbers, SeenObject, ObjectView, lift, mask overlap, _min_rect, _depth_fx, NoWorkSurface
  objects_shape     the shape fit's pieces: top face and outline, box / cylinder fit, rim, widths, superquadric choice
  objects_look      the look's helpers: prompts, split parts, occlusions, hollow, robot parts, people, flat things
  objects_find      find's words and helpers: Hit, superlatives, the noun, the zoomed text head, far things
  objects_tub       the bin as a tub: fit_tub, bin_meas, in_bin_rim
  objects_tabletop  the work plane (table_tilt, _table_frame, the twin's table rect) and to_tabletop
New code goes in the part it belongs to (or a new one), not here. Tests set `objects._top_outline` (read by `fit_shape`)
and the realistic twin sets `objects.find` (read by `look_objects`, and by callers through this module): whatever reads
one of those must read it in this module, so those readers stayed here, and so did everything that calls them.
"""

from __future__ import annotations

import math
import re  # noqa: F401
import time
from dataclasses import dataclass, field  # noqa: F401
from typing import Any, Dict, List, Optional, Sequence, Tuple  # noqa: F401

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix  # noqa: F401
from scipy.sparse.csgraph import connected_components  # noqa: F401
from scipy.spatial import ConvexHull, cKDTree

from roplay.perception.eyes.scene import RaisedRegion, SceneView  # noqa: F401
from roplay.perception.eyes.segment import Mask, Segmenter
from roplay.storage.schemas import PerceivedObject  # noqa: F401
from roplay.perception.eyes.objects_common import (BIN_WORDS, BOX_EDGE_PX, COLOUR_EDGE_PX, COVER_MIN,  # noqa: F401
                                                   CYL_OVER_BOX_TOP, DIAGONAL, DIAGONAL_FIT, EDGE_PX, ERODE_PX,
                                                   FIT_RMS, HOLLOW_DROP, HOLLOW_IN, HOLLOW_SHARE, LOW_OBJECT,
                                                   MASK_OVER_BOX, MASK_OVER_TOP, MIN_FOOTPRINT, MIN_MASK_SCORE,
                                                   MIN_OBJ_PTS, NoWorkSurface, OPEN_TOP_PCT, ObjectView, PERSON_SHARE,
                                                   PERSON_WORDS, RIM_EDGE_PX, SAME_MASK_IOU, SIL_TRIM, SPLIT,
                                                   SQUARE_TOP, SQ_GAIN, SQ_MAX_SIZE, SQ_PRIMITIVE, SQ_TOL, SWEEP_PX,
                                                   SWEEP_RANGE, SWEEP_WORDS, SeenObject, TOP_BAND, TOP_DENSE, TOP_FACE,
                                                   TOP_MIN_PTS, UNSEEN_LOW, _FX, _cloud_uv, _contains, _depth_fx,
                                                   _footprint_ok, _iou, _main_blob, _min_rect, _surface_under, lift)
from roplay.perception.eyes.objects_shape import (SIL_KEEP, _box_rms, _circle, _cyl_rms, _rect_at,  # noqa: F401
                                                  _rect_yaw, _rim_circle, _rim_not_front, _squareness, _top_face,
                                                  _top_outline, choose_superquadric, colour_place, colour_width,
                                                  depth_cover, mask_rays, over_top, seen_through_top, sil_width)
from roplay.perception.eyes.objects_look import (COLUMN_OTHERS, SPLIT_COLUMN, SPLIT_MIN_GAP,  # noqa: F401
                                                 SPLIT_MIN_PTS, SPLIT_TOP_STEP, _at_hand, _column_box, _column_top,
                                                 _flat_object, _new_oid, _off_people, _prompts, _two_means, hollow,
                                                 mark_occlusions, robot_part)
from roplay.perception.eyes.objects_find import (COMMAND_WORDS, GENERIC, Hit, LINKS, RELATIONS,  # noqa: F401
                                                 SUPERLATIVES, TIE, ZOOM_GAIN, ZOOM_TEXT, _far_hit, _far_hits,
                                                 _far_named, _noun, _text_masks, _vlm_named, _words, _zoom)
from roplay.perception.eyes.objects_tub import (BIN_RIM_SLACK, RIM_HOLD, TUB_ALONG, TUB_BAND, TUB_HI,  # noqa: F401
                                                TUB_LO, TUB_MAX_LEAN, TUB_MAX_RMS, TUB_MIN_SPAN, TUB_MIN_STEPS,
                                                TUB_STEP, TUB_STEP_PTS, TUB_TOP_BAND, bin_meas, fit_tub, in_bin_rim)
from roplay.perception.eyes.objects_tabletop import (TABLE_FRAME_Z_M, TILT_MAX_DEG, TILT_MAX_RESIDUAL_M,  # noqa: F401
                                                     TILT_MIN_POINTS, _table_frame, on_twin_table, table_tilt,
                                                     to_tabletop, twin_table_rect)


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
