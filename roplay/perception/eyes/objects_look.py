"""Helpers of the look: a region's prompt (its box, down to the table for a clear body), the parts of a merged mask,
what hides what, a hollow thing, the robot's own parts, a new object's id, people and the hand, a flat thing placed
from its mask (moved from roplay/perception/eyes/objects.py, which still offers every name). `look_objects`,
`objects_from_masks`, `split_merged`, `_promote` and `_carve` stay in objects.py: they fit shapes (`fit_seen` ->
`fit_shape`, which has to stay there).
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from roplay.perception.eyes.objects_common import (ObjectView, SeenObject, UNSEEN_LOW, _cloud_uv, _footprint_ok,
                                                   _main_blob, _min_rect, lift)
from roplay.perception.eyes.scene import RaisedRegion, SceneView
from roplay.perception.eyes.segment import Mask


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
