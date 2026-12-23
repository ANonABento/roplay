"""Landmarks while mapping and driving: one head RGB-D look every LOOK_EVERY_M or after a turn, the open-vocabulary
detector's masks lifted into the map by depth and the map pose, merged across looks, and offered as **suggested
places** (a stand spot + facing) the operator accepts, renames or rejects on the console's Places page. A suggestion
is never a drive target until accepted (user 12-15).

    rig = LandmarkRig(grab, TwinDetector(...), memory=ObjectMemory(...))
    rig.attach(explorer, driver)        # looks scheduled from the explorer's pose feed, on the rig's own thread
    rig.lmap.suggestions(grid)          # [Suggestion]: label, centre, size, yaw, stand pose, evidence

**Speed first.** The look never slows the drive: the frame is grabbed and processed on the rig's worker thread, one
look in flight at most (a look due while one runs waits for it: never queued up), lifted with the pose read at the
grab. On the Thor a look is the detector's GPU time (detect.py: ~0.8 s encode + ~0.1 s a word); `gpu_share()` reports
what the looks took against the drive time.

**Lifting** (`lift`): the mask eroded ERODE_PX (edge pixels jump to the background), its depth pixels within
LIFT_RANGE, camera -> base (the head's pose in the base frame: FK on the robot, `HeadView.cam_in_base` in the twin) ->
map (the pose at the grab); the floor (under FLOOR_CUT) is cut. A sighting is its footprint cells (FOOT_RES) + height.

**Merging** (`LandmarkMap.add_look`): a sighting joins the entry of its label whose footprint it overlaps (or whose
centre is within MERGE_GAP of its own footprint), else starts one. Each entry counts the looks that saw it (`hits`)
and the looks that should have and didn't (`misses`: its centre in the frame, in range, not hidden behind something
nearer in the depth image). A suggestion needs MIN_HITS hits and a hit ratio of MIN_RATIO: a detector's one-off
mistake isn't offered, and a consistent confusion seen from several sides tends to be outvoted by its misses.

**Its place** (`Suggestion.stand`): table-like things (tables, counters, shelves, bins) get the face of their
footprint rectangle (`places.table_spots`, STANDOFF back, facing it) whose stand spot the base fits on in the
explored grid, the one nearest where the robot looked from; a door gets a spot DOOR_STANDOFF before it, facing through.
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

from roplay.runtime.navigation.detect import ITEM_WORDS, LANDMARKS, Detection
from roplay.runtime.navigation.places import STANDOFF, PlaceMap, Pose, TableBox, table_spots, tidy, wrap
from roplay.runtime.g2.swallowed import swallowed

LOOK_EVERY_M = 1.5  # m driven between two looks (twin landmark bench: 1.5 / 2.5 / 3.5 compared, results/nav_twin)
LOOK_TURN = math.radians(60)  # rad turned since the last look: a look (a new direction seen)
LOOK_PITCH = -0.1  # head pitch for the looks (social greeting.GAZE_PITCH: the camera 18 deg down, sees a table top
#                    from 1.5 m to ~5 m and a door frame's head at 3 m)
ERODE_PX = 2  # px off a mask's edge before lifting (objects.py does the same)
LIFT_RANGE = 6.0  # m: depth pixels nearer than this are lifted (the head depth's useful range for big things)
LIFT_STRIDE = 2  # px: every 2nd pixel each way (a 640 x 400 look: plenty for a footprint at FOOT_RES)
FLOOR_CUT = 0.04  # m over the floor: lower points are the floor around a thing, not it
FOOT_RES = 0.05  # m per footprint cell (the occupancy grid's)
MIN_POINTS = 30  # lifted points for a sighting (fewer: a sliver, a far edge)
CELL_MIN_PTS = 3  # lifted points a footprint cell needs in one look (landmarks): the depth noise (sigma ~ r^2: 2 cm at
#                   2.3 m, 9 cm at 4.7 m) smears a face's points along the view ray into sparse cells past it, and every
#                   such cell grew the footprint -- room-1 twin 12-17: a 0.45 m deep shelf seen as 0.76 m, a 0.6 m
#                   conveyor 0.75 m, a 0.8 m table 0.9 m, so each arrival stood 5-16 cm short of the pick's 0.46 m. With
#                   3 points a cell: 0.45 / 0.65 / 0.85 m (the rest is the 5 cm cell)
MERGE_GAP = 0.35  # m between a sighting's footprint and an entry's centre to merge (a look sees part of a 2.7 m table)
CELL_KEEP = 0.25  # a footprint cell kept in the estimate when seen in at least this fraction of the entry's hits
MIN_HITS = 2  # looks that saw it before it is suggested
MIN_RATIO = 0.6  # hits / (hits + misses) to be suggested (twin 12-15: true landmarks 0.89-1.0; a sofa the detector
#                  sometimes calls a table 0.5; a cabinet called a counter 0.29)
EXPECT_RANGE = 4.5  # m: a landmark's centre nearer than this, in frame and not hidden, should have been seen
HIDDEN_TOL = 0.4  # m: the depth at its centre's pixel shorter than its distance by more than this (+ half its short
#                   side: its own front face) = hidden behind something else
FRAME_MARGIN_PX = 30  # px inside the image edge for "in frame"
DOOR_STANDOFF = 0.80  # m before a doorway's centre (the base fits square in front of it, its front 0.4 m clear)
TABLE_LIKE = ("ping pong table", "table", "counter", "shelf", "bin", "conveyor belt")
PP_SIZE = (1.525, 2.74)  # ITTF depth x length: a ping pong table's footprint snaps to it (table_eyes.PP_*)


@dataclass
class Sighting:
    label: str
    cells: np.ndarray  # (K, 2) int footprint cells at FOOT_RES (map frame)
    zmax: float
    score: float
    t: float
    look_xy: Tuple[float, float]
    kind: str = "landmark"
    centre: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # map x, y and the median height (items)
    # 12-21 naming (naming.py; measured always, used only with ROPLAY_LOOK_NAMING on): the flat top's level and the
    # fraction of points at it, whether the mask's top was clear of the image's top edge (zmax is its real top), the
    # crop of the colour image the VLM may see and that crop's quality
    top_z: float = 0.0
    flat: float = 0.0
    top_seen: bool = False
    crop: Optional[np.ndarray] = field(default=None, repr=False)
    crop_q: float = 0.0


def lift(view, det: Detection, pose: Pose, t: float = 0.0) -> Optional[Sighting]:
    """A detection's mask -> map-frame footprint cells, with the base at `pose` (map) when the frame was taken."""
    m = det.mask
    er = ERODE_PX if det.kind == "landmark" else 1
    if er:
        m2 = ndimage.binary_erosion(m, iterations=er)
        m = m2 if m2.sum() >= MIN_POINTS // 4 else m
    stride = LIFT_STRIDE if det.kind == "landmark" else 1
    pc = view.points_cam(m, stride, LIFT_RANGE)
    pos, R = view.cam_in_base()
    pb = pc @ R.T + pos
    pb = pb[pb[:, 2] > FLOOR_CUT]
    need = MIN_POINTS if det.kind == "landmark" else 4
    if len(pb) < need:
        return None
    c, s = math.cos(pose[2]), math.sin(pose[2])
    xy = np.c_[pose[0] + c * pb[:, 0] - s * pb[:, 1], pose[1] + s * pb[:, 0] + c * pb[:, 1]]
    cells, n = np.unique(np.floor(xy / FOOT_RES).astype(np.int64), axis=0, return_counts=True)
    if det.kind == "landmark" and int((n >= CELL_MIN_PTS).sum()) >= 3:
        cells = cells[n >= CELL_MIN_PTS]  # depth noise's thin tails out (module doc: the room-1 twin's sizes)
    med = np.median(xy, axis=0)
    from roplay.runtime.navigation.naming import top_level

    lvl, flat = top_level(pb[:, 2]) if det.kind == "landmark" else (0.0, 0.0)
    rows = np.flatnonzero(det.mask.any(axis=1))
    return Sighting(det.label, cells, float(np.quantile(pb[:, 2], 0.98)), det.score, t, (pose[0], pose[1]), det.kind,
                    (float(med[0]), float(med[1]), float(np.median(pb[:, 2]))), lvl, flat,
                    bool(len(rows) and rows[0] > 2))


@dataclass
class Entry:
    """One landmark as the looks built it."""
    eid: int
    label: str
    counts: Dict[Tuple[int, int], int] = field(default_factory=dict)  # footprint cell -> looks that saw it
    hits: int = 0
    misses: int = 0
    zmax: float = 0.0
    score: float = 0.0
    looks_from: List[Tuple[float, float]] = field(default_factory=list)
    first_t: float = 0.0
    last_t: float = 0.0
    tops: List[Tuple[float, float]] = field(default_factory=list)  # (top level, flat fraction) per hit (naming.py)
    top_seen: bool = False  # a look saw its top (zmax is its real height)
    crop: Optional[np.ndarray] = field(default=None, repr=False)  # the best crop of it (naming's second opinion)
    crop_q: float = 0.0

    @property
    def top_z(self) -> float:
        return float(np.median([t for t, _ in self.tops])) if self.tops else 0.0

    @property
    def flat(self) -> float:
        return float(np.median([f for _, f in self.tops])) if self.tops else 0.0

    def cells(self) -> np.ndarray:
        if not self.counts:
            return np.zeros((0, 2), np.int64)
        need = max(1, int(math.ceil(CELL_KEEP * self.hits)))
        keep = [c for c, n in self.counts.items() if n >= need] or list(self.counts)
        return np.array(keep, np.int64)

    def centre(self) -> Tuple[float, float]:
        return tuple(self.rect()[:2])  # type: ignore[return-value]

    def rect(self) -> Tuple[float, float, float, float, float]:
        """(cx, cy, yaw, depth, length) of the footprint's least-area rectangle (depth <= length)."""
        import cv2

        pts = (self.cells().astype(np.float32) + 0.5) * FOOT_RES
        if len(pts) < 3:
            c = pts.mean(0) if len(pts) else np.zeros(2)
            return float(c[0]), float(c[1]), 0.0, FOOT_RES, FOOT_RES
        # (the cells' centres, not their corners: a face lies anywhere in its edge cell, so the centres are off by
        # +-res/2 around it -- the corners put every face res/2 = 2.5 cm out, i.e. each arrival 2.5 cm short)
        (cx, cy), (w, h), ang = cv2.minAreaRect(pts.astype(np.float32))
        w, h = max(w, FOOT_RES), max(h, FOOT_RES)
        yaw = math.radians(ang)
        if w > h:  # depth along yaw = the short side
            w, h, yaw = h, w, yaw + math.pi / 2
        cx, cy, yaw, w, h = float(cx), float(cy), wrap(yaw), float(w), float(h)
        if self.label == "ping pong table":
            cx, cy, w, h = _snap_pp(cx, cy, yaw, w, h, self.looks_from)
        return cx, cy, yaw, w, h

    def near(self, s: Sighting) -> bool:
        if s.label != self.label or not self.counts:
            return False
        keys = set(self.counts)
        if any((int(a), int(b)) in keys for a, b in s.cells):
            return True
        cx, cy = self.centre()
        d = np.hypot((s.cells[:, 0] + 0.5) * FOOT_RES - cx, (s.cells[:, 1] + 0.5) * FOOT_RES - cy).min()
        return bool(d < MERGE_GAP)


def _snap_pp(cx, cy, yaw, w, h, looks_from) -> Tuple[float, float, float, float]:
    """A ping pong table seen in part: its known size (ITTF), grown away from where it was seen from (the unseen
    far side), never shrunk."""
    W, H = PP_SIZE
    if w >= W - 0.1 and h >= H - 0.1:
        return cx, cy, w, h
    if looks_from:
        lx, ly = np.mean(np.asarray(looks_from), axis=0)
    else:
        lx, ly = cx, cy
    c, s = math.cos(yaw), math.sin(yaw)
    du, dv = (cx - lx) * c + (cy - ly) * s, -(cx - lx) * s + (cy - ly) * c  # the table's direction from the looks
    gu, gv = max(0.0, W - w) / 2, max(0.0, H - h) / 2
    u = math.copysign(gu, du)
    v = math.copysign(gv, dv)
    return cx + c * u - s * v, cy + s * u + c * v, max(w, W), max(h, H)


@dataclass
class Suggestion:
    eid: int
    label: str
    x: float
    y: float
    yaw: float
    depth: float
    length: float
    stand: Pose
    hits: int
    misses: int
    zmax: float
    name: str = ""  # naming.py (ROPLAY_LOOK_NAMING): the natural name a person would use ("black wire shelf")
    vlm: Optional[Dict] = None  # naming.py: the VLM's answer for it

    def table(self) -> TableBox:
        return TableBox(self.x, self.y, self.yaw, self.depth, self.length)


class LandmarkMap:
    """Entries built from the looks; `suggestions()` the ones with enough evidence."""

    def __init__(self, words: Sequence[str] = LANDMARKS, naming=None):
        self.words = tuple(words)
        self.entries: List[Entry] = []
        self.looks = 0
        self.lock = threading.Lock()
        self.naming = naming  # naming.Naming (ROPLAY_LOOK_NAMING) or None: the old naming
        self.dropped: List[Dict] = []  # naming: what the last suggestions() left out and why

    def add_look(self, view, sightings: Sequence[Sighting], pose: Pose) -> None:
        with self.lock:
            self.looks += 1
            matched = set()
            for s in sightings:
                if s.kind != "landmark":
                    continue
                e = next((e for e in self.entries if e.near(s)), None)
                if e is None:
                    e = Entry(len(self.entries), s.label, first_t=s.t)
                    self.entries.append(e)
                if e.eid in matched:  # two masks of one thing in one look: one hit
                    for a, b in s.cells:
                        e.counts.setdefault((int(a), int(b)), 1)
                    continue
                matched.add(e.eid)
                for a, b in s.cells:
                    k = (int(a), int(b))
                    e.counts[k] = e.counts.get(k, 0) + 1
                e.hits += 1
                e.zmax = max(e.zmax, s.zmax)
                e.score = max(e.score, s.score)
                e.looks_from.append(s.look_xy)
                e.last_t = s.t
                e.tops.append((s.top_z, s.flat))
                e.top_seen = e.top_seen or s.top_seen
                if s.crop is not None and s.crop_q > e.crop_q:
                    e.crop, e.crop_q = s.crop, s.crop_q
            for e in self.entries:
                if e.eid not in matched and e.label in self.words and _expected(view, e, pose):
                    e.misses += 1

    def suggestions(self, standable: Optional[Callable[[Pose], bool]] = None) -> List[Suggestion]:
        with self.lock:
            out = []
            entries = self.entries
            if self.naming is not None:
                entries = self._named_entries()
            for e in entries:
                if e.hits < MIN_HITS or e.hits / (e.hits + e.misses) < MIN_RATIO:
                    continue
                cx, cy, yaw, dep, ln = e.rect()
                if self.naming is not None and self.naming.geometry:
                    from roplay.runtime.navigation.naming import geometry_ok, seen_range

                    ok, why = geometry_ok(e.label, dep, ln, e.zmax, e.top_z, e.flat, e.top_seen,
                                          seen_range(e, (cx, cy)))
                    if not ok:
                        self.dropped.append({"eid": e.eid, "label": e.label, "x": round(cx, 2), "y": round(cy, 2),
                                             "why": why})
                        continue
                out.append(Suggestion(e.eid, e.label, cx, cy, yaw, dep, ln,
                                      stand_spot(e.label, (cx, cy, yaw, dep, ln), e.looks_from, standable),
                                      e.hits, e.misses, e.zmax))
            return out

    def _named_entries(self) -> List[Entry]:
        """naming (layer 1): entries of different labels on one footprint merged to the better-supported label."""
        from roplay.runtime.navigation.naming import merge_labels

        self.dropped = []
        if not self.naming.vocab:
            return list(self.entries)
        kept = merge_labels([e for e in self.entries if e.hits >= 1])
        ids = {e.eid for e in kept}
        for e in self.entries:
            if e.eid not in ids and e.hits >= MIN_HITS:
                cx, cy = e.centre()
                self.dropped.append({"eid": e.eid, "label": e.label, "x": round(cx, 2), "y": round(cy, 2),
                                     "why": "the same footprint as a better-supported landmark of another label"})
        return kept


def _expected(view, e: Entry, pose: Pose) -> bool:
    """Should this look have seen entry e? Its centre in frame, within EXPECT_RANGE, not behind something nearer."""
    cx, cy = e.centre()
    pos, R = view.cam_in_base()
    c, s = math.cos(pose[2]), math.sin(pose[2])
    dx, dy = cx - pose[0], cy - pose[1]
    pb = np.array([c * dx + s * dy, -s * dx + c * dy, max(0.3, e.zmax / 2)])
    pc = (pb - pos) @ R
    if pc[2] <= 0.2:
        return False
    dist = float(np.linalg.norm(pc))
    if dist > EXPECT_RANGE:
        return False
    fx, fy, ccx, ccy = view.K
    u, v = fx * pc[0] / pc[2] + ccx, fy * pc[1] / pc[2] + ccy
    H, W = view.depth.shape
    if not (FRAME_MARGIN_PX <= u < W - FRAME_MARGIN_PX and FRAME_MARGIN_PX <= v < H - FRAME_MARGIN_PX):
        return False
    d = float(view.depth[int(v), int(u)])
    rect = e.rect()
    near_face = 0.5 * min(rect[3], rect[4])  # its own front is nearer than its centre by about half its short side
    return not (0 < d < pc[2] - HIDDEN_TOL - near_face)


def stand_spot(label: str, rect, looks_from: Sequence[Tuple[float, float]],
               standable: Optional[Callable[[Pose], bool]] = None) -> Pose:
    """Where the base would stand to use this landmark (module doc)."""
    cx, cy, yaw, dep, ln = rect
    ref = np.mean(np.asarray(looks_from), axis=0) if len(looks_from) else np.array([cx, cy])
    if label == "door":  # yaw: the short side is the doorway's depth (through the wall)
        c, s = math.cos(yaw), math.sin(yaw)
        cands = [(cx - c * DOOR_STANDOFF, cy - s * DOOR_STANDOFF, yaw),
                 (cx + c * DOOR_STANDOFF, cy + s * DOOR_STANDOFF, wrap(yaw + math.pi))]
    else:
        spots = table_spots(TableBox(cx, cy, yaw, dep, ln), STANDOFF)
        cands = list(spots.values())
    ok = [p for p in cands if standable is None or standable(p)] or cands
    return min(ok, key=lambda p: math.dist(p[:2], ref))


# --- looks while driving ---------------------------------------------------------------------------------------------------
# nav4: the looks' GPU budget. nav3's looks every 1.5 m took ~43 % of the Thor's GPU (L1 bar 0.25); one setting picks
# when the looks run while driving (`ROPLAY_NAV_LOOKS`): find's own looks (`look_now`) run in every mode.
ON_REQUEST, SPARSE, DENSE = "on_request", "sparse", "dense"
LOOK_MODES = (ON_REQUEST, SPARSE, DENSE)
LOOKS_ENV = "ROPLAY_NAV_LOOKS"
LOOKS_DEFAULT = SPARSE  # twin 12-15 (results/nav_twin/landmarks_modes.json): sparse found 4-6 of 6 (mean 5.25) at GPU
#                        0.22, dense 4-6 (mean 5.0) at 0.45: within 1 landmark (the user's rule)
STOP_M = 0.03  # m moved within STOP_S that still counts as standing (3 x the 1 cm SLAM scatter of a parked base)
STOP_S = 0.5  # s standing before a sparse look is due (the explorer's replans and arrivals stop the base ~1 s+)
THOR_ENCODE_S, THOR_PER_WORD_S = 0.8, 0.1  # s of Thor GPU per look: the image encode, each word (detect.py's doc)
LOOK_GPU_SHARE_MAX = 0.25  # the looks' GPU share at most (runbook L1's bar; nav3 dense measured ~0.43 in the twin)


def look_gpu_s(words: int) -> float:
    """Thor GPU seconds of one look for `words` text prompts."""
    return THOR_ENCODE_S + THOR_PER_WORD_S * words


def sparse_gap_s(words: int) -> float:
    """The least time between two sparse looks: one look's GPU time / LOOK_GPU_SHARE_MAX, so the share stays under it
    whatever the drive does (11 words: 1.9 s -> 7.6 s)."""
    return look_gpu_s(words) / LOOK_GPU_SHARE_MAX


def looks_mode(env=None) -> str:
    import os

    v = (os.environ if env is None else env).get(LOOKS_ENV, "").strip().lower()
    return v if v in LOOK_MODES else LOOKS_DEFAULT


class LookScheduler:
    """When a look is due while driving. `dense` (nav3): every `every_m` driven or `turn` turned since the last look.
    `sparse`: when the base has stood still for STOP_S (a stop, an arrival, a replan) or turned `turn` since the last
    look, at most one per `gap_s` (sparse_gap_s: the GPU share cap). `on_request`: never (only find's / the operator's
    `look_now`)."""

    def __init__(self, every_m: float = LOOK_EVERY_M, turn: float = LOOK_TURN, mode: str = DENSE,
                 gap_s: float = sparse_gap_s(len(LANDMARKS + ITEM_WORDS))):
        if mode not in LOOK_MODES:
            raise ValueError(f"look mode {mode!r}: one of {LOOK_MODES}")
        self.every_m, self.turn, self.mode, self.gap_s = every_m, turn, mode, gap_s
        self.last: Optional[Pose] = None
        self.last_t = -math.inf
        self.path_m = 0.0
        self.prev: Optional[Pose] = None
        self.anchor: Optional[Tuple[float, Pose]] = None  # (t, pose) where the base last started standing

    def due(self, pose: Pose, t: Optional[float] = None) -> bool:
        if self.prev is not None:
            self.path_m += math.dist(self.prev[:2], pose[:2])
        self.prev = pose
        if self.mode == ON_REQUEST:
            return False
        if self.mode == DENSE:
            if self.last is None:
                return True
            return self.path_m >= self.every_m or abs(wrap(pose[2] - self.last[2])) >= self.turn
        t = time.monotonic() if t is None else t
        if self.anchor is None or math.dist(self.anchor[1][:2], pose[:2]) > STOP_M:
            self.anchor = (t, pose)
        if t - self.last_t < self.gap_s:
            return False
        standing = t - self.anchor[0] >= STOP_S and (self.last is None or self.path_m > STOP_M)
        turned = self.last is not None and abs(wrap(pose[2] - self.last[2])) >= self.turn
        return standing or turned

    def took(self, pose: Pose, t: Optional[float] = None) -> None:
        self.last, self.path_m = pose, 0.0
        self.last_t = time.monotonic() if t is None else t


_LOOK_COLOURS = ((230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180),
                 (70, 240, 240), (240, 50, 230))


def save_look(root: Path, i: int, view, dets, pose) -> None:
    """One look for the operator to review (12-21: "u got pics?"): look_NN.jpg (the colour image, each detection's mask
    tinted and labelled) + look_NN.json (pose, labels, scores, mask boxes). Never raises into the look."""
    try:
        import cv2

        rgb = getattr(view, "rgb", None)
        if rgb is None:
            return
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        img = np.ascontiguousarray(np.asarray(rgb)[..., :3][..., ::-1]).copy()  # RGB -> BGR for cv2
        cv2.imwrite(str(root / f"look_{i:02d}_raw.png"), img)  # the raw frame (benchmarks re-run detectors on it)
        dep = getattr(view, "depth", None)
        if dep is not None:  # metres + the head joints + K: FrameView can be rebuilt (FrameView(rgb, depth_m, ...))
            np.savez_compressed(root / f"look_{i:02d}_depth.npz", depth_m=np.asarray(dep, np.float32),
                                K=np.asarray(getattr(view, "K", ()), np.float64))
        meta = []
        for k, d in enumerate(dets):
            m = np.asarray(d.mask, bool)
            if m.shape != img.shape[:2] or not m.any():
                continue
            c = np.array(_LOOK_COLOURS[k % len(_LOOK_COLOURS)][::-1], np.float32)
            img[m] = (0.55 * img[m] + 0.45 * c).astype(np.uint8)
            ys, xs = np.nonzero(m)
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            cv2.rectangle(img, (x0, y0), (x1, y1), tuple(int(v) for v in c), 2)
            cv2.putText(img, f"{d.label} {d.score:.2f}", (x0 + 3, max(18, y0 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2)
            meta.append({"label": d.label, "score": round(float(d.score), 3), "kind": d.kind, "box": [x0, y0, x1, y1]})
        cv2.imwrite(str(root / f"look_{i:02d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        (root / f"look_{i:02d}.json").write_text(json.dumps({"pose": [float(v) for v in pose], "detections": meta,
                                                             "joints": {k: float(v) for k, v in dict(getattr(view, "joints", {}) or {}).items()},
                                                             "base_z": float(getattr(view, "base_z", 0.0) or 0.0)}))
    except Exception as swx:  # noqa: BLE001 -- a picture is for review only
        swallowed("landmarks: save a look for review", swx, logger="roplay.nav")


class LandmarkRig:
    """Schedules looks from a pose feed, runs them on its own thread (one in flight), feeds the landmark map and the
    object memory. `grab(head_yaw, pitch)` -> (view, map pose at the grab) or None (the head looks ahead at LOOK_PITCH
    while driving; find's looks turn it); `detector.detect(view, words)`."""

    def __init__(self, grab: Callable[..., Optional[Tuple[object, Pose]]], detector, memory=None,
                 words: Sequence[str] = LANDMARKS + ITEM_WORDS, every_m: float = LOOK_EVERY_M,
                 clock: Callable[[], float] = time.monotonic, place_of: Optional[Callable] = None,
                 mode: Optional[str] = None, naming="env"):
        from roplay.runtime.navigation import naming as nm

        self.naming = nm.config() if naming == "env" else naming  # 12-21 naming.py (ROPLAY_LOOK_NAMING) or None
        if self.naming is not None:
            words = self.naming.words(words)
        self.grab, self.detector, self.memory, self.words, self.clock = grab, detector, memory, tuple(words), clock
        self.place_of = place_of
        self.lmap = LandmarkMap(tuple(w for w in words if w in LANDMARKS), naming=self.naming)
        self.namer = None  # naming's second opinion (naming.ChatNamer on the robot); look_around asks it at the end
        self.mode = looks_mode() if mode is None else mode
        self.sched = LookScheduler(every_m, mode=self.mode, gap_s=sparse_gap_s(len(self.words)))
        self.busy = threading.Event()
        self.ms: List[float] = []
        self.looks = 0
        self.skipped = 0
        self.errors: List[str] = []
        self._threads: List[threading.Thread] = []
        self.save_dir: Optional[Path] = None  # 12-21: set -> each look's colour image + its detections saved there

    def attach(self, explorer, driver=None) -> None:
        explorer.builder.on_pose.append(self.on_pose)
        self.explorer = explorer

    def on_pose(self, pose: Pose) -> None:
        t = self.clock()
        if not self.sched.due(pose, t):
            return
        if self.busy.is_set():
            self.skipped += 1
            return
        self.sched.took(pose, t)
        self.busy.set()
        th = threading.Thread(target=self._look, name="nav-look", daemon=True)
        self._threads.append(th)
        th.start()

    def look_now(self, head_yaw: float = 0.0, pitch: float = LOOK_PITCH) -> List[Sighting]:
        """One look on the caller's thread (find's looks while standing): the sightings, also merged and remembered."""
        return self._look(sync=True, head=(head_yaw, pitch))

    def _look(self, sync: bool = False, head: Tuple[float, float] = (0.0, LOOK_PITCH)) -> List[Sighting]:
        t0 = time.perf_counter()
        sights: List[Sighting] = []
        try:
            got = self.grab(*head)
            if got is None:
                return sights
            view, pose = got
            t = self.clock()
            dets = self.detector.detect(view, self.words)
            if self.save_dir is not None:
                save_look(self.save_dir, self.looks, view, dets, pose)
            if self.naming is not None:
                return self._named_look(view, pose, t, dets)
            sights = [s for s in (lift(view, d, pose, t) for d in dets) if s is not None]
            self.lmap.add_look(view, sights, pose)
            if self.memory is not None:
                self.memory.add_look(sights, view, pose, t, self.place_of)
            self.looks += 1
        except Exception as e:  # noqa: BLE001 -- a failed look is a lost look, never a stopped drive
            self.errors.append(f"{type(e).__name__}: {e}")
        finally:
            self.ms.append((time.perf_counter() - t0) * 1e3)
            if not sync:
                self.busy.clear()
        return sights

    def _named_look(self, view, pose, t, dets) -> List[Sighting]:
        """The look with naming on (naming.py): the words compete for each region, the distractors' regions are
        dropped, each landmark sighting carries its crop for the second opinion."""
        from roplay.runtime.navigation.naming import compete, crop_of

        if self.naming.vocab:
            dets = compete(dets, LANDMARKS, self.naming.distractors)
        sights = []
        rgb = getattr(view, "rgb", None) if self.naming.vlm else None
        for d in dets:
            s = lift(view, d, pose, t)
            if s is None:
                continue
            if rgb is not None and d.kind == "landmark":
                s.crop, s.crop_q = crop_of(rgb, d.mask)
                s.crop_q *= float(d.score)
            sights.append(s)
        self.lmap.add_look(view, sights, pose)
        if self.memory is not None:
            self.memory.add_look(sights, view, pose, t, self.place_of)
        self.looks += 1
        return sights

    def wait_idle(self, timeout: float = 5.0) -> None:
        for th in list(self._threads):
            th.join(timeout)


# --- the suggestions the operator sees ---------------------------------------------------------------------------------------
SUGGESTED, ACCEPTED, REJECTED = "suggested", "accepted", "rejected"


def facing_box(o: Dict) -> TableBox:
    """A stored suggestion's footprint as a TableBox whose near face is the side its stand spot faces (the side the
    base can stand at: `stand_spot`), so the place's own name ('the shelf') is that spot, not one against a wall."""
    face = float(o["stand"][2])
    turn = wrap(face - float(o["yaw"]))
    across = abs(abs(turn) - math.pi / 2) < math.pi / 4  # the stand faces a long side: depth and length swap
    dep, ln = (o["length"], o["depth"]) if across else (o["depth"], o["length"])
    return TableBox(float(o["x"]), float(o["y"]), face, float(dep), float(ln))


class LandmarkStore:
    """Suggested places per map (`<root>/<map_id>/landmarks.json`): their status (suggested / accepted / rejected),
    the name the operator gave. Accepting one makes places (`PlaceMap.add_table` for table-like ones, so the dock can
    re-anchor; `teach` for a door); a rejected one is never offered again where it was."""

    SAME_M = 0.6  # m: a new suggestion this close to a stored one of its label is that one (updated, status kept)

    def __init__(self, map_id: str, root: Optional[Path | str] = None):
        self.map_id = str(map_id)
        self.path = Path(root) / self.map_id / "landmarks.json" if root is not None else None
        self.items: List[Dict] = []
        if self.path is not None and self.path.exists():
            self.items = json.loads(self.path.read_text()).get("landmarks", [])

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"map_id": self.map_id, "landmarks": self.items}, indent=1))
        tmp.replace(self.path)

    def update(self, sugg: Sequence[Suggestion]) -> List[Dict]:
        """Merge the newest suggestions in (status and names kept); the list as stored."""
        for s in sugg:
            d = {"label": s.label, "x": round(s.x, 3), "y": round(s.y, 3), "yaw": round(s.yaw, 4),
                 "depth": round(s.depth, 3), "length": round(s.length, 3),
                 "stand": [round(v, 3) for v in s.stand], "hits": s.hits, "misses": s.misses, "t": time.time()}
            old = next((o for o in self.items if o["label"] == s.label
                        and math.dist((o["x"], o["y"]), (s.x, s.y)) < max(self.SAME_M, 0.5 * s.length)), None)
            if old is None:
                n = sum(1 for o in self.items if o["label"] == s.label)
                d.update(id=f"lm{len(self.items) + 1}", status=SUGGESTED, name=s.label if not n else f"{s.label} {n + 1}")
                if getattr(s, "name", ""):  # naming.py: the natural name ("black wire shelf"), numbered if taken
                    k = sum(1 for o in self.items if o["name"] == s.name or o["name"].startswith(s.name + " "))
                    d["name"] = s.name if not k else f"{s.name} {k + 1}"
                    d["vlm"] = s.vlm
                self.items.append(d)
            elif old["status"] == SUGGESTED:
                old.update(d)
        self.save()
        return self.items

    def get(self, lid: str) -> Optional[Dict]:
        return next((o for o in self.items if o["id"] == lid), None)

    def accept(self, lid: str, places: PlaceMap, name: Optional[str] = None) -> Optional[Dict]:
        o = self.get(lid)
        if o is None or o["status"] == REJECTED:
            return None
        o["name"] = tidy(name or o["name"]) or o["name"]
        if o["label"] in TABLE_LIKE:
            places.add_table(o["name"], facing_box(o))
        else:
            places.teach(o["name"], tuple(o["stand"]), kind="landmark")
        o["status"] = ACCEPTED
        self.save()
        return o

    def rename(self, lid: str, name: str) -> Optional[Dict]:
        o = self.get(lid)
        if o is None or not tidy(name):
            return None
        o["name"] = tidy(name)
        self.save()
        return o

    def reject(self, lid: str) -> Optional[Dict]:
        o = self.get(lid)
        if o is None:
            return None
        o["status"] = REJECTED
        self.save()
        return o

    def to_list(self) -> List[Dict]:
        return [dict(o) for o in self.items]


LANDMARK_OPS = ("accept", "rename", "reject")


def landmark_cmd(root: Optional[Path | str], places: PlaceMap, op: str, lid: str,
                 name: Optional[str] = None) -> Tuple[str, str]:
    """The operator's answer to a suggestion (the console's Places page): accept (it becomes places), rename, reject.
    (status, words) as the nav lane acks commands. `root`: the folder the map's places.json is in (its parent's
    parent: <root>/<map_id>/), where landmarks.json is kept beside it."""
    if root is None:
        return "refused", "this session keeps no map folder: suggestions can't be answered"
    if op not in LANDMARK_OPS:
        return "refused", f"unknown landmark answer {op!r}"
    st = LandmarkStore(places.map_id, root)
    o = st.get(str(lid))
    if o is None:
        return "refused", f"no suggestion {lid!r} on map {places.map_id}"
    if op == "accept":
        if o["status"] == REJECTED:
            return "refused", f"the {o['name']} was rejected: it isn't offered as a place"
        if name and places.resolve(name) is not None and tidy(name) != o["name"]:
            return "refused", f"there is already a place called {tidy(name)!r}"
        got = st.accept(str(lid), places, name)
        return "done", f"the {got['name']} is a place now"
    if op == "rename":
        got = st.rename(str(lid), name or "")
        return ("done", f"renamed it the {got['name']}") if got else ("refused", "a name is needed")
    st.reject(str(lid))
    return "done", f"rejected the {o['name']} (not offered again there)"


def semantic_layer(root: Optional[Path | str], map_id: str, now: Optional[float] = None) -> Dict[str, List[Dict]]:
    """What the console draws on the map for this map: the landmark suggestions (with their status) and the
    object memory's last-seen items (confidence as of `now`, wall time)."""
    from roplay.runtime.navigation.object_memory import ObjectMemory

    if root is None:
        return {"landmarks": [], "items": []}
    now = time.time() if now is None else now
    return {"landmarks": LandmarkStore(map_id, root).to_list(), "items": ObjectMemory(map_id, root).layer(now)}


def grade(sugg: Sequence[Suggestion], truth, within: float = 0.20) -> Dict:
    """Suggestions vs the twin's truth landmarks: found (same label, centre within `within`), false (no truth of its
    label within 2 x within... of it), the centre errors."""
    found, errs, false = [], {}, []
    used = set()
    for t in truth:
        best = min((s for s in sugg if s.label == t.label and s.eid not in used),
                   key=lambda s: math.dist((s.x, s.y), (t.x, t.y)), default=None)
        if best is not None:
            e = math.dist((best.x, best.y), (t.x, t.y))
            errs[t.label] = round(e, 3)
            if e <= within:
                found.append(t.label)
                used.add(best.eid)
    for s in sugg:
        if s.eid in used:
            continue
        near_truth = any(t.label == s.label and math.dist((s.x, s.y), (t.x, t.y)) <= max(within, 0.5 * t.length)
                         for t in truth)
        if not near_truth:
            false.append({"label": s.label, "x": round(s.x, 2), "y": round(s.y, 2), "hits": s.hits, "misses": s.misses})
    return {"found": found, "n_found": len(found), "n_truth": len(truth), "false": false, "n_false": len(false),
            "centre_err_m": errs}


__all__ = ["Entry", "LandmarkMap", "LandmarkRig", "LandmarkStore", "landmark_cmd", "semantic_layer", "LookScheduler", "Sighting", "Suggestion", "grade",
           "lift", "stand_spot"]
