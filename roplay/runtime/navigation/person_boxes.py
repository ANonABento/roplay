"""Follow-me's people from a learned detector (perception/person_det) + the head depth, fused with the depth rule
(table_eyes.people_seen). Behind ROPLAY_FOLLOW_DETECTOR=1 (default off: the depth rule alone, as before).

- **Lifting** (`lift_boxes`): a person box on the colour image -> their floor middle on the map. The head depth is
  registered to the colour camera (perception/camera: depth pixel = colour pixel), so the box's own depth points are
  the person's: the box's middle columns (BOX_SHRINK off each side: background shows past the arms and between the
  legs), BODY_LOW .. BODY_HIGH over the floor, then the nearest body-depth slab (BODY_SLAB round the ranges' lower
  quantile: the person, not the wall the box also covers) -> table_eyes._middle (the torso's median, pushed back by
  half a body). Too few depth points (out of the depth's reach, glare): no floor point -- the box is still counted
  as seen (`DetPeople.unplaced`) but gives the tracker nothing.
- **Fusion** (`fuse`, FUSE_ENV): which floor points the tracker gets.
    "det"  -- the detector's people alone (a coat rack / shelf post / tall box is no longer a person);
    "and"  -- depth-rule clumps confirmed by a detection within FUSE_MATCH (both must agree);
    "or"   -- both, a depth clump within FUSE_MATCH of a detection counted once (recall first);
    "veto" -- the detector's people, plus the depth rule's clumps the view cuts off at its top (people_seen's "cut":
              legs up to the image's edge, judged by the LiDAR -- a body the detector may not recognise from its legs);
              a whole clump in view that no detection confirms is dropped (the coat rack). Default (DEFAULT_FUSE):
              on the 12-22 eval the depth rule found none of the 54 placed people (seated, behind desks) and the
              detector 94-96 %; "or" would keep every depth-rule false person, "and" lost all of them.
- **Fallback** (`DetectorGuard`): the detector unavailable, failing, or slower than SLOW_MS for SLOW_N frames in a row
  -> the depth rule alone, logged once; it is tried again every RETRY_S.
"""

from __future__ import annotations

import logging
import math
import os
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger(__name__)

BOX_SHRINK = 0.25  # of the box's width off each side for its depth points (arms out / the gap between the legs)
BOX_TOP_SKIP = 0.05  # of its height off the top (hair against the far wall)
MIN_BOX_PTS = 12  # head depth points (stride 2) to place a box: a person at 4 m shows ~150
BODY_SLAB = 0.40  # m of range behind the body's front kept (a person is ~0.25-0.4 m deep side-on with the arms)
FRONT_Q = 0.2  # quantile of the box points' ranges taken as the body's front (the floor / wall behind are farther)
FUSE_ENV = "ROPLAY_FOLLOW_FUSE"
FUSE_MODES = ("det", "and", "or", "veto")
DEFAULT_FUSE = "veto"
FUSE_MATCH = 0.6  # m between a detection's floor point and a depth clump's to call them one person
SLOW_MS = 60.0  # ms: a detector call slower than this (the 10 Hz frame budget less the rest of the tick) counts slow
SLOW_N = 5  # slow calls in a row -> fall back to the depth rule
RETRY_S = 30.0  # s before a fallen-back detector is tried again


@dataclass
class DetPeople:
    xy: List[Tuple[float, float]] = field(default_factory=list)  # map frame floor middles, one per placed box
    boxes: list = field(default_factory=list)  # the PersonBox each came from (same order)
    unplaced: list = field(default_factory=list)  # boxes with too little depth to place


def lift_boxes(boxes: Sequence, pts: np.ndarray, uv: np.ndarray, robot_pose=(0.0, 0.0, 0.0),
               camera_xy: Tuple[float, float] = (0.0, 0.0)) -> DetPeople:
    """Person boxes (colour pixels) -> floor middles (map frame), from the floor-frame head points `pts` and their
    pixels `uv` (table_eyes.head_points). See the module doc."""
    from roplay.runtime.navigation.table_eyes import BODY_HIGH, BODY_LOW, _middle

    x, y, th = robot_pose
    c, s = math.cos(th), math.sin(th)
    cam = np.array([x + c * camera_xy[0] - s * camera_xy[1], y + s * camera_xy[0] + c * camera_xy[1]])
    pts, uv = np.asarray(pts, float), np.asarray(uv, float)
    ok = (pts[:, 2] > BODY_LOW) & (pts[:, 2] < BODY_HIGH) if len(pts) else np.zeros(0, bool)
    P, U = pts[ok], uv[ok]
    out = DetPeople()
    for b in boxes:
        dw = (b.x1 - b.x0) * BOX_SHRINK
        inb = (U[:, 0] >= b.x0 + dw) & (U[:, 0] <= b.x1 - dw) & (U[:, 1] >= b.y0 + BOX_TOP_SKIP * (b.y1 - b.y0)) & \
              (U[:, 1] <= b.y1)
        q = P[inb]
        if len(q) < MIN_BOX_PTS:
            out.unplaced.append(b)
            continue
        r = np.hypot(q[:, 0] - camera_xy[0], q[:, 1] - camera_xy[1])
        front = float(np.quantile(r, FRONT_Q))
        q = q[(r >= front - 0.1) & (r <= front + BODY_SLAB)]
        if len(q) < MIN_BOX_PTS:
            out.unplaced.append(b)
            continue
        W = np.c_[x + c * q[:, 0] - s * q[:, 1], y + s * q[:, 0] + c * q[:, 1], q[:, 2]]
        out.xy.append(_middle(W, cam))
        out.boxes.append(b)
    return out


def fuse_mode(env=None) -> str:
    m = (os.environ if env is None else env).get(FUSE_ENV, DEFAULT_FUSE)
    return m if m in FUSE_MODES else DEFAULT_FUSE


def fuse(det_xy: Sequence[Tuple[float, float]], depth_xy: Sequence[Tuple[float, float]], mode: str = DEFAULT_FUSE,
         origin: Tuple[float, float] = (0.0, 0.0), depth_kinds: Optional[Sequence[str]] = None
         ) -> List[Tuple[float, float]]:
    """The tracker's people (module doc), nearest `origin` first."""
    return [p for p, _ in fuse_idx(det_xy, depth_xy, mode, origin, depth_kinds)]


def fuse_idx(det_xy: Sequence[Tuple[float, float]], depth_xy: Sequence[Tuple[float, float]], mode: str = DEFAULT_FUSE,
             origin: Tuple[float, float] = (0.0, 0.0), depth_kinds: Optional[Sequence[str]] = None
             ) -> List[Tuple[Tuple[float, float], Optional[int]]]:
    """`fuse` with, for each point, the index of the detection it came from or was matched to (None: the depth rule's
    alone) -- the detection's embedding goes with it. A matched pair keeps the depth rule's point (its push-back is
    the one the tracker's gates were tuned on). `depth_kinds`: people_seen's "whole" / "cut" per depth point."""
    det_xy, depth_xy = list(det_xy), list(depth_xy)
    kinds = list(depth_kinds) if depth_kinds is not None else ["whole"] * len(depth_xy)
    if mode == "det":
        out = [(d, k) for k, d in enumerate(det_xy)]
    else:
        used, out = set(), []
        for p, kind in zip(depth_xy, kinds):
            j = min((k for k in range(len(det_xy)) if k not in used), key=lambda k: math.dist(p, det_xy[k]),
                    default=None)
            if j is not None and math.dist(p, det_xy[j]) <= FUSE_MATCH:
                used.add(j)
                out.append((p, j))
            elif mode == "or" or (mode == "veto" and kind == "cut"):
                out.append((p, None))
        if mode != "and":
            out += [(d, k) for k, d in enumerate(det_xy) if k not in used]
    return sorted(out, key=lambda q: math.dist(q[0], origin))


class DetectorGuard:
    """Runs the detector while it keeps up; falls back to None (the depth rule) when it fails or is slow (module
    doc). `run(rgb)` -> boxes, or None when the caller must use the depth rule this frame."""

    def __init__(self, det, clock: Callable[[], float] = time.monotonic):
        self.det, self.clock = det, clock
        self.slow = 0
        self.off_until = -math.inf
        self.fallbacks = 0

    def run(self, rgb) -> Optional[list]:
        if self.det is None or self.clock() < self.off_until:
            return None
        try:
            boxes = self.det.detect(rgb)
        except (RuntimeError, ValueError, OSError) as e:
            self._off(f"failed: {e}")
            return None
        self.slow = self.slow + 1 if getattr(self.det, "ms", 0.0) > SLOW_MS else 0
        if self.slow >= SLOW_N:
            self._off(f"{SLOW_N} calls over {SLOW_MS:.0f} ms (last {self.det.ms:.0f} ms)")
        return boxes

    def _off(self, why: str) -> None:
        self.fallbacks += 1
        self.slow = 0
        self.off_until = self.clock() + RETRY_S
        log.warning("person detector %s: depth rule for %.0f s", why, RETRY_S)


class PersonVision:
    """The detector path for one head frame (real_nav_person.detect_people): boxes -> floor points, fused with the
    depth rule's, each with its re-id embedding (None for depth-rule-only points). `people(...)` -> (xy list, embs)
    or None when the detector is off for this frame (the caller keeps the depth rule's people)."""

    def __init__(self, det, embedder=None, clock: Callable[[], float] = time.monotonic, env=None):
        self.guard = DetectorGuard(det, clock)
        self.embedder = embedder
        self.mode = fuse_mode(env)
        self.last: Optional[DetPeople] = None

    def people(self, rgb, pts, uv, pose, camera_xy, depth_xy, depth_kinds=None):
        if rgb is None:
            return None
        boxes = self.guard.run(rgb)
        if boxes is None:
            return None
        lifted = self.last = lift_boxes(boxes, pts, uv, pose, camera_xy)
        embs = None
        if self.embedder is not None and lifted.boxes:
            try:
                embs = self.embedder.embed(rgb, lifted.boxes)
            except (RuntimeError, ValueError, OSError) as e:  # re-id is optional: the motion gate alone this frame
                log.warning("person re-id failed: %s", e)
        fused = fuse_idx(lifted.xy, depth_xy, self.mode, pose[:2], depth_kinds)
        return [p for p, _ in fused], [None if k is None or embs is None else embs[k] for _, k in fused]


def make_person_vision(env=None) -> Optional[PersonVision]:
    """PersonVision when ROPLAY_FOLLOW_DETECTOR=1 and the model loads, else None (the depth rule alone, as before)."""
    from roplay.perception.person_det import make_embedder, make_person_detector

    det = make_person_detector(env)
    if det is None:
        return None
    return PersonVision(det, make_embedder(env), env=env)
