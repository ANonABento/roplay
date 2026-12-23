"""Follow-me's eyes: one person tracked on the head camera, the range confirmed by the LiDARs' leg points
(docs/research/navigation_plan_1212.md §5, milestone N6). Pure and stepped like `follow.FollowController`, which
it feeds: each head frame (10 Hz) gives the people the head camera sees (`table_eyes.people_seen`, map frame),
each LiDAR sweep the torso clumps (`lidar_people`); `update` keeps the enrolled person and returns
where they are, and the head yaw that keeps them centred.

- **One person.** Enrolled on the one who asked (nearest to `start`'s point). A detection is theirs only if it lies
  within the gate of the track's prediction; the gate grows with how long they were unseen, at a walking person's
  top speed (GATE0 + WALK_MAX * unseen s, capped by the vendor tracker's TRACK_GATE): a person crossing in front
  while ours is hidden for a moment is not taken for ours. Unseen past COAST_S the track holds its last spot instead of
  running on at its last speed. (Appearance re-id -- OSNet x0.25, plan §5 -- is the
  later fix for two people who swap places within the gate; not here.)
- **Range from the LiDARs.** The head camera sees a person's front from above (pushed back to their middle,
  table_eyes.BODY_HALF_DEPTH); the chassis LiDARs (Mid-360, -7..52 deg up, pitched ~9 deg down: they reach a standing
  person's torso from ~0.5 m out) read the torso band at ~2 cm range noise. A torso clump within LIDAR_MATCH of the
  head's detection replaces its position (pushed back the same way); none: the head's alone. The torso, not the
  legs: mid-stride the near leg hides the far one (twin: legs read 6 cm short on average, 17 cm at p95, walking).
- **The head** turns toward the track (yaw clamped to the vendor's limit); the base never moves here (N6: base still).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

from roplay.runtime.navigation.base_limits import TRACK_GATE
from roplay.runtime.navigation.follow import COAST_S, GATE0, HEAD_YAW_MAX, WALK_MAX, PersonTrack  # noqa: F401
from roplay.runtime.navigation.places import Pose, wrap

# COAST_S, GATE0, WALK_MAX: follow.py's (one set for both tracks since nav4; re-exported here)
TORSO_BAND = (0.80, 1.40)  # m over the floor: hips to chest (twin_walker FRAC hip 0.53 .. shoulder 0.82 x 1.75 m)
LIDAR_CELL = 0.05  # m, floor grid for torso clumps
LIDAR_MIN_PTS = 6  # points in a torso clump (a Mid-360 sweep puts ~30-100 on a torso at 2 m in the twin)
LIDAR_MAX_WIDE = 0.8  # m: a torso with its arms is ~0.5 m across (shoulder width 0.26 x 1.75 x 2 + the arms)
LIDAR_MIN_WIDE = 0.06  # m: thinner is a pole
LIDAR_MATCH = 0.45  # m: a torso clump this close to the head's detection is the same person
LIDAR_RANGE = 5.0  # m: the vendor lidar person detector's +-5 m (vendor_assets_thor_1212 §9; twin_drive.SEE_RANGE)
ROBOT_KEEP_OUT = 0.45  # m around base_link: the robot itself (table_eyes.ROBOT_KEEP_OUT)
# A torso clump's column, for its top (lidar_top; nav-follow2 12-17 run c: the head never saw a person standing 2 m out
# behind a 0.5 m box -- their legs hidden, its cut-off rule needs a body down near the floor -- and LIDAR_ALONE_S ran
# out with their clump on the track the whole time; that clump's LiDAR top read 1.2-1.6 m every sweep)
COLUMN_LOW = 0.30  # m over the floor (table_eyes.BODY_LOW)
COLUMN_CEIL = 2.50  # m: higher returns are the ceiling (robot 1's room: 3.0-3.2 m over the person), dropped. A room
#                     lower than this reads every clump as "taller than anyone" (inf): the time limit alone, as before
COLUMN_GROW = 0.10  # m round the torso clump's footprint (the head and shoulders over it; arms)
COLUMN_K = 3  # the 3rd-highest return (one stray point doesn't make a top: table_eyes.CUT_LIDAR_K)
LIDAR_ALONE_S = 6.0  # s after the head last saw them that a LiDAR torso clump alone (in the gate) still counts as them;
#                      0 = off. The one setting for follow (real_nav.TrackerSource) and nav_gaze's floor looks (to the
#                      floor and back ~1.5 s). 6 s (nav-follow2): 12-17 robot 1 replay -- at the drive pitch the head
#                      missed a standing person for up to 4.3 s at 1.2-2 m while the torso clump stayed on them;
#                      replayed, searching 31.7 % -> 0 %, the head's re-sightings within 0.24 m of the LiDAR track


def lidar_people(points_base: np.ndarray, base_z: float, robot_pose: Pose) -> List[Tuple]:
    """Torso clumps (map x, y, points, top: each pushed back to the person's middle) among base-frame LiDAR points
    (`perception.lidar.scan_to_base`). `top`: the LiDAR's top of the clump's column (`lidar_top`; nan: can't say).
    A torso clump too wide to be one person (someone pressed against a counter / conveyor / rail: they merge) is looked
    at again in the chest band alone (UPPER_BAND, over a counter's top): its person-sized pieces come back as KEEP-only
    clumps, (x, y, n, nan, True) -- the tracker uses them only to keep a track it has (`keep_only`)."""
    from roplay.runtime.navigation.table_eyes import body_middle

    p = np.asarray(points_base, float)
    h = p[:, 2] + base_z
    r = np.hypot(p[:, 0], p[:, 1])
    keep = (h > TORSO_BAND[0]) & (h < TORSO_BAND[1]) & (r > ROBOT_KEEP_OUT) & (r < LIDAR_RANGE)
    q = p[keep, :2]
    if len(q) < LIDAR_MIN_PTS:
        return []
    col = p[(h > COLUMN_LOW) & (h < COLUMN_CEIL) & (r > ROBOT_KEEP_OUT) & (r < LIDAR_RANGE)]
    lo = q.min(0)
    ij = np.floor((q - lo) / LIDAR_CELL).astype(int)
    g = np.zeros(ij.max(0) + 1, np.int32)
    np.add.at(g, tuple(ij.T), 1)
    lab, k = ndimage.label(ndimage.binary_dilation(g > 0, iterations=1), structure=np.ones((3, 3)))
    pl = lab[tuple(ij.T)]
    x, y, th = robot_pose
    c, s = math.cos(th), math.sin(th)
    out = []
    for i in range(1, k + 1):
        m = q[pl == i]
        wide = float(np.max(np.ptp(m, axis=0))) if len(m) else 0.0
        if wide > LIDAR_MAX_WIDE and len(m) >= LIDAR_MIN_PTS and keep_on():
            out += _upper_pieces(p, h, r, m, base_z, (x, y, c, s))
            continue
        if len(m) < LIDAR_MIN_PTS or wide > LIDAR_MAX_WIDE or wide < LIDAR_MIN_WIDE:
            continue
        mx, my = body_middle(m, (0.0, 0.0))  # (pushed away from base_link: the LiDARs sit within ~0.3 m of it)
        top = lidar_top(col, m, base_z)
        out.append((x + c * mx - s * my, y + s * mx + c * my, len(m), top))
    return out


# nav-overnight 12-18: a person pressed against a conveyor / counter behind the robot -- their torso clump merged with it
# (too wide), the head can't see behind: the track went to searching. Above a counter's top only the person remains.
UPPER_BAND = (1.05, 1.50)  # m over the floor: chest to shoulders (a counter / conveyor / table top is under ~1.0 m)
UPPER_WIDE = (0.12, 0.60)  # m: a chest piece's width (a post or rail end is thinner; a shelf wider)
KEEP_M = 0.35  # m: a KEEP-only piece this near the track's prediction keeps it (never starts or confirms one)
KEEP_ENV = "ROPLAY_TRACK_KEEP"  # "1": KEEP-only pieces on (default off: the 12-17 gaze run's track left the person on
#                                 a rail with an earlier version -- the scorecard's track_off_logged; see nav_scorecard.md)


def keep_on(env=None) -> bool:
    import os

    return (os.environ if env is None else env).get(KEEP_ENV, "") == "1"


def keep_only(clump) -> bool:
    """A KEEP-only piece (lidar_people's chest piece of a merged clump)?"""
    return len(clump) > 4 and bool(clump[4])


def _upper_pieces(p: np.ndarray, h: np.ndarray, r: np.ndarray, m: np.ndarray, base_z: float, rt) -> List[Tuple]:
    """The person-sized pieces of the chest band over a merged torso clump's footprint (map frame), KEEP-only."""
    from roplay.runtime.navigation.table_eyes import body_middle

    x, y, c, s = rt
    lo, hi = m.min(0) - 0.1, m.max(0) + 0.1
    sel = (h > UPPER_BAND[0]) & (h < UPPER_BAND[1]) & (r > ROBOT_KEEP_OUT) & (r < LIDAR_RANGE) & \
        (p[:, 0] > lo[0]) & (p[:, 0] < hi[0]) & (p[:, 1] > lo[1]) & (p[:, 1] < hi[1])
    u = p[sel, :2]
    if len(u) < LIDAR_MIN_PTS:
        return []
    o = u.min(0)
    ij = np.floor((u - o) / LIDAR_CELL).astype(int)
    g = np.zeros(ij.max(0) + 1, np.int32)
    np.add.at(g, tuple(ij.T), 1)
    lab, k = ndimage.label(g > 0, structure=np.ones((3, 3)))
    pl = lab[tuple(ij.T)]
    out = []
    for i in range(1, k + 1):
        q = u[pl == i]
        wide = float(np.max(np.ptp(q, axis=0))) if len(q) else 0.0
        if len(q) < LIDAR_MIN_PTS or not (UPPER_WIDE[0] <= wide <= UPPER_WIDE[1]):
            continue
        mx, my = body_middle(q, (0.0, 0.0))
        mm = np.c_[x + c * m[:, 0] - s * m[:, 1], y + s * m[:, 0] + c * m[:, 1]]  # the merged clump, map frame
        out.append((x + c * mx - s * my, y + s * mx + c * my, len(q), math.nan, True,
                    tuple(float(v) for v in np.r_[mm.min(0), mm.max(0)])))
    return out


def lidar_top(col: np.ndarray, torso_xy: np.ndarray, base_z: float) -> float:
    """The LiDAR's top of a torso clump: the COLUMN_K-th highest of the column points (base frame, COLUMN_LOW ..
    COLUMN_CEIL over the floor) over the clump's footprint grown by COLUMN_GROW; inf if COLUMN_K of them stand over
    table_eyes.BODY_HIGH (a shelf, a door frame: taller than anyone); nan with fewer than COLUMN_K."""
    from roplay.runtime.navigation.table_eyes import BODY_HIGH

    lo, hi = torso_xy.min(0) - COLUMN_GROW, torso_xy.max(0) + COLUMN_GROW
    z = col[(col[:, 0] > lo[0]) & (col[:, 0] < hi[0]) & (col[:, 1] > lo[1]) & (col[:, 1] < hi[1]), 2] + base_z
    if np.count_nonzero(z > BODY_HIGH) >= COLUMN_K:
        return math.inf
    if len(z) < COLUMN_K:
        return math.nan
    return float(np.partition(z, len(z) - COLUMN_K)[len(z) - COLUMN_K])


def lidar_person(clump) -> bool:
    """A torso clump whose LiDAR column is a standing person's: top between table_eyes.PERSON_MIN_TOP and BODY_HIGH
    (people_seen's own person rule, on the LiDAR alone)."""
    from roplay.runtime.navigation.table_eyes import BODY_HIGH, PERSON_MIN_TOP

    top = clump[3] if len(clump) > 3 else math.nan
    return math.isfinite(top) and PERSON_MIN_TOP <= top <= BODY_HIGH


@dataclass
class TrackOut:
    xy: Optional[Tuple[float, float]]  # map frame, the track's estimate now (None: never enrolled)
    seen: bool  # this frame had a detection of our person
    source: str  # "head+lidar" / "head" / "predicted"
    head_yaw: float  # rad, relative to the base: where the head should point
    unseen_s: float


class PersonTracker:
    def __init__(self, use_lidar: bool = True, lidar_alone_s: float = 0.0):
        self.track: Optional[PersonTrack] = None
        self.use_lidar = use_lidar
        self.lidar_alone_s = lidar_alone_s  # nav_gaze sets LIDAR_ALONE_S (off by default: today's tracker)
        self.head_seen = -math.inf  # the last time they were confirmed a person: the head saw them, or lidar_person
        self.log: List[Tuple[float, str]] = []
        self.last_det: Optional[Tuple[float, float]] = None  # the detection folded in last (before the filter)
        self._anchor: Optional[Tuple[float, float]] = None  # where the track was last really seen (KEEP pieces' anchor)
        self.reid = None  # person_reid.ReidGate when detections carry embeddings (ROPLAY_FOLLOW_DETECTOR=1); None: as before

    def start(self, t: float, people: Sequence[Tuple[float, float]], near: Tuple[float, float],
              embs: Optional[Sequence] = None) -> bool:
        """Enrol the person nearest `near` (the one who asked) among those seen. False: nobody seen. `embs`: each
        person's appearance embedding or None (person_reid; only with `self.reid` set)."""
        if not people:
            return False
        k = min(range(len(people)), key=lambda i: math.dist(people[i], near))
        self.track = PersonTrack(t, people[k])
        if self.reid is not None:
            self.reid.enrol(embs[k] if embs is not None and k < len(embs) else None)
        self.head_seen = t
        self._anchor = (self.track.x, self.track.y)
        return True

    def gate(self, t: float) -> float:
        unseen = t - self.track.last_seen if self.track else 0.0
        return min(TRACK_GATE, GATE0 + WALK_MAX * max(0.0, unseen))

    def update(self, t: float, pose: Pose, people: Sequence[Tuple[float, float]],
               lidar: Sequence[Tuple[float, float, int]] = (), embs: Optional[Sequence] = None) -> TrackOut:
        tr = self.track
        if tr is None:
            return TrackOut(None, False, "none", 0.0, math.inf)
        if t - tr.last_seen > COAST_S and (tr.vx or tr.vy):  # hidden too long to trust the speed: hold the spot
            tr.x, tr.y = tr.predict(tr.last_seen + COAST_S)
            tr.t, tr.vx, tr.vy = tr.last_seen + COAST_S, 0.0, 0.0
        if t <= tr.t:  # the frame it was enrolled on (or an older one): nothing new to fold in
            yaw = wrap(math.atan2(tr.y - pose[1], tr.x - pose[0]) - pose[2])
            return TrackOut((tr.x, tr.y), True, "enrolled", max(-HEAD_YAW_MAX, min(HEAD_YAW_MAX, yaw)), 0.0)
        px, py = tr.predict(t)
        g = self.gate(t)
        keep = [q for q in lidar if keep_only(q)]
        lidar = [q for q in lidar if not keep_only(q)]
        cand = [p for p in people if math.dist(p, (px, py)) <= g]
        det, src = None, "predicted"
        body = None
        if cand and self.reid is not None and embs is not None:
            cand = _reid_pick(self.reid, people, embs, (px, py), g, t - tr.last_seen)  # [ours] or [] (ReidGate.choose)
        if cand:
            det, src = min(cand, key=lambda p: math.dist(p, (px, py))), "head"
            if self.use_lidar and lidar:
                body = min(lidar, key=lambda q: math.dist(q[:2], det))
                if math.dist(body[:2], det) <= LIDAR_MATCH:
                    det, src = (body[0], body[1]), "head+lidar"
        elif self.use_lidar and lidar and t - self.head_seen <= self.lidar_alone_s:
            # the head looks elsewhere (a floor look): the torso clump nearest the prediction, inside the gate
            body = min(lidar, key=lambda q: math.dist(q[:2], (px, py)))
            if math.dist(body[:2], (px, py)) <= min(g, GATE0 + LIDAR_MATCH):
                det, src = (body[0], body[1]), "lidar"
        if det is None and self.use_lidar and keep and t - self.head_seen <= self.lidar_alone_s and \
                self._anchor is not None:
            # pressed against a counter (their clump merged with it): a chest piece where they were last really seen
            # keeps the track there -- only keeps: within KEEP_M of that sighting (it can't creep along a rail), it
            # doesn't renew the sighting (the gate keeps growing, so the head takes them back wherever they walked:
            # 12-17 gaze run, a keep chained along the room's rail held the gate shut on the person 0.7 m away), and
            # never starts or confirms a track
            ax, ay = self._anchor

            def inside(q) -> bool:  # (they stand inside the merged clump: pressed against the thing)
                b = q[5] if len(q) > 5 else None
                return b is None or (b[0] - 0.15 <= ax <= b[2] + 0.15 and b[1] - 0.15 <= ay <= b[3] + 0.15)
            kq = min(keep, key=lambda q: math.dist(q[:2], self._anchor))
            if math.dist(kq[:2], self._anchor) <= KEEP_M and inside(kq):
                # held where they were last seen (not moved onto the piece: a rail's post can't walk it off)
                tr.x, tr.y, tr.vx, tr.vy, tr.t = ax, ay, 0.0, 0.0, t
                self.last_det = (ax, ay)
                yaw = wrap(math.atan2(ay - pose[1], ax - pose[0]) - pose[2])
                return TrackOut((ax, ay), True, "keep", max(-HEAD_YAW_MAX, min(HEAD_YAW_MAX, yaw)), t - tr.last_seen)
        seen = det is not None and tr.update(t, det)
        if seen:
            self._anchor = (tr.x, tr.y)
            if self.reid is not None and embs is not None and src.startswith("head"):
                self.reid.learn(_emb_of(people, embs, cand[0]) if cand else None)
        self.last_det = det if seen else None
        if seen and (src != "lidar" or lidar_person(body)):
            # confirmed as a person: by the head, or by the LiDAR alone when the clump's column is a standing
            # person's (lidar_person) -- LIDAR_ALONE_S then counts from here (nav-follow2)
            self.head_seen = t
        if not seen:
            src = "predicted"
        ex, ey = tr.predict(t) if not seen else (tr.x, tr.y)
        yaw = wrap(math.atan2(ey - pose[1], ex - pose[0]) - pose[2])
        return TrackOut((ex, ey), seen, src, max(-HEAD_YAW_MAX, min(HEAD_YAW_MAX, yaw)), t - tr.last_seen)


def _reid_pick(reid, people, embs, pred, gate, unseen_s) -> list:
    """The candidates in the gate reduced to the one re-id picks ([] if it says none of them is ours)."""
    idx = [i for i, p in enumerate(people) if math.dist(p, pred) <= gate]
    pick = reid.choose([(people[i], embs[i] if i < len(embs) else None) for i in idx], pred, gate, unseen_s)
    return [] if pick is None else [people[idx[pick]]]


def _emb_of(people, embs, p):
    for i, q in enumerate(people):
        if q is p or tuple(q) == tuple(p):
            return embs[i] if i < len(embs) else None
    return None
