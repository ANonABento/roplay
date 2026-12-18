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


def lidar_people(points_base: np.ndarray, base_z: float, robot_pose: Pose) -> List[Tuple[float, float, int, float]]:
    """Torso clumps (map x, y, points, top: each pushed back to the person's middle) among base-frame LiDAR points
    (`perception.lidar.scan_to_base`). `top`: the LiDAR's top of the clump's column (`lidar_top`; nan: can't say)."""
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
        if len(m) < LIDAR_MIN_PTS or wide > LIDAR_MAX_WIDE or wide < LIDAR_MIN_WIDE:
            continue
        mx, my = body_middle(m, (0.0, 0.0))  # (pushed away from base_link: the LiDARs sit within ~0.3 m of it)
        top = lidar_top(col, m, base_z)
        out.append((x + c * mx - s * my, y + s * mx + c * my, len(m), top))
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

    def start(self, t: float, people: Sequence[Tuple[float, float]], near: Tuple[float, float]) -> bool:
        """Enrol the person nearest `near` (the one who asked) among those seen. False: nobody seen."""
        if not people:
            return False
        self.track = PersonTrack(t, min(people, key=lambda p: math.dist(p, near)))
        self.head_seen = t
        return True

    def gate(self, t: float) -> float:
        unseen = t - self.track.last_seen if self.track else 0.0
        return min(TRACK_GATE, GATE0 + WALK_MAX * max(0.0, unseen))

    def update(self, t: float, pose: Pose, people: Sequence[Tuple[float, float]],
               lidar: Sequence[Tuple[float, float, int]] = ()) -> TrackOut:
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
        cand = [p for p in people if math.dist(p, (px, py)) <= g]
        det, src = None, "predicted"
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
        seen = det is not None and tr.update(t, det)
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
