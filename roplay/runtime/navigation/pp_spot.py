"""Take your spot at the ping pong table (nav-fix1, 12-22): find the table, take the end AWAY from the person, arrive at
configs/venues/ping_pong_table.yaml's setup_stand there. The step after "follow me to the table" and before the rally.

    r = take_spot(driver, look, person_xy, cancel)    # driver: real_nav.RealNavDriver (robot or fake)

1. **Find** (`find_table`): head looks (LOOK_YAWS x LOOK_PITCHES) into one table_fit.TopEvidence, the ITTF rectangle
   fitted to what was seen and seen through. Not sure (an end never seen, a rival heading): the base turns square to
   the table's middle (TURN_TOL) and looks again, adding to the same evidence. Still not sure: refused ("I can't make
   out the table") -- never a guess. Before (table_eyes.pingpong_table, one look): 0.6-1.6 m off from beside the table.
2. **The end**: the person's (their floor point: the follow's track, or seen in the looks: `person_from_looks`) is
   theirs; the robot's is the other (table_fit.far_end).
3. **Arrive**: our own way round the table first (pp_spot_plan: a grid plan on what the looks saw -- walls, chairs,
   the person kept R_PERSON off, the top R_TOP; else `round_table`'s lanes on the side away from the person),
   driven by drive_path (our watch, the squeeze, smart mode) with the TOP KEEPOUT: the fitted top (0.76 m, over the
   0.05-0.60 m LiDAR band: the watch can't see it) is a footprint keep-out -- the drive stops (abort) before the base
   comes within KEEPOUT_M of it; it ends PRE_BACK behind setup_stand, and go_to (place = the fitted table: our final
   approach, the dock) does the last of it. normal_navi alone only when no way of ours exists (it doesn't plan round a
   standing person: the bench's first try had the vendor refuse or hold beside the person 9 of 20 times).
Graded on the bench (simbench_tasks_pp: |d| <= 10 cm, <= 5 deg, no contact, never under the top).
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from roplay.runtime.navigation.places import Pose, wrap
from roplay.runtime.navigation.table_fit import (PP_L, PP_W, TableFit, TopEvidence, far_end, fit_table, look_evidence,
                                                standing_near, vantage)

SETUP_STANDOFF, SETUP_Y = 0.764, 0.30  # configs/venues/ping_pong_table.yaml setup_stand
LOOK_YAWS = (0.0, 0.6, -0.6, 1.2, -1.2)  # rad: the head ahead, then to the sides (yaw limit 1.22)
LOOK_PITCHES = (0.40, 0.20)  # rad (+ down): the head's lowest drive look (nav_gaze PITCH_FLOOR + 0.05), then a farther one
TURN_TOL = math.radians(15)  # the base within this of square to the table's middle: no turn before the second look
LANE_C = 0.75  # m from the top's edge to the lane round it (base half-diagonal 0.52 + margin)
LANE_MIN = 0.55  # m: a side whose lane can't keep this is not taken (a second table beside)
KEEPOUT_M = 0.05  # m: our route's footprint never nearer the fitted top than this
KEEP_CLOSING = 0.01  # m: inside KEEPOUT_M, a drive may go on while it gets no nearer than this
TURN_NEED = 0.20  # m off the top for a turn on the spot (the carried arms' corner swings out 0.57 - 0.40 = 0.17 m)
ESCAPE_M = 0.40  # m: the straight leg away from the top before our way round, when nearer than TURN_NEED
GOTO_CLEAR = 0.10  # m: go_to (its final approach can't see the top) only from at least this far off the top
FOOTPRINT_TOP = (0.40, 0.39, 0.40)  # m base_link to front, back, sides at the top's height: watch.FOOTPRINT with the
#                                     carried arms' 0.37-0.40 m a side (sim2-realism's body model, hips carry: GUESS)
PERSON_CLEAR = 0.9  # m: the route keeps this far from the person's floor point
NO_WAY = "no way round the table on what the looks saw"
PRE_BACK = 0.35  # m: our way round ends this far behind setup_stand on its line (go_to's final approach does the rest)
VANTAGE_TRIES = 2  # vantage points tried (each a go_to) when two looks left the table unsure
VANTAGE_PERSON = 1.2  # m: no vantage this near the person


@dataclass
class SpotResult:
    status: str  # done / refused / failed / blocked / stopped
    why: str
    fit: Optional[TableFit] = None
    goal: Optional[Pose] = None
    looks: int = 0
    events: List[str] = field(default_factory=list)
    nav: Optional[object] = None  # the last NavResult


Look = Callable[[float, float], Optional[Tuple[object, Pose]]]  # (head yaw, pitch) -> (HeadFrames, map pose) or None


def sweep(look: Look, ev: TopEvidence, frames_out: Optional[list] = None) -> int:
    """The looks into `ev`; returns how many gave a frame. `frames_out` collects (frames, pose) (for people)."""
    n = 0
    for pitch in LOOK_PITCHES:
        for yaw in LOOK_YAWS:
            got = look(yaw, pitch)
            if got is None:
                continue
            frames, pose = got
            look_evidence(ev, frames, pose)
            if frames_out is not None:
                frames_out.append((frames, pose))
            n += 1
    return n


def find_table(look: Look, turn: Callable[[float], bool], pose: Callable[[], Optional[Pose]],
               hint: Optional[Tuple[float, float]] = None, log: Callable[[str], None] = lambda s: None,
               frames_out: Optional[list] = None, ev: Optional[TopEvidence] = None,
               move: Optional[Callable[[Pose, TableFit], bool]] = None) -> Tuple[Optional[TableFit], int]:
    """The table (module doc step 1). `turn(yaw)`: turn the base on the spot to map heading yaw (False: couldn't).
    `ev`: the evidence to add to (kept by the caller: other tables' tops). `move(pose, fit)`: drive to a map pose (False:
    couldn't) -- still unsure after the turn, the base goes to a vantage (table_fit.vantage: square to a side or an
    end, VANTAGE_TRIES nearest, none by the person) and looks a third time."""
    ev = TopEvidence() if ev is None else ev
    n = sweep(look, ev, frames_out)
    fit = fit_table(ev, hint)
    if fit is not None and fit.sure():
        return fit, n
    p = pose()
    if p is None:
        return None, n
    if fit is not None:
        cx, cy = fit.x, fit.y
    else:
        top, _ = ev.cells()
        if not len(top):
            log("pp_spot: no table top in any look")
            return None, n
        cx, cy = (float(v) for v in top.mean(0))
    want = math.atan2(cy - p[1], cx - p[0])
    log(f"pp_spot: unsure ({_fit_s(fit)}): turning to the table ({math.degrees(wrap(want - p[2])):+.0f} deg) for a "
        "second look")
    if abs(wrap(want - p[2])) > TURN_TOL and not turn(want):
        log("pp_spot: the turn was refused")
    n += sweep(look, ev, frames_out)
    fit = fit_table(ev, hint)
    if fit is not None and fit.sure():
        return fit, n
    if move is not None and fit is not None:
        fit, k = _from_vantage(look, move, ev, fit, p, hint, log, frames_out)
        n += k
        if fit is not None and fit.sure():
            return fit, n
    log(f"pp_spot: still unsure ({_fit_s(fit)})")
    return None, n


def _from_vantage(look: Look, move: Callable[[Pose, TableFit], bool], ev: TopEvidence, fit: TableFit, p: Pose, hint,
                  log: Callable[[str], None], frames_out: Optional[list]) -> Tuple[Optional[TableFit], int]:
    """find_table's third look: from the first vantage (VANTAGE_TRIES nearest, none by the person) the base reaches."""
    n = 0
    for v in [q for q in vantage(fit, p, ev) if hint is None or math.dist(q[:2], hint) > VANTAGE_PERSON][:VANTAGE_TRIES]:
        log(f"pp_spot: still unsure ({_fit_s(fit)}): a look from ({v[0]:.2f}, {v[1]:.2f})")
        if not move(v, fit):
            continue
        n += sweep(look, ev, frames_out)
        return fit_table(ev, hint), n
    return fit, n


def _fit_s(fit: Optional[TableFit]) -> str:
    if fit is None:
        return "no fit"
    return (f"spread {fit.spread_along:.2f}/{fit.spread_across:.2f} m, rival {fit.rival:.2f}, inside {fit.inside:.2f}, "
            f"{fit.n_top} cells")


def setup_stand(fit: TableFit, person_xy: Tuple[float, float], standoff: float = SETUP_STANDOFF,
                side: float = SETUP_Y) -> Pose:
    """setup_stand at the end away from the person: base_link `standoff` behind that end line, `side` to its left,
    facing along the table toward the person's end."""
    sgn = far_end(fit, person_xy)  # (the robot's end: +1 along the axis, or -1)
    fx, fy = -sgn * math.cos(fit.axis), -sgn * math.sin(fit.axis)  # facing: from the robot's end to theirs
    back = PP_L / 2 + standoff
    return (fit.x - fx * back - fy * side, fit.y - fy * back + fx * side, math.atan2(fy, fx))


def table_place(fit: TableFit, goal: Pose):
    """A table place at `goal` anchored on the fitted table (arrive's stand-off and the dock's re-anchoring)."""
    from dataclasses import asdict

    from roplay.runtime.navigation.arrive import box_outline, standoff_pose
    from roplay.runtime.navigation.places import Place, table_spots

    box = fit.box()
    spots = table_spots(box, SETUP_STANDOFF)
    spot = min(spots, key=lambda e: math.dist(spots[e][:2], goal[:2]))
    return Place(f"ping pong table {spot}", goal, "table", [], dict(asdict(box), spot=spot),
                 standoff=standoff_pose(goal, box_outline(box)))


def _to_table(fit: TableFit, xy) -> Tuple[float, float]:
    c, s = math.cos(fit.axis), math.sin(fit.axis)
    dx, dy = xy[0] - fit.x, xy[1] - fit.y
    return c * dx + s * dy, -s * dx + c * dy


def _to_map(fit: TableFit, a: float, b: float) -> Tuple[float, float]:
    c, s = math.cos(fit.axis), math.sin(fit.axis)
    return fit.x + c * a - s * b, fit.y + s * a + c * b


def lane_offsets(fit: TableFit, others: np.ndarray) -> Tuple[float, float]:
    """The lane's distance from the top's edge on the +b and -b side: LANE_C, or half the gap to another table's top
    cells (`others`, map xy) beside it there."""
    out = []
    for sgn in (1.0, -1.0):
        c = LANE_C
        if len(others):
            ab = np.array([_to_table(fit, q) for q in others])
            beside = ab[(np.abs(ab[:, 0]) < PP_L / 2 + LANE_C) & (sgn * ab[:, 1] > PP_W / 2)]
            if len(beside):
                gap = float(np.min(sgn * beside[:, 1])) - PP_W / 2
                c = min(c, gap / 2)
        out.append(c)
    return out[0], out[1]


def round_table(fit: TableFit, pose: Pose, goal: Pose, person: Optional[Tuple[float, float]],
                lanes: Tuple[float, float] = (LANE_C, LANE_C),
                blocked: Callable[[float, float], bool] = lambda x, y: False) -> Optional[List[Tuple[float, float]]]:
    """A path (map xy) from `pose` round the table to the lane's corner at the goal's end, then to a point
    behind the goal on its line: along the long side away from the person (or the robot's side), each point LANE_C
    clear of the top. A side whose path passes something standing (`blocked(x, y)`: the looks' wall, chair) or the
    person comes last. None: no side has room (LANE_MIN)."""
    ar, br = _to_table(fit, pose[:2])
    ag, bg = _to_table(fit, goal[:2])
    ends = math.copysign(1.0, ag)
    cand = []
    for sgn, lane in ((1.0, lanes[0]), (-1.0, lanes[1])):
        if lane < LANE_MIN:
            continue
        B = sgn * (PP_W / 2 + lane)
        A = PP_L / 2 + LANE_C
        pts = []
        if abs(ar) > A - 0.05 and math.copysign(1.0, ar) != ends and sgn * br < PP_W / 2 + lane - 0.05:
            pts.append((math.copysign(A, ar), B))  # (at the other end: round its corner first)
        elif abs(ar) <= A and sgn * br < PP_W / 2 + lane - 0.05:
            pts.append((ar, B))  # (beside or at the near side's middle: out to the lane)
        pts.append((ends * A, B))
        pts.append((ag + ends * 0.35, bg))  # (behind the goal, on its line: the final approach is go_to's)
        path = [_to_map(fit, a, b) for a, b in pts]
        length = sum(math.dist(p, q) for p, q in zip([pose[:2]] + path[:-1], path))
        near = min((_seg_dist(person, p, q) for p, q in zip([pose[:2]] + path[:-1], path)), default=math.inf) \
            if person is not None else math.inf
        if near >= PERSON_CLEAR and not _path_blocked(path, pose, blocked):  # (by the person or a wall: not taken)
            cand.append((length, path))
    if not cand:
        return None
    return min(cand, key=lambda c: c[0])[1]


def _path_blocked(path, pose: Pose, blocked: Callable[[float, float], bool], step: float = 0.10) -> bool:
    """Any point every `step` along the path (past its first 0.3 m: the base's own spot) blocked."""
    pts = [tuple(pose[:2])] + list(path)
    walked = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        L = math.dist(a, b)
        for k in range(int(L / step) + 1):
            f = k * step / max(L, 1e-9)
            if walked + k * step > 0.3 and blocked(a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])):
                return True
        walked += L
    return False


def _seg_dist(p, a, b) -> float:
    a, b, p = np.asarray(a, float), np.asarray(b, float), np.asarray(p, float)
    ab = b - a
    t = float(np.clip(np.dot(p - a, ab) / max(float(np.dot(ab, ab)), 1e-9), 0.0, 1.0))
    return float(np.linalg.norm(a + t * ab - p))


def top_clear(fit: TableFit, pose: Pose) -> float:
    """The robot's least distance to the fitted top's footprint and its net (<= 0: under it): the base's footprint
    widened to the carried arms (FOOTPRINT_TOP: they stand at the top's height)."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    f, b, w = FOOTPRINT_TOP
    corners = []
    for u in np.linspace(-b, f, 5):
        for v in (-w, w):
            corners.append((u, v))
    for v in np.linspace(-w, w, 4):
        corners += [(f, v), (-b, v)]
    from roplay.runtime.navigation.table_fit import top_dist

    uv = np.array(corners)
    return float(np.min(top_dist(fit, pose[0] + c * uv[:, 0] - s * uv[:, 1], pose[1] + s * uv[:, 0] + c * uv[:, 1])))


def keepout(fit: TableFit) -> Callable[[Pose], Optional[str]]:
    """drive_path's abort: the robot within KEEPOUT_M of the fitted top (the LiDAR band can't see it) AND closing on
    it -- a drive that starts nearer (a follow leaves the robot by the table) may move away (KEEP_CLOSING m of
    slack for the pose's noise)."""
    last = {"d": None}

    def check(p: Pose) -> Optional[str]:
        d = top_clear(fit, p)
        prev, last["d"] = last["d"], d if last["d"] is None else min(last["d"], d)
        if d >= KEEPOUT_M or (prev is not None and d >= prev - KEEP_CLOSING) or (prev is None and d > 0.0):
            return None
        return f"the table top {d:.2f} m off (keep-out)"
    return check


def take_spot(d, look: Look, person_xy: Optional[Tuple[float, float]], cancel: threading.Event,
              log: Callable[[str], None] = print, person_from: Optional[Callable[[TableFit, list], Optional[Tuple[float,
              float]]]] = None) -> SpotResult:
    """The step (module doc). `d`: the driver (go_to, drive_path, poses); `person_xy`: the person's map floor point
    (None: `person_from(fit, looks)` finds them in the looks)."""
    ev_log: List[str] = []

    def note(s: str) -> None:
        ev_log.append(s)
        log(s)
    frames: list = []
    ev = TopEvidence()
    turn, move = _base_moves(d, cancel, note, ev, person_xy)
    fit, n = find_table(look, turn, d.poses.pose, hint=person_xy, log=note, frames_out=frames, ev=ev, move=move)
    if fit is None:
        return SpotResult("refused", "I can't make out the ping pong table", None, None, n, ev_log)
    note(f"pp_spot: table at ({fit.x:.2f}, {fit.y:.2f}), axis {math.degrees(fit.axis):.0f} deg ({_fit_s(fit)})")
    if person_xy is None and person_from is not None:
        person_xy = person_from(fit, frames)
    if person_xy is None:
        return SpotResult("refused", "I don't see you at the table: which end is mine?", fit, None, n, ev_log)
    goal = setup_stand(fit, person_xy)
    place = table_place(fit, goal)
    note(f"pp_spot: my end -> ({goal[0]:.2f}, {goal[1]:.2f}, {math.degrees(goal[2]):.0f} deg)")
    r = _round_and_arrive(d, fit, goal, place, person_xy, cancel, note, ev, lane_offsets(fit, _others(fit, ev)))
    if r.status == "failed" and r.why == NO_WAY and not cancel.is_set():
        note("pp_spot: no way of ours on what the looks saw: go_to (normal_navi)")
        r = d.go_to(goal, cancel, place=place)
    return SpotResult(r.status, r.why, fit, goal, n, ev_log, r)


def _base_moves(d, cancel: threading.Event, note: Callable[[str], None], ev: TopEvidence, person):
    """(turn(yaw), move(pose, fit)) for find_table: a checked turn on the spot (drive_path, one point); our own way to
    a vantage (pp_spot_plan on what the looks saw, the person kept R_PERSON off, the top kept out) by drive_path --
    not normal_navi, which doesn't plan round a standing person."""
    def turn(yaw: float) -> bool:
        p = d.poses.pose()
        if p is None:
            return False
        r = d.drive_path([(p[0], p[1])], cancel, goal_yaw=yaw)
        if r.status != "done":
            note(f"pp_spot: turn {r.status}: {r.why[:80]}")
        return r.status == "done"

    def move(v: Pose, fit: TableFit) -> bool:
        from roplay.runtime.navigation.pp_spot_plan import plan_round

        p = d.poses.pose()
        path = None if p is None else plan_round(fit, ev, p, v[:2], person)
        if path is None:
            note("pp_spot: no way of ours to the vantage")
            return False
        r = _drive_ours(d, path, cancel, fit, goal_yaw=v[2])
        if r.status != "done":
            note(f"pp_spot: to the vantage {r.status}: {r.why[:80]}")
        return r.status == "done" and not cancel.is_set()
    return turn, move


def _drive_ours(d, path, cancel: threading.Event, fit: TableFit, goal_yaw: Optional[float] = None):
    """drive_path on our path with the top's keep-out as its abort, the squeeze OFF: in its plain mode the squeeze
    drives straight on the heading its line_up squared to a "passage" (smooth.Squeeze, w = 0), not along our path --
    beside the table that passage was the gap under the top (rehearsal pproom 3: turned to -1.71 rad instead of the
    path's -2.33 and crawled at the top until the keep-out stopped it 4 cm off). The squeeze's tight_now is restored
    after (a caller's, e.g. seek's)."""
    tight0 = getattr(d, "tight_now", False)
    d.tight_now = False
    try:
        return d.drive_path(path, cancel, goal_yaw=goal_yaw, abort=keepout(fit))
    finally:
        d.tight_now = tight0


def _others(fit: TableFit, ev: TopEvidence) -> np.ndarray:
    """Top cells (map xy) not of the fitted table: another table beside it."""
    top, _ = ev.cells()
    if not len(top):
        return top
    ab = np.array([_to_table(fit, q) for q in top])
    return top[(np.abs(ab[:, 0]) > PP_L / 2 + 0.2) | (np.abs(ab[:, 1]) > PP_W / 2 + 0.2)]


def _round_and_arrive(d, fit: TableFit, goal: Pose, place, person_xy, cancel: threading.Event, note,
                      ev: TopEvidence, lanes: Tuple[float, float] = (LANE_C, LANE_C)):
    from roplay.runtime.navigation.real_nav_result import NavResult

    p = d.poses.pose()
    if p is None:
        return NavResult("failed", "no map pose for the way round the table")
    p = _back_from_top(d, fit, p, cancel, note)
    from roplay.runtime.navigation.pp_spot_plan import plan_round

    pre = (goal[0] - PRE_BACK * math.cos(goal[2]), goal[1] - PRE_BACK * math.sin(goal[2]))
    why: dict = {}
    path = plan_round(fit, ev, p, pre, person_xy, why)  # (a grid plan on what the looks saw; else the lanes)
    how = "plan"
    if path is None:
        note(f"pp_spot: no plan ({why.get('why', '?')})")
    if path is None:
        path, how = round_table(fit, p, goal, person_xy, lanes, blocked=lambda x, y: standing_near(ev, x, y)), "lanes"
    if path is None:
        return NavResult("failed", NO_WAY)
    note(f"pp_spot: path ({how}) " + " -> ".join(f"({x:.2f}, {y:.2f})" for x, y in path))
    r = _drive_ours(d, path, cancel, fit)
    if r.status not in ("done",):
        note(f"pp_spot: the way round ended {r.status}: {r.why[:80]}")
        if cancel.is_set() or r.status == "stopped" or getattr(r, "fatal", False):
            return r
    q = d.poses.pose()
    if q is not None and top_clear(fit, q) < GOTO_CLEAR:  # (bench pproom 20001 / 20008: go_to's approach from beside
        #                                                    the top drove the bumper under it at 0.1 m/s)
        return NavResult("blocked", f"held {top_clear(fit, q):.2f} m from the table top: not going on blind")
    return d.go_to(goal, cancel, place=place)


def _back_from_top(d, fit: TableFit, p: Pose, cancel: threading.Event, note) -> Pose:
    """A follow leaves the robot by the table, often within a few cm of its top (bench pproom 20001 / 20008: any first
    move -- a turn swings the carried arms -- put the robot under it). With the top within TURN_NEED: a straight leg
    first, back (back_off: our rear watch) or ahead (drive_path, heading kept), whichever leaves the top further
    (ESCAPE_M) -- straight legs only: the top is out of the LiDAR band, a turn here is what touches it."""
    c = top_clear(fit, p)
    if c >= TURN_NEED:
        return p
    opts = []
    for sgn in (-1.0, 1.0):
        q = (p[0] + sgn * ESCAPE_M * math.cos(p[2]), p[1] + sgn * ESCAPE_M * math.sin(p[2]), p[2])
        opts.append((top_clear(fit, q), sgn, q))
    best = max(opts)
    if best[0] <= c + 0.03:
        return p
    if best[1] < 0:
        r = d.back_off(ESCAPE_M, cancel)
    else:
        r = _drive_ours(d, [(p[0], p[1]), best[2][:2]], cancel, fit, goal_yaw=p[2])
    note(f"pp_spot: {c:.2f} m from the table top: {'back' if best[1] < 0 else 'ahead'} {ESCAPE_M:.2f} m first "
         f"({r.status})")
    return d.poses.pose() or p


def person_at_table(fit: TableFit, looks: Sequence[Tuple[object, Pose]]) -> Optional[Tuple[float, float]]:
    """The person who stands at the table: people_seen in the looks (map floor points), the one nearest either end
    of the fitted table within 2.5 m of it (None: no one)."""
    from roplay.runtime.navigation.table_eyes import camera_floor_xy, head_points, people_seen

    best = None
    for frames, pose in looks:
        pts, uv = head_points(frames)
        for q in people_seen(pts, [fit.box()], pose, camera_floor_xy(frames), uv):
            a, b = _to_table(fit, q)
            dist = math.hypot(max(abs(a) - PP_L / 2, 0.0), max(abs(b) - PP_W / 2, 0.0))
            if dist <= 2.5 and (best is None or dist < best[0]):
                best = (dist, (float(q[0]), float(q[1])))
    return None if best is None else best[1]


__all__ = ["SpotResult", "find_table", "keepout", "person_at_table", "round_table", "setup_stand", "sweep",
           "table_place", "take_spot", "top_clear"]
