"""What the head camera tells navigation: the table in view (a map `TableBox` for `places.table_spots`) and where the
people are (floor points for "that end" and the follow-me tracker). Checkpoint 2, milestones N5 / N6
(docs/research/navigation_plan_1212.md §1, §5, §9).

- **A table** (`seen_table`): the eyes' own table rectangle (perception/eyes/obstacles.table_rect, the demo-1 look)
  turned into the map with the pose the robot looked from (`places.table_from_eyes`).
- **A ping pong table** (`pingpong_table`): a known size (ITTF 2.74 x 1.525 m), wider than the eyes' rectangle may
  be (obstacles.MAX_TABLE_LENGTH 2.4 m caps it): the near edge line and its yaw from the eyes' rectangle, the ends
  from the table-top points along that line (`_top_extent`); a table seen whole is centred on its two ends, one seen
  end-on anchors that end, and the size is snapped to ITTF either way.
- **People** (`people_seen`): head depth points that stand up off the floor (a body from knee to shoulder height)
  outside the tables, in clumps a person's size; each one's floor point is the clump's middle pushed back by half
  a body's depth along the camera ray (the camera sees a person's front).
Every function takes floor-frame points (base_link x / y, z = height over the floor, `head_points`) so the twin's
frames and the robot's head feed read the same way.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

from roplay.runtime.navigation.places import Pose, TableBox, table_from_eyes, wrap

# ITTF table (roplay.rally.head_depth TABLE_L / TABLE_W / TABLE_TOP; configs/venues/ping_pong_table.yaml)
PP_LENGTH, PP_WIDTH, PP_TOP = 2.74, 1.525, 0.76
# sim2-realism (12-22), ROPLAY_PP_END_FIX=1 (off by default): a table seen from an END (both ends of its near edge seen,
# that edge no longer than PP_WIDTH + END_MARGIN) is an end facing the robot. Before, the depth rule alone called it a
# long side whenever the view cut the far part short: from the end the eyes put the table 90 deg wrong and ~0.6 m off
# (nav sim bench, ping pong room: end-on and corner looks; side-on looks were right to 1 cm)
END_FIX_ENV = "ROPLAY_PP_END_FIX"
END_MARGIN = 0.2  # m
PEOPLE_RANGE = 4.0  # m from the camera: the head depth's reach for people (twin: SEE_RANGE is the 5 m of the vendor
#                     lidar detector; the head D-series camera reads to ~4 m, past the eyes' 2 m planning range)
TOP_BAND = 0.03  # m around the table top's height: points of the top (eyes' plane noise is ~2 mm in the twin; the
#                  real head's at 2 m ~1-2 cm: navigation_plan_1211 §1)
TOP_CELL = 0.05  # m, grid for the table top's footprint (obstacles.TABLE_CELL)
TOP_MIN_PTS = 3  # points in a top cell to count it
END_Q = 0.005  # quantile for the top's ends along its length (noise smears single points past them: dock.END_Q)
END_SEEN_MARGIN_PX = 12  # a top reaching this close to the image's side ran out of view there (not its end)
BODY_LOW, BODY_HIGH = 0.30, 2.10  # m over the floor: a person's body between (under a table top's apron, over a
#                                   rug; the tallest of people)
PERSON_CELL = 0.10  # m, floor grid for person clumps (a leg is ~0.11 m across: twin_walker / rally.human SEG_R)
PERSON_MIN_PTS = 40  # points (head depth at stride PEOPLE_STRIDE) in a person clump: a person at 4 m is ~300
PERSON_MIN_TALL = 0.6  # m, a clump's vertical extent to be a person: hip to head is ~0.75 m of a 1.75 m adult; a person
#                        1.1 m from the head at the gaze pitch shows only ~0.77 m of themselves (the image's bottom cuts
#                        the legs: twin N6, seed 5 lost its user there at 0.8). A chair or a bin fails PERSON_MIN_TOP
PERSON_MIN_TOP = 1.1  # m, its top over the floor (a person, not a table leg or a box)
PERSON_MAX_WIDE = 1.2  # m, its footprint's longest side (two people side by side split at the gap between them)
BODY_HALF_DEPTH = 0.15  # m, from what a sensor sees of a person to their middle when their width can't be read:
#                         between the front-on and side-on pushes below (twin, N6 bench: 0.10 read 6-10 cm short)
FRONT_PUSH, SIDE_PUSH = 0.10, 0.20  # m, seen front-on: half an adult's chest depth (0.20-0.25 m, Winter fig. 4.1);
#                                     side-on: half the shoulder width (biacromial ~0.39 m) and the arm
FRONT_W, SIDE_W = 0.45, 0.25  # m, how wide a person looks across the line of sight front-on (shoulders and arms)
#                               and side-on (chest depth and an arm); between the two the push is interpolated
WIDTH_Q = 0.05  # quantile for that width (a stray point at the edge doesn't widen a person)
ROBOT_KEEP_OUT = 0.45  # m around base_link: the robot's own arms and chassis (the G2's front is 0.40 m: venue.yaml)
TABLE_MARGIN = 0.08  # m around a table's footprint: its edge, apron and legs (head_depth.TABLE_MARGIN 0.06 + noise)
PEOPLE_STRIDE = 2  # depth pixels per point each way for people (640 x 400 -> ~64k points)
# A person cut off by the view's top (people_seen doc; nav-person-view 12-16):
CUT_EDGE_PX = 3 * PEOPLE_STRIDE  # image rows from the top: a clump with points this high in the image runs out of view
CUT_MIN_PTS = 3  # points of a clump in those rows to call it cut off (a head-depth row at stride 2: ~8-60 on a body)
CUT_FLOOR_SLACK = 0.15  # m over BODY_LOW: a cut-off clump reaches down this near the floor band (stands on the floor:
#                         a person's legs; not a shelf or a lamp hanging into the view)
CUT_MIN_PART = 10  # points: a short clump this big may be a part (a leg) of someone the view cuts off
CUT_LIDAR_K = 3  # the LiDAR's top of a clump is its 3rd-highest point there (one stray return doesn't make a person)


def head_points(frames, max_range: float = PEOPLE_RANGE, stride: int = PEOPLE_STRIDE) -> Tuple[np.ndarray, np.ndarray]:
    """A look's head depth as floor-frame points (base_link x / y, z over the floor) and their depth pixels (u, v),
    out to `max_range`. `frames`: perception.eyes.scene.HeadFrames (twin or robot)."""
    from roplay.perception.camera import depth_reading
    from roplay.perception.eyes.scene import _Robot

    R = _Robot.get()
    depth = np.asarray(frames.depths[0])
    rd = depth_reading(R.P, R.geo, "head_depth", frames.joints)
    p, uv = rd.points(depth, None, stride=stride, max_range=max_range)  # (the strided grid only)
    return p + [0.0, 0.0, R.base_z], uv


def seen_table(view, robot_pose: Pose) -> Optional[TableBox]:
    """The work table of an eyes' look (obstacles.table_rect) on the map, or None (no table in view)."""
    from roplay.perception.eyes.obstacles import table_rect

    rect = table_rect(view)
    return None if rect is None else table_from_eyes(rect, robot_pose)


@dataclass
class TopExtent:
    lo: float  # m along the near edge (table frame v: to the left), the top's right end
    hi: float  # ... its left end
    lo_seen: bool  # that end is the table's (not where the view ran out)
    hi_seen: bool


def _top_extent(pts: np.ndarray, uv: np.ndarray, width_px: int, rect, height: float) -> Optional[TopExtent]:
    """The table top's extent along its near edge (table frame: u into the table from the near edge line, v to the
    left), from the points at the top's height whose footprint touches the near edge's rectangle."""
    from roplay.perception.eyes.obstacles import _turn

    top = np.abs(pts[:, 2] - height) < TOP_BAND
    if top.sum() < 50:
        return None
    uvw = _turn(pts[top, :2], float(rect.get("yaw", 0.0) or 0.0))  # table frame (x along depth, y along length)
    px = uv[top]
    lo = uvw.min(0)
    ij = np.floor((uvw - lo) / TOP_CELL).astype(int)
    g = np.zeros(ij.max(0) + 1, np.int32)
    np.add.at(g, tuple(ij.T), 1)
    lab, k = ndimage.label(g >= TOP_MIN_PTS)
    if k == 0:
        return None
    # the component under the eyes' rectangle's middle (the table the eyes found), else the biggest
    cx, cy = 0.5 * (rect["near_x"] + rect["far_x"]), 0.5 * (rect["y0"] + rect["y1"])
    c = np.floor((np.array([cx, cy]) - lo) / TOP_CELL).astype(int)
    pick = lab[tuple(np.clip(c, 0, np.array(g.shape) - 1))] if np.all(c >= 0) else 0
    if pick == 0:
        pick = int(np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    sel = lab[tuple(ij.T)] == pick
    y = uvw[sel, 1]
    u = px[sel, 0]
    y_lo, y_hi = float(np.quantile(y, END_Q)), float(np.quantile(y, 1 - END_Q))
    # an end whose points reach the image's side ran out of view there (in the image, +v (left) is small u)
    near_lo = u[y <= y_lo + TOP_CELL]
    near_hi = u[y >= y_hi - TOP_CELL]
    lo_seen = bool(len(near_lo)) and float(near_lo.max()) < width_px - END_SEEN_MARGIN_PX
    hi_seen = bool(len(near_hi)) and float(near_hi.min()) > END_SEEN_MARGIN_PX
    return TopExtent(y_lo, y_hi, lo_seen, hi_seen)


def pingpong_table(view, frames, robot_pose: Pose) -> Optional[TableBox]:
    """A ping pong table in view, on the map, ITTF-sized (module doc). None: no table, or neither end seen."""
    from roplay.perception.eyes.obstacles import table_rect

    rect = table_rect(view)
    if rect is None:
        return None
    pts, uv = head_points(frames)
    ext = _top_extent(pts, uv, np.asarray(frames.depths[0]).shape[1], rect, float(rect.get("height", PP_TOP)))
    if ext is None:
        return None
    seen_len = ext.hi - ext.lo
    long_side = seen_len > PP_WIDTH + 0.2 or (rect["far_x"] - rect["near_x"]) < PP_LENGTH - 0.3  # the long side faces us
    if _end_fix_on() and ext.lo_seen and ext.hi_seen and seen_len <= PP_WIDTH + END_MARGIN:
        long_side = False  # (both ends of a short near edge seen: the table's end faces us)
    depth, length = (PP_WIDTH, PP_LENGTH) if long_side else (PP_LENGTH, PP_WIDTH)
    if ext.lo_seen and ext.hi_seen:
        mid = 0.5 * (ext.lo + ext.hi)
    elif ext.lo_seen:
        mid = ext.lo + length / 2
    elif ext.hi_seen:
        mid = ext.hi - length / 2
    else:
        return None
    snapped = dict(rect, far_x=rect["near_x"] + depth, y0=mid - length / 2, y1=mid + length / 2)
    return table_from_eyes(snapped, robot_pose)


def _end_fix_on() -> bool:
    import os

    return os.environ.get(END_FIX_ENV, "").strip().lower() in ("1", "true", "on", "yes")


def _cut_off(rows: np.ndarray) -> bool:
    """A clump runs out of the view at the image's top (CUT_EDGE_PX): what it shows is not its top."""
    return int(np.count_nonzero(rows < CUT_EDGE_PX)) >= CUT_MIN_PTS


def _lidar_top(lidar_xy: np.ndarray, lidar_z: np.ndarray, cells: np.ndarray, lo: np.ndarray) -> Optional[float]:
    """The LiDAR's top of a clump (map-frame LiDAR points over the clump's floor cells `cells` (bool grid, origin `lo`)
    grown by one cell): the CUT_LIDAR_K-th highest point; inf if CUT_LIDAR_K points stand over BODY_HIGH (taller than
    any person: a shelf, a door frame, a wall); None: too few points to say."""
    if lidar_xy is None or not len(lidar_xy):
        return None
    ij = np.floor((lidar_xy - lo) / PERSON_CELL).astype(int)
    grown = ndimage.binary_dilation(cells, structure=np.ones((3, 3)))
    ok = np.all((ij >= 0) & (ij < grown.shape), axis=1)
    ok[ok] = grown[ij[ok, 0], ij[ok, 1]]
    z = lidar_z[ok]
    if np.count_nonzero(z > BODY_HIGH) >= CUT_LIDAR_K:
        return math.inf
    z = z[z > BODY_LOW]
    if len(z) < CUT_LIDAR_K:
        return None
    return float(np.partition(z, len(z) - CUT_LIDAR_K)[len(z) - CUT_LIDAR_K])


def people_seen(pts: np.ndarray, tables: Sequence[TableBox] = (), robot_pose: Pose = (0.0, 0.0, 0.0),
                camera_xy: Tuple[float, float] = (0.0, 0.0), uv: Optional[np.ndarray] = None,
                lidar: Optional[np.ndarray] = None, kinds: Optional[list] = None) -> List[Tuple[float, float]]:
    """People's floor points (map frame) among floor-frame head points (`head_points`), nearest first. `tables` (map
    frame) are left out; `camera_xy`: the head camera over the floor (base frame) for the front-to-middle push.

    `uv` (the points' depth pixels, `head_points`) and `lidar` (base-frame LiDAR points, z over the floor) judge a
    person the camera's view cuts off at its top: with the head pitched down for the floor watch, a standing person
    1-4 m out runs out of the image's top well below their head (12-16 robot: nothing over ~0.9 m at 2 m), so their
    visible part fails PERSON_MIN_TOP / PERSON_MIN_TALL. Such a clump (`_cut_off`) is measured by the sensor that does
    see its top -- the chassis LiDARs (Mid-360, up to ~43 deg over the horizon: a standing person's head from ~1 m
    out) -- under the same person rule (top >= PERSON_MIN_TOP, span >= PERSON_MIN_TALL, nothing over BODY_HIGH); the
    camera only has to show a body from near the floor up to the view's edge. Without `uv` / `lidar` (or no LiDAR
    points on it) a cut-off clump is judged on what the camera shows, as before."""
    x, y, th = robot_pose
    c, s = math.cos(th), math.sin(th)
    keep = (pts[:, 2] > BODY_LOW) & (pts[:, 2] < BODY_HIGH) & (np.hypot(pts[:, 0], pts[:, 1]) > ROBOT_KEEP_OUT)
    P = pts[keep]
    if len(P) < PERSON_MIN_PTS:
        return []
    rows = None if uv is None else np.asarray(uv)[keep, 1]
    W = np.c_[x + c * P[:, 0] - s * P[:, 1], y + s * P[:, 0] + c * P[:, 1], P[:, 2]]  # map frame
    for t in tables:
        ct, st = math.cos(t.yaw), math.sin(t.yaw)
        du, dv = W[:, 0] - t.x, W[:, 1] - t.y
        u, v = ct * du + st * dv, -st * du + ct * dv
        inside = (np.abs(u) < t.depth / 2 + TABLE_MARGIN) & (np.abs(v) < t.length / 2 + TABLE_MARGIN)
        W = W[~inside]
        if rows is not None:
            rows = rows[~inside]
    if len(W) < PERSON_MIN_PTS:
        return []
    cut = rows is not None and lidar is not None and len(lidar) > 0  # cut-off people can be judged
    lo = W[:, :2].min(0)
    ij = np.floor((W[:, :2] - lo) / PERSON_CELL).astype(int)
    g = np.zeros(ij.max(0) + 1, bool)
    g[ij[:, 0], ij[:, 1]] = True  # (occupied cells: a plain store, ~1.5 ms quicker than np.add.at's counts)
    lab, k = ndimage.label(g, structure=np.ones((3, 3)))
    pl = lab[ij[:, 0], ij[:, 1]]
    cam = np.array([x + c * camera_xy[0] - s * camera_xy[1], y + s * camera_xy[0] + c * camera_xy[1]])
    out, short = [], []
    for i, idx in _groups(pl, k):
        if len(idx) < (CUT_MIN_PART if cut else PERSON_MIN_PTS):
            continue
        q = W[idx]
        z0, z1 = np.quantile(q[:, 2], [0.02, 0.98])
        if len(q) < PERSON_MIN_PTS or z1 - z0 < PERSON_MIN_TALL or z1 < PERSON_MIN_TOP:
            if cut:
                short.append(i)  # maybe a part of someone the view cuts off (both legs of a person far out: below)
            continue
        if float(np.max(np.ptp(q[:, :2], axis=0))) > PERSON_MAX_WIDE:
            continue
        out.append((*_middle(q, cam), "whole"))
    if short:
        # cut off by the view's top: the short clumps within a cell of each other as one (a far person shows only
        # their legs, each its own clump); a body from near the floor up to the view's edge, its height from the LiDAR
        part = np.isin(lab, short)
        grp, n = ndimage.label(ndimage.binary_dilation(part, structure=np.ones((3, 3))), structure=np.ones((3, 3)))
        grp[~part] = 0
        Lb = np.asarray(lidar)
        for j, idx in _groups(grp[ij[:, 0], ij[:, 1]], n):
            if len(idx) < PERSON_MIN_PTS:
                continue
            q = W[idx]
            z0 = float(np.quantile(q[:, 2], 0.02))
            if (z0 > BODY_LOW + CUT_FLOOR_SLACK or not _cut_off(rows[idx])
                    or float(np.max(np.ptp(q[:, :2], axis=0))) > PERSON_MAX_WIDE):
                continue
            # the LiDAR points around it only (base frame: a disc over the clump's box, then to the map)
            mx, my = 0.5 * (q[:, 0].min() + q[:, 0].max()) - x, 0.5 * (q[:, 1].min() + q[:, 1].max()) - y
            bx, by = c * mx + s * my, -s * mx + c * my
            rad = 0.5 * float(np.hypot(*np.ptp(q[:, :2], axis=0))) + 2 * PERSON_CELL
            Lq = Lb[(Lb[:, 0] - bx) ** 2 + (Lb[:, 1] - by) ** 2 < rad * rad]
            lidar_xy = np.c_[x + c * Lq[:, 0] - s * Lq[:, 1], y + s * Lq[:, 0] + c * Lq[:, 1]]
            top = _lidar_top(lidar_xy, Lq[:, 2], grp == j, lo)
            if top is None or top > BODY_HIGH or top < PERSON_MIN_TOP or top - z0 < PERSON_MIN_TALL:
                continue
            out.append((*_middle(q, cam), "cut"))
    out.sort(key=lambda p: math.dist(p[:2], (x, y)))
    if kinds is not None:
        kinds[:] = [p[2] for p in out]
    return [(p[0], p[1]) for p in out]


def _groups(labels: np.ndarray, n: int):
    """(label, point indices) for labels 1..n (0: none), each label's points found once (a sort, not n scans)."""
    order = np.argsort(labels, kind="stable")
    ends = np.cumsum(np.bincount(labels, minlength=n + 1))
    for i in range(1, n + 1):
        if ends[i] > ends[i - 1]:
            yield i, order[ends[i - 1]:ends[i]]


def _middle(q: np.ndarray, cam: np.ndarray) -> Tuple[float, float]:
    torso = q[(q[:, 2] > 0.8) & (q[:, 2] < 1.5)]  # hips to chest: the middle a tracker follows, not the legs
    return body_middle(torso[:, :2] if len(torso) >= 10 else q[:, :2], cam)


def body_middle(xy: np.ndarray, origin: Sequence[float]) -> Tuple[float, float]:
    """A person's floor middle from the points a sensor at `origin` sees of their body (x, y): the points' median,
    pushed away from the sensor by how deep the body is behind what was seen -- FRONT_PUSH seen front-on (wide across
    the line of sight), SIDE_PUSH seen side-on (narrow), interpolated on the width between."""
    xy = np.asarray(xy, float)
    m = np.median(xy, axis=0)
    ray = m - np.asarray(origin, float)[:2]
    n = float(np.linalg.norm(ray))
    if n < 1e-6:
        return float(m[0]), float(m[1])
    u = ray / n
    across = (xy - m) @ np.array([-u[1], u[0]])
    w = float(np.quantile(across, 1 - WIDTH_Q) - np.quantile(across, WIDTH_Q)) if len(xy) >= 10 else None
    f = 0.5 if w is None else float(np.clip((w - SIDE_W) / (FRONT_W - SIDE_W), 0.0, 1.0))
    m = m + u * (SIDE_PUSH + f * (FRONT_PUSH - SIDE_PUSH))
    return float(m[0]), float(m[1])


def view_top(frames, ranges: Sequence[float] = (1.0, 2.0, 3.0, 4.0)) -> dict:
    """Where the head camera's view ends upward straight ahead: the camera's height over the floor, the top-centre
    pixel's ray (dz per m of floor distance), and the height that ray reaches at each floor distance `ranges` from
    base_link (m) -- a standing person there shows only up to it. From the frame's own joints, mounts and intrinsics."""
    from roplay.perception.camera import depth_reading
    from roplay.perception.eyes.scene import _Robot

    R = _Robot.get()
    rd = depth_reading(R.P, R.geo, "head_depth", frames.joints)
    h, w = np.asarray(frames.depths[0]).shape
    T = np.asarray(rd.T)
    d = T[:3, :3] @ rd.rays(np.array([w / 2.0]), np.array([0.0]))[0]
    slope = float(d[2] / max(math.hypot(d[0], d[1]), 1e-9))
    cz = float(T[2, 3]) + R.base_z
    return {"camera_z": round(cz, 3), "top_slope": round(slope, 3),
            "top_z_at": {r: round(cz + slope * max(0.0, r - float(T[0, 3])), 3) for r in ranges}}


def camera_floor_xy(frames) -> Tuple[float, float]:
    """The head colour camera's position over the floor, base frame (for the front-to-middle push)."""
    from roplay.perception.camera import depth_reading
    from roplay.perception.eyes.scene import _Robot

    R = _Robot.get()
    rd = depth_reading(R.P, R.geo, "head_depth", frames.joints)
    T = np.asarray(getattr(rd, "T", np.eye(4)))
    return float(T[0, 3]), float(T[1, 3])


def face_error(base: Pose, t: TableBox, spot: str, standoff: float) -> Tuple[float, float, float]:
    """How far a base pose is from working at `spot` of the TRUE table `t`: (along the face's normal - standoff, along
    the face from its middle, yaw off square), m / m / rad. The grader's numbers."""
    from roplay.runtime.navigation.places import table_spots

    want = table_spots(t, standoff)[spot]
    fx, fy = math.cos(want[2]), math.sin(want[2])  # the facing (into the face)
    dx, dy = base[0] - want[0], base[1] - want[1]
    return -(dx * fx + dy * fy), -dx * fy + dy * fx, wrap(base[2] - want[2])


HEAD_PITCH = "idx13_head_joint3"  # + = down (eyes/twin.LOOK_HEAD_PITCH)
PEOPLE_YAWS = (0.0, 0.6, -0.6)  # rad: ahead, then left and right (eyes/sweep.SIDE_YAWS: 34 deg overlap each way)


def people_look(robot, tables: Sequence[TableBox] = (), yaws: Sequence[float] = PEOPLE_YAWS,
                pitch: Optional[float] = None) -> Tuple[List[Tuple[float, float]], List]:
    """Look for people the way the social session does (head at its gaze pitch, greeting.GAZE_PITCH: a standing person
    whole in view), ahead first, then to each side until someone is seen; the head goes back where it was.
    Returns (people's floor points on the map, nearest first; the looks taken). `robot`: the twin (SimRobot)."""
    from roplay.perception.eyes.sweep import HEAD_VEL, HEAD_YAW, SETTLE_S, side_joints, twin_grab
    from roplay.social.greeting import GAZE_PITCH

    pitch = GAZE_PITCH if pitch is None else pitch
    q0 = [float(v) for v in robot.joint_positions([HEAD_YAW, HEAD_PITCH])]
    looks, found = [], []
    try:
        for y in yaws:
            y = side_joints({}, y, robot.profile)[HEAD_YAW]
            robot.move_joints([HEAD_YAW, HEAD_PITCH], [y, pitch], HEAD_VEL)
            robot.wait(SETTLE_S)
            f = twin_grab(robot, f"people_yaw{y:+.2f}")
            looks.append(f)
            found = people_seen(head_points(f)[0], tables, robot.base_pose(), camera_floor_xy(f))
            if found:
                break
    finally:
        robot.move_joints([HEAD_YAW, HEAD_PITCH], q0, HEAD_VEL)
        robot.wait(SETTLE_S)
    return found, looks
