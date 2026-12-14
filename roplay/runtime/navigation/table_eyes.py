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


def head_points(frames, max_range: float = PEOPLE_RANGE, stride: int = PEOPLE_STRIDE) -> Tuple[np.ndarray, np.ndarray]:
    """A look's head depth as floor-frame points (base_link x / y, z over the floor) and their depth pixels (u, v),
    out to `max_range`. `frames`: perception.eyes.scene.HeadFrames (twin or robot)."""
    from roplay.perception.camera import depth_reading
    from roplay.perception.eyes.scene import _Robot

    R = _Robot.get()
    depth = np.asarray(frames.depths[0])
    rd = depth_reading(R.P, R.geo, "head_depth", frames.joints)
    full = np.zeros(depth.shape, bool)
    full[::stride, ::stride] = True
    p, uv = rd.points(depth, full, max_range=max_range)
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


def people_seen(pts: np.ndarray, tables: Sequence[TableBox] = (), robot_pose: Pose = (0.0, 0.0, 0.0),
                camera_xy: Tuple[float, float] = (0.0, 0.0)) -> List[Tuple[float, float]]:
    """People's floor points (map frame) among floor-frame head points (`head_points`), nearest first. `tables` (map
    frame) are left out; `camera_xy`: the head camera over the floor (base frame) for the front-to-middle push."""
    x, y, th = robot_pose
    c, s = math.cos(th), math.sin(th)
    keep = (pts[:, 2] > BODY_LOW) & (pts[:, 2] < BODY_HIGH) & (np.hypot(pts[:, 0], pts[:, 1]) > ROBOT_KEEP_OUT)
    P = pts[keep]
    if len(P) < PERSON_MIN_PTS:
        return []
    W = np.c_[x + c * P[:, 0] - s * P[:, 1], y + s * P[:, 0] + c * P[:, 1], P[:, 2]]  # map frame
    for t in tables:
        ct, st = math.cos(t.yaw), math.sin(t.yaw)
        du, dv = W[:, 0] - t.x, W[:, 1] - t.y
        u, v = ct * du + st * dv, -st * du + ct * dv
        inside = (np.abs(u) < t.depth / 2 + TABLE_MARGIN) & (np.abs(v) < t.length / 2 + TABLE_MARGIN)
        W = W[~inside]
    if len(W) < PERSON_MIN_PTS:
        return []
    lo = W[:, :2].min(0)
    ij = np.floor((W[:, :2] - lo) / PERSON_CELL).astype(int)
    g = np.zeros(ij.max(0) + 1, np.int32)
    np.add.at(g, tuple(ij.T), 1)
    lab, k = ndimage.label(g > 0, structure=np.ones((3, 3)))
    pl = lab[tuple(ij.T)]
    cam = np.array([x + c * camera_xy[0] - s * camera_xy[1], y + s * camera_xy[0] + c * camera_xy[1]])
    out = []
    for i in range(1, k + 1):
        q = W[pl == i]
        if len(q) < PERSON_MIN_PTS:
            continue
        z0, z1 = np.quantile(q[:, 2], [0.02, 0.98])
        if z1 - z0 < PERSON_MIN_TALL or z1 < PERSON_MIN_TOP or float(np.max(np.ptp(q[:, :2], axis=0))) > PERSON_MAX_WIDE:
            continue
        torso = q[(q[:, 2] > 0.8) & (q[:, 2] < 1.5)]  # hips to chest: the middle a tracker follows, not the legs
        out.append(body_middle(torso[:, :2] if len(torso) >= 10 else q[:, :2], cam))
    return sorted(out, key=lambda p: math.dist(p, (x, y)))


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
