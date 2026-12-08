"""Everything within the arm's reach that isn't the table, the bin, an item or the robot, for the twin.

    meas = to_tabletop(ov)                  # uses these: meas.table, meas.obstacles, meas.views
    rect = table_rect(view)                 # the table rectangle the twin gets (clipped to what was seen)
    boxes, note = scene_obstacles(view, meas, explained=idx)
    meas.views = [head_view(view)]          # what saw the space (sim/keepout.py keeps out of the rest)
    boxes, note = scene_obstacles(view, meas, explained=idx, more=side)   # + side looks (eyes/sweep.py)

Seen obstacles (`sim/tabletop.BoxMeas`, static, colliding like the table): depth points within REACH_M
of the robot that nothing else explains -- a wall or a pillar beside the table, things on the floor,
an item standing somewhere other than the table top, the part of a table the twin's rectangle leaves
out -- in SEEN_RES voxels (MIN_PTS points each, specks dropped), short vertical gaps closed, merged
into as few boxes as cover them (coarser voxels if they come to more than MAX_BOXES: the arm planner
checks every box). Points by the robot model at the look are the robot's own (cables, edges).

Unseen space (beside and behind the robot, under the table's edges) isn't geometry: the scene keeps
the view (`head_view`) and the rehearsal's gate keeps the robot out of what it didn't see
(roplay.sim.keepout). Assumed free (said in the note): the space behind what the camera saw (shadows
of walls, items, the robot's own arm), and depth holes.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

REACH_M = 1.3  # m, horizontally from the robot's centre: what the arms (with the torso) can get to
Z_TOP = 1.6  # m: and up to this height
FLOOR_Z = 0.03  # m: below this is the floor
SEEN_RES = 0.03  # m, voxels for seen obstacles
MIN_PTS = 3  # depth points in a seen voxel for it to count
# ... and the surface they cover (each point: its pixel's footprint at its range) at least this share of a
# voxel face: a real surface through a voxel covers about a face; a few junk readings don't (robot day 12-05:
# ~50 junk pixels at 0.6 m, 3 points a voxel, made a block in mid-air). A cable thinner than ~5 mm in mid-air
# (not on the table) can fall under it.
MIN_FACE_FRAC = 0.15
MIN_VOXELS = 3  # a seen blob smaller than this is a speck (flying pixels)
EXPLAIN_M = 0.02  # m: points this close to the table / bin / an item are theirs
ROBOT_CELL_M = 0.01  # m: a seen voxel within this of the robot's surface at the look is the robot's
ROBOT_NEAR = 0.04  # m: points this close to the robot model at the look are the robot (its edges, cables)
TALL = 0.30  # m above the table plane: a column with points this high is no table top (a wall, a pillar)
BELOW = 0.05  # m below the table plane: points here mean the table isn't there (the floor beyond its edge)
TABLE_CELL = 0.05  # m, grid for clipping the table rectangle
TABLE_CELL_PTS = 10  # points in a cell to call it no table
WORK_DEPTH = 0.6  # m from the near edge: the part of the table the clipping keeps first (the arms work there)
BORDER_PX = 40  # depth pixels this close to the image edge don't count as floor showing through
MAX_BOXES = 60  # more than this and the voxels coarsen (the arm planner checks every box: ~4 % more CPU at 37)


def head_view(view, source: str = "head"):
    """The look's head camera as a `ViewMeas` (the depth image is registered to the colour camera).
    source: "head" for the look ahead; a side look (eyes/sweep.py) names its head yaw."""
    from roplay.perception.eyes.scene import _Robot
    from roplay.sim.tabletop import ViewMeas

    cc = _Robot.get().P.cameras["head_color"]
    h, w = view.frames.color.shape[:2]
    return ViewMeas(T=np.asarray(view.T_color, float).round(6).tolist(), intrinsics=tuple(float(x) for x in cc.intrinsics),
                    size=(int(w), int(h)), joints={k: round(float(v), 5) for k, v in view.frames.joints.items()},
                    source=source)


# --- the table --------------------------------------------------------------------------------------
def table_rect(view) -> Optional[Dict]:
    """The table the twin gets: one rectangle, front edge at the surface's near edge (at the chassis
    when that edge wasn't seen), as big as fits in what was seen of the table -- no further than 1.2 m
    deep / 2.4 m long, and not over a column where something rises TALL above the plane (a wall, a
    pillar) or the floor shows BELOW it (past the table's edge). What it leaves out of a real table
    comes back as seen obstacles. None: no work surface.

    Computed once per view (kept on it, keyed on its cloud, surface and joints): tidy asks once per
    object (`on_twin_table`), find and to_tabletop again -- ~0.25 s each, 2.6 s of a 9 s look (12-05)."""
    key = (id(view.cloud), getattr(view.cloud, "shape", None), id(view.work_surface),
           tuple(sorted((getattr(getattr(view, "frames", None), "joints", None) or {}).items())))
    cached = getattr(view, "_table_rect", None)
    if cached is not None and cached[0] == key:
        return None if cached[1] is None else dict(cached[1])
    out = _table_rect(view)
    try:
        view._table_rect = (key, None if out is None else dict(out))
    except AttributeError:  # a view that takes no attributes: computed each time, as before
        pass
    return out


def _table_rect(view) -> Optional[Dict]:
    s = view.work_surface
    if s is None:
        return None
    poly = s.polygon
    near = float(s.near_x)
    if not s.near_edge_seen:  # below the view or behind the arms: the table may reach the robot
        from roplay.perception.eyes.scene import _Robot

        near = min(near, _Robot.get().chassis_front_x + 0.01)
    far = near + float(min(1.2, poly[:, 0].max() - near))
    ys = poly[:, 1]
    yc = float((ys.max() + ys.min()) / 2)
    half = float(min(2.4, ys.max() - ys.min())) / 2
    y0, y1 = yc - half, yc + half
    out = dict(near_x=near, far_x=far, y0=y0, y1=y1, height=float(s.height), near_edge_seen=bool(s.near_edge_seen),
               clipped="")
    P = view.cloud
    hgt = s.above(P)
    # a point BELOW the plane says "no table" where its camera ray crosses the plane, not under the
    # point itself: the floor seen just past the table's front edge lies under the table (12-08: the
    # robot stood ~9 cm further back, the floor showed past the front edge at x 0.6-0.8 m and the table
    # was clipped to a 0.4 m patch at the side -- every item on the rest of it was dropped)
    P = _below_at_crossing(P, hgt, s, _camera_origin(view))
    nx, ny = max(1, int(np.ceil((far - near) / TABLE_CELL))), max(1, int(np.ceil((y1 - y0) / TABLE_CELL)))
    # (from the seen near edge on: in front of it, when the twin's edge was moved to the chassis, the
    # floor may show -- that's the gap the twin fills, not a reason to cut the table)
    inside = (P[:, 0] >= max(near, float(s.near_x) + 0.02)) & (P[:, 0] < far) & (P[:, 1] >= y0) & (P[:, 1] < y1)
    # a wall / pillar: a column of points from near the table plane up past TALL (floating specks -- a
    # cable, the robot's own edges the self-filter left -- are no wall); the floor: points BELOW the plane
    tall, low, below = inside & (hgt > TALL), inside & (hgt > 0.02) & (hgt < TALL), inside & (hgt < -BELOW)
    px = getattr(view, "pixels", None)
    if px is not None and len(px) == len(P):  # the registered depth's outer rim reads through the table
        hh, ww = view.frames.color.shape[:2]  # (12-05 looks: a 30 px strip at the left edge, 40-56 cm low)
        below &= (px[:, 0] >= BORDER_PX) & (px[:, 0] < ww - BORDER_PX) & (px[:, 1] >= BORDER_PX) & \
            (px[:, 1] < hh - BORDER_PX)
    if tall.any():
        tree = robot_tree(view.frames.joints)
        if tree is not None:
            idx = np.flatnonzero(tall)
            tall[idx[tree.query(P[idx], distance_upper_bound=ROBOT_NEAR)[0] < ROBOT_NEAR]] = False

    def count(sel):
        i = np.clip(((P[sel, 0] - near) / TABLE_CELL).astype(int), 0, nx - 1)
        j = np.clip(((P[sel, 1] - y0) / TABLE_CELL).astype(int), 0, ny - 1)
        c = np.zeros((nx, ny), int)
        np.add.at(c, (i, j), 1)
        return c

    def grid(sel):
        return count(sel) >= TABLE_CELL_PTS

    # the floor through a cell counts only where it outnumbers the table seen in that cell: a few rays
    # at the image's edge (registration) read through a table that is plainly there (12-05 looks)
    nb, on = count(below), count(inside & (np.abs(hgt) < EXPLAIN_M))
    blocked = ((nb >= TABLE_CELL_PTS) & (nb > on)) | (grid(tall) & grid(low))
    if not blocked.any():
        return out
    # the rectangle from the front edge (rows 0..x1) between columns j0..j1 with nothing blocked that
    # keeps the most of the work area (the first WORK_DEPTH), then the most in all
    first = np.where(blocked.any(0), blocked.argmax(0), nx)  # per column: rows clear from the front
    work = max(1, int(round(WORK_DEPTH / TABLE_CELL)))
    best = (0.0, 0, ny, nx)
    for j0 in range(ny):
        depth = nx
        for j1 in range(j0, ny):
            depth = min(depth, int(first[j1]))
            if depth == 0:
                break
            area = (min(depth, work) * 1000 + depth) * (j1 - j0 + 1)
            if area > best[0]:
                best = (area, j0, j1 + 1, depth)
    _, j0, j1, d = best
    if best[0] == 0:
        return out
    nf, n0, n1 = min(far, near + d * TABLE_CELL), y0 + j0 * TABLE_CELL, min(y1, y0 + j1 * TABLE_CELL)
    what = [w for w, c in (("far", nf < far - 1e-6), ("right", n0 > y0 + 1e-6), ("left", n1 < y1 - 1e-6)) if c]
    out.update(far_x=nf, y0=n0, y1=n1, clipped=", ".join(what))
    return out


def _camera_origin(view) -> Optional[np.ndarray]:
    """The look's camera centre (floor frame): the depth camera's, else the colour camera's."""
    dc = getattr(view, "depth_cam", None)
    T = getattr(dc, "T", None) if dc is not None else None
    if T is None:
        T = getattr(view, "T_color", None)
    return None if T is None else np.asarray(T, float)[:3, 3]


def _below_at_crossing(P: np.ndarray, hgt: np.ndarray, s, origin: Optional[np.ndarray]) -> np.ndarray:
    """P with each point below the plane (by more than BELOW) moved, in x and y, to where its camera
    ray crosses the plane: that is the spot the point proves to be table-free. Others unchanged."""
    if origin is None:
        return P
    ho = float(s.above(origin[None])[0])
    idx = np.flatnonzero(hgt < -BELOW)
    if ho <= 0 or not len(idx):
        return P
    t = ho / (ho - hgt[idx])  # origin above, point below: 0 < t < 1
    Q = P.copy()
    Q[idx, :2] = origin[:2] + t[:, None] * (P[idx, :2] - origin[:2])
    return Q


# --- obstacles --------------------------------------------------------------------------------------
_SURF: Dict[int, List[Tuple[int, np.ndarray]]] = {}


_LAST_RP: Dict[str, Any] = {}  # the last robot_points / robot_tree, keyed on the model, joints and step


def _rp_key(joints: Dict[str, float], step: float) -> tuple:
    from roplay.perception.eyes.scene import _Robot

    return (id(_Robot.get().m), float(step), tuple(sorted((str(k), float(v)) for k, v in (joints or {}).items())))


def robot_points(joints: Dict[str, float], step: float = 0.02) -> np.ndarray:
    """Points on the robot's surface (every geom of its bodies, floor frame) at these joints. The last
    answer is kept: one look asks for the same joints several times (table_rect, tidy's on_robot, the
    obstacles: ~1.6 M points, ~0.1-0.3 s each). Treat the array as read-only."""
    key = _rp_key(joints, step)
    if _LAST_RP.get("key") != key:
        _LAST_RP.clear()
        _LAST_RP.update(key=key, points=_robot_points(joints, step))
    return _LAST_RP["points"]


def robot_tree(joints: Dict[str, float], step: float = 0.02):
    """A cKDTree of `robot_points(joints, step)`, or None (no points): built once per joints (~0.3 s on
    the Mac for 1.6 M points; table_rect, _unexplained and tidy's on_robot each built their own)."""
    rp = robot_points(joints, step)
    if "tree" not in _LAST_RP:
        from scipy.spatial import cKDTree

        # unbalanced, uncompacted: ~2x quicker to build (0.31 -> 0.15 s for 1.6 M points on the 5090 box), the
        # same exact query answers
        _LAST_RP["tree"] = cKDTree(rp, balanced_tree=False, compact_nodes=False) if len(rp) else None
    return _LAST_RP["tree"]


def _robot_points(joints: Dict[str, float], step: float = 0.02) -> np.ndarray:
    import mujoco

    from roplay.perception.eyes.scene import _Robot
    from roplay.perception.eyes.self_filter import _surface_points

    R = _Robot.get()
    m, d = R.m, R.d
    key = id(m)
    if key not in _SURF:
        pre = ("arm_", "gripper_", "body_", "head_", "base_link", "chassis")
        _SURF[key] = [(int(m.geom_bodyid[g]), _surface_points(m, g, step)) for g in range(m.ngeom)
                      if m.body(m.geom_bodyid[g]).name.startswith(pre)]
    d.qpos[:] = m.qpos0
    for n, v in joints.items():
        try:
            d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
        except KeyError:
            pass
    mujoco.mj_kinematics(m, d)
    pts = [p @ d.xmat[b].reshape(3, 3).T + d.xpos[b] for b, p in _SURF[key] if len(p)]
    out = np.concatenate(pts) if pts else np.zeros((0, 3))
    out[:, 2] += R.base_z
    return out


def merge_boxes(grid: np.ndarray) -> List[Tuple[int, int, int, int, int, int]]:
    """Cover the filled cells of a 3-D bool grid with boxes (i0, j0, k0, i1, j1, k1), exclusive ends:
    greedy -- grow along x, then y, then z while every cell is filled and not yet covered."""
    g = grid.copy()
    nx, ny, nz = g.shape
    out = []
    for k, j, i in zip(*np.nonzero(g.transpose(2, 1, 0))):
        if not g[i, j, k]:
            continue
        i1 = i + 1
        while i1 < nx and g[i1, j, k]:
            i1 += 1
        j1 = j + 1
        while j1 < ny and g[i:i1, j1, k].all():
            j1 += 1
        k1 = k + 1
        while k1 < nz and g[i:i1, j:j1, k1].all():
            k1 += 1
        g[i:i1, j:j1, k:k1] = False
        out.append((int(i), int(j), int(k), int(i1), int(j1), int(k1)))
    return out


def _boxes(cells: np.ndarray, lo: np.ndarray, res: float):
    from roplay.sim.tabletop import BoxMeas

    out = []
    for n, (i0, j0, k0, i1, j1, k1) in enumerate(merge_boxes(cells)):
        a = lo + np.array([i0, j0, k0]) * res
        b = lo + np.array([i1, j1, k1]) * res
        c, sz = (a + b) / 2, b - a
        out.append(BoxMeas(name=f"seen_{n}", x=round(float(c[0]), 4), y=round(float(c[1]), 4), z=round(float(c[2]), 4),
                           size=(round(float(sz[0]), 4), round(float(sz[1]), 4), round(float(sz[2]), 4))))
    return out


def _in_box(P: np.ndarray, c, half, yaw: float = 0.0) -> np.ndarray:
    ca, sa = np.cos(yaw), np.sin(yaw)
    dx, dy = P[:, 0] - c[0], P[:, 1] - c[1]
    u, v = ca * dx + sa * dy, -sa * dx + ca * dy
    return (np.abs(u) <= half[0]) & (np.abs(v) <= half[1]) & (np.abs(P[:, 2] - c[2]) <= half[2])


def explained_by(meas, P: np.ndarray, margin: float = EXPLAIN_M) -> np.ndarray:
    """Points that the scene's table, bin or items account for (within `margin`)."""
    t = meas.table
    hit = (P[:, 0] >= t.near_x - margin) & (P[:, 0] <= t.near_x + t.depth + margin) & \
        (np.abs(P[:, 1] - t.y) <= t.length / 2 + margin) & (P[:, 2] <= t.height + 0.015)
    b = meas.bin
    hit |= _in_box(P, (b.x, b.y, b.z + b.size[2] / 2), [b.size[0] / 2 + margin, b.size[1] / 2 + margin,
                                                        b.size[2] / 2 + margin], b.yaw)
    for it in meas.items:
        h = it.dims[1] if it.shape == "cylinder" else it.dims[2]
        zc = t.height + h / 2
        if it.shape == "cylinder":
            hit |= (np.hypot(P[:, 0] - it.x, P[:, 1] - it.y) <= it.dims[0] + margin) & \
                (np.abs(P[:, 2] - zc) <= h / 2 + margin)
        elif it.shape == "superquadric" and it.roundness:  # its own solid, not its bounding box's corners
            from roplay.sim.superquadric import inside_outside, item_frame

            half = [it.dims[0] / 2 + margin, it.dims[1] / 2 + margin, h / 2 + margin]
            hit |= inside_outside(item_frame(P, (it.x, it.y, zc), it.yaw), half, *it.roundness) <= 1.0
        else:
            hit |= _in_box(P, (it.x, it.y, zc), [it.dims[0] / 2 + margin, it.dims[1] / 2 + margin, h / 2 + margin],
                           it.yaw)
    return hit


def _unexplained(view, meas, explained: Optional[np.ndarray]) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, int]:
    """One look's points within reach that nothing in `meas` explains, with the robot cut out:
    (points, their pixel areas or None, the robot's surface points at that look, points cut as the robot)."""
    P = view.cloud
    keep = (P[:, 2] > FLOOR_Z) & (P[:, 2] < Z_TOP) & (np.hypot(P[:, 0], P[:, 1]) < REACH_M)
    if explained is not None and len(explained):
        keep[np.asarray(explained, int)] = False
    keep &= ~explained_by(meas, P)
    keep &= ~_among_holes(view, len(P))
    Q = P[keep]
    n_robot = 0
    rp = robot_points(view.frames.joints)
    area = _pixel_area(view, Q)
    if len(rp) and len(Q):
        near_robot = robot_tree(view.frames.joints).query(Q, distance_upper_bound=ROBOT_NEAR)[0] < ROBOT_NEAR
        n_robot = int(near_robot.sum())
        Q = Q[~near_robot]
        area = None if area is None else area[~near_robot]
    return Q, area, rp, n_robot


def scene_obstacles(view, meas, explained: Optional[np.ndarray] = None, more: Sequence = ()) -> Tuple[list, Dict]:
    """Seen obstacles within reach as boxes (BoxMeas), and a note for the receipt. explained: cloud
    indices of the objects handed over (their own shapes go in instead). more: other looks of the same
    scene (the head turned to the side: eyes/sweep.py), their clouds in the same floor frame; what they
    see that the table, bin and items don't explain joins the obstacles (one voxel grid for all)."""
    Q, area, rp, n_robot = _unexplained(view, meas, explained)
    parts = [(Q, area)]
    robots = [rp]
    for v in more:
        q, a, r, n = _unexplained(v, meas, None)
        parts.append((q, a))
        robots.append(r)
        n_robot += n
    if len(parts) > 1:
        Q = np.concatenate([q for q, _ in parts])
        area = None if any(a is None for _, a in parts) else np.concatenate([a for _, a in parts])
        rp = np.concatenate([r for r in robots if len(r)]) if any(len(r) for r in robots) else rp
    res = SEEN_RES
    boxes: list = []
    for _ in range(4):  # coarser until the boxes are few enough for the planner
        boxes = _seen_boxes(Q, res, plane=float(meas.table.height), robot=rp, area=area)
        if len(boxes) <= MAX_BOXES:
            break
        res *= 1.4
    note: Dict = {"reach_m": REACH_M, "points_unexplained": int(len(Q)), "points_robot_residual": n_robot,
                  "seen_boxes": len(boxes), "seen_res_m": round(res, 3), "looks": 1 + len(more),
                  "assumed_free": "space behind what the camera saw (shadows of walls, items, the robot's arms) "
                                  "and depth holes"}
    return boxes, note


def _among_holes(view, n: int) -> np.ndarray:
    """Cloud points read among sensor holes (scene.hole_pixels): not trusted as obstacles. Only here: an
    item's own outline sits by holes too, and its measurement keeps those points (a can read 1 cm thin)."""
    from roplay.perception.eyes.scene import hole_pixels

    px = getattr(view, "pixels", None)
    fr = getattr(view, "frames", None)
    if px is None or fr is None or len(px) != n or not hasattr(fr, "depth_median"):
        return np.zeros(n, bool)
    depth = np.asarray(fr.depth_median(), float)
    cam = getattr(view, "depth_cam", None)
    bad = hole_pixels(depth * float(getattr(cam, "scale", None) or 0.001))
    u = np.clip(np.asarray(px[:, 0], int), 0, bad.shape[1] - 1)
    v = np.clip(np.asarray(px[:, 1], int), 0, bad.shape[0] - 1)
    return bad[v, u]


def _pixel_area(view, Q: np.ndarray) -> Optional[np.ndarray]:
    """Each point's pixel footprint (m^2) at its range from the depth camera, or None (no camera)."""
    cam = getattr(view, "depth_cam", None)
    if cam is None or not len(Q):
        return None
    fx, fy = float(cam.intrinsics[0]), float(cam.intrinsics[1])
    r = np.linalg.norm(Q - np.asarray(cam.T, float)[:3, 3], axis=1)
    return (r / fx) * (r / fy)


def _seen_boxes(Q: np.ndarray, res: float, plane: Optional[float] = None, robot: Optional[np.ndarray] = None,
                area: Optional[np.ndarray] = None) -> list:
    """Voxels -> boxes. plane: the table's height -- points on it (a part of the table the twin's
    rectangle left out) go in as one flat layer whose top is the table top (not two noisy layers).
    robot: the robot's surface points at the look: a voxel the robot itself reaches into (within
    ROBOT_CELL_M) is the robot -- the self-filter's leftovers just past ROBOT_NEAR, which a coarse
    voxel grows over the hand (robot day 12-05: an 8 cm cell on the parked left fingers made every
    rehearsal start "in contact")."""
    if not len(Q):
        return []
    Q = Q.copy()
    lo = np.floor(Q.min(0) / res) * res
    if plane is not None:
        on = np.abs(Q[:, 2] - plane) < 0.015
        Q[on, 2] = plane - 1e-3
        lo[2] = plane - np.ceil((plane - Q[:, 2].min()) / res) * res  # a voxel boundary at the table top
    ijk = np.floor((Q - lo) / res).astype(int)
    shape = ijk.max(0) + 1
    cnt = np.zeros(shape, int)
    np.add.at(cnt, tuple(ijk.T), 1)
    g = cnt >= MIN_PTS
    if area is not None:  # the surface the points cover, not just how many (see MIN_FACE_FRAC)
        cov = np.zeros(shape, float)
        np.add.at(cov, tuple(ijk.T), area)
        g &= cov >= MIN_FACE_FRAC * res * res
    lab, n = ndimage.label(g, structure=np.ones((3, 3, 3)))
    if n:
        sizes = ndimage.sum(g, lab, index=np.arange(1, n + 1))
        g &= np.isin(lab, np.flatnonzero(sizes >= MIN_VOXELS) + 1)
    # close short vertical gaps (a wall's face with a stripe of missing depth)
    g = ndimage.binary_closing(g, structure=np.ones((1, 1, 3), bool)) | g
    if robot is not None and len(robot):
        # only the robot's points that can land in the grid (the same cells cleared; 1.6 M points -> the few
        # by the seen obstacles: ~0.15 s a call less)
        hi = lo + np.array(g.shape) * res
        robot = robot[((robot >= lo - ROBOT_CELL_M) & (robot < hi + ROBOT_CELL_M)).all(1)]
        # the cell of each point moved by every corner offset (+-ROBOT_CELL_M on each axis): the two cell
        # indices per axis once, then their 8 combinations (the same arithmetic per element as offsetting
        # whole points 8 times, ~3x less work: ~0.1 s a look on the 5090 box)
        per_axis = [[np.floor((robot[:, a] + s * ROBOT_CELL_M - lo[a]) / res).astype(int) for s in (-1.0, 1.0)]
                    for a in range(3)]
        okax = [[(c >= 0) & (c < g.shape[a]) for c in per_axis[a]] for a in range(3)]
        for sa in (0, 1):
            for sb in (0, 1):
                for sc in (0, 1):
                    ok = okax[0][sa] & okax[1][sb] & okax[2][sc]
                    g[per_axis[0][sa][ok], per_axis[1][sb][ok], per_axis[2][sc][ok]] = False
    return _boxes(g, lo, res)
