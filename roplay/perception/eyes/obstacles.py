"""Everything within the arm's reach that isn't the table, the bin, an item or the robot, for the twin.

    meas = to_tabletop(ov)                  # uses these: meas.table, meas.obstacles, meas.views
    rect = table_rect(view)                 # the table rectangle the twin gets (clipped to what was seen)
    boxes, note = scene_obstacles(view, meas, explained=idx)
    meas.views = [head_view(view)]          # what saw the space (sim/keepout.py keeps out of the rest)

Seen obstacles (`sim/tabletop.BoxMeas`, static, colliding like the table): depth points within REACH_M
of the robot that nothing else explains -- a wall or a pillar beside the table, things on the floor,
an item standing somewhere other than the table top, the part of a table the twin's rectangle leaves
out -- in SEEN_RES voxels (MIN_PTS points each, specks dropped), short vertical gaps closed, merged
into as few boxes as cover them. More than MAX_BOXES (the arm planner checks every box) and the voxels
are pooled into blocks: what counts as seen is decided once, at SEEN_RES, and coarser only grows it.
Points by the robot model at the look are the robot's own (cables, edges).

Unseen space (beside and behind the robot, under the table's edges) isn't geometry: the scene keeps
the view (`head_view`) and the rehearsal's gate keeps the robot out of what it didn't see
(roplay.sim.keepout). Assumed free (said in the note): the space behind what the camera saw (shadows
of walls, items, the robot's own arm), and depth holes.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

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
BORDER_MAX = 0.1  # of the image's width / height: the most a border without depth takes off the view
MAX_BOXES = 60  # more than this and the voxels coarsen (the arm planner checks every box: ~4 % more CPU at 37)
POOL_MAX = 4  # ... into blocks of up to this many SEEN_RES voxels a side (each axis on its own)


def head_view(view):
    """The look's head camera as a `ViewMeas`: the camera that read the depth (registered: on the colour
    camera's grid, at its pose with the depth's own correction), without the image borders where the
    depth read nothing at all -- the registered depth doesn't reach the colour image's edges (robot
    looks 11-30 / 12-04: 10-15 columns each side, the top row, the bottom 5), and what no pixel read
    wasn't seen (up to BORDER_MAX of the image: a bigger empty band is the scene, a depth hole)."""
    from roplay.sim.tabletop import ViewMeas

    cam = getattr(view, "depth_cam", None)
    if cam is not None:
        T, intr = cam.T, cam.intrinsics
    else:
        from roplay.perception.eyes.scene import _Robot

        T, intr = view.T_color, _Robot.get().P.cameras["head_color"].intrinsics
    h, w = view.frames.color.shape[:2]
    u0, v0, u1, v1 = 0, 0, w, h
    read = getattr(view.frames, "depth_median", None)
    read = None if read is None else np.asarray(read()) > 0
    if read is not None and read.any():
        h, w = read.shape
        cols, rows = np.flatnonzero(read.any(0)), np.flatnonzero(read.any(1))
        mu, mv = int(BORDER_MAX * w), int(BORDER_MAX * h)
        u0, u1 = min(int(cols[0]), mu), max(int(cols[-1]) + 1, w - mu)
        v0, v1 = min(int(rows[0]), mv), max(int(rows[-1]) + 1, h - mv)
    fx, fy, cx, cy = (float(x) for x in intr)
    return ViewMeas(T=np.asarray(T, float).round(6).tolist(), intrinsics=(fx, fy, cx - u0, cy - v0),
                    size=(int(u1 - u0), int(v1 - v0)), joints={k: round(float(v), 5) for k, v in view.frames.joints.items()},
                    source="head")


# --- the table --------------------------------------------------------------------------------------
def table_rect(view) -> Optional[Dict]:
    """The table the twin gets: one rectangle, front edge at the surface's near edge (at the chassis
    when that edge wasn't seen), as big as fits in what was seen of the table -- no further than 1.2 m
    deep / 2.4 m long, and not over a column where something rises TALL above the plane (a wall, a
    pillar) or the floor shows BELOW it (past the table's edge; not the floor under the table, seen in
    past its front). What it leaves out of a real table comes back as seen obstacles. None: no work
    surface."""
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
    nx, ny = max(1, int(np.ceil((far - near) / TABLE_CELL))), max(1, int(np.ceil((y1 - y0) / TABLE_CELL)))
    # (from the seen near edge on: in front of it, when the twin's edge was moved to the chassis, the
    # floor may show -- that's the gap the twin fills, not a reason to cut the table)
    inside = (P[:, 0] >= max(near, float(s.near_x) + 0.02)) & (P[:, 0] < far) & (P[:, 1] >= y0) & (P[:, 1] < y1)
    # a wall / pillar: a column of points from near the table plane up past TALL (floating specks -- a
    # cable, the robot's own edges the self-filter left -- are no wall); the floor: points BELOW the plane
    tall, low, below = inside & (hgt > TALL), inside & (hgt > 0.02) & (hgt < TALL), inside & (hgt < -BELOW)
    if below.any():
        # ... that the camera saw down through the plane right there. It also sees the floor UNDER the
        # table, in past a seen near edge (or a side): those rays came through the plane outside the
        # rectangle and say nothing about the table over them (robot snap 11-30: the table's front 40 cm
        # was "no table", and the twin's table a patch off to the side with every item "past the table")
        eye = np.asarray(getattr(getattr(view, "depth_cam", None), "T", view.T_color), float)[:3, 3]
        he = float(np.ravel(s.above(eye[None]))[0])
        if he > 0:
            idx = np.flatnonzero(below)
            X = eye + (P[idx] - eye) * (he / (he - hgt[idx]))[:, None]  # where each ray met the plane
            below[idx[(X[:, 0] < max(near, float(s.near_x))) | (X[:, 0] >= far) | (X[:, 1] < y0) | (X[:, 1] >= y1)]] = False
    if tall.any():
        from scipy.spatial import cKDTree

        rp = robot_points(view.frames.joints)
        if len(rp):
            idx = np.flatnonzero(tall)
            tall[idx[cKDTree(rp).query(P[idx], distance_upper_bound=ROBOT_NEAR)[0] < ROBOT_NEAR]] = False

    def grid(sel):
        i = np.clip(((P[sel, 0] - near) / TABLE_CELL).astype(int), 0, nx - 1)
        j = np.clip(((P[sel, 1] - y0) / TABLE_CELL).astype(int), 0, ny - 1)
        c = np.zeros((nx, ny), int)
        np.add.at(c, (i, j), 1)
        return c >= TABLE_CELL_PTS

    blocked = grid(below) | (grid(tall) & grid(low))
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


# --- obstacles --------------------------------------------------------------------------------------
_SURF: Dict[int, List[Tuple[int, np.ndarray]]] = {}


def robot_points(joints: Dict[str, float], step: float = 0.02) -> np.ndarray:
    """Points on the robot's surface (every geom of its bodies, floor frame) at these joints."""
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
    # (the model's world IS the floor frame: it stands on its wheels at z = 0, base_link at base_z. Adding
    # base_z again put the robot 41 mm too high: things just above a hand were taken as the robot)
    return np.concatenate(pts) if pts else np.zeros((0, 3))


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
        else:
            hit |= _in_box(P, (it.x, it.y, zc), [it.dims[0] / 2 + margin, it.dims[1] / 2 + margin, h / 2 + margin],
                           it.yaw)
    return hit


def scene_obstacles(view, meas, explained: Optional[np.ndarray] = None) -> Tuple[list, Dict]:
    """Seen obstacles within reach as boxes (BoxMeas), and a note for the receipt. explained: cloud
    indices of the objects handed over (their own shapes go in instead)."""
    from scipy.spatial import cKDTree

    P = view.cloud
    keep = (P[:, 2] > FLOOR_Z) & (P[:, 2] < Z_TOP) & (np.hypot(P[:, 0], P[:, 1]) < REACH_M)
    if explained is not None and len(explained):
        keep[np.asarray(explained, int)] = False
    keep &= ~explained_by(meas, P)
    Q, trusted = P[keep], ~_among_holes(view, len(P))[keep]
    n_robot = 0
    rp = robot_points(view.frames.joints)
    area = _pixel_area(view, Q)
    if len(rp) and len(Q):
        near_robot = cKDTree(rp).query(Q, distance_upper_bound=ROBOT_NEAR)[0] < ROBOT_NEAR
        n_robot = int(near_robot.sum())
        Q, trusted = Q[~near_robot], trusted[~near_robot]
        area = None if area is None else area[~near_robot]
    cells = _seen_cells(Q, plane=float(meas.table.height), robot=rp, area=area, trusted=trusted)
    boxes, pool = _few_boxes(cells)
    note: Dict = {"reach_m": REACH_M, "points_unexplained": int(len(Q)), "points_robot_residual": n_robot,
                  "points_among_holes": int((~trusted).sum()), "seen_boxes": len(boxes),
                  "seen_res_m": [round(SEEN_RES * f, 3) for f in pool],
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


def _seen_cells(Q: np.ndarray, plane: Optional[float] = None, robot: Optional[np.ndarray] = None,
                area: Optional[np.ndarray] = None, trusted: Optional[np.ndarray] = None):
    """The SEEN_RES voxels that are seen obstacles, decided once: (cells, by_robot, lo, k_plane), or None
    (nothing). plane: the table's height -- points on it (a part of the table the twin's rectangle left
    out) go in as one flat layer whose top is the table top (not two noisy layers); k_plane: the first
    layer above it. trusted: the points not read among sensor holes -- a voxel needs MIN_PTS of them, and
    the surface ALL its points cover is what MIN_FACE_FRAC asks of (a dark wall read between holes is
    still a wall: dropping its hole-side points first left it under the face share, and the bin's wall
    was gone from a real look). by_robot: the voxels the robot's surface at the look reaches into
    (within ROBOT_CELL_M): the robot's own -- the self-filter's leftovers just past ROBOT_NEAR."""
    if not len(Q):
        return None
    res = SEEN_RES
    Q = Q.copy()
    lo = np.floor(Q.min(0) / res) * res
    k_plane = 0
    if plane is not None:
        on = np.abs(Q[:, 2] - plane) < 0.015
        Q[on, 2] = plane - 1e-3
        k_plane = int(np.ceil((plane - Q[:, 2].min()) / res))
        lo[2] = plane - k_plane * res  # a voxel boundary at the table top
    ijk = np.floor((Q - lo) / res).astype(int)
    shape = ijk.max(0) + 1
    cnt = np.zeros(shape, int)
    np.add.at(cnt, tuple((ijk if trusted is None else ijk[trusted]).T), 1)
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
    by_robot = np.zeros(g.shape, bool)
    if robot is not None and len(robot):
        for d in np.array(np.meshgrid(*[[-ROBOT_CELL_M, ROBOT_CELL_M]] * 3)).T.reshape(-1, 3):
            rc = np.floor((robot + d - lo) / res).astype(int)
            ok = ((rc >= 0) & (rc < np.array(g.shape))).all(1)
            by_robot[tuple(rc[ok].T)] = True
    return g & ~by_robot, by_robot, lo, k_plane


def _pooled(cells, pool: Tuple[int, int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """The seen voxels with `pool` (x, y, z) of them to a block, as (voxel grid, its corner): a block is
    filled when any of its voxels is, so coarser only ever grows what was seen (deciding again on a
    coarse grid dropped a can-sized thing as a speck, and a thin wall under the face share). The blocks
    the robot reaches into stay voxels, without the robot's own: a coarse block is never grown over a
    hand (robot day 12-05: an 8 cm cell on the parked left fingers made every rehearsal start "in
    contact"), and what stands by the hand stays. Blocks have an edge at the table top (the flat
    layer's top is the table's)."""
    g, by_robot, lo, k_plane = cells
    f = np.array(pool, int)
    if (f == 1).all():
        return g, lo
    front = np.array([0, 0, (-k_plane) % f[2]])
    back = (-(np.array(g.shape) + front)) % f
    pad = list(zip(front, back))
    g, by_robot = np.pad(g, pad), np.pad(by_robot, pad)

    def blocks(a):
        n = np.array(a.shape) // f
        b = a.reshape(n[0], f[0], n[1], f[1], n[2], f[2]).any((1, 3, 5))
        return b.repeat(f[0], 0).repeat(f[1], 1).repeat(f[2], 2)

    return np.where(blocks(by_robot), g, blocks(g)), lo - front * SEEN_RES


def _few_boxes(cells, max_boxes: int = MAX_BOXES) -> Tuple[list, Tuple[int, int, int]]:
    """Boxes over the seen voxels, at most `max_boxes` if blocks of up to POOL_MAX a side get there: of
    the poolings that do, the one that blocks the least space (a wall wants long blocks along itself, not
    cubes); none does: the one with the fewest boxes. -> (boxes, the pooling)."""
    if cells is None:
        return [], (1, 1, 1)
    best = None
    for pool in sorted(np.ndindex(POOL_MAX, POOL_MAX, POOL_MAX), key=sum):
        pool = tuple(int(i) + 1 for i in pool)
        g, lo = _pooled(cells, pool)
        n = len(merge_boxes(g))
        if pool == (1, 1, 1) and n <= max_boxes:
            return _boxes(g, lo, SEEN_RES), pool
        key = (n > max_boxes, int(g.sum()) if n <= max_boxes else n)
        if best is None or key < best[0]:
            best = (key, g, lo, pool)
    _, g, lo, pool = best
    return _boxes(g, lo, SEEN_RES), pool


def _seen_boxes(Q: np.ndarray, pool: int = 1, plane: Optional[float] = None, robot: Optional[np.ndarray] = None,
                area: Optional[np.ndarray] = None, trusted: Optional[np.ndarray] = None) -> list:
    """Points -> boxes, `pool` voxels to a block on every axis (`_seen_cells`, `_pooled`)."""
    cells = _seen_cells(Q, plane=plane, robot=robot, area=area, trusted=trusted)
    return [] if cells is None else _boxes(*_pooled(cells, (pool, pool, pool)), SEEN_RES)
