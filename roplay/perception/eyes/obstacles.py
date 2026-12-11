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

import logging
import math

log = logging.getLogger(__name__)

REACH_M = 1.3  # m, horizontally from the robot's centre: the least radius seen obstacles are kept in; the arms'
#                own (shoulder + straight arm + lean, from the model: `reach_radius`) when that is more (EYE-12)
Z_TOP = 1.6  # m: and up to this height
FLOOR_Z = 0.03  # m: below this is the floor (no floor plane seen); with one, its height + FLOOR_BAND (EYE-13)
FLOOR_BAND = 0.03  # m over the fitted floor plane (or 4 x its noise, if more): the floor's own readings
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
# ... but only a column that is structure (EYE-01): one reaching the rectangle's border (a wall, a pillar beside
# the table) or wider than ITEM_COLUMN_M; a lone narrow column inside the table is a tall item (a 2 L bottle, a
# cereal box) or an arm over it, and cuts nothing (said in the rect's `columns`)
ITEM_COLUMN_M = 0.15  # m: the widest tall thing the table may hold (above the widest gripper opening, 0.12 m)
BELOW = 0.05  # m below the table plane: points here mean the table isn't there (the floor beyond its edge). The
#               least band (12-08 fixture: the floor 0.77 m down; a table's apron / lip within 5 cm): with a noisy
#               plane it widens to BELOW_K x the plane's noise at each point's range (EYE-02)
BELOW_K = 6.0
FLOOR_ISLAND_M = 0.10  # m: a patch of floor evidence this small, touching no border of the rectangle, is read through
#                        something on the table (a clear stand), not the floor past an edge
BELOW_FLOOR_JUNK = 0.10  # m under the floor's own band: no reading is that far under the floor -- junk, not floor
TABLE_CELL = 0.05  # m, grid for clipping the table rectangle
TABLE_CELL_PTS = 10  # points in a cell to call it no table (or a column): the most asked of a cell ...
TABLE_CELL_SHARE = 0.10  # ... else this share of the rays the cell gets at its range (EYE-04: at ~1.5 m a 5 cm cell
#                          gets ~100 rays, the old 10; further, fewer), never under TABLE_CELL_MIN
TABLE_CELL_MIN = 4
WORK_DEPTH = 0.6  # m from the near edge: of two clear rectangles keeping as many candidate regions, the one keeping
#                   more of this first stretch (the arms work there), then more in all (EYE-06: regions first)
EDGE_INSIDE_M = 0.02  # m past the seen near edge before anything can block (the edge's own mixed readings, EYE-11)
MAX_TABLE_DEPTH = 1.2  # m: the twin's table is no deeper than this (EYE-08: a venue cap, one place) ...
MAX_TABLE_LENGTH = 2.4  # m: ... and no longer
CHASSIS_GAP_M = 0.01  # m: an unseen near edge brings the table to this in front of the chassis
BORDER_PX = 40  # depth pixels this close to the image edge don't count as floor showing through (the registered
#                 640x400 head depth's rim: a 30 px strip read 40-56 cm low on the 12-05 looks)
BORDER_MAX = 0.1  # of the image's width / height: the most a border without depth takes off the head view
MAX_BOXES = 60  # more than this and the voxels coarsen (the arm planner checks every box: ~4 % more CPU at 37)


def head_view(view, source: str = "head"):
    """The look's head camera as a `ViewMeas`: the camera that read the depth (registered: on the colour
    camera's grid, at its pose with the depth's own correction), without the image borders where the depth
    read nothing at all -- the registered depth doesn't reach the colour image's edges (robot looks 11-30 /
    12-04: 10-15 columns each side, the top row, the bottom 5), and what no pixel read wasn't seen (up to
    BORDER_MAX of the image: a bigger empty band is the scene, a depth hole). The rehearsal's gate keeps the
    robot out of what the view didn't see, so a smaller view is only stricter.
    source: "head" for the look ahead; a side look (eyes/sweep.py) names its head yaw."""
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
    if read is not None and read.ndim == 2 and read.any():
        h, w = read.shape
        cols, rows = np.flatnonzero(read.any(0)), np.flatnonzero(read.any(1))
        mu, mv = int(BORDER_MAX * w), int(BORDER_MAX * h)
        u0, u1 = min(int(cols[0]), mu), max(int(cols[-1]) + 1, w - mu)
        v0, v1 = min(int(rows[0]), mv), max(int(rows[-1]) + 1, h - mv)
    fx, fy, cx, cy = (float(x) for x in intr)
    return ViewMeas(T=np.asarray(T, float).round(6).tolist(), intrinsics=(fx, fy, cx - u0, cy - v0),
                    size=(int(u1 - u0), int(v1 - v0)), joints={k: round(float(v), 5) for k, v in view.frames.joints.items()},
                    source=source)


# --- the table --------------------------------------------------------------------------------------
# The rectangle is in the TABLE's own frame: the robot frame turned by `yaw` (rad, about +z, about the robot's
# origin), so near_x / far_x run along the table's depth and y0 / y1 along its length; with yaw 0 (square to the
# robot, or the near edge unseen) they are robot x / y, as before. rect_contains / rect_corners / rect_centre /
# table_meas_args convert.
#
# TableMeas.yaw (the field B2 adds to sim/tabletop.TableMeas; until then `handed_rect` gives the twin the table
# square to the robot, as before the yaw, and checks.py S2 says so): the twin table is `depth` along its own x and `length`
# along its own y, its own x = robot +x turned by `yaw` (rad, counter-clockwise seen from above), centred at
# robot-frame (near_x + depth / 2, y) -- so near_x is the centre's x less half the depth, not the nearest
# corner's x. yaw 0 = the table as it always was.
def table_rect(view, square: bool = False) -> Optional[Dict]:
    """The table the twin gets: one rectangle, front edge on the surface's near edge line (at the chassis when
    that edge wasn't seen), turned by the edge's yaw, as big as fits in what was seen of the table -- no further
    than MAX_TABLE_DEPTH deep / MAX_TABLE_LENGTH long, and not over a column of structure rising TALL above the
    plane (a wall, a pillar: one that reaches the rectangle's border or is wider than a thing on the table) or
    where the floor shows BELOW it (past the table's edge). Of the clear rectangles, the one keeping the most
    candidate regions, then the most of the first WORK_DEPTH. What it leaves out of a real table comes back as
    seen obstacles. None: no work surface.

    Keys: near_x, far_x, y0, y1 (table frame, see above), yaw, height, near_edge_seen, clipped ("far, right,
    left"), and what the self-checks read (checks.py S2): rule (how the floor was read), coverage (area share of
    the plane's seen inliers, within the caps, that the rectangle keeps), columns (tall columns: ignored as
    item-like, or cut the table over a candidate region), extended_m (near edge moved to the chassis by),
    border_masked (share of floor evidence the image-rim mask removed), below_m (the band used at the far end),
    cell_pts (min / max points a cell needed).

    square: the rectangle square to the robot (yaw 0, the near edge from the |y| < 0.3 m band), as the twin got
    it before the yaw: what `handed_rect` gives the twin while its TableMeas takes no yaw.

    Computed once per view (kept on it, keyed on its cloud, surface and joints): tidy asks once per
    object (`on_twin_table`), find and to_tabletop again -- ~0.25 s each, 2.6 s of a 9 s look (12-05)."""
    key = (id(view.cloud), getattr(view.cloud, "shape", None), id(view.work_surface),
           tuple(sorted((getattr(getattr(view, "frames", None), "joints", None) or {}).items())), bool(square))
    cache = getattr(view, "_table_rects", None)
    if cache is None:
        cache = {}
        try:
            view._table_rects = cache
        except AttributeError:  # a view that takes no attributes: computed each time, as before
            pass
    if key in cache:
        return None if cache[key] is None else dict(cache[key])
    out = _table_rect(view, square)
    cache.clear() if len(cache) > 4 else None
    cache[key] = None if out is None else dict(out)
    return out


def _turn(xy: np.ndarray, yaw: float) -> np.ndarray:
    """Robot-frame (x, y) -> the table frame (the robot frame turned by yaw)."""
    c, s = math.cos(yaw), math.sin(yaw)
    xy = np.atleast_2d(np.asarray(xy, float))
    return np.c_[xy[:, 0] * c + xy[:, 1] * s, -xy[:, 0] * s + xy[:, 1] * c]


def _unturn(uv: np.ndarray, yaw: float) -> np.ndarray:
    """Table-frame (u, v) -> robot frame."""
    return _turn(uv, -yaw)


def rect_contains(rect: Dict, x, y, margin: float = 0.0):
    """Do robot-frame (x, y) lie inside the rectangle (grown by margin)? Scalars -> bool, arrays -> bool array."""
    uv = _turn(np.c_[np.ravel(x), np.ravel(y)], float(rect.get("yaw", 0.0) or 0.0))
    ok = (uv[:, 0] >= rect["near_x"] - margin) & (uv[:, 0] <= rect["far_x"] + margin) & \
        (uv[:, 1] >= rect["y0"] - margin) & (uv[:, 1] <= rect["y1"] + margin)
    return bool(ok[0]) if np.ndim(x) == 0 else ok


def rect_corners(rect: Dict) -> np.ndarray:
    """(4, 2) robot-frame corners: near right, near left, far left, far right."""
    uv = np.array([[rect["near_x"], rect["y0"]], [rect["near_x"], rect["y1"]], [rect["far_x"], rect["y1"]],
                   [rect["far_x"], rect["y0"]]])
    return _unturn(uv, float(rect.get("yaw", 0.0) or 0.0))


def rect_centre(rect: Dict) -> Tuple[float, float]:
    c = _unturn(np.array([[(rect["near_x"] + rect["far_x"]) / 2, (rect["y0"] + rect["y1"]) / 2]]),
                float(rect.get("yaw", 0.0) or 0.0))[0]
    return float(c[0]), float(c[1])


def rect_area(rect: Dict) -> float:
    return max(0.0, rect["far_x"] - rect["near_x"]) * max(0.0, rect["y1"] - rect["y0"])


def twin_has_yaw() -> bool:
    """Does the twin's TableMeas take a yaw yet (B2: sim/tabletop.TableMeas.yaw)?"""
    from roplay.sim.tabletop import TableMeas

    return "yaw" in getattr(TableMeas, "model_fields", {})


def handed_rect(view, rect: Optional[Dict] = None) -> Optional[Dict]:
    """The rectangle the twin actually gets (and so what tidy and to_tabletop check items against): the table's
    own (`table_rect`) when it is square or the twin takes a yaw, else the square one (`table_rect(square=True)`:
    as the twin got it before the yaw, its ends off by the yaw -- said by checks.py S2), with `yaw_dropped`
    (deg) on it."""
    rect = table_rect(view) if rect is None else rect
    if rect is None or not float(rect.get("yaw", 0.0) or 0.0) or twin_has_yaw():
        return rect
    sq = table_rect(view, square=True)
    if sq is not None:
        sq["yaw_dropped"] = round(math.degrees(float(rect["yaw"])), 2)
    return sq


def table_meas_args(rect: Dict) -> Dict[str, float]:
    """TableMeas fields for a (handed) rectangle: near_x, depth, length, y (+ yaw when it has one, see above)."""
    depth, length = rect["far_x"] - rect["near_x"], rect["y1"] - rect["y0"]
    yaw = float(rect.get("yaw", 0.0) or 0.0)
    if not yaw:
        return dict(near_x=rect["near_x"], depth=depth, length=length, y=(rect["y0"] + rect["y1"]) / 2)
    cx, cy = rect_centre(rect)
    return dict(near_x=cx - depth / 2, depth=depth, length=length, y=cy, yaw=yaw)


def in_table_meas(t, P: np.ndarray, margin: float = 0.0) -> np.ndarray:
    """Points (N, >= 2) over a TableMeas `t`'s footprint (grown by margin), its yaw if it has one."""
    yaw = float(getattr(t, "yaw", 0.0) or 0.0)
    cx, cy = t.near_x + t.depth / 2, t.y
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = P[:, 0] - cx, P[:, 1] - cy
    u, v = c * dx + s * dy, -s * dx + c * dy
    return (np.abs(u) <= t.depth / 2 + margin) & (np.abs(v) <= t.length / 2 + margin)


def _cell_threshold(view, s, near: float, y0: float, nx: int, ny: int, yaw: float,
                    origin: Optional[np.ndarray]) -> np.ndarray:
    """Points a table cell needs to count (EYE-04): TABLE_CELL_SHARE of the rays a cell at that range gets on the
    plane, between TABLE_CELL_MIN and TABLE_CELL_PTS; TABLE_CELL_PTS everywhere when the camera isn't known."""
    cam = getattr(view, "depth_cam", None)
    if origin is None or cam is None:
        return np.full((nx, ny), TABLE_CELL_PTS, float)
    fx, fy = float(cam.intrinsics[0]), float(cam.intrinsics[1])
    uu, vv = np.meshgrid(near + (np.arange(nx) + 0.5) * TABLE_CELL, y0 + (np.arange(ny) + 0.5) * TABLE_CELL, indexing="ij")
    xy = _unturn(np.c_[uu.ravel(), vv.ravel()], yaw)
    z = -(s.d + s.normal[0] * xy[:, 0] + s.normal[1] * xy[:, 1]) / s.normal[2]
    vec = np.c_[xy, z] - origin
    r = np.linalg.norm(vec, axis=1)
    cos = np.clip(np.abs(vec[:, 2]) / np.maximum(r, 1e-6), 0.2, 1.0)
    rays = TABLE_CELL * TABLE_CELL / ((r / fx) * (r / fy) / cos)
    return np.clip(TABLE_CELL_SHARE * rays, TABLE_CELL_MIN, TABLE_CELL_PTS).reshape(nx, ny)


def _surface_regions(view, s) -> List:
    """The candidate regions standing on surface s (scene.RaisedRegion), [] for a view without them."""
    surfaces = getattr(view, "surfaces", None) or []
    si = next((i for i, x in enumerate(surfaces) if x is s), None)
    if si is None:
        return []
    return [r for r in getattr(view, "regions", None) or [] if r.surface == si and r.candidate]


def _table_rect(view, square: bool = False) -> Optional[Dict]:
    from scipy import ndimage

    s = view.work_surface
    if s is None:
        return None
    yaw = 0.0 if square else float(getattr(s, "yaw", 0.0) or 0.0)
    poly = _turn(np.asarray(s.polygon, float), yaw)
    nu = getattr(s, "near_u", None)
    edge_note = getattr(s, "edge", None) or {}
    edge = float(nu) if yaw and nu is not None else \
        float(edge_note.get("near_x_band", s.near_x) if getattr(s, "yaw", 0.0) else s.near_x)
    near, extended = edge, 0.0
    if not s.near_edge_seen:  # below the view or behind the arms: the table may reach the robot (yaw is 0 here)
        from roplay.perception.eyes.scene import _Robot

        near = min(near, _Robot.get().chassis_front_x + CHASSIS_GAP_M)
        extended = edge - near
    far = near + float(min(MAX_TABLE_DEPTH, poly[:, 0].max() - near))
    ys = poly[:, 1]
    yc = float((ys.max() + ys.min()) / 2)
    half = float(min(MAX_TABLE_LENGTH, ys.max() - ys.min())) / 2
    y0, y1 = yc - half, yc + half
    out = dict(near_x=near, far_x=far, y0=y0, y1=y1, yaw=yaw, height=float(s.height),
               near_edge_seen=bool(s.near_edge_seen), clipped="", extended_m=round(float(extended), 3))
    P = view.cloud
    hgt = s.above(P)
    origin = _camera_origin(view)
    # the floor: points BELOW the plane by the least band, or by BELOW_K x the plane's noise at their range
    if origin is not None and hasattr(s, "sigma_at"):
        band = np.maximum(BELOW, BELOW_K * s.sigma_at(np.linalg.norm(P - origin, axis=1)))
    else:
        band = np.full(len(P), BELOW)
    # ... but not below the floor itself (no surface is under the floor: a reflection, a shiny gripper's junk
    # readings -- 12-05 08:58, 26 points 28 cm under the floor by the left gripper cut the table's left half)
    is_below = (hgt < -band) & (_above_floor(view, P) > -(FLOOR_BAND + BELOW_FLOOR_JUNK))
    out["below_m"] = round(float(np.percentile(band, 99)), 4) if len(band) else BELOW
    # a point BELOW the plane says "no table" where its camera ray crosses the plane, not under the
    # point itself: the floor seen just past the table's front edge lies under the table (12-08: the
    # robot stood ~9 cm further back, the floor showed past the front edge at x 0.6-0.8 m and the table
    # was clipped to a 0.4 m patch at the side -- every item on the rest of it was dropped)
    ok, out["rule"] = _floor_rule(s, origin)
    if ok:
        P = _below_at_crossing(P, hgt, s, origin, is_below)
    else:  # (EYE-03: never the old under-the-point rule: no floor evidence at all, said loudly)
        log.error("table rect: %s: the floor rule is off for this look (the table is not clipped by floor points)",
                  out["rule"])
        is_below = np.zeros(len(P), bool)
    T = _turn(P[:, :2], yaw)
    nx, ny = max(1, int(np.ceil((far - near) / TABLE_CELL))), max(1, int(np.ceil((y1 - y0) / TABLE_CELL)))
    # (from the seen near edge on: in front of it, when the twin's edge was moved to the chassis, the
    # floor may show -- that's the gap the twin fills, not a reason to cut the table). The edge per 5 cm strip
    # across the table (its nearest plane point there, EYE-20): a table not quite square to the robot, or an edge
    # out of view in the middle and in view at one side, has its floor in front of the edge there, not under it
    start = _edge_profile(view, s, T, near, y0, ny, yaw, edge)
    jj = np.clip(((T[:, 1] - y0) / TABLE_CELL).astype(int), 0, ny - 1)
    inside = (T[:, 0] >= np.maximum(near, start[jj] + EDGE_INSIDE_M)) & (T[:, 0] < far) & (T[:, 1] >= y0) & (T[:, 1] < y1)
    # a wall / pillar: a column of points from near the table plane up past TALL (floating specks -- a
    # cable, the robot's own edges the self-filter left -- are no wall); the floor: points BELOW the plane
    tall, low, below = inside & (hgt > TALL), inside & (hgt > 0.02) & (hgt < TALL), inside & is_below
    px = getattr(view, "pixels", None)
    n_below = int(below.sum())
    if px is not None and len(px) == len(P):  # the registered depth's outer rim reads through the table
        hh, ww = view.frames.color.shape[:2]  # (12-05 looks: a 30 px strip at the left edge, 40-56 cm low)
        below &= (px[:, 0] >= BORDER_PX) & (px[:, 0] < ww - BORDER_PX) & (px[:, 1] >= BORDER_PX) & \
            (px[:, 1] < hh - BORDER_PX)
    out["border_masked"] = round(float(1.0 - below.sum() / n_below), 3) if n_below else 0.0  # a plain float: it goes into the scene yaml (S2)
    if tall.any():
        tree = robot_tree(view.frames.joints)
        if tree is not None:
            idx = np.flatnonzero(tall)
            tall[idx[tree.query(P[idx], distance_upper_bound=ROBOT_NEAR)[0] < ROBOT_NEAR]] = False

    def count(sel):
        i = np.clip(((T[sel, 0] - near) / TABLE_CELL).astype(int), 0, nx - 1)
        j = np.clip(((T[sel, 1] - y0) / TABLE_CELL).astype(int), 0, ny - 1)
        c = np.zeros((nx, ny), int)
        np.add.at(c, (i, j), 1)
        return c

    thr = _cell_threshold(view, s, near, y0, nx, ny, yaw, origin)
    out["cell_pts"] = [round(float(thr.min()), 1), round(float(thr.max()), 1)]
    regs = _surface_regions(view, s)
    on_reg = np.zeros(len(P), bool)
    for r in regs:
        if len(r.idx) and r.idx.max() < len(P):
            on_reg[r.idx] = True
    # region centres per cell (table frame): what a rectangle keeps
    rc = np.zeros((nx, ny), int)
    for r in regs:
        u, v = _turn(r.centre[:2], yaw)[0]
        if near <= u < far and y0 <= v < y1:
            rc[min(nx - 1, int((u - near) / TABLE_CELL)), min(ny - 1, int((v - y0) / TABLE_CELL))] += 1
    # the floor through a cell counts only where it outnumbers the table seen in that cell: a few rays
    # at the image's edge (registration) read through a table that is plainly there (12-05 looks); what
    # stands on the table there (a region's points) is table support too (EYE-05: items cover the table)
    nb, on = count(below), count(inside & ((np.abs(hgt) < EXPLAIN_M) | on_reg))
    floor_cells = (nb >= thr) & (nb > on)
    # the floor past an edge joins the rectangle's border (or is wide); a lone patch of "floor" amid the table is
    # depth read through something (a clear stand, a glass: 12-05 08:58 one cell under a clear dish stand cut the
    # table's left half off) -- kept out, said in `floor_islands`
    islands = []
    if floor_cells.any():
        lab, k = ndimage.label(floor_cells, structure=np.ones((3, 3), bool))
        for c_ in range(1, k + 1):
            cells = np.argwhere(lab == c_)
            span = (cells.max(0) - cells.min(0) + 1) * TABLE_CELL
            border = cells[:, 0].max() == nx - 1 or cells[:, 1].min() == 0 or cells[:, 1].max() == ny - 1 or \
                cells[:, 0].min() == 0
            if not border and span.max() <= FLOOR_ISLAND_M:
                floor_cells[lab == c_] = False
                at = _unturn(np.array([[near + (cells[:, 0].mean() + 0.5) * TABLE_CELL,
                                        y0 + (cells[:, 1].mean() + 0.5) * TABLE_CELL]]), yaw)[0]
                islands.append(dict(at=[round(float(v), 3) for v in at], cells=int(len(cells))))
    out["floor_islands"] = islands
    column = (count(tall) >= thr) & (count(low) >= thr)
    structure = np.zeros_like(column)
    cols = []
    if column.any():
        lab, k = ndimage.label(column, structure=np.ones((3, 3), bool))
        for c_ in range(1, k + 1):
            cells = np.argwhere(lab == c_)
            span = (cells.max(0) - cells.min(0) + 1) * TABLE_CELL
            border = cells[:, 0].max() == nx - 1 or cells[:, 1].min() == 0 or cells[:, 1].max() == ny - 1
            centre = _unturn(np.array([[near + (cells[:, 0].mean() + 0.5) * TABLE_CELL,
                                        y0 + (cells[:, 1].mean() + 0.5) * TABLE_CELL]]), yaw)[0]
            over_item = bool(rc[lab == c_].sum())
            if border or span.max() > ITEM_COLUMN_M:
                structure |= lab == c_
                if over_item:
                    cols.append(dict(at=[round(float(v), 3) for v in centre], span_m=round(float(span.max()), 3),
                                     cut=True, over_candidate=True))
            else:
                cols.append(dict(at=[round(float(v), 3) for v in centre], span_m=round(float(span.max()), 3),
                                 cut=False, why="a lone narrow column inside the table: an item or an arm"))
    out["columns"] = cols
    # (robot-frame centres of the structure cells: checks.py S1 doesn't blame the rectangle for leaving out a thing
    # standing against a wall; "_" keys stay out of notes and records)
    sc = np.argwhere(structure)
    out["_structure_xy"] = _unturn(np.c_[near + (sc[:, 0] + 0.5) * TABLE_CELL, y0 + (sc[:, 1] + 0.5) * TABLE_CELL], yaw) \
        if len(sc) else np.zeros((0, 2))
    blocked = floor_cells | structure
    out["_grid"] = dict(near=near, y0=y0, cell=TABLE_CELL, floor=floor_cells, structure=structure)  # (tests, debugging)
    if blocked.any():
        # the rectangle from the front edge (rows 0..x1) between columns j0..j1 with nothing blocked that
        # keeps the most candidate regions, then the most of the work area (the first WORK_DEPTH), then the most
        first = np.where(blocked.any(0), blocked.argmax(0), nx)  # per column: rows clear from the front
        colcum = np.vstack([np.zeros((1, ny), int), np.cumsum(rc, axis=0)])  # regions in rows < d, per column
        work = max(1, int(round(WORK_DEPTH / TABLE_CELL)))
        best = (-1, 0.0, 0, ny, nx)
        for j0 in range(ny):
            depth = nx
            for j1 in range(j0, ny):
                depth = min(depth, int(first[j1]))
                if depth == 0:
                    break
                kept = int(colcum[depth, j0:j1 + 1].sum())
                area = (min(depth, work) * 1000 + depth) * (j1 - j0 + 1)
                if (kept, area) > best[:2]:
                    best = (kept, area, j0, j1 + 1, depth)
        _, area, j0, j1, d = best
        if area > 0:
            nf, n0, n1 = min(far, near + d * TABLE_CELL), y0 + j0 * TABLE_CELL, min(y1, y0 + j1 * TABLE_CELL)
            what = [w for w, c in (("far", nf < far - 1e-6), ("right", n0 > y0 + 1e-6), ("left", n1 < y1 - 1e-6)) if c]
            out.update(far_x=nf, y0=n0, y1=n1, clipped=", ".join(what))
    out["coverage"] = _coverage(view, s, out, edge, yc, origin)
    return out


def _edge_profile(view, s, T: np.ndarray, near: float, y0: float, ny: int, yaw: float, edge: float) -> np.ndarray:
    """The table's near edge per TABLE_CELL strip across it (table frame u): the nearest plane inlier in the strip
    (its 2nd percentile: a flying pixel isn't the edge), never in front of `edge` less 5 cm (a stray patch) nor
    behind it by more than 0.15 m (an item at the edge hides the table behind it); `edge` where the strip holds no
    plane points."""
    out = np.full(ny, edge)
    idx = getattr(s, "inliers", None)
    if idx is None or not len(idx) or np.max(idx) >= len(T):
        return out
    u, v = T[idx, 0], T[idx, 1]
    j = np.floor((v - y0) / TABLE_CELL).astype(int)
    ok = (j >= 0) & (j < ny)
    for jj in np.unique(j[ok]):
        uu = u[ok & (j == jj)]
        if len(uu) >= 10:
            out[jj] = float(np.clip(np.percentile(uu, 2), edge - 0.05, edge + 0.15))
    return out


def _coverage(view, s, rect: Dict, edge: float, yc: float, origin: Optional[np.ndarray]) -> Optional[float]:
    """Area share of the plane's seen inliers within the caps (MAX_TABLE_DEPTH from the near edge,
    MAX_TABLE_LENGTH about the centre line) that the rectangle keeps (points weighted by range^2: their pixels'
    area). None: the surface carries no inliers."""
    idx = getattr(s, "inliers", None)
    if idx is None or not len(idx) or np.max(idx) >= len(view.cloud):
        return None
    Q = view.cloud[idx]
    w = np.sum((Q - origin) ** 2, axis=1) if origin is not None else np.ones(len(Q))
    T = _turn(Q[:, :2], float(rect.get("yaw", 0.0) or 0.0))
    cap = (T[:, 0] >= min(edge, rect["near_x"]) - 1e-6) & (T[:, 0] <= edge + MAX_TABLE_DEPTH) & \
        (np.abs(T[:, 1] - yc) <= MAX_TABLE_LENGTH / 2)
    kept = cap & (T[:, 0] >= rect["near_x"]) & (T[:, 0] <= rect["far_x"]) & (T[:, 1] >= rect["y0"]) & \
        (T[:, 1] <= rect["y1"])
    tot = float(w[cap].sum())
    return round(float(w[kept].sum()) / tot, 3) if tot > 0 else None


def _camera_origin(view) -> Optional[np.ndarray]:
    """The look's camera centre (floor frame): the depth camera's, else the colour camera's."""
    dc = getattr(view, "depth_cam", None)
    T = getattr(dc, "T", None) if dc is not None else None
    if T is None:
        T = getattr(view, "T_color", None)
    return None if T is None else np.asarray(T, float)[:3, 3]


def _floor_rule(s, origin: Optional[np.ndarray]) -> Tuple[bool, str]:
    """Can floor points be moved to their ray's crossing with the plane? (ok, the rule used, said in the rect)."""
    if origin is None:
        return False, "no camera origin: floor rule off"
    if float(s.above(np.asarray(origin, float)[None])[0]) <= 0:
        return False, "camera at or below the table plane: floor rule off"
    return True, "ray crossing"


def _below_at_crossing(P: np.ndarray, hgt: np.ndarray, s, origin: Optional[np.ndarray],
                       below: Optional[np.ndarray] = None) -> np.ndarray:
    """P with each point below the plane (`below`, default: by more than BELOW) moved, in x and y, to where its
    camera ray crosses the plane: that is the spot the point proves to be table-free. Others unchanged. With no
    usable camera (`_floor_rule`) P comes back as it is -- the caller then drops the floor rule (EYE-03)."""
    if origin is None:
        return P
    ho = float(s.above(origin[None])[0])
    idx = np.flatnonzero(hgt < -BELOW if below is None else below)
    if ho <= 0 or not len(idx):
        return P
    t = ho / (ho - hgt[idx])  # origin above, point below: 0 < t < 1
    Q = P.copy()
    Q[idx, :2] = origin[:2] + t[:, None] * (P[idx, :2] - origin[:2])
    return Q


# --- obstacles --------------------------------------------------------------------------------------
_SURF: Dict[int, List[Tuple[int, np.ndarray]]] = {}


# the last few robot_points / robot_tree answers, keyed on the model, joints and step: {key: {"points", "tree"}}, the
# newest last. A few, not one: a look with side views (eyes/sweep.py) asks for the look ahead's joints and each side
# look's (the head turned) in turn -- with one kept, each side look rebuilt its points and tree in the fit and evicted
# the look ahead's (12-11: the obstacles 0.03 -> 0.65 s on the Mac, ~0.15 -> 1.5 s on the Thor, with two side views)
_LAST_RP: Dict[Any, Dict[str, Any]] = {}
RP_KEEP = 3  # the look ahead + the default sweep's two side looks (~1.6 M points + a tree each: ~60 MB)


def _rp_key(joints: Dict[str, float], step: float) -> tuple:
    from roplay.perception.eyes.scene import _Robot

    return (id(_Robot.get().m), float(step), tuple(sorted((str(k), float(v)) for k, v in (joints or {}).items())))


def _rp_entry(joints: Dict[str, float], step: float) -> Dict[str, Any]:
    key = _rp_key(joints, step)
    e = _LAST_RP.pop(key, None)
    if e is None:
        e = {"points": _robot_points(joints, step)}
    _LAST_RP[key] = e  # newest last
    while len(_LAST_RP) > RP_KEEP:
        _LAST_RP.pop(next(iter(_LAST_RP)))
    return e


def robot_points(joints: Dict[str, float], step: float = 0.02) -> np.ndarray:
    """Points on the robot's surface (every geom of its bodies, floor frame) at these joints. The last
    RP_KEEP answers are kept: one look asks for the same joints several times (table_rect, tidy's on_robot,
    the obstacles: ~1.6 M points, ~0.1-0.3 s each). Treat the array as read-only."""
    return _rp_entry(joints, step)["points"]


def robot_tree(joints: Dict[str, float], step: float = 0.02):
    """A cKDTree of `robot_points(joints, step)`, or None (no points): built once per joints (~0.3 s on
    the Mac for 1.6 M points; table_rect, _unexplained and tidy's on_robot each built their own)."""
    e = _rp_entry(joints, step)
    if "tree" not in e:
        from scipy.spatial import cKDTree

        rp = e["points"]
        # unbalanced, uncompacted: ~2x quicker to build (0.31 -> 0.15 s for 1.6 M points on the 5090 box), the
        # same exact query answers
        e["tree"] = cKDTree(rp, balanced_tree=False, compact_nodes=False) if len(rp) else None
    return e["tree"]


def cached_robot_tree(joints: Dict[str, float], step: float = 0.02):
    """robot_tree(joints, step) if it is built and kept already, else None (never builds one)."""
    e = _LAST_RP.get(_rp_key(joints, step))
    return None if e is None else e.get("tree")


def _robot_points(joints: Dict[str, float], step: float = 0.02) -> np.ndarray:
    import mujoco

    from roplay.perception.eyes.scene import _Robot
    from roplay.perception.eyes.self_filter import _surface_points

    R = _Robot.get()
    m, d = R.m, R.d
    key = id(m)
    if key not in _SURF:
        # every body of the robot model but the world (EYE-18: was a list of G2 name prefixes -- a renamed link or
        # a new hand silently left the robot's surface and its pixels became obstacles / tall columns). The model
        # is the robot alone (sim/g2_model.load_model): for the G2 this is the same 56 bodies as the prefixes
        _SURF[key] = [(int(m.geom_bodyid[g]), _surface_points(m, g, step)) for g in range(m.ngeom)
                      if int(m.geom_bodyid[g]) != 0]
    d.qpos[:] = m.qpos0
    for n, v in joints.items():
        try:
            d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
        except KeyError:
            pass
    mujoco.mj_kinematics(m, d)
    pts = [p @ d.xmat[b].reshape(3, 3).T + d.xpos[b] for b, p in _SURF[key] if len(p)]
    # (the model's world IS the floor frame: it stands on its wheels at z = 0, base_link at base_z. Adding base_z
    # again put the robot 41 mm too high: things just above a hand were taken as the robot and dropped)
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
    hit = in_table_meas(t, P, margin) & (P[:, 2] <= t.height + 0.015)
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


_REACH: Dict[tuple, float] = {}


def reach_radius(joints: Dict[str, float]) -> float:
    """Horizontal radius from the robot's centre seen obstacles are kept in: the arms' own (shoulder + straight
    arm + tidy.REACH_LEAN, from the model at these torso joints), never under REACH_M (EYE-12)."""
    key = tuple(sorted((k, round(float(v), 3)) for k, v in (joints or {}).items() if "_body_" in k))
    if key not in _REACH:
        from roplay.perception.eyes.tidy import REACH_LEAN, arm_reach

        r = max((float(np.hypot(*sh[:2])) + L + REACH_LEAN for sh, L in arm_reach(joints or {})), default=0.0)
        _REACH[key] = max(REACH_M, r)
    return _REACH[key]


def _above_floor(view, P: np.ndarray) -> np.ndarray:
    """Height of points over the floor's own readings (> 0: not the floor). With a floor plane in the look: its
    plane + max(FLOOR_BAND, 4 x its noise) (EYE-13: the real floor reads -17..-20 mm, a tilted chassis lifts it a
    few cm at 1.3 m); without one: z - FLOOR_Z, as before."""
    fl = [s for s in (getattr(view, "surfaces", None) or []) if getattr(s, "label", "") == "floor"]
    if not fl:
        return P[:, 2] - FLOOR_Z
    f = max(fl, key=lambda s: s.n_points)
    band = max(FLOOR_BAND, 4.0 * float(getattr(f, "residual_m", 0.0) or 0.0))
    return f.above(P) - band


def _unexplained(view, meas, explained: Optional[np.ndarray]) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, int]:
    """One look's points within reach that nothing in `meas` explains, with the robot cut out:
    (points, their pixel areas or None, the robot's surface points at that look, points cut as the robot)."""
    P = view.cloud
    keep = (_above_floor(view, P) > 0) & (P[:, 2] < Z_TOP) & \
        (np.hypot(P[:, 0], P[:, 1]) < reach_radius(view.frames.joints))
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
        rp = [r for r in robots if len(r)]  # each look's robot, not stacked: 3 x 1.6 M points copied (12-11)
    trees = [cached_robot_tree(v.frames.joints) for v in [view, *more]]
    trees = [t for t, r in zip(trees, robots) if len(r)] if len(parts) > 1 else trees[:1]
    res = SEEN_RES
    boxes: list = []
    for _ in range(4):  # coarser until the boxes are few enough for the planner
        boxes = _seen_boxes(Q, res, plane=float(meas.table.height), robot=rp, area=area, trees=trees)
        if len(boxes) <= MAX_BOXES:
            break
        res *= 1.4
    else:  # (EYE-17: used anyway, as before -- but said)
        log.warning("seen obstacles: %d boxes after 4 coarsenings (res %.3f m) > MAX_BOXES %d: the planner checks all",
                    len(boxes), res, MAX_BOXES)
    note: Dict = {"reach_m": round(reach_radius(view.frames.joints), 3), "points_unexplained": int(len(Q)),
                  "points_robot_residual": n_robot,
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


def _seen_boxes(Q: np.ndarray, res: float, plane: Optional[float] = None, robot=None,
                area: Optional[np.ndarray] = None, trees: Optional[Sequence] = None) -> list:
    """Voxels -> boxes. plane: the table's height -- points on it (a part of the table the twin's
    rectangle left out) go in as one flat layer whose top is the table top (not two noisy layers).
    robot: the robot's surface points at the look: a voxel the robot itself reaches into (within
    ROBOT_CELL_M) is the robot -- the self-filter's leftovers just past ROBOT_NEAR, which a coarse
    voxel grows over the hand (robot day 12-05: an 8 cm cell on the parked left fingers made every
    rehearsal start "in contact"). An (N, 3) array, or a list of them (one per look); trees: each one's
    cKDTree (robot_tree) where kept, or None -- the points by a filled cell are then found by ball queries
    around the few filled cells, not by a pass over millions of points (the same points: exact)."""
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
    parts = [r for r in (robot if isinstance(robot, (list, tuple)) else [robot]) if r is not None and len(r)] \
        if robot is not None else []
    if parts and g.any():
        # only the robot's points that can land in the grid (the same cells cleared; 1.6 M points -> the few
        # by the seen obstacles: ~0.15 s a call less), and of those only the ones by a filled cell: a point within
        # ROBOT_CELL_M (< res) of a cell has its own cell within one of it -- the 8 corner cells below are then
        # worked out for a few thousand points, not millions (12-11: with side views, 3 looks' robots)
        hi = lo + np.array(g.shape) * res
        near = ndimage.binary_dilation(g, structure=np.ones((3, 3, 3), bool))
        top = np.array(g.shape) - 1
        trees = list(trees or [])
        filled = np.argwhere(g)
        for k, robot in enumerate(parts):
            tree = trees[k] if k < len(trees) else None
            if tree is not None and tree.n == len(robot):
                # every point within ROBOT_CELL_M of a filled cell lies within this of the cell's centre
                rad = (0.5 * res + ROBOT_CELL_M) * np.sqrt(3.0) + 1e-6
                idx = tree.query_ball_point(lo + (filled + 0.5) * res, rad)
                idx = np.unique(np.concatenate([np.asarray(i, int) for i in idx])) if len(idx) else np.zeros(0, int)
                robot = robot[idx]
            else:
                robot = robot[((robot >= lo - ROBOT_CELL_M) & (robot < hi + ROBOT_CELL_M)).all(1)]
                c = np.clip(np.floor((robot - lo) / res).astype(int), 0, top)
                robot = robot[near[c[:, 0], c[:, 1], c[:, 2]]]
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
