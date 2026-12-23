"""The head RGB-D camera for the rally: where the table is (the first calibration, and the drift
check between points), and anyone near the arm (3D person points for the 1.1 m stop).

    pts = head_depth_points(depth_u16, joints)                # base_link frame
    fit = table_from_depth(pts)                               # TableFit: .table (TableFrame), .corners
    watch = PersonWatch(rally.gate.shoulder_table, fit.table)
    rally.persons = watch                                      # .points(now) -> PersonPoints
    watch.update(stamp, depth_u16, joints, blade_table)       # each head depth frame (30 Hz)

Table: the table top is the horizontal surface ~0.76 m over the floor (the demo-1 surface finder,
roplay.perception.eyes.scene.find_surfaces); its near end line is fitted to the nearest table-top
point in each 2 cm strip across it (robust line fit), its side edges to the widest points along it,
snapped to the ITTF size (2.74 x 1.525 m). If only one side edge is in view the other comes from the
width (`sides_seen` says so). Head depth past ~3 m is too noisy and isn't used.

Person points: the head depth's points that aren't the robot (its model at the measured joints:
the demo-1 self-filter, roplay.perception.eyes.self_filter), the paddle (its box from FK + 4 cm), the table top, the net or the
floor, within WATCH_RADIUS (3.0 m) of the arm's shoulder, in clumps bigger than a ball. Any such clump is a person
as far as the rally is concerned (a bag on the table is too: conservative -- the arm doesn't move).
"""

from __future__ import annotations

import math
import os
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage

from roplay.rally.ballistics import NET_H, TABLE_X, TABLE_Y

# ROPLAY_BALL_HONEST_COV (pp-detect4, roplay.rally.stereo.honest_cov_on): the ball's 1-sigma here is capped at
# BALL_SIG_CAP_M
HONEST_COV = os.environ.get("ROPLAY_BALL_HONEST_COV", "") not in ("", "0", "false")
BALL_SIG_CAP_M = 0.12  # ~ the 12-17 formula's depth sigma at 4 m
from roplay.rally.geometry import TableFrame
from roplay.rally.schemas import PersonPoint

TABLE_L, TABLE_W, TABLE_TOP = 2.74, 1.525, 0.76
MAX_RANGE = 3.0  # m from the head camera
STRIP = 0.02  # m: near-edge strips across the table
NET_SEARCH_M = 0.08  # the net is looked for this far from where the near edge puts the middle
NET_MIN_POINTS = 40
NET_FACE_M = 0.004  # the net's face toward the robot is this far before the middle (a real net: a few mm)
WATCH_RADIUS = 3.0  # m from the shoulder: report clumps this close (the gate stops at 1.1; the two-cap
# speed's clear radius is 1.9-2.9 m at the caps the twin uses: the watch must see past it, 12-06: 1.6 -> 3.0)
CLUMP_MIN = 25  # points (head depth at WATCH_STRIDE): a hand at 1 m is ~100, a ball ~13
WATCH_STRIDE = 3  # every 3rd pixel each way for the watch (~25k points: the self-filter's time)
CLUMP_MIN_M = 0.08  # m across: smaller is a ball (4 cm), not a hand or an arm
LIDAR_CLUMP_MIN_M = 0.15  # LiDAR: its 2 cm range noise smears a ball to ~10 cm along the ray
VOXEL = 0.05
NET_POST_M = 0.1525  # the net (and its post) reaches this far past each sideline (ITTF)
TABLE_MARGIN = 0.06  # m around the table's footprint: its edge in LiDAR range noise (2 cm), the apron
PADDLE_PAD = 0.04  # m around the paddle's boxes (depth noise + FK)
# pp-robotpath (12-22), off by default (ROPLAY_WATCH_MOTION_PAD=<s>): the joints a frame is masked with can be 10-30 ms
# off its capture; at swing speed the paddle moves 4-10 cm in that time, past PADDLE_PAD. With a pad > 0 the robot and
# the paddle are also masked where they were / will be within +- this many seconds at their speed (the speed from the
# source's previous frame): PersonWatch.motion_pad_s, scripts/analysis/pp_watch_skew.py
MOTION_PAD_S = float(os.environ.get("ROPLAY_WATCH_MOTION_PAD", "0") or 0.0)
MOTION_DT_MAX_S = 0.25  # frames further apart than this give no speed (a gap: no extra mask)
MOTION_STEPS = (-1.0, -0.5, 0.5, 1.0)  # shares of the pad the extra poses sit at


GEO_LOCK = threading.Lock()  # _robot()'s model data is shared: FK from two threads (watch, setup) one at a time


def _robot():
    from roplay.perception.eyes.scene import _Robot

    return _Robot.get()


def finger_play() -> Dict[str, float]:
    """{gripper driver joint: rad} how far a gripper reading may be off and still be the fingers (the self filter
    places them at reading +- this, PLAY_SAMPLES poses, instead of sweeping the whole range: SWEEP poses; 12-16 replay:
    ~2 ms of a ~8 ms Mac head depth update was the sweep). One self-filter voxel (RES) of finger travel each way: a
    finger moves half the width change, |m_per_unit| / 2 m per rad (profile), so play = RES / (|m_per_unit| / 2) --
    0.133 rad (1 cm per finger) on the OmniPicker. Readings off by more read the fingers' edge as a clump: a false
    person (a stop, never a missed person), seen in the empty capture and the self_filter_registration line."""
    if not hasattr(finger_play, "v"):
        from roplay.embodiment.profile import ParallelGripperSpec
        from roplay.perception.eyes.self_filter import RES

        finger_play.v = {e.joint: RES / (abs(e.m_per_unit) / 2.0)  # type: ignore[attr-defined]
                         for e in _robot().P.end_effectors.values()
                         if isinstance(e, ParallelGripperSpec) and e.m_per_unit}
    return finger_play.v  # type: ignore[attr-defined]


def head_depth_points(depth_u16: np.ndarray, joints: Dict[str, float], stride: int = 2,
                      mask: Optional[np.ndarray] = None, border: bool = False):
    """(N, 3) points in base_link from a head depth frame (mm), optionally only where `mask` is False.
    border: also return which points lie where the view ends (image edge, range limit, a missing
    neighbour) -- an outline there is the view's, not the table's."""
    from roplay.perception.camera import depth_reading

    R = _robot()
    with GEO_LOCK:
        rd = depth_reading(R.P, R.geo, "head_depth", joints)  # registered to colour: its pose, intrinsics, lens
    full = np.zeros(depth_u16.shape, bool)
    full[::stride, ::stride] = True
    if mask is not None:
        full &= ~mask
    p, uv = rd.points(depth_u16, full, max_range=MAX_RANGE)
    u, v = uv[:, 0], uv[:, 1]
    if not border:
        return p
    h, w = depth_u16.shape
    z = depth_u16[::stride, ::stride].astype(float) * rd.scale
    ok = (z > 0) & (z < MAX_RANGE)
    if mask is not None:
        ok &= ~mask[::stride, ::stride]
    gap = ~ndimage.binary_erosion(ok, iterations=2, border_value=0)  # next to the image edge or a hole
    zp = depth_u16[v, u].astype(float) * rd.scale
    near_end = (zp > MAX_RANGE - 0.15) | (u >= w - 6) | (v >= h - 6) | (u < 6) | (v < 6)
    return p, gap[v // stride, u // stride] | near_end


@dataclass
class TableFit:
    table: TableFrame  # p_table = R p_base + t
    corners: np.ndarray  # (4, 3) base frame: near-right, near-left, far-left, far-right
    sides_seen: Tuple[bool, bool]  # (right, left) side edge in view
    edge_points: int
    edge_rms_m: float
    detail: str = ""


def fuse_fits(fits: List[Optional["TableFit"]]) -> Optional["TableFit"]:
    """One table from several looks' own fits: the per-corner median, rebuilt as a rigid table (axes from the
    median corners, the ITTF size kept). 12-16 (pp6), the 12-15 empty-room head depth (data/robot/pp_1215/
    *_watchrec_empty, disjoint groups of looks): fitting the per-pixel median depth of 5 looks repeated within
    3.2 cm / 1.71 deg (9 looks: 6.3 cm / 2.28 deg -- the median image's edges are not any real look's edges); this
    within 1.1 cm / 0.91 deg (5 looks) and 0.65 cm / 0.60 deg (9 looks). None if no look fit."""
    ok = [f for f in fits if f is not None]
    if not ok:
        return None
    if len(ok) == 1:
        return ok[0]
    C = np.median(np.array([f.corners for f in ok]), 0)  # near-right, near-left, far-left, far-right (base)
    o = C.mean(0)
    ex = (C[2] + C[3]) - (C[0] + C[1])
    ex /= np.linalg.norm(ex)
    n = np.cross(ex, (C[1] + C[2]) - (C[0] + C[3]))
    n /= np.linalg.norm(n)
    ey = np.cross(n, ex)
    R = np.vstack([ex, ey, n])
    table = TableFrame(R, -R @ o)
    hx, hy = TABLE_L / 2, TABLE_W / 2
    corners = np.array([table.to_base(c) for c in ([-hx, -hy, 0], [-hx, hy, 0], [hx, hy, 0], [hx, -hy, 0])])
    seen = (any(f.sides_seen[0] for f in ok), any(f.sides_seen[1] for f in ok))
    return TableFit(table, corners, seen, int(np.median([f.edge_points for f in ok])),
                    float(np.median([f.edge_rms_m for f in ok])), f"median of {len(ok)} looks' fits")


def _line_fit(y: np.ndarray, x: np.ndarray) -> Tuple[float, float, np.ndarray]:
    """x = a + b y, refit without points > 1.5 cm off (twice)."""
    keep = np.ones(len(y), bool)
    a = b = 0.0
    for _ in range(3):
        A = np.c_[np.ones(keep.sum()), y[keep]]
        a, b = np.linalg.lstsq(A, x[keep], rcond=None)[0]
        r = np.abs(x - (a + b * y))
        keep = r < max(0.015, 2.5 * float(np.median(r[keep])))
    return a, b, keep


LAST_WHY = [""]


def _why(w: str) -> None:
    LAST_WHY[0] = w
    return None


def table_from_depth(pts_base: np.ndarray, at_border: Optional[np.ndarray] = None,
                     base_z: Optional[float] = None) -> Optional[TableFit]:
    """pts_base, at_border = head_depth_points(depth, joints, stride=1, border=True)."""
    """The table frame from head depth points (base_link). None if no table top is in view."""
    from roplay.perception.eyes.scene import PLANE_TOL, find_surfaces

    base_z = _robot().base_z if base_z is None else base_z  # base_link above the floor
    fl = pts_base + [0, 0, base_z]  # floor frame (heights are heights)
    inb = (fl[:, 2] > TABLE_TOP - 0.25) & (fl[:, 2] < TABLE_TOP + 0.25)
    band = fl[inb]
    bb = (np.zeros(len(fl), bool) if at_border is None else np.asarray(at_border, bool))[inb]
    if len(band) < 500:
        return _why('too few points near table height')
    surfaces, _ = find_surfaces(band)
    tops = [s for s in surfaces if abs(s.height - TABLE_TOP) < 0.1]
    if not tops:
        return _why('no surface at table height')
    s = max(tops, key=lambda s: s.n_points)
    sel = np.abs(s.above(band)) < 2 * PLANE_TOL
    top, tb = band[sel], bb[sel]
    # biggest connected patch (2 cm cells): a stray patch at the same height is not the table
    lo = top[:, :2].min(0)
    ij = np.floor((top[:, :2] - lo) / 0.02).astype(int)
    g = np.zeros(ij.max(0) + 1, bool)
    g[ij[:, 0], ij[:, 1]] = True
    lab, k = ndimage.label(ndimage.binary_closing(g, iterations=2))
    big = np.bincount(lab[ij[:, 0], ij[:, 1]])[1:].argmax() + 1
    keep_big = lab[ij[:, 0], ij[:, 1]] == big
    top, tb = top[keep_big], tb[keep_big]
    n = s.normal / np.linalg.norm(s.normal)
    # near end line: the nearest table-top point in each strip across (robot facing the table)
    ys = np.floor(top[:, 1] / STRIP).astype(int)
    order = np.lexsort((top[:, 0], ys))
    first = order[np.r_[True, ys[order][1:] != ys[order][:-1]]]
    counts = np.bincount(ys - ys.min())
    first = first[(counts[ys[first] - ys.min()] >= 3) & ~tb[first]]  # not where the view ends
    if len(first) < 10:
        return _why('near edge not in view')
    a, b, keep = _line_fit(top[first, 1], top[first, 0])
    end_len = float(np.ptp(top[first[keep], 1]))
    ex = np.array([1.0, -b, 0.0])
    ex -= n * (ex @ n)
    ex /= np.linalg.norm(ex)
    p0 = np.array([a, 0.0, 0.0])  # a point on the end line (at base y = 0)
    p0[2] = -(n[0] * p0[0] + n[1] * p0[1] + s.d) / n[2]
    sides = {}
    for _ in range(2):  # the side edges are longer than the near edge's seen part: they refine the yaw
        ey = np.cross(n, ex)
        rel = top - p0
        u, w = rel @ ex, rel @ ey
        us = np.floor(u / 0.05).astype(int)
        strips = [k for k in np.unique(us) if (us == k).sum() >= 5]
        uc = np.array([(k + 0.5) * 0.05 for k in strips])
        sides = {}
        for side, arg in (("left", np.argmax), ("right", np.argmin)):
            we, ue = [], []
            for k, uk in zip(strips, uc):
                idx = np.flatnonzero(us == k)
                i = idx[arg(w[idx])]
                if not tb[i]:  # the strip's outermost point is the table's edge, not the view's
                    we.append(w[i])
                    ue.append(uk)
            we, ue = np.array(we), np.array(ue)
            if len(we) < 6:
                continue
            c, m, kk = _line_fit(ue, we)  # w = c + m u: an edge is a straight line, a cut by the view isn't
            if kk.sum() >= max(6, 0.5 * len(we)) and abs(m) < 0.05:
                sides[side] = (c, m, int(kk.sum()), float(np.ptp(ue[kk])))
        if not sides:
            break
        wsum = end_len + sum(v[3] for v in sides.values())
        d = sum(v[3] * math.atan(v[1]) for v in sides.values()) / wsum
        if abs(d) < 1e-4:
            break
        c_, s_ = math.cos(d), math.sin(d)
        ex = c_ * ex + s_ * np.cross(n, ex)
    ey = np.cross(n, ex)
    left, right = "left" in sides, "right" in sides
    if left and right and abs((sides["left"][0] - sides["right"][0]) - TABLE_W) > 0.05:
        left = right = False  # inconsistent: trust neither
    if left and right:
        w0 = 0.5 * (sides["left"][0] + sides["right"][0])
    elif left:
        w0 = sides["left"][0] - TABLE_W / 2
    elif right:
        w0 = sides["right"][0] + TABLE_W / 2
    else:
        return _why('no side edge in view')
    o = p0 + ex * (TABLE_L / 2) + ey * w0  # top centre, base frame (z on the plane)
    o = o - n * ((o - p0) @ n)
    R = np.vstack([ex, ey, n])
    # the net is exactly at the table's middle and faces the camera ~2 m away (good depth): when it's
    # clearly seen, it places the table along its length better than the near edge's first pixels do
    net_shift = 0.0
    rel = band - o
    u, w, h = rel @ ex, rel @ ey, rel @ n
    net = (np.abs(u) < NET_SEARCH_M) & (np.abs(w) < TABLE_W / 2 - 0.05) & (h > 0.03) & (h < NET_H - 0.01)
    if net.sum() >= NET_MIN_POINTS:
        x_net = float(np.median(u[net])) + NET_FACE_M
        if abs(x_net) < NET_SEARCH_M:
            net_shift = x_net
            o = o + ex * x_net
    o_base = o - [0, 0, base_z]  # back to base_link
    table = TableFrame(R, -R @ o_base)
    hx, hy = TABLE_L / 2, TABLE_W / 2
    corners = np.array([table.to_base(c) for c in ([-hx, -hy, 0], [-hx, hy, 0], [hx, hy, 0], [hx, -hy, 0])])
    r = np.abs(top[first, 0] - (a + b * top[first, 1]))[keep]
    return TableFit(table, corners, (right, left), int(keep.sum()), float(np.sqrt(np.mean(r ** 2))),
                    f"end line from {int(keep.sum())} points; sides seen right {right} left {left}; "
                    f"net {'moved it ' + format(net_shift * 100, '+.1f') + ' cm' if net_shift else 'not used'}")


# the 13 neighbour offsets of a voxel that come after it in raster order (the other 13 are their negatives)
_HALF26 = np.array([o for o in np.ndindex(3, 3, 3) if (np.array(o) - 1).tolist() > [0, 0, 0]], np.int64) - 1


def voxel_components(p: np.ndarray, voxel: float) -> Tuple[np.ndarray, int]:
    """(each point's component label 1..k, k): 26-connected components of the occupied voxels -- the same labels,
    numbered the same (raster order of each component's first voxel), as ndimage.label on the dense occupancy grid,
    but over the occupied voxels only (12-16: the dense label over a ~3 m radius grid was ~2.3 ms of a ~8 ms Mac
    update, the largest single cost; this is ~0.3 ms)."""
    return cell_components(np.floor(p / voxel).astype(np.int64))


def cell_components(ijk: np.ndarray) -> Tuple[np.ndarray, int]:
    """voxel_components on integer cells (N, 3): each row's component label 1..k (raster order), and k. The GPU watch
    (roplay.rally.watch_gpu) hands its unique occupied cells here."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    ijk = np.asarray(ijk, np.int64)
    ijk = ijk - ijk.min(0)
    dims = ijk.max(0) + 1
    key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]  # C order of the dense grid: raster order
    occ, inv = np.unique(key, return_inverse=True)
    cell = np.stack([occ // (dims[1] * dims[2]), (occ // dims[2]) % dims[1], occ % dims[2]], 1)
    rows, cols = [], []
    for o in _HALF26:
        q = cell + o
        ok = np.all((q >= 0) & (q < dims), axis=1)
        nk = (q[ok, 0] * dims[1] + q[ok, 1]) * dims[2] + q[ok, 2]
        pos = np.minimum(np.searchsorted(occ, nk), len(occ) - 1)
        hit = occ[pos] == nk
        rows.append(np.flatnonzero(ok)[hit])
        cols.append(pos[hit])
    r, c = np.concatenate(rows), np.concatenate(cols)
    n = len(occ)
    k, lab = connected_components(coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(n, n)), directed=False)
    return lab[inv.ravel()] + 1, int(k)


# --- the ball is not a person ------------------------------------------------------------------------------------
# 12-17 robot (data/robot/pp_1215/20261217_145152_watchrec_nopaddle_balls): balls tossed at the arm were head depth
# clumps of 25-119 points and 8.3-13.8 cm (motion blur + depth edges smear the 4 cm ball to 7-11 cm across the view),
# past both size rules above; no size rule separates them from a person's hand at the edge of the view (the 12-15
# approach run: 18-35 cm2, 8-13 cm across). The stereo tracker knows where the ball is: a clump that fits wholly in the
# tracked ball's zone at its stamp is the ball. A hand next to or holding the ball makes a bigger clump (kept); an
# untracked ball still stops the arm.
BALL_R_M = 0.02  # ITTF ball: 40 mm
BALL_MATCH_S = 0.07  # the tracker's observations bracketing a clump must be this close in time (two 30 Hz frames)
BALL_LOOK_S = 0.6  # tracked balls this recent are looked at (a clump's age is under its source's keep_s <= 0.35 s)
BALL_TAIL = 64  # the tracker history's last entries read per check (~1 s of pairs at 60 Hz)


def _smear_s(source: str) -> float:
    """How long one frame of `source` integrates a moving ball: a LiDAR scan's span, a depth frame's period."""
    from roplay.rally import watch_timing as wt

    t = wt.SOURCE_TIMING.get(source)
    if t is None:
        return max(v.span_s or v.period_max_s for v in wt.SOURCE_TIMING.values())
    return t.span_s or t.period_max_s


def ball_explains(q: PersonPoint, source: str, balls) -> bool:
    """True if all of clump q (its sphere: centre_table_m, radius_m) lies in the zone of a tracked ball at q's stamp:
    the ball's position there (linear between the two observations around it, each within BALL_MATCH_S), grown by the
    ball's radius, the tracker's 3-sigma and how far the ball moves during one frame of the source (its smear)."""
    if q.centre_table_m is None or not np.isfinite(q.radius_m) or not balls:
        return False
    t = q.stamp_s
    before = [b for b in balls if b[0] <= t]
    after = [b for b in balls if b[0] > t]
    a = before[-1] if before else None
    b = after[0] if after else None
    if a is not None and b is not None and b[0] - a[0] <= 2 * BALL_MATCH_S:
        f = (t - a[0]) / (b[0] - a[0])
        pos, v, sig = a[1] + f * (b[1] - a[1]), (b[1] - a[1]) / (b[0] - a[0]), max(a[2], b[2])
    else:
        near = [x for x in (a, b) if x is not None and abs(x[0] - t) <= BALL_MATCH_S]
        if not near:
            return False
        x = min(near, key=lambda x: abs(x[0] - t))
        i = [k for k in range(len(balls)) if balls[k] is x][0]
        y = balls[i - 1] if i > 0 else (balls[i + 1] if i + 1 < len(balls) else None)
        if y is None or y[0] == x[0] or abs(y[0] - x[0]) > 2 * BALL_MATCH_S:
            return False  # one lone observation: no speed, no zone
        v = (x[1] - y[1]) / (x[0] - y[0])
        pos, sig = x[1] + v * (t - x[0]), max(x[2], y[2])
    zone = BALL_R_M + sig + float(np.linalg.norm(v)) * _smear_s(source)
    return float(np.linalg.norm(np.asarray(q.centre_table_m) - pos)) + q.radius_m <= zone


class PersonWatch:
    """3D person points (rally.persons) from any depth source in base_link: the head depth camera
    (`update`) and the chassis LiDARs (`update_points`, source "lidar_front" / "lidar_rear": they see
    beside and behind the robot, which the head can't). `points(now)`: every source's latest clumps, each pulled
    toward the shoulder by how far a person may have walked since its frame (watch_timing rule 2); any registered
    source older than its keep_s -> a point at the shoulder (fail closed: no motion).

    keep_s: one number for every source, or {source: s}; None = each source's own from its measured timing
    (watch_timing.keep_s). scene_mask: the empty scene learned at the stage's start (roplay.rally.scene_mask), or None.
    Process-agnostic: frames in, points out; nothing here reads a sensor or a clock."""

    def __init__(self, shoulder_table: np.ndarray, table: TableFrame, keep_s=None,
                 robot_mask: bool = True, blade_box=(0.155, 0.155, 0.012), handle_box=(0.030, 0.100, 0.024),
                 sources=("head_depth",), person_speed_m_s: Optional[float] = None, gpu: bool = True):
        from roplay.rally import watch_timing as wt

        self.shoulder = np.asarray(shoulder_table, float)
        self.blade_box, self.handle_box = blade_box, handle_box  # profile rally.paddle_*_box_m
        self.table, self.use_mask = table, robot_mask
        if keep_s is None:
            self.keep = {k: (wt.keep_s(k) if k in wt.SOURCE_TIMING else wt.keep_s("head_depth")) for k in sources}
        elif isinstance(keep_s, dict):
            self.keep = {k: float(keep_s[k]) for k in sources}
        else:
            self.keep = {k: float(keep_s) for k in sources}
        self.keep_s = max(self.keep.values())  # the loosest one, for callers that print a single number
        self.person_speed = wt.PERSON_SPEED_M_S if person_speed_m_s is None else float(person_speed_m_s)
        self.latest: Dict[str, Tuple[float, List[PersonPoint]]] = {k: (-math.inf, []) for k in sources}
        self.proc_ms: List[float] = []
        self.scene_mask = None
        self.gpu = gpu  # False: always the numpy path (else roplay.rally.watch_gpu decides: ROPLAY_WATCH_GPU)
        # the ball tracker's observations: () -> [(stamp, BallObservation or None)] (StereoTracker / TrackerProc `.seen`);
        # a clump wholly inside a tracked ball's zone is the ball, not a person (ball_explains). None: no ball rule
        self.ball_source = None
        self.motion_pad_s = MOTION_PAD_S  # (pp-robotpath: 0 = off) the moving-arm mask, see MOTION_PAD_S
        self._prev_q: Dict[str, tuple] = {}

    def _in_paddle(self, p: np.ndarray, pos: np.ndarray, R: Optional[np.ndarray]) -> np.ndarray:
        if R is None:  # no orientation: the sphere the whole paddle fits in (blade + handle: 26 cm)
            return np.linalg.norm(p - pos, axis=1) < 0.26 + PADDLE_PAD
        bx, by, bz = self.blade_box
        hx, hy, hz = self.handle_box
        loc = (p - pos) @ np.asarray(R, float)  # blade frame (x across, y handle axis, z normal)
        out = np.zeros(len(p), bool)
        for c, (sx, sy, sz) in (((0.0, 0.0, 0.0), (bx, by, bz)), ((0.0, -(by + hy) / 2, 0.0), (hx, hy, hz))):
            out |= np.all(np.abs(loc - c) <= np.array([sx, sy, sz]) / 2 + PADDLE_PAD, axis=1)
        return out

    @staticmethod
    def frame_points(source: str, data: np.ndarray, joints: Dict[str, float]) -> np.ndarray:
        """base_link points of a frame: head depth (mm image) at WATCH_STRIDE, or a LiDAR sweep as it is."""
        if source == "head_depth":
            return head_depth_points(data, joints, stride=WATCH_STRIDE)
        return np.asarray(data, float)

    def residual(self, source: Optional[str], pb: np.ndarray, joints: Dict[str, float],
                 blade_table: Optional[np.ndarray] = None, blade_R: Optional[np.ndarray] = None,
                 use_scene: bool = True, joints_window: Optional[List[Dict[str, float]]] = None
                 ) -> Tuple[np.ndarray, np.ndarray]:
        """(table frame, base_link) points near the shoulder that aren't robot, paddle, table, net, floor or (use_scene)
        the learned empty scene. joints_window: joint readings across the frame's capture (a LiDAR scan): the robot
        and the paddle are dropped where they were at any of them (watch_timing rule 3). On the GPU when there is one
        (roplay.rally.watch_gpu: the same points kept)."""
        eng = self._engine()
        if eng is not None:
            try:
                return eng.residual(self, source, pb, joints, blade_table, blade_R, use_scene, joints_window)
            except Exception as e:  # noqa: BLE001 -- the numpy path below gives the same answer
                self._gpu_failed(e)
        return self.residual_np(source, pb, joints, blade_table, blade_R, use_scene, joints_window)

    def residual_np(self, source: Optional[str], pb: np.ndarray, joints: Dict[str, float],
                    blade_table: Optional[np.ndarray] = None, blade_R: Optional[np.ndarray] = None,
                    use_scene: bool = True, joints_window: Optional[List[Dict[str, float]]] = None
                    ) -> Tuple[np.ndarray, np.ndarray]:
        """residual on the CPU (numpy): the reference the GPU path is held to."""
        p = pb @ self.table.R.T + self.table.t  # table frame
        near = np.linalg.norm(p - self.shoulder, axis=1) < WATCH_RADIUS
        p, pb = p[near], pb[near]
        over = (np.abs(p[:, 0]) < TABLE_X + TABLE_MARGIN) & (np.abs(p[:, 1]) < TABLE_Y + TABLE_MARGIN)
        drop = over & (p[:, 2] < 0.03)  # the table: its top, edges, apron, legs (anything at or under the top)
        # the net and its posts (ITTF: the net reaches NET_POST_M past each sideline; at the 3 m watch radius the
        # posts are in view and read as two clumps ~1.9 m from the shoulder otherwise)
        drop |= ((np.abs(p[:, 0]) < 0.04 + TABLE_MARGIN) & (np.abs(p[:, 1]) < TABLE_Y + NET_POST_M + TABLE_MARGIN)
                 & (p[:, 2] < NET_H + 0.03))
        drop |= p[:, 2] < -TABLE_TOP + 0.08  # the floor
        if blade_table is not None:  # the paddle (not in the robot model): its blade and handle boxes + 4 cm
            drop |= self._in_paddle(p, blade_table, blade_R)
        if use_scene and self.scene_mask is not None and source is not None:
            drop |= self.scene_mask.drop(source, pb)
        p, pb = p[~drop], pb[~drop]
        if self.use_mask and len(pb):  # the robot itself (its model at these joints: demo-1 self-filter); last,
            R = _robot()                # on what's left (it's most of the time)
            fl = pb + [0, 0, R.base_z]
            play = finger_play()  # read grippers: their reading +- play; unread: swept (self_filter.configs)
            rob = R.self_filter.mask(fl, joints, play)
            for q in R.self_filter.thin(joints_window or (), joints):  # readings that moved the robot
                if (~rob).any():
                    rob[~rob] = R.self_filter.mask(fl[~rob], q, play)
            p, pb = p[~rob], pb[~rob]
        return p, pb

    def clumps(self, p: np.ndarray, stamp: float, min_points: int = CLUMP_MIN,
               min_extent: float = CLUMP_MIN_M) -> List[PersonPoint]:
        """Clumps (VOXEL cells, 26-connected) of table-frame points bigger than a ball: each one's nearest point."""
        if len(p) < min_points:
            return []
        pl, k = voxel_components(p, VOXEL)
        out = []
        for c in range(1, k + 1):
            sel = pl == c
            if sel.sum() < min_points:
                continue
            q = p[sel]
            if float(np.linalg.norm(np.ptp(q, axis=0))) < min_extent:  # ball-sized (a ball is 4 cm)
                continue
            i = int(np.argmin(np.linalg.norm(q - self.shoulder, axis=1)))
            lo, hi = q.min(0), q.max(0)
            out.append(PersonPoint(stamp, q[i].copy(), "body", (lo + hi) / 2, 0.5 * float(np.linalg.norm(hi - lo))))
        return out

    def find_points(self, pb: np.ndarray, joints: Dict[str, float], blade_table: Optional[np.ndarray] = None,
                    stamp: float = 0.0, blade_R: Optional[np.ndarray] = None, min_points: int = CLUMP_MIN,
                    min_extent: float = CLUMP_MIN_M, source: Optional[str] = None,
                    joints_window: Optional[List[Dict[str, float]]] = None) -> List[PersonPoint]:
        """Clumps near the shoulder among base_link points that aren't robot, paddle, table, net, floor or (with a
        source) its learned empty scene."""
        if self.motion_pad_s > 0 and source is not None:
            pb, joints_window = self._moving(source, stamp, pb, joints, blade_table, blade_R, joints_window)
        p, _ = self.residual_np(source, pb, joints, blade_table, blade_R, joints_window=joints_window)
        return self.clumps(p, stamp, min_points, min_extent)

    def _moving(self, source: str, stamp: float, pb: np.ndarray, joints: Dict[str, float],
                blade_table: Optional[np.ndarray], blade_R: Optional[np.ndarray],
                joints_window: Optional[List[Dict[str, float]]]):
        """(motion_pad_s > 0) the points without the paddle where it was / will be within +- the pad at its speed, and
        the joint settings to mask the robot at (the window + the same extrapolation), from this source's last frame."""
        prev = self._prev_q.get(source)
        self._prev_q[source] = (stamp, dict(joints), None if blade_table is None else np.asarray(blade_table, float))
        if prev is None or not 1e-3 < stamp - prev[0] < MOTION_DT_MAX_S:
            return pb, joints_window
        dt, pad = stamp - prev[0], self.motion_pad_s
        v = {j: (joints[j] - prev[1][j]) / dt for j in joints if j in prev[1]}
        win = joints_window
        if v and max(abs(x) for x in v.values()) >= 0.05:
            win = list(joints_window or ()) + [{**joints, **{j: joints[j] + v[j] * k * pad for j in v}}
                                               for k in MOTION_STEPS]
        if blade_table is not None and prev[2] is not None and len(pb):
            vb = (np.asarray(blade_table, float) - prev[2]) / dt
            p = pb @ self.table.R.T + self.table.t
            drop = np.zeros(len(pb), bool)
            for k in MOTION_STEPS:
                drop |= self._in_paddle(p, np.asarray(blade_table, float) + vb * k * pad, blade_R)
            pb = pb[~drop]
        return pb, win

    def _engine(self):
        """The GPU engine (roplay.rally.watch_gpu), or None: the numpy path (no CUDA, ROPLAY_WATCH_GPU=0, or after a
        GPU error in this process)."""
        if not self.gpu:
            return None
        from roplay.rally import watch_gpu

        return watch_gpu.engine()

    def _gpu_failed(self, e: BaseException) -> None:
        from roplay.rally import watch_gpu

        watch_gpu.disable(f"{type(e).__name__}: {e}")

    @property
    def backend(self) -> str:
        eng = self._engine()
        return "numpy" if eng is None else f"torch-{eng.dev.type}"

    def warm(self) -> str:
        """Build what the first frame would (the self filter, the GPU engine, its tables and kernels) before the stage
        starts: a frame of nothing through each of this watch's sources. Returns the backend."""
        _robot().self_filter
        eng = self._engine()
        if eng is not None:
            for src in self.latest:  # one pixel / one point: the kernels and tables, not a real frame's size
                data = np.full((1, 1), 1000, np.uint16) if src == "head_depth" else np.zeros((1, 3))  # 1 m / origin
                try:
                    eng.find_source(self, src, data, {})
                except Exception as e:  # noqa: BLE001
                    self._gpu_failed(e)
                    break
        return self.backend

    def find_source(self, source: str, data: np.ndarray, joints: Dict[str, float],
                    blade_table: Optional[np.ndarray] = None, blade_R: Optional[np.ndarray] = None,
                    stamp: float = 0.0, joints_window: Optional[List[Dict[str, float]]] = None) -> List[PersonPoint]:
        """One frame of any source -> its clumps (no state changed). On the GPU when there is one (watch_gpu)."""
        if self.motion_pad_s > 0:  # (pp-robotpath, flag) the moving-arm mask: points first, then the same steps
            lidar = source != "head_depth"
            return self.find_points(self.frame_points(source, data, joints), joints, blade_table, stamp, blade_R,
                                    min_points=8 if lidar else CLUMP_MIN,
                                    min_extent=LIDAR_CLUMP_MIN_M if lidar else CLUMP_MIN_M, source=source,
                                    joints_window=joints_window)
        eng = self._engine()
        if eng is not None:
            try:
                return eng.find_source(self, source, data, joints, blade_table, blade_R, stamp, joints_window)
            except Exception as e:  # noqa: BLE001 -- the numpy path below gives the same answer
                self._gpu_failed(e)
        return self.find_source_np(source, data, joints, blade_table, blade_R, stamp, joints_window)

    def find_source_np(self, source: str, data: np.ndarray, joints: Dict[str, float],
                       blade_table: Optional[np.ndarray] = None, blade_R: Optional[np.ndarray] = None,
                       stamp: float = 0.0, joints_window: Optional[List[Dict[str, float]]] = None) -> List[PersonPoint]:
        lidar = source != "head_depth"
        return self.find_points(self.frame_points(source, data, joints), joints, blade_table, stamp, blade_R,
                                min_points=8 if lidar else CLUMP_MIN,
                                min_extent=LIDAR_CLUMP_MIN_M if lidar else CLUMP_MIN_M, source=source,
                                joints_window=joints_window)

    def find(self, depth_u16: np.ndarray, joints: Dict[str, float], blade_table: Optional[np.ndarray] = None,
             stamp: float = 0.0, blade_R: Optional[np.ndarray] = None) -> List[PersonPoint]:
        return self.find_source("head_depth", depth_u16, joints, blade_table, blade_R, stamp)

    def update(self, stamp: float, depth_u16: np.ndarray, joints: Dict[str, float],
               blade_table: Optional[np.ndarray] = None, blade_R: Optional[np.ndarray] = None) -> List[PersonPoint]:
        """A head depth frame (joints: at its capture)."""
        t0 = time.perf_counter()
        pts = self.find(depth_u16, joints, blade_table, stamp, blade_R)
        self.latest["head_depth"] = (stamp, pts)
        self.proc_ms.append((time.perf_counter() - t0) * 1e3)
        return pts

    def update_points(self, source: str, stamp: float, points_base: np.ndarray, joints: Dict[str, float],
                      blade_table: Optional[np.ndarray] = None, blade_R: Optional[np.ndarray] = None,
                      joints_window: Optional[List[Dict[str, float]]] = None) -> List[PersonPoint]:
        """A LiDAR sweep (or any point source) already in base_link (roplay.perception.lidar.scan_to_base).
        joints_window: the joints across the sweep's capture (SenseLoop's joint record), if known."""
        t0 = time.perf_counter()
        pts = self.find_source(source, points_base, joints, blade_table, blade_R, stamp, joints_window)
        self.latest[source] = (stamp, pts)
        self.proc_ms.append((time.perf_counter() - t0) * 1e3)
        return pts

    def _balls(self, now: float):
        """The tracked balls of the last BALL_LOOK_S: [(stamp, position, 3-sigma m)], by stamp."""
        out = []
        seen = self.ball_source()
        for stamp, obs in reversed(seen[-BALL_TAIL:]):
            if now - stamp > BALL_LOOK_S:
                break
            if obs is not None:
                sig = float(np.sqrt(max(0.0, np.max(np.linalg.eigvalsh(np.asarray(obs.cov_m2, float))))))
                if HONEST_COV:  # (pp-detect4) the honest covariance's depth sigma reaches 0.6 m at 4 m: don't let
                    sig = min(sig, BALL_SIG_CAP_M)  # a far ball's depth spread explain a person's points away
                out.append((float(obs.stamp_s), np.asarray(obs.pos_table_m, float), 3.0 * sig))
        return sorted(out, key=lambda b: b[0])

    def points(self, now: float) -> List[PersonPoint]:
        out = []
        for src, (stamp, pts) in self.latest.items():
            age = now - stamp
            if age > self.keep[src]:
                return [PersonPoint(now, self.shoulder.copy(), f"no {src}")]
            pull = self.person_speed * max(0.0, age)  # watch_timing rule 2: where they may have walked since
            balls = self._balls(now) if self.ball_source is not None else []
            for q in pts:
                if balls and ball_explains(q, src, balls):  # all of the clump is where a tracked ball was
                    continue
                v = q.pos_table_m - self.shoulder
                d = float(np.linalg.norm(v))
                out.append(q if pull <= 0 or d <= 0 else
                           PersonPoint(q.stamp_s, self.shoulder + v * (max(0.0, d - pull) / d), q.name))
        return out
