"""A ping pong table from head depth looks, by fitting its known rectangle to what was seen AND what was seen through
(nav-fix1, 12-22). Replaces the single-look reading (table_eyes.pingpong_table) in "take your spot at the table".

Why: one look's table (the eyes' rectangle, its near edge and the top's ends along it) is right only when the robot
looks square at a long side. From an end, a corner, or beside the table looking along it -- where a follow leaves the
robot -- it was 0.6-1.6 m off or 90 deg turned (sim2-realism 12-22; nav_sim2_nav-fix1.md has the table by view).

How (`TopEvidence`, `fit_table`):
- **Top cells**: head depth points at the top's height (PP_TOP +- TOP_BAND) on a map grid, where nothing stands
  above them (a wall or a person is points at every height; the top is a surface with air over it -- the net, 0.15 m,
  is under ABOVE_Z).
- **Seen-through cells**: every depth ray that ends below the top's height crossed that height somewhere on its way
  down: there, at that height, there is no table. This is the evidence the single look lacked: it tells where the
  table is NOT, so a partial view can't slide it.
- **Fit**: the ITTF rectangle (2.74 x 1.525 m) at every heading (1 deg, then 0.25 deg) and every placement (a box
  sum over the grid): score = top cells inside - FREE_W x seen-through cells inside. The best wins.
- **Confidence** (`TableFit.spread_along / spread_across`): how far the placement can slide and score within
  SLIDE_TOL of the best -- an end never seen leaves the table free to slide along its length. The caller looks again
  from elsewhere when a spread is over its tolerance.
Several looks (head yaws, pitches, base headings) add to one evidence; the robot must not move between them except
by known map poses (each look carries its own pose).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

from roplay.runtime.navigation.places import Pose, TableBox

PP_L, PP_W, PP_TOP = 2.74, 1.525, 0.76  # m (ITTF; table_eyes.PP_LENGTH / PP_WIDTH / PP_TOP)
CELL = 0.025  # m, the evidence grid
TOP_BAND = 0.04  # m round the top's height (the head depth's noise at 3-4 m: floor_card's z^2.3 model, ~1-3 cm)
ABOVE_Z = PP_TOP + 0.22  # m: points over this in a cell make it not-a-top (the net reaches 0.91 m)
FREE_BELOW = PP_TOP - 0.08  # m: a ray ending under this crossed the top's height on its way
RANGE = 4.5  # m from the camera for top points (head depth: 5 m, noisy past 4)
FREE_RANGE = 5.0  # m for the rays that end under the top (their crossing is 0.4-0.5 of the way: noise matters less)
RIVAL_DEG = 10.0  # deg: a heading this far from the best that scores nearly as well (RIVAL_TOL) -> not sure
RIVAL_TOL = 0.03
TOP_MIN = 2  # points in a cell to be a top cell
FREE_MIN = 2  # rays through a cell to be a seen-through cell
FREE_W = 2.0  # a seen-through cell inside the rectangle costs this many top cells
SLIDE_TOL = 0.02  # of the best score: placements within it are as good (the spread)
MIN_TOP_CELLS = 150  # top cells (0.09 m^2 at 2.5 cm) for any fit at all
COMP_GAP = 0.15  # m: top cells nearer than this are one table (a second table stands >= 1 m away)
NET_Z = (PP_TOP + 0.05, PP_TOP + 0.17)  # m: the net (15.25 cm over the top, ITTF)
NET_W = 3.0  # a net cell on the rectangle's middle line (+-NET_BAND) is worth this many top cells
NET_BAND, NET_OVER = 0.05, 0.15  # m: the middle line's half width; the net's overhang past each side (ITTF 15.25 cm)
VCELL = 0.10  # m, the vantage check's grid (floor seen / something standing)
FLOOR_Z, OBST_TOP = 0.04, 1.9  # m: floor points under FLOOR_Z; standing things up to OBST_TOP
OBST_RANGE = 3.5  # m from the camera for standing things (the head depth's noise grows as z^2.3: measured)
OBST_MIN = 4  # points in a VCELL cell to be something standing (single outliers are not)
VANTAGE_R = 0.50  # m round a vantage: nothing standing, and the floor seen in VANTAGE_FLOOR of the cells
VANTAGE_FLOOR = 0.4
VANTAGE_EDGE = 1.3  # m from the top's edge to a vantage (the whole table in a 5-yaw sweep at 1.3-2.5 m)


@dataclass
class TopEvidence:
    """Map-frame grid counts: top points and seen-through rays per cell (dict (i, j) -> n), plus 'above' points."""
    top: dict = field(default_factory=dict)
    free: dict = field(default_factory=dict)
    above: dict = field(default_factory=dict)
    net: dict = field(default_factory=dict)  # points at the net's height (NET_Z): its line marks the table's middle
    floor: dict = field(default_factory=dict)  # floor points (|z| < FLOOR_Z): the floor seen there (vantage's check)
    obst: dict = field(default_factory=dict)  # anything standing (FLOOR_Z..OBST_TOP)
    looks: int = 0

    def add(self, pts_floor: np.ndarray, cam_floor: Sequence[float], pose: Pose) -> None:
        """One look: floor-frame points (base_link x / y, z over the floor: table_eyes.head_points) and the camera's
        position in that frame (x, y, z over the floor), seen from map pose `pose`."""
        pts = np.asarray(pts_floor, float)
        if not len(pts):
            return
        cam = np.asarray(cam_floor, float)
        rng = np.linalg.norm(pts - cam, axis=1)
        far = np.isfinite(rng) & (rng >= RANGE) & (rng < FREE_RANGE)
        pts, far_pts = pts[(rng < RANGE) & np.isfinite(rng)], pts[far]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        rot = np.array([[c, -s], [s, c]])

        def to_map(xy):
            return xy @ rot.T + np.asarray(pose[:2], float)
        z = pts[:, 2]
        _count(self.top, to_map(pts[np.abs(z - PP_TOP) < TOP_BAND, :2]))
        _count(self.above, to_map(pts[z > ABOVE_Z, :2]))
        _count(self.net, to_map(pts[(z > NET_Z[0]) & (z < NET_Z[1]), :2]))
        _count(self.floor, to_map(pts[np.abs(z) < FLOOR_Z, :2]), VCELL)
        near = np.linalg.norm(pts - cam, axis=1) < OBST_RANGE  # (past it the depth's outliers and flying pixels
        #                                                         scatter "things" over open floor: rehearsal pproom 0)
        _count(self.obst, to_map(pts[near & (z >= FLOOR_Z + 0.02) & (z < OBST_TOP), :2]), VCELL)
        if cam[2] > PP_TOP + 0.05:
            lo = np.vstack([pts[z < FREE_BELOW], far_pts[far_pts[:, 2] < FREE_BELOW]])
            t = (cam[2] - PP_TOP) / (cam[2] - lo[:, 2])
            _count(self.free, to_map(cam[:2] + t[:, None] * (lo[:, :2] - cam[:2])))
        self.looks += 1

    def cells(self) -> Tuple[np.ndarray, np.ndarray]:
        """(top cell centres, seen-through cell centres), map frame. A top cell has nothing over it; a cell is
        seen-through when the rays through it outnumber its top points."""
        top = [k for k, n in self.top.items() if n >= TOP_MIN and self.above.get(k, 0) < max(2, n // 2)]
        free = [k for k, n in self.free.items() if n >= FREE_MIN and n > self.top.get(k, 0)]
        return _centres(top), _centres(free)

    def net_cells(self) -> np.ndarray:
        """Cells with the net's points (NET_Z over the floor, nothing over ABOVE_Z), map frame centres."""
        return _centres([k for k, n in self.net.items() if n >= TOP_MIN and self.above.get(k, 0) < 2])


def _centres(keys) -> np.ndarray:
    return (np.array(keys, float).reshape(-1, 2) + 0.5) * CELL


def _count(d: dict, xy: np.ndarray, cell: float = CELL) -> None:
    if not len(xy):
        return
    ij = np.floor(xy / cell).astype(np.int64)
    u, n = np.unique(ij, axis=0, return_counts=True)
    for (i, j), k in zip(u.tolist(), n.tolist()):
        d[(i, j)] = d.get((i, j), 0) + k


@dataclass
class TableFit:
    x: float
    y: float
    axis: float  # rad, the long axis (either way: [0, pi))
    score: float
    n_top: int  # top cells of the chosen table
    inside: float  # share of those inside the fitted rectangle
    spread_along: float  # m the placement slides along the long axis within SLIDE_TOL of the best
    spread_across: float
    rival: float = 0.0  # the best score at a heading RIVAL_DEG or more off, over this one's (1.0: as good)

    def box(self) -> TableBox:
        """As places.TableBox: yaw = the long axis + 90 deg (the near face is a long side), depth = the width."""
        return TableBox(self.x, self.y, self.axis + math.pi / 2, PP_W, PP_L)

    def sure(self, tol: float = 0.10) -> bool:
        return (self.spread_along <= tol and self.spread_across <= tol and self.inside >= 0.85
                and self.rival < 1.0 - RIVAL_TOL)


def _component(top: np.ndarray, hint: Optional[Tuple[float, float]]) -> np.ndarray:
    """The top cells of one table: the connected group (COMP_GAP) nearest `hint` (map xy), else the biggest."""
    lo = top.min(0)
    ij = np.floor((top - lo) / CELL).astype(int)
    g = np.zeros(ij.max(0) + 1, bool)
    g[ij[:, 0], ij[:, 1]] = True
    r = max(1, int(round(COMP_GAP / CELL)))
    lab, k = ndimage.label(ndimage.binary_dilation(g, iterations=r))
    if k <= 1:
        return top
    cl = lab[ij[:, 0], ij[:, 1]]
    sizes = np.bincount(cl, minlength=k + 1)
    if hint is None:
        pick = int(np.argmax(sizes[1:]) + 1)
    else:
        best = None
        for c in range(1, k + 1):
            sel = top[cl == c]
            if len(sel) < MIN_TOP_CELLS // 3:
                continue
            d = float(np.min(np.hypot(sel[:, 0] - hint[0], sel[:, 1] - hint[1])))
            if best is None or d < best[0]:
                best = (d, c)
        pick = best[1] if best is not None else int(np.argmax(sizes[1:]) + 1)
    return top[cl == pick]


def _place(top: np.ndarray, free: np.ndarray, th: float, pad: float, net: Optional[np.ndarray] = None):
    """The best placement of the rectangle at heading `th`: (score, centre (map), spread along, spread across). `net`:
    net cells (map): each on the placement's middle line (across the table, +-NET_BAND, NET_OVER past the sides) adds
    NET_W."""
    c, s = math.cos(th), math.sin(th)
    R = np.array([[c, s], [-s, c]])  # map -> table frame
    tp, fp = top @ R.T, free @ R.T
    lo = tp.min(0) - pad
    hi = tp.max(0) + pad
    shape = np.ceil((hi - lo) / CELL).astype(int) + 1
    gt = np.zeros(shape)
    ij = np.floor((tp - lo) / CELL).astype(int)
    np.add.at(gt, (ij[:, 0], ij[:, 1]), 1.0)
    fij = np.floor((fp - lo) / CELL).astype(int)
    ok = np.all((fij >= 0) & (fij < shape), axis=1)
    np.add.at(gt, (fij[ok, 0], fij[ok, 1]), -FREE_W)
    nl, nw = int(round(PP_L / CELL)), int(round(PP_W / CELL))
    if shape[0] < nl or shape[1] < nw:
        gt = np.pad(gt, ((0, max(0, nl - shape[0])), (0, max(0, nw - shape[1]))))
    S = np.pad(gt.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    box = S[nl:, nw:] - S[:-nl, nw:] - S[nl:, :-nw] + S[:-nl, :-nw]
    if net is not None and len(net):
        box = box + NET_W * _net_band(net @ R.T, lo, gt.shape, nl, nw)[:box.shape[0], :box.shape[1]]
    k = np.unravel_index(int(np.argmax(box)), box.shape)
    best = float(box[k])
    near = np.argwhere(box >= best - SLIDE_TOL * max(best, 1.0))
    sp_a = float(np.ptp(near[:, 0])) * CELL
    sp_c = float(np.ptp(near[:, 1])) * CELL
    mid = near.mean(0)  # (the middle of the equally good placements)
    u = lo[0] + (mid[0] + nl / 2) * CELL
    v = lo[1] + (mid[1] + nw / 2) * CELL
    cx, cy = R.T @ np.array([u, v])
    return best, (float(cx), float(cy)), sp_a, sp_c


def _net_band(npt: np.ndarray, lo: np.ndarray, shape, nl: int, nw: int) -> np.ndarray:
    """Per placement (i, j) of _place's box: the net cells on its middle line (NET_BAND), NET_OVER past its sides."""
    nb, no = max(1, int(round(NET_BAND / CELL))), int(round(NET_OVER / CELL))
    g = np.zeros((shape[0] + nl, shape[1] + 2 * no))
    ij = np.floor((npt - lo) / CELL).astype(int)
    ok = np.all((ij >= 0) & (ij < np.array(shape)), axis=1)
    np.add.at(g, (ij[ok, 0], ij[ok, 1] + no), 1.0)
    S = np.pad(g.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    h, w = 2 * nb + 1, nw + 2 * no
    band = S[h:, w:] - S[:-h, w:] - S[h:, :-w] + S[:-h, :-w]  # (rows r..r+h, padded cols j..j+w)
    r0 = nl // 2 - nb
    return band[r0:, :]


def fit_table(ev: TopEvidence, hint: Optional[Tuple[float, float]] = None,
              axis_hint: Optional[float] = None) -> Optional[TableFit]:
    """The ITTF rectangle that best explains the evidence (module doc), or None (too little top seen). `hint`: a map
    point near the wanted table (the person, who stands at it); `axis_hint`: search only within 30 deg of it."""
    top, free = ev.cells()
    if len(top) < MIN_TOP_CELLS:
        return None
    top = _component(top, hint)
    if len(top) < MIN_TOP_CELLS:
        return None
    m = top.mean(0)
    free = free[np.hypot(free[:, 0] - m[0], free[:, 1] - m[1]) < PP_L + 1.0]
    net = ev.net_cells()
    net = net[np.hypot(net[:, 0] - m[0], net[:, 1] - m[1]) < PP_L] if len(net) else net
    pad = PP_L
    if axis_hint is None:
        ths = np.radians(np.arange(0.0, 180.0, 1.0))
    else:
        ths = axis_hint + np.radians(np.arange(-30.0, 30.01, 1.0))
    scores = [(_place(top, free, float(t), pad, net)[0], float(t)) for t in ths]
    s0, t0 = max(scores)
    off = [sc for sc, t in scores if abs(math.remainder(2 * (t - t0), 2 * math.pi)) / 2 > math.radians(RIVAL_DEG)]
    rival = max(off) / s0 if off and s0 > 0 else 0.0
    fine = t0 + np.radians(np.arange(-1.0, 1.01, 0.25))
    best = None
    for t in fine:
        got = _place(top, free, float(t), pad, net)
        if best is None or got[0] > best[0][0]:
            best = (got, float(t))
    (score, (cx, cy), sa, sc), th = best
    c, s = math.cos(th), math.sin(th)
    rel = (top - [cx, cy]) @ np.array([[c, -s], [s, c]])
    inside = float(np.mean((np.abs(rel[:, 0]) <= PP_L / 2 + CELL) & (np.abs(rel[:, 1]) <= PP_W / 2 + CELL)))
    return TableFit(cx, cy, th % math.pi, score, len(top), inside, sa, sc, round(float(rival), 3))


def look_evidence(ev: TopEvidence, frames, pose: Pose) -> None:
    """Add one head frame (perception.eyes.scene.HeadFrames, twin or robot) seen from map pose `pose`."""
    from roplay.perception.camera import depth_reading
    from roplay.perception.eyes.scene import _Robot
    from roplay.runtime.navigation.table_eyes import head_points

    R = _Robot.get()
    rd = depth_reading(R.P, R.geo, "head_depth", frames.joints)
    T = np.asarray(rd.T)
    pts, _ = head_points(frames, max_range=FREE_RANGE)
    ev.add(pts, (float(T[0, 3]), float(T[1, 3]), float(T[2, 3]) + R.base_z), pose)


def top_dist(fit: TableFit, x, y):
    """Distance (m, arrays fine) from map points to the fitted top's footprint with the net's overhang (NET_OVER past
    each side at the middle: an arm meets it before the top's edge); <= 0 inside."""
    c, s = math.cos(fit.axis), math.sin(fit.axis)
    dx, dy = np.asarray(x, float) - fit.x, np.asarray(y, float) - fit.y
    a, b = np.abs(c * dx + s * dy), np.abs(-s * dx + c * dy)

    def rect(ha, hb):
        u, v = a - ha, b - hb
        return np.where((u > 0) | (v > 0), np.hypot(np.maximum(u, 0.0), np.maximum(v, 0.0)), np.maximum(u, v))
    return np.minimum(rect(PP_L / 2, PP_W / 2), rect(0.01, PP_W / 2 + NET_OVER))


def far_end(fit: TableFit, person_xy: Tuple[float, float]) -> int:
    """+1 / -1: the end of the long axis (cos axis, sin axis) AWAY from the person (theirs is the other)."""
    ux, uy = math.cos(fit.axis), math.sin(fit.axis)
    return -1 if (person_xy[0] - fit.x) * ux + (person_xy[1] - fit.y) * uy >= 0 else 1


def vantage(fit: TableFit, pose: Pose, ev: Optional[TopEvidence] = None) -> List[Pose]:
    """Where to look from next when a fit is unsure: 8 directions round the table (the sides' and ends' middles, the
    corners' diagonals), VANTAGE_EDGE from the top's edge, facing its centre; with `ev`, only where the looks saw
    the floor and nothing standing (VANTAGE_R); nearest the robot first."""
    out = []
    for k in range(8):
        a = fit.axis + k * math.pi / 4
        ca, sa = math.cos(k * math.pi / 4), math.sin(k * math.pi / 4)
        # (the ray from the centre leaves the rectangle at t: the smaller of the two half-extents over the direction)
        t = min(PP_L / 2 / max(abs(ca), 1e-9), PP_W / 2 / max(abs(sa), 1e-9))
        d = t + VANTAGE_EDGE
        x, y = fit.x + d * math.cos(a), fit.y + d * math.sin(a)
        out.append((x, y, math.atan2(fit.y - y, fit.x - x)))
    out.sort(key=lambda p: math.dist(p[:2], pose[:2]))
    if ev is None:
        return out
    seen = [q for q in out if _clear_floor(ev, q[0], q[1])]  # (the floor seen there first; else nothing seen standing)
    return seen + [q for q in out if q not in seen and not standing_near(ev, q[0], q[1], VANTAGE_R)]


def standing_near(ev: TopEvidence, x: float, y: float, r: float = 0.40) -> bool:
    """Something standing (FLOOR_Z..OBST_TOP: a wall, a chair, a person) seen within `r` of map (x, y)."""
    k = int(math.ceil(r / VCELL))
    i0, j0 = int(math.floor(x / VCELL)), int(math.floor(y / VCELL))
    return any(ev.obst.get((i0 + di, j0 + dj), 0) >= OBST_MIN for di in range(-k, k + 1) for dj in range(-k, k + 1)
               if math.hypot(di, dj) * VCELL <= r)


def _clear_floor(ev: TopEvidence, x: float, y: float) -> bool:
    r = int(math.ceil(VANTAGE_R / VCELL))
    i0, j0 = int(math.floor(x / VCELL)), int(math.floor(y / VCELL))
    n = seen = 0
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            if math.hypot(di, dj) * VCELL > VANTAGE_R:
                continue
            k = (i0 + di, j0 + dj)
            if ev.obst.get(k, 0) >= OBST_MIN:
                return False
            n += 1
            seen += ev.floor.get(k, 0) > 0
    return seen >= VANTAGE_FLOOR * n


__all__ = ["TableFit", "TopEvidence", "far_end", "fit_table", "look_evidence", "standing_near", "top_dist", "vantage"]
