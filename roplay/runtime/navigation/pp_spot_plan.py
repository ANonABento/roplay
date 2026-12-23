"""pp_spot's own way round the table (nav-fix1, 12-22): a grid plan over what the looks saw, for drive_path.

What is in the way (`plan_round`): anything standing the head depth saw (table_fit.TopEvidence.obst: walls, chairs,
the second table's legs, people) kept R_OBST from the base's centre; the fitted table top (0.76 m: over the LiDAR band,
so our watch can't see it) kept R_TOP (the footprint's half-diagonal 0.52 m + margin: any heading); the person kept
R_PERSON. Floor never seen counts as free (our watch is the stop there). Dijkstra on a RES grid (explore.grid_dijkstra,
the middle of gaps preferred: explore.soft_cost), then straight legs where the line stays standable.

Why not the vendor's planner: it is what refused (normal_navi doesn't plan round a standing person beside the start);
and the geometric lanes (pp_spot.round_table) knew nothing of walls or a doorway the robot stands in.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
from scipy import ndimage

from roplay.runtime.navigation.places import Pose
from roplay.runtime.navigation.table_fit import OBST_MIN, PP_L, PP_W, VCELL, TableFit, TopEvidence

RES = 0.05  # m
MARGIN = 2.0  # m round the robot, the goal and the table
R_OBST = 0.38  # m from anything standing to the base's centre (the side 0.33 + 5 cm; the watch holds nearer)
R_TOP = 0.48  # m from the top's footprint (the side 0.33 + 15 cm; the soft cost keeps the middle; a turn nearer:
#               the keep-out stops it)
R_PERSON = 0.80  # m (their middle: ~0.25 m body + the base's side 0.33 + ~0.2 m)
UNSEEN_COST = 4.0  # x the step cost on floor no look saw (nor anything on it) within KNOWN_R: seen floor first
KNOWN_R = 0.30  # m
START_FREE = 0.35  # m round the start: standable whatever (the base stands there now: a doorway, by a wall)
GOAL_FREE = 0.25  # m round the goal: the same (it is behind setup_stand, which go_to's own approach checks; a wall
#                   R_OBST behind it read 3-5 cm near in the head depth's noise refused the plan, rehearsal pproom 0)


def plan_round(fit: TableFit, ev: TopEvidence, pose: Pose, goal_xy: Tuple[float, float],
               person: Optional[Tuple[float, float]], why: Optional[dict] = None) -> Optional[List[Tuple[float, float]]]:
    """The way (map xy points, the start left out) from `pose` to `goal_xy`, or None (no way on what was seen:
    `why["why"]` says which)."""
    why = {} if why is None else why
    from roplay.runtime.navigation.explore import grid_dijkstra, soft_cost

    corners = [fit_corner(fit, sa, sb) for sa in (-1, 1) for sb in (-1, 1)]
    xs = [pose[0], goal_xy[0]] + [c[0] for c in corners]
    ys = [pose[1], goal_xy[1]] + [c[1] for c in corners]
    x0, y0 = min(xs) - MARGIN, min(ys) - MARGIN
    nx = int(math.ceil((max(xs) + MARGIN - x0) / RES))
    ny = int(math.ceil((max(ys) + MARGIN - y0) / RES))
    gx, gy = np.meshgrid(x0 + (np.arange(nx) + 0.5) * RES, y0 + (np.arange(ny) + 0.5) * RES, indexing="ij")
    occ = np.zeros((nx, ny), bool)
    for (i, j), n in ev.obst.items():
        if n < OBST_MIN:
            continue
        a = int((((i + 0.5) * VCELL) - x0) / RES)
        b = int((((j + 0.5) * VCELL) - y0) / RES)
        if 0 <= a < nx and 0 <= b < ny:
            occ[a, b] = True
    clear = ndimage.distance_transform_edt(~occ) * RES if occ.any() else np.full(occ.shape, 9.0)
    top = _top_dist(fit, gx, gy)
    stand = (clear >= R_OBST) & (top >= R_TOP)
    if person is not None:
        stand &= np.hypot(gx - person[0], gy - person[1]) >= R_PERSON
    s0 = np.hypot(gx - pose[0], gy - pose[1]) <= START_FREE
    g0 = np.hypot(gx - goal_xy[0], gy - goal_xy[1]) <= GOAL_FREE
    stand |= (s0 | g0) & (top >= R_TOP - 0.1)
    si, sj = _cell(pose, x0, y0, nx, ny)
    gi, gj = _cell(goal_xy, x0, y0, nx, ny)
    if not stand[si, sj] or not stand[gi, gj]:
        why["why"] = (f"{'start' if not stand[si, sj] else 'goal'} not standable (clear {clear[gi, gj]:.2f}, top "
                      f"{top[gi, gj]:.2f})")
        return None
    soft = soft_cost(np.minimum(clear, top)) * np.where(_known(ev, x0, y0, nx, ny), 1.0, UNSEEN_COST)
    D, pred, idx, _ = grid_dijkstra(stand, soft, (si, sj), RES)
    if not np.isfinite(D[gi, gj]):
        why["why"] = "no way through on the grid"
        return None
    cells = []
    k = int(idx[gi, gj])
    ii, jj = np.nonzero(stand)
    root = int(idx[si, sj])
    while k != root and k >= 0:
        cells.append((int(ii[k]), int(jj[k])))
        k = int(pred[k])
    cells.reverse()
    pts = [tuple(pose[:2])] + [(x0 + (a + 0.5) * RES, y0 + (b + 0.5) * RES) for a, b in cells]
    return _shorten(pts, stand, x0, y0)[1:]


def _known(ev: TopEvidence, x0: float, y0: float, nx: int, ny: int) -> np.ndarray:
    """Cells within KNOWN_R of floor or something standing that a look saw."""
    k = np.zeros((nx, ny), bool)
    for d in (ev.floor, ev.obst):
        for (i, j) in d:
            a = int((((i + 0.5) * VCELL) - x0) / RES)
            b = int((((j + 0.5) * VCELL) - y0) / RES)
            if 0 <= a < nx and 0 <= b < ny:
                k[a, b] = True
    return ndimage.binary_dilation(k, iterations=max(1, int(KNOWN_R / RES)))


def fit_corner(fit: TableFit, sa: int, sb: int) -> Tuple[float, float]:
    c, s = math.cos(fit.axis), math.sin(fit.axis)
    a, b = sa * PP_L / 2, sb * PP_W / 2
    return fit.x + c * a - s * b, fit.y + s * a + c * b


def _top_dist(fit: TableFit, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    c, s = math.cos(fit.axis), math.sin(fit.axis)
    dx, dy = gx - fit.x, gy - fit.y
    a, b = np.abs(c * dx + s * dy) - PP_L / 2, np.abs(-s * dx + c * dy) - PP_W / 2
    return np.where((a > 0) | (b > 0), np.hypot(np.maximum(a, 0.0), np.maximum(b, 0.0)), np.maximum(a, b))


def _cell(xy, x0: float, y0: float, nx: int, ny: int) -> Tuple[int, int]:
    return (int(np.clip((xy[0] - x0) / RES, 0, nx - 1)), int(np.clip((xy[1] - y0) / RES, 0, ny - 1)))


def _shorten(pts: List[Tuple[float, float]], stand: np.ndarray, x0: float, y0: float) -> List[Tuple[float, float]]:
    out = [pts[0]]
    i = 0
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1 and not _line_ok(pts[i], pts[j], stand, x0, y0):
            j -= 1
        out.append(pts[j])
        i = j
    return out


def _line_ok(a, b, stand: np.ndarray, x0: float, y0: float) -> bool:
    n = int(math.dist(a, b) / (RES * 0.5)) + 2
    xs, ys = np.linspace(a[0], b[0], n), np.linspace(a[1], b[1], n)
    ii = np.clip(((xs - x0) / RES).astype(int), 0, stand.shape[0] - 1)
    jj = np.clip(((ys - y0) / RES).astype(int), 0, stand.shape[1] - 1)
    return bool(np.all(stand[ii, jj]))


__all__ = ["plan_round"]
