"""Task starts for the nav sim bench when home has no room for the task (sim2-infra2, 12-22).

follow needs a free line of 1.9 m ahead of the robot for its leader, giveway one of 3-4.5 m for the oncoming person.
In the cluttered generated worlds home often has neither (test_v1 baseline: follow and giveway skipped 117 / 117 jobs,
"no open line from home"). doorway got a second, shorter run-up; follow and giveway get a moved start: the nearest
free cell to home (truth clearance >= the task's start clearance) that has the line.

Home is always tried first, with the old rule (`heading_from`: home's heading, then +-15 deg steps), so a scene that
ran before runs bit-identically. The search is deterministic (grid order by distance, no rng draws).

    start = first_start(occ, home, lead=1.9, need=0.62)          # (x, y, heading, moved_m) or None
    for st in starts(occ, home, lead=1.9, need=0.62): ...        # home first, then moved starts nearest first
"""

from __future__ import annotations

import math
from typing import Iterator, Optional, Tuple

import numpy as np

STRIDE_M = 0.20  # m: moved starts are tried on this lattice (the Occ grid is finer)
MAX_MOVED = 300  # candidate cells tried before giving up (nearest first)
MAX_MOVE_M = 12.0  # m: no start farther than this from home


def free_line(occ, x: float, y: float, th: float, length: float, need: float) -> bool:
    """Every point of the segment (5 cm steps) has truth clearance >= need (nav_simbench._free_line's rule)."""
    for f in np.linspace(0.0, length, max(2, int(length / 0.05))):
        if occ.at(x + f * math.cos(th), y + f * math.sin(th)) < need:
            return False
    return True


def heading_from(occ, x: float, y: float, h0: float, line: float, need: float) -> Optional[float]:
    """The first heading with `line` m of free line: h0, then h0 -+15, -+30 ... deg (nav_simbench._place_walker's order)."""
    for k in range(24):
        th = h0 + (k // 2 + 1) * (1 if k % 2 else -1) * math.radians(15) if k else h0
        if free_line(occ, x, y, th, line, need):
            return th
    return None


def _cells(occ, home: Tuple[float, float], need: float) -> Iterator[Tuple[float, float]]:
    """Free cells (inside a room, clearance >= need) on the STRIDE_M lattice, nearest to home first."""
    step = max(1, int(round(STRIDE_M / occ.res)))
    ok = occ.inside & (occ.clear >= need)
    lat = np.zeros_like(ok)
    lat[::step, ::step] = True
    ij = np.argwhere(ok & lat)
    if not len(ij):
        return
    xs, ys = occ.xs[ij[:, 0]], occ.ys[ij[:, 1]]
    d = np.hypot(xs - home[0], ys - home[1])
    order = np.lexsort((ys, xs, d))  # (ties broken by position: deterministic)
    for n, k in enumerate(order):
        if n >= MAX_MOVED or d[k] > MAX_MOVE_M:
            return
        yield float(xs[k]), float(ys[k])


def starts(occ, home: Tuple[float, float, float], line: float, need: float,
           moved: bool = True) -> Iterator[Tuple[float, float, float, float]]:
    """(x, y, heading, moved_m) with `line` m of free line ahead: home first (the old rule), then moved starts."""
    hx, hy, h0 = home
    th = heading_from(occ, hx, hy, h0, line, need)
    if th is not None:
        yield hx, hy, th, 0.0
    if not moved:
        return
    for x, y in _cells(occ, (hx, hy), need):
        if math.dist((x, y), (hx, hy)) < 1e-6:
            continue
        # (the heading from a moved start: towards home's own heading first, so a start keeps the room's sense)
        th = heading_from(occ, x, y, h0, line, need)
        if th is not None:
            yield x, y, th, round(math.dist((x, y), (hx, hy)), 3)


def first_start(occ, home: Tuple[float, float, float], line: float, need: float,
                moved: bool = True) -> Optional[Tuple[float, float, float, float]]:
    return next(starts(occ, home, line, need, moved), None)


__all__ = ["MAX_MOVED", "STRIDE_M", "first_start", "free_line", "heading_from", "starts"]
