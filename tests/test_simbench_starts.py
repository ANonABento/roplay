"""sim2-infra2: follow / giveway starts when home has no room (simbench_starts). Home keeps the old rule (scenes that
ran before are unchanged: pinned against nav_simbench._place_walker), a moved start has the line and the clearance."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from roplay.runtime.navigation import simbench_starts as SS
from roplay.runtime.navigation.simbench_rooms import WALKER, Occ, procedural

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


class _Grid:
    """A fake Occ: a 6 x 3 m room with clearance = distance to its walls, a 1 x 3 m block in front of home."""

    res = 0.05

    def __init__(self, block: bool = True):
        self.xs = np.arange(0.025, 6.0, self.res)
        self.ys = np.arange(0.025, 3.0, self.res)
        gx, gy = np.meshgrid(self.xs, self.ys, indexing="ij")
        c = np.minimum.reduce([gx, 6.0 - gx, gy, 3.0 - gy])
        if block:  # (a box at x 1.4-1.9 over the room's lower 2 m: home at (0.7, 0.7) facing +x sees it 0.7 m ahead)
            dx = np.maximum(np.maximum(1.4 - gx, gx - 1.9), 0.0)
            dy = np.maximum(gy - 2.0, 0.0)
            c = np.minimum(c, np.where((dx == 0) & (dy == 0), 0.0, np.hypot(dx, dy)))
        self.clear, self.inside = c, np.ones_like(c, bool)

    def at(self, x, y):
        i = min(max(int(x / self.res), 0), len(self.xs) - 1)
        j = min(max(int(y / self.res), 0), len(self.ys) - 1)
        return float(self.clear[i, j])


def test_home_first_and_old_heading_order():
    occ = _Grid(block=False)
    st = SS.first_start(occ, (1.0, 1.5, 0.0), 1.9, 0.62)
    assert st == (1.0, 1.5, 0.0, 0.0)  # home, its own heading: the old rule's first try


def test_moved_start_has_the_line_and_clearance():
    occ = _Grid()
    home = (0.7, 0.7, 0.0)
    assert SS.first_start(occ, home, 1.9, 0.62, moved=False) is None  # (the block: no line from home)
    x, y, th, moved = SS.first_start(occ, home, 1.9, 0.62)
    assert moved > 0 and occ.at(x, y) >= 0.62
    assert SS.free_line(occ, x, y, th, 1.9, 0.62)
    assert moved == pytest.approx(math.dist((x, y), home[:2]), abs=1e-3)


def test_starts_deterministic_nearest_first():
    occ = _Grid()
    a = list(SS.starts(occ, (0.7, 0.7, 0.0), 1.9, 0.62))[:10]
    b = list(SS.starts(occ, (0.7, 0.7, 0.0), 1.9, 0.62))[:10]
    assert a == b and [s[3] for s in a] == sorted(s[3] for s in a)


@pytest.mark.parametrize("seed", [0, 2, 7])
def test_follow_start_at_home_is_the_old_rule(seed):
    """A scene whose home has the line: the same heading, walker start and route as before sim2-infra2."""
    import nav_simbench as NS

    class _Rig:
        sc = procedural(seed)

    occ = Occ(_Rig.sc.house, skip=lambda s: s.group == WALKER)
    old = NS._place_walker(_Rig, None, occ, 1.6)
    if old is None:
        pytest.skip("home has no line in this scene")
    rng_old, rng_new = NS._rng(seed, "follow"), NS._rng(seed, "follow")
    route_old = NS._walker_route(occ, rng_old, old[1], avoid=_Rig.sc.house.home[:2])
    got = NS._follow_start(occ, rng_new, _Rig.sc.house.home, True)
    if not route_old:
        return  # (the old rule skipped it: moving is allowed)
    hx, hy, th, moved, sxy, route, need = got
    assert (hx, hy) == _Rig.sc.house.home[:2] and moved == 0.0 and need == NS.START_CLEAR
    assert th == old[0] and sxy == old[1] and route == route_old
    assert NS._moved_col(moved, need) == {}  # (no new column on an old row)


@pytest.mark.parametrize("seed", [0, 2, 7])
def test_giveway_start_at_home_is_the_old_rule(seed):
    import nav_simbench as NS

    class _Rig:
        sc = procedural(seed)

    occ = Occ(_Rig.sc.house, skip=lambda s: s.group == WALKER)
    old = None
    for L in (4.5, 3.5, 3.0):
        old = NS._place_walker(_Rig, None, occ, L)
        if old is not None:
            break
    got = NS._giveway_start(occ, _Rig.sc.house.home)
    if old is None:
        assert got is None or got[3] > 0 or got[5] < NS.START_CLEAR
        return
    assert got[2] == old[0] and got[3] == 0.0 and got[4] == L
    assert (got[0] + L * math.cos(got[2]), got[1] + L * math.sin(got[2])) == pytest.approx(old[1])
