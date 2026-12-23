"""nav-goto3: the vendor's padding in one place (vendor_pad: today's numbers bit for bit by default, lowered by one
inflation), the fake vendor's padding knobs (doors open to normal_navi only where the body's side need fits), the plain
mode for our velocity loops (ROPLAY_NAV_PLAIN), normal_navi's speed for the watch, and goto3's pure helpers (the
handover pose, the route's first heading). Pure / fast: the bench is scripts/nav_simbench.py --grid."""

from __future__ import annotations

import math
import types

import numpy as np
import pytest

from roplay.runtime.navigation import arrive, goto2, goto3, smooth, vendor_pad


def test_today_numbers_unchanged(monkeypatch):
    monkeypatch.delenv(vendor_pad.INFL_ENV, raising=False)
    monkeypatch.delenv(vendor_pad.PLAIN_ENV, raising=False)
    assert vendor_pad.base_inflation() == 0.16 and not vendor_pad.plain_on()
    assert arrive.VENDOR_GOAL_CLEAR == pytest.approx(0.62) and arrive.STANDOFF_CLEAR == pytest.approx(0.69)
    assert smooth.VENDOR_SIDE == 0.15 and smooth.VENDOR_HOLD == 0.40 and smooth.HOLD_GAP == 0.45
    assert goto2.ENV_HOLD == 0.40 and goto2.PREFER == (0.51, 8.0)
    assert smooth.hold_gap() == smooth.HOLD_GAP
    d = vendor_pad.describe(0.16)
    assert d["smart_side"] == 0.15 and d["goal_clear"] == pytest.approx(0.62) and d["door_side"] == pytest.approx(0.498)
    assert not goto3.goto3_on()


def test_apply_lowers_every_vendor_number_and_restores():
    before = vendor_pad.apply(0.04)
    try:
        assert arrive.VENDOR_GOAL_CLEAR == pytest.approx(0.50) and arrive.STANDOFF_CLEAR == pytest.approx(0.57)
        assert smooth.VENDOR_SIDE == pytest.approx(0.03) and smooth.VENDOR_HOLD == pytest.approx(0.28)
        assert smooth.HOLD_GAP == pytest.approx(0.33) and goto2.ENV_HOLD == pytest.approx(0.28)
        assert goto2.PREFER[0] == pytest.approx(0.39)
    finally:
        vendor_pad.restore(before)
    assert smooth.HOLD_GAP == 0.45 and arrive.STANDOFF_CLEAR == pytest.approx(0.69) and goto2.PREFER == (0.51, 8.0)
    assert vendor_pad.door_side(0.04) * 2 < 0.76 < vendor_pad.door_side(0.16) * 2  # a 0.76 m door: open at 0.04 only


def test_plain_mode_hold_gap_and_vel_mode(monkeypatch):
    from roplay.runtime.navigation.real_nav import PLAIN_MODE, SMART_MODE, RealNavDriver

    w = types.SimpleNamespace(band=None)
    d = types.SimpleNamespace(guard=types.SimpleNamespace(watch=w))
    monkeypatch.delenv(vendor_pad.PLAIN_ENV, raising=False)
    assert RealNavDriver._vel_mode(d) == SMART_MODE and w.band is None
    monkeypatch.setenv(vendor_pad.PLAIN_ENV, "1")
    assert RealNavDriver._vel_mode(d) == PLAIN_MODE and w.band == smooth.BODY_BAND
    assert smooth.hold_gap() == smooth.PLAIN_HOLD_GAP and smooth.held(0.14) and not smooth.held(0.2)
    assert smooth.cap(0.2) > 0.0  # (0.45 would hold it)


def test_watch_band_sees_a_table_top_only_in_the_body_band():
    from roplay.runtime.navigation.fake_vendor import BASE_Z, FakeWorld
    from roplay.runtime.navigation.watch import ObstacleWatch

    w = ObstacleWatch(FakeWorld().profile(), BASE_Z)
    top = np.c_[np.full(20, 0.9), np.linspace(-0.3, 0.3, 20), np.full(20, 0.75 - BASE_Z)]  # a table edge, base frame
    from roplay.perception import lidar

    assert len(lidar.obstacles_2d(top, BASE_Z)) == 0
    assert len(lidar.obstacles_2d(top, BASE_Z, smooth.BODY_BAND)) == 20
    w.band = smooth.BODY_BAND  # (what _vel_mode sets under the plain mode)
    assert w.band == smooth.BODY_BAND


def test_navi_vx_env(monkeypatch):
    from roplay.runtime.navigation.real_nav import NAVI_VX_ENV, navi_vx

    monkeypatch.delenv(NAVI_VX_ENV, raising=False)
    assert navi_vx() == 0.7
    monkeypatch.setenv(NAVI_VX_ENV, "0.5")
    assert navi_vx() == 0.5
    monkeypatch.setenv(NAVI_VX_ENV, "2.0")
    assert navi_vx() == 0.7  # (never above the vendor's own top speed: the watch's band stays the worst case)


def _door_world(width: float, infl: float):
    """A wall along y at x = 2 with one door, normal_navi's planner over it (the fake's)."""
    from roplay.runtime.navigation.fake_vendor import PLAN_CLEAR, FakeWorld
    from roplay.runtime.navigation.house_twin import House, Solid
    from roplay.runtime.navigation.simbench_rooms import Door, _wall_with_doors

    S = []
    _wall_with_doors(S, "mid", 2.0, -2.0, 2.0, 2.0, [(2.0, width)])  # (offset from its start)
    for nm, (x0, y0, x1, y1) in {"s": (-1, -2, 5, -2), "n": (-1, 2, 5, 2), "w": (-1, -2, -1, 2), "e": (5, -2, 5, 2)}.items():
        S.append(Solid(nm, (x0 + x1) / 2, (y0 + y1) / 2, max(abs(x1 - x0) / 2, 0.05), max(abs(y1 - y0) / 2, 0.05), 0, 2.0,
                       kind="wall"))
    house = House([(-1.0, 5.0, -2.0, 2.0)], S, [], (0.0, 0.0, 0.0), {})
    w = FakeWorld(start=(0.0, 0.0, 0.0))
    w.scene = types.SimpleNamespace(house=house)
    less = vendor_pad.less(infl)
    w.plan_clear = PLAN_CLEAR - less
    w.goal_margin = vendor_pad.goal_clear(infl)
    w.doors, w.door_side = [Door(2.0, 0.0, width, "y")], vendor_pad.door_side(infl)
    return w


@pytest.mark.parametrize("width,infl,through", [(0.80, 0.16, False), (0.90, 0.16, False), (0.80, 0.04, True),
                                                (0.76, 0.04, True), (0.70, 0.04, False)])
def test_fake_planner_doors_follow_the_inflation(width, infl, through):
    w = _door_world(width, infl)
    route, nopath = w._plan((3.5, 0.0, 0.0))
    assert (not nopath and route and route[-1][0] > 3.0) == through


def test_handover_backs_out_along_the_way_in_and_avoids_things():
    target = (2.0, 0.0, 0.0)  # facing +x: the way in comes from -x
    ho = goto3.handover(target, np.zeros((0, 2)), 0.69, (0.0, 0.0))
    assert ho == pytest.approx((0.5, 0.0, 0.0))
    box = np.array([[0.5 + dx, dy] for dx in np.linspace(-0.2, 0.2, 9) for dy in np.linspace(-0.2, 0.2, 9)])
    ho2 = goto3.handover(target, box, 0.69, (0.0, 0.0))
    assert ho2 is not None and min(np.hypot(box[:, 0] - ho2[0], box[:, 1] - ho2[1])) >= 0.69
    assert abs(math.atan2(target[1] - ho2[1], target[0] - ho2[0]) - ho2[2]) < 1e-9  # facing the target
    clutter = np.array([[x, y] for x in np.arange(-1.0, 2.0, 0.2) for y in np.arange(-2.0, 2.01, 0.2)])  # boxed in
    assert goto3.handover(target, clutter, 0.69, (0.0, 0.0)) is None


def test_first_heading_and_preturn():
    pose = (0.0, 0.0, 0.0)
    route = [(0.0, 0.0), (0.0, 0.3), (0.0, 1.0), (2.0, 1.0)]
    assert goto3.first_heading(route, pose) == pytest.approx(math.pi / 2)
    assert goto3.needs_preturn(math.pi / 2, pose) and not goto3.needs_preturn(math.radians(10), pose)
    assert goto3.first_heading(None, pose) is None and goto3.first_heading([(0.0, 0.0), (0.05, 0.0)], pose) is None
