"""nav-doorway (docs/research/nav_doorway.md): through a normal door behind ROPLAY_NAV_TIGHT=1 -- the speed-scaled hold
gap, the squeeze policy (smooth.Squeeze: the vendor's plain mode at crawl speed where the smart mode's envelope would
hold us and ours fits), the watch's per-instance margins, the fake's smart-mode envelope, drive_path through a door."""

from __future__ import annotations

import math
import threading

import numpy as np
import pytest

from roplay.runtime.navigation import smooth
from roplay.runtime.navigation.fake_vendor import SMART_SIDE_GUESS, Box, FakeWorld, fake_driver
from roplay.runtime.navigation.watch import FOOTPRINT, SIDE_MARGIN, stopping_distance


def _door_pts(x: float, width: float, yaw: float = 0.0, dy: float = 0.0, reach: float = 1.5, step: float = 0.02):
    """Base-frame points of a wall across the way at x ahead with a door `width` wide (the base turned `yaw`, stood
    `dy` off the door's middle)."""
    h = width / 2
    ys = np.r_[np.arange(h, reach, step), -np.arange(h, reach, step)]
    pts = []
    for xx in (x, x + 0.1):
        pts.append(np.c_[np.full(len(ys), xx), ys])
    for yy in (h, -h):  # the jambs' faces
        xs = np.arange(x, x + 0.1 + 1e-9, step)
        pts.append(np.c_[xs, np.full(len(xs), yy)])
    p = np.vstack(pts) - (0.0, dy)
    c, s = math.cos(yaw), math.sin(yaw)
    return p @ np.array([[c, -s], [s, c]])  # (world -> a base turned by yaw)


def _box_pts(x: float, y: float, hx: float = 0.15, hy: float = 0.15):
    return Box(x, y, hx, hy, 0.4).points(0.02)[:, :2]


def test_speed_scaled_gap_and_the_taper_stay_outside_the_stop_physics():
    assert smooth.gap_for(0.0) == pytest.approx(0.08)
    assert smooth.TIGHT_HOLD_GAP == pytest.approx(smooth.gap_for(smooth.MIN_V)) and smooth.TIGHT_HOLD_GAP < 0.10
    assert 0.12 < smooth.gap_for(0.1) < 0.13 and 0.27 < smooth.gap_for(0.3) < 0.29
    for v in np.linspace(smooth.MIN_V, 0.3, 30):  # where the taper allows v, the stop from v fits
        d = smooth.TIGHT_HOLD_GAP + v / smooth.HOLD_K
        assert smooth.cap_at(d + 1e-9, smooth.TIGHT_HOLD_GAP) >= v - 1e-9
        assert d >= smooth.gap_for(v)
    # the watch's stop band while squeezing is inside the hold gap at crawl speed (the hold, not the watch, stops it)
    assert smooth.tight_stopping_distance(smooth.SQUEEZE_V) < smooth.gap_for(smooth.SQUEEZE_V)
    assert smooth.tight_stopping_distance(0.3) > stopping_distance(0.3)  # (the measured latency counted)


def test_off_by_default_and_the_watch_keeps_its_margins(monkeypatch):
    monkeypatch.delenv(smooth.TIGHT_ENV, raising=False)
    sq = smooth.Squeeze()
    assert not sq.on and not sq.update(0.0, _door_pts(0.5, 0.8)).want_plain
    assert sq.hold_gap() == smooth.HOLD_GAP and sq.cap(1.0) == smooth.cap(1.0) and sq.vy(_door_pts(0.0, 0.8)) == 0.0
    from roplay.runtime.navigation.watch import ObstacleWatch

    w = ObstacleWatch.__new__(ObstacleWatch)
    ObstacleWatch.__init__(w, profile=None, base_z=0.067, tether=False)
    assert w.side_margin == SIDE_MARGIN and w.stop_band is stopping_distance


@pytest.mark.parametrize("width,want", [(0.80, True), (0.76, True), (0.70, False)])
def test_a_door_ahead_is_squeezed_only_when_our_envelope_fits(width, want):
    sq = smooth.Squeeze(True)
    assert sq.update(0.0, _door_pts(FOOTPRINT[0] + 0.5, width), 3.0).want_plain is want


def test_no_squeeze_for_a_wall_ahead_or_a_box_beside_outside_the_vendor_envelope():
    sq = smooth.Squeeze(True)
    wall = np.c_[np.full(150, FOOTPRINT[0] + 0.5), np.linspace(-1.5, 1.5, 150)]
    assert not sq.update(0.0, wall, 3.0).want_plain  # (a wall: no passage -- the smart mode's hold as before)
    far = _box_pts(1.0, FOOTPRINT[2] + 0.20 + 0.15)  # 20 cm beside the way: the vendor passes it
    assert not sq.update(0.0, far, 3.0).want_plain
    near = _box_pts(0.6, FOOTPRINT[2] + 0.08 + 0.15)  # 8 cm beside it: inside the vendor's envelope, outside ours
    assert sq.update(0.0, near, 3.0).want_plain


def test_a_wall_past_the_legs_end_is_no_narrowing():
    sq = smooth.Squeeze(True)
    wall = np.c_[np.full(150, 0.55), np.linspace(-1.5, 1.5, 150)]  # 0.15 m past the footprint's front
    assert not sq.update(0.0, wall, remaining=0.05).want_plain or sq.passage(wall, 0.05)
    wall2 = np.c_[np.full(150, FOOTPRINT[0] + 0.55), np.linspace(-1.5, 1.5, 150)]
    assert not sq.update(0.0, wall2, remaining=0.02).want_plain  # (the vendor holds 0.35-0.40 short: past the end)


def test_line_up_squares_up_to_an_angled_door_and_steps_to_its_middle():
    p = _door_pts(FOOTPRINT[0] + 0.45, 0.76, yaw=math.radians(12))
    a, dy = smooth.line_up(p, 3.0)
    assert a <= -math.radians(4)  # (turned 12 deg off the door: it turns back the smallest turn that clears)
    p2 = _door_pts(FOOTPRINT[0] + 0.45, 0.80, dy=-0.06)  # stood 6 cm right of the middle
    a2, dy2 = smooth.line_up(p2, 3.0)
    assert a2 == 0.0 and dy2 > 0
    off = smooth.centre_offset(p2)
    assert off == pytest.approx(0.06, abs=0.015)


def test_the_squeeze_ends_only_after_the_envelope_stays_clear():
    sq = smooth.Squeeze(True)
    door = _door_pts(0.0, 0.80)  # the jambs beside the base
    sq.update(0.0, door, 3.0)
    assert sq.want_plain
    sq.switched(True)
    assert sq.hold_gap() == smooth.TIGHT_HOLD_GAP and sq.cap(5.0) == smooth.SQUEEZE_V
    assert sq.update(0.1, door, 3.0).want_plain
    clear = np.zeros((0, 2))
    assert sq.update(0.2, clear, 3.0).want_plain  # (just clear: not yet)
    assert not sq.update(0.2 + smooth.SQUEEZE_EXIT_S + 0.01, clear, 3.0).want_plain


def test_centring_vy_only_in_plain_mode_and_only_with_room():
    sq = smooth.Squeeze(True)
    p = _door_pts(-0.2, 0.80, dy=-0.06)
    assert sq.vy(p) == 0.0
    sq.switched(True)
    assert 0 < sq.vy(p) <= smooth.SQUEEZE_VY
    tight = _door_pts(-0.2, 0.70, dy=-0.0)  # 2 cm a side: no room to step
    assert sq.vy(tight) == 0.0 or abs(smooth.centre_offset(tight)) < smooth.CENTRE_DEAD


def test_fake_smart_envelope_holds_beside_a_jamb():
    w = FakeWorld(speedup=10)
    w.obstacles = [Box(0.0, FOOTPRINT[2] + 0.08 + 0.05, 0.3, 0.05, 1.0)]  # a wall 8 cm beside the base
    w.smart_side = SMART_SIDE_GUESS
    assert w.vendor_gap() == 0.0
    w.smart_side = 0.0
    assert w.vendor_gap() == math.inf


def _door_drive(monkeypatch, tight: bool, width: float = 0.80, plain_ok: bool = True):
    if tight:
        monkeypatch.setenv(smooth.TIGHT_ENV, "1")
    else:
        monkeypatch.delenv(smooth.TIGHT_ENV, raising=False)
    w = FakeWorld(speedup=20).start()
    w.walls = FakeWorld._walls((0.0, 0.0, 0.0))
    h = width / 2
    w.obstacles = [Box(1.8, (h + 3.5) / 2, 0.05, (3.5 - h) / 2, 2.0), Box(1.8, -(h + 3.5) / 2, 0.05, (3.5 - h) / 2, 2.0)]
    w.smart_side, w.plain_ok = SMART_SIDE_GUESS, plain_ok
    d, _, _ = fake_driver(world=w)
    clears = []
    stop = threading.Event()

    def mon():
        from roplay.runtime.navigation.smooth_twin import footprint_clear

        while not stop.is_set():
            with w.lock:
                clears.append(footprint_clear(w))
            w.wait(threading.Event(), 0.1)
    th = threading.Thread(target=mon, daemon=True)
    th.start()
    try:
        r = d.drive_path([(0.0, 0.0), (3.0, 0.0)], threading.Event())
    finally:
        stop.set()
        th.join(1.0)
        x = w.true[0]
        d.close()
        w.close()
    return r, x, min(clears)


def test_drive_path_squeezes_through_a_door_the_smart_mode_holds_at(monkeypatch):
    r, x, clear = _door_drive(monkeypatch, tight=True)
    assert r.status == "done" and x > 2.9 and clear > 0.03, (r.status, r.why, x, clear)
    assert "squeezes 1" in r.events
    r0, x0, clear0 = _door_drive(monkeypatch, tight=False)
    assert r0.status == "blocked" and x0 < 1.8 and clear0 > 0.3  # (today: the vendor holds it short of the door)


def test_plain_mode_refused_falls_back_to_todays_hold(monkeypatch):
    r, x, clear = _door_drive(monkeypatch, tight=True, plain_ok=False)
    assert r.status == "blocked" and x < 1.8 and clear > 0.0


def test_body_side_comes_from_the_carry_pose_elbows_and_vendor_side_from_its_spheres():
    assert smooth.CARRY_HALF_WIDTH > FOOTPRINT[2]  # (the elbows stick out past the footprint)
    assert smooth.BODY_SIDE == pytest.approx(smooth.CARRY_HALF_WIDTH - FOOTPRINT[2] + smooth.SQUEEZE_SIDE)
    assert smooth.VENDOR_SIDE == pytest.approx(0.318 + 0.16 - FOOTPRINT[2], abs=0.005)
    from roplay.runtime.navigation.explore import OBST_BAND

    assert smooth.BODY_BAND == OBST_BAND


def test_an_overhang_over_the_strip_never_starts_a_squeeze():
    sq = smooth.Squeeze(True)
    door = _door_pts(FOOTPRINT[0] + 0.5, 0.80)
    assert sq.update(0.0, door, 3.0).want_plain
    top = Box(FOOTPRINT[0] + 0.7, 0.0, 0.4, 0.6, 0.75, z0=0.72).points(0.02)[:, :2]  # a table top across the way
    assert not smooth.Squeeze(True).update(0.0, np.vstack([door, top]), 3.0).want_plain
    sq2 = smooth.Squeeze(True)  # ... and one appearing mid-squeeze holds it
    sq2.switched(True)
    sq2.update(0.0, np.vstack([door, Box(0.55, 0.0, 0.1, 0.6, 1.02, z0=0.98).points(0.02)[:, :2]]), 3.0)
    assert sq2.held(None) and sq2.cap(5.0) == 0.0


def test_a_stall_in_the_smart_mode_starts_a_squeeze_where_we_fit():
    wide = _door_pts(FOOTPRINT[0] + 0.5, 0.98)  # wider than VENDOR_SIDE says the vendor needs
    assert not smooth.Squeeze(True).update(0.0, wide, 3.0).want_plain
    assert smooth.Squeeze(True).update(0.0, wide, 3.0, stalled=True).want_plain


def test_follow_me_squeezes_through_a_door_behind_the_flag(monkeypatch):
    """nav-overnight: the doorway squeeze in _follow_smart -- the person leads it through a 0.80 m door the smart mode
    holds it at; off (today), it stays held short of the door."""
    from roplay.runtime.navigation.smooth_twin import run

    monkeypatch.setenv("ROPLAY_NAV_TIGHT", "1")
    m = run("follow_door80", 0)
    assert m["passed"] == 1 and m.get("squeezes", 0) >= 1 and m["contact"] == 0 and m["min_clear"] > 0.03, m
    assert m["closest_robot"] is None or m["closest_robot"] >= 1.15
