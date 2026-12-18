"""nav-smooth: no wiggle in front of things (robot 12-18: the smart mode held a forward command 0.31-0.39 m short of a
box and its MPPI dithered left / right for 8 s while we pushed on). The fake vendor's hold + dither model, the taper /
hold / stall / turn deadband (smooth.py), and drive_path on the fake: held calmly short, blocked in time, ticks logged."""

from __future__ import annotations

import math
import threading

import pytest

from roplay.runtime.navigation import smooth
from roplay.runtime.navigation.fake_vendor import SMART_HOLD_D, Box, FakeWorld, fake_driver
from roplay.runtime.navigation.real_nav import WATCH_HOLD_S


def test_cap_tapers_to_the_hold_gap_and_holds_inside_it():
    assert smooth.cap(None) == math.inf and smooth.cap(math.inf) == math.inf
    assert smooth.cap(smooth.HOLD_GAP) == 0.0 and smooth.held(smooth.HOLD_GAP) and not smooth.held(None)
    assert smooth.cap(smooth.HOLD_GAP + 0.01) == smooth.MIN_V
    assert smooth.cap(1.0) >= 0.3  # (open floor: the ceiling rules)
    assert smooth.HOLD_GAP > smooth.VENDOR_HOLD  # (we stop before the vendor would hold us)
    a, b = smooth.cap(0.6), smooth.cap(0.7)
    assert 0 < a < b


def test_stall_watch_holds_after_a_second_still_and_lets_go_after_the_pause():
    s = smooth.StallWatch()
    assert not s.update(0.0, 0.3, 0.01)
    assert not s.update(0.5, 0.3, 0.01)
    assert s.update(1.0, 0.3, 0.01) and s.holding(1.5) and not s.holding(1.0 + smooth.STALL_PAUSE)
    assert not s.update(3.0, 0.3, 0.2) and not s.update(3.1, 0.0, 0.0)  # (moving / no wish: no stall)


def test_wz_filter_drops_noise_trims_and_keeps_real_turns():
    f = smooth.WzFilter()
    assert [f(0.3, w) for w in (0.01, -0.012, 0.02, -0.01)] == [0.0] * 4  # pose-noise trims: none sent
    assert f(0.3, 0.05) == 0.05 and f(0.3, 0.02) == 0.02  # a trim, once begun, runs down to WZ_TRIM_OFF
    assert f(0.3, -0.02) == 0.0  # ... but never flips sign under the threshold
    assert f(0.0, 0.3) == 0.3  # a turn on the spot


def _push(w: FakeWorld, secs: float, cmd=(0.3, 0.0, 0.0)):
    from roplay.runtime.navigation.vendor_nav import VendorNav

    v = VendorNav.from_gdk(w.g)
    ev = threading.Event()
    t0 = w.clock()
    while w.clock() - t0 < secs:
        v.twist(*cmd)
        w.wait(ev, 0.05)


def test_fake_smart_mode_holds_and_dithers_while_pushed_and_stands_still_when_not():
    w = FakeWorld(speedup=10).start()
    try:
        w.localised = True
        w.obstacles = [Box(1.6, 0.0, 0.15, 0.15, 0.4)]
        w.g.Pnc().request_chassis_control(2)
        _push(w, 8.0)
        assert w.dither_s > 3.0  # (12-18: the hold went on as long as we pushed)
        gap = w.ahead((1.0, 0.0))
        assert SMART_HOLD_D - 0.06 < gap < SMART_HOLD_D + 0.08
        revs, d0 = w.steer_revs, w.dither_s
        _push(w, 2.0, (0.0, 0.0, 0.0))
        assert w.dither_s == d0 and abs(w.vx) < 1e-3 and abs(w.vy) < 1e-3
        assert w.steer_revs == revs
    finally:
        w.close()


def _box_drive(env_smooth: str, monkeypatch, secs: float = 25.0):
    monkeypatch.setenv(smooth.SMOOTH_ENV, env_smooth)
    w = FakeWorld(speedup=10)
    w.obstacles = [Box(2.15, 0.0, 0.15, 0.15, 0.4)]
    w.start()
    d, _, _ = fake_driver(world=w)
    cancel = threading.Event()
    timer = threading.Thread(target=lambda: (w.wait(threading.Event(), secs), cancel.set()), daemon=True)
    timer.start()
    try:
        r = d.drive_path([(0.0, 0.0), (3.0, 0.0)], cancel)
        return r, w, list(d.ticks)
    finally:
        cancel.set()
        d.close()
        w.close()


def test_drive_path_holds_short_of_a_box_without_dither_and_says_blocked(monkeypatch):
    r, w, ticks = _box_drive("1", monkeypatch)
    assert r.status == "blocked", r
    assert w.dither_s == 0.0  # never pushed into the vendor's hold
    assert w.ahead((1.0, 0.0)) >= smooth.HOLD_GAP - 0.02  # (truth: the footprint's own distance)
    assert r.t <= 7.0 + WATCH_HOLD_S  # the approach, then the hold: not 38 s (12-18)
    held = [k for k in ticks if k.get("held")]
    assert held and all(k["cmd"] == [0.0, 0.0, 0.0] for k in held)  # zero twist while held: no wz trims
    assert {"t", "wall", "cmd", "pose", "map", "odom"} <= set(ticks[0])


def test_without_smooth_the_twin_reproduces_the_wiggle(monkeypatch):
    r, w, _ = _box_drive("0", monkeypatch, secs=15.0)
    assert r.status == "stopped"  # (never blocked: our 0.20 m band at 0.3 m/s is inside the vendor's 0.35 m hold)
    assert w.dither_s > 2.0 and w.steer_revs > 5, (w.dither_s, w.steer_revs)
