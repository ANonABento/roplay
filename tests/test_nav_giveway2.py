"""nav-giveway2: a reverse only over floor with seen_sweep's evidence (seen clear, driven, the start circle) behind
ROPLAY_GIVEWAY_SEEN=1 (backing.seen_on); none behind -> no glance (no head pose sees it) and a hold. No sim except the
last test (the smooth twin's give-way, ~15 s)."""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

from roplay.runtime.navigation import backing
from roplay.runtime.navigation import seen_sweep as ss
from roplay.runtime.navigation.floor_watch import FloorView
from roplay.runtime.navigation.nav_gaze import FloorFresh
from roplay.runtime.navigation.watch import FOOTPRINT


def _loop(t=100.0):
    fr = FloorFresh()
    sw = ss.SeenSweep(fr)
    sw.mark_driven(t - 50.0, (50.0, 50.0, 0.0))  # (an earlier loop far away: no start circle near the origin)
    sw._last_tick = t  # (the ticks below continue that loop)
    return fr, sw


def _drive(sw, t0, x0, x1, y=0.0, th=0.0, step=0.05, dt=0.1):
    t = t0
    sw._last_tick = t0
    for x in np.arange(x0, x1 + 1e-9, step):
        sw.mark_driven(t, (x * math.cos(th) - y * math.sin(th), x * math.sin(th) + y * math.cos(th), th))
        sw._last_tick = t  # (one loop)
        t += dt
    return t


def test_reverse_room_along_the_driven_footprint_and_not_past_its_start():
    fr, sw = _loop()
    t = _drive(sw, 98.0, 0.0, 2.0)
    assert sw.reverse_room(t, (2.0, 0.0, 0.0)) == pytest.approx(ss.REV_LOOK_M)  # driven floor behind: all of it
    # at the drive's first pose: only the footprint's own floor was driven, and behind it nobody has looked
    assert sw.reverse_room(t, (0.0, 0.0, 0.0)) < 0.02
    # driven floor stops counting after DRIVEN_S
    assert sw.reverse_room(t + ss.DRIVEN_S + 1.0, (2.0, 0.0, 0.0)) < 0.02


def test_off_the_swath_sideways_is_no_evidence():
    """The trail rule took the rear edge's centre within 0.12 m of the centre line as driven; the footprint test
    doesn't: 10 cm aside, a strip of floor no footprint covered lies behind the corner."""
    fr, sw = _loop()
    t = _drive(sw, 98.0, 0.0, 2.0)
    assert sw.reverse_room(t, (1.5, 0.10, 0.0)) < 0.02
    assert sw.reverse_room(t, (1.5, 0.0, 0.0)) == pytest.approx(ss.REV_LOOK_M)


def test_seen_clear_floor_behind_counts_and_something_seen_there_cancels_it():
    fr, sw = _loop()
    pose = (0.0, 0.0, 0.0)
    xs = np.arange(-1.5, -0.3, 0.02)
    ys = np.arange(-0.5, 0.5, 0.02)
    X, Y = np.meshgrid(xs, ys)
    floor = np.c_[X.ravel(), Y.ravel()]  # the floor behind the base, seen clear (from when it lay ahead)
    fr.mark_clear(95.0, pose, FloorView(np.zeros((0, 2)), 0.6, floor_xy=floor))
    sw.mark_driven(100.0, pose)
    assert sw.reverse_room(100.0, pose) == pytest.approx(ss.REV_LOOK_M)
    assert sw.reverse_room(95.0 + ss.SEEN_CLEAR_S + 1.0, pose) < 0.02  # (older than SEEN_CLEAR_S: no evidence)
    box = np.array([[-0.75 + dx, -0.05 + dy] for dx in (0, 0.03, 0.06) for dy in (0, 0.03, 0.06)])
    fr.mark_clear(97.0, pose, FloorView(box, 0.6, floor_xy=np.zeros((0, 2))))  # a low box 0.36 m behind the edge
    r = sw.reverse_room(100.0, pose)
    assert 0.2 < r < 0.75 - FOOTPRINT[1]


def test_seen_lately_alone_is_no_evidence_behind():
    """Seen lately is the turn's evidence because the turn guard reads the floor watch's memory; behind base_link that
    memory keeps nothing and a straight reverse isn't the turn guard's."""
    fr, sw = _loop()
    pose = (0.0, 0.0, 0.0)
    for i in range(-30, -7):
        for j in range(-8, 8):
            fr.fw_seen[(i, j)] = (99.9, 99.8)
    sw.mark_driven(100.0, pose)
    assert all(sw.evidence(100.0, (i, -2)) for i in range(-30, -7))  # (the turn's rule takes it)
    assert sw.reverse_room(100.0, pose) < 0.02


def test_the_start_circle_allows_a_short_step_back_only():
    fr = FloorFresh()
    sw = ss.SeenSweep(fr)
    pose = (1.0, 2.0, 0.3)
    sw.mark_driven(10.0, pose)  # a motion loop's first tick: its turn circle counts as driven (the GUESS)
    r = sw.reverse_room(10.05, pose)
    assert 0.05 < r < ss.START_R - FOOTPRINT[1]


def test_the_strip_behind_is_out_of_every_head_pose():
    """The glance back the user allowed "if that floor is reachable by the head at all": it isn't, at the head's yaw
    limit and lowest pitch the view never reaches behind base_link (and the floor watch keeps only what's ahead)."""
    fr, sw = _loop()
    pose = (0.0, 0.0, 0.0)
    sw.mark_driven(100.0, pose)
    look, n, blind = sw.rear_look(100.0, pose)
    assert look is None and n > 0 and blind == n
    # even without the floor watch's region rule, the camera alone sees none of the strip right behind the base
    _, b, s = FOOTPRINT
    xs = np.arange(-(b + 0.6), -b, 0.05)
    ys = np.arange(-s, s + 1e-9, 0.05)
    X, Y = np.meshgrid(xs, ys)
    bxy = np.c_[X.ravel(), Y.ravel()]
    assert not ss.seeable_mask(bxy, 1.2, 0.05).any()


def test_flag_default_and_off(monkeypatch):
    monkeypatch.delenv(backing.SEEN_ENV, raising=False)
    assert backing.seen_on() == (backing.SEEN_DEFAULT == "1")
    assert not backing.seen_on({backing.SEEN_ENV: "0"})
    assert backing.seen_on({backing.SEEN_ENV: "1"})


@pytest.mark.parametrize("scene", ["follow_walk_in", "follow_guided_back"])
def test_twin_give_way_never_reverses_beyond_evidence(monkeypatch, scene):
    monkeypatch.setenv(backing.SEEN_ENV, "1")
    from roplay.runtime.navigation import smooth_twin as st

    box = {}
    orig = st.fake_driver

    def fd(*a, **k):
        r = orig(*a, **k)
        box["d"] = r[0]
        return r
    monkeypatch.setattr(st, "fake_driver", fd)
    m = st.run(scene, 0)
    assert m["contact"] == 0
    assert box["d"].rev_beyond_m == pytest.approx(0.0, abs=1e-6)
    assert m["min_gap_person"] >= 0.65  # (the walker waits ~0.7 m off the base)
