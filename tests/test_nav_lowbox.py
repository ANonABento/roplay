"""nav-lowbox: no turn over floor nobody has seen (seen_sweep.py, ROPLAY_NAV_SEEN_SWEEP=1), the gaze's glance at it
(GazeScheduler.request_sweep), the floor watch's seen-clear cells (FloorWatch.on_view -> FloorFresh.mark_clear), and
the bench's head (BenchHead: nav_gaze moves it, the joints lag). No sim."""

from __future__ import annotations

import math

import numpy as np
import pytest

from roplay.runtime.navigation import seen_sweep as ss
from roplay.runtime.navigation.floor_watch import FloorView, FloorWatch
from roplay.runtime.navigation.nav_gaze import FLOOR, UP, FloorFresh, GazeIn, GazeScheduler
from roplay.runtime.navigation.watch import FOOTPRINT


def _cells_of(pose, bxy, cell=0.05):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return {(int(math.floor((pose[0] + c * x - s * y) / cell)), int(math.floor((pose[1] + s * x + c * y) / cell)))
            for x, y in bxy}


def test_swept_area_of_a_turn_is_outside_the_footprint_and_reaches_the_rear_corners():
    pts = ss.swept_points(0.0, 0.5)
    f, b, s = FOOTPRINT
    assert len(pts)
    inside = (pts[:, 0] < f) & (pts[:, 0] > -b) & (np.abs(pts[:, 1]) < s)
    assert not inside.any()
    # a left turn on the spot: the rear-right and front-left corners swing out
    assert ((pts[:, 0] < -0.25) & (pts[:, 1] < -s)).any()
    assert ((pts[:, 0] > 0.0) & (pts[:, 1] > s)).any()
    # the straight strip ahead is the forward corridor's, not this check's
    assert not ((pts[:, 0] >= f) & (np.abs(pts[:, 1]) < s + 0.05)).any()
    assert not len(ss.swept_points(0.2, 0.0))  # straight: nothing to check


def _fresh_loop(t=100.0, pose=(0.0, 0.0, 0.0)):
    fr = FloorFresh()
    sw = ss.SeenSweep(fr)
    sw.mark_driven(t - 50.0, (50.0, 50.0, 0.0))  # (an earlier loop far away: no start circle here)
    sw._last_tick = t  # (this tick continues that loop)
    return fr, sw


def test_unseen_rear_floor_holds_a_turn_as_blind():
    fr, sw = _fresh_loop()
    pose = (0.0, 0.0, 0.0)
    sw.mark_driven(100.0, pose)
    r = sw.check(100.0, pose, 0.0, 0.5)
    assert not r.ok and r.blind > 0 and r.why in ("sweep blind", "sweep")


def test_driven_floor_and_seen_clear_floor_allow_the_turn():
    fr, sw = _fresh_loop()
    pose = (0.0, 0.0, 0.0)
    xs = np.arange(-1.0, 1.0, 0.02)  # the area round the base, seen clear by one frame
    X, Y = np.meshgrid(xs, xs)
    floor = np.c_[X.ravel(), Y.ravel()]
    fr.mark_clear(99.0, pose, FloorView(np.zeros((0, 2)), 0.6, floor_xy=floor))
    sw.mark_driven(100.0, pose)
    assert sw.check(100.0, pose, 0.0, 0.5).ok
    # ... but not once it's older than SEEN_CLEAR_S
    assert not sw.check(99.0 + ss.SEEN_CLEAR_S + 1.0, pose, 0.0, 0.5).ok
    # driven floor is evidence for DRIVEN_S
    fr2, sw2 = _fresh_loop()
    for a in np.linspace(0.0, 2 * math.pi, 40):  # the base drove round about here a moment ago
        for dx in (-0.15, 0.0, 0.15):
            for dy in (-0.15, 0.0, 0.15):
                sw2.mark_driven(99.0, (dx, dy, a))
    sw2.mark_driven(100.0, pose)
    assert sw2.check(100.0, pose, 0.0, 0.5).ok


def test_something_seen_in_a_cell_cancels_its_clear_floor():
    fr, sw = _fresh_loop()
    pose = (0.0, 0.0, 0.0)
    xs = np.arange(-1.0, 1.0, 0.02)
    X, Y = np.meshgrid(xs, xs)
    floor = np.c_[X.ravel(), Y.ravel()]
    fr.mark_clear(90.0, pose, FloorView(np.zeros((0, 2)), 0.6, floor_xy=floor))
    box = np.array([[-0.34 + dx, -0.47 + dy] for dx in (0, 0.03, 0.06) for dy in (0, 0.03, 0.06)])
    fr.mark_clear(92.0, pose, FloorView(box, 0.6, floor_xy=np.zeros((0, 2))))  # a box at the rear-right corner, later
    sw.mark_driven(100.0, pose)
    r = sw.check(100.0, pose, 0.0, 0.5)  # (the floor watch forgot it after 5 s; the cells stay "not clear")
    assert not r.ok


def test_a_single_unseen_cell_among_seen_ones_does_not_hold():
    """A thing 10 cm+ across that touches a cell with evidence has points there: one gap cell alone hides nothing."""
    fr, sw = _fresh_loop()
    pose = (0.0, 0.0, 0.0)
    xs = np.arange(-1.0, 1.0, 0.01)
    X, Y = np.meshgrid(xs, xs)
    floor = np.c_[X.ravel(), Y.ravel()]
    hole = _cells_of(pose, [(-0.45, -0.38)]).pop()
    keep = np.array([(int(math.floor(x / 0.05)), int(math.floor(y / 0.05))) != hole for x, y in floor])
    fr.mark_clear(99.0, pose, FloorView(np.zeros((0, 2)), 0.6, floor_xy=floor[keep]))
    sw.mark_driven(100.0, pose)
    assert sw.check(100.0, pose, 0.0, 0.5).ok


def test_the_start_circle_counts_as_driven_but_not_where_something_was_seen():
    fr = FloorFresh()
    sw = ss.SeenSweep(fr)
    pose = (1.0, 2.0, 0.3)
    sw.mark_driven(10.0, pose)  # the loop's first tick
    assert sw.check(10.05, pose, 0.0, 0.5).ok
    fr2 = FloorFresh()
    box = np.array([[-0.34 + dx, -0.47 + dy] for dx in (0, 0.03, 0.06) for dy in (0, 0.03, 0.06)])
    fr2.mark_clear(5.0, pose, FloorView(box, 0.6, floor_xy=np.zeros((0, 2))))
    sw2 = ss.SeenSweep(fr2)
    sw2.mark_driven(10.0, pose)
    assert not sw2.check(10.05, pose, 0.0, 0.5).ok


def test_seeable_cells_ask_for_a_glance_and_the_gaze_goes_there():
    fr, sw = _fresh_loop()
    pose = (0.0, 0.0, 0.0)
    # everything round the base driven but the floor ahead-left the front-left corner swings over
    for a in np.linspace(0.0, 2 * math.pi, 40):
        for dx in (-0.15, 0.0, 0.15):
            for dy in (-0.15, 0.0, 0.15):
                sw.mark_driven(99.0, (dx, dy, a))
    sw.driven = {k: v for k, v in sw.driven.items() if not (k[0] >= 8 and k[1] >= 7)}  # x >= 0.40, y >= 0.35
    sw.poses = sw.poses[:0]  # (the kept poses would cover it exactly: cells only here)
    r = sw.check(100.0, pose, 0.0, 0.5)
    assert not r.ok and r.look is not None and r.look[0] > 0.3  # (to the left)
    g = GazeScheduler(FloorFresh())
    t = 0.0
    outs = []
    for k in range(90):
        t += 0.05
        if k < 60:  # (the head's 0.66 rad/s: ~2 s to get there from straight ahead)
            g.request_sweep(t, *r.look)
        outs.append(g.step(t, 0.05, GazeIn((0.0, 0.0, 0.0), 0.0, person=(2.0, 0.0))))
    modes = [o.mode for o in outs]
    assert modes[0] == FLOOR and outs[0].why == "sweep"
    assert any(abs(o.yaw - r.look[0]) < 0.05 and abs(o.pitch - r.look[1]) < 0.05 for o in outs[:60])
    assert modes[-1] != FLOOR  # (the requests stopped: back up after the dwell)
    assert g.stats.sweep_looks == 1


def test_a_glance_that_cant_land_gives_up_to_blind():
    fr, sw = _fresh_loop()
    pose = (0.0, 0.0, 0.0)
    for a in np.linspace(0.0, 2 * math.pi, 40):
        for dx in (-0.15, 0.0, 0.15):
            for dy in (-0.15, 0.0, 0.15):
                sw.mark_driven(99.0, (dx, dy, a))
    sw.driven = {k: v for k, v in sw.driven.items() if not (k[0] >= 8 and k[1] >= 7)}
    sw.poses = sw.poses[:0]
    assert sw.check(100.0, pose, 0.0, 0.5).look is not None
    r = sw.check(100.0 + ss.LOOK_GIVEUP_S + 0.1, pose, 0.0, 0.5)
    assert not r.ok and r.look is None and r.why == "sweep blind"


def test_floor_watch_hands_each_trusted_frame_to_on_view_once():
    t = {"now": 10.0}
    pts = np.c_[np.random.default_rng(0).uniform(0.7, 1.5, (4000, 2)) * [1, 0.5], np.zeros(4000)]
    frame = {"v": (10.0, pts)}
    fw = FloorWatch(lambda: frame["v"], odom=lambda: (0.0, 0.0, 0.0), clock=lambda: t["now"])
    got = []
    fw.on_view = lambda now, o, view: got.append((now, len(view.floor_xy)))
    fw.obstacles()
    fw.obstacles()
    assert len(got) == 1 and got[0][1] > 100
    t["now"] = 10.1
    frame["v"] = (10.1, pts.copy())
    fw.obstacles()
    assert len(got) == 2


def test_mark_clear_needs_two_frames_for_seen_evidence():
    fr = FloorFresh()
    pose = (0.0, 0.0, 0.0)
    floor = np.array([[0.8, 0.1]])
    fr.mark_clear(1.0, pose, FloorView(np.zeros((0, 2)), 0.6, floor_xy=floor))
    k = (16, 2)
    assert fr.fw_seen[k][1] == -math.inf
    fr.mark_clear(1.1, pose, FloorView(np.zeros((0, 2)), 0.6, floor_xy=floor))
    assert fr.fw_seen[k] == (1.1, 1.0)


def test_flag_off_means_no_check():
    from roplay.runtime.navigation.real_nav import RealNavDriver

    class D:
        seen_sweep = None
    assert RealNavDriver._sweep_hold(D(), 0.0, 0.5) is None
    assert ss.enabled({})  # 12-18 user: on by default
    assert not ss.enabled({"ROPLAY_NAV_SEEN_SWEEP": "0"})


def test_bench_head_joints_lag_the_command():
    from roplay.runtime.navigation.simbench_world import BenchHead

    now = {"t": 0.0}
    h = BenchHead(lambda: now["t"], yaw=0.0, pitch=0.35, lag=0.14)
    for k in range(1, 21):
        now["t"] = k * 0.05
        h.send(0.05 * k, 0.0, 0.35, 0.05)
    y, p = h.at(1.0)
    assert y == pytest.approx(1.0 - 0.14, abs=0.02) and p == pytest.approx(0.35)
    assert h.at(0.1)[0] < 0.01  # (before the first command reached the joints)


def test_twists_in_flight_extend_the_checked_sweep():
    """A turn slowed from 0.5 to 0.12 rad/s still turns at 0.5 for the command latency: checked too (bench proc 7)."""
    slow = ss.swept_points(0.0, -0.12, margin=ss.MARGIN, min_angle=0.0)
    led = ss.swept_points(0.0, -0.12, margin=ss.MARGIN, min_angle=0.0, lead=[(0.0, -0.5, 0.1), (0.0, -0.5, 0.1)])
    assert len(led) > len(slow) * 1.3
    # the in-flight part is where a front corner goes first: further round than the slow turn alone reaches
    ang = lambda P: np.arctan2(P[:, 1], P[:, 0])
    assert ang(led[led[:, 0] > 0.2]).min() < ang(slow[slow[:, 0] > 0.2]).min() - 0.02
