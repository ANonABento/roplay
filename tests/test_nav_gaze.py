"""nav-gaze (user 12-17 at robot 1: the head looks for the person, checks the ground, looks for the person...): the
scheduler's motion limits, the floor's freshness and the speed it allows, the look into a turn, the person framing,
LiDAR-alone tracking through a floor look, the enrol retries, the floor watch's "seen" replace rule, the robot head
loop on fakes, and the twin's bars on one seed."""

from __future__ import annotations

import math

import numpy as np
import pytest

from roplay.runtime.navigation import nav_gaze as ng
from roplay.runtime.navigation.floor_watch import DRIVE_HEAD_PITCH, FloorWatch
from roplay.runtime.navigation.watch import FOOTPRINT, stopping_distance


# --- the head's motion ------------------------------------------------------------------------------------------------
def _run_axis(targets, steps=120, dt=0.05):
    h = ng.HeadMotion(0.0, DRIVE_HEAD_PITCH)
    ys, ps = [], []
    for k in range(steps):
        y, p = targets(k * dt)
        a, b = h.step(y, p, dt)
        ys.append(a)
        ps.append(b)
    return h, np.array(ys), np.array(ps)


@pytest.mark.parametrize("target", [(0.6, -0.1), (-1.0, 0.1), (0.05, DRIVE_HEAD_PITCH)])
def test_the_head_lands_on_a_target_within_the_makers_speed_and_acceleration(target):
    dt = 0.05
    h, ys, ps = _run_axis(lambda t: target, dt=dt)
    assert ys[-1] == pytest.approx(target[0], abs=1e-6) and ps[-1] == pytest.approx(target[1], abs=1e-6)
    for q, goal in ((ys, target[0]), (ps, target[1])):
        start = 0.0 if q is ys else DRIVE_HEAD_PITCH
        v = np.diff(np.r_[start, q]) / dt
        assert np.abs(v).max() <= ng.HEAD_VEL + 1e-6
        assert np.abs(np.diff(np.r_[0.0, v]) / dt).max() <= ng.HEAD_ACC + 1e-6
        lo, hi = sorted((start, goal))
        assert q.min() >= lo - 0.01 and q.max() <= hi + 0.01  # no overshoot


def test_tracking_a_moving_target_stays_inside_the_limits():
    dt = 0.05
    _, ys, ps = _run_axis(lambda t: (0.8 * math.sin(1.3 * t), 0.15 + 0.2 * math.sin(0.9 * t)), steps=300, dt=dt)
    for q in (ys, ps):
        v = np.diff(q) / dt
        assert np.abs(v).max() <= ng.HEAD_VEL + 1e-6
        assert np.abs(np.diff(v) / dt).max() <= ng.HEAD_ACC + 1e-6


# --- framing a person ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("d", [1.2, 1.5, 2.0, 3.0, 4.0])
def test_the_person_pitch_frames_their_feet_and_their_head_further_out(d):
    p = ng.person_pitch(d)
    base = (0.0, 0.0, 0.0)
    assert ng.in_view(base, 0.0, p, (d, 0.0, 0.15))  # the body from near the floor (people_seen's cut-off rule)
    assert ng.in_view(base, 0.0, p, (d, 0.0, 0.75))
    if d >= 1.5:
        assert ng.in_view(base, 0.0, p, (d, 0.0, 1.7))  # and their face
    assert ng.PITCH_UP <= p < DRIVE_HEAD_PITCH


def test_the_drive_pitch_sees_the_floor_from_the_blind_edge():
    assert ng.floor_near(DRIVE_HEAD_PITCH) < ng.BLIND < ng.floor_near(ng.person_pitch(2.0))


# --- the floor's freshness ----------------------------------------------------------------------------------------------
def test_a_floor_look_makes_the_corridor_fresh_and_the_speed_full_then_it_ages():
    ff = ng.FloorFresh()
    pose = (0.0, 0.0, 0.0)
    assert ff.corridor(0.0, pose) == 0.0 and ng.cap_for(0.0, 0.3) == ng.STALE_V  # nothing seen: slow, not stopped
    ff.mark_view(0.0, pose, 0.0, DRIVE_HEAD_PITCH)
    reach = ff.corridor(0.1, pose)
    assert reach >= 1.5 and ng.cap_for(reach, 0.3) == 0.3
    # driven on 0.6 m without another look: the corridor shrinks by as much
    assert ff.corridor(2.0, (0.6, 0.0, 0.0)) == pytest.approx(reach - 0.6, abs=0.06)
    # older than FRESH_S: stale again
    assert ff.corridor(ng.FRESH_S + 0.5, pose) == 0.0


def test_the_cap_keeps_the_stopping_zone_inside_the_fresh_corridor():
    for reach in np.arange(0.6, 1.7, 0.05):
        v = ng.cap_for(float(reach), 0.3)
        if v > ng.STALE_V:
            assert FOOTPRINT[0] + stopping_distance(v) + v * ng.FRAME_LAG <= reach + 1e-9


def test_looking_up_at_a_person_leaves_the_near_floor_unseen():
    ff = ng.FloorFresh()
    ff.mark_view(0.0, (0.0, 0.0, 0.0), 0.0, ng.person_pitch(2.0))
    assert ff.corridor(0.1, (0.0, 0.0, 0.0)) == 0.0  # the rows from the blind edge were never in that view


def test_the_corridor_follows_the_arc_of_a_turn():
    ff = ng.FloorFresh()
    ff.mark_view(0.0, (0.0, 0.0, 0.0), 0.0, DRIVE_HEAD_PITCH)  # the floor straight ahead only
    straight = ff.corridor(0.1, (0.0, 0.0, 0.0), 0.0)
    turning = ff.corridor(0.1, (0.0, 0.0, 0.0), 1.5)  # a tight left arc leaves the straight strip
    assert turning < straight


# --- the schedule -------------------------------------------------------------------------------------------------------
def _drive(sched, secs, v=0.3, person=None, ahead=None, dt=0.05, pose=(0.0, 0.0, 0.0), w=0.0):
    x, y, th = pose
    t, modes, caps = 0.0, [], []
    for _ in range(int(secs / dt)):
        sched.floor.mark_view(t, (x, y, th), sched.head.yaw.p, sched.head.pitch.p)
        cap = sched.speed_cap(t, (x, y, th), 0.3)
        vv = min(v, cap)
        caps.append(cap)
        p = person(t) if callable(person) else person
        a = ahead(t, (x, y, th)) if callable(ahead) else ahead
        out = sched.step(t, dt, ng.GazeIn((x, y, th), vv, v_want=v, w=w, person=p, ahead=a, vmax=0.3))
        modes.append(out.mode)
        x, y, th = x + vv * math.cos(th) * dt, y + vv * math.sin(th) * dt, th + w * dt
        t += dt
    return modes, caps, (x, y, th)


def test_driving_after_a_person_the_periodic_schedule_alternates_up_and_floor_and_the_speed_never_drops():
    s = ng.GazeScheduler(policy=ng.PERIODIC)
    modes, caps, end = _drive(s, 20.0, person=lambda t: (1.6 + 0.3 * t, 0.0))
    assert ng.UP in modes and ng.FLOOR in modes
    assert modes.count(ng.UP) > 0.4 * len(modes)  # mostly looking at the person
    assert min(caps[20:]) >= 0.3  # the floor looks came in time: the cap never had to slow the base
    assert s.stats.floor_looks >= 4


def test_intent_straight_behind_a_person_needs_no_floor_look_the_up_view_keeps_the_strip_checked():
    # looking at the person (pitch ~0.1) the camera sees the floor from ~1.15 m: on a straight drive every cell
    # passes through that band before it is in the stopping zone, so the check stays fresh without a glance
    s = ng.GazeScheduler()
    modes, caps, _ = _drive(s, 20.0, person=lambda t: (1.6 + 0.3 * t, 0.0))
    assert modes.count(ng.UP) > 0.9 * len(modes) and min(caps[20:]) >= 0.3


def _intent_start(person_v=(0.0, 0.0), secs=4.0, pitch=None):
    """A still base, the person 1.4 m ahead; the follow wants 0.3 m/s from t=1 s; the base runs through the gaze's
    start gate (speed_cap with v_now) -> (modes, speeds, the first t it rolled)."""
    s = ng.GazeScheduler(pitch=ng.person_pitch(1.4) if pitch is None else pitch)
    x, t, v, rolled = 0.0, 0.0, 0.0, None
    modes, speeds = [], []
    for _ in range(int(secs / 0.05)):
        s.floor.mark_view(t, (x, 0.0, 0.0), s.head.yaw.p, s.head.pitch.p)
        want = 0.3 if t >= 1.0 else 0.0
        v = min(want, s.speed_cap(t, (x, 0.0, 0.0), 0.3, v_now=v)) if want else 0.0
        out = s.step(t, 0.05, ng.GazeIn((x, 0.0, 0.0), v, v_want=want, person=(1.4 + x, 0.0), person_v=person_v,
                                        vmax=0.3))
        modes.append(out.mode)
        speeds.append(v)
        if v > 0.05 and rolled is None:
            rolled = t
        x += v * 0.05
        t += 0.05
    return modes, speeds, rolled, s


def test_intent_no_floor_look_while_the_base_stands():
    modes, speeds, rolled, s = _intent_start(secs=0.95)
    assert set(modes) == {ng.FREE} and s.stats.floor_looks == 0


def test_intent_a_start_glances_at_the_floor_first_and_waits_for_it_then_rolls():
    modes, speeds, rolled, s = _intent_start()
    first_floor = modes.index(ng.FLOOR) * 0.05
    assert 1.0 <= first_floor <= 1.1  # the glance at the decision point
    assert all(v == 0.0 for v, m in zip(speeds[:int(first_floor / 0.05) + 3], modes))  # held for it
    assert rolled is not None and rolled - 1.0 <= 1.5  # a human-like delay, not a stall
    assert modes[-1] == ng.UP  # and back on the person while it drives


def test_intent_looks_before_the_controller_asks_when_the_person_walks_away():
    modes, _, _, s = _intent_start(person_v=(0.6, 0.0), secs=1.0)
    assert ng.FLOOR in modes  # the person walking away (within the resume gap's reach): the start look goes now


def test_intent_a_start_whose_look_cannot_land_creeps_after_its_wait():
    s = ng.GazeScheduler()
    caps = [s.speed_cap(t, (0.0, 0.0, 0.0), 0.3, v_now=0.0) for t in np.arange(0.0, ng.START_WAIT_MAX + 0.5, 0.05)]
    assert caps[0] == 0.0 and caps[-1] == ng.STALE_V  # held, then slow (user 12-17: slow down, not stop)


def test_intent_glances_at_a_low_flag_but_not_at_the_persons_legs():
    s = ng.GazeScheduler(pitch=ng.person_pitch(2.0))
    for k in range(40):  # moving, a fresh corridor: no must-look
        s.floor.mark_view(k * 0.05, (0.0, 0.0, 0.0), 0.0, DRIVE_HEAD_PITCH)
    legs = np.array([[1.9, 0.0]])
    out = s.step(2.0, 0.05, ng.GazeIn((0.0, 0.0, 0.0), 0.0, v_want=0.0, person=(2.0, 0.0), low=legs, vmax=0.3))
    assert out.mode == ng.FREE  # still: nothing
    s.last_floor = 2.0
    out = s.step(2.05, 0.05, ng.GazeIn((0.0, 0.0, 0.0), 0.3, v_want=0.3, person=(2.0, 0.0), low=legs, vmax=0.3))
    assert out.mode != ng.FLOOR  # the person's own legs: no glance
    out = s.step(2.6, 0.05, ng.GazeIn((0.0, 0.0, 0.0), 0.3, v_want=0.3, person=(2.0, 0.0),
                                      low=np.array([[1.0, 0.2]]), vmax=0.3))
    assert out.mode == ng.FLOOR and out.why == "flag"  # a low thing near the way: one glance at it


def test_a_stale_floor_slows_the_base_until_the_look_lands():
    s = ng.GazeScheduler(pitch=ng.PITCH_UP)  # starting with the head up: nothing on the floor seen yet
    modes, caps, _ = _drive(s, 3.0)
    assert caps[0] == ng.STALE_V and modes[0] == ng.FLOOR  # slow at once, and the head goes down first
    assert max(caps) == 0.3  # back to full speed once it saw the floor


def test_standing_still_the_head_is_free_on_the_person():
    s = ng.GazeScheduler(pitch=ng.PITCH_UP)
    out = None
    for k in range(60):
        out = s.step(k * 0.05, 0.05, ng.GazeIn((0.0, 0.0, 0.0), 0.0, person=(2.0, 0.5)))
    assert out.mode == ng.FREE and s.stats.floor_looks == 0
    assert out.yaw == pytest.approx(math.atan2(0.5, 2.0), abs=0.02)


def test_the_head_looks_into_a_turn_before_the_base_turns():
    path = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0)]
    s = ng.GazeScheduler()

    def ahead(t, pose):
        return ng.path_bearing(path, pose, 1.0)
    yaws, xs = [], []
    x, t = 0.0, 0.0
    while x < 1.9:
        s.floor.mark_view(t, (x, 0.0, 0.0), s.head.yaw.p, s.head.pitch.p)
        out = s.step(t, 0.05, ng.GazeIn((x, 0.0, 0.0), 0.3, v_want=0.3, ahead=ahead(t, (x, 0.0, 0.0)), vmax=0.3))
        yaws.append(out.yaw)
        xs.append(x)
        x += 0.3 * 0.05
        t += 0.05
    assert max(yaws) > 0.4  # turned left toward the corner while still driving straight at it
    first = next(i for i, y in enumerate(yaws) if y > 0.3)
    assert xs[first] < 1.6


def test_path_bearing_walks_from_the_nearest_point_on_the_path():
    path = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0)]
    assert ng.path_bearing(path, (0.5, 0.0, 0.0), 1.0) == pytest.approx(0.0, abs=1e-6)
    assert ng.path_bearing(path, (1.8, 0.0, 0.0), 1.0) > 0.8  # round the corner
    assert ng.path_bearing(path, (0.5, 0.0, 0.0), 1.0) is not None


# --- tracking through a floor look -------------------------------------------------------------------------------------
def test_the_lidar_alone_keeps_the_person_through_a_floor_look_only_when_asked():
    from roplay.runtime.navigation.person_tracker import LIDAR_ALONE_S, PersonTracker

    for alone, want in ((0.0, False), (LIDAR_ALONE_S, True)):
        tr = PersonTracker(lidar_alone_s=alone)
        tr.start(0.0, [(2.0, 0.0)], (1.5, 0.0))
        tr.update(0.1, (0.0, 0.0, 0.0), [(2.0, 0.0)], [(2.0, 0.0, 30)])
        out = tr.update(0.5, (0.0, 0.0, 0.0), [], [(2.02, 0.01, 30)])  # the head looks down: the LiDAR torso alone
        assert out.seen is want
        if want:
            assert out.source == "lidar"
    tr = PersonTracker(lidar_alone_s=LIDAR_ALONE_S)
    tr.start(0.0, [(2.0, 0.0)], (1.5, 0.0))
    out = tr.update(LIDAR_ALONE_S + 0.5, (0.0, 0.0, 0.0), [], [(2.0, 0.0, 30)])
    assert not out.seen  # too long without the head: the LiDAR alone isn't trusted


def test_follow_enrol_keeps_looking_for_its_wait_and_looks_up_first():
    from roplay.runtime.navigation.real_nav import TrackerSource

    calls = {"n": 0, "look": 0}
    now = {"t": 0.0}

    def sleep(s):
        now["t"] += s

    def detect(pose):
        calls["n"] += 1
        return ([] if calls["n"] < 3 else [(2.0, 0.0)]), []
    src = TrackerSource(detect, sleep=sleep, clock=lambda: now["t"])
    src.before_enrol = lambda: calls.__setitem__("look", calls["look"] + 1)
    assert src.start(0.0, (0.0, 0.0, 0.0)) and src.enrol_tries == 3 and calls["look"] == 1  # one look-up, then waits
    now["t"] = 0.0
    src = TrackerSource(lambda pose: ([], []), sleep=sleep, clock=lambda: now["t"])
    assert not src.start(0.0, (0.0, 0.0, 0.0))
    assert now["t"] == pytest.approx(TrackerSource.ENROL_WAIT_S, abs=0.11)  # one time-bounded wait, not nested tries


# --- the floor watch's memory with the head turned ----------------------------------------------------------------------
def _frame_floor(x0, x1, y0, y1, step=0.02):
    xs, ys = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    return np.c_[xs.ravel(), ys.ravel(), np.zeros(xs.size)]


def _box_pts(x, y, h=0.15, half=0.08, step=0.02):
    ys, zs = np.meshgrid(np.arange(y - half, y + half, step), np.arange(0.06, h, step))
    return np.c_[np.full(ys.size, x), ys.ravel(), zs.ravel()]


@pytest.mark.parametrize("seen_rule", [False, True])
def test_a_frame_looking_aside_forgets_a_box_only_under_the_old_rule(seen_rule):
    now = {"t": 0.0}
    frames = {"f": (0.0, np.vstack([_frame_floor(0.6, 1.6, -0.6, 0.6), _box_pts(1.2, -0.4)]))}
    fw = FloorWatch(lambda: frames["f"], odom=lambda: (0.0, 0.0, 0.0), clock=lambda: now["t"])
    fw.replace_seen = seen_rule
    fw.obstacles()
    now["t"] = 0.1  # (seen in a second frame too: the memory hands on what two frames saw, floor_watch)
    frames["f"] = (0.1, frames["f"][1].copy())
    assert len(fw.obstacles()) > 0
    # the head turned left and up: the floor straight ahead is seen from 1.0 m, the right side (the box) not at all
    now["t"] = 0.2
    frames["f"] = (0.2, _frame_floor(1.0, 1.6, 0.0, 0.6))
    kept = fw.obstacles()
    assert (len(kept) > 0) is seen_rule


def test_the_seen_rule_still_forgets_a_box_that_was_taken_away():
    now = {"t": 0.0}
    frames = {"f": (0.0, np.vstack([_frame_floor(0.6, 1.6, -0.6, 0.6), _box_pts(1.2, -0.4)]))}
    fw = FloorWatch(lambda: frames["f"], odom=lambda: (0.0, 0.0, 0.0), clock=lambda: now["t"])
    fw.replace_seen = True
    fw.obstacles()
    now["t"] = 0.1  # (a second frame: the floor watch hands on what two frames saw)
    frames["f"] = (0.1, frames["f"][1].copy())
    assert len(fw.obstacles()) > 0
    now["t"] = 0.2
    frames["f"] = (0.2, _frame_floor(0.6, 1.6, -0.6, 0.6))  # the same view, no box now
    assert len(fw.obstacles()) == 0


# --- on the robot (fakes) -----------------------------------------------------------------------------------------------
class _Gate:
    def __init__(self):
        self.closed, self.busy, self.moving, self.still = None, None, 0, 0

    def check(self):
        if self.closed:
            raise RuntimeError(self.closed)

    def require_deadman(self):
        pass

    def head_busy(self):
        return self.busy

    def head_moving(self, who, until):
        self.moving += 1

    def head_still(self):
        self.still += 1


class _Driver:
    def __init__(self):
        from roplay.runtime.navigation.base_limits import Limits

        self.mode, self.v_now, self.lim, self.person, self.guard = "smart", 0.3, Limits.ceiling(), None, None
        self.on_close, self.speed_cap, self.gaze, self.job_kind, self.path_now = [], None, None, None, None
        self.pose = [0.0, 0.0, 0.0]
        self.clock = lambda: self.t
        self.t = 0.0

    def _follow_pose(self):
        return tuple(self.pose)


def test_the_robot_head_moves_yaw_and_pitch_and_yields_to_the_gate():
    d, gate, io = _Driver(), _Gate(), ng.FakeHeadIO(pitch=ng.PITCH_UP)
    gh = ng.GazeHead(d, io.send, io.read, gate, clock=d.clock)
    for k in range(40):
        d.t = k * 0.05
        d.pose[0] += 0.3 * 0.05
        gh.tick()
    assert gh.sent == 40 and gate.moving == 40
    assert io.q[2] > ng.PITCH_UP + 0.1  # it went down for the floor (nothing seen: the cap was STALE_V meanwhile)
    gate.closed = "pause"
    gh.tick()
    assert gh.sent == 40 and any("pause" in k for k in gh.skipped)
    gate.closed, gate.busy = None, "capture_view.py pid 1"
    gh.tick()
    assert gh.sent == 40
    gh._end()
    assert gate.still == 1


def test_attach_is_off_by_default_and_wires_the_cap_only_with_a_floor_watch(monkeypatch):
    d = _Driver()
    io = ng.FakeHeadIO()
    monkeypatch.delenv(ng.FLAG_ENV, raising=False)
    assert ng.attach(d, io.send, io.read, _Gate()) is None and d.speed_cap is None
    monkeypatch.setenv(ng.FLAG_ENV, "1")
    gh = ng.attach(d, io.send, io.read, _Gate(), say_log=lambda s: None)
    try:
        assert gh is not None and d.gaze is gh and d.speed_cap is None  # no floor watch: nothing to keep fresh
    finally:
        gh.close()
    d2 = _Driver()
    d2.guard = type("G", (), {"floor": FloorWatch(lambda: None), "last_floor": None, "last_distance": None})()
    gh2 = ng.attach(d2, io.send, io.read, _Gate(), say_log=lambda s: None)
    try:
        assert d2.speed_cap is not None and d2.guard.floor.replace_seen
    finally:
        gh2.close()


def test_the_driver_cap_hook_only_lowers_forward_speed():
    from roplay.runtime.navigation.real_nav import RealNavDriver

    d = RealNavDriver.__new__(RealNavDriver)
    d.speed_cap = None
    assert d._cap(0.3) == 0.3
    d.speed_cap = lambda vx: 0.1
    assert d._cap(0.3) == 0.1 and d._cap(0.05) == 0.05 and d._cap(-0.2) == -0.2


def test_the_g0_cycle_runs_on_a_fake_head_inside_the_limits():
    io, gate = ng.FakeHeadIO(), _Gate()
    holds = []
    rec = ng.head_cycle(io.send, io.read, gate, cycles=1, sleep=lambda s: None,
                        on_hold=lambda n, y, p: holds.append(n))
    assert rec["ok"] and rec["peak_vel"] <= ng.HEAD_VEL + 1e-6 and rec["peak_acc"] <= ng.HEAD_ACC + 1e-6
    assert holds[:2] == ["person", "floor"] and gate.still == 1


def test_the_g0_cycle_is_bounded_when_the_vendor_calls_are_slow():
    io, gate = ng.FakeHeadIO(), _Gate()
    now = {"t": 0.0}

    def slow_send(*a):  # each head call takes 0.3 s (robot 12-18: G0 ran past its 150 s timeout, nothing written)
        now["t"] += 0.3
        return io.send(*a)

    def sleep(s):
        now["t"] += s
    rec = {}
    ng.head_cycle(slow_send, io.read, gate, cycles=2, sleep=sleep, rec=rec, clock=lambda: now["t"])
    assert rec["ok"] and rec["wall_s"] < 90.0  # the head's path advanced by the wall time: not 7x longer
    assert rec["send_ms"]["n"] == rec["ticks"]
    rec2 = {}
    ng.head_cycle(slow_send, io.read, gate, cycles=5, sleep=sleep, rec=rec2, clock=lambda: now["t"], max_s=10.0)
    assert not rec2["ok"] and "over 10 s" in rec2["why"] and rec2["ticks"] > 0  # a time bound, said, with the record


@pytest.mark.parametrize("stage", ["gaze-live", "gaze-g0"])
def test_the_gaze_stages_rehearse_on_the_fake_and_write_their_summary(stage, tmp_path):
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, ROPLAY_DATA=str(tmp_path))
    p = subprocess.run([sys.executable, str(root / "scripts" / "nav_robot.py"), stage, "--fake", "--yes-all",
                        "--secs", "8", "--cycles", "1"], env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    (summary,) = list(tmp_path.glob("nav/*/summary.json"))
    d = json.loads(summary.read_text())
    assert d["passed"]
    if stage == "gaze-live":
        log = d["live"]["log"]
        assert log and {"mode", "target", "room_s", "since_floor", "seen", "src"} <= set(log[-1])
        assert any(x["mode"] == "floor" for x in log) and any(x["mode"] == "up" for x in log)


# --- the twin's bars, one seed ------------------------------------------------------------------------------------------
def test_the_twin_follow_keeps_the_person_and_misses_no_low_box():
    from roplay.runtime.navigation import nav_gaze_twin as T

    g = T.run_follow("gaze", 0)
    f = T.run_follow("fixed", 0)
    assert g["success"] and g["detectable_pct"] >= 90.0 and g["floor_miss_ticks"] == 0
    assert g["face_pct"] > f["face_pct"] + 20.0
    assert g["mean_speed"] >= 0.9 * f["mean_speed"]
    tb = T.run_turn("gaze", 0)
    assert tb["pass"] and tb["floor_miss_ticks"] == 0 and tb["look_lead_s"] is not None and tb["look_lead_s"] > 0.5


def test_the_camera_model_comes_from_the_robots_stance_and_frames_a_crouched_view_higher():
    from roplay.perception.eyes.twin import look_pose

    cm = ng.cam_from_joints(look_pose(head_pitch=0.2))  # robot 1's working crouch (the eyes' snapshot)
    assert cm is not None and 1.45 < cm.z < 1.65 and abs(cm.pitch0 - ng.CAM_PITCH0) < 0.05
    for d in (1.8, 2.5):  # a lower camera: the person's head needs a higher look (12-18: 0.15 rad too low at 1.6 m+)
        assert ng.person_pitch(d, cam=cm) < ng.person_pitch(d) - 0.08


def test_a_low_flag_is_glanced_at_once_not_every_few_seconds():
    s = ng.GazeScheduler(pitch=ng.person_pitch(2.0))
    s._t = 0.0
    g = ng.GazeIn((0.0, 0.0, 0.0), 0.3, v_want=0.3, person=(3.0, 1.0), low=np.array([[1.0, 0.2]]), vmax=0.3)
    assert s._flag_bearing(g) is not None
    s._t = 4.0
    assert s._flag_bearing(g) is None  # the same thing (odom): already looked at
    s._t = 4.0 + ng.FLAG_MEMORY_S + 1.0
    assert s._flag_bearing(g) is not None  # long after: a look again


def test_anticipation_needs_a_sustained_walk_away():
    s = ng.GazeScheduler()
    g = ng.GazeIn((0.0, 0.0, 0.0), 0.0, person=(1.45, 0.0), person_v=(0.5, 0.0), vmax=0.3)
    s._t = 0.0
    assert not s._about_to_move(g)
    s._t = ng.ANTICIPATE_S + 0.05
    assert s._about_to_move(g)
    g.person_v = (0.3, 0.0)  # milling about, not leaving
    assert not s._about_to_move(g)


def test_quick_start_waits_at_most_its_glance_then_creeps(monkeypatch):
    """nav-overnight option (b), ROPLAY_GAZE_QUICK_START=1: a start waits <= QUICK_WAIT_MAX (<= 0.8 s) for its glance
    (the full gate: START_WAIT_MAX), then creeps at STALE_V."""
    monkeypatch.setenv(ng.QUICK_ENV, "1")
    s = ng.GazeScheduler()
    assert s.quick and ng.QUICK_WAIT_MAX <= 0.8
    caps = [(t, s.speed_cap(t, (0.0, 0.0, 0.0), 0.3, v_now=0.0)) for t in np.arange(0.0, 1.5, 0.05)]
    held = [t for t, c in caps if c == 0.0]
    assert held and max(held) < ng.QUICK_WAIT_MAX and caps[-1][1] == ng.STALE_V
    monkeypatch.delenv(ng.QUICK_ENV)
    assert ng.GazeScheduler().speed_cap(0.05, (0.0, 0.0, 0.0), 0.3, v_now=0.0) == 0.0  # off: today's gate
