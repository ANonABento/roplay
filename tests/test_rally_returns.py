"""Ping pong returns (rung 2) in the twin: the swing planner, feedforward tracking, smooth stops, and
the safety invariants while the arm moves fast. The arm speed here is a twin-only parameter: the
robot's profile stays at 0.3 rad/s, and a rally refuses to start on it."""

import numpy as np
import pytest

from roplay.rally.feedforward import TwinFeedforward, derivs
from roplay.rally.rally_play import play_rally, ready_pose
from roplay.rally.schemas import RallyPhase
from roplay.rally.swing import Limits, Segment, rebound, return_faces
from roplay.rally.twin import RallyTwin

LIM = Limits(2.5, 25.0, 600.0)
CAP = 3.6  # twin command cap: the vendor's lowest rated arm joint speed


def test_a_rally_is_refused_at_the_robots_own_speed():
    tw = RallyTwin(seed=0)  # profile cap 0.3 rad/s
    before = tw.robot.commanded_positions(tw.rally.names)
    r = play_rally(tw.rally, LIM)
    assert r.outcome == "aborted" and r.abort_reason == "robot_refused" and "0.3" in r.notes
    assert tw.robot.commanded_positions(tw.rally.names) == before


def test_spline_swing_passes_its_poses_exactly():
    a = {"j": 0.0}
    b = {"j": 0.5}
    c = {"j": 0.2}
    seg = Segment(0.0, 1.0, [a, b, c])
    assert seg.at(0.0, ["j"])["j"] == pytest.approx(0.0)
    assert seg.at(1.0, ["j"])["j"] == pytest.approx(0.2)
    # the middle pose is passed (where the min-jerk progress reaches its knot)
    ts = np.linspace(0, 1, 2001)
    assert min(abs(seg.at(t, ["j"])["j"] - 0.5) for t in ts) < 2e-3


def test_a_typical_ball_has_a_return_face():
    p = np.array([-1.20, 0.0, 0.30])
    v = np.array([-4.0, 0.1, 1.0])
    faces = return_faces(p, v, max_push=1.5)
    assert faces
    n, u, land = faces[0]
    assert 0.0 <= u <= 1.5 and 0.15 <= land[0] <= 1.27
    out = rebound(v, n, u)
    assert out[0] > 0  # back toward the person


def test_feedforward_tracks_a_fast_move_better():
    errs = []
    for use in (False, True):
        tw = RallyTwin(seed=0, vel_override=CAP)
        r = tw.rally
        legs, _ = r.route(ready_pose(r), "middle")
        r.glide(legs)
        names = r.names
        ff = TwinFeedforward(tw.robot.m, tw.robot.d, names)
        a = r._q_cmd()
        j2 = "idx62_arm_r_joint2"
        b = {j: a[j] + (0.3 * (1 if a[j2] < 0 else -1) if j == j2 else 0.0) for j in names}
        seg = Segment(tw.robot.now(), tw.robot.now() + 0.45, [a, b])
        err = 0.0
        for k in range(1, 70):
            t = seg.t0 + k * 0.01
            q, qd, qdd = derivs(lambda x: seg.at(x, names), t, names)
            cmd = ff(q, qd, qdd) if use else q
            tw.robot.servo(names, [cmd[j] for j in names])
            m = dict(zip(names, tw.robot.joint_positions(names)))
            err = max(err, abs(q[j2] - m[j2]))
        errs.append(err)
    assert errs[1] < 0.3 * errs[0], errs


@pytest.fixture(scope="module")
def rally_twin():
    tw = RallyTwin(seed=2, vel_override=CAP)
    tw.rally_mode = True
    return tw


def test_rallies_keep_every_safety_invariant(rally_twin):
    tw = rally_twin
    others = tw.robot.profile.groups["body"] + tw.robot.profile.groups["head"] + tw.robot.profile.arms["left"].joints
    untouched = tw.robot.commanded_positions(others)
    results = [play_rally(tw.rally, LIM, max_hits=4) for _ in range(4)]
    assert tw.robot.health() == [], tw.robot.health()
    assert tw.min_table_clear >= tw.cfg.table_clearance_m  # measured, every tick
    assert tw.min_net_clear >= tw.cfg.net_clearance_m
    assert tw.robot.commanded_positions(others) == untouched
    assert all(r.abort_reason in ("none", "too_close_to_table") for r in results), [(r.outcome, r.notes) for r in results]


def test_a_stop_word_mid_swing_stops_smoothly(rally_twin):
    tw = rally_twin
    rally = tw.rally
    said = {"done": False}
    vel = []

    def hook(now):
        tw.tick(now)
        vel.append(np.array(tw.robot.commanded_positions(rally.names)))
        if rally.phase == RallyPhase.POINT and not said["done"]:
            said["done"] = True
            rally.reflex.heard("stop!")

    rally.on_tick = hook
    try:
        r = play_rally(rally, LIM, max_hits=2)
    finally:
        rally.on_tick = tw.tick
    assert r.outcome == "aborted" and r.abort_reason == "voice_stop_word", (r.outcome, r.notes)
    assert "stopped smoothly" in r.notes
    held = tw.robot.commanded_positions(rally.names)
    tw.robot.end_servo()
    assert tw.robot.health() == []
    assert held == tw.robot.commanded_positions(rally.names)


def test_a_person_stepping_in_stops_the_rally(rally_twin):
    """They step in as soon as a ball is in play (the arm may be mid-swing)."""
    tw = rally_twin

    def hook(now):
        tw.tick(now)
        if tw.rally.phase == RallyPhase.POINT and not tw.persons.script:
            tw.persons.script = [(now, 1e9, tw.gate.shoulder_table + np.array([0.4, 0.0, 0.1]))]

    tw.rally.on_tick = hook
    try:
        r = play_rally(tw.rally, LIM, max_hits=3)
    finally:
        tw.persons.script = []
        tw.rally.on_tick = tw.tick
    assert r.outcome == "aborted" and r.abort_reason == "person_in_reach"
    assert tw.robot.health() == []


def test_a_fed_rally_returns_balls():
    """The person feeds the robot's middle (+-15 cm): the robot returns balls, some rallies run on."""
    tw = RallyTwin(seed=2, vel_override=CAP)
    tw.rally_mode, tw.rally_spread = True, 0.15
    hits = [play_rally(tw.rally, LIM, max_hits=4).rally_hits for _ in range(6)]
    assert sum(hits) >= 3 and max(hits) >= 2, hits
    assert tw.robot.health() == [] and tw.min_table_clear >= tw.cfg.table_clearance_m


def test_the_brain_can_start_a_rally_or_is_told_why_not():
    from roplay.orchestrator.decider import Decision, ScriptedDecider
    from roplay.rally.toolbox import rally_brain

    slow = RallyTwin(seed=4)  # the robot's own 0.3 rad/s
    b = rally_brain(slow.rally, "rookie", ScriptedDecider([Decision("Let's rally!", "play_rally", {}), Decision("Ah.")]))
    rc = [s.receipt for s in b.hear("Can we rally?").steps if s.receipt is not None]
    assert rc[0].status == "refused" and "0.3" in rc[0].say
    fast = RallyTwin(seed=2, vel_override=CAP)
    fast.rally_mode, fast.rally_spread = True, 0.15
    b = rally_brain(fast.rally, "hothead", ScriptedDecider([Decision("Bring it.", "play_rally", {}), Decision("Again!")]),
                    swing_limits=LIM)
    rc = [s.receipt for s in b.hear("Rally!").steps if s.receipt is not None]
    assert rc[0].tool == "play_rally" and rc[0].status in ("done", "stopped") and "Rally over" in rc[0].say


def test_cruise_profiles_keep_the_limits_and_arrive_sooner():
    from roplay.rally.swing import RHOS, prof_s

    lim = Limits(2.5, 25.0, 600.0)
    d = 1.2  # rad
    times = {}
    for rho in RHOS:
        T = lim.min_time(d, rho)
        times[rho] = T
        t = np.linspace(0, T, 6001)
        q = d * np.array([prof_s(x / T, rho) for x in t])
        h = t[1] - t[0]
        v, a = np.gradient(q, h), np.gradient(np.gradient(q, h), h)
        assert abs(q[-1] - d) < 1e-9 and q[0] == 0
        assert np.abs(v).max() <= lim.vel * 1.01 and np.abs(a).max() <= lim.acc * 1.02
    assert min(times.values()) < 0.85 * times[None]  # a long move: ~20% sooner than min-jerk


def test_the_wrist_follows_a_fast_move():
    """The arm damping is the joint controller's D term (torque limit on the sum), not a damper on
    top: with it as a damper the wrist (18 N*m, kv 18) could never pass 1 rad/s."""
    tw = RallyTwin(seed=0, vel_override=CAP)
    r = tw.rally
    legs, _ = r.route(ready_pose(r), "middle")
    r.glide(legs)
    names = r.names
    ff = TwinFeedforward(tw.robot.m, tw.robot.d, names)
    j5 = "idx65_arm_r_joint5"
    a = r._q_cmd()
    b = {j: a[j] + (-0.6 if j == j5 else 0.0) for j in names}
    seg = Segment(tw.robot.now() + 0.01, tw.robot.now() + 0.61, [a, b])  # min-jerk, peak 1.9 rad/s
    err = 0.0
    for _ in range(80):
        q, qd, qdd = derivs(lambda x: seg.at(x, names), tw.robot.now() + 0.01, names)
        cmd = ff(q, qd, qdd)
        tw.robot.servo(names, [cmd[j] for j in names])
        err = max(err, abs(q[j5] - tw.robot.joint_positions([j5])[0]))
    assert err < 0.03, err
    assert tw.robot.health() == []


def test_a_read_of_the_persons_aim_moves_the_ready_pose_safely():
    """With intent on (the twin's stand-in for a pose tracker), the paddle drifts toward where the
    person is aiming before they hit, for every ball, and every safety invariant still holds."""
    import roplay.rally.rally_play as rp

    tw = RallyTwin(seed=2, vel_override=CAP, stand_name="rally_stand")
    tw.rally_mode, tw.rally_spread = True, 0.45
    tw.read_intent(0.10)
    used = []
    orig = rp.shifted_ready
    rp.shifted_ready = lambda r, y: (used.append(y), orig(r, y))[1]
    try:
        res = [play_rally(tw.rally, LIM, max_hits=3) for _ in range(3)]
    finally:
        rp.shifted_ready = orig
    balls = sum(r.rally_hits for r in res) + len(res)
    assert len(used) >= balls - 1, (len(used), balls)
    assert tw.robot.health() == [] and tw.min_table_clear >= tw.cfg.table_clearance_m


def test_a_plan_slower_than_its_latency_budget_is_dropped(monkeypatch):
    """On the robot the swing can't start before its plan exists: a plan that took longer than the
    budget the swing's start assumed is dropped (the next frame replans), never flown late."""
    import roplay.rally.rally_play as rp

    tw = RallyTwin(seed=2, vel_override=CAP)
    tw.rally_mode, tw.rally_spread = True, 0.15
    tw.rally.plan_wall_guard = True  # as on the robot: wall-clock planning time is checked
    monkeypatch.setattr(rp, "PLAN_LATENCY_S", 1e-6)  # no planner is that fast
    found = []
    real = rp.plan_swing

    def counted(*a, **k):
        r = real(*a, **k)
        found.append(r[0] is not None)
        return r

    monkeypatch.setattr(rp, "plan_swing", counted)
    tw.rally.plan_stats = {}
    for _ in range(3):
        play_rally(tw.rally, LIM, max_hits=2)
    assert sum(found) >= 1  # swings were found ...
    assert tw.rally.plan_stats.get("over the latency budget") == sum(found)  # ... and every one dropped
    assert tw.robot.health() == []
