"""Run 7 (12-08): the twin's judge. The clean return rule is the standard `returned` (the first table / net touch
after the robot's hit is the person's half; the old any-far-bounce rule stays as `returned_loose`), and a dead ball
(resting / rolling on the robot's half, or off the table) ends the point instead of hanging the rally loop."""

import numpy as np
import pytest

from roplay.rally import rally_play as rp
from roplay.rally.metrics import ball_rows, is_clean_return, is_loose_return
from roplay.rally.sim_launcher import Shot
from roplay.rally.swing import Limits
from roplay.rally.twin import RallyTwin, Truth

LIM = Limits(2.5, 25.0, 600.0)
CAP = 3.6  # twin command cap (a twin parameter; the robot's profile stays 0.3 rad/s)


def _truth(touches, hit=True):
    tr = Truth(shot=Shot(np.array([1.5, 0.0, 0.3]), np.array([-5.0, 0.0, 0.5]), "gentle"))
    if hit:
        tr.paddle_contact, tr.contact_t = np.array([-1.5, 0.0, 0.2]), 1.0
    tr.touch_x = [(1.0 + 0.1 * (i + 1), g, x) for i, (g, x) in enumerate(touches)]
    return tr


def test_clean_rule_needs_the_first_touch_on_the_persons_half():
    clean = _truth([("table_top", 0.8)])
    dribble = _truth([("table_top", -0.4), ("net", 0.0), ("table_top", 0.3)])  # own half, then over
    net_first = _truth([("net", 0.0), ("table_top", 0.2)])
    out = _truth([("floor", 2.0)])
    missed = _truth([("table_top", 0.5)], hit=False)
    assert is_clean_return(clean) and is_loose_return(clean)
    assert not is_clean_return(dribble) and is_loose_return(dribble)
    assert not is_clean_return(net_first) and is_loose_return(net_first)
    assert not is_clean_return(out) and not is_loose_return(out)
    assert not is_clean_return(missed) and not is_loose_return(missed)
    rows = ball_rows([clean, dribble, net_first, out, missed])
    assert [r["returned"] for r in rows] == [True, False, False, False, False]
    assert [r["returned_loose"] for r in rows] == [True, True, True, False, False]
    assert all(r["returned_clean"] == r["returned"] for r in rows)


def _frames(ps, t0=0.0, hz=30.0):
    return [(t0 + i / hz, np.asarray(p, float)) for i, p in enumerate(ps)]


def test_dead_ball_rule():
    rng = np.random.default_rng(0)
    rest = _frames([[-0.47, 0.1, 0.02] + rng.normal(0, 0.008, 3) for _ in range(15)])
    roll = _frames([[-0.8 + 0.3 * i / 30, 0.0, 0.02] + rng.normal(0, 0.008, 3) for i in range(15)])
    assert rp.dead_ball(rest, rest[-1][0]) == "dead ball"
    assert rp.dead_ball(roll, roll[-1][0]) == "dead ball"
    # a ball in flight / bouncing over our half, a ball on the person's half, a short look: not dead
    fly = _frames([[-0.3 - 0.2 * i, 0.0, 0.25 + 0.1 * np.sin(i)] for i in range(15)])
    bounce = _frames([[-0.6, 0.0, 0.02 + 0.12 * abs(np.sin(i / 3))] for i in range(15)])
    theirs = _frames([[0.47, 0.1, 0.02] for _ in range(15)])
    short = _frames([[-0.47, 0.1, 0.02] for _ in range(4)])
    for f in (fly, bounce, theirs, short):
        assert rp.dead_ball(f, f[-1][0]) is None
    off = _frames([[-1.0, 0.8, 0.1], [-1.0, 0.85, 0.0], [-1.0, 0.9, -0.04]])
    assert rp.dead_ball(off, off[-1][0]) == "off the table"


def _bounded(tw, limit_s):
    """Fails the test (instead of hanging it) if a point runs longer than limit_s of twin time."""
    t0 = tw.robot.now()

    def hook(now):
        tw.tick(now)
        if now - t0 > limit_s:
            raise AssertionError(f"the point ran {now - t0:.1f} s: no ending")

    return hook


def test_a_ball_dying_on_our_half_before_contact_ends_the_point():
    """A ball that comes to rest on the robot's half (here: dropped there) ends the point; before run 7 the rally
    loop kept tracking it forever."""
    tw = RallyTwin(seed=2, vel_override=CAP)
    tw.rally_mode, tw.rally_spread = True, 0.15
    tw.next_shot = Shot(np.array([-0.3, 0.05, 0.30]), np.zeros(3), "test_drop")
    tw.rally.on_tick = _bounded(tw, 20.0)
    try:
        r = rp.play_rally(tw.rally, LIM, max_hits=2)
    finally:
        tw.rally.on_tick = tw.tick
    assert r.outcome in ("human_missed", "robot_missed") and "dead ball" in r.notes, (r.outcome, r.notes)
    assert tw.robot.health() == []


def test_a_weak_return_that_dies_on_our_half_ends_the_point_and_is_not_played_on():
    """A weak 'return' (the ball turned back toward the person at 0.6 m/s after bouncing on our half) lands on our
    own half and rolls: the point ends (own-half bounce or dead ball), and the person doesn't play it."""
    tw = RallyTwin(seed=2, vel_override=CAP)
    tw.rally_mode, tw.rally_spread = True, 0.15
    tw.next_shot = Shot(np.array([-0.2, 0.0, 0.25]), np.array([-1.6, 0.0, 0.0]), "test_weak")
    bounded = _bounded(tw, 20.0)
    state = {"bounced": False, "turned": False}

    def hook(now):
        bounded(now)
        p, v = tw.scene.ball_pos(), tw.scene.ball_vel()
        if not state["bounced"] and p[2] < 0.03 and p[0] < 0:
            state["bounced"] = True
        if state["bounced"] and not state["turned"] and p[0] < -0.75 and v[2] < 0:
            state["turned"] = True  # a stand-in for a weak hit (no paddle: the twin's truth sees no contact)
            tw.scene.launch(p, np.array([0.6, 0.0, 0.5]))

    tw.rally.on_tick = hook
    n_shots = len(tw.truths)
    try:
        r = rp.play_rally(tw.rally, LIM, max_hits=2)
    finally:
        tw.rally.on_tick = tw.tick
    assert state["turned"]
    if r.outcome == "return_out":  # the rally saw our "hit" (EKF reversal) and judged it
        assert r.notes in ("bounced on our half", "dead ball", "off the table", "dead ball (point time limit)"), r.notes
    else:  # the arm may have touched / missed it first: still an ending, no hang
        assert r.outcome in ("robot_missed", "human_missed"), (r.outcome, r.notes)
    assert len(tw.truths) == n_shots + 1  # one ball: nobody played it on
    assert tw.robot.health() == []


@pytest.mark.parametrize("judge", ["loose", "clean"])
def test_the_judge_switch_reaches_rally_and_twin(judge):
    tw = RallyTwin(seed=2, vel_override=CAP)
    tw.rally.judge = judge
    tr = _truth([("table_top", -0.4), ("net", 0.0), ("table_top", 0.3)])
    tw.truths.append(tr)
    tw.rally_mode = True
    tw._rehit_at = None
    tw._rally_person(5.0)
    assert (tw._rehit_at is not None) == (judge == "loose")  # the person plays a dribble on only under the old rule
