"""pp-anticipate (12-18): the shot classes' fair rate, the base's reach / smooth mover, the opponent's cues, the
reader and the anticipation policy (no MuJoCo)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from roplay.rally import anticipate as A
from roplay.rally.opponent import CueParams, IntentReader, OpponentModel, Stroke
from roplay.rally.shot_class import BaseLimits, by_class


def test_base_reach_is_latency_then_trapezoid():
    b = BaseLimits(v=0.3, acc=0.5, latency_s=0.15)
    assert b.reach(0.15) == 0.0
    assert b.reach(0.15 + 0.4) == pytest.approx(0.5 * 0.5 * 0.4 ** 2)
    # past the 0.6 s ramp: cruise at 0.3 m/s
    assert b.reach(0.15 + 1.6) == pytest.approx(0.5 * 0.3 * 0.6 + 0.3 * 1.0)
    # the pose read's window (~0.3 s before a hit) buys the base only centimetres
    assert b.reach(0.45) < 0.03


def test_fair_rate_leaves_out_outplayed_and_over_rule():
    rows = [{"class": "easy", "returned": True, "touched": True}, {"class": "hard", "returned": False, "touched": True},
            {"class": "outplayed", "returned": False, "touched": False}, {"class": "over_rule", "returned": False}]
    s = by_class(rows)
    assert s["all"]["rate"] == pytest.approx(0.25)
    assert s["fair"]["rate"] == pytest.approx(0.5) and s["fair"]["n"] == 2
    assert s["fair"]["excluded_outplayed"] == 1 and s["fair"]["excluded_over_rule"] == 1


def test_base_mover_is_smooth_and_capped():
    m = A.BaseMover(lim=BaseLimits(0.3, 0.5, 0.15))
    m.set_target(0.0, [0.0, 0.2])
    m.step_to(3.0)
    L = np.array(m.log)
    assert np.abs(L[:, 3:5]).max() <= 0.3 + 1e-9
    assert np.abs(L[:, 5:7]).max() <= 0.5 + 1e-6
    assert L[int(0.14 / m.dt), 2] == 0.0  # the command's latency: nothing moves for 0.15 s
    assert m.pos[1] == pytest.approx(0.2, abs=0.01)
    assert m.smoothness()["reversals"] == 0
    # a small change inside the deadband is ignored (no dithering)
    assert not m.set_target(3.0, [0.0, 0.21])


def test_base_mover_stop_brakes_to_rest():
    m = A.BaseMover(lim=BaseLimits(0.3, 0.5, 0.15))
    m.set_target(0.0, [0.0, 1.0])
    m.step_to(3.4)  # mid-move: a 1 m minimum-jerk move under 0.3 m/s takes ~6 s
    v_before = float(m.vel[1])
    assert v_before > 0.2
    m.stop(3.4)
    m.step_to(6.0)
    assert abs(m.vel[1]) < 0.01
    assert m.smoothness()["reversals"] == 0


def test_reader_reads_honest_strokes_late_not_early():
    p = CueParams(p_disguise=0.0)
    opp = OpponentModel(np.random.default_rng(0), p)
    right = early = 0
    n = 200
    for _ in range(n):
        st = Stroke(1, True, "drive", 1, False, 0.35)
        rd = IntentReader(p)
        b_early = rd.update(opp.cues(st, 0.45), 0.45)
        early += int(b_early.side == 1 and b_early.confidence > 0.6)
        rd = IntentReader(p)
        for tau in np.arange(0.3, -0.001, -1 / 30):
            b = rd.update(opp.cues(st, float(tau)), float(tau))
        right += int(b.side == 1)
    assert early == 0  # 0.45 s before the hit the body shows no direction
    assert right / n > 0.9


def test_disguised_stroke_is_legible_only_at_the_switch():
    p = CueParams()
    st = Stroke(-1, False, "push", 1, True, -0.35)
    assert st.legible_s(p) == pytest.approx(p.disguise_switch)
    honest = Stroke(-1, False, "push", -1, False, -0.35)
    assert honest.legible_s(p) > st.legible_s(p)


def test_anticipator_commits_once_sure_and_corrects_at_most_once():
    p = CueParams(p_disguise=0.0)
    ant = A.Anticipator(IntentReader(p), p.y_wide)
    assert ant.decide(0.0) is None  # no read: stays in the ready pose
    opp = OpponentModel(np.random.default_rng(1), p)
    st = Stroke(1, False, "push", 1, False, 0.35)
    got = []
    for tau in np.arange(0.3, -0.001, -1 / 30):
        ant.observe(opp.cues(st, float(tau)), float(tau), t_frame=-float(tau))
        d = ant.decide(-float(tau))
        if d is not None:
            ant.applied(-float(tau), *d)
            got.append(d)
    assert got and got[-1][0] > 0
    assert len(got) <= A.MAX_RETARGETS
    assert ant.deadline() == pytest.approx(A.GLIDE_END_AFTER_HIT)  # drifts end just after the hit
    ant.ball_flies(0.1)
    assert ant.decide(0.2) is None


def test_back_flight_retraces_a_forward_flight():
    spec = importlib.util.spec_from_file_location("pp_intent_pose", Path(__file__).parents[1] / "scripts/pp_intent_pose.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    from roplay.rally import ballistics as bl

    p0, v0 = np.array([1.6, 0.1, 0.3]), np.array([-4.0, -0.3, 0.5])
    ts, ps, vs, _ = bl.fly(p0, v0, 0.3, dt=0.002, max_bounces=0)
    back = m.back_flight(ps[-1], vs[-1], ts[-1])
    assert np.linalg.norm(back[-1][1] - p0) < 0.01
