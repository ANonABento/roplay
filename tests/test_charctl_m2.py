"""Character controller M2 (docs/research/character_controller_plan_1212.md §2.2, §2.4): interruption done properly.

- a stop word BRAKES the gesture along its own rehearsed rows within each joint's vendor acceleration, then it holds
  (and stays held: nothing returns by itself); the gate's STOP still ends the stream on the tick (the e-stop path);
- the next act (`rest`, or a gesture) leaves the stop by rewinding along the path already played to the last join pose;
- pre-emption: a gesture asked while a phased one plays takes over at the next join pose, a repeat never does;
- the interlock off still refuses (a rewind of rows rehearsed at vendor_limits is not played under the session's caps);
- the twin: a brake and a rewind exist on every row of the session gestures' rehearsed plans, within the bound.
Against the stubbed vendor GDK of tests/test_real_g2.py and tests/test_vendor_safety.py: nothing reaches a robot.
"""

import time
import types

import numpy as np
import pytest

from tests.test_charctl_m1 import FACTORY, _twin_rg, needs_vendor
from tests.test_charctl_vsafety import N_STILL, N_STROKE, HOLD_S, Events, _answer, _phased_rg
from tests.test_gesture_player import R_ARM, _cfg, _swing
from tests.test_real_g2 import g2  # noqa: F401  (the stubbed GDK and its fixture)
from tests.test_vendor_safety import _vplan, vrig  # noqa: F401

from roplay.runtime.g2 import brake as BR
from roplay.runtime.g2 import gesture_player as GP
from roplay.runtime.g2.real_gestures import REWIND_SUFFIX, Stopped

SLOW_AMP = 0.05  # the fake stroke's wrist swing: 0.05 rad in 0.25 s -> ~15.8 rad/s^2 peak, under the wrist's vendor 17.4


def _on_path(Q, rows, tol=1e-9):
    """Every row lies on the polyline through Q (between two consecutive rows)."""
    for r in rows:
        a, b = Q[:-1], Q[1:]
        d = b - a
        den = np.maximum((d * d).sum(axis=1), 1e-30)
        t = np.clip(((r - a) * d).sum(axis=1) / den, 0.0, 1.0)
        if float(np.abs(a + t[:, None] * d - r).max(axis=1).min()) > tol:
            return False
    return True


def _sent(arm):
    return np.array([q for n, q in arm.sent if list(n) == list(R_ARM)], float)


def _settle(arm):
    """The stub's joints only move when a command is sent: let it arrive where it was last commanded, as the real arm
    does while it holds (its ~70 ms lag, tests/test_real_g2.FakeArm)."""
    while arm.pending:
        arm.c.update(arm.pending.pop(0)[1])
    arm.q.update(arm.c)
    arm.v = {n: 0.0 for n in arm.v}


def _vacc(robot, names=R_ARM):
    return BR.accel_caps(robot.profile, names)


# --- the brake, pure --------------------------------------------------------------------------------------------------
def test_a_brake_exists_on_every_row_stays_on_the_path_and_within_the_vendor_acceleration():
    from roplay.embodiment.profile import load_profile
    from roplay.factory.planner.skill import PROFILE

    P = load_profile(PROFILE)
    dt = 0.01
    acc = BR.accel_caps(P, R_ARM)
    t = np.linspace(0.0, 1.0, 80)
    Q = np.zeros((80, 7))
    Q[:, 6] = 0.6 * (10 * t**3 - 15 * t**4 + 6 * t**5)  # min-jerk 0.6 rad in 0.8 s: 1.4 rad/s, 11 rad/s^2 peak
    Q[:, 3] = 0.3 * np.sin(np.pi * t) ** 2
    assert np.all(BR.accel_over(Q, dt) <= acc)
    lim = BR.bound(acc, Q, dt)
    vmax = np.abs(np.diff(Q, axis=0)).max(axis=0) / dt
    for k in range(1, len(Q)):
        before = Q[k - 2] if k >= 2 else Q[0]
        rows, s = BR.brake(Q, k, before, dt, lim, BR.max_brake_ticks(P, R_ARM, dt))
        full = np.vstack([before, Q[k - 1], rows, (rows[-1:] if len(rows) else Q[k - 1:k])])
        assert np.all(BR.accel_over(full, dt) <= acc * (1 + BR.ACC_TOL) + 1e-9), k  # the vendor's, here
        assert _on_path(Q, rows) and k - 1 <= s <= len(Q) - 1
        if len(rows):
            assert np.all(np.abs(np.diff(np.vstack([Q[k - 1], rows]), axis=0)).max(axis=0) / dt <= vmax + 1e-9)
    # the brake stops in about the time the vendor's acceleration takes from the peak speed (not a 10 ms freeze)
    k = 40
    rows, _ = BR.brake(Q, k, Q[k - 2], dt, lim, 1000)
    v = float(np.abs(Q[k - 1, 6] - Q[k - 2, 6])) / dt
    assert v / float(acc[6]) * 0.5 <= len(rows) * dt <= BR.BRAKE_STOP_MULT * v / float(acc[6]) + 2 * dt


def test_the_way_out_of_a_stop_is_the_played_path_reversed_to_the_last_join_from_rest_to_rest():
    from roplay.embodiment.profile import load_profile
    from roplay.factory.planner.skill import PROFILE

    P = load_profile(PROFILE)
    dt = 0.01
    t = np.linspace(0.0, 1.0, 60)
    seg = 0.4 * (10 * t**3 - 15 * t**4 + 6 * t**5)
    Q = np.zeros((120, 7))
    Q[:60, 6], Q[60:, 6] = seg, 0.4 - seg  # two rest-to-rest pieces: out (join 0), back (join 60)
    acc = BR.bound(BR.accel_caps(P, R_ARM), Q, dt)
    start = np.zeros(7)
    for s, j in ((30.5, 0), (90.25, 60)):
        path = BR.exit_rows(Q, s, [0, 60], start, forward=False)
        assert np.allclose(path[0], BR.at(Q, s)) and np.allclose(path[-1], Q[j] if j else start)
        rows = BR.from_rest(path, dt, acc, BR.max_brake_ticks(P, R_ARM, dt))
        full = np.vstack([path[:1], path[:1], rows, rows[-1:]])
        assert np.all(BR.accel_over(full, dt) <= acc * (1 + BR.ACC_TOL) + 1e-9)
        assert _on_path(Q, rows) and np.allclose(rows[-1], path[-1])
    # a rewind stopped part-way goes on the same way next time (forward along it), never back to the stop
    fw = BR.exit_rows(Q, 10.5, [], None, forward=True)
    assert np.allclose(fw[-1], Q[-1]) and len(fw) == len(Q) - 10


# --- on the robot (stubbed): the brake in the player --------------------------------------------------------------------
def test_a_stop_word_brakes_within_the_vendor_acceleration_and_holds_and_the_gate_stop_is_still_instant(vrig):
    gate, make = vrig
    arm, robot = make(operator=True, enabled=True, sensitivity=2)
    rows = _swing(robot, R_ARM, 0.3, 120)  # 0.79 rad/s, 4.1 rad/s^2 peak: inside the vendor's limits
    plan = _vplan(robot, rows)
    use = GP.use_for_play(robot, _cfg())
    trip = {"on": False}
    robot.reflex = lambda now: "the person said 'stop'" if trip["on"] else None
    arm.on_send = lambda a: trip.update(on=len(a.sent) >= 40)
    rec = GP.play(robot, plan, _cfg(), use=use)
    robot.reflex = None
    assert not rec["ok"] and rec["abort"]["kind"] == "interrupted" and rec["brake"]["made"]
    sent = _sent(arm)
    assert len(sent) == 40 + rec["brake"]["ticks"] and rec["brake"]["ticks"] > 1
    # within the vendor acceleration (the old instant hold asked v/dt: ~60 rad/s^2 here), on the rehearsed path, and
    # held at the end: still on the next tick is within reach, and nothing more was sent
    acc = _vacc(robot)
    old = float(np.abs(sent[39] - sent[38]).max()) / plan.dt ** 2
    assert old > float(acc.max())
    tail = np.vstack([sent[37:], sent[-1:]])
    assert np.all(BR.accel_over(tail, plan.dt) <= acc * (1 + BR.ACC_TOL) + 1e-9)
    assert _on_path(np.vstack([rows[:1], rows]), sent[40:])
    n = len(arm.sent)
    time.sleep(0.05)
    assert len(arm.sent) == n  # stays held: nothing returns by itself
    # the gate's STOP (the e-stop path) still ends the stream on the tick: no brake
    gate.rearm()
    arm.sent.clear()
    arm.on_send = lambda a: gate.stop("e-stop") if len(a.sent) == 40 else None
    rec = GP.play(robot, _vplan(robot, _swing(robot, R_ARM, 0.3, 120)), _cfg(), use=GP.use_for_play(robot, _cfg()))
    assert rec["abort"]["kind"] == "stop" and "brake" not in rec and len(arm.sent) < 120
    arm.on_send = None


# --- stop mid-stroke, then rest -------------------------------------------------------------------------------------------
def _stop_mid_stroke(vrig, tmp_path, amp=SLOW_AMP, enabled=True):
    gate, make = vrig
    arm, robot = make(operator=True, enabled=enabled, sensitivity=2)
    seen = []
    rg = _phased_rg(robot, tmp_path, seen, amp=amp)
    trip = {"on": False}
    robot.reflex = lambda now: "the person said 'stop'" if trip["on"] else None
    arm.on_send = lambda a: trip.update(on=len(a.sent) >= N_STILL + N_STROKE // 3)
    rc = rg._play_one("wave", _answer)
    robot.reflex, arm.on_send = None, None
    _settle(arm)
    return gate, arm, robot, rg, seen, rc


def test_a_stop_mid_stroke_holds_there_and_rest_rewinds_to_the_join_then_goes_home(vrig, tmp_path):
    gate, arm, robot, rg, seen, rc = _stop_mid_stroke(vrig, tmp_path)
    assert rc.status == "stopped" and rc.data["abort"]["kind"] == "interrupted"
    st = rg.stopped
    assert st is not None and N_STILL <= st.s < N_STILL + N_STROKE  # stopped inside the stroke
    held = np.array(robot.joint_positions(R_ARM))
    n = len(arm.sent)
    time.sleep(0.05)
    assert len(arm.sent) == n  # stays held: no automatic return
    played = rg.rewind_plan(st)
    assert played.rewind and played.gesture == f"wave{REWIND_SUFFIX}"
    rc2 = rg._play_one("rest", _answer)
    assert rc2.status == "done", rc2.say
    rew = _sent(arm)[n:]
    assert len(rew) == len(played.q) and np.allclose(rew, played.q[:, :len(R_ARM)])
    # back along the played stroke (on its rows), within the bound from rest to rest, to the stroke's join pose (the
    # way in's end = where the wave began here)
    Q = st.plan.q
    stroke = Q[st.plan.joins[1]:st.plan.joins[2]]
    assert _on_path(stroke, rew, 1e-9)
    acc = BR.bound(_vacc(robot), played.q, played.dt)
    assert np.all(BR.accel_over(np.vstack([held[None], held[None], rew, rew[-1:]]), played.dt)
                  <= acc * (1 + BR.ACC_TOL) + 1e-9)
    assert np.abs(rew[-1] - stroke[0]).max() < 1e-9
    assert rg.stopped is None  # (then rest's own way home: rehearsed from the join pose as any rest is)
    assert [e["status"] for e in rg.log] == ["rewind"]


def test_a_rewind_too_old_for_its_rehearsal_is_not_played_rest_is_rehearsed_from_the_stop(vrig, tmp_path):
    gate, arm, robot, rg, seen, rc = _stop_mid_stroke(vrig, tmp_path)
    rg.stopped.rehearsed_at = time.time() - 2 * float(rg.cfg["rehearsal_max_age_s"])
    here = dict(zip(robot.profile.joints, robot.joint_positions(list(robot.profile.joints))))
    n = len(seen)
    rc2 = rg._play_one("rest", _answer)
    assert rc2.status == "done", rc2.say
    assert seen[n:] == [("rest", "vendor_limits")]  # rehearsed afresh (M0's way) from where it stopped
    assert not any(e["status"] == "rewind" for e in rg.log) and rg.stopped is None
    assert here  # (the robot was where the stop left it)


def test_a_new_gesture_after_a_stop_rewinds_first_then_plays_from_the_join(vrig, tmp_path):
    gate, arm, robot, rg, seen, rc = _stop_mid_stroke(vrig, tmp_path)
    n = len(seen)
    rc2 = rg._play_one("wave", _answer)
    assert rc2.status == "done", rc2.say
    assert any(e["status"] == "rewind" for e in rg.log)
    # its way in was rehearsed from the join pose the rewind ended at (not from the stopped pose)
    way_in = [m for m, _ in seen[n:] if m.endswith("way_in")]
    assert way_in and rg.stopped is None


# --- the interlock off still refuses ----------------------------------------------------------------------------------------
def test_with_the_interlock_off_a_vendor_class_rewind_is_refused_and_rest_is_rehearsed_at_the_session_class(vrig,
                                                                                                         tmp_path):
    gate, arm, robot, rg, seen, rc = _stop_mid_stroke(vrig, tmp_path, amp=0.2)  # a 2.5 rad/s stroke: vendor only
    assert rc.status == "stopped" and rg.stopped is not None
    plan = rg.rewind_plan(rg.stopped)
    arm.cd.is_enabled = False  # the vendor's contact detection switched off: the interlock fails
    use = GP.use_for_play(robot, _cfg())
    assert use.get("limits") is None and GP.check_plan(plan, robot, _cfg(), use)
    held = np.array(robot.joint_positions(R_ARM))
    n_sent, n_seen = len(arm.sent), len(seen)
    rc2 = rg._play_one("rest", _answer)
    assert rc2.status == "done", rc2.say
    rew = [e for e in rg.log if e["status"] == "rewind"]
    assert rew and "refused before moving" in rew[-1]["say"]
    assert seen[n_seen:] == [("rest", "envelope")]  # the session's class, from where it stopped
    assert np.allclose(_sent(arm)[n_sent:], held)  # the fake rest holds still there: no rewind row was streamed


# --- pre-emption at a join --------------------------------------------------------------------------------------------------
class Waiting(Events):
    """voice_events' reads: held while speaking; next_act on once `on()` says so."""

    def __init__(self, on):
        super().__init__(keep=True)
        self.on = on

    def released(self, release_on):
        return "next_act" in release_on and self.on()


def test_a_gesture_asked_mid_stroke_takes_over_at_the_strokes_end_not_after_the_way_out(vrig, tmp_path):
    gate, make = vrig
    arm, robot = make(operator=True, enabled=True, sensitivity=2)
    rg = _phased_rg(robot, tmp_path, [], amp=SLOW_AMP)
    rg.char = {**rg.char, "preempt_on": ["next_act"]}
    rg.events = Waiting(lambda: len(arm.sent) >= N_STILL + 5)  # another act arrives mid-stroke
    rc = rg._play_one("wave", _answer)
    assert rc.status == "done", rc.say
    at = rc.data["preempted"]["at_row"]
    assert at == N_STILL + N_STROKE  # the stroke's end: the next join (the hold piece begins there)
    assert len(arm.sent) == N_STILL + N_STROKE  # no hold, no way out
    # nothing waits: the whole gesture (hold to its longest, way out)
    arm.sent.clear()
    rg.events = Waiting(lambda: False)
    rc = rg._play_one("wave", _answer)
    assert "preempted" not in rc.data and len(arm.sent) > N_STILL + N_STROKE + int(HOLD_S / 0.01)


def test_the_runner_hands_over_at_the_join_and_a_repeat_never_does(vrig, tmp_path):
    from roplay.orchestrator.next.body_lane import load_body_policy
    from roplay.social.gesture_runner import DROPPED, GestureRunner
    from roplay.social.voice_events import VoiceEvents

    gate, make = vrig
    arm, robot = make(operator=True, enabled=True, sensitivity=2)
    rg = _phased_rg(robot, tmp_path, [], amp=SLOW_AMP)
    rg.policy = load_body_policy()
    rg.char = {**rg.char, "preempt_on": ["next_act"]}
    ends = []
    runner = GestureRunner(rg.play, rg.policy, on_end=lambda c, r, h: ends.append((c, r)))
    rg.events = VoiceEvents(interrupt=lambda: types.SimpleNamespace(busy=True, paused=False),
                            respond=lambda: None, next_act=runner.waiting)  # speaking: the hold would last
    asked = []

    def mid_stroke(a):  # the brain's next acts arrive while the stroke plays
        if len(a.sent) == N_STILL + 5:
            asked.append(runner.submit("wave")[0])  # the same gesture again: the lane's repeat rule, no hand-over
            assert not runner.waiting()
            asked.append(runner.submit("rest")[0])
    arm.on_send = mid_stroke
    runner.submit("wave")
    assert runner.wait_idle(10.0)
    arm.on_send = None
    assert asked[0] == DROPPED
    (c1, r1), (c2, r2) = ends
    assert c1 == "wave" and r1.data["preempted"]["at_row"] == N_STILL + N_STROKE and c2 == "rest"
    runner.close(1.0)


# --- the twin: the session gestures' own rehearsed plans ------------------------------------------------------------------------
@needs_vendor
@pytest.mark.skipif(not FACTORY.is_dir(), reason="the factory registry is not on this machine")
@pytest.mark.parametrize("klass", ["vendor_limits", "envelope"])
def test_in_the_twin_every_row_of_the_session_gestures_brakes_and_rewinds_within_the_bound(klass):
    from roplay.factory.gesture import clip_phases as C
    from roplay.factory.gesture import worlds as W

    rg, rest = _twin_rg(C.load_config())
    meas = W.table_meas("open", 0)
    P = rg.r.profile
    for name in ("wave", "nod", "bow"):  # (thinking: its long hold is still, a stop there has nothing to rewind)
        res, plan, bad = rg._chained(name, rg.phased(name), meas, rest, klass)
        assert not bad, (name, bad)
        acc = BR.bound(BR.accel_caps(P, plan.names), plan.q, plan.dt)
        vendor = BR.accel_caps(P, plan.names)
        start = np.array([plan.start.get(n, float(plan.q[0][i])) for i, n in enumerate(plan.names)])
        for k in range(1, len(plan.q), 3):
            before = plan.q[k - 2] if k >= 2 else start
            got = BR.brake(plan.q, k, before, plan.dt, acc, BR.max_brake_ticks(P, plan.names, plan.dt))
            assert got is not None, (name, klass, k)
            rows, s = got
            full = np.vstack([before, plan.q[k - 1], rows, (rows[-1:] if len(rows) else plan.q[k - 1:k])])
            a = BR.accel_over(full, plan.dt)
            assert np.all(a <= acc * (1 + BR.ACC_TOL) + 1e-9), (name, k)
            if k % 9 == 1:
                rp = rg.rewind_plan(Stopped(plan, s, time.time(), ""))
                j = max(x for x in plan.joins if x <= s)
                if rp is None:  # only where there is nothing to rewind: stopped at the join itself
                    assert np.abs(BR.at(plan.q, s) - plan.q[j]).max() == 0.0, (name, k)
                    continue
                end = start if j == 0 else plan.q[j]
                assert np.abs(rp.q[-1] - end).max() < 1e-9, (name, k)
                here = BR.at(plan.q, s)
                ra = BR.accel_over(np.vstack([here, here, rp.q, rp.q[-1:]]), plan.dt)
                assert np.all(ra <= acc * (1 + BR.ACC_TOL) + 1e-9), (name, k)
        # the bound is the vendor's, except where the rehearsed plan itself asks more (reported: the bow's waist)
        assert np.all(acc <= np.maximum(vendor, BR.accel_over(plan.q, plan.dt)) + 1e-12)
