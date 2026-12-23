"""pp-robotpath (12-22): the play stages' safe ends (roplay.rally.safe_end). An error mid-swing brakes the arm smoothly
(it used to hold its last swing command: a velocity step at swing speed); SIGTERM is the stop word and the stage ends;
afterwards the arm goes back to the tuck by the checked route (it used to stay over the table)."""

import os
import signal
import time

import numpy as np
import pytest

from roplay.rally import safe_end
from roplay.rally.rally_play import play_rally
from roplay.rally.schemas import RallyPhase
from roplay.rally.swing import Limits
from roplay.rally.twin import RallyTwin
from roplay.robot.interface import Interrupted

LIM = Limits(2.5, 25.0, 600.0)
CAP = 3.6


@pytest.fixture(scope="module")
def twin():
    tw = RallyTwin(seed=2, vel_override=CAP)
    tw.rally_mode = True
    tw.rally.feedforward = None  # as on the robot (robot_play.configure_returns): the command leads its plan by LAG_S
    return tw


def _cmd_log(tw, extra):
    """on_tick: record the commanded arm joints every tick, then run `extra(now, q)`."""
    rally = tw.rally
    log = []

    def hook(now):
        tw.tick(now)
        q = np.array(tw.robot.commanded_positions(rally.names))
        log.append(q)
        extra(now, q, log)

    return hook, log


def _near(tw, q_ref, tol=0.02):
    q = tw.robot.commanded_positions(tw.rally.names)
    return max(abs(a - q_ref[j]) for a, j in zip(q, tw.rally.names)) < tol


class Boom(RuntimeError):
    pass


def test_an_error_mid_swing_brakes_smoothly_then_the_arm_tucks(twin):
    tw, rally = twin, twin.rally
    q_tuck = rally._q_cmd()
    fired = {"t": None, "i": None}

    def extra(now, q, log):
        if fired["t"] is None and rally.phase == RallyPhase.POINT and len(log) > 2:
            v = np.abs(log[-1] - log[-2]).max() * rally.rate
            if v > 1.0:  # the swing is under way
                fired["t"], fired["i"] = now, len(log)
                raise Boom("a planner job's error")

    hook, log = _cmd_log(tw, extra)
    rally.on_tick = hook
    try:
        with pytest.raises(Boom):
            for _ in range(6):  # (a feed the planner doesn't swing at: the next point)
                play_rally(rally, LIM, max_hits=1)
    finally:
        rally.on_tick = tw.tick
    assert fired["t"] is not None, "no swing in 6 points"
    assert getattr(rally, "stopped_on_error", None), "no smooth stop after the error"
    after = np.array(log[fired["i"] - 2:])
    v = np.diff(after, axis=0) * rally.rate
    acc = np.abs(np.diff(v, axis=0)).max(axis=1) * rally.rate
    assert np.abs(v[-1]).max() < 1e-3, "the arm still moves after the stop"
    # the stop decelerates at the limit (rally_play.smooth_stop); the robot's cap clip adds no step of its own
    assert acc.max() <= LIM.acc * 1.6, acc.max()
    assert tw.robot.health() == []
    res = safe_end.tuck_when_safe(rally, q_tuck)
    assert res["result"] == "tucked", res
    assert _near(tw, q_tuck)
    assert tw.robot.health() == []


def test_sigterm_during_the_glide_holds_and_the_stage_ends_in_the_tuck(twin):
    tw, rally = twin, twin.rally
    q_tuck = rally._q_cmd()
    tw.robot.reflex = rally.reflex  # as build_motion_rig: stop words hold any glide
    term = safe_end.Terminator().install()
    term.rally = rally
    sent = {"t": None}

    def extra(now, q, log):
        if sent["t"] is None and rally.phase == RallyPhase.SETTING and len(log) > 15:
            sent["t"] = now
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(0.01)  # (the handler runs at the next bytecode boundary of this thread)

    hook, log = _cmd_log(tw, extra)
    rally.on_tick = hook
    try:
        with pytest.raises(Interrupted):  # the robot's own reflex hold in the glide (the play stage ends on it)
            play_rally(rally, LIM, max_hits=1)
    finally:
        rally.on_tick = tw.tick
        term.uninstall()
    assert sent["t"] is not None and term.requested and term.reason == "SIGTERM"
    assert len(log) < 400, "the glide ran on after SIGTERM"
    res = safe_end.tuck_when_safe(rally, q_tuck)
    assert res["result"] == "tucked", res
    assert _near(tw, q_tuck)
    tw.robot.reflex = None


def test_sigterm_mid_swing_is_the_rallys_smooth_stop(twin):
    tw, rally = twin, twin.rally
    q_tuck = rally._q_cmd()
    term = safe_end.Terminator().install()
    term.rally = rally
    sent = {"t": None}

    def extra(now, q, log):
        if sent["t"] is None and rally.phase == RallyPhase.POINT and len(log) > 2 and \
                np.abs(log[-1] - log[-2]).max() * rally.rate > 1.0:
            sent["t"] = now
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(0.01)

    hook, log = _cmd_log(tw, extra)
    rally.on_tick = hook
    try:
        for _ in range(6):
            r = play_rally(rally, LIM, max_hits=1)
            if sent["t"] is not None:
                break
    finally:
        rally.on_tick = tw.tick
        term.uninstall()
    assert sent["t"] is not None
    assert r.outcome == "aborted" and r.abort_reason == "voice_stop_word" and "stopped smoothly" in r.notes, r
    assert safe_end.tuck_when_safe(rally, q_tuck)["result"] == "tucked"
    assert _near(tw, q_tuck)


def test_a_second_signal_leaves_at_once():
    term = safe_end.Terminator()
    term._on(signal.SIGTERM, None)
    assert term.requested
    with pytest.raises(SystemExit):
        term._on(signal.SIGTERM, None)


def test_the_robots_own_refusals_are_not_braked_again():
    from roplay.robot.safety import SafetyViolation

    assert safe_end.robot_refused(SafetyViolation("x"))
    assert safe_end.robot_refused(Interrupted("stop", 0.0))
    assert not safe_end.robot_refused(KeyError("x"))
    assert safe_end.hold_on_error(None, LIM, None, KeyError("x")) is None


def test_the_tuck_waits_for_a_trip_to_be_cleared():
    class R:
        def reflex(self, now):
            return None

    res = safe_end.tuck_when_safe(R(), {}, trip=lambda: "J2 collision")
    assert res["result"] == "held" and "trip" in res["why"]


def test_a_stop_pipe_line_reaches_the_handler(tmp_path):
    got = []
    p = safe_end.StopPipe(str(tmp_path / "stop.fifo"), got.append)
    assert p.ok
    for _ in range(2):  # (the pipe is re-opened after each writer)
        with open(p.path, "w") as f:
            f.write("stop\n")
        t_end = time.time() + 2.0
        while len(got) < 1 and time.time() < t_end:
            time.sleep(0.01)
    t_end = time.time() + 2.0
    while len(got) < 2 and time.time() < t_end:
        time.sleep(0.01)
    p.close()
    assert got == ["stop", "stop"]


def test_stop_through_the_pipe_with_stdin_on_dev_null(tmp_path, monkeypatch):
    """The play stages' Stdin with stdin = /dev/null (nohup / a service): `echo stop > PIPE` still holds the arm (the
    rally's stop word) and, in an unattended run, ends the stage."""
    import sys
    from pathlib import Path

    from roplay.rally.routine import StopWordReflex

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import play_rally_robot as P

    monkeypatch.setenv("ROPLAY_PP_STOP_PIPE", str(tmp_path / "stop.fifo"))
    with open(os.devnull) as devnull:
        monkeypatch.setattr(sys, "stdin", devnull)
        s = P.Stdin()
        assert s.input("") == "q"  # stdin closed at once: a prompt reads quit (an unattended run uses --yes)
    assert s.pipe.ok

    class Robot:
        def now(self):
            return 1.5

    class Rally:
        reflex = StopWordReflex()
        robot = Robot()

    term = safe_end.Terminator()
    s.rally, s.on_stop = Rally(), term.request
    with open(s.pipe.path, "w") as f:
        f.write("stop\n")
    t_end = time.time() + 2.0
    while not term.requested and time.time() < t_end:
        time.sleep(0.01)
    s.pipe.close()
    assert s.stop_t == 1.5 and term.requested
    assert Rally.reflex(0.0)  # the rally's stop word is waiting for its next check


def _rec(reason, hits=0, outcome="aborted"):
    from types import SimpleNamespace

    return SimpleNamespace(outcome=outcome, abort_reason=reason, rally_hits=hits)


def test_the_stage_list_names_the_rallys_real_clearance_stops():
    """The play stages listed table_clearance / net_clearance; the rally's stops are too_close_to_table / _net."""
    for reason in ("too_close_to_table", "too_close_to_net", "robot_refused", "out_of_reach"):
        assert safe_end.StagePolicy().ends(_rec(reason))
    for reason in ("voice_stop_word", "person_in_reach", "person_near"):
        assert not safe_end.StagePolicy().ends(_rec(reason))
    assert not safe_end.StagePolicy().ends(_rec("none", outcome="returned"))


def test_skip_policy_skips_after_a_hit_and_the_first_clearance_stop_only():
    p = safe_end.StagePolicy(skip=True)
    assert not p.ends(_rec("too_close_to_table", hits=2))  # the way back after a return
    assert not p.ends(_rec("too_close_to_net"))  # the stage's first in-swing clearance stop
    assert p.ends(_rec("too_close_to_table"))  # the second
    assert p.ends(_rec("robot_refused", hits=3)) and p.ends(_rec("out_of_reach"))  # never skipped
    assert len(p.skipped) == 2
