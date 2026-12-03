"""Ping pong lifecycle (spec gate 3, v4): the phases, stop words vs chatter during a point, the hold
after contact, the table drift check, and the speed cap staying the profile's."""

import numpy as np
import pytest

from roplay.embodiment.profile import load_profile
from roplay.rally.config import RallyConfig, arm_speed, load_rally
from roplay.rally.routine import heard_stop
from roplay.rally.schemas import RallyPhase
from roplay.rally.table_cal import check_drift
from roplay.rally.twin import RallyTwin


@pytest.fixture(scope="module")
def twin():
    return RallyTwin(seed=21)


def _say_at(tw, after_ready_s, text):
    """The person says `text` this long after the paddle is set."""
    state = {"ready": None, "said": False}

    def hook(now):
        tw.tick(now)
        if tw.rally.phase == RallyPhase.READY and state["ready"] is None:
            state["ready"] = now
        if state["ready"] is not None and not state["said"] and now - state["ready"] >= after_ready_s:
            state["said"] = True
            tw.rally.reflex.heard(text)

    tw.rally.on_tick = hook


def test_a_point_runs_through_the_phases(twin):
    twin.rally.on_tick = twin.tick
    r = twin.rally.play_point("middle")
    seq = [p for _, p in twin.rally.phases]
    i = len(seq) - 1 - seq[::-1].index(RallyPhase.SETTING)
    assert seq[i:] == [RallyPhase.SETTING, RallyPhase.READY, RallyPhase.POINT, RallyPhase.POST, RallyPhase.INTERMISSION]
    t = dict((p, t) for t, p in twin.rally.phases[i:])
    assert t[RallyPhase.INTERMISSION] - t[RallyPhase.POST] >= twin.cfg.post_contact_hold_s - 1e-6
    assert r.outcome in ("blocked", "passed")


def test_chatter_doesnt_stop_a_point_but_stop_does(twin):
    _say_at(twin, 0.2, "nice one, come on then")
    r = twin.rally.play_point("middle")
    assert r.outcome != "aborted" and "nice one, come on then" in twin.rally.reflex.ignored
    twin.serve = False
    try:
        _say_at(twin, 0.2, "stop!")
        held = None
        r = twin.rally.play_point("middle")
        held = twin.robot.commanded_positions(twin.rally.names)
    finally:
        twin.serve = True
        twin.rally.on_tick = twin.tick
    assert r.outcome == "aborted" and r.abort_reason == "voice_stop_word"
    assert held == twin.robot.commanded_positions(twin.rally.names)


@pytest.mark.parametrize("text,stop", [("stop", True), ("freeze!", True), ("hold on", True), ("wait wait", True),
                                       ("ok abort that", True), ("great shot", False), ("again!", False),
                                       ("what a smash", False)])
def test_stop_words(text, stop):
    assert heard_stop(text) is stop


def test_no_hit_times_out_and_holds(twin):
    twin.serve = False
    old = twin.cfg.serve_timeout_s
    twin.cfg.serve_timeout_s = 1.0
    try:
        r = twin.rally.play_point("backhand")
    finally:
        twin.serve, twin.cfg.serve_timeout_s = True, old
    assert r.outcome == "timeout"
    assert twin.robot.health() == []


def test_table_drift_check():
    cfg = RallyConfig()
    c = np.array([[0.35, -0.76, -0.72], [0.35, 0.76, -0.72], [3.09, 0.76, -0.72], [3.09, -0.76, -0.72]])
    assert check_drift(c, c + [0.005, 0, 0], cfg).ok  # 5 mm: below what the head can see; fine
    assert not check_drift(c, c + [0.03, 0, 0], cfg).ok  # 3 cm: moved
    tilt = c.copy()
    tilt[2:, 2] += 2.74 * np.tan(np.radians(2.0))
    assert not check_drift(c, tilt, cfg).ok


def test_speed_cap_is_the_profiles_unless_the_twin_says_otherwise():
    prof = load_profile("agibot_g2_omnipicker")
    assert arm_speed(prof) == prof.control.max_joint_vel_rad_s == 0.3
    assert arm_speed(prof, 1.2) == 1.2  # twin-only override; the profile file is untouched
    assert load_rally().camera_rate_hz == 30
