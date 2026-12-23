"""pp-robotpath (12-22): rally_play.Drive's per-tick commanded-acceleration clip (ROPLAY_RALLY_ACC_CLIP) and the motion
switches (ROPLAY_RALLY_CMDTIME split out of ROPLAY_RALLY_FAST)."""

from types import SimpleNamespace

import numpy as np
import pytest

import roplay.rally.rally_play as rp
from roplay.rally import fast_mode as FM

RATE = 100.0


def _drive(monkeypatch, clip=30.0):
    monkeypatch.setattr(rp, "ACC_CLIP_RAD_S2", clip)
    d = rp.Drive.__new__(rp.Drive)
    d.rally = SimpleNamespace(rate=RATE)
    return d


def _play(d, path):
    """Feed path samples through _acc_clip as Drive.go does (last / prev command kept): the commands sent."""
    sent = [path[0], path[0]]
    d.prev_cmd, d.last_cmd, d._raw_last = {"j": path[0]}, {"j": path[0]}, {"j": path[0]}
    for c in path[1:]:
        out = d._acc_clip(d.last_cmd, {"j": c})
        d.prev_cmd, d.last_cmd = d.last_cmd, out
        sent.append(out["j"])
    return np.array(sent)


def test_a_path_inside_the_clip_is_sent_unchanged(monkeypatch):
    d = _drive(monkeypatch)
    t = np.arange(0, 0.6, 0.01)
    path = 0.5 * (1 - np.cos(np.pi * t / 0.6))  # peak 2.6 rad/s, peak acceleration 13.7 rad/s^2 < 30
    assert np.array_equal(_play(d, list(path))[1:], path)


def test_a_step_is_spread_at_the_clip_and_never_overshoots(monkeypatch):
    d = _drive(monkeypatch)
    path = [0.0] * 5 + [0.05] * 60  # a 5 cm step (a re-plan branching in the command's past)
    s = _play(d, path)
    v = np.diff(s) * RATE
    a = np.diff(v) * RATE
    assert np.abs(a).max() <= 30.0 + 1e-6
    assert s.max() <= 0.05 + 1e-9  # no overshoot past the path
    assert abs(s[-1] - 0.05) < 1e-6  # and it arrives


def test_a_velocity_jump_is_caught_up_smoothly(monkeypatch):
    d = _drive(monkeypatch)
    t = np.arange(0, 0.5, 0.01)
    path = np.where(t < 0.1, 0.0, 2.0 * (t - 0.1))  # 0 -> 2 rad/s in one tick (390 rad/s^2 ticks in the twin)
    s = _play(d, list(path))
    a = np.diff(np.diff(s)) * RATE * RATE
    assert np.abs(a).max() <= 30.0 + 1e-6
    assert abs(s[-1] - path[-1]) < 5e-3  # back on the path within the stroke
    assert np.all(s[1:] <= path + 1e-9)  # it trails, never leads


def test_the_switches_on_for_play_and_off_in_the_module():
    assert rp.ACC_CLIP_RAD_S2 is None and rp.UPDATE_AT_CMD is False  # (rally_eval / the scorecard: unchanged)
    assert FM.motion_switches({}) == FM.MOTION_DEFAULTS == {"cmdtime": True, "acc_clip": FM.ACC_CLIP_RAD_S2}
    assert FM.motion_switches({FM.CMDTIME_ENV: "1", FM.ACC_CLIP_ENV: "on"}) == {"cmdtime": True, "acc_clip": FM.ACC_CLIP_RAD_S2}
    assert FM.motion_switches({FM.ACC_CLIP_ENV: "25"})["acc_clip"] == 25.0
    assert FM.motion_switches({FM.ACC_CLIP_ENV: "0", FM.CMDTIME_ENV: "0"}) == {"cmdtime": False, "acc_clip": None}
    with pytest.raises(ValueError):
        FM.motion_switches({FM.ACC_CLIP_ENV: "2"})
    assert "cmdtime" not in FM.FAST  # its own switch now, not part of the fast bundle


def test_apply_motion_sets_and_reports(monkeypatch):
    monkeypatch.setattr(rp, "UPDATE_AT_CMD", False)
    monkeypatch.setattr(rp, "ACC_CLIP_RAD_S2", None)
    done = FM.apply_motion({"cmdtime": True, "acc_clip": 30.0})
    assert rp.UPDATE_AT_CMD is True and rp.ACC_CLIP_RAD_S2 == 30.0
    assert done == {"cmdtime": (False, True), "acc_clip": (None, 30.0)}
