"""roplay.motion.timing: every planned arm move is timed time-optimally under the joint speed / acceleration
limits, jerk-limited, never stepping past the profile's 0.3 rad/s rule on any tick."""

import numpy as np
import pytest

from roplay.embodiment.profile import load_profile
from roplay.motion import timing

P = load_profile("agibot_g2_omnipicker")
LIM = timing.limits(P, scale=1.0)
CAP_STEP = P.control.max_joint_vel_rad_s / P.control.joint_servo_rate_hz


def _paths():
    rng = np.random.default_rng(0)
    base = np.linspace(0, 1, 150)[:, None] * np.array([1.5, -0.8, 0.4, 1.0, 0.2, -0.3, 0.6])
    jitter = base + rng.normal(0, 0.001, base.shape)
    jitter[0], jitter[-1] = base[0], base[-1]
    return {"line": np.array([[0.0] * 7, [2.6, 1.0, -0.5, 0.2, 0, 0, 0.3]]),
            "short": np.array([[0.0] * 7, [0.02] + [0.0] * 6]),
            "arc": np.array([[np.sin(a), np.cos(a) - 1, 0.1 * a, 0, 0, 0, 0] for a in np.linspace(0, 3, 200)]),
            "corner": np.array([[0.0] * 7, [1.0] + [0.0] * 6, [1.0, 1.0] + [0.0] * 5]),
            "ik_jitter": jitter}


@pytest.mark.parametrize("name", list(_paths()))
def test_every_tick_under_the_rule_and_the_move_ends_on_the_path_end(name):
    Q = _paths()[name]
    out = timing.time_path(Q, LIM)
    steps = np.abs(np.diff(np.vstack([Q[:1], out]), axis=0)).max(axis=1)
    assert steps.max() <= timing.SAFE_SHARE * CAP_STEP + 1e-12
    assert np.array_equal(out[-1], Q[-1])
    assert steps[0] < 1e-4 and steps[-1] < 1e-4  # from rest, to rest (jerk-limited ends)
    s = timing.summary(out, LIM.dt)
    if name in ("line", "arc", "corner"):
        assert s["peak_acc"] <= LIM.acc * 1.25, s  # the acceleration limit (corners: rounded within it)


def test_a_long_move_runs_near_the_cap_not_one_slow_bell():
    Q = _paths()["line"]
    out = timing.time_path(Q, LIM)
    t = len(out) * LIM.dt
    lead = 2.6
    floor = lead / LIM.vel + LIM.vel / LIM.acc  # trapezoid: cruise + ramps
    assert t < floor + LIM.jerk_time + 0.1
    assert t < 0.5 * (1.5 * lead / (0.5 * 0.3))  # the old eased move (frac 0.5) took over 2x as long


def test_speed_scale_slows_everything_uniformly():
    Q = _paths()["line"]
    slow = timing.limits(P, scale=0.5)
    a, b = timing.time_path(Q, LIM), timing.time_path(Q, slow)
    assert 1.9 < len(b) / len(a) < 2.1
    assert timing.summary(b, LIM.dt)["peak_vel"] <= 0.5 * LIM.vel + 1e-9
    with pytest.raises(ValueError):
        timing.limits(P, scale=1.5)  # never past the profile's cap


def test_segment_caps_slow_only_their_stretch():
    Q = np.array([[0.0] * 7, [1.0] + [0.0] * 6, [1.1] + [0.0] * 6])
    out = timing.time_path(Q, LIM, sd_max=[np.inf, 0.02])
    v = np.diff(np.vstack([Q[:1], out])[:, 0]) / LIM.dt
    x = out[:, 0]
    assert v[(x > 1.02) & (x < 1.08)].max() <= 0.02 + 1e-6
    assert v[x < 0.9].max() > 0.25


def test_marks_fire_where_the_move_passes_the_waypoint():
    Q = np.array([[0.0] * 7, [1.0] + [0.0] * 6, [2.0] + [0.0] * 6])
    out, ticks = timing.time_path(Q, LIM, at=[0, 1, 2])
    assert ticks[0] == 0 and abs(out[ticks[1], 0] - 1.0) < 0.02 and ticks[2] <= len(out) - 1


def test_the_plain_fallback_keeps_the_same_rules(monkeypatch):
    monkeypatch.setattr(timing, "_ta", None)
    for name, Q in _paths().items():
        out = timing.time_path(Q, LIM)
        steps = np.abs(np.diff(np.vstack([Q[:1], out]), axis=0)).max()
        assert steps <= timing.SAFE_SHARE * CAP_STEP + 1e-12 and np.array_equal(out[-1], Q[-1]), name
