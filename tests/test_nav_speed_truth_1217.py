"""Speed truth 12-17 (robot S1 printed "the base drives 0.85 x the command ... set ROPLAY_NAV_TWIST_GAIN=0.85", top
speed 0.53 m/s at a 0.3 ceiling): the verdict against the speed commanded in steady cruise and its advice's direction,
repeated (stale) poses not making speed peaks (real_nav.PoseTrack), a real overshoot still caught (verdict and the
velocity-mode overspeed guard), and the raw per-poll samples kept."""

from __future__ import annotations

import math

import numpy as np
import pytest

from roplay.runtime.navigation import real_nav
from roplay.runtime.navigation import speed_truth as st
from roplay.runtime.navigation.real_nav import PoseTrack, PoseWatch

DIST = {"map": 2.0, "odom": 2.005, "lidar_icp": 2.01}


# --- the verdict ---------------------------------------------------------------------------------------------------------
def _cruise(ratio, median=0.26, mx=0.31):
    return {k: {"median": median, "max": mx, "n": 80, "cruise_ratio": ratio, "cruise_n": 40}
            for k in ("map", "map_fit", "odom")}


def test_verdict_compares_with_the_command_not_the_ceiling():
    # the drive's median is 0.26 (ramps, the goal's slow-down) but in steady cruise the base drove what we sent
    v = st.verdict(0.3, _cruise(1.0), DIST)
    assert v["vs_command"] == pytest.approx(1.0) and v["set_twist_gain"] is None
    assert "drives the command" in v["why"] and "TWIST_GAIN=" not in v["why"]


def test_verdict_advice_follows_twist_gain_direction():
    slow = st.verdict(0.3, _cruise(0.85), DIST)  # under the command: under the ceiling, no safety fix
    assert slow["set_twist_gain"] == pytest.approx(0.85) and "RAISE" in slow["why"] and "nothing to fix" in slow["why"]
    assert "so the ceiling holds" not in slow["why"]
    fast = st.verdict(0.3, _cruise(1.2, median=0.34, mx=0.37), DIST)  # over: the gain divides the twist down
    assert fast["set_twist_gain"] == pytest.approx(1.2) and "so the ceiling holds" in fast["why"]
    # already running with TWIST_GAIN 1.2 and tracking: the base's own gain is 1.2, nothing more to set
    held = st.verdict(0.3, _cruise(1.0), DIST, gain=1.2)
    assert held["base_gain"] == pytest.approx(1.2) and held["set_twist_gain"] is None
    # the sign of the correction: sending command / gain at the base's own gain gives the command back
    for g in (0.85, 1.2):
        assert (0.3 / g) * g == pytest.approx(0.3)


def test_the_robot_1217_numbers_show_no_overshoot_and_no_gain():
    """The S1 log of 12-17 (no command log, no cruise ratios): a lower bound, no advice, peaks named."""
    speeds = {"map": {"median": 0.262, "max": 0.534, "n": 84}, "map_read": {"median": 0.262, "max": 0.534, "n": 84},
              "map_fit": {"median": 0.256, "max": 0.40, "n": 84}, "odom": {"median": 0.248, "max": 0.472, "n": 88}}
    v = st.verdict(0.3, speeds, {"map": 2.135, "odom": 2.101, "lidar_icp": 2.163})
    assert v["set_twist_gain"] is None and "TWIST_GAIN=" not in v["why"]
    assert "no evidence the base exceeds the ceiling" in v["why"] and "lower bound" in v["why"]
    assert "disagree by 6.2 cm" in v["why"]


# --- repeated poses: no peaks ----------------------------------------------------------------------------------------------
def _robot_reads(v=0.3, secs=8.0, hold=(0.08, 0.32), poll=0.1, lag=0.04, seed=3, stamps=False):
    """(t_read, pose, stamp) as PoseWatch reads a SLAM output that refreshes every `hold` s (uniform) and is read
    `lag` s late (uniform), driving straight at `v` (the robot's shape, 12-17)."""
    rng = np.random.default_rng(seed)
    outs, t = [], 0.0
    while t < secs + 1.0:
        outs.append((t, (v * t + rng.normal(0, 0.003), rng.normal(0, 0.003), 0.0)))
        t += rng.uniform(*hold)
    reads, t = [], 0.5
    while t < secs:
        tr = t + rng.uniform(0.0, lag)
        out = [o for o in outs if o[0] <= tr - 0.02][-1]  # (the output a little before the read)
        reads.append((tr, out[1], out[0] if stamps else None))
        t += poll + rng.uniform(-0.02, 0.02)
    return reads


def _peaks(reads):
    tr = PoseTrack(64)
    raw = []
    new, old, fit = [], [], []
    for t, p, s in reads:
        tr.add(t, p, s)
        raw.append((t, p))
        if t > 1.6:  # (a full window)
            new.append(math.hypot(*tr.velocity(real_nav.SPEED_GUARD_S)))
            old.append(math.hypot(*PoseWatch._window_velocity(raw[-30:])))
            fit.append(tr.fit(real_nav.SPEED_FIT_S))
    return max(old) / 0.3, max(new) / 0.3, max(fit) / 0.3, float(np.median(new)) / 0.3


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_repeated_poses_do_not_make_speed_peaks(seed):
    old, new, fit, med = _peaks(_robot_reads(seed=seed))
    assert old > 1.4  # nav2/3's read-time estimator: the robot's ~2x peaks reproduced
    assert new < 1.25 and fit < 1.12 and med == pytest.approx(1.0, abs=0.05)


def test_vendor_stamps_are_used_when_given():
    old, new, fit, med = _peaks(_robot_reads(seed=4, stamps=True))
    assert new < 1.15 and fit < 1.06 and med == pytest.approx(1.0, abs=0.03)


def test_a_held_pose_reads_still_after_the_hold():
    tr = PoseTrack(64)
    for k in range(10):  # moving 0.3 m/s at 10 Hz
        tr.add(0.1 * k, (0.03 * k, 0.0, 0.0))
    for k in range(10, 20):  # stopped: the same output read again and again
        tr.add(0.1 * k, (0.27, 0.0, 0.0))
    assert math.hypot(*tr.velocity(real_nav.SPEED_GUARD_S)) < real_nav.STILL_SPEED
    assert tr.repeats >= 5


# --- the fake drive with the robot's shape ---------------------------------------------------------------------------------
def test_robot_shape_on_the_fake_reads_the_command_and_keeps_raw_samples():
    r = st.fake_drive(**st.CASES["robot_1217"])
    assert r["status"] == "done" and r["basis"].startswith("steady")
    assert r["vs_command"] == pytest.approx(1.0, abs=st.GAIN_TOL) and r["set_twist_gain"] is None
    assert r["peak"]["map_fit"] < real_nav.OVERSPEED_STOP and r["peak"]["map"] < 1.35
    s = r["samples"]
    assert len(s) > 30 and any(x["cruise"] for x in s)
    one = s[len(s) // 2]
    assert one["cmd"] == pytest.approx(0.3, abs=0.005) and one["raw"]["map"] and one["raw"]["map_stamp"] is None
    assert {"t", "map", "map_read", "map_fit", "odom"} <= set(one) and one["raw"]["odom"] is not None


def test_a_real_045_overshoot_is_caught_and_the_advice_points_down():
    r = st.fake_drive(**st.CASES["base_045"])  # the base drives 1.5 x: 0.45 m/s at our 0.3
    assert r["status"] == "failed" and "ceiling" in r["drive_why"]
    assert r["truth_m"] < 1.5  # the velocity-mode overspeed guard stopped it on the way
    assert r["set_twist_gain"] is not None and r["set_twist_gain"] > 1.25  # divide the twist: the real speed comes down
    assert "overshoots" in r["why"] and "TWIST_GAIN=" in r["why"]
