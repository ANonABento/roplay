"""The three-in-a-row bench's TWIN-ONLY speed cap: it changes the profiles this process loads and nothing
else (the robot profile file keeps 0.3; the robot's code never reads it), and it goes back on None."""

from pathlib import Path

import numpy as np
import yaml

from roplay.orchestrator import three_twin

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "configs" / "robots" / "agibot_g2_omnipicker.yaml"


def test_twin_cap_in_process_only_and_restored(tmp_path):
    import roplay.embodiment.profile as P
    from roplay.sim import robot as sim_robot

    three_twin._modules(str(tmp_path))  # g2common as the bench imports it
    import g2common

    try:
        three_twin.twin_cap(0.75)
        assert P.load_profile("agibot_g2_omnipicker").control.max_joint_vel_rad_s == 0.75
        assert sim_robot.load_profile("agibot_g2_omnipicker").control.max_joint_vel_rad_s == 0.75
        assert g2common.Servo.MAX_VEL == 0.75
        # the file on disk is untouched
        assert yaml.safe_load(PROFILE.read_text())["control"]["max_joint_vel_rad_s"] == 0.3
    finally:
        three_twin.twin_cap(None)
    assert P.load_profile("agibot_g2_omnipicker").control.max_joint_vel_rad_s == 0.3
    assert sim_robot.load_profile("agibot_g2_omnipicker").control.max_joint_vel_rad_s == 0.3
    assert g2common.Servo.MAX_VEL == 0.3


def test_robot_code_never_reads_the_twin_cap():
    for f in (ROOT / "roplay" / "runtime" / "g2").rglob("*.py"):
        src = f.read_text()
        assert "twin_cap" not in src and "twin-cap" not in src, f


def test_speed_stats_trapezoid():
    rate, vel, acc = 100.0, 0.5, 0.5
    # one joint: ramp up at acc to vel, cruise 1 s, ramp down, hold 0.5 s
    v = np.concatenate([np.arange(0, vel, acc / rate), np.full(100, vel), np.arange(vel, 0, -acc / rate), np.zeros(50)])
    q = np.cumsum(v) / rate
    ticks = [(k / rate, ("j",), [float(x)], [float(x)]) for k, x in enumerate(q)]
    s = three_twin.speed_stats(ticks, rate, vel, acc)
    assert s["streams"] == 1 and s["ticks"] == len(q)
    assert abs(s["peak_cmd_speed_rad_s"] - vel) < 0.01
    assert abs(s["peak_cmd_acc_rad_s2"] - acc) < 0.05
    assert abs(s["secs"]["cruise"] - 1.1) < 0.15 and abs(s["secs"]["ramp"] - 1.8) < 0.2


def test_sim_clocks_leave_the_process_time_alone():
    import time
    import types

    calls = []
    hw = types.SimpleNamespace(now=lambda: 12.5)
    gdk = types.SimpleNamespace(sleep=calls.append)
    g2c_time, real_time = three_twin.sim_clocks(hw, gdk)
    real_sleep = time.sleep
    g2c_time.sleep(0.01)  # the Servo's pacing: the tick already stepped the twin
    real_time.sleep(0.4)  # RealG2's own wait: steps the twin
    assert calls == [0.4] and real_time.monotonic() == 12.5
    assert time.sleep is real_sleep and g2c_time.perf_counter is time.perf_counter
