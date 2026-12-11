"""Run 4 cap sweep: roplay.rally.arm_dyn (what the arm actually did, read-only) and the vendor limits it compares
against. Twin only; the robot's profile cap stays 0.3 rad/s."""

import glob
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from roplay.rally.arm_dyn import URDF_EFFORT, URDF_VEL, ArmDynLog


def test_urdf_limits_match_the_vendor_file():
    fs = sorted(glob.glob("data/twin/g2/mj*/g2_crs_omnipicker.urdf"))
    if not fs:
        pytest.skip("twin model not built")
    lim = {j.get("name"): j.find("limit") for j in ET.parse(fs[-1]).getroot().iter("joint")}
    for k in range(7):
        el = lim[f"idx6{k + 1}_arm_r_joint{k + 1}"]
        assert float(el.get("velocity")) == pytest.approx(URDF_VEL[k])
        assert float(el.get("effort")) == pytest.approx(URDF_EFFORT[k])


def test_merge_takes_maxima_and_sums():
    row = lambda v, s: {"names": list("abcdefg"), "vmax": [v] * 7, "amax": [1.0] * 7, "tau_ctrl": [1.0] * 7, "tau_motor": [2.0] * 7,  # noqa: E731
                        "sat_ticks": [s] * 7, "lag_max_mrad": 10 * v, "lag_p99_mrad": 5 * v, "reach_max_m": 0.9, "moving_ticks": 3,
                        "stop": {"5.0": {"blade_max_m": v / 10, "blade_p99_m": 0.0, "stop_time_max_s": v / 5, "reach_max_m": 0.95,
                                         "gate_fail_ticks": s}}}
    m = ArmDynLog.merge([row(1.0, 1), row(2.0, 2)])
    assert m["vmax"] == [2.0] * 7 and m["sat_ticks"] == [3] * 7 and m["moving_ticks"] == 6
    assert m["vmax_frac_urdf"][0] == pytest.approx(2.0 / URDF_VEL[0], abs=1e-3)
    assert m["stop"]["5.0"]["gate_fail_ticks"] == 3 and m["stop"]["5.0"]["reach_margin_m"] == pytest.approx(0.15)
    assert m["reach_margin_m"] == pytest.approx(0.2)


def test_log_measures_a_move_without_commanding():
    """A slow sweep of joint 1 in the twin (2.0 rad/s twin cap): the log sees the speed, a harder brake stops
    shorter, and logging changes no command."""
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=0, vel_override=2.0, stand_name="rally_stand")
    log = ArmDynLog(tw)
    names = log.names
    q0 = np.array(tw.robot.commanded_positions(names))
    v = 0.6  # rad/s, joint 1
    for k in range(40):
        q = q0.copy()
        q[0] += v * 0.01 * (k + 1)
        tw.robot.servo(names, q.tolist())
        tw._sync_paddle()
        before = tw.robot.commanded_positions(names)
        log.tick(tw.robot.now())
        assert tw.robot.commanded_positions(names) == before
    s = log.summary()
    assert 0.4 < s["vmax"][0] < 0.8 and max(s["vmax"][1:]) < 0.2
    assert s["moving_ticks"] > 20 and s["lag_max_mrad"] > 0
    assert s["stop"]["5.0"]["blade_max_m"] > s["stop"]["25.0"]["blade_max_m"] > 0
    assert s["stop"]["5.0"]["stop_time_max_s"] == pytest.approx(s["vmax"][0] / 5.0, rel=0.2)
    assert tw.robot.health() == []


def test_empty_swing_library_is_refused_not_cached(monkeypatch, tmp_path):
    """Run 4 finding: a library flood-filled from a ready pose whose face is far from READY_FACE solves nothing; it
    must raise, not be cached as 'no reach' (every later ball would read 'out of reach')."""
    import roplay.rally.swing_lib as sl

    class Empty:
        ok = np.zeros((2, 2), bool)

    monkeypatch.setattr(sl, "CACHE", tmp_path)
    monkeypatch.setattr(sl.SwingLibrary, "_key", classmethod(lambda cls, r, q: "k"))
    monkeypatch.setattr(sl.SwingLibrary, "build", classmethod(lambda cls, r, q, log=print: Empty()))
    with pytest.raises(ValueError):
        sl.SwingLibrary.build_or_load(object(), {})
    assert not list(tmp_path.iterdir())
