"""The low-cap stroke (roplay.rally.lowcap), twin only. Its faster caps are twin parameters (a vel_override
on the twin's copy of the profile); the robot's profile file keeps 0.3 rad/s."""

import numpy as np
import pytest

import roplay.rally.rally_play as rp
from roplay.rally.lowcap import LowCapStroke, Quintic, quintic_coef
from roplay.rally.swing import Limits
from roplay.rally.swing_lib import SwingLibrary
from roplay.rally.twin import RallyTwin


def test_quintic_meets_its_boundary_states():
    x0, v0, a0 = np.array([0.1, -0.2]), np.array([0.5, 0.0]), np.array([0.0, 1.0])
    x1, v1, a1 = np.array([0.4, 0.3]), np.array([0.9, -0.8]), np.zeros(2)
    T = 0.35
    q = Quintic(1.0, 1.0 + T, ["a", "b"], quintic_coef(x0, v0, a0, x1, v1, a1, T))
    f = lambda t: np.array([q.at(t)["a"], q.at(t)["b"]])
    h = 1e-4
    assert np.allclose(f(1.0), x0) and np.allclose(f(1.0 + T), x1)
    assert np.allclose((f(1.0 + h) - f(1.0)) / h, v0, atol=1e-3)
    assert np.allclose((f(1.0 + T) - f(1.0 + T - h)) / h, v1, atol=1e-3)
    pv, pa = q.peaks()
    assert pv >= 0.9 - 1e-6 and pa > 0


def test_robot_profile_cap_untouched():
    from roplay.embodiment.profile import load_profile

    assert load_profile("agibot_g2_omnipicker").control.max_joint_vel_rad_s == pytest.approx(0.3)


@pytest.mark.slow
def test_lowcap_rally_at_a_twin_cap_stays_under_it():
    """Rallies at a 1.0 rad/s twin cap: the stroke is planned, every command step stays under the cap,
    no faults, the paddle never breaks a clearance, and the profile's fast-ball rule holds."""
    cap = 1.0
    tw = RallyTwin(seed=2, vel_override=cap, stand_name="rally_stand", contact="published")
    tw.rally_mode, tw.rally_spread = True, 0.15
    r = tw.rally
    r.swing_lib = SwingLibrary.build_or_load(r, rp.ready_pose(r))
    r.predictor, r.ball_prm = "spin", tw.scene.air
    lc = LowCapStroke(r).install()
    steps = []
    tick0 = r.on_tick
    prev = {"q": None}

    def tick(now):
        tick0(now)
        q = np.array(tw.robot.commanded_positions(r.names))
        if prev["q"] is not None:
            steps.append(float(np.abs(q - prev["q"]).max()) * r.rate)
        prev["q"] = q

    r.on_tick = tick
    lim = Limits(0.93 * cap, 25.0, 600.0)
    for _ in range(3):
        rp.play_rally(r, lim, max_hits=3)
    assert lc.stats.get("planned", 0) >= 1
    assert max(steps) <= cap + 1e-6
    assert tw.robot.health() == []
    assert tw.min_table_clear >= r.cfg.table_clearance_m and tw.min_net_clear >= r.cfg.net_clearance_m
    assert r.robot.profile.control.max_joint_vel_rad_s == pytest.approx(cap)  # the twin's copy only
