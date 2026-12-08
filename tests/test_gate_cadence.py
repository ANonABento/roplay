"""Audit B2 (12-08): the rehearsal gate's check cadence follows the robot's speed (SIM-06), its gaps sit inside what
it measures (SIM-05) and under the IK's (SIM-02), and S9 says whether the gap still covers the real arm's deviation
from its plan at a session cap (SIM-01)."""

import math
from types import SimpleNamespace

import pytest

from roplay.sim import gate as G


def test_s9_gap_cover_by_cap():
    """0.3 and 1.0 rad/s: the measured deviation fits in half the 20 mm gap; 1.5 (the transit class, 16 mrad at a
    0.8 m lever = 12.8 mm) doesn't; faster than anything measured is refused (fail closed)."""
    assert G.speed_gap_check(0.3)["ok"] and G.speed_gap_check(1.0)["ok"]
    r = G.speed_gap_check(1.5)
    assert not r["ok"] and r["deviation_m"] == pytest.approx(0.0128) and "1.5 rad/s" in r["why"]
    u = G.speed_gap_check(2.0)
    assert not u["ok"] and u["track_err_rad"] is None and "faster than any measured" in u["why"]
    assert G.tracking_err_at(0.1) == pytest.approx(0.005)  # below the slowest measured: its value
    assert G.speed_gap_check(1.5, gap=0.030)["ok"]  # a 30 mm gap would cover it (a decision, not made here)


def test_s9_numbers_match_their_sources():
    """TRACK_ERR_MEASURED quotes the profile's 12-08 stop-test numbers (7 mrad at 1.0, 16 at 1.5); the lever fallback
    is the profile's own."""
    from roplay.embodiment import load_profile

    P = load_profile("agibot_g2_omnipicker")
    assert dict(G.TRACK_ERR_MEASURED)[1.0] == 0.007 and dict(G.TRACK_ERR_MEASURED)[1.5] == 0.016
    assert P.speed_caps.lever_m_per_rad == G.LEVER_FALLBACK_M_PER_RAD
    assert G.CHECK_SPACING_M == G.REHEARSE_GAP / 2 and G.KEEPOUT_SPACING_M <= 0.02 / 2  # keepout.RES / 2


def test_gaps_inside_what_the_gate_measures_and_under_the_ik():
    from roplay.motion import ik
    from roplay.sim import keepout

    assert G.REHEARSE_GAP <= G.LOOK and G.SELF_GAP <= G.SELF_LOOK
    assert G.SELF_GAP <= ik.SELF_GAP  # SIM-02: the planner keeps more than the gate asks
    assert G.KEEPOUT_SPACING_M <= keepout.RES / 2
    with pytest.raises(AssertionError):  # SIM-05: a gap the margins can't see is refused at build
        G.ClearanceGate(SimpleNamespace(m=None), gap=G.LOOK + 0.01)


def test_cadence_tightens_with_speed():
    """A fast arm is checked every couple of physics steps (each check <= CHECK_SPACING_M of possible motion), a
    still one every CHECK_EVERY steps as before; the report says the most a point may have moved between checks."""
    mujoco = pytest.importorskip("mujoco")
    from roplay.sim.g2_model import G2_SRC

    if not G2_SRC.exists():
        pytest.skip("third_party/genie_sim_robot_model not cloned")
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import BinMeas, TableMeas, TabletopMeas, to_scene

    meas = TabletopMeas(table=TableMeas(near_x=0.8, height=0.7), bin=BinMeas(x=0.7, y=-0.8, size=(0.25, 0.2, 0.15)))
    r = SimRobot(scene=to_scene(meas), sensor_noise=False)
    g = G.ClearanceGate(r)
    dof = int(r.m.jnt_dofadr[r.m.joint("idx61_arm_r_joint1").id])
    dt = float(r.m.opt.timestep)

    def run(vel, n=100):
        r.d.qvel[:] = 0.0
        r.d.qvel[dof] = vel
        c0 = g.n_checks
        for _ in range(n):
            g.on_step()
        return g.n_checks - c0

    assert run(0.0) == 100 // G.CHECK_EVERY
    fast = run(1.5)
    per_step = 1.5 * g.lever * dt
    assert fast >= 100 // math.ceil(G.CHECK_SPACING_M / per_step)  # a check at least every CHECK_SPACING_M of motion
    assert fast > 100 // G.CHECK_EVERY
    assert g.report()["max_move_between_checks_m"] <= G.CHECK_SPACING_M + per_step
    del mujoco
