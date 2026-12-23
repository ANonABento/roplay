"""Grip realism: contact draws on the recorded close -> lift -> carry segment (roplay.sim.grip_draws),
and the real 12-05 grips replayed through it (roplay.sim.calib.grip_grid)."""
import mujoco
import numpy as np
import pytest

from roplay.sim.grip_draws import SQUEEZE_N_PER_NM, ContactDraw, Segment, apply_draw


def _bench_segment():
    from roplay.sim.calib.bench import CUBE, TwinBench

    b = TwinBench(CUBE, 0.0)
    P = b.spec_ee
    return Segment(b.m, b.d, np.zeros((1, b.m.nu)), {"lift": 0}, "item", "r", "idx71_gripper_r_inner_joint1", P)


def test_pessimistic_draws_are_opt_in(monkeypatch):
    """Off by default (they refused the 12-05 side50 / top grips that held on the robot);
    ROPLAY_GRIP_DRAWS=on (or `grip_draws: on` in configs/motion_timing.yaml) turns them on."""
    from roplay.motion import timing
    from roplay.sim.rehearse import grip_draws_on

    monkeypatch.delenv("ROPLAY_GRIP_DRAWS", raising=False)
    monkeypatch.setattr(timing, "_config", lambda: {})
    assert not grip_draws_on()
    monkeypatch.setattr(timing, "_config", lambda: {"grip_draws": True})
    assert grip_draws_on()
    monkeypatch.setenv("ROPLAY_GRIP_DRAWS", "off")
    assert not grip_draws_on()
    monkeypatch.setenv("ROPLAY_GRIP_DRAWS", "on")
    monkeypatch.setattr(timing, "_config", lambda: {})
    assert grip_draws_on()


def test_a_draw_sets_the_pad_item_contact_drive_and_mass():
    seg = _bench_segment()
    m = seg.model
    mass0 = float(m.body_mass[m.body("item").id])
    apply_draw(m, seg, ContactDraw(mu=0.45, squeeze_n=30.0, torsion=0.002, multiccd=False, mass_scale=1.5))
    pads = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith("gripper_r_") and
            m.body(m.geom_bodyid[g]).name.endswith("link4") and m.geom_contype[g]]
    assert pads and all(m.geom_friction[g][0] == pytest.approx(0.45) for g in pads)
    assert all(m.geom_friction[g][1] == pytest.approx(0.002) for g in pads)
    assert m.actuator("idx71_gripper_r_inner_joint1").forcerange[1] == pytest.approx(30.0 / SQUEEZE_N_PER_NM)
    assert m.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
    assert m.body_mass[m.body("item").id] == pytest.approx(1.5 * mass0)


@pytest.mark.slow
def test_real_side25_slip_and_side50_hold_under_the_default_contact():
    """Robot day 12-05: the same cube, side25 (36 mm off centre) slipped at the lift, side50 (27 mm)
    held. The twin with its old contact held both; with the default contact side25 must be lost and
    side50 held."""
    from roplay.sim.calib.grip_grid import REAL_GRIPS, nominal_segment
    from roplay.sim.grip_draws import run_draw
    from roplay.sim.rehearse import PESSIMISTIC_DRAWS, default_draw

    by = {t.name: t for t in REAL_GRIPS}
    old = ContactDraw(mu=1.5, squeeze_n=40.0, torsion=0.02)
    seg25, nom25 = nominal_segment(by["side25_1643"])
    assert nom25["grasp_rel_item"] == pytest.approx([-0.036, -0.0038, 0.0261], abs=0.002)  # the robot's grasp
    assert run_draw(seg25, old).held  # the bug: the old twin held it
    assert not run_draw(seg25, default_draw(seg25)).held
    seg50, _ = nominal_segment(by["side50_1713"])
    assert run_draw(seg50, default_draw(seg50)).held
    # the opt-in pessimistic draws (rehearse.grip_draws_on): since g2-runtime's shorter close (a7471f8,
    # hold 0.8 -> 0.4 s) side50 is lost under 'low mu (x0.94)'; the other three hold
    held = [run_draw(seg50, d).held for d in PESSIMISTIC_DRAWS]
    assert sum(held) >= len(PESSIMISTIC_DRAWS) - 1, held
