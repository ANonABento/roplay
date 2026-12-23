"""Track C: the twin's gripper contact settings and the logged-try replay tooling."""
import mujoco
import numpy as np
import pytest

from roplay.sim.calib.replay import Replay, score
from roplay.sim.g2_model import DEFAULT_GRIP, GripContact, load_model, use_grip_contact


def _pad_geoms(m):
    b = m.body("gripper_r_inner_link4").id
    return [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]]


def test_default_grip_leaves_the_model_alone():
    base = load_model().compile()
    with use_grip_contact(DEFAULT_GRIP):
        same = load_model().compile()
    assert base.ngeom == same.ngeom
    assert np.allclose(base.geom_friction, same.geom_friction)


def test_grip_contact_settings_reach_the_model():
    gc = GripContact(pad_mu=0.7, grip_torque_nm=4.0, grip_damping=5.0, pad_priority=1)
    with use_grip_contact(gc):
        m = load_model().compile()
    pads = _pad_geoms(m)
    assert pads and all(m.geom_friction[g][0] == pytest.approx(0.7) for g in pads)
    assert all(m.geom_priority[g] == 1 for g in pads)
    a = m.actuator("idx71_gripper_r_inner_joint1")
    assert a.forcerange[1] == pytest.approx(4.0)
    assert m.dof_damping[m.joint("idx71_gripper_r_inner_joint1").dofadr[0]] == pytest.approx(5.0)
    assert load_model().compile().geom_friction[_pad_geoms(m)[0]][0] == pytest.approx(DEFAULT_GRIP.pad_mu)  # back to default


def test_solver_settings_are_per_run():
    """GripContact can switch the no-slip pass / impratio / cone for one run; the built model keeps
    elliptic, impratio 10, noslip 10."""
    base = load_model().compile()
    assert (base.opt.noslip_iterations, base.opt.impratio, base.opt.cone) == (10, 10.0, mujoco.mjtCone.mjCONE_ELLIPTIC)
    with use_grip_contact(GripContact(noslip_iterations=0, impratio=1.0, cone="pyramidal")):
        m = load_model().compile()
    assert (m.opt.noslip_iterations, m.opt.impratio, m.opt.cone) == (0, 1.0, mujoco.mjtCone.mjCONE_PYRAMIDAL)


def _pad_gap_profile(m, width):
    """Gap between the pad faces 5 / 15 / 25 / 35 mm back from the tip with the fingers at `width`."""
    from roplay.embodiment.profile import load_profile

    P = load_profile("agibot_g2_omnipicker")
    spec = P.end_effectors[P.arms["right"].end_effector]
    d = mujoco.MjData(m)
    m.opt.gravity[:] = 0
    qa = m.jnt_qposadr[m.joint("idx71_gripper_r_inner_joint1").id]
    act = m.actuator("idx71_gripper_r_inner_joint1").id
    for _ in range(2000):  # the drive holds the same opening (else its torque limit sets how the linkage sits)
        d.ctrl[act] = spec.command_for_width(width)
        d.qpos[qa] = spec.command_for_width(width)
        d.qvel[:] = 0
        mujoco.mj_step(m, d)
    B = d.body("gripper_r_base_link")

    def pts(side):
        b = m.body(f"gripper_r_{side}_link4").id
        out = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == b and m.geom_contype[g]:
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                out.append(d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T)
        return (np.vstack(out) - B.xpos) @ B.xmat.reshape(3, 3)

    a, b = pts("inner"), pts("outer")
    zt = max(a[:, 2].max(), b[:, 2].max())
    gaps = []
    for dz in (0.005, 0.015, 0.025, 0.035):
        z = zt - dz
        tol = 0.003  # a hull has few vertices: widen the slice until both fingers have some
        while True:
            A, Bq = a[np.abs(a[:, 2] - z) < tol], b[np.abs(b[:, 2] - z) < tol]
            if len(A) and len(Bq):
                break
            tol += 0.001
        gaps.append(Bq[:, 1].min() - A[:, 1].max())
    return np.array(gaps)


def test_cad_pads_open_toward_the_tip():
    """The real fingers splay open toward the tips (7 deg at 75 mm, robot 2026-12-01); the vendor's
    hull pads trap the item in a pocket instead. The CAD pads must not have that pocket: from 15 mm
    back to 35 mm back the gap only narrows."""
    with use_grip_contact(GripContact(pad_mesh="cad")):
        m = load_model().compile()
    g = _pad_gap_profile(m, 0.075)
    assert g[1] >= g[2] - 0.001 and g[2] >= g[3] - 0.001, g
    hull = _pad_gap_profile(load_model().compile(), 0.075)
    assert hull[3] > hull[1] + 0.005  # the vendor hull's pocket, the bug this works around


def test_score_counts_false_successes():
    def r(real, twin):
        return Replay("t", "can", 0.1, real, [], twin, [], None, None, "")

    s = score([r(False, True), r(False, False), r(True, True), r(True, None)])
    assert s["closed"] == 3 and s["agree"] == pytest.approx(2 / 3) and s["false_ok"] == pytest.approx(1 / 3)


def test_logged_tries_load():
    from roplay.sim.calib.tries import LOG_DIR, load_tries

    if not (LOG_DIR / "a1").exists():
        pytest.skip("no robot logs copied (data/robot/thor_logs)")
    tries = load_tries()
    assert tries and all(t.held is not None for t in tries)
    assert {t.close for t in tries} <= {"snap", "ramp"}


def test_twin_bench_reproduces_the_robot_bench():
    """The robot bench of 2026-12-02 (cube and cans held loosely at marked depths): the fitted
    contact squeezes out / holds in the same cases, the fingers within ~6 mm where they stalled."""
    from roplay.sim.calib.bench import BENCH_FIT, run_cases

    rows = run_cases(BENCH_FIT)
    assert sum(r["agree"] for r in rows) >= len(rows) - 1, [(r["case"].label, r["twin"]["stall"]) for r in rows]
    errs = [abs(r["err"]) for r in rows if r["err"] is not None]
    assert errs and np.mean(errs) < 0.006


def test_twin_as_it_is_holds_what_the_robot_squeezed_out():
    """The bug this stream fixes: the twin's default contact holds cans the robot squeezes out."""
    from roplay.sim.calib.bench import CASES, run_cases

    rows = run_cases(DEFAULT_GRIP, [c for c in CASES if c.label in ("emptycan_c15", "emptycan_c25")])
    assert not any(r["agree"] for r in rows)


def test_stale_twin_model_is_rebuilt(tmp_path, monkeypatch):
    """The gitignored g2.xml carries the hash of the code/config it came from; a mismatch rebuilds."""
    from roplay.sim import g2_model

    built = []
    monkeypatch.setattr(g2_model, "build", lambda out_dir: built.append(out_dir) or (out_dir / "g2.xml"))
    (tmp_path / "g2.xml").write_text("<mujoco/>")
    (tmp_path / "g2.xml.source").write_text("old-code\n")
    g2_model.ensure_built(tmp_path)
    assert built == [tmp_path]
    (tmp_path / "g2.xml.source").write_text(g2_model.source_hash() + "\n")
    g2_model.ensure_built(tmp_path)
    assert built == [tmp_path]  # up to date: not rebuilt again


def test_twin_build_is_per_mujoco_version():
    """Venvs with different MuJoCo versions keep separate builds, so they never rebuild over each other."""
    import mujoco

    from roplay.sim import g2_model

    assert g2_model.OUT_DIR == g2_model.OUT_ROOT / f"mj{mujoco.__version__}"
    assert g2_model.OUT_DIR.parent == g2_model.OUT_ROOT
