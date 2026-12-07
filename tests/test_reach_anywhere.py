"""Demo 1 on items anywhere on the table (docs/research/demo1_reach_anywhere.md): the fingers open only as wide as
keeps them clear where the hand rests (the rest on the way), and the per-rehearsal joint swing log."""

import json
from pathlib import Path

import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mink")
from roplay.sim.g2_model import G2_SRC  # noqa: E402

pytestmark = pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "data/robot/a1/cube_right_1641"


def _robot(bin_xy):
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import load, to_scene

    meas = load(TABLE / "scene.yaml")
    meas = meas.model_copy(update={"items": [], "obstacles": [], "views": [],
                                   "bin": meas.bin.model_copy(update={"x": bin_xy[0], "y": bin_xy[1]})})
    start = json.loads((TABLE / "start_joints.json").read_text())
    r = SimRobot(scene=to_scene(meas), start_joints=start, sensor_noise=False)
    return r, SimSkills(r, stationary=True, allow_torso=False, arms=["right"])


def _gap(sk, r, w):
    from roplay.motion.stance import set_gripper

    ik = sk.gp.iks["right"]
    ik.sync(r.d.qpos)
    q = ik.cfg.q.copy()
    set_gripper(ik.m, q, sk.P, sk.P.arms["right"].end_effector, w)
    ik.cfg.update(q)
    return ik.min_gap()


def test_the_fingers_open_only_as_far_as_keeps_them_clear_of_the_bin_beside_the_resting_hand():
    from roplay.motion.grab import REACH_GAP, open_here

    # the realistic bench's cube_right 0 bin: its near-left corner beside the right hand's start pose
    r, sk = _robot((0.967, -0.055))
    full = 0.1175
    assert _gap(sk, r, full) < REACH_GAP  # opened all the way where it rests: by the bin's wall
    w = open_here(sk.gp.iks, "right", r.d.qpos.copy(), sk.P, full, 0.0)
    assert w is not None and 0.0 < w < full
    assert _gap(sk, r, w) >= REACH_GAP - 1e-4  # ... this far keeps the gate's gap
    # the bin further right: the resting hand may open wider at once (the table edge below still limits it)
    r2, sk2 = _robot((1.0025, -0.30))
    w2 = open_here(sk2.gp.iks, "right", r2.d.qpos.copy(), sk2.P, full, 0.0)
    assert w2 is None or w2 > w
    # never narrower than the fingers already are
    assert open_here(sk.gp.iks, "right", r.d.qpos.copy(), sk.P, full, 0.11) == pytest.approx(0.11)


def test_joint_swing_reports_each_arms_shoulder_range_per_stage_and_the_torso():
    from roplay.embodiment import load_profile
    from roplay.runtime.g2.rehearsed import joint_swing

    P = load_profile("agibot_g2_omnipicker")
    tr = {"names": ["idx61_arm_r_joint1", "idx01_body_joint1"], "q": [[0, 0], [1.0, 0.1], [0.5, 0.2], [0.4, 0.2]],
          "t": [0, 1, 2, 3], "stages": [[0, "pick:reach:x"], [1.5, "discard:carry:x"]]}
    sw = joint_swing(tr, P)
    assert sw["idx61_arm_r_joint1"] == {"run": 1.0, "pick": 1.0, "discard": 0.1}
    assert sw["torso_max"] == 0.2
    assert joint_swing(None, P) == {}
