"""One skill and one spoken request on two robot models and two tool types."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from roplay.orchestrator.decider import Decision, ScriptedDecider
from roplay.sim.bench_arm_skills import BenchArmSkills
from roplay.sim.g2_model import G2_SRC
from roplay.sim.gate import ClearanceGate
from roplay.sim.robot import SimRobot
from roplay.sim.tabletop import BinMeas, ItemMeas, TableMeas, TabletopMeas, to_scene
from roplay.skills import load_library
from roplay.storage.schemas import Grasp, Keypoint
from roplay.voice.table_live import TableLive

ROOT = Path(__file__).resolve().parents[1]
OBJECT = "sample"
REQUEST = "Put the soda cup in the bin."


def _table(x=0.63):
    return TabletopMeas(table=TableMeas(near_x=0.46, height=0.76),
                        bin=BinMeas(x=0.85, y=0.32, size=(0.22, 0.24, 0.11), z=0.76),
                        items=[ItemMeas(name=OBJECT, kind="soda cup", shape="cylinder",
                                        dims=[0.033, 0.11], x=x, y=0.07, mass=0.06, friction=0.8)])


def _skills_library():
    library = load_library()
    original = library["pick_soda_cup"]
    library[original.skill_id] = original.model_copy(update={
        "keypoints": [*original.keypoints, Keypoint(name="closed_lid", pos_obj_frame=(0, 0, 0.145))],
        "grasps": [*original.grasps, Grasp(name="seal", kind="suction", contacts=["closed_lid"],
                                          approach_obj_frame=(0, 0, -1))],
    })
    return library


def _twin(profile, meas, library):
    if profile == "agibot_g2_omnipicker":
        if not G2_SRC.exists():
            pytest.skip("G2 vendor model sources are absent")
        from roplay.sim.skills import SimSkills

        joints = json.loads((ROOT / "data/robot/snap_1130/pose_tf.json").read_text())["joints"]
        robot = SimRobot(profile=profile, scene=to_scene(meas), start_joints=joints, sensor_noise=False)
        skills = SimSkills(robot, library=library, stationary=True, allow_torso=False, arms=["left"])
        gate = ClearanceGate(robot, item=OBJECT, stage=lambda: skills.activity,
                             held=lambda: skills.held.item if skills.held else None).attach()
        assert gate.ok, gate.report()
        gate.stop_early = True
        return robot, skills, gate
    robot = SimRobot(profile=profile, scene=to_scene(meas), sensor_noise=False)
    return robot, BenchArmSkills(robot, library), None


@pytest.mark.parametrize("profile", ["bench_arm_parallel", "bench_arm_suction",
                                      pytest.param("agibot_g2_omnipicker", marks=pytest.mark.slow)])
def test_same_skill_and_spoken_request_across_setups(profile, tmp_path, monkeypatch):
    from roplay.voice import table_live

    monkeypatch.setattr(table_live, "DATA", tmp_path)
    meas, library = _table(), _skills_library()
    robot, skills, gate = _twin(profile, meas, library)
    script = [Decision("", "order", {"items": "soda cup"}), Decision("", "fetch", {"item": "soda cup"}), Decision()]
    session = TableLive.from_backend(meas, "rookie", ScriptedDecider(script), robot=robot, skills=skills,
                                     scene_path="portable tabletop fixture")
    turn = session.brain.hear(REQUEST)
    fetched = [step.receipt for step in turn.steps if step.decision.tool == "fetch"]
    assert fetched and fetched[-1].ok, [r.say for r in fetched]
    assert skills.in_bin(OBJECT)
    gate = gate or skills._gate
    assert gate.ok, gate.report()
    pick = next(r for r in session.brain.tb.log if r.tool == "pick" and r.ok)
    assert pick.data["skill"] == "pick_soda_cup"
    if profile.startswith("bench"):
        assert pick.data["hold_evidence"]["lift_m"] > 0.06


def test_reference_arm_refuses_unreachable_target_without_commands():
    robot, skills, _ = _twin("bench_arm_parallel", _table(x=1.05), _skills_library())
    _, (obj,) = skills.look("table")
    assert skills.pick(obj).status == "refused"
    assert not robot.entries("move_joints")


def test_interrupted_bench_pick_holds_and_invalidates_the_carry():
    robot, skills, _ = _twin("bench_arm_parallel", _table(), _skills_library())
    robot.reflex = lambda _: "customer correction" if skills.activity.startswith("pick:lift") else None
    _, (obj,) = skills.look("table")
    receipt = skills.pick(obj)
    assert receipt.status == "stopped" and receipt.say == "customer correction"
    assert robot.entries("hold")
    assert skills.discard(obj).status == "refused"
    assert skills.pick(obj).status == "refused"


def test_reference_arm_refuses_carry_after_the_gate_is_detached():
    robot, skills, _ = _twin("bench_arm_parallel", _table(), _skills_library())
    _, (obj,) = skills.look("table")
    assert skills.pick(obj).ok
    skills._gate.detach()
    before = len(robot.entries("move_joints"))
    assert skills.discard(obj).status == "refused"
    assert len(robot.entries("move_joints")) == before


def test_collision_roles_drive_the_gate_independently_of_link_names():
    robot, _, _ = _twin("bench_arm_parallel", _table(), _skills_library())
    gate = ClearanceGate(robot, item=OBJECT, stage=lambda: f"pick:grasp:{OBJECT}")
    pad = robot.m.geom("driven_face").id
    item = next(g for g in range(robot.m.ngeom) if robot.m.geom_bodyid[g] == robot.m.body(OBJECT).id)
    table = robot.m.geom("table_work_geom").id
    gate._classify(np.array([[pad, item]]), np.array([-0.001]))
    assert gate.ok
    gate._classify(np.array([[pad, table]]), np.array([0.010]))
    assert not gate.ok
    assert "driven_pad" in gate.why()


def test_missing_robot_link_metadata_fails_closed():
    robot, _, _ = _twin("bench_arm_parallel", _table(), _skills_library())
    geometry = robot.collision_geometry
    roles = {k: v for k, v in geometry.roles.items() if k != "lower_beam"}
    broken = replace(geometry, roles=roles, keepout_bodies=geometry.keepout_bodies - {"lower_beam"})
    with pytest.raises(ValueError, match="robot collision bodies missing roles:.*lower_beam"):
        broken.validate(robot.m, robot.profile.base_frame)


def test_unknown_robot_cannot_silently_select_the_g2_twin():
    from roplay.embodiment import load_profile
    from roplay.sim.embodiment import provider

    profile = load_profile("bench_arm_parallel").model_copy(update={"robot_model": "unregistered"})
    with pytest.raises(ValueError, match="no twin model provider"):
        provider(profile)


def test_table_session_selects_setup_at_startup(tmp_path, monkeypatch):
    import yaml

    from roplay.sim import g2_model

    def unexpected_g2_model(*args):
        pytest.fail("the alternate setup must not load G2 assets")

    monkeypatch.setattr(g2_model, "load_twin", unexpected_g2_model)

    scene = tmp_path / "table.yaml"
    scene.write_text(yaml.safe_dump(_table().model_dump()))
    session = TableLive.open(str(scene), "rookie", ScriptedDecider([]), profile="bench_arm_parallel")
    assert session.robot.profile.embodiment_id == "bench_arm_parallel"
    assert isinstance(session.skills, BenchArmSkills)
    with pytest.raises(ValueError, match="only a simulated tabletop"):
        TableLive.open(str(scene), "rookie", ScriptedDecider([]), profile="bench_arm_parallel", arm="real")



def test_g2_table_session_refuses_unwired_calibration(tmp_path):
    import yaml

    config = yaml.safe_load((ROOT / "configs/robots/agibot_g2_omnipicker.yaml").read_text())
    config["control"]["max_joint_vel_rad_s"] *= 0.5
    profile = tmp_path / "custom_g2.yaml"
    profile.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="G2 tabletop requires the stock"):
        TableLive.open("not-loaded.yaml", "rookie", ScriptedDecider([]), profile=profile, arm="real")
