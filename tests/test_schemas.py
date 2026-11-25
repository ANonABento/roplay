import json
from pathlib import Path
import yaml

from roplay.storage.schemas import MemoryState, PersonaProfile, SkillPackage

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_mock_soda_can_skill_validates():
    fixture_path = REPO_ROOT / "tests" / "fixtures" / "mock_soda_can_skill.json"
    data = json.loads(fixture_path.read_text())
    skill = SkillPackage.model_validate(data)
    assert skill.skill_id == "grasp_soda_can_mock_0001"
    g2 = skill.verified_embodiments["agibot_g2_omnipicker"]
    assert g2.domain_randomization_passed
    # The G2's stock end effector is a 1-DOF pinch gripper, not a dexterous hand.
    assert g2.hand_joint_targets_rad is None
    assert g2.gripper_width_m is not None


def test_personas_load_and_memory_decay_diverges():
    personas = {}
    for name in ("eager", "tired", "sassy"):
        p_path = REPO_ROOT / "configs" / "personas" / f"{name}.yaml"
        personas[name] = PersonaProfile.model_validate(yaml.safe_load(p_path.read_text()))

    mem = MemoryState()
    mem.record_object("burger_01", "burger_box", (0.4, 0.2, 0.05), now_ts=1000.0)

    # 20 seconds later: eager worker forgets where it stashed the burger, tired/sassy remember
    assert mem.recall_object("burger_01", now_ts=1020.0, persona=personas["eager"]) is None
    assert mem.recall_object("burger_01", now_ts=1020.0, persona=personas["tired"]) is not None
    assert mem.recall_object("burger_01", now_ts=1020.0, persona=personas["sassy"]) is not None
