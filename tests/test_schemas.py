import json
from pathlib import Path

from roplay.persona import load_all
from roplay.storage.schemas import MEMORY_MISS, MemoryState, SkillPackage

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_mock_soda_can_skill_validates():
    data = json.loads((REPO_ROOT / "tests" / "fixtures" / "mock_soda_can_skill.json").read_text())
    skill = SkillPackage.model_validate(data)
    assert skill.schema_version == "1.1.0"
    assert skill.object_abstraction.physical_priors.estimated_mass_kg > 0
    g2 = skill.verified_embodiments["agibot_g2_omnipicker"]
    # The G2's stock end effector is a 1-DOF pinch gripper, not a dexterous hand.
    assert g2.hand_joint_targets_rad is None
    assert g2.gripper_width_m is not None


def test_memory_half_life_decay_diverges_per_persona():
    personas = load_all()
    mem = MemoryState()
    mem.record_object("burger_01", "burger_box", (0.4, 0.2, 0.05), now_ts=1000.0)
    # 20 s later the Slacker has forgotten where it stashed the burger; the others remember.
    assert mem.recall_object("burger_01", now_ts=1020.0, persona=personas["slacker"]) is MEMORY_MISS
    assert mem.recall_object("burger_01", now_ts=1020.0, persona=personas["rookie"]) is not None
    assert mem.recall_object("burger_01", now_ts=1020.0, persona=personas["hothead"]) is not None
    # exactly one half-life -> half the confidence
    e = mem.objects["burger_01"]
    assert abs(e.current_confidence(1012.0, 12.0) - 0.5) < 1e-9


def test_unknown_object_is_memory_miss():
    assert MemoryState().recall_object("nope", 0.0, load_all()["rookie"]) is MEMORY_MISS


def test_episodic_counters_and_escalation():
    hothead = load_all()["hothead"]
    mem = MemoryState()
    mem.start_order("order_1")
    assert not mem.is_escalated(hothead)
    mem.record_interruption()
    assert not mem.is_escalated(hothead)
    mem.record_interruption()
    assert mem.is_escalated(hothead)
    mem.record_object("burger_01", "burger_box", (0, 0, 0), now_ts=0.0)
    mem.record_discard("burger_01")
    assert mem.discarded_items == ["burger_01"] and "burger_01" not in mem.objects
    mem.start_order("order_2")
    assert mem.interruption_count == 0 and mem.discarded_items == []
