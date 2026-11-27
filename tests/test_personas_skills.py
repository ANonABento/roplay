from roplay.embodiment import load_profile
from roplay.persona import load_all
from roplay.skills import load_library


def test_three_personas_differ_where_it_matters():
    p = load_all()
    assert set(p) == {"hothead", "rookie", "slacker"}
    strategies = {n: x.orchestrator.interruption_strategy for n, x in p.items()}
    assert len(set(strategies.values())) == 3
    assert p["hothead"].orchestrator.argues_back
    assert not p["rookie"].orchestrator.argues_back and p["rookie"].orchestrator.confirms_changes
    assert p["rookie"].orchestrator.double_checks
    assert p["slacker"].orchestrator.takes_shortcuts
    assert p["slacker"].execution.velocity_scale < p["rookie"].execution.velocity_scale


def test_persona_skills_exist():
    lib = load_library()
    for persona in load_all().values():
        assert persona.execution.preferred_place_skill in lib
        assert persona.execution.preferred_handover_skill in lib


def test_handwritten_skills_fit_the_g2_gripper():
    lib = load_library()
    grip = load_profile("agibot_g2_omnipicker").end_effectors["right_tool"]
    assert {"pick_soda_cup", "pick_burger_box", "quick_place", "firm_drop_on_tray",
            "drop_in_bin", "slide_tray_forward"} <= set(lib)
    for s in lib.values():
        v = s.verified_embodiments["agibot_g2_omnipicker"]
        assert v.source == "handwritten" and v.sim_success_rate is None  # no invented sim numbers
        assert 0.0 <= v.gripper_width_m <= grip.max_width_m
        assert abs(grip.command_for_width(v.gripper_width_m) - v.gripper_angle_rad) < 1e-3
