"""Scenarios (roplay.scenario): the files load and every reference resolves."""

import pytest

from roplay.scenario import ScenarioProfile, adhoc, load_all, persona_of


def test_every_scenario_loads_and_resolves():
    sc = load_all()
    assert {"counter_live", "counter_change_of_mind", "counter_rush", "tidy_live", "chat_only"} <= set(sc)
    assert sc["counter_live"].live and not sc["counter_change_of_mind"].live
    assert sc["counter_change_of_mind"].script()[1] == ("pick:lift", "Actually, a soda instead!")
    assert sc["chat_only"].options.brain == "llm" and sc["counter_change_of_mind"].options.greet == "off"


def test_the_showcase_script_is_the_demo_script():
    from roplay.orchestrator.demo_script import CUSTOMER

    assert load_all()["counter_change_of_mind"].script() == CUSTOMER


@pytest.mark.parametrize("bad, why", [
    ({"role": "nope"}, "no role"),
    ({"persona": "nope"}, "no persona"),
    ({"venue": "nope"}, "no venue"),
    ({"scene": {"moon": {"soda_cup": 1}}}, "no station"),
    ({"scene": {"drinks": {"anvil": 1}}}, "unknown items"),
    ({"scene": {"drinks": {"soda_cup": 99}}}, "count"),
    ({"checks": {"served": [["pizza"]]}}, "not on the"),
    ({"persona_overrides": {"body": {"speed": 9}}}, "persona_overrides"),
    ({"customer": [{"at": "drop table", "say": "x"}]}, "trigger"),
])
def test_bad_references_are_refused(bad, why):
    base = {"scenario_id": "t", "display_name": "T", "role": "fast_food_counter", "persona": "rookie"}
    with pytest.raises(Exception, match=why):
        ScenarioProfile.model_validate({**base, **bad})


def test_persona_layers_edits_then_scenario_overrides():
    sc = ScenarioProfile(scenario_id="t", display_name="T", role="fast_food_counter", persona="hothead",
                         persona_overrides={"body": {"speed": 0.6}})
    p = persona_of(sc, edits={"body": {"speed": 0.9, "accel": 0.8}})
    assert p.body.speed == 0.6 and p.body.accel == 0.8 and p.persona_id == "hothead"
    assert persona_of(sc, persona="rookie").persona_id == "rookie"
    a = adhoc("tidy_up", "burnout")
    assert a.live and a.role == "tidy_up" and a.options.brain == "tools"
