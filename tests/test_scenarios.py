"""Scenarios (roplay.scenario): the four files load, every reference resolves, old names still map,
any persona goes with any scenario, and cleanup's brain is the old table_live's."""

import json
import logging
from pathlib import Path

import pytest

from roplay.scenario import ScenarioProfile, load_all, load_scenario, persona_of, resolve

FIXTURE = Path(__file__).parent / "fixtures" / "table_live_rookie_brain.json"


def test_the_scenarios_load_and_resolve():
    sc = load_all()
    assert set(sc) == {"default", "fast_food", "cleanup", "ping_pong", "social"}
    assert sc["default"].options.brain == "llm" and not sc["default"].job.menu
    assert set(sc["fast_food"].job.menu) == {"burger", "fries", "soda"} and sc["fast_food"].venue == "demo_booth_shelf"
    assert sc["cleanup"].job.deliver == "bin" and sc["cleanup"].options.arm == "twin"
    assert sc["ping_pong"].venue == "ping_pong_table"
    for s in sc.values():
        assert s.job.role_id == s.scenario_id and s.job.display_name == s.display_name
        assert "persona" not in s.model_dump()  # a scenario never names a persona


def test_scripted_customers_are_tests_inside_a_scenario():
    from roplay.orchestrator.demo_script import CUSTOMER

    ff = load_scenario("fast_food")
    assert [t.test_id for t in ff.tests] == ["change_of_mind", "rush", "shelf_drink"]
    assert ff.test("change_of_mind").script() == CUSTOMER  # the persona showcase's script
    assert ff.test("rush").checks.served[0] == ["fries", "fries", "soda"]
    with pytest.raises(KeyError):
        ff.test("nope")


def test_old_names_map_with_a_deprecation_line(caplog):
    with caplog.at_level(logging.WARNING, logger="roplay.scenario"):
        assert resolve("table_live") == "cleanup" and resolve("counter_rush") == "fast_food"
        assert resolve(None, "fast_food_counter") == "fast_food" and resolve("live", "table_clear") == "cleanup"
        assert resolve("chat_only") == "default" and resolve("ping_pong_live") == "ping_pong"
    assert "deprecated" in caplog.text
    assert resolve() == "fast_food" and resolve("cleanup", "fast_food_counter") == "cleanup"
    with pytest.raises(ValueError):
        resolve("nope")
    assert load_scenario("counter_live").scenario_id == "fast_food"


def test_parked_roles_still_load_for_the_benchmarks():
    from roplay.role import load_role

    assert load_role("laundry_washer").deliver == "washer"
    assert load_role("tidy_up").menu == {"burger": "burger box", "fries": "fry carton", "soda": "soda cup"}
    assert load_role("table_clear") == load_role("cleanup")  # an old role name: its scenario's job
    assert load_role().role_id == "fast_food"


@pytest.mark.parametrize("bad, why", [
    ({"venue": "nope"}, "no venue"),
    ({"scene": {"moon": {"soda_cup": 1}}}, "no station"),
    ({"scene": {"drinks": {"anvil": 1}}}, "unknown items"),
    ({"scene": {"drinks": {"soda_cup": 99}}}, "count"),
    ({"tests": [{"test_id": "t", "checks": {"served": [["pizza"]]}}]}, "not on the"),
    ({"tests": [{"test_id": "t", "persona": "nope"}]}, "no persona"),
    ({"tests": [{"test_id": "t", "customer": [{"at": "drop table", "say": "x"}]}]}, "trigger"),
    ({"persona_overrides": {"body": {"speed": 9}}}, "persona_overrides"),
])
def test_bad_references_are_refused(bad, why):
    base = {"scenario_id": "t", "display_name": "T", "job": {"system_prompt": "x", "menu": {"soda": "soda cup"}}}
    with pytest.raises(Exception, match=why):
        ScenarioProfile.model_validate({**base, **bad})


@pytest.mark.parametrize("persona", ["default", "rookie", "hothead", "burnout"])
@pytest.mark.parametrize("sid", ["default", "fast_food", "cleanup", "ping_pong", "social"])
def test_any_persona_with_any_scenario(sid, persona):
    from roplay.orchestrator.brain import system_prompt

    sc = load_scenario(sid)
    p = persona_of(sc, persona)
    assert p.persona_id == persona and sc.job.system_prompt.strip() in system_prompt(sc.job, p)


def test_persona_layers_edits_then_scenario_overrides():
    sc = ScenarioProfile(scenario_id="t", display_name="T", job={"system_prompt": "x"},
                         persona_overrides={"body": {"speed": 0.6}})
    p = persona_of(sc, "hothead", edits={"body": {"speed": 0.9, "accel": 0.8}})
    assert p.body.speed == 0.6 and p.body.accel == 0.8 and p.persona_id == "hothead"


def test_cleanup_with_the_rookie_is_the_old_table_live_brain():
    """Roles folded into scenarios (12-04): cleanup + rookie gives the voice brain exactly what
    table_live + rookie did -- the prompt, the tools, the boosted words (incl. 0e5e124's job words)
    and the greeting. The fixture was written from configs/roles/table_clear.yaml before the move
    (its greeting changed 12-08: the scenario's greeting now wins over the persona's)."""
    from roplay.orchestrator.bakeoff import BenchSkills
    from roplay.orchestrator.brain import system_prompt
    from roplay.orchestrator.reflex import Ears
    from roplay.orchestrator.table_job import STATION, TableToolBox, table_menu
    from roplay.orchestrator.world import WorldState
    from roplay.persona import load_persona
    from roplay.role import load_role
    from roplay.sim.tabletop import load
    from roplay.skills import load_library
    from roplay.voice.persona_live import greet_line
    from roplay.voice.vocab import Vocab

    p = load_persona("rookie")
    rl = load_role("cleanup").model_copy(update={"menu": table_menu(load("data/robot/a4/demo_table.yaml"))})
    sk = BenchSkills(Ears(), bin_at=rl.bin_at, who=rl.words.get("who"))
    tb = TableToolBox(WorldState([STATION], p, load_library()), sk, clips=p.body.clips.all(),
                      stock={lab: STATION for lab in rl.menu.values()}, job=rl, tray_at=STATION)
    got = {"system": system_prompt(rl, p), "tools": tb.schemas(), "words": Vocab.for_session(rl, "rookie").words(),
           "greet": greet_line(p, rl, always=True)}
    assert got == json.loads(FIXTURE.read_text())
