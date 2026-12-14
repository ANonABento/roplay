"""Skill sets per persona and scenario (roplay/skillsets.py; console plan console_redesign_1213 f8 / M6b, user 12-13
Q45-Q50): the effective set over a persona x scenario matrix, the persona allowlist and its defaults, the edits in
$ROPLAY_DATA, and the social brain offered ONLY the effective set with a call outside it refused (and logged for the
console's event spine). No model, no robot, no twin: a scripted decider and the stub skills."""

import json
import logging

import pytest

from roplay import skillsets as S

GESTURES = ["bow", "gangnam", "gangnam_full", "look_around_head", "nod", "shake_head", "thinking", "wave", "rest"]
CATALOG = {"gesture": GESTURES, "tool": ["act", "go_to", "follow", "remember_place"], "place": ["kitchen", "door"]}
SOCIAL = ["tool:act", "tool:go_to", "tool:follow", "tool:remember_place", "place:*", "gesture:*"]


def test_ids_and_wildcards():
    assert S.norm("wave") == "gesture:wave" and S.norm("tool:go_to") == "tool:go_to"
    assert S.norm("robot:x") is None and S.norm("") is None and S.norm("tool:") is None
    assert S.norm_list(["wave", "wave", "gesture:wave", "bad:x", "place:*"]) == ["gesture:wave", "place:*"]
    assert S.allows(["gesture:*"], "gesture:gangnam") and not S.allows(["gesture:*"], "tool:act")


@pytest.mark.parametrize("scenario,persona,want_in,want_removed", [
    # social allows every gesture; the default persona narrows to the five calm ones (+ every tool and place)
    (SOCIAL, list(S.SAFE_DEFAULT), {"gesture:nod", "gesture:wave", "gesture:thinking", "gesture:bow", "gesture:rest",
                                    "tool:act", "tool:go_to", "tool:follow", "tool:remember_place", "place:kitchen", "place:door"},
     {"gesture:gangnam", "gesture:gangnam_full", "gesture:look_around_head", "gesture:shake_head"}),
    # a lively persona keeps gangnam; it can't add a tool the scenario lacks (cleanup: tools/places, no gesture)
    (SOCIAL, ["gesture:gangnam", "gesture:wave", "tool:act"], {"gesture:gangnam", "gesture:wave", "tool:act"}, None),
    (list(S.SCENARIO_DEFAULT), ["gesture:gangnam", "tool:*"], {"tool:act", "tool:go_to", "tool:follow", "tool:remember_place"},
     {"place:kitchen", "place:door"}),
    # chat only: nothing at all, whatever the persona asks
    ([], list(S.SAFE_DEFAULT), set(), set()),
])
def test_the_effective_set_is_the_intersection(scenario, persona, want_in, want_removed):
    e = S.effective(scenario, persona, CATALOG)
    assert set(e["in"]) == want_in
    if want_removed is not None:
        assert set(e["removed_by_persona"]) == want_removed
    assert set(e["in"]).isdisjoint(e["not_in_scenario"]) and all(S.allows(scenario, x) for x in e["in"])
    assert all(S.allows(persona, x) for x in e["in"])  # the persona only ever narrows (Q46)


def test_unavailable_now_is_shown_apart_with_why():
    e = S.effective(["gesture:moonwalk", "gesture:wave", "place:*"], ["gesture:*", "place:*"],
                    {"gesture": ["wave"], "tool": [], "place": None})
    assert e["in"] == ["gesture:wave"]
    assert e["unavailable"] == [{"id": "gesture:moonwalk", "why": "not in the robot's gesture registry"}]
    assert next(r for r in e["rows"] if r["id"] == "gesture:moonwalk")["state"] == "unavailable"


def test_defaults_edits_copies_and_the_diff(tmp_path):
    data = str(tmp_path)
    p = S.persona_side("mateo", data)
    assert p["source"] == "default" and p["allow"] == list(S.SAFE_DEFAULT)  # a persona with no set: the safe default
    s = S.scenario_side("social", data)
    assert s["source"] == "config" and "gesture:*" in s["allow"]
    assert S.scenario_side("default", data)["allow"] == []
    # an edit (the operator's, in $ROPLAY_DATA): a diff from the config, watched recorded, reset back
    S.edit(data, "persona", "mateo", add=["gangnam"], remove=["bow"], watched={"gangnam": True}, current=p["allow"])
    p2 = S.persona_side("mateo", data)
    assert p2["source"] == "edited" and "gesture:gangnam" in p2["allow"] and "gesture:bow" not in p2["allow"]
    assert p2["watched"] == {"gesture:gangnam": True}
    assert S.diff(p2["allow"], p2["config"]) == {"added": ["gesture:gangnam"], "removed": ["gesture:bow"]}
    S.edit(data, "persona", "mateo", add=["shake_head"], current=p2["allow"])  # added unwatched: no mark
    assert "gesture:shake_head" not in S.persona_side("mateo", data)["watched"]
    S.edit(data, "persona", "mateo", reset=True)
    assert S.persona_side("mateo", data)["source"] == "default"
    # a copied persona with no config starts from its base's set (Q49 c)
    S.edit(data, "persona", "mateo", add=["gangnam"], current=list(S.SAFE_DEFAULT))
    c = S.persona_side("my_copy", data, base="mateo")
    assert c["source"] == "base:mateo" and "gesture:gangnam" in c["allow"]  # the base's set now, its edit included
    with pytest.raises(ValueError):
        S.edit(data, "robot", "x")


def test_the_session_set_refuses_what_is_outside_it():
    ss = S.SessionSet(SOCIAL, list(S.SAFE_DEFAULT), "mateo", "social")
    assert ss.gestures(["wave", "gangnam", "nod"]) == ["wave", "nod"]
    assert ss.refuses("act", {"clip": "wave"}) is None
    r = ss.refuses("act", {"clip": "gangnam"})
    assert r == {"id": "gesture:gangnam", "side": "persona", "why": "gangnam is not in mateo's skill set"}
    narrow = S.SessionSet(["tool:act", "gesture:*", "place:kitchen"], ["tool:*", "gesture:*", "place:*"], "x", "social")
    assert narrow.refuses("go_to", {"place": "kitchen"})["id"] == "tool:go_to"  # the tool itself first
    assert S.SessionSet(["tool:*", "place:kitchen"], ["tool:*", "place:*"]).refuses("go_to", {"place": "door"})["side"] == "scenario"
    assert narrow.places(["kitchen", "door"]) == ["kitchen"] and narrow.places(None) is None
    assert S.SessionSet.from_dict(ss.as_dict()).as_dict() == ss.as_dict()


def test_for_session_reads_the_consoles_file_else_computes(tmp_path):
    f = tmp_path / "set.json"
    f.write_text(json.dumps(S.SessionSet(["gesture:wave", "tool:act"], ["gesture:*", "tool:*"], "mateo", "social").as_dict()))
    assert S.for_session("mateo", "social", str(tmp_path), str(f)).gestures(GESTURES) == ["wave"]
    computed = S.for_session("configs/personas/mateo.yaml", "social", str(tmp_path), str(tmp_path / "missing.json"))
    assert computed.persona == "mateo" and computed.gestures(GESTURES) == ["bow", "nod", "thinking", "wave", "rest"]


def test_the_social_brain_is_offered_only_the_set_and_a_call_outside_it_is_a_visible_refusal(caplog):
    from roplay.orchestrator.decider import Decision, ScriptedDecider
    from roplay.orchestrator.reflex import Ears
    from roplay.social.session_live import apply_skill_set, social_brain
    from roplay.social.speech_sight import load_session_config
    from roplay.social.speech_sight_bench import StubSkills

    cfg = load_session_config()
    b = social_brain("default", StubSkills(), ScriptedDecider(lambda m: Decision("ok")), Ears(), cfg)
    player = ["wave", "nod", "bow", "gangnam", "shake_head", "rest"]  # what the robot's player could play
    ss = S.SessionSet(SOCIAL, list(S.SAFE_DEFAULT), "default", "social")
    with caplog.at_level(logging.INFO, logger="roplay.voice"):
        out = apply_skill_set(b, ss, player)
    enum = b.tb.schemas(exclude=("say",))[0]["function"]["parameters"]["properties"]["clip"]["enum"]
    assert enum == ["wave", "nod", "bow", "rest"] and out["gestures"] == enum  # the brain sees only the set
    assert "gangnam" not in b.system and "wave" in b.system  # and the prompt says only those
    offered = [json.loads(r.getMessage().split("skillset ", 1)[1]) for r in caplog.records if "skillset {" in r.getMessage()]
    assert offered and offered[-1]["offered"]["gestures"] == enum
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="roplay.voice"):
        r = b.tb.call("act", {"clip": "gangnam"})  # the model asked anyway (an enum is a hint, not a wall)
    assert r.status == "refused" and "not in default's skill set" in r.say and "Choose: wave, nod, bow, rest" in r.say
    ev = json.loads(caplog.records[-1].getMessage().split("skillset ", 1)[1])
    assert ev["refused"] == "gesture:gangnam" and ev["side"] == "persona" and ev["tool"] == "act"
    # a scenario without `act` (chat only): no gesture offered, act not a tool
    b2 = social_brain("default", StubSkills(), ScriptedDecider(lambda m: Decision("ok")), Ears(), cfg)
    apply_skill_set(b2, S.SessionSet([], list(S.SAFE_DEFAULT)), player)
    assert b2.tb.schemas(exclude=("say",)) == [] and cfg["no_gestures_line"] in b2.system
    assert b2.tb.call("act", {"clip": "wave"}).status == "refused"
