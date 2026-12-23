"""Tool specs from the registry's manifests: the three real ones, choosing between skills, gestures, refusals."""

import copy

import pytest
import yaml

from roplay.embodiment.profile import load_profile
from roplay.orchestrator.next.receipts import decider_text, failure_key, failure_row, repeated
from roplay.orchestrator.next.skilltools import (OfferedManifest, Situation, can_layer, evidence, gate_verdict,
                                                 load_offered, lower_bound, offer, rank, skill_tool, skill_tools)
from roplay.orchestrator.tools import TOOLS, ToolSpec
from roplay.skills.registry import MANIFEST_DIR, SkillRegistry
from roplay.storage.schemas import Receipt

G2 = "agibot_g2_omnipicker"
BUILTIN = {t.name: t for t in TOOLS}
MANIFESTS = load_offered()
TOOLS_ = skill_tools(MANIFESTS)


def _raw(name: str) -> dict:
    return yaml.safe_load((MANIFEST_DIR / f"{name}.yaml").read_text())


def _variant(name: str, **changes) -> OfferedManifest:
    return OfferedManifest.model_validate({**copy.deepcopy(_raw("planner_pick")), "name": name, **changes})


def test_the_three_manifests_give_the_registrys_own_tool_specs():
    reg = SkillRegistry.load()
    assert [t.name for t in TOOLS_] == ["pick_rldx", "planner_pick", "planner_place"] == reg.names()
    specs = reg.tool_specs()
    for t in TOOLS_:
        assert isinstance(t.spec, ToolSpec) and t.spec == specs[t.name]  # the same shape, field for field
    by = {t.name: t for t in TOOLS_}
    pick = by["planner_pick"]
    assert (pick.action, pick.purpose, pick.safety_mode, pick.needs.hand, pick.gate) == ("pick", "action", "rehearse", "empty", "pass")
    assert "twin_rehearsal" in pick.guards and pick.real_ok == frozenset() and set(pick.verified) == {G2}
    assert evidence(pick, Situation(G2)) == (143, 180, "twin")  # 70/90 demo + 73/90 stationary tables, pooled
    assert evidence(pick, Situation(G2, category="can"))[:2] == (39, 47)
    assert (by["planner_place"].action, by["planner_place"].needs.hand) == ("discard", "holding")
    rldx = by["pick_rldx"]
    assert (rldx.action, rldx.safety_mode, rldx.gate) == (None, "monitor", "none")  # handwritten, nothing measured
    assert evidence(rldx, Situation(G2)) == (0, 0, "twin")


def test_a_gated_skill_is_offered_under_its_action_and_an_ungated_one_is_not():
    o = offer(TOOLS_, Situation(G2), builtin=BUILTIN)
    assert o.runs == {"pick": "planner_pick"}  # the hand is empty: nothing to discard
    assert o.specs["pick"] is BUILTIN["pick"]  # the decider's own pick tool, now run by the factory's skill
    assert o.hidden == {"pick_rldx": "no gate pass on record",
                        "planner_place": "needs something in the hand"}
    o = offer(TOOLS_, Situation(G2, holding="can_0"), builtin=BUILTIN)
    assert o.runs == {"discard": "planner_place"} and "empty hand" in o.hidden["planner_pick"]
    assert offer(TOOLS_, Situation("some_other_robot")).specs == {}  # not verified there: not offered
    # with the gate not required, the example policy is a tool under its own name, with its manifest's spec
    o = offer(TOOLS_, Situation(G2, require_gate=False))
    assert o.specs["pick_rldx"] == SkillRegistry.load().tool_specs()["pick_rldx"]
    # on the real robot a monitor skill needs a person's clearance whatever its gate says
    assert "real_ok" in offer(TOOLS_, Situation(G2, real=True, require_gate=False)).hidden["pick_rldx"]


def test_a_new_gated_skill_appears_as_a_tool_with_no_code_edit():
    wipe = _variant("wipe_table", action=None, summary="Wipe the table with the cloth in the hand.",
                    args=[{"name": "place", "kind": "place", "desc": "the table to wipe"}],
                    needs={"hand": "holding"})
    o = offer(TOOLS_ + [skill_tool(wipe)], Situation(G2, holding="cloth_0"), builtin=BUILTIN)
    assert o.runs["wipe_table"] == "wipe_table"
    assert o.specs["wipe_table"].desc == wipe.summary and [a.kind for a in o.specs["wipe_table"].args] == ["place"]


def test_several_skills_for_one_action_the_surest_measured_rate_runs_it():
    def rated(name, ok, n, **kw):
        m = _variant(name, **kw)
        ver = m.verified_embodiments[G2]
        ver.twin_eval = [ver.twin_eval[0].model_copy(update={"successes": ok, "n": n, "by_category": {}})]
        return skill_tool(m)

    lucky, steady, weak = rated("pick_lucky", 1, 1), rated("pick_steady", 85, 90), rated("pick_weak", 40, 90)
    s = Situation(G2)
    assert [t.name for t in rank([lucky, weak, steady], s)] == ["pick_steady", "pick_weak", "pick_lucky"]
    assert lower_bound(1, 1) < lower_bound(40, 90) < lower_bound(85, 90) and lower_bound(0, 0) == 0.0
    o = offer([lucky, weak, steady], s, builtin=BUILTIN)
    assert o.runs == {"pick": "pick_steady"} and o.also == {"pick": ["pick_weak", "pick_lucky"]}
    # needs decide before rates do: a skill made for cans only is no candidate for a cube
    cans = rated("pick_cans", 90, 90, needs={"hand": "empty", "items": ["can"], "scene": True})
    assert offer([cans, weak], Situation(G2, category="cube")).runs == {"pick": "pick_weak"}
    assert offer([cans, weak], Situation(G2, category="can")).runs == {"pick": "pick_cans"}
    # equal evidence: the rehearsed skill before the monitored one
    policy = _variant("pick_policy", kind="policy", safety={"mode": "monitor", "guards": ["speed_cap"]},
                      policy={"rate_hz": 30, "horizon": 16, "execute": 8})
    assert [t.name for t in rank([skill_tool(policy), skill_tool(_variant("pick_planned"))], s)] == ["pick_planned", "pick_policy"]


def test_a_gesture_is_marked_in_the_manifest_and_offered_as_a_clip_not_a_tool():
    wave = _variant("wave", purpose="gesture", action=None, args=[], summary="Wave with the right arm.",
                    commands={"joints": ["arm:right"], "end_effectors": [], "timeout_s": 10})
    nod = _variant("nod", purpose="gesture", action=None, args=[], summary="Nod.",
                   commands={"joints": ["idx11_head_joint1", "idx12_head_joint2"], "end_effectors": [], "timeout_s": 5})
    o = offer(TOOLS_ + skill_tools([wave, nod]), Situation(G2), builtin=BUILTIN)
    assert o.gestures == ["nod", "wave"] and "wave" not in o.specs and "nod" not in o.specs
    with pytest.raises(ValueError, match="a gesture implements no action"):
        _variant("wave2", purpose="gesture", args=[])
    with pytest.raises(ValueError, match="a gesture handles no item"):
        _variant("wave3", purpose="gesture", action=None)
    # layering by declared body parts: the nod may run during the pick's arms-and-torso motion, the wave may not
    arms = {k: a.joints for k, a in load_profile(G2).arms.items()}
    pick = next(t for t in TOOLS_ if t.name == "planner_pick")
    assert can_layer(skill_tool(nod), pick, arms) and not can_layer(skill_tool(wave), pick, arms)


def test_gate_verdict_comes_from_the_manifest_field_when_it_has_one():
    assert gate_verdict(_variant("pick_b", gate={"verdict": "fail", "job": "pick_b_1210"})) == "fail"
    assert offer([skill_tool(_variant("pick_b", gate={"verdict": "fail"}))], Situation(G2)).hidden == {"pick_b": "failed its gate"}


# --- a refusal's data reaches the decider, and leaves a row for the factory ---------------------------------------
REPORTS = ("cause.bound", "cause.by_m", "stand.step")
REFUSAL = Receipt(tool="planner_pick", args={"item": "can_0"}, status="failed", stage="plan", t_end=41.5,
                  say="Can't reach can_0. From 5 cm ahead of here the rehearsal passes.",
                  data={"cause": {"bound": "bin_reach", "by_m": 0.06, "arm": "left", "search": {"n": 40}},
                        "stand": {"step": {"dx": 0.05, "dy": 0.0, "dyaw": 0.0}, "toward": "bin"},
                        "skill": {"name": "planner_pick", "version": "9a2", "kind": "scripted", "job": "planner_pick_1209"}})


def test_a_refusals_declared_data_is_added_to_the_deciders_tool_message():
    assert decider_text(REFUSAL) == f"[failed] {REFUSAL.say}"  # nothing declared: today's message
    assert decider_text(REFUSAL, REPORTS) == (f"[failed] {REFUSAL.say}\n[why] cause.bound=bin_reach; cause.by_m=0.06; "
                                              f"stand.step=(dx=0.05, dy=0, dyaw=0)")
    done = Receipt(tool="planner_pick", status="done", say="Holding can_0.", data=REFUSAL.data)
    assert decider_text(done, REPORTS) == "[done] Holding can_0."  # only a run that did not finish
    none = REFUSAL.model_copy(update={"data": {"stand": {"step": None, "why": "no stance within 25 cm"}}})
    assert decider_text(none, REPORTS) == f"[failed] {none.say}"  # absent or None: nothing added


def test_repeated_failures_group_into_factory_candidates():
    row = failure_row(REFUSAL, embodiment_id=G2, label="can", reports=REPORTS)
    assert row["skill"] == "planner_pick" and row["job"] == "planner_pick_1209" and row["stage"] == "plan"
    assert row["why"]["cause.bound"] == "bin_reach" and row["item"] == "can" and row["t"] == 41.5
    assert failure_row(Receipt(tool="pick", status="done", say="ok")) is None
    assert failure_row(Receipt(tool="pick", status="stopped", say="held")) is None  # a person's stop is no failure
    slip = failure_row(Receipt(tool="pick", args={"item": "can_0"}, status="failed", stage="lift", say="Slipped."), label="can")
    rows = [row, row, slip, row]
    assert failure_key(row) == ("planner_pick", "plan", "can", "bin_reach")
    assert repeated(rows, at_least=3) == [(("planner_pick", "plan", "can", "bin_reach"), 3)]
    assert repeated(rows, at_least=4) == []
