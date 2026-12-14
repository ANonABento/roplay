"""The factory's planner route (roplay/factory/planner): the planner registered as the skill, nothing trained.

Fast, no twin: the command tape (record on one fake robot, play through the registry's guard on another), the tasks
and the manifest, the skill through `SkillRegistry.run` with a faked rehearsal, the gate's outcomes and verdict, the
whole route as a job with faked cases, and the job remembering which stages it ran with (the CLI's status / list).
The twin run is tests/test_factory_planner_twin.py."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from roplay.embodiment import load_profile
from roplay.factory import PIPELINES, Runner, TaskSpec, create_job
from roplay.factory.planner import gate as pgate
from roplay.factory.planner.skill import PLAN_STAGE, PLANS, Plan, PlannerSkill, planner_manifest
from roplay.factory.planner.stages import MANIFEST, read_manifest
from roplay.factory.planner.tape import (END_EFFECTOR, END_SERVO, SERVO, CommandTape, TapeEvent, cut, last_run_start,
                                         play, pose_before)
from roplay.factory.planner.tasks import TASKS
from roplay.factory.runner import last_impls
from roplay.robot import FakeRobot
from roplay.skills.manifest import ManifestError, parse_manifest
from roplay.skills.registry import GuardedRobot, SkillRegistry
from roplay.storage.schemas import PerceivedObject

REPO = Path(__file__).resolve().parents[1]
P = load_profile("agibot_g2_omnipicker")
ARM = P.arms["right"].joints
EE = P.arms["right"].end_effector
DT = 1.0 / P.control.joint_servo_rate_hz
STEP = 0.2 * DT  # rad a tick: 0.2 rad/s, under the 0.3 cap


def fake():
    return FakeRobot(P, start={ARM[3]: -0.5})


class Skills:
    activity = ""


def item():
    return PerceivedObject(object_id="can_0", label="can", station="table", pose=(0.5, 0.0, 0.8, 0.0),
                           extents=(0.07, 0.07, 0.1), shape="cylinder")


class Scene:
    """What the skill needs of a scene before it plans: the items' names."""
    items = [type("Item", (), {"name": "can_0"})()]


def record_run(robot=None):
    """A stand-in for a rehearsed run on a fake robot, with a CommandTape attached: a pick (open, reach, close, a
    blocking lift) and a drop (carry, open, home), the activities named as SimSkills names them."""
    r, sk, tape = robot or fake(), Skills(), CommandTape()
    tape.attach(r, sk)
    spec = P.end_effectors[EE]
    q = r.commanded_positions(ARM)

    def stream(n, sign):
        for _ in range(n):
            q[0] += sign * STEP
            r.servo(ARM, q)
        r.end_servo()

    sk.activity = "pick:reach:can_0"
    r.command_end_effector(EE, [spec.open_command])
    stream(20, +1)
    sk.activity = "pick:close:can_0"
    r.command_end_effector(EE, [spec.closed_command])
    r.wait(0.4)
    sk.activity = "pick:lift:can_0"
    q[1] += 0.03
    r.move_joints(ARM[1:2], [q[1]], 0.3)  # a blocking move: the guard would refuse it in a skill
    sk.activity = "discard:carry:can_0"
    stream(30, -1)
    sk.activity = "discard:release:can_0"
    r.command_end_effector(EE, [spec.open_command])
    sk.activity = ""
    stream(10, +1)  # the way home: no activity
    tape.detach()
    return tape, r


# --- the tape -----------------------------------------------------------------------------------------------
def test_tape_records_commands_and_a_blocking_move_as_ticks():
    tape, r = record_run()
    ev = tape.events
    kinds = [e.kind for e in ev]
    assert kinds.count(END_EFFECTOR) == 3 and kinds.count(SERVO) == 20 + 10 + 30 + 10
    lift = [e for e in ev if e.step == "lift" and e.kind == SERVO]
    assert len(lift) == 10 and all(e.names == (ARM[1],) for e in lift)  # 0.03 rad at 0.3 rad/s = 10 ticks
    assert lift[-1].values[0] == pytest.approx(r.commanded_positions(ARM[1:2])[0])
    assert max(abs(b.values[0] - a.values[0]) for a, b in zip(lift, lift[1:])) <= 0.3 * DT + 1e-9
    assert ev[ev.index(lift[-1]) + 1].kind == END_SERVO  # the move's stream ends: a wait after it trips no watchdog
    assert "servo" not in r.__dict__ and "move_joints" not in r.__dict__  # detached: the robot's own methods again
    assert [e.tool for e in ev if e.tool][0] == "pick" and ev[-1].tool == ""


def test_tape_parts_by_tool_and_where_a_part_starts():
    tape, _ = record_run()
    ev = tape.events
    a = last_run_start(ev, "discard")
    assert ev[a].stage == "discard:carry:can_0" and ev[a - 1].tool == "pick"
    assert cut(ev, None, "discard") == (0, a) and cut(ev, "discard", None) == (a, len(ev)) and cut(ev) == (0, len(ev))
    assert ev[-1].kind == END_SERVO and ev[-2].kind == SERVO  # the way home (no activity) stays with the drop
    with pytest.raises(LookupError, match="never ran 'place'"):
        cut(ev, "place", None)
    want = pose_before(ev, a)
    assert set(want) == set(ARM) and want[ARM[1]] == pytest.approx(ev[a - 2].values[0])
    # a tool run twice (a slip, the pick again): the last run is the one that counts
    twice = [TapeEvent(0.0, SERVO, "pick:reach:x"), TapeEvent(0.1, SERVO, "place:lower:x"),
             TapeEvent(0.2, SERVO, ""), TapeEvent(0.3, SERVO, "pick:reach:x"), TapeEvent(0.4, SERVO, "discard:carry:x")]
    assert last_run_start(twice, "pick") == 3 and last_run_start(twice, "discard") == 4


def test_play_gives_the_same_commands_through_the_guard():
    tape, src = record_run()
    dst = fake()
    said = []
    ticks = play(tape.events, GuardedRobot(dst, planner_manifest("planner_x", "pick_place")), said.append)
    assert ticks == 70 and not dst.health()
    assert dst.commanded_positions(ARM) == pytest.approx(src.commanded_positions(ARM), abs=1e-9)
    assert dst.ee_cmd[EE] == src.ee_cmd[EE]
    assert said == ["reach", "close", "lift", "carry", "release", ""]
    assert dst.now() == pytest.approx(src.now(), abs=3 * DT)  # the waits are the tape's (the fake's first tick is free)
    assert not dst.entries("move_joints")  # the blocking move went out as servo ticks


# --- tasks and the manifest ---------------------------------------------------------------------------------
@pytest.mark.parametrize("task", sorted(TASKS))
def test_manifest_is_a_scripted_rehearse_skill_whose_entry_is_the_planner(task):
    m = planner_manifest(f"planner_{task}", task, job="job_1", arms=["right"])
    assert m.kind == "scripted" and m.policy is None and m.safety.mode == "rehearse" and m.needs.scene is True
    assert m.entry == "roplay.factory.planner.skill:PlannerSkill" and m.weights is None
    assert m.needs.hand == TASKS[task].hand and m.params["task"] == task
    assert m.provenance.job == "job_1" and "nothing was trained" in m.provenance.note
    v = m.verified_embodiments[P.embodiment_id]
    assert v.real_ok is False and v.real == [] and v.twin_eval == []  # nothing measured until the gate
    assert m.commands.end_effectors == [EE] and set(P.groups["body"]) <= set(m.commands.joints)
    SkillRegistry().register(m)  # the registry takes it (the guards exist for rehearse mode)
    assert isinstance(SkillRegistry.make(m), PlannerSkill)


def test_manifest_and_params_stay_strict():
    with pytest.raises(KeyError, match="no planner task 'fold'"):
        planner_manifest("planner_fold", "fold")
    with pytest.raises(ValueError, match="arms"):
        planner_manifest("planner_pick", "pick", arms=["third"])
    bad = planner_manifest("planner_pick", "pick").model_dump(mode="json")
    bad["params"]["speed"] = 2.0
    with pytest.raises(ValueError, match="speed"):
        PlannerSkill(parse_manifest(bad))
    bad["needs"]["scenery"] = True
    with pytest.raises(ManifestError, match="needs.scenery"):
        parse_manifest(bad)
    with pytest.raises(ManifestError, match="toolbox's own tools"):
        SkillRegistry().register(planner_manifest("pick", "pick"))


# --- the skill through the registry -------------------------------------------------------------------------
@pytest.fixture
def planned(monkeypatch):
    """PlannerSkill.plan faked: the stand-in run's tape, as a rehearsal that passed (or not: planned["ok"])."""
    PLANS._plans.clear()
    state = {"ok": True, "calls": 0}

    def plan(self, ctx, item_id):
        state["calls"] += 1
        tape, _ = record_run()
        names = list(ctx.robot.profile.joints)
        return Plan(item_id, list(tape.events), dict(zip(names, ctx.robot.commanded_positions(names))),
                    {"ok": state["ok"], "why": "done" if state["ok"] else "no reachable grip",
                     "label": "ok" if state["ok"] else "plan: no reachable grip", "grip": "r:side10", "tries": []})

    monkeypatch.setattr(PlannerSkill, "plan", plan)
    yield state
    PLANS._plans.clear()


def registry(*tasks):
    reg = SkillRegistry()
    for t in tasks:
        reg.register(planner_manifest(f"planner_{t}", t, arms=["right"]))
    return reg


def test_the_registry_refuses_a_planner_skill_without_a_scene(planned):
    reg, r = registry("pick"), fake()
    rc = reg.run("planner_pick", r, {"item": item()}, {"item": "can_0"})
    assert rc.status == "refused" and "was given none: look first" in rc.say and planned["calls"] == 0
    assert not r.entries("servo")


def test_pick_then_place_play_one_rehearsed_plan(planned):
    reg, r = registry("pick", "place"), fake()
    obj, args = {"item": item()}, {"item": "can_0"}
    rc = reg.run("planner_pick", r, obj, args, scene=Scene())
    assert rc.ok and rc.data["holding"] == "can_0" and rc.data["arm"] == "right" and rc.data["task"] == "pick"
    assert rc.data["monitor"]["ticks"] == 30 and rc.data["monitor"]["refused"] is None  # reach + lift, guarded
    assert rc.data["skill"]["kind"] == "scripted" and rc.data["skill"]["safety_mode"] == "rehearse"
    assert "can_0" in PLANS and planned["calls"] == 1
    # the hand must hold the item for place (the registry's own check), then place plays the rest of that plan
    assert reg.run("planner_place", r, obj, args, scene=Scene()).status == "refused"
    rc = reg.run("planner_place", r, obj, args, scene=Scene(), holding="can_0")
    assert rc.ok and rc.data["holding"] is None and rc.data["monitor"]["ticks"] == 40 and planned["calls"] == 1
    assert "can_0" not in PLANS  # played to its end: never twice
    again = reg.run("planner_place", r, obj, args, scene=Scene(), holding="can_0")
    assert again.status == "failed" and again.stage == PLAN_STAGE and "no rehearsed plan" in again.say
    assert again.data["monitor"]["ticks"] == 0


def test_pick_place_plays_the_whole_plan_and_keeps_nothing(planned):
    reg, r = registry("pick_place"), fake()
    rc = reg.run("planner_pick_place", r, {"item": item()}, {"item": "can_0"}, scene=Scene())
    assert rc.ok and rc.data["monitor"]["ticks"] == 70 and rc.data["holding"] is None and "can_0" not in PLANS


def test_a_failed_rehearsal_or_an_unknown_item_moves_nothing(planned):
    reg, r = registry("pick"), fake()
    planned["ok"] = False
    rc = reg.run("planner_pick", r, {"item": item()}, {"item": "can_0"}, scene=Scene())
    assert rc.status == "failed" and rc.stage == PLAN_STAGE and "no reachable grip" in rc.say and "Nothing moved" in rc.say
    assert rc.data["monitor"]["ticks"] == 0 and rc.data["rehearsal"]["label"] == "plan: no reachable grip"
    assert not r.entries("servo") and "can_0" not in PLANS
    other = item().model_copy(update={"object_id": "mug_9"})
    rc = reg.run("planner_pick", r, {"item": other}, {"item": "mug_9"}, scene=Scene())
    assert rc.status == "failed" and "not in the scene" in rc.say and planned["calls"] == 1


def test_the_skill_itself_refuses_a_real_robot_until_real_ok(planned):
    """The registry lets a rehearse-mode skill onto the real robot with the caller's rehearsal record; this skill's
    open-loop replay is verified in the twin only, so it says no by itself: nothing is planned, nothing moves."""
    reg, r = registry("pick"), fake()
    rc = reg.run("planner_pick", r, {"item": item()}, {"item": "can_0"}, scene=Scene(), real=True, rehearsal={"ok": True})
    assert rc.status == "failed" and rc.stage == PLAN_STAGE and "not cleared for the real robot" in rc.say
    assert rc.data["monitor"]["ticks"] == 0 and planned["calls"] == 0 and not r.entries("servo")


def test_place_is_refused_when_the_arm_is_not_where_the_plan_left_it(planned):
    reg, r = registry("pick", "place"), fake()
    obj, args = {"item": item()}, {"item": "can_0"}
    assert reg.run("planner_pick", r, obj, args, scene=Scene()).ok
    r.move_joints(ARM[:1], [r.commanded_positions(ARM[:1])[0] + 0.1], 0.3)  # something moved the arm since
    rc = reg.run("planner_place", r, obj, args, scene=Scene(), holding="can_0")
    assert rc.status == "failed" and rc.stage == PLAN_STAGE and "not where the rehearsed plan starts" in rc.say
    assert rc.data["monitor"]["ticks"] == 0 and "can_0" in PLANS  # the plan is kept: nothing of it was played


# --- the gate's numbers -------------------------------------------------------------------------------------
def row(kind="can", ok=False, ticks=0, why="plan: no reachable grip", stop=None, setup=None, played=None):
    res = {"seed": 1, "item": f"{kind}_0", "kind": kind, "ok": ok, "label": why, "safety_refusal": stop,
           "monitor": {"ticks": ticks}, "receipt": {"status": "done" if ok else "failed", "say": why}, "setup": setup}
    out = pgate.outcome(res)
    return {**res, "tables": "demo", "outcome": out, "played_s": played,
            "why_not": None if ok else pgate.why_not(res, {"data": {"rehearsal": {"label": why}}})}


def rows(ok=0, refused=0, failed=0, stopped=0, not_set_up=0):
    return ([row(ok=True, ticks=900, played=12.0 + i) for i in range(ok)] + [row("cube") for _ in range(refused)]
            + [row(ticks=400, why="not in the bin") for _ in range(failed)]
            + [row(ticks=50, stop="monitor: asked for more than 0.3 rad/s") for _ in range(stopped)]
            + [row(setup={"ok": False, "label": "pick: plan: too wide"}, why="not set up: pick: plan: too wide")
               for _ in range(not_set_up)])


def test_outcomes_and_counts():
    s = pgate.summarise(rows(ok=12, refused=6, failed=1, stopped=1, not_set_up=3))
    assert (s["cases"], s["n"], s["ok"], s["refusals"], s["failures"], s["stops"], s["not_set_up"]) == (23, 20, 12, 6, 1, 1, 3)
    assert s["rate"] == 0.6 and s["acted"] == 14 and s["acted_rate"] == pytest.approx(0.857)
    assert s["by_kind"]["cube"] == {**s["by_kind"]["cube"], "n": 6, "ok": 0, "refusals": 6}
    assert s["by_kind"]["can"]["ok"] == 12 and s["mean_run_s"] == 17.5 and s["max_run_s"] == 23.0
    assert list(s["reasons"].items())[0] == ("refusal: plan: no reachable grip", 6)
    assert s["reasons"]["not set up: pick: plan: too wide"] == 3
    none = pgate.summarise(rows(not_set_up=4))
    assert none["n"] == 0 and "no counted case (4 of 4 could not be set up)" in pgate.verdict({"random": none}, [])[1]


def test_verdict_is_absolute_per_required_kind_of_table():
    good, weak = pgate.summarise(rows(ok=14, refused=6)), pgate.summarise(rows(ok=2, refused=18))
    v, why = pgate.verdict({"demo": good, "random": weak}, ["demo"])
    assert v == "pass" and "demo tables: 14/20 succeeded (70 %" in why and "random tables: 2/20" in why
    assert "On random tables the success rate is reported, not required" in why and "by item kind: can 14/14, cube 0/6" in why
    v, why = pgate.verdict({"demo": good, "random": weak}, ["demo", "random"])
    assert v == "fail" and "random tables: 2/20 succeeded (10 %), under the 50 % needed" in why
    assert "refusal: plan: no reachable grip x18" in why  # a failure names its reason
    v, why = pgate.verdict({"demo": pgate.summarise(rows(ok=15, refused=2, failed=3))}, ["demo"])
    assert v == "fail" and "of the 18 runs that moved, 15 succeeded (83 %), under the 90 % needed" in why
    assert "failure: not in the bin x3" in why
    v, why = pgate.verdict({"demo": pgate.summarise(rows(ok=19, stopped=1))}, ["demo"])
    assert v == "fail" and "1 safety stops (allowed 0)" in why and "0.3 rad/s" in why
    v, why = pgate.verdict({"demo": pgate.summarise(rows(ok=12, not_set_up=10))}, ["demo"])
    assert v == "fail" and "only 12 counted cases, 20 needed (10 were not set up" in why
    assert pgate.verdict({"demo": good}, ["random"])[0] == "fail" and pgate.verdict({"demo": good}, [])[0] == "fail"
    # a kind that is not required still has to be safe: a run that moved and failed, or a stop, fails the gate there
    v, why = pgate.verdict({"demo": good, "stationary": pgate.summarise(rows(ok=6, refused=10, failed=4))}, ["demo"])
    assert v == "fail" and "stationary tables: of the 10 runs that moved, 6 succeeded (60 %), under the 90 %" in why
    v, why = pgate.verdict({"demo": good, "stationary": pgate.summarise(rows(ok=19, stopped=1))}, ["demo"])
    assert v == "fail" and "stationary tables: 1 safety stops" in why
    v, why = pgate.verdict({"demo": good, "stationary": pgate.summarise(rows(ok=5, refused=3))}, ["demo"])
    assert v == "fail" and "stationary tables: only 8 counted cases, 20 needed" in why
    # ... and a kind with nothing to count (no table of it holds the task's item) is named and decides nothing
    v, why = pgate.verdict({"stationary": good, "demo": pgate.summarise([])}, ["stationary"])
    assert v == "pass" and "demo tables: no case (no table of this kind holds an item of the task)" in why
    assert pgate.verdict({"demo": pgate.summarise([])}, ["demo"])[0] == "fail"
    rates = pgate.twin_rates({"stationary": good, "demo": pgate.summarise([])}, {"stationary": "1-9", "demo": "none"},
                             "v", "s", "w")
    assert [r["scope"].split(";")[1].strip() for r in rates] == ["stationary tables, held-out seeds 1-9"]


def test_a_required_kind_that_can_never_hold_the_jobs_items_does_not_decide_and_is_named():
    """Demo tables draw the twin's own kinds: a job on a measured body has no case there, whatever the seeds. That
    is read from the table data (never from "no case came out"), and the verdict says it."""
    from roplay.factory import tables as T

    assert T.required_tables() == ["demo", "stationary"] and not T.TABLE_KINDS["random"].required
    assert T.shown_kinds("demo", ["can", "white toy"]) == ["can"]
    assert T.shown_kinds("stationary", ["can", "white toy"]) == ["can", "white toy"]
    assert pgate.never_shown(["demo", "stationary"], ["can", "white toy"]) == {"demo": ["white toy"]}
    good, weak, none = pgate.summarise(rows(ok=14, refused=6)), pgate.summarise(rows(ok=2, refused=18)), pgate.summarise([])
    both = ["demo", "stationary"]
    # every item of the job is one demo tables never show: demo drops out by name, stationary decides
    kw = {"item_kinds": ["white toy"], "not_shown": {"demo": ["white toy"]}}
    assert pgate.deciding(both, **kw)[0] == ["stationary"]
    v, why = pgate.verdict({"demo": none, "stationary": good}, both, **kw)
    assert v == "pass" and "on stationary tables also 50 % success" in why
    assert "demo tables are required but draw their own items and can never show white toy" in why
    assert "so they do not decide" in why
    v, why = pgate.verdict({"demo": none, "stationary": weak}, both, **kw)
    assert v == "fail" and "stationary tables: 2/20 succeeded (10 %), under" in why and "do not decide" in why
    # some of the job's items can be on a demo table: it stays required, on those, and says which it leaves out
    kw = {"item_kinds": ["can", "white toy"], "not_shown": {"demo": ["white toy"]}}
    assert pgate.deciding(both, **kw)[0] == both
    v, why = pgate.verdict({"demo": weak, "stationary": good}, both, **kw)
    assert v == "fail" and "demo tables: 2/20 succeeded" in why
    assert "demo tables draw their own items and can never show white toy: the bar there is on can only" in why
    # a required kind that COULD show the items and has no case still fails: "no case" alone excuses nothing
    v, why = pgate.verdict({"demo": none, "stationary": good}, both, item_kinds=["can"], not_shown={})
    assert v == "fail" and "demo tables: no counted case, 20 needed" in why
    # ... and when no required kind can hold anything of the job, nothing decides
    v, why = pgate.verdict({"demo": none}, ["demo"], item_kinds=["white toy"], not_shown={"demo": ["white toy"]})
    assert v == "fail" and "no required kind of table can hold an item of this job" in why


def test_stored_cases_are_reused_by_key(tmp_path, monkeypatch):
    """A re-run of the gate runs only the cases whose inputs changed; the others come from cases.jsonl."""
    ran = []

    def run_cases(m, jobs, kinds, settle_s=0.3, workers=1, progress=print, recipe=None, after_step=True):
        ran.append(list(jobs))
        return [{**row(ok=True, ticks=900, played=12.0), "tables": tb, "seed": c[0], "item": c[1]} for tb, c in jobs]

    monkeypatch.setattr(pgate, "run_cases", run_cases)
    m = planner_manifest("planner_pick", "pick")
    cases = {"demo": [(i, "can_0") for i in range(20)], "stationary": [(i, "can_0") for i in range(20)]}
    said = []
    def new_runs():
        got = [j for batch in ran for j in batch]
        ran.clear()
        return got

    r1 = pgate.evaluate(m, cases, tmp_path, kinds=["can"], progress=said.append)
    assert r1["verdict"] == "pass" and r1["required"] == ["demo", "stationary"] and len(new_runs()) == 40
    r2 = pgate.evaluate(m, cases, tmp_path, kinds=["can"], progress=said.append)
    assert new_runs() == [] and r2 == r1 and "40 of 40 cases reused" in said[-1]
    # more seeds: only the new ones run; another setting of the skill: every key changes; reuse off: all run
    cases["demo"].append((99, "can_0"))
    pgate.evaluate(m, cases, tmp_path, kinds=["can"], progress=said.append)
    assert new_runs() == [("demo", (99, "can_0"))]
    pgate.evaluate(planner_manifest("planner_pick", "pick", torso=True), cases, tmp_path, kinds=["can"], progress=said.append)
    assert len(new_runs()) == 41
    pgate.evaluate(planner_manifest("planner_pick", "pick", torso=True), cases, tmp_path, kinds=["can"], reuse=False,
                   progress=said.append)
    assert len(new_runs()) == 41
    keys = [json.loads(line)["case_key"] for line in (tmp_path / "cases.jsonl").read_text().splitlines()]
    assert len(set(keys)) == 41
    # a run that dies part-way keeps the batches it finished, and the next run does only the rest
    monkeypatch.setattr(pgate, "SAVE_EVERY", 10)
    m2, calls = planner_manifest("planner_pick", "pick", tries=2), []

    def dies(m, jobs, *a, **kw):
        calls.append(len(jobs))
        if len(calls) == 3:
            raise RuntimeError("a worker died")
        return run_cases(m, jobs, *a, **kw)

    monkeypatch.setattr(pgate, "run_cases", dies)
    with pytest.raises(RuntimeError, match="a worker died"):
        pgate.evaluate(m2, cases, tmp_path, kinds=["can"], progress=said.append)
    assert len((tmp_path / "cases.jsonl").read_text().splitlines()) == 20 and len(new_runs()) == 20
    monkeypatch.setattr(pgate, "run_cases", run_cases)
    assert pgate.evaluate(m2, cases, tmp_path, kinds=["can"], progress=said.append)["verdict"] == "pass"
    assert len(new_runs()) == 21 and "20 of 41 cases reused" in said[-1]


# --- the route as a job (cases faked: no twin) --------------------------------------------------------------
STUBS = {"evidence": "roplay.factory.stubs:StubEvidence", "sim_build": "roplay.factory.stubs:StubSimBuild",
         "teacher": "roplay.factory.stubs:StubSimTeacher"}


def spec(task="pick", name=None, **opts):
    return TaskSpec.model_validate({
        "task_id": name or f"planner_{task}", "request": f"{task} the can", "items": ["can"],
        "success_check": TASKS[task].success_words, "route": "planner", "route_reason": "rigid: the planner does it",
        "stage_options": {"student": {"task": task}, **opts}})


@pytest.fixture
def faked_cases(monkeypatch):
    """The gate's cases and their runs faked: 20 per kind of table, `ok` of them successes (per kind of table)."""
    ok = {"demo": 14, "stationary": 13}
    monkeypatch.setattr(pgate, "make_cases", lambda seeds, n, tables, kinds=None: [(1000 + i, "can_0") for i in range(20)])

    def run_cases(m, jobs, kinds, settle_s=0.3, workers=1, progress=print, recipe=None, after_step=True):
        out = []
        for tb, (seed, it) in jobs:  # (by the seed, so the answer does not depend on how the gate batches its cases)
            good = seed - 1000 < ok[tb]
            out.append({**row(ok=good, ticks=900 if good else 0, played=20.0), "tables": tb, "seed": seed})
        return out

    monkeypatch.setattr(pgate, "run_cases", run_cases)
    return ok


def test_the_planner_route_is_real_by_default_and_registers_the_planner(tmp_path, faked_cases):
    assert PIPELINES["planner"]["student"].endswith("planner.stages:PlannerSkillStage")
    assert PIPELINES["planner"]["teacher"].endswith(":PlannerTeacher")  # the planner is the teacher: reused as is
    reg_dir = tmp_path / "skills"
    job = create_job(spec(register={"registry": str(reg_dir)}), root=tmp_path / "jobs", job_id="j1")
    s = Runner(job, STUBS).run()
    assert s["state"] == "done", s["reason"]
    assert [r["stage"] for r in s["stages"] if not r["stub"]] == ["student", "gate", "register"]
    stu = job.result("student")
    assert stu.outputs["trained"] is False and "no training" in stu.reason and stu.outputs["task"] == "pick"
    m = read_manifest(job.stage_dir("student") / MANIFEST)
    assert m.kind == "scripted" and m.provenance.job == "j1" and m.verified_embodiments[P.embodiment_id].twin_eval == []
    g = job.result("gate")
    assert g.outputs["required"] == ["demo", "stationary"] and g.outputs["tables"]["demo"]["ok"] == 14  # the table data's
    assert "PASS" in g.reason and "stationary tables: 13/20" in g.reason
    # registered: the registry loads it, verified on the twin's profile only, with the measured rates
    reg = SkillRegistry.load(reg_dir)
    assert reg.names() == ["planner_pick"] and job.result("register").outputs["real_ok"] is False
    v = reg.manifest("planner_pick").verified_embodiments
    assert list(v) == [P.embodiment_id] and v[P.embodiment_id].real_ok is False and v[P.embodiment_id].real == []
    rates = {r.scope.split(";")[1].strip().split()[0]: (r.successes, r.n) for r in v[P.embodiment_id].twin_eval}
    assert rates == {"demo": (14, 20), "stationary": (13, 20)}
    assert v[P.embodiment_id].twin_eval[0].by_category == {"can": (14, 20)} and "twin only" in v[P.embodiment_id].note
    text = (reg_dir / "planner_pick.yaml").read_text()
    assert text.startswith("# Registered by factory job j1") and "Verified in the TWIN only" in text
    assert str(tmp_path) not in text  # no machine paths in what is registered
    # the real robot stays locked: rehearse mode needs the caller's rehearsal record
    assert "must pass a twin rehearsal" in reg.check("planner_pick", fake(), {"item": item()}, {"item": "can_0"},
                                                     real=True, scene=Scene())
    # a re-run changes nothing; one stage on request writes a removed entry again
    assert Runner.for_job(job).run()["state"] == "done"
    assert [e["stage"] for e in job.read_log() if e["event"] == "stage_start"].count("register") == 1
    (reg_dir / "planner_pick.yaml").unlink()
    assert Runner.for_job(job).run(only="register")["state"] == "done" and (reg_dir / "planner_pick.yaml").is_file()


def test_a_failed_gate_registers_nothing_and_names_its_reason(tmp_path, faked_cases):
    faked_cases["demo"] = 6
    reg_dir = tmp_path / "skills"
    job = create_job(spec(register={"registry": str(reg_dir)}), root=tmp_path / "jobs", job_id="j2")
    s = Runner(job, STUBS).run()
    assert s["state"] == "failed" and s["stopped_at"] == "gate"
    assert "demo tables: 6/20 succeeded (30 %), under the 50 % needed" in s["reason"]
    assert "refusal: plan: no reachable grip x14" in s["reason"]
    assert job.result("register") is None and not reg_dir.exists()
    # the stationary tables decide too (required in the table data), unless the job says otherwise
    faked_cases.update(demo=14, stationary=3)
    job = create_job(spec(), root=tmp_path / "jobs", job_id="j3")
    assert "stationary tables: 3/20 succeeded (15 %), under" in Runner(job, STUBS).run()["reason"]
    job = create_job(spec(gate={"required": ["demo"]}), root=tmp_path / "jobs", job_id="j4")
    s = Runner(job, STUBS).run()
    assert s["stopped_at"] == "register" or s["state"] == "done", s["reason"]
    assert job.result("gate").verdict == "pass" and job.result("gate").outputs["required"] == ["demo"]
    assert "On stationary tables the success rate is reported, not required" in job.result("gate").reason


def test_register_refuses_a_name_it_may_not_take(tmp_path, faked_cases):
    reg_dir = tmp_path / "skills"
    opts = {"register": {"registry": str(reg_dir)}}
    assert Runner(create_job(spec(**opts), root=tmp_path / "jobs", job_id="a"), STUBS).run()["state"] == "done"
    s = Runner(create_job(spec(**opts), root=tmp_path / "jobs", job_id="b"), STUBS).run()
    assert s["state"] == "failed" and s["stopped_at"] == "register" and "made by 'a'" in s["reason"]
    assert read_manifest(reg_dir / "planner_pick.yaml").provenance.job == "a"  # untouched
    opts["register"]["replace"] = True
    assert Runner(create_job(spec(**opts), root=tmp_path / "jobs", job_id="c"), STUBS).run()["state"] == "done"
    assert read_manifest(reg_dir / "planner_pick.yaml").provenance.job == "c"
    # one of the toolbox's own tool names never gets as far as the gate
    s = Runner(create_job(spec(name="pick", **opts), root=tmp_path / "jobs", job_id="d"), STUBS).run()
    assert s["stopped_at"] == "student" and "toolbox's own tools" in s["reason"]
    s = Runner(create_job(spec(student={"task": "fold"}), root=tmp_path / "jobs", job_id="e"), STUBS).run()
    assert s["stopped_at"] == "student" and "no planner task 'fold'" in s["reason"] and "pick_place" in s["reason"]


def test_gate_seeds_the_teacher_used_are_refused(tmp_path, faked_cases, monkeypatch):
    monkeypatch.setattr(pgate.PlannerGate, "teacher_seeds", staticmethod(lambda job: {"demo": {1003, 1004, 7}}))
    s = Runner(create_job(spec(), root=tmp_path, job_id="j"), STUBS).run()
    assert s["state"] == "failed" and s["stopped_at"] == "gate"
    assert "not held out, nothing was run" in s["reason"] and "demo table seeds 1003, 1004" in s["reason"]


def test_stages_of_other_routes_are_refused_on_the_planner_route(tmp_path):
    from roplay.factory import FactoryError

    job = create_job(spec(), root=tmp_path, job_id="j")
    with pytest.raises(FactoryError, match="does not run on the 'planner' route"):  # the sim route's paired gate
        Runner(job, {**STUBS, "gate": "roplay.factory.gate:GateStage"}).run()
    assert job.result("student").verdict == "pass" and job.result("gate") is None


# --- the job remembers the stages it ran with ---------------------------------------------------------------
def test_status_and_list_use_the_stages_the_job_ran_with(tmp_path, faked_cases):
    """A job run with stages other than its route's defaults reads as done afterwards, with or without --impl."""
    cli = [sys.executable, str(REPO / "scripts/factory/job.py"), "--root", str(tmp_path / "jobs")]
    job = create_job(spec(register={"registry": str(tmp_path / "skills")}), root=tmp_path / "jobs", job_id="j1")
    assert last_impls(job) == {}  # never run: the route's pipeline
    assert Runner(job, STUBS).run()["state"] == "done"
    assert last_impls(job)["teacher"] == STUBS["teacher"] and last_impls(job)["gate"].endswith(":PlannerGate")
    assert Runner(job).status()["state"] == "in_progress"  # asked with the route's defaults: stale (the old bug)
    assert Runner.for_job(job).status()["state"] == "done"
    p = subprocess.run(cli + ["status", "j1", "--json"], capture_output=True, text=True)
    assert p.returncode == 0 and json.loads(p.stdout)["state"] == "done", p.stdout + p.stderr
    p = subprocess.run(cli + ["list"], capture_output=True, text=True)
    assert p.returncode == 0 and "j1" in p.stdout and "done" in p.stdout and "in_progress" not in p.stdout, p.stdout
    # --impl still changes one slot from there: the status then says what that would re-run
    p = subprocess.run(cli + ["status", "j1", "--json", "--impl", "gate=roplay.factory.stubs:StubGate"],
                       capture_output=True, text=True)
    st = json.loads(p.stdout)
    assert st["state"] == "in_progress" and st["stopped_at"] == "gate" and p.returncode == 3
    # the console's read model asks the same way (one function)
    from roplay.factory import view

    assert view.status(job)["state"] == "done"
    # a log without a run event: the recorded results' own implementations
    (job.dir / "log.jsonl").write_text("")
    assert last_impls(job)["evidence"] == STUBS["evidence"] and Runner.for_job(job).status()["state"] == "done"


def test_manifest_yaml_round_trips(tmp_path):
    from roplay.factory.planner.stages import write_manifest

    m = planner_manifest("planner_pick", "pick", job="j", arms=["right"], torso=True, tries=2)
    p = write_manifest(tmp_path / "planner_pick.yaml", m, "line one\nline two")
    assert p.read_text().startswith("# line one\n# line two\nname: planner_pick\n")
    assert read_manifest(p) == m and yaml.safe_load(p.read_text())["params"] == {
        "task": "pick", "torso": True, "waist": False, "arms": ["right"], "prior": False, "tries": 2}
    assert not list(tmp_path.glob("*.tmp"))
