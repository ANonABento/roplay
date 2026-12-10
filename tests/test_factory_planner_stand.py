"""A planner skill's refusal as data: which limit bound, where to stand instead, and the gate's column for it.

Fast: the rehearsals are faked (the twin runs are in test_factory_planner_twin.py and the measured numbers in
docs/research/skill_factory_runner.md).
"""
import math

import pytest

from roplay.embodiment import load_profile
from roplay.factory.planner import gate as pgate
from roplay.factory.planner import skill as pskill
from roplay.factory.planner import stand
from roplay.factory.planner.skill import PLAN_STAGE, PlannerParams, PlannerSkill, planner_manifest
from roplay.factory.planner.stand import Step, seen_from, stand_candidates, suggest_stand
from roplay.robot import FakeRobot
from roplay.sim.grasp_bench import DEMO
from roplay.sim.tabletop import BoxMeas, ItemMeas, ViewMeas, load
from roplay.skills.registry import SkillRegistry
from roplay.storage.schemas import PerceivedObject

P = load_profile("agibot_g2_omnipicker")


def table(x=0.85, y=0.10):
    """The demo table and bin with one can at (x, y)."""
    return load(DEMO).model_copy(update={"items": [ItemMeas(name="can_0", kind="can", shape="cylinder",
                                                            dims=[0.033, 0.12], x=x, y=y)]})


# --- a stance is scene data ---------------------------------------------------------------------------------
def test_a_step_moves_the_scene_the_other_way():
    meas = table()
    near = seen_from(meas, Step(dx=0.10, dy=-0.05))
    it, it0 = near.item("can_0"), meas.item("can_0")
    assert (it.x, it.y) == pytest.approx((it0.x - 0.10, it0.y + 0.05))
    assert near.table.near_x == pytest.approx(meas.table.near_x - 0.10) and near.table.y == pytest.approx(meas.table.y + 0.05)
    assert (near.bin.x, near.bin.y) == pytest.approx((meas.bin.x - 0.10, meas.bin.y + 0.05))
    assert near.table.height == meas.table.height and near.bin.size == meas.bin.size and it.dims == it0.dims
    assert seen_from(meas, Step()) is meas
    # stepping back gives the table as it was; a turn swings everything round the robot and turns it the other way
    back = seen_from(near, Step(dx=-0.10, dy=0.05))
    assert (back.item("can_0").x, back.table.near_x, back.bin.y) == pytest.approx((it0.x, meas.table.near_x, meas.bin.y))
    a = math.radians(10)
    turned = seen_from(meas, Step(dyaw=a))
    assert math.hypot(turned.item("can_0").x, turned.item("can_0").y) == pytest.approx(math.hypot(it0.x, it0.y))
    assert math.atan2(turned.item("can_0").y, turned.item("can_0").x) == pytest.approx(math.atan2(it0.y, it0.x) - a)
    assert turned.table.yaw == pytest.approx(meas.table.yaw - a) and turned.bin.yaw == pytest.approx(meas.bin.yaw - a)
    both = seen_from(seen_from(meas, Step(dx=0.1, dy=0.02, dyaw=a)), Step(dyaw=-a))  # ... and turning back, shifted only
    assert (both.item("can_0").x, both.item("can_0").y) == pytest.approx((it0.x - 0.1, it0.y - 0.02))


def test_views_and_obstacles_follow_and_a_scene_with_boxes_is_not_turned():
    eye = [[1.0, 0, 0, 0.3], [0, 1.0, 0, 0.0], [0, 0, 1.0, 1.5], [0, 0, 0, 1.0]]
    meas = table().model_copy(update={
        "obstacles": [BoxMeas(name="seen_0", x=1.2, y=0.4, z=0.5, size=(0.1, 0.1, 1.0))],
        "views": [ViewMeas(T=eye, intrinsics=(600, 600, 320, 240), size=(640, 480))]})
    near = seen_from(meas, Step(dx=0.1, dy=0.2))
    assert (near.obstacles[0].x, near.obstacles[0].y, near.obstacles[0].z) == pytest.approx((1.1, 0.2, 0.5))
    assert [row[3] for row in near.views[0].T[:3]] == pytest.approx([0.2, -0.2, 1.5])
    with pytest.raises(ValueError, match="cannot be turned"):
        seen_from(meas, Step(dyaw=0.1))
    assert Step.of(Step(0.1, -0.2, 0.3).to_dict()) == Step(0.1, -0.2, 0.3) and Step(0.03, 0.04).dist_m == pytest.approx(0.05)


def test_a_stance_outside_the_twins_coverage_is_named():
    meas = table()
    assert stand.covered(meas) == []
    far = stand.covered(seen_from(meas, Step(dx=meas.table.near_x - 0.30)))  # the near edge 0.30 m ahead: too close
    assert len(far) == 1 and "near edge" in far[0] and "outside what the twin was tested on" in far[0]
    place = stand.item_place(meas, "can_0")
    assert place["dist_m"] == pytest.approx(math.hypot(0.85, 0.10), abs=1e-4) and place["top_m"] == pytest.approx(
        meas.table.height + 0.12)


# --- why a rehearsal said no --------------------------------------------------------------------------------
def plan_fail(closer=None, say="Can't reach can_0 cleanly (x). Nothing moved.", notes=("no grip has a clear approach",)):
    search = {"sampled": 2144, "gripper_clear": 1538, "ik_grasp": 319, "bin_reach": 0, "move_closer": closer}
    return {"ok": False, "why": f"pick failed: {say}",
            "pick": {"status": "failed", "stage": "plan", "say": say, "data": {"search": search, "plan_notes": list(notes)}}}


def test_the_cause_of_a_refusal_is_read_from_the_rehearsals_records():
    assert stand.refusal_cause({"ok": True}) is None
    c = stand.refusal_cause(plan_fail({"what": "bin", "by_m": 0.06, "arm": "left"}))
    assert (c["bound"], c["by_m"], c["arm"]) == (stand.BIN_REACH, 0.06, "left") and c["label"] == "plan: no reachable grip"
    assert c["search"] == {"sampled": 2144, "gripper_clear": 1538, "ik_grasp": 319, "bin_reach": 0}
    c = stand.refusal_cause(plan_fail({"what": "item", "by_m": None, "arm": None}))
    assert c["bound"] == stand.ITEM_REACH and c["by_m"] is None
    c = stand.refusal_cause(plan_fail())
    assert c["bound"] == stand.NO_CLEAR_GRIP and c["note"] == "no grip has a clear approach"
    nowhere = plan_fail({"what": "item", "by_m": 0.007, "arm": None})  # "move closer" from an empty funnel: not reach
    nowhere["pick"]["data"]["search"]["gripper_clear"] = 0
    assert stand.refusal_cause(nowhere)["bound"] == stand.NO_CLEAR_GRIP and "by_m" not in stand.refusal_cause(nowhere)
    assert stand.refusal_cause(plan_fail(say="can_0 is 130 mm across: too wide for the gripper."))["bound"] == stand.TOO_WIDE
    lift = {"ok": False, "why": "pick failed: slipped", "pick": {"status": "failed", "stage": "lift", "data": {"grip": "r:topa"}}}
    assert stand.refusal_cause(lift) == {"bound": stand.GRIP_HOLD, "label": "slipped at lift", "stage": "lift", "grip": "r:topa"}
    hit = {**lift, "hits": ["gripper_r_outer_link1|bin|pick:reach"]}  # what the gate saw comes first
    assert stand.refusal_cause(hit)["bound"] == stand.CLEARANCE and stand.refusal_cause(hit)["hit"].endswith("|bin|pick:reach")
    assert stand.refusal_cause({"ok": False, "safety_refused": "servo: too fast"})["bound"] == stand.SPEED_CHECK
    assert stand.refusal_cause({"ok": False, "pick": {"status": "done"}, "why": "drop failed"})["bound"] == stand.DROP
    assert stand.refusal_cause({"ok": False, "why": "the rehearsal crashed"})["bound"] == stand.OTHER
    assert set(stand.REACH_BOUNDS) < set(stand.BOUNDS)


# --- where to stand instead ---------------------------------------------------------------------------------
def test_candidate_stances_are_the_nearest_first():
    meas = seen_from(table(), Step(dx=-0.15))  # (the robot 15 cm back from the demo stance: room to step in)
    xy = lambda c: [(round(s.dx, 3), round(s.dy, 3)) for s in c]  # noqa: E731
    # per size: ahead, left, right; the sizes a grid step apart, the shortest first. The can is nearly straight
    # ahead, so "toward the item" is no stance of its own
    c = stand_candidates(meas, "can_0", {"bound": stand.ITEM_REACH, "by_m": 0.12}, max_step_m=0.10)
    assert xy(c) == [(0.05, 0.0), (0.0, 0.05), (0.0, -0.05), (0.10, 0.0), (0.0, 0.10), (0.0, -0.10)]
    assert stand_candidates(meas, "can_0", {"bound": stand.GRIP_HOLD}, 0.10) == stand_candidates(meas, "can_0", None, 0.10) == c
    assert len(stand_candidates(meas, "can_0", None, 0.07)) == 3 and stand_candidates(meas, "can_0", None, 0.04) == []
    # what was out of reach lies well to the side: straight toward it comes first at each size (the item, or the
    # bin when the drop was the limit)
    side = meas.model_copy(update={"items": [meas.item("can_0").model_copy(update={"x": 0.6, "y": 0.5})]})
    c = stand_candidates(side, "can_0", {"bound": stand.ITEM_REACH}, 0.10)
    assert len(c) == 8 and [round(s.dist_m, 2) for s in c] == [0.05] * 4 + [0.10] * 4
    assert math.atan2(c[0].dy, c[0].dx) == pytest.approx(math.atan2(0.5, 0.6), abs=1e-2) == pytest.approx(
        math.atan2(c[4].dy, c[4].dx), abs=1e-2)
    far_bin = meas.model_copy(update={"bin": meas.bin.model_copy(update={"x": 0.7, "y": -0.6})})
    c = stand_candidates(far_bin, "can_0", {"bound": stand.BIN_REACH}, 0.05)
    assert len(c) == 4 and c[0].dy < -0.02 and xy(stand_candidates(far_bin, "can_0", {"bound": stand.ITEM_REACH}, 0.05)) == xy(c[1:])
    # no two candidates are nearly the same stance
    c = stand_candidates(side, "can_0", None, 0.25)
    assert min(math.hypot(a.dx - o.dx, a.dy - o.dy) for i, a in enumerate(c) for o in c[:i]) >= stand.STAND_GRID_M / 2
    # a stance the twin does not cover is never a candidate: at the demo table the near edge may come 13 cm closer
    c = stand_candidates(table(), "can_0", {"bound": stand.ITEM_REACH}, 0.25)
    assert max(s.dx for s in c) == pytest.approx(0.10) and max(abs(s.dy) for s in c) == pytest.approx(0.25)
    assert all(not stand.covered(seen_from(table(), s)) for s in c)


def test_a_stance_is_named_only_when_its_rehearsal_passed():
    meas, params = table(), PlannerParams(task="pick", torso=True)
    joints = {"j": 0.1}
    seen = []

    def rehearse(scene, item, q, p):
        seen.append((round(scene.item(item).x, 3), q, p))
        return {"ok": len(seen) >= 2, "pick": {"status": "done", "data": {"grip": "l:side20"}}} if len(seen) >= 2 else plan_fail()

    cause = {"bound": stand.ITEM_REACH, "by_m": 0.04}
    out = suggest_stand(meas, "can_0", joints, params, cause, rehearse=rehearse)
    assert out["toward"] == "item" and out["dist_m"] == pytest.approx(0.05) and out["grip"] == "l:side20"
    assert out["step"] == stand_candidates(meas, "can_0", cause, 0.25)[1].to_dict() == {"dx": 0.0, "dy": 0.05, "dyaw": 0.0}
    assert "twin rehearsal at that stance" in out["verified_by"]
    assert [t["ok"] for t in out["tried"]] == [False, True] and out["tried"][0]["bound"] == stand.NO_CLEAR_GRIP
    assert len(seen) == 2 and seen[0][1] is joints and seen[0][2] is params and seen[0][0] == 0.8 < seen[1][0] == 0.85
    # nothing passes within the tries: no stance, the reason, what was tried
    seen.clear()
    out = suggest_stand(meas, "can_0", joints, params, cause, tries=1, rehearse=rehearse)
    assert out["step"] is None and len(out["tried"]) == 1 and "passed at none of the 1 stances tried (up to 5 cm" in out["why"]
    out = suggest_stand(meas, "can_0", joints, params, cause, max_step_m=0.02, rehearse=rehearse)
    assert out["step"] is None and out["tried"] == [] and "no stance within 2 cm of here" in out["why"]
    # the default budget: STAND_TRIES rehearsals, the planner's own shift limit
    seen.clear()
    out = suggest_stand(meas, "can_0", joints, params, cause, rehearse=lambda *a: seen.append(1) or plan_fail())
    assert out["step"] is None and len(out["tried"]) == len(seen) == stand.STAND_TRIES == stand.stand_tries_default()
    assert max(Step.of(t["step"]).dist_m for t in out["tried"]) <= stand.stand_max_default() <= 0.5
    # a scene that is not a table measurement cannot be seen from elsewhere: said, not guessed
    seen.clear()
    out = suggest_stand(object(), "can_0", joints, params, cause, rehearse=rehearse)
    assert out["step"] is None and "not given as a table measurement" in out["why"] and not seen


# --- the skill's refusal ------------------------------------------------------------------------------------
def obj():
    return PerceivedObject(object_id="can_0", label="can", station="table", pose=(0.85, 0.1, 0.8, 0.0),
                           extents=(0.07, 0.07, 0.12), shape="cylinder")


def test_a_refusal_carries_its_cause_and_a_stance(monkeypatch):
    calls = []
    monkeypatch.setattr(pskill, "rehearsal", lambda scene, item, joints, params, viewer=None:
                        plan_fail({"what": "item", "by_m": 0.06, "arm": "right"}))

    def suggest(scene, item, joints, params, cause, *, tries=None, max_step_m=None):
        calls.append((cause["bound"], tries, max_step_m, set(joints) == set(P.joints)))
        return {"step": {"dx": 0.098, "dy": -0.02, "dyaw": 0.0}, "dist_m": 0.1, "toward": "item", "tried": []}

    monkeypatch.setattr(pskill, "suggest_stand", suggest)
    reg, r = SkillRegistry(), FakeRobot(P)
    reg.register(planner_manifest("planner_pick", "pick", stand_max_m=0.2))
    rc = reg.run("planner_pick", r, {"item": obj()}, {"item": "can_0"}, scene=table())
    assert rc.status == "failed" and rc.stage == PLAN_STAGE and not r.entries("servo")
    assert rc.data["cause"]["bound"] == stand.ITEM_REACH and rc.data["cause"]["by_m"] == 0.06
    assert rc.data["stand"]["step"] == {"dx": 0.098, "dy": -0.02, "dyaw": 0.0} and rc.data["stand"]["wall_s"] >= 0
    assert "From 10 cm ahead and 2 cm to the right of here the rehearsal passes" in rc.say and "Nothing moved" in rc.say
    assert calls == [(stand.ITEM_REACH, None, 0.2, True)]
    # switched off in the params: no search, the refusal as it was
    reg2 = SkillRegistry()
    reg2.register(planner_manifest("planner_pick", "pick", stand_tries=0))
    rc = reg2.run("planner_pick", r, {"item": obj()}, {"item": "can_0"}, scene=table())
    assert rc.data["stand"] is None and rc.data["cause"]["bound"] == stand.ITEM_REACH and len(calls) == 1
    assert "the rehearsal passes" not in rc.say
    assert PlannerSkill(planner_manifest("planner_pick", "pick")).params.stand_tries is None
    with pytest.raises(ValueError):
        PlannerParams(task="pick", stand_tries=-1)


def test_the_waist_setting_is_the_planners_own_switch_for_the_length_of_the_rehearsal(monkeypatch):
    """`waist: true` in the params turns the grasp search's waist-turn candidates on for the skill's own rehearsal
    (and its stance search), whatever the environment says, and leaves the planner's default alone otherwise."""
    from roplay.motion import grasp_search as gs
    from roplay.sim import rehearse as R

    monkeypatch.delenv("ROPLAY_GRASP_LEAN", raising=False)
    assert gs.lean_enabled() is True  # on by default since 12-10 (acts only where the torso is free)
    monkeypatch.setenv("ROPLAY_GRASP_LEAN", "0")  # switched off: the skill's own setting still turns it on
    seen = []
    monkeypatch.setattr(R, "rehearse_grips", lambda scene, item, joints, **kw: seen.append(gs.lean_enabled()) or {"ok": True})
    assert gs.lean_enabled() is False
    pskill.rehearsal(table(), "can_0", {}, PlannerParams(task="pick", torso=True, waist=True))
    pskill.rehearsal(table(), "can_0", {}, PlannerParams(task="pick", torso=True))
    assert seen == [True, False] and gs.lean_enabled() is False  # only inside the call
    monkeypatch.setenv("ROPLAY_GRASP_LEAN", "1")  # the environment's switch still works when the caller says nothing
    pskill.rehearsal(table(), "can_0", {}, PlannerParams(task="pick"))
    with gs.waist_turns(False):
        assert gs.lean_enabled() is False
    assert seen[-1] is True and gs.lean_enabled() is True
    m = planner_manifest("planner_pick", "pick", torso=True, waist=True)
    assert m.params["waist"] is True and PlannerSkill(m).params.waist
    assert planner_manifest("planner_pick", "pick").params["waist"] is False
    # the gate's setup for the task before (place after pick) plans with the same setting
    setup_m = []
    monkeypatch.setattr(pgate, "planner_manifest", lambda *a, **kw: setup_m.append(kw) or planner_manifest(*a, **kw))
    pgate.setup_for(planner_manifest("planner_place", "place", torso=True, waist=True), pgate.task_named("place"), 0.3)
    assert setup_m[0]["waist"] is True and setup_m[0]["stand_tries"] == 0


# --- the gate's column --------------------------------------------------------------------------------------
def case_row(outcome, step=None, after=None, kind="can"):
    r = {"seed": 1, "item": f"{kind}_0", "kind": kind, "tables": "demo", "outcome": outcome, "played_s": 12.0,
         "why_not": None if outcome == pgate.SUCCESS else "plan: no reachable grip",
         "stand": None if step is None else {"step": {"dx": step, "dy": 0.0, "dyaw": 0.0}}}
    if after is not None:
        r["after_step"] = {"outcome": after, "dist_m": step, "why_not": None}
    return r


def test_after_the_suggested_step_is_its_own_column_and_not_the_verdict():
    rows = ([case_row(pgate.SUCCESS)] * 12 + [case_row(pgate.REFUSAL, 0.05, pgate.SUCCESS)] * 3
            + [case_row(pgate.REFUSAL, 0.15, pgate.SUCCESS)] + [case_row(pgate.REFUSAL, 0.10, pgate.REFUSAL)]
            + [case_row(pgate.REFUSAL)] * 3)
    s = pgate.summarise(rows)
    a = s["after_step"]
    assert (s["n"], s["ok"], s["refusals"], s["rate"]) == (20, 12, 8, 0.6)  # the skill's own numbers: unchanged
    assert (a["named"], a["ran"], a["ok"], a["refusals"], a["stops"], a["failures"]) == (5, 5, 4, 1, 0, 0)
    assert a["max_step_m"] == 0.15 and a["mean_step_m"] == pytest.approx(0.075) and a["ok_with_step"] == 16
    assert a["ok_within"] == {"5": 3, "15": 4}
    assert a["rate_with_step"] == 0.8 and s["by_kind"]["can"]["after_step"]["ok"] == 4
    v, why = pgate.verdict({"demo": s}, ["demo"])
    assert v == "pass" and "demo tables: 12/20 succeeded (60 %" in why
    assert ("after the suggested step: 5 of the 8 refusals name a stance, 4 of the 5 run from it succeed (3 within "
            "5 cm, 4 within 15 cm), 1 refused there too, which would make 16/20 (80 %) for a robot that can take the step") in why
    # the column never lifts a skill over the bar: 8/20 with every refusal fixed by a step still fails
    weak = pgate.summarise([case_row(pgate.SUCCESS)] * 8 + [case_row(pgate.REFUSAL, 0.05, pgate.SUCCESS)] * 12)
    v, why = pgate.verdict({"demo": weak}, ["demo"])
    assert v == "fail" and "demo tables: 8/20 succeeded (40 %), under the 50 % needed" in why and "would make 20/20" in why
    # no stance named anywhere: the line is as it was; named but not run: said
    assert "suggested step" not in pgate.verdict({"demo": pgate.summarise([case_row(pgate.SUCCESS)] * 20)}, ["demo"])[1]
    not_run = pgate.summarise([case_row(pgate.SUCCESS)] * 19 + [case_row(pgate.REFUSAL, 0.05)])
    assert "1 of the refusals name a stance to step to (not run)" in pgate.verdict({"demo": not_run}, ["demo"])[1]
    assert "after the suggested step" in pgate.twin_rates({"demo": s}, {"demo": "1-20"}, "v", "s", "w")[0]["scope"]


def test_a_refusal_that_names_a_stance_is_run_again_from_it(monkeypatch):
    """run_case: the follow-up is a case of its own in a twin of the table as seen from the stance, with the same
    skill asked for no further stance."""
    runs = []
    step = {"dx": 0.1, "dy": 0.0, "dyaw": 0.0}

    def run_student_case(m, impl, case, *, scene=None, **kw):
        first = scene is None
        runs.append({"stand_tries": m.params.get("stand_tries"), "x": None if first else scene(table()).item("can_0").x})
        res = {"seed": case[0], "item": case[1], "kind": "can", "ok": not first, "label": "x", "setup": None,
               "safety_refusal": None, "monitor": {"ticks": 0 if first else 700}, "wall_s": 3.0,
               "receipt": {"status": "failed" if first else "done", "say": ""}}
        data = ({"rehearsal": {"label": "plan: no reachable grip"}, "cause": {"bound": stand.ITEM_REACH},
                 "stand": {"step": step, "dist_m": 0.1}} if first else {"played_s": 14.0})
        return res, {}, {"receipt": {"data": data}}

    monkeypatch.setattr(pgate, "run_student_case", run_student_case)
    m = planner_manifest("planner_pick", "pick").model_dump(mode="json")
    row = pgate.run_case(m, (1000, "can_0"), "demo", ["can"])
    assert row["outcome"] == pgate.REFUSAL and row["cause"]["bound"] == stand.ITEM_REACH and row["stand"]["step"] == step
    assert row["after_step"]["outcome"] == pgate.SUCCESS and row["after_step"]["dist_m"] == 0.1
    assert row["after_step"]["played_s"] == 14.0 and row["after_step"]["moved"] is True
    assert runs == [{"stand_tries": None, "x": None}, {"stand_tries": 0, "x": pytest.approx(0.75)}]
    runs.clear()
    row = pgate.run_case(m, (1000, "can_0"), "demo", ["can"], after_step=False)
    assert "after_step" not in row and len(runs) == 1 and row["stand"]["step"] == step
    # the two settings are different cases to the store
    assert pgate.case_key(m, "demo", (1, "a"), [], 0.3, None, True) != pgate.case_key(m, "demo", (1, "a"), [], 0.3, None, False)
