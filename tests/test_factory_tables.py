"""The factory's table kinds (roplay/factory/tables.py): kinds are data, one helper builds a job's tables with its
measured kinds, and the "stationary" kind (roplay.sim.grasp_bench.stationary_table) is a table a robot that stands
still can be asked to work at: nothing starts in contact with the parked arm, the bin is on the table where the
real one is. The measured-kind path: a job whose task item is a body the sim build made reaches the teacher and the
gate with that body on its tables."""

import json
import math

import pytest

from roplay.factory import Runner, Stage, StageResult, TaskSpec, create_job
from roplay.factory import tables as T
from roplay.factory.planner import gate as pgate
from roplay.factory.planner.tasks import TASKS

TOY = {"shape": "box", "dims": [0.070, 0.068, 0.046], "item": "white toy", "from": "video"}
RECIPE = {"measured_kinds": {"white toy": TOY}}
TASK_KINDS = ["can", "cube", "paper cup", "sock roll"]


def twin():
    pytest.importorskip("mujoco")
    from roplay.sim.g2_model import G2_SRC

    if not G2_SRC.exists():
        pytest.skip("third_party/genie_sim_robot_model not cloned")


# --- kinds are data -----------------------------------------------------------------------------------------
def test_table_kinds_are_a_registry_the_stages_read():
    assert list(T.TABLE_KINDS) == ["demo", "stationary", "random"] and T.gated_tables() == ["demo", "stationary"]
    assert T.DEFAULT_TABLES == "demo" and T.TABLE_KINDS[T.DRAWN_TABLES].draws_task_kinds
    assert not T.TABLE_KINDS["demo"].draws_task_kinds and T.TABLE_KINDS["random"].draws_task_kinds
    start, arms = T.stance_for("stationary")
    assert (start, arms) == T.stance_for("demo") and arms == ["right"] and "idx01_body_joint1" in start  # the crouch
    assert T.stance_for("random") == (None, None)
    with pytest.raises(ValueError, match="tables 'kitchen': demo \\| stationary \\| random"):
        T.tables_for(0, "kitchen")
    # the old import path still gives the same functions (replay.py, scripts)
    from roplay.factory.episodes import teacher

    assert teacher.tables_for is T.tables_for and teacher.stance_for is T.stance_for


def test_a_new_kind_is_one_entry(monkeypatch):
    made = []

    def build(seed, start, kinds):
        made.append((seed, start, kinds))
        return "a table"

    monkeypatch.setitem(T.TABLE_KINDS, "shelf", T.TableKind("shelf", "a test kind", lambda: ({"j": 0.1}, ["left"]), build,
                                                            draws_task_kinds=True, gated=False, required=False))
    assert T.tables_for(7, "shelf", ("can",)) == ("a table", {"j": 0.1}, ["left"]) and made == [(7, {"j": 0.1}, ["can"])]
    assert "shelf" not in T.gated_tables() and "shelf" not in T.required_tables()
    with pytest.raises(ValueError, match="either draws the task's kinds or names its own"):
        T.TableKind("x", "", lambda: (None, None), build, draws_task_kinds=False)
    with pytest.raises(ValueError, match="a required kind is always run"):
        T.TableKind("x", "", lambda: (None, None), build, draws_task_kinds=True, gated=False)
    # the gate's settings take it without a change in the stage (kinds are not listed there)
    spec = TaskSpec.model_validate({"task_id": "planner_pick", "request": "r", "items": ["can"], "success_check": "c",
                                    "route": "planner", "route_reason": "w",
                                    "stage_options": {"gate": {"tables": ["shelf"], "required": ["shelf"]}}})
    job = type("J", (), {"spec": spec, "options": lambda self, n: dict(spec.stage_options.get(n, {})),
                         "result": lambda self, n: None})()
    with pytest.raises(ValueError, match="no skill to gate"):
        pgate.PlannerGate()._settings(job)  # (it got as far as the skill: the kind was accepted)


# --- measured kinds: the one helper -------------------------------------------------------------------------
def test_scene_kinds_adds_measured_kinds_only_inside_the_block():
    from roplay.sim.tabletop import KINDS

    before = sorted(KINDS.keys())
    with T.scene_kinds(RECIPE) as added:
        assert added == ["white toy"] and KINDS["white toy"][0] == "box" and KINDS["white toy"][1] == tuple(TOY["dims"])
        assert KINDS["white toy"][2] > 0  # a mass from the library's rule for an unknown kind
        with T.scene_kinds(RECIPE) as again:  # nested (a stage inside a stage's block): added once, removed once
            assert again == []
        assert "white toy" in KINDS.keys()
    assert sorted(KINDS.keys()) == before
    with T.scene_kinds(None) as none, T.scene_kinds({}) as empty:
        assert none == [] and empty == []
    from roplay.factory.sim_build import scene_kinds  # (where the asset tests import it from)

    assert scene_kinds is T.scene_kinds


class MeasuredBuild(Stage):
    """A sim build that only writes the recipe a real one writes for a measured body (no clip, no twin)."""
    name = "sim_build"
    needs = ("intake", "evidence")

    def run(self, job):
        recipe = {"tables": T.DRAWN_TABLES, "kinds": ["white toy"], "item_kinds": {"white toy": "white toy"}, **RECIPE}
        (job.stage_dir(self.name) / "scene.json").write_text(json.dumps(recipe))
        return StageResult(verdict="pass", reason="a measured body", files=["scene.json"],
                           outputs={"scene": "scene.json", "tables": recipe["tables"], "kinds": recipe["kinds"],
                                    "measured_kinds": recipe["measured_kinds"]})


def measured_job(tmp_path, **opts):
    spec = TaskSpec.model_validate({
        "task_id": "planner_pick_toy", "request": "pick up the white toy", "items": ["white toy"],
        "success_check": TASKS["pick"].success_words, "route": "planner", "route_reason": "rigid",
        "stage_options": {"student": {"task": "pick"}, "register": {"registry": str(tmp_path / "skills")}, **opts}})
    return create_job(spec, root=tmp_path / "jobs", job_id="toy")


def test_job_tables_reads_the_jobs_recipe(tmp_path):
    from roplay.sim.tabletop import KINDS

    job = measured_job(tmp_path)
    assert T.job_recipe(job) == {"measured_kinds": {}}  # nothing built yet: the built-in kinds
    Runner(job, {"evidence": "roplay.factory.stubs:StubEvidence", "sim_build": MeasuredBuild}).run(only="intake")
    Runner(job, {"evidence": "roplay.factory.stubs:StubEvidence", "sim_build": MeasuredBuild}).run(only="evidence")
    Runner(job, {"evidence": "roplay.factory.stubs:StubEvidence", "sim_build": MeasuredBuild}).run(only="sim_build")
    assert T.job_recipe(job) == RECIPE
    with T.job_tables(job) as tables_for:
        assert tables_for is T.tables_for and "white toy" in KINDS.keys()
    assert "white toy" not in KINDS.keys()


def test_a_measured_body_reaches_the_teacher_and_the_gate(tmp_path, monkeypatch):
    """Planner route, the task's only item a measured body: the teacher records on tables that hold it, the gate's
    cases are that body on stationary tables (demo tables never show it and are left out by name), and every case
    is handed the recipe (a case worker process starts with the built-in kinds)."""
    twin()
    from roplay.factory.episodes import teacher
    from roplay.sim.tabletop import KINDS

    seen = {}

    def record(root, episodes, seed0, tables, kinds, **kw):
        assert "white toy" in KINDS.keys()  # inside job_tables
        meas, start, arms = teacher.tables_for(seed0, tables, kinds)
        seen["teacher"] = (tables, [(i.kind, i.shape) for i in meas.items], arms)
        (root / "meta").mkdir(parents=True, exist_ok=True)
        for f in ("info.json", "episodes.jsonl", "tasks.jsonl"):
            (root / "meta" / f).write_text("")
        return {"episodes": episodes, "ok": episodes, "success_rate": 1.0, "failures": {}}

    def run_cases(m, jobs, kinds, settle_s=0.3, workers=1, progress=print, recipe=None, after_step=True):
        seen["gate"] = (sorted({tb for tb, _ in jobs}), sorted({c[1] for _, c in jobs}), list(kinds), recipe)
        return [{"seed": c[0], "item": c[1], "kind": "white toy", "tables": tb, "outcome": pgate.SUCCESS, "ok": True,
                 "why_not": None, "played_s": 12.0} for tb, c in jobs]

    monkeypatch.setattr(teacher, "record_teacher_episodes", record)
    monkeypatch.setattr(pgate, "run_cases", run_cases)
    monkeypatch.setattr(pgate.PlannerGate, "teacher_seeds", staticmethod(lambda job: {}))
    job = measured_job(tmp_path, teacher={"episodes": 1}, gate={"seeds": "1000-1002", "min_cases": 3})
    st = Runner(job, {"evidence": "roplay.factory.stubs:StubEvidence", "sim_build": MeasuredBuild}).run()
    assert st["state"] == "done", st["reason"]
    tables, bodies, arms = seen["teacher"]
    assert tables == "stationary" and bodies and set(bodies) == {("white toy", "box")} and arms == ["right"]
    kinds_run, items, kinds, recipe = seen["gate"]
    assert kinds_run == ["stationary"] and items == ["white_toy_0"] and kinds == ["white toy"] and recipe == RECIPE
    g = job.result("gate")
    assert g.outputs["required"] == ["stationary"] and g.outputs["tables"]["stationary"]["by_kind"]["white toy"]["ok"] == 3
    assert g.outputs["required_asked"] == ["demo", "stationary"] and g.outputs["never_shown"] == {"demo": ["white toy"]}
    assert "demo tables: no case (no table of this kind holds an item of the task)" in g.reason
    assert "demo tables are required but draw their own items and can never show white toy" in g.reason
    assert [r["scope"].split(";")[1].split(",")[0].strip() for r in g.outputs["twin_eval"]] == ["stationary tables"]
    assert "white toy" not in KINDS.keys()


def test_a_case_builds_its_table_with_the_recipe(monkeypatch):
    """run_case (what a worker process runs) enters scene_kinds itself."""
    from roplay.factory.planner.skill import planner_manifest
    from roplay.sim.tabletop import KINDS

    got = {}

    def run_student_case(m, impl, case, **kw):
        got["kinds_inside"] = "white toy" in KINDS.keys()
        res = {"seed": case[0], "item": case[1], "kind": "white toy", "ok": True, "label": "ok", "setup": None,
               "safety_refusal": None, "monitor": {"ticks": 5}, "receipt": {"status": "done", "say": ""}}
        return res, {}, {"receipt": {"data": {"played_s": 3.0}}}

    monkeypatch.setattr(pgate, "run_student_case", run_student_case)
    m = planner_manifest("planner_pick_toy", "pick").model_dump(mode="json")
    row = pgate.run_case(m, (1000, "white_toy_0"), "stationary", ["white toy"], recipe=RECIPE)
    assert got["kinds_inside"] and row["outcome"] == pgate.SUCCESS and "white toy" not in KINDS.keys()


def test_sim_build_puts_a_measured_body_on_a_table_kind_that_draws_it():
    assert T.table_kind("demo").draws_task_kinds is False and T.DRAWN_TABLES == "stationary"
    with pytest.raises(ValueError, match="tables 'attic'"):
        T.table_kind("attic")


# --- the stationary kind ------------------------------------------------------------------------------------
SEEDS = range(1000, 1008)


@pytest.fixture(scope="module")
def stationary():
    twin()
    return {s: T.tables_for(s, "stationary", TASK_KINDS) for s in SEEDS}


def test_stationary_tables_are_the_demo_recipe_at_a_drawn_stance(stationary):
    from roplay.sim.coverage import coverage
    from roplay.sim.grasp_bench import DEMO, N_ITEMS, SIZE_JITTER, WORK_X, WORK_Y, stationary_table
    from roplay.sim.tabletop import ITEM_U, KINDS, load

    demo, rg = load(DEMO), coverage().ranges
    nears = []
    for seed, (meas, start, arms) in stationary.items():
        t, b = meas.table, meas.bin
        assert arms == ["right"] and start == T.stance_for("demo")[0]  # the real crouch
        assert t.near_x in rg["near_x_m"] and math.degrees(t.yaw) in rg["table_yaw_deg"] and t.height in rg["table_height_m"]
        assert (t.depth, t.length) == (demo.table.depth, demo.table.length)
        # the bin: the real one, where the real one is for the robot, standing on the table
        assert (b.x, b.y, b.size) == (demo.bin.x, demo.bin.y, demo.bin.size) and b.z == t.height and b.yaw == t.yaw
        hx, hy = b.size[0] / 2, b.size[1] / 2
        c, s = math.cos(b.yaw), math.sin(b.yaw)
        assert all(t.contains(b.x + c * u - s * v, b.y + s * u + c * v) for u in (-hx, hx) for v in (-hy, hy))
        # the items: the task's kinds, in the demo work area as the robot sees it, on the table
        assert 1 <= len(meas.items) <= N_ITEMS[1] and {i.kind for i in meas.items} <= set(TASK_KINDS)
        for i in meas.items:
            assert demo.table.near_x + WORK_X[0] <= i.x <= demo.table.near_x + WORK_X[1] and WORK_Y[0] <= i.y <= WORK_Y[1]
            assert t.contains(i.x, i.y) and t.to_table(i.x, i.y)[0] + t.depth / 2 >= ITEM_U[0] - 1e-9
            nominal = KINDS[i.kind][1]
            assert all(SIZE_JITTER[0] - 1e-9 <= d / n <= SIZE_JITTER[1] + 1e-9 for d, n in zip(i.dims, nominal))
        nears.append(t.near_x)
    assert max(nears) - min(nears) > 0.15  # the stance really varies over the seeds
    again = stationary_table(1003, T.stance_for("stationary")[0], TASK_KINDS)
    assert again == stationary[1003][0]  # deterministic per seed


def test_nothing_starts_in_contact_on_a_stationary_table(stationary):
    """In the twin, at the start pose: every arm and gripper part is clear of every item and of the bin, and the
    items are clear of the bin and of each other (the random kind's three faults, measured the same way)."""
    import mujoco
    import numpy as np

    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import to_scene

    CLEAR_M = 0.02  # the rehearsal gate's own world gap: nothing may start closer to the arm than it may pass
    for seed in list(SEEDS)[:4]:
        meas, start, _ = stationary[seed]
        r = SimRobot(scene=to_scene(meas), start_joints=start, sensor_noise=False)
        m, d = r.m, r.d
        name = lambda g: m.body(m.geom_bodyid[g]).name  # noqa: E731
        coll = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
        arm = [g for g in coll if name(g).startswith(("arm_", "gripper_"))]
        things = {n: [g for g in coll if name(g) == n] for n in [i.name for i in meas.items]}
        things["bin"] = [g for g in coll if name(g).startswith("bin")]
        assert things["bin"] and all(things.values()), (seed, {k: len(v) for k, v in things.items()})
        ft = np.zeros(6)

        def gap(ga, gb):
            return min(mujoco.mj_geomDistance(m, d, a, b, 0.5, ft) for a in ga for b in gb)

        for n, gs in things.items():
            assert gap(arm, gs) > CLEAR_M, (seed, n, gap(arm, gs))
        items = [i.name for i in meas.items]
        for k, a in enumerate(items):
            assert gap(things[a], things["bin"]) > 0.0, (seed, a, "bin")
            for b in items[k + 1:]:
                assert gap(things[a], things[b]) > 0.0, (seed, a, b)
