"""The planner route in the twin (slow): two real jobs, every stage real but intake, through to `done`.

Job 1 registers the planner for `pick`, job 2 for `place`; each records one teacher episode (demo table seed 14),
writes the planner up as the skill without training, and gates it on one held-out demo table (seed 13, can_0: a
planner success on 12-07 and 12-09) through SkillRegistry.run and its guard, then registers it in a tmp registry.
The same manifests are then loaded from that registry folder and called by name, one after the other, in a fresh
twin: the path system 2 would use. ~2 min here with the reach map built. (The jobs require demo tables only: one
case is no measure of the stationary kind, which a job requires by default.)
"""

import json

import pytest

from roplay.factory import Runner, TaskSpec, create_job

pytestmark = pytest.mark.slow

TEACHER_SEED, GATE_SEED, ITEM = 14, 13, "can_0"


def take(name):
    steps = [{"action": "pick", "item": "red can", "target": "", "hand": "right", "start_s": 0.0, "end_s": 0.5},
             {"action": "place", "item": "red can", "target": "grey tub", "hand": "right", "start_s": 0.5, "end_s": 1.0}]
    return {"take": {"name": name, "success": True, "steps": steps}, "picks": [{"reach_s": 0.4, "grasp_s": 0.6}]}


@pytest.fixture(scope="module")
def jobs(tmp_path_factory):
    pytest.importorskip("mujoco")
    from roplay.sim.g2_model import G2_SRC

    if not G2_SRC.exists():
        pytest.skip("third_party/genie_sim_robot_model not cloned")
    root = tmp_path_factory.mktemp("factory")
    specs = root / "specs"
    specs.mkdir()
    for i in range(3):
        (specs / f"clip{i}.json").write_text(json.dumps(take(f"clip{i}")))
    out = {}
    for task in ("pick", "place"):
        spec = TaskSpec.model_validate({
            "task_id": f"planner_{task}", "request": f"{task} the can", "items": ["can", "cube"],
            "success_check": "the twin's state check for the task", "route": "planner",
            "route_reason": "rigid pick and place: the planner does it",
            "stage_options": {
                "evidence": {"specs": str(specs), "allow_unseen": ["cube"]},
                "sim_build": {"seeds": 1},
                "teacher": {"episodes": 1, "seed0": TEACHER_SEED, "items_per_seed": 1, "cameras": False, "min_success": 0.0},
                "student": {"task": task},
                "gate": {"tables": ["demo"], "required": ["demo"], "seeds": str(GATE_SEED), "min_cases": 1},
                "register": {"registry": str(root / "skills")}}})
        job = create_job(spec, root=root / "jobs", job_id=f"j_{task}")
        out[task] = (job, Runner(job).run())  # the route's own pipeline: no --impl needed
    return root, out


def test_both_jobs_run_to_done_with_real_stages(jobs):
    _, out = jobs
    for task, (job, st) in out.items():
        assert st["state"] == "done", (task, st["reason"])
        assert st["stubs"] == ["intake"]
        g = job.result("gate")
        d = g.outputs["tables"]["demo"]
        assert (d["ok"], d["n"], d["refusals"], d["stops"], d["failures"]) == (1, 1, 0, 0, 0), g.reason
        assert d["by_kind"] == {"can": d["by_kind"]["can"]} and d["by_kind"]["can"]["ok"] == 1
        assert d["mean_run_s"] > 5.0 and "PASS" in g.reason
        row = json.loads((job.stage_dir("gate") / "cases.jsonl").read_text().splitlines()[0])
        # through the registry: the guard saw every tick, under the cap, and refused none
        assert row["monitor"]["ticks"] > 500 and row["monitor"]["refused"] is None
        assert row["monitor"]["top_speed_rad_s"] <= row["monitor"]["cap_rad_s"] == 0.3
        assert row["judge"]["ok"] and row["receipt"]["status"] == "done" and row["rehearsal"]["grip"]
        assert Runner.for_job(job).status()["state"] == "done"
    pick_row = json.loads((out["pick"][0].stage_dir("gate") / "cases.jsonl").read_text().splitlines()[0])
    place_row = json.loads((out["place"][0].stage_dir("gate") / "cases.jsonl").read_text().splitlines()[0])
    assert pick_row["judge"]["held"] and pick_row["judge"]["rise_m"] > 0.03 and pick_row["setup"] is None
    assert place_row["judge"]["in_bin"] and place_row["setup"]["ok"] and place_row["setup"]["task"] == "pick"
    # the teacher's episode is kept (evidence, a dataset), and nothing was trained on it
    assert (out["pick"][0].stage_dir("teacher") / "dataset" / "meta" / "episodes.jsonl").is_file()
    assert out["pick"][0].result("student").outputs["trained"] is False


def test_gate_seed_the_teacher_recorded_is_refused(jobs):
    root, out = jobs
    job, _ = out["pick"]
    sp = json.loads((job.dir / "spec.json").read_text())
    sp["stage_options"]["gate"]["seeds"] = str(TEACHER_SEED)
    sp["stage_options"]["register"]["registry"] = str(root / "elsewhere")
    j2 = create_job(TaskSpec.model_validate({**sp, "task_id": "planner_pick_again"}), root=root / "jobs", job_id="j_again")
    st = Runner(j2).run()
    assert st["state"] == "failed" and st["stopped_at"] == "gate" and f"demo table seeds {TEACHER_SEED}" in st["reason"]
    assert not (root / "elsewhere").exists()


def test_registered_skills_run_by_name_from_the_registry_folder(jobs):
    """What system 2 would do: load the folder, call pick then place by name with the look's scene."""
    from roplay.factory.episodes.check import item_poses, judge_held, judge_state
    from roplay.factory.episodes.teacher import tables_for
    from roplay.factory.gate import truth_object
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import to_scene
    from roplay.skills.registry import SkillRegistry

    root, _ = jobs
    reg = SkillRegistry.load(root / "skills")
    assert reg.names() == ["planner_pick", "planner_place"] and not reg.loaded("planner_pick")
    for name in reg.names():
        v = reg.manifest(name).verified_embodiments["agibot_g2_omnipicker"]
        assert v.real_ok is False and v.real == [] and (v.twin_eval[0].successes, v.twin_eval[0].n) == (1, 1)
        assert "demo tables, held-out seeds 13" in v.twin_eval[0].scope
    assert set(reg.tool_specs("agibot_g2_omnipicker")) == {"planner_pick", "planner_place"}
    meas, start, _ = tables_for(GATE_SEED, "demo")
    r = SimRobot(scene=to_scene(meas), start_joints=start, sensor_noise=False)
    world0 = item_poses(r)
    obj = {"item": truth_object(r, next(i for i in r.scene.items if i.name == ITEM))}
    settle = lambda: r._step(int(round(0.3 / r.m.opt.timestep)))  # noqa: E731
    rc = reg.run("planner_pick", r, obj, {"item": ITEM}, scene=meas)
    settle()
    assert rc.ok and rc.data["holding"] == ITEM and judge_held(r, ITEM, world0)["ok"], rc.say
    rc = reg.run("planner_place", r, obj, {"item": ITEM}, scene=meas, holding=rc.data["holding"])
    settle()
    assert rc.ok and rc.data["holding"] is None and judge_state(r, ITEM, world0)["ok"], rc.say
    assert not r.health() and rc.data["monitor"]["refused"] is None
