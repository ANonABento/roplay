"""The factory gate in the twin (slow): a factory job records 2 teacher episodes, then the gate scores two test-only
policies on the same 2 demo-table cases through the skill registry.

- replay (a manifest path; plays the teacher's recorded actions back through SkillRegistry.run + the guard) passes,
  ends where the teacher ended, and reuses the job's teacher episodes as the baseline (no second teacher run);
- do-nothing (a registry name; holds still, then claims "done", ok) fails with a plain reason: the gate judges the
  twin's state, not the policy's receipt.
Demo tables, seeds 13 and 14, first item each (can_0, cube_0: both teacher successes on 12-07). ~1-3 min here.
"""

import json

import pytest
import yaml

from roplay.factory import Runner, TaskSpec, create_job
from roplay.factory.job import Job

pytestmark = pytest.mark.slow

SEED0 = 13
STAGES = {"teacher": "roplay.factory.episodes.teacher:PlannerTeacher", "gate": "roplay.factory.gate:GateStage"}


def _write(path, m):
    path.write_text(yaml.safe_dump(m.model_dump(mode="json", exclude_none=True), sort_keys=False))
    return path


@pytest.fixture(scope="module")
def job(tmp_path_factory):
    from roplay.factory.gate import student_manifest

    root = tmp_path_factory.mktemp("factory")
    spec = TaskSpec.model_validate({
        "task_id": "pick_bin", "request": "put the item in the bin", "items": ["any"],
        "success_check": "the item is in the bin, nothing else moved", "route": "sim", "route_reason": "rigid items",
        "stage_options": {
            "teacher": {"episodes": 2, "seed0": SEED0, "items_per_seed": 1, "cameras": False, "min_success": 0.0},
            "gate": {"seeds": f"{SEED0}-{SEED0 + 1}", "items_per_seed": 1}}})
    j = create_job(spec, root=root, job_id="j")
    ds = j.stage_dir("teacher") / "dataset"
    man = _write(root / "replay_teacher.yaml",
                 student_manifest("replay_teacher", "roplay.factory.gate_policies:ReplayPolicy", weights=str(ds),
                                  timeout_s=300))
    reg = root / "skills"
    reg.mkdir()
    _write(reg / "do_nothing.yaml", student_manifest("do_nothing", "roplay.factory.gate_policies:DoNothingPolicy"))
    spec.stage_options["gate"]["skill"] = str(man)
    (j.dir / "spec.json").write_text(spec.model_dump_json(indent=1))
    return Job(j.dir), reg


def test_replay_of_the_teacher_passes_the_gate(job):
    j, _ = job
    st = Runner(j, stages=STAGES).run()
    rows = {r["stage"]: r for r in st["stages"]}
    assert rows["teacher"]["state"] == "pass", st
    r = j.result("gate")
    print(r.reason)
    assert rows["gate"]["state"] == "pass" and not rows["gate"]["stub"], r.reason
    o = r.outputs
    assert o["n"] == 2 and o["teacher"]["ok"] == 2 and o["student"]["ok"] == 2 and o["safety_refusals"] == 0
    assert all(s.startswith("teacher dataset") for s in o["teacher_sources"]), o  # reused, not run again
    assert not (j.stage_dir("gate") / "baseline.jsonl").exists()
    rep = json.loads((j.stage_dir("gate") / "report.json").read_text())
    print(rep["item_end_gap_m"])
    assert all(g < 0.02 for g in rep["item_end_gap_m"].values()), rep["item_end_gap_m"]
    assert r.reason.startswith("PASS") and "student 2/2" in r.reason and "teacher 2/2" in r.reason
    # the student's runs are kept as episodes in the dataset format
    from roplay.factory.episodes.dataset import EpisodeDataset

    d = EpisodeDataset(j.stage_dir("gate") / "student_episodes")
    assert len(d) == 2 and all(e["ok"] for e in d.episodes)
    assert d.load(0, images=False)["observation.state"].shape[1] == 21


def test_do_nothing_fails_the_gate_with_a_clear_reason(job):
    j, reg = job
    if j.result("teacher") is None:
        pytest.skip("needs the replay test's job (run the module)")
    spec = j.spec.model_copy(deep=True)
    spec.stage_options["gate"].update({"skill": "do_nothing", "registry": str(reg)})
    (j.dir / "spec.json").write_text(spec.model_dump_json(indent=1))
    j = Job(j.dir)
    Runner(j, stages=STAGES).run(only="gate")
    r = j.result("gate")
    print(r.reason)
    assert r.verdict == "fail"
    assert r.reason.startswith("FAIL: the student reached 0.00") and "student 0/2" in r.reason and "teacher 2/2" in r.reason
    rep = json.loads((j.stage_dir("gate") / "report.json").read_text())
    assert rep["claimed_ok"] == 2  # it said "done" both times; the state check said no
    cases = [json.loads(x) for x in (j.stage_dir("gate") / "cases.jsonl").read_text().splitlines()]
    assert all(c["student"]["label"] == "not in the bin" and c["student"]["receipt"]["status"] == "done" for c in cases)
