"""The factory runner with stub stages (roplay/factory): dry run end to end, a failing gate stops the
job with its reason, resume skips passed stages and re-runs after an input change, the human_data
route stops at "needs human demos". All in a tmp dir; no sim, no training."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from roplay.factory import STAGE_ORDER, FactoryError, Runner, Stage, StageResult, TaskSpec, create_job, open_job
from roplay.factory.stubs import HumanDemosNeeded, StubEvidence, StubGate, StubSimTeacher, StubStudent

REPO = Path(__file__).resolve().parents[1]


def spec(**kw) -> TaskSpec:
    d = {"task_id": "stack_cups", "request": "stack these cups", "items": ["paper cup"],
         "success_check": "every cup in one stack, upright", "route": "sim",
         "route_reason": "rigid cups, pick and place"}
    d.update(kw)
    return TaskSpec.model_validate(d)


def events(job, name=None):
    return [e for e in job.read_log() if name is None or e["event"] == name]


def edit_spec(job, **kw):
    s = json.loads((job.dir / "spec.json").read_text())
    s.update(kw)
    (job.dir / "spec.json").write_text(json.dumps(s))
    return open_job(job.dir)


def test_dry_run_passes_end_to_end(tmp_path):
    job = create_job(spec(), root=tmp_path, job_id="j1")
    s = Runner(job).run()
    assert s["state"] == "done" and s["stopped_at"] is None
    assert [r["stage"] for r in s["stages"]] == list(STAGE_ORDER)
    assert all(r["state"] == "pass" and r["stub"] for r in s["stages"])
    assert s["stubs"] == list(STAGE_ORDER)  # every stage is clearly a stub
    # layout: spec, a folder per stage with its result, the log
    assert (job.dir / "spec.json").is_file() and (job.dir / "log.jsonl").is_file()
    for i, name in enumerate(STAGE_ORDER, 1):
        d = job.dir / "stages" / f"{i:02d}_{name}"
        assert (d / "result.json").is_file()
        assert "STUB" in (d / "stub_output.json").read_text()
    would = json.loads((job.stage_dir("register") / "would_register.json").read_text())
    assert would["name"] == "stack_cups" and would["words"] == "stack these cups" and "STUB" in would["note"]
    assert [e["stage"] for e in events(job, "stage_end")] == list(STAGE_ORDER)
    assert not (job.dir / "run.lock").exists()


def test_failing_gate_stops_with_reason(tmp_path):
    why = "student 3/20 on the twin seeds, teacher 15/20"
    job = create_job(spec(stage_options={"gate": {"fail": why}}), root=tmp_path, job_id="j2")
    s = Runner(job).run()
    assert s["state"] == "failed" and s["stopped_at"] == "gate" and why in s["reason"]
    st = {r["stage"]: r["state"] for r in s["stages"]}
    assert st["student"] == "pass" and st["gate"] == "fail" and st["register"] == "pending"
    assert job.result("register") is None
    stop = events(job, "job_stop")[-1]
    assert stop["stage"] == "gate" and stop["state"] == "failed" and why in stop["reason"]
    assert any(e.get("stage") == "gate" and e.get("verdict") == "fail" and why in e["reason"]
               for e in events(job, "stage_end"))
    # status from a fresh process view says the same
    assert Runner(open_job(job.dir)).status()["reason"] == s["reason"]


def test_crash_is_a_failed_gate(tmp_path):
    class Boom(StubSimTeacher):
        def run(self, job):
            raise RuntimeError("sim exploded")

    job = create_job(spec(), root=tmp_path, job_id="j3")
    s = Runner(job, {"teacher": Boom}).run()
    assert s["state"] == "failed" and s["stopped_at"] == "teacher" and "sim exploded" in s["reason"]
    assert events(job, "stage_error")[0]["stage"] == "teacher"


def test_resume_skips_passed_and_reruns_after_input_change(tmp_path):
    job = create_job(spec(stage_options={"gate": {"fail": "not yet"}}), root=tmp_path, job_id="j4")
    assert Runner(job).run()["state"] == "failed"
    n0 = len(job.read_log())

    # fix the gate's input (its options): the stages before it are skipped, the gate and register run
    job = edit_spec(job, stage_options={})
    s = Runner(job).run()
    assert s["state"] == "done"
    new = job.read_log()[n0:]
    skipped = [e["stage"] for e in new if e["event"] == "stage_skip"]
    ran = [e["stage"] for e in new if e["event"] == "stage_end"]
    assert skipped == ["intake", "evidence", "sim_build", "teacher", "student"]
    assert ran == ["gate", "register"]

    # nothing changed: everything is skipped
    n1 = len(job.read_log())
    Runner(job).run()
    assert [e["event"] for e in job.read_log()[n1:] if e["event"].startswith("stage_")] == ["stage_skip"] * 7

    # an input change in the middle (the student's options) re-runs it and what follows from its outputs
    job = edit_spec(job, stage_options={"student": {"lr": 1e-4}})
    assert Runner(job).status()["state"] == "in_progress"  # student is stale
    n2 = len(job.read_log())
    assert Runner(job).run()["state"] == "done"
    ran = [e["stage"] for e in job.read_log()[n2:] if e["event"] == "stage_end"]
    assert ran == ["student", "gate", "register"]

    # a real stage swapped in for a stub re-runs that slot (the implementation is an input)
    class Teacher2(StubSimTeacher):
        stub = False

    n3 = len(job.read_log())
    assert Runner(job, {"teacher": Teacher2}).run()["state"] == "done"
    assert "teacher" in [e["stage"] for e in job.read_log()[n3:] if e["event"] == "stage_end"]

    # the request itself changed: every stage re-runs
    job = edit_spec(job, request="stack these cups three high")
    n4 = len(job.read_log())
    Runner(job).run()
    assert [e["stage"] for e in job.read_log()[n4:] if e["event"] == "stage_end"] == list(STAGE_ORDER)


def test_single_stage(tmp_path):
    job = create_job(spec(), root=tmp_path, job_id="j5")
    s = Runner(job).run(only="evidence")  # its need (intake) has not passed
    assert s["state"] == "new" and job.result("evidence") is None
    assert "needs ['intake']" in events(job, "job_stop")[-1]["reason"]
    Runner(job).run()
    t = job.result("gate").finished_at
    s = Runner(job).run(only="gate")  # re-runs just that stage
    assert job.result("gate").finished_at != t
    assert [e["stage"] for e in events(job, "stage_end")][-1] == "gate" and s["state"] == "done"
    with pytest.raises(FactoryError):
        Runner(job).run(only="nope")


@pytest.mark.parametrize("changed_outputs", [False, True])
def test_stale_evidence_blocks_indirect_dependents_until_resume(tmp_path, changed_outputs):
    evidence = tmp_path / "take.json"
    evidence.write_text("original take")

    class ExternalEvidence(StubEvidence):
        reads = 0

        def extra_inputs(self, job):
            self.reads += 1
            return {"take": evidence.read_text()}

    stages = {"evidence": ExternalEvidence}
    job = create_job(spec(), root=tmp_path, job_id="freshness")
    assert Runner(job, stages).run()["state"] == "done"
    before = {name: job.result(name).outputs_hash for name in STAGE_ORDER}

    evidence.write_text("updated take")
    if changed_outputs:
        job = edit_spec(job, stage_options={"evidence": {"takes": 2}})
    runner = Runner(job, stages)
    status = runner.status()
    assert status["state"] == "in_progress" and status["stopped_at"] == "evidence"
    assert [row["state"] for row in status["stages"]] == ["pass"] + ["stale"] * (len(STAGE_ORDER) - 1)
    assert runner.stage("evidence").reads == 1

    end_count = len(events(job, "stage_end"))
    assert runner.run(only="gate")["stopped_at"] == "evidence"
    assert len(events(job, "stage_end")) == end_count
    assert "gate needs ['student'] re-run first" in events(job, "job_stop")[-1]["reason"]

    assert runner.run()["state"] == "done"
    rerun = [event["stage"] for event in events(job, "stage_end")[end_count:]]
    assert rerun == (["evidence", "sim_build"] if changed_outputs else ["evidence"])
    assert (job.result("evidence").outputs_hash != before["evidence"]) == changed_outputs
    assert job.result("register").outputs_hash == before["register"]


def test_human_data_route_stops_at_needs_human_demos(tmp_path):
    job = create_job(spec(task_id="feed_rice", request="feed me rice with chopsticks", items=["chopsticks", "rice bowl"],
                          success_check="rice reaches the mouth, nothing spilled", route="human_data",
                          route_reason="food, a held tool, near a person", safety_review=True,
                          human_demos_wanted=50), root=tmp_path, job_id="j6")
    s = Runner(job).run()
    assert s["state"] == "needs_human_demos" and s["stopped_at"] == "teacher"
    assert s["needs"]["how_many"] == 50 and s["needs"]["safety_review_by_a_person"] is True
    assert "feed me rice" in s["needs"]["what"] and "near a person" in s["needs"]["why_not_sim"]
    assert (job.stage_dir("teacher") / "needs.json").is_file()
    ran = [e["stage"] for e in events(job, "stage_end")]
    assert ran == ["intake", "evidence", "sim_build", "teacher"]  # sim for reach / transport; no sim teacher
    assert events(job, "job_stop")[-1]["state"] == "needs_human_demos"
    # a sim teacher is refused on this route
    with pytest.raises(FactoryError, match="does not run on the 'human_data' route"):
        Runner(job, {"teacher": StubSimTeacher}).run(only="teacher")
    assert job.result("teacher").verdict == "needs_human"
    # a file that is not a recording changes nothing: the real teacher slot checks what it is given
    (job.stage_dir("teacher") / "demos" / "ep0.json").write_text("{}")
    assert Runner(job).run()["state"] == "needs_human_demos"
    # the stub stages (no checks): demos arrive, the job resumes at the teacher slot and goes on
    stubs = {"teacher": HumanDemosNeeded, "student": StubStudent, "gate": StubGate}
    s3 = Runner(job, stubs).run()
    assert s3["state"] == "done"
    assert "1 demo file" in job.result("teacher").reason


def test_spec_checks():
    with pytest.raises(ValidationError):
        spec(route_reason="  ")
    with pytest.raises(ValidationError):
        spec(route="teleop")
    with pytest.raises(ValidationError):
        spec(items=[])
    with pytest.raises(ValidationError):
        spec(unknown_field=1)


def test_stage_slots_checked(tmp_path):
    class Wrong(Stage):
        name = "student"
        needs = ("gate",)  # comes after it

        def run(self, job):
            return StageResult(verdict="pass", reason="x")

    job = create_job(spec(), root=tmp_path, job_id="j7")
    with pytest.raises(FactoryError):
        Runner(job, {"teacher": Wrong})  # wrong slot
    with pytest.raises(ValueError):
        Runner(job, {"student": Wrong})  # needs a later stage


def test_cli(tmp_path):
    cli = [sys.executable, str(REPO / "scripts/factory/job.py"), "--root", str(tmp_path)]
    p = subprocess.run(cli + ["new", str(REPO / "scripts/factory/example_stack_cups.json"), "--id", "c1"],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    p = subprocess.run(cli + ["run", "c1"], capture_output=True, text=True)
    assert p.returncode == 0 and "[done]" in p.stdout and "STUB" in p.stdout, p.stdout + p.stderr
    p = subprocess.run(cli + ["status", "c1", "--json"], capture_output=True, text=True)
    assert json.loads(p.stdout)["state"] == "done"
