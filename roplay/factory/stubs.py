"""STUB stages: placeholders that do no real work, so the runner can be built and tested now.

Each one writes `stub_output.json` (marked "STUB") saying what the real stage will do, and passes its
gate, unless the spec's `stage_options[<stage>]["fail"]` holds a reason: then the gate fails with it
(how tests and dry runs exercise a stop). The real stages replace these slot by slot (see
`roplay/factory/runner.py` PIPELINES and docs/research/skill_factory_runner.md).

The one route rule that is not a stub: on the `human_data` route the teacher slot is
`HumanDemosNeeded`, never a sim teacher. It stops the job at "needs human demos" and writes what is
needed (`needs.json`) until demo files are put in its `demos/` folder.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from roplay.factory.stage import Stage, StageResult


def _write(job, name: str, fname: str, data: Dict[str, Any]) -> None:
    (job.stage_dir(name) / fname).write_text(json.dumps(data, indent=1, default=str))


class StubStage(Stage):
    stub = True
    does = ""  # what the real stage will do (written to its stub output)

    def stub_outputs(self, job) -> Dict[str, Any]:
        return {}

    def run(self, job) -> StageResult:
        opt = job.options(self.name)
        if opt.get("fail"):
            return StageResult(verdict="fail", reason=f"{opt['fail']} (stub gate set to fail by the spec)")
        out = {"stub": True, "options": opt, **self.stub_outputs(job)}
        _write(job, self.name, "stub_output.json", {"note": "STUB: no real work was done", "real_stage_will": self.does, **out})
        return StageResult(verdict="pass", reason="stub: passed without doing anything (stub_output.json says what the real stage will do)",
                           outputs=out, files=["stub_output.json"])


class StubIntake(StubStage):
    name = "intake"
    does = "take the request from the user or the cant_do log and check it can be built"

    def stub_outputs(self, job) -> Dict[str, Any]:
        s = job.spec
        return {"task_id": s.task_id, "route": s.route, "route_reason": s.route_reason, "items": s.items}


class StubEvidence(StubStage):
    name = "evidence"
    needs = ("intake",)
    does = "find Ray-Ban or web video of the task and run Vid2Sim for the object motion (the 'what')"


class StubSimBuild(StubStage):
    name = "sim_build"
    needs = ("intake", "evidence")
    does = "build the items' assets and the scene and check them against a real look"


class StubSimTeacher(StubStage):
    name = "teacher"
    needs = ("sim_build",)
    routes = frozenset({"sim", "planner"})
    does = "make teacher episodes in sim (the planner where it can do the task, else RL with video rewards)"


class StubStudent(StubStage):
    name = "student"
    needs = ("teacher",)
    does = "fine-tune a camera-only policy on the teacher's episodes (RLDX-1 first, pi0.5 as comparison)"


class StubGate(StubStage):
    name = "gate"
    needs = ("student",)
    does = "score the student on frozen twin seeds against the teacher (regress.py pattern), then queue real trials"


class StubRegister(StubStage):
    """Records what it would register; registering is roplay/skills/registry.py's (another agent's)."""

    name = "register"
    needs = ("intake", "student", "gate")
    does = "register the skill as a decider tool behind the motion gate (roplay/skills/registry.py)"

    def stub_outputs(self, job) -> Dict[str, Any]:
        s = job.spec
        would = {"name": s.task_id, "words": s.request, "items": s.items, "success_check": s.success_check,
                 "route": s.route, "safety_review": s.safety_review,
                 "student": (job.result("student").outputs if job.result("student") else None),
                 "gate": (job.result("gate").outputs if job.result("gate") else None),
                 "verified_embodiments": []}
        _write(job, self.name, "would_register.json", {"note": "STUB: nothing was registered", **would})
        return {"would_register": "would_register.json"}

    def run(self, job) -> StageResult:
        r = super().run(job)
        if r.verdict == "pass":
            r.files.append("would_register.json")
        return r


class HumanDemosNeeded(Stage):
    """The teacher slot on the human_data route: no sim teacher; the job waits for teleop demos.

    Not a stub in what it decides (no demos -> "needs_human" with what is needed); a stub in that it
    does not check the demos it finds (a real one will load and validate them)."""

    name = "teacher"
    needs = ("intake", "evidence", "sim_build")
    routes = frozenset({"human_data"})
    stub = True

    def _demos(self, job) -> List[str]:
        d = job.stage_dir(self.name) / "demos"
        d.mkdir(exist_ok=True)
        return sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file())

    def extra_inputs(self, job) -> Dict[str, Any]:
        d = job.stage_dir(self.name) / "demos"
        return {"demos": [(f, (d / f).stat().st_size) for f in self._demos(job)]}

    def needs_doc(self, job) -> Dict[str, Any]:
        s = job.spec
        return {"what": f"teleop demonstrations on the real robot of: {s.request}",
                "items": s.items,
                "each_demo_ends_with": s.success_check,
                "how_many": s.human_demos_wanted if s.human_demos_wanted else "not set in the spec",
                "why_not_sim": s.route_reason,
                "sim_is_for": "reach and transport only",
                "safety_review_by_a_person": s.safety_review,
                "put_demos_in": str(job.stage_dir(self.name) / "demos"),
                "then": "re-run the job; it resumes here"}

    def run(self, job) -> StageResult:
        demos = self._demos(job)
        if not demos:
            need = self.needs_doc(job)
            _write(job, self.name, "needs.json", need)
            return StageResult(verdict="needs_human",
                               reason=f"needs human demos: {need['what']} (route human_data: {job.spec.route_reason})",
                               outputs={"needs": need}, files=["needs.json"])
        return StageResult(verdict="pass", reason=f"stub: {len(demos)} demo file(s) found, not checked",
                           outputs={"demos": demos, "stub": True})
