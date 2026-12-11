"""The stage runner: runs a job's stages in order, resumable, stopping at the first gate that is not a pass.

Generalises Vid2Sim V3's loop (`roplay/vid2sim/proposer.py` + `regress.py`): a result is reused only
while what it was made from is unchanged (there: package hash + code state; here: an input hash per
stage), every step is appended to a JSONL log, and a gate decides whether the job goes on.

A stage's input hash covers: its slot, its implementation ("module:Class") and `version`, the spec's
core (request, items, success check, route), the spec's `stage_options` for it, the outputs hash of
every stage in its `needs`, and its `extra_inputs(job)`. So:
- re-running skips a stage whose recorded result passed with the same input hash;
- editing the spec, a stage's options, swapping a stub for a real stage or bumping its version re-runs
  that stage, and later stages re-run only if its outputs (JSON + listed files) came out different.
  Until it is re-run, results that depend on it are stale, even through intermediate stages.

Routes: PIPELINES gives each route its stage per slot. On `human_data` there is no sim teacher: the teacher
slot checks teleop recordings and stops the job at "needs human demos" until enough good ones are there, the
student slot writes the RLDX-1.1 training job and waits for its checkpoint, and the gate is the learned skill's
(roplay/factory/teleop/; `HumanDemosNeeded` in stubs.py is the stub of that teacher slot). On `planner` nothing is
trained: the planner is the teacher, the student slot writes it up as the skill, and the gate and the
register stage are real (roplay/factory/planner/). The runner also refuses to run any stage on a route it
does not declare in `routes`.

A job remembers the implementations it ran with: every run logs them (the "run" event), `last_impls(job)`
reads them back, and `Runner.for_job(job)` builds the runner with them. Asked with the route's default
pipeline instead, a job that ran real stages would read as stale (its input hashes name the implementation).

    from roplay.factory import create_job, Runner, load_spec
    job = create_job(load_spec("stack_cups.json"), root="/tmp/factory")
    st = Runner(job).run()             # resume / run to the end or the first stop
    st = Runner(job).run(only="gate")  # one stage (re-runs it; its needs must be passed and current)
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Optional

from roplay.factory.job import Job, now
from roplay.factory.stage import STAGE_ORDER, Stage, StageResult, check_stage
from roplay.models.registry import Target, resolve_target

_S = "roplay.factory.stubs:"
_COMMON = {"intake": _S + "StubIntake", "evidence": _S + "StubEvidence", "sim_build": _S + "StubSimBuild",
           "student": _S + "StubStudent", "gate": _S + "StubGate", "register": _S + "StubRegister"}
# route -> slot -> Stage class ("module:Class" or the class). Real stages replace stubs here (or per run
# through Runner(stages=...) / the CLI's --stage slot=module:Class).
PIPELINES: Dict[str, Dict[str, Target]] = {
    "sim": {**_COMMON, "teacher": _S + "StubSimTeacher"},
}
_T = "roplay.factory.teleop.stages:"
PIPELINES["human_data"] = {**_COMMON, "teacher": _T + "TeleopDemos", "student": _T + "RldxTrainJob",
                           "gate": _T + "LearnedGate"}

_P = "roplay.factory.planner."
PIPELINES["planner"] = {
    "intake": _S + "StubIntake", "evidence": "roplay.factory.evidence:TakesEvidence",
    "sim_build": "roplay.factory.sim_build:TwinSimBuild", "teacher": "roplay.factory.episodes.teacher:PlannerTeacher",
    "student": _P + "stages:PlannerSkillStage", "gate": _P + "gate:PlannerGate", "register": _P + "stages:RegisterSkill"}

_G = "roplay.factory.gesture."
PIPELINES["gesture"] = {
    "intake": _S + "StubIntake", "evidence": _G + "stages:PoseEvidence", "sim_build": _G + "stages:GestureWorlds",
    "teacher": _G + "stages:RetargetTeacher", "student": _G + "stages:GestureSkillStage",
    "gate": _G + "gate:GestureGate", "register": _P + "stages:RegisterSkill"}

JOB_STATES = ("new", "in_progress", "failed", "needs_human_demos", "done")
RUN_EVENT = "run"  # the log event that records which implementations a run used


class FactoryError(RuntimeError):
    pass


def _h(obj: Any) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _file_hash(p: Path) -> str:
    h = hashlib.sha1()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def last_impls(job: Job, log: Optional[List[Dict[str, Any]]] = None) -> Dict[str, str]:
    """slot -> "module:Class" the job was last run with: its log's last run event, else (a log without one) what
    its recorded results name. Empty for a job that never ran: the route's pipeline then."""
    for e in reversed(job.read_log() if log is None else log):
        if e.get("event") == RUN_EVENT and isinstance(e.get("impls"), dict):
            return {str(k): str(v) for k, v in e["impls"].items()}
    return {n: r.impl for n in STAGE_ORDER if (r := job.result(n)) is not None and r.impl}


class _StageCheck(NamedTuple):
    result: Optional[StageResult]
    inputs_hash: Optional[str]
    blocked: List[str]

    @property
    def state(self) -> str:
        if self.result is None:
            return "pending"
        if self.inputs_hash is None or self.result.inputs_hash != self.inputs_hash:
            return "stale"
        return self.result.verdict


class Runner:
    @classmethod
    def for_job(cls, job: Job, stages: Optional[Mapping[str, Target]] = None,
                log: Optional[List[Dict[str, Any]]] = None) -> "Runner":
        """The runner with the implementations the job was last run with; `stages` override them slot by slot."""
        return cls(job, {**last_impls(job, log), **(stages or {})})

    def __init__(self, job: Job, stages: Optional[Mapping[str, Target]] = None):
        """stages: slot -> Stage class (or "module:Class") overriding the route's pipeline."""
        self.job = job
        table = {**PIPELINES[job.spec.route], **(stages or {})}
        self.stages: List[Stage] = []
        for slot in STAGE_ORDER:
            cls = resolve_target(table[slot])
            st = cls() if isinstance(cls, type) else cls
            if st.name != slot:
                raise FactoryError(f"{type(st).__name__} is the {st.name!r} stage, put in the {slot!r} slot")
            check_stage(st)
            self.stages.append(st)

    def stage(self, name: str) -> Stage:
        for st in self.stages:
            if st.name == name:
                return st
        raise FactoryError(f"no stage {name!r}; stages: {list(STAGE_ORDER)}")

    # --- hashes ---
    def _check(self, st: Stage, checked: Dict[str, _StageCheck]) -> _StageCheck:
        """Check prerequisites first, reading each stage once per pass over the job."""
        if st.name not in checked:
            deps = {name: self._check(self.stage(name), checked) for name in st.needs}
            blocked = [name for name, dep in deps.items() if dep.state != "pass"]
            h = None
            if not blocked:
                ups = {name: dep.result.outputs_hash for name, dep in deps.items() if dep.result is not None}
                h = _h({"stage": st.name, "impl": st.impl(), "version": st.version, "spec": self.job.spec.core(),
                        "options": self.job.options(st.name), "needs": ups, "extra": st.extra_inputs(self.job)})
            checked[st.name] = _StageCheck(self.job.result(st.name), h, blocked)
        return checked[st.name]

    def inputs_hash(self, st: Stage) -> Optional[str]:
        """None while a prerequisite lacks a current pass."""
        return self._check(st, {}).inputs_hash

    def outputs_hash(self, r: StageResult) -> str:
        d = self.job.stage_dir(r.stage)
        files = {}
        for f in r.files:
            p = d / f
            if not p.is_file():
                raise FactoryError(f"stage {r.stage} listed output file {f!r} but did not write it")
            files[f] = _file_hash(p)
        return _h({"outputs": r.outputs, "files": files})

    def is_current(self, st: Stage) -> bool:
        """Its recorded result passed and was made from today's inputs."""
        return self._check(st, {}).state == "pass"

    # --- running ---
    def _run_stage(self, st: Stage, h: str) -> StageResult:
        job = self.job
        if job.spec.route not in st.routes:
            raise FactoryError(f"stage {st.name} ({st.impl()}) does not run on the {job.spec.route!r} route")
        job.clear_result(st.name)
        job.log("stage_start", stage=st.name, impl=st.impl(), stub=st.stub, inputs_hash=h)
        t0, started = time.time(), now()
        try:
            r = st.run(job)
            if not isinstance(r, StageResult):
                raise TypeError(f"run() returned {type(r).__name__}, not a StageResult")
            r.stage, r.impl, r.stub, r.inputs_hash = st.name, st.impl(), st.stub, h
            r.outputs_hash = self.outputs_hash(r)
        except Exception as e:  # noqa: BLE001 -- a crash is a failed gate with its reason
            job.log("stage_error", stage=st.name, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:])
            r = StageResult(verdict="fail", reason=f"crash: {type(e).__name__}: {e}"[:300], stage=st.name,
                            impl=st.impl(), stub=st.stub, inputs_hash=h)
        r.started_at, r.finished_at, r.duration_s = started, now(), round(time.time() - t0, 3)
        job.write_result(r)
        job.log("stage_end", stage=st.name, verdict=r.verdict, reason=r.reason, stub=r.stub,
                inputs_hash=r.inputs_hash, outputs_hash=r.outputs_hash, duration_s=r.duration_s)
        return r

    def run(self, only: Optional[str] = None, force: bool = False) -> Dict[str, Any]:
        """Run to the end or the first stop; returns the status. only: run just that stage (always
        re-runs it). force: re-run every stage even if current."""
        job = self.job
        with _Lock(job.dir):
            job.log(RUN_EVENT, only=only, force=force, impls={st.name: st.impl() for st in self.stages})
            todo = [self.stage(only)] if only else self.stages
            checked: Dict[str, _StageCheck] = {}
            for st in todo:
                check = self._check(st, checked)
                h = check.inputs_hash
                if h is None:
                    missing = [n for n in check.blocked if (r := checked[n].result) is None or r.verdict != "pass"]
                    reason = (f"{st.name} needs {missing} passed first" if missing
                              else f"{st.name} needs {check.blocked} re-run first (their inputs changed)")
                    job.log("job_stop", stage=st.name, state="in_progress", reason=reason)
                    break
                if not only and not force and check.state == "pass":
                    job.log("stage_skip", stage=st.name, reason="passed before, inputs unchanged", inputs_hash=h)
                    continue
                r = self._run_stage(st, h)
                checked[st.name] = _StageCheck(r, h, [])
                if r.verdict != "pass":
                    state = "needs_human_demos" if r.verdict == "needs_human" else "failed"
                    job.log("job_stop", stage=st.name, state=state, reason=r.reason)
                    break
            s = self.status()
            job.log("run_end", state=s["state"], stopped_at=s["stopped_at"], reason=s["reason"])
            return s

    # --- status ---
    def status(self) -> Dict[str, Any]:
        job, rows = self.job, []
        state, stopped_at, reason, needs = "done", None, "", None
        checked: Dict[str, _StageCheck] = {}
        for st in self.stages:
            self._check(st, checked)
        has_results = any(check.result is not None for check in checked.values())
        for st in self.stages:
            check = checked[st.name]
            r, s = check.result, check.state
            rows.append({"stage": st.name, "state": s, "reason": r.reason if r else "", "stub": st.stub,
                         "impl": st.impl(), "finished_at": r.finished_at if r else "",
                         "duration_s": r.duration_s if r else None})
            if state == "done" and s != "pass":
                stopped_at, reason = st.name, (r.reason if r else "")
                if s == "fail":
                    state = "failed"
                elif s == "needs_human":
                    state, needs = "needs_human_demos", r.outputs.get("needs")
                else:
                    state = "in_progress" if has_results else "new"
                    reason = f"{st.name} is {s}: run the job to continue" + (f" (last: {r.reason})" if r else "")
        sp = job.spec
        return {"job_id": job.id, "dir": str(job.dir), "task_id": sp.task_id, "request": sp.request,
                "route": sp.route, "route_reason": sp.route_reason, "state": state, "stopped_at": stopped_at,
                "reason": reason, "needs": needs, "stubs": [r["stage"] for r in rows if r["stub"]], "stages": rows}


class _Lock:
    """One runner per job at a time (a lock file with the pid; a dead owner's lock is taken over)."""

    def __init__(self, d: Path):
        self.p = d / "run.lock"

    def __enter__(self):
        for _ in range(2):
            try:
                fd = os.open(self.p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                try:
                    pid = int(self.p.read_text().strip() or 0)
                    os.kill(pid, 0)
                except (ValueError, ProcessLookupError, FileNotFoundError):
                    self.p.unlink(missing_ok=True)  # stale: its runner is gone
                    continue
                except PermissionError:
                    pass
                raise FactoryError(f"job is being run by pid {pid} ({self.p})")
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return self
        raise FactoryError(f"could not take {self.p}")

    def __exit__(self, *exc):
        self.p.unlink(missing_ok=True)
        return False
