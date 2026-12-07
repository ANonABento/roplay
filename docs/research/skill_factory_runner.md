# Factory runner

Phase 2 step 3 of `docs/handoffs/skill_factory.md`: the job spec and the stage runner, with stub stages.
No training, sim building or real stage yet. Code: `roplay/factory/`. CLI: `scripts/factory/job.py`.
Tests: `tests/test_factory.py`.

## The idea, taken from the Vid2Sim V3 loop
`roplay/vid2sim/proposer.py` + `regress.py` reuse a result only while what it was made from is
unchanged (package hash + code state), append every step to a JSONL log, and keep a change only if a
gate says so. The runner generalises that: every stage has an **input hash**, a recorded result is
reused only while that hash matches, every step goes to the job's `log.jsonl`, and a stage's gate
verdict decides whether the job goes on.

## Task spec (`roplay/factory/spec.py`)
`TaskSpec`: `task_id`, `request` (words), `items`, `success_check` (words; the gate makes it a
sim-state check), `route` (`sim` | `human_data`) and `route_reason` (required), `source`
(`user` | `cant_do`), `safety_review`, `human_demos_wanted`, `stage_options` (per-stage settings) and
`notes`. JSON or YAML. Example: `scripts/factory/example_stack_cups.json`.

## Layout (`roplay/factory/job.py`)
```
<root>/<job_id>/                  job_id = <task_id>_<UTC time> unless given
    spec.json                     the spec; edit it and re-run: only stages whose inputs changed re-run
    log.jsonl                     append-only: created, run, stage_start, stage_skip, stage_end,
                                  stage_error, job_stop, run_end (each with its UTC time "t")
    run.lock                      only while a runner is working on the job
    stages/01_intake/result.json  the stage's last StageResult
    stages/01_intake/...          the files the stage made
    stages/02_evidence/ 03_sim_build/ 04_teacher/ 05_student/ 06_gate/ 07_register/
```
The root is `--root`, else `$ROPLAY_FACTORY_ROOT`, else `$ROPLAY_DATA/factory` (the repo's data
convention), else `/data/roplay/factory` if `/data/roplay` exists, else `~/roplay_data/factory`. It is
never inside the repo.

## The Stage interface (`roplay/factory/stage.py`)
```python
class Stage:
    name: str                    # its slot: intake, evidence, sim_build, teacher, student, gate, register
    needs: tuple = ()            # earlier stages whose results it reads
    routes = {"sim", "human_data"}  # routes it may run on (the runner refuses others)
    version = "0"                # bump to re-run finished jobs after a behaviour change
    stub = False
    def extra_inputs(self, job) -> dict: ...   # other things the result depends on (hashed)
    def run(self, job) -> StageResult: ...

class StageResult(BaseModel):
    verdict: "pass" | "fail" | "needs_human"
    reason: str                  # plain words
    outputs: dict = {}           # small JSON outputs later stages read: job.result("x").outputs
    files: list[str] = []        # files made, relative to job.stage_dir(name) (content is hashed)
    # filled in by the runner: stage, impl, stub, inputs_hash, outputs_hash, times
```
A stage reads `job.spec`, `job.options(name)`, `job.result(<a need>)`, and writes into
`job.stage_dir(name)`. An exception in `run` is recorded as a failed gate with reason `crash: ...`
(the trace goes to the log).

## Runner (`roplay/factory/runner.py`)
- Input hash = slot + implementation (`module:Class`) + `version` + the spec's core (request, items,
  success check, route) + the stage's `stage_options` + the outputs hash of each stage in `needs` +
  `extra_inputs(job)`.
- `Runner(job).run()`: in order; skips a stage whose recorded result passed with the same input hash;
  otherwise runs it; stops at the first verdict that is not `pass` (`failed`, or
  `needs_human_demos`) with the reason in the status and the log. Re-running resumes.
- Downstream stages re-run only when an upstream stage's outputs (JSON + listed file contents)
  changed, not just because it re-ran.
- `run(only="gate")` runs one stage (always re-runs it; its needs must be passed and current);
  `run(force=True)` re-runs every stage.
- `status()`: the job state (`new`, `in_progress`, `failed`, `needs_human_demos`, `done`), where and
  why it stopped, what is needed, which stages are stubs, and per stage `pass | fail | needs_human |
  pending | stale`.
- One runner per job at a time (`run.lock` with the pid; a dead runner's lock is taken over).

## Routes
`PIPELINES` gives each route its implementation per slot. On `human_data` the teacher slot is
`HumanDemosNeeded`, never a sim teacher: intake, evidence and sim build run (sim is for reach and
transport), then the job stops at `needs_human_demos` and writes `stages/04_teacher/needs.json` (what
to demonstrate, the items, the success check, how many, why not sim, whether a person must do a
safety review, where to put the demos). Demo files put in `stages/04_teacher/demos/` change that
stage's inputs, so the next run resumes there. A stage whose `routes` leaves out the job's route is
refused (`FactoryError`).

## Stubs (`roplay/factory/stubs.py`)
Every slot has a `Stub*` stage (`stub = True`): it writes `stub_output.json` marked STUB with what the
real stage will do, and passes, unless `stage_options[<stage>]["fail"]` gives a reason (how tests and
dry runs exercise a stop). `StubRegister` only writes `would_register.json` (name, words, items,
success check, route, student and gate outputs); real registration belongs to
`roplay/skills/registry.py` (another agent).

## How to add a real stage
1. Write a `Stage` subclass in its own module (e.g. `roplay/factory/teacher_pick.py`) with the slot's
   `name`, its `needs`, the `routes` it supports and `stub = False`. Write files into
   `job.stage_dir(self.name)`, list them in `files`, put what later stages read in `outputs`, and
   return a `fail` with a plain-words reason when its gate fails.
2. Try it on one job without changing the defaults:
   `python scripts/factory/job.py run <job> --impl teacher=roplay.factory.teacher_pick:PlannerTeacher`
   (or `Runner(job, {"teacher": PlannerTeacher})`). The implementation is part of the input hash,
   so that slot re-runs and the stages after it re-run if its outputs differ.
3. When it works, point the slot at it in `PIPELINES` (for the routes it serves) and add a test.
4. Bump `version` whenever a change should re-run jobs that already passed that stage.

## CLI
```
python scripts/factory/job.py new scripts/factory/example_stack_cups.json [--id ID]
python scripts/factory/job.py run <job id or folder> [--stage NAME] [--force] [--impl SLOT=module:Class]
python scripts/factory/job.py status <job> [--json]
python scripts/factory/job.py list
```
Exit code: 0 done, 1 failed, 2 needs human demos, 3 not finished.

## Results (2026-12-07)
`.venv/bin/python -m pytest tests/test_factory.py`: 9 passed (dry run end to end; a failing stub gate
stops the job with its reason in status and log; a crash is a failed gate; resume skips passed stages
and re-runs after a change of stage options, implementation or request; one named stage; human_data
stops at needs-human-demos and resumes when demos arrive; spec and slot checks; the CLI).

Open: the route is set by whoever writes the spec (no automatic route choice yet); output files are
hashed when a stage finishes, so a file edited by hand afterwards is not noticed.
