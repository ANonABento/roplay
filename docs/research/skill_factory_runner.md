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

## Episode logging (Phase 2 step 2, 2026-12-07)
Code: `roplay/factory/episodes/`. CLI: `scripts/factory/teacher_episodes.py`. Tests:
`tests/test_factory_episodes.py` (fast) and `tests/test_factory_episodes_twin.py` (slow, twin).

**Teacher.** One episode = one item on one table in a fresh twin, the A3 bench's own run
(`rehearse`: look -> pick -> drop in the bin -> home, under the clearance gate). The recorder is passed
as the rehearsal's `viewer`, whose `attach(robot, skills)` hands over the twin's robot. Nothing in
`roplay/sim` changes: the recorder sets instance attributes over one `SimRobot`'s `_step` and
`command_end_effector`. Every physics step goes through `_step`, so the recorder samples on exact step
boundaries, also during waits and settles. The physics steps are the same ones as without the recorder.
Test: the same episode with cameras and without them gives bit-identical states.
`random_tabletop` seeds by default (the brief); `tables: demo` uses the real table + bin.
Failures are kept: each episode has `ok`, `label` (the bench's reason bucket) and the final `Receipt`
(status done / failed / stopped, stage such as `pick:close`, `drop:plan`, `gate`, `home`).

**Factory stage.** `--impl teacher=roplay.factory.episodes.teacher:PlannerTeacher`. Options in
`stage_options.teacher`: `episodes`, `seed0`, `tables`, `items_per_seed`, `kinds`, `fps`, `cameras`,
`depth`, `shadows`, `min_success` (the gate, default 0.5), `prior` (default false: no grip prior, so
runs are deterministic). The dataset is written to `stages/04_teacher/dataset/`, and
`meta/{info,episodes,tasks}` are the hashed outputs (episodes.jsonl holds each file's sha1).
It does not read `sim_build` yet, because that slot is a stub: it builds tables from seeds.

**Format** (`dataset.py`, "roplay_episodes/1"). The venv has no `lerobot`, `pyarrow`, `pandas` or
`av`, and network installs were not allowed. So this is a plain format that uses LeRobot v3's feature
names, and `scripts/factory/episodes_to_lerobot.py` converts it to LeRobot v3. The converter is
UNTESTED: it needs lerobot 0.7 and mirrors `abw_to_lerobot.py`.
```
meta/info.json   fps, robot_type agibot_g2, features, counts, config
meta/episodes.jsonl   per episode: task, item, kind, seed, tables, ok, label, receipt, timings, files, bytes
meta/tasks.jsonl
data/episode_NNNNNN.npz   per-frame arrays + head depth (np.savez_compressed)
videos/observation.images.{head,wrist_left,wrist_right}/episode_NNNNNN.mp4   H.264 via cv2 (lossy, ~1 grey level)
```
Per frame, at **10 Hz**. 10 divides the 100 Hz servo rate, as `run_policy` needs, and AgiBot World's 30 Hz:

| key | shape | what |
|---|---|---|
| timestamp, frame_index | () | s from the episode start; 0..T-1 |
| observation.state | (21) float32 | measured: L arm 7, R arm 7, grippers 2 (0 open .. 1 closed), waist 5 (AgiBot World's order and names) |
| action | (21) | = observation.commanded[k+1]: absolute targets one step ahead (last frame repeats) |
| observation.commanded | (21) | targets in force at t_k (`Observation.commanded`) |
| observation.head_joints | (3) | measured head joints |
| observation.gripper_effort | (2) | `EndEffectorState.effort` |
| privileged.item_pose | (7) | item x y z qw qx qy qz (sim truth, for checks; not for a student) |
| stage_index | () int16 | index into `stage_names` (the skills' activity, e.g. `pick:close:cube_0`) |
| observation.images.head | (200,320,3) uint8 | head colour |
| observation.images.wrist_left / _right | (264,320,3) uint8 | wrist colour |
| observation.images.head_depth | (200,320) uint16 | mm, 0 = no reading (registered to head colour) |

Image sizes are those `abw_to_lerobot.py` writes. The images come from the twin's own cameras: the mounts,
intrinsics and lens of `sim/sensors.py`. They are rendered directly at the dataset's size (`FastCams`:
same frustum, lens applied with cv2.remap at that scale). Compared with `camera_frame` + area downscale,
the mean difference is 0.5-0.8 grey levels and the median depth difference is 4 mm. Clean images only:
the rehearsal twin has no sensor noise.

**Action adapter** (`adapter.py`, learned_models.md section 3). `G2Adapter.to_vector / from_vector`
maps between the 19 joint targets + gripper commands and the 21-d vector. The gripper maps
`(cmd - open) / (closed - open)`: our -0.785 open -> 0, 0.0 closed -> 1. `to_chunk / from_chunk` maps
between (K,21) and the `ActionChunk` that `run_policy` streams. The gripper is sent only when it changes.
UNVERIFIED: that AgiBot World's waist_0..4 and the arm joint signs match ours (positional mapping only;
check on a robot day).

**Mixing with AgiBot World.** Run `abw_to_lerobot.py --fps 10`, then
`episodes_to_lerobot.py` (default: only the shared keys, `observation.state`, `action` and the three colour
images; `--extras` adds the rest, which AgiBot World does not have; failed episodes are skipped unless
`--include-failed`). Both then have the same features, fps and robot_type. Two differences remain:
AgiBot World's raw gripper is 0..-0.91 closed, rescaled by its converter. And its frames are
teleop at 30 Hz, subsampled.

**Replay** (`replay.py`). This replays actions 0..T-2 open-loop in a fresh twin of the same seed. It uses
`run_policy`'s semantics: a straight line to each target over 10 servo ticks, then the gripper if
it changed. It then compares the end state with the last recorded frame. Tolerance (stated before measuring):
joints 0.02 rad, item 2 cm, same in-bin outcome.

### Measurements (this Mac, shared: load average 10-14 while measuring; one process)
Demo table seed 0, cube_0: a success, 443 frames = 44.2 s sim.

| recording | wall s / episode | of which images | bytes / episode |
|---|---|---|---|
| no cameras | 19.0 | 0 | 0.06 MB |
| cameras, shadows off | 53.2 | 29.8 (0.07 s/frame) | 16.3 MB |
| cameras, shadows on (default) | 163.2 | 136.5 (0.31 s/frame) | 16.8 MB |
| `camera_frame` at full size (`full_render`) | ~0.9 s/frame for the images (random seed 0, sock_roll_0, 160 frames: 150 s) | | |

- Bytes: head depth is 80 % of an episode (13.4 MB npz for 443 frames). The three H.264 videos are
  ~3.4 MB, about 38 KB/frame in total. A 1k-episode run of ~45 s episodes is ~17 GB with depth and ~4 GB
  without.
- Time: 1k episodes in one process is ~45 h with shadows, ~15 h without, ~5 h without cameras. The
  rehearsal itself varies a lot by item: the first call in a process also builds a reach map (~2 min),
  and random tables spend minutes in grip planning that fails. Size runs on the 5090 / H100 boxes, not
  here.
- Replay gap (cube_0, success): joints 0.0000 rad at the end and 0.0009 rad worst over the run, item
  0.3 mm, in the bin both times. A failed episode (plan: no reachable grip, 4 frames) also replays to
  the same state. Only one successful episode was replayed: a contact-heavy item or a 1 cm-margin grip
  may diverge more. Not measured yet.
- Success: random tables seed 0, items 0 and 1 both failed at the drop ("can't reach the bin": the bin
  was out of reach). Demo table seed 0: 1 of 2 (cube ok; sock roll "plan: no reachable grip"). Too few
  to quote a rate.

Requests / open:
- None needed in `roplay/sim` for this. If `sim/sensors.py` used `cv2.remap` for its lens map, full-size
  `camera_frame` would be ~4x faster (that file belongs to another session).
- The converter has not been run. Depth is not in the LeRobot output (its video features are uint8).
- `sim_build` is still a stub, so the teacher picks tables by seed and not from the job's scene.

Results: `.venv/bin/python -m pytest tests/test_factory_episodes.py tests/test_factory_episodes_twin.py`:
12 passed in 193 s (9 fast: adapter round trips, gripper mapping, chunk round trip, writer/reader round
trip, misaligned lengths refused, receipts / labels, the stage's gate with faked episodes; 3 twin: dataset
keys / shapes / alignment, replay within tolerance, PlannerTeacher in a factory job + recorder-does-not-
change-the-run).
