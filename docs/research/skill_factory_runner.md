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

## Gate stage (Phase 2 step 4's gate, 2026-12-07)
Code: `roplay/factory/gate.py` (`GateStage`, `evaluate`), test-only policies `roplay/factory/gate_policies.py`, the
shared success check `roplay/factory/episodes/check.py`. Tests: `tests/test_factory_gate.py` (fast),
`tests/test_factory_gate_twin.py` (slow). Not in `PIPELINES` yet (the stub student has no skill to gate):
`python scripts/factory/job.py run <job> --impl gate=roplay.factory.gate:GateStage`.

**Inputs.** The skill: `stage_options.gate.skill` = a registry name (`registry`: the manifests folder, default
`configs/skill_manifests`) or a manifest path, else the student stage's outputs `manifest` / `skill`. Cases =
(seed, item): `seeds` (default `1000-1029`, held out from the teacher's seeds 0 up) x the first `items_per_seed`
(1) items of each demo table, or an explicit `cases` list. `tables` / `torso` default to the teacher stage's
options. `needs = ("teacher", "student")`, so a new teacher dataset or student re-runs the gate; the manifest is in
`extra_inputs`, so a new checkpoint / version does too.

**What runs, per case, in a fresh twin of the table:**
- the student, through `SkillRegistry.run` (a one-skill registry built per case with the loaded implementation),
  so the registry's checks and `GuardedRobot`'s per-tick guard apply (cap 0.3 rad/s, safe ranges, the manifest's
  joints, time limit). A `SafetyViolation` from the twin's own servo check is caught by the gate and counted.
- the teacher baseline: `run_teacher_episode` (no cameras, no grip prior). Reused when the job's teacher dataset
  has that (seed, item) with the same tables / torso and the state check in its meta, or the gate's own
  `baseline.jsonl` has it; else run once and appended to `baseline.jsonl`.
- both judged by `judge_state` after a 0.3 s settle (rehearse's own): the item in the bin (`SimSkills.in_bin`, the
  teacher's drop check) and every other item within 2 cm / 20 deg of where it started. Never the policy's
  receipt. The teacher's own `ok` (stricter: clearance gate, home) is kept beside it as `teacher_ok`.

**Observations.** A factory student declares `obs_format = "roplay_episodes/1"` and gets, at each action step,
`EpisodeRecorder.observe()`: the very function that writes the dataset (refactored out of `sample()`), so keys,
shapes, dtypes, image sizes (FastCams at the dataset size, only the cameras in `needs.cameras`) and the 10 Hz rate
are the dataset's. `privileged.*` and the teacher's stage are dropped; `task` and `frame_index` are added. It
returns `(K, 21)` action rows (or `{"action", "done", "ok", "say"}`), turned into an `ActionChunk` by
`G2Adapter.to_chunk` (the existing adapter). `policy.rate_hz` must be 10. The wrapper (`EpisodeFormatPolicy`) holds
the raw twin only to read it through the recorder; commands go only through the guarded robot. Any other
`Policy` / `Skill` runs as the registry runs it. `student_manifest(...)` writes a manifest for a 21-d G2 student
(both arms + waist + grippers, monitor mode, verified on the twin profile only).

**Verdict.** Pass iff student successes >= `min_ratio` (0.8) x teacher successes on the same cases, AND safety
refusals (guard refusals, receipt stage `monitor`, plus twin `SafetyViolation`s) <= `max_refusals` (0), AND the
teacher passed at least one case. The comparison is paired: `regress.summary` (successes, rate, 95 % Wilson
interval) for each and `regress.compare` (flips each way, McNemar p), imported read-only. The reason spells the
numbers out, e.g. "FAIL: the student reached 0.00 of the teacher's success rate, under the 0.80 the gate needs (0
successes, needs 1.6); 0 safety refusals (allowed 0). student 0/2 (0 %, 95 % CI 0-66 %) vs teacher 2/2 (100 %,
95 % CI 34-100 %) on the same 2 cases (demo tables, seeds 13-14); paired: ...". Seeds the teacher recorded are
flagged in the reason (the student may have trained on them).

**Outputs** (`stages/06_gate/`): `report.json` (hashed; no wall times), `cases.jsonl` (per case: student result
with receipt, monitor summary, judge, item end position; teacher line and its source), `baseline.jsonl` (teacher
cache), `student_episodes/` (the student's runs in roplay_episodes/1, no images unless `record_cameras`: input for
a later DAgger round). StageResult outputs: rates, intervals, ratio, flips, refusals, teacher sources.

**Test-only policies.** `ReplayPolicy` plays the recorded teacher episode of the same (seed, item) back (the
manifest's `weights` = the teacher dataset; it reads `info["seed"]`, which a student must not). `DoNothingPolicy`
holds still 1 s and claims `done`, ok.

**Not built / open (gate):**
- Only the twin. Real trials (the brief's second half of the gate) are not here; they go in the Robot-day queue
  once a student passes.
- On the real robot nothing builds the episode-format frames yet: the gate's `EpisodeFormatPolicy` reads the twin
  through the recorder. Request (registry owner): a way for `run_policy` to hand a policy dataset-format frames from
  `RealG2` (cameras resized to the dataset's sizes, the 21-d state), or let a policy be given an observation builder;
  until then a factory student runs only in the twin.
- The gate calls two private helpers of `roplay/skills/registry.py` (`SkillRegistry._make`, `_is_stop`).
  Request: make them public (`SkillRegistry.make`, `is_stop`) so the gate does not depend on private names.
- Twin cost per case: student ~1-5 s plus the teacher ~5 s (no cameras) when not cached. 30 cases ~5 min here.
- The knock threshold (2 cm / 20 deg) is a stated choice, not measured against anything.

**Results (2026-12-07, this Mac).** `pytest tests/test_factory_gate.py tests/test_factory_gate_twin.py`: 9 fast +
2 twin passed (twin 11.5 s with the reach map cached). In a factory job (teacher stage: 2 episodes, demo seeds
13-14, no cameras), replay through the registry: PASS, student 2/2 vs teacher 2/2, teacher reused from the job's
dataset (no second run), item end within 0.1 mm of the teacher's. Do-nothing: FAIL, "the student reached 0.00 of
the teacher's success rate ... student 0/2 vs teacher 2/2", while its receipts said `done` both times. Outside
the tests, replay through the gate on torso-off seeds 0 / 2 (0.3 / 0.1 mm) and torso-on seeds 0, 3, 9 (<= 0.2 mm;
seed 3's failure, a bottle knocked 6 cm, reproduced too). Guard: top speed 0.285 rad/s, no refusals.
All factory + registry tests: 59 passed in 57 s.

## Teacher with torso (2026-12-07)
`stage_options.teacher.torso` / `scripts/factory/teacher_episodes.py --torso`, passed to `rehearse(torso=...)` as
`grasp_bench.run_table` does; recorded per episode (`torso`) and in the dataset config (only when on, so older
datasets resume). The teacher's `tables` default is now `demo` (stage, functions, script). Every episode's meta
now also holds `judge` (the state check above); `PlannerTeacher.version` is 2.

**Measured:** demo tables, seeds 0-29, first item of each, no cameras, no grip prior, one run after the other.

| | teacher ok (rehearsal: clearance gate + home) | state check (in bin, nothing knocked) | wall / episode |
|---|---|---|---|
| torso off | 16/30 (53 %) | 18/30 | 5.5 s (first one +80 s: reach map) |
| torso on | 16/30 (53 %) | 22/30 | 12.3 s |

Failure labels, torso off: plan: no reachable grip x11, touched paper x1, touched bottle x1, touched
bottle,sock x1. Torso on: touched can x3, touched bottle x3, touched paper x2, touched bin x2, too close
(gripper vs bin 11 mm / 18 mm, needs 20) x2, touched bottle,sock x1, "pick None" x1 (seed 5: the twin's
link-speed check refused a planned leaning command, 0.250 m/s vs the 0.25 limit).

Paired: the torso found a grip on all 11 "no reachable grip" cases, but only seed 9 became a clean success;
the others now fail at the clearance gate (touches, 2 cm margin). One torso-off success (seed 7) fails with the
torso (gripper 11 mm from the bin at the drop). By the state check torso is better (22 vs 18: seeds 9, 17, 25, 28
put the item in the bin with nothing knocked, though the gate flagged a touch or a close pass). Recommendation:
keep torso off for training data until the leaning grips' clearance failures are looked at (arm/brain
session's planner); the same success count with more touches is worse data.

**Logging.** The waist moved in 24 of 30 torso-on episodes (largest change 1.10 rad, seed 12), 0.0 with torso
off. The 21-d state / action already carries waist_0..4 (indices 16-20, measured and commanded agree within
0.02 rad), so nothing in the format changed. Replay of the torso episode with the largest waist motion among
successes (seed 9, 0.37 rad): open-loop `replay_episode` joint error 0.0001 rad at the end (0.0025 max), item
0.2 mm, same outcome; through the registry (gate replay) 0.2 mm. The waist sign/order vs AgiBot World is still
the unverified mapping noted above.

## RLDX-1.1 student: dataset (2026-12-07)
Code: `roplay/factory/episodes/lerobot21.py` (convert + check), `scripts/factory/episodes_to_lerobot21.py`,
`scripts/factory/check_lerobot21.py`, `roplay/factory/rldx/g2_config.py` (template) + `roplay/factory/rldx/README.md`
(the laptop steps). Tests: `tests/test_factory_lerobot21.py` (fast), `tests/test_factory_lerobot21_twin.py` (slow).
The spec is what was read from RLWRLD's RLDX-1.1 repo on the laptop (LeRobot v2.1 + `meta/modality.json`, new
embodiment = `GENERAL_EMBODIMENT` + `--modality-config-path`); nothing here has been run against RLDX itself.

**Recording options.** `EpisodeRecorder(image_size=, image_fit=)`, teacher option / `--image-size 192x320
--image-fit squash|crop`. Default unchanged (head 200x320, wrists 264x320: the teacher, the gate and the AgiBot World
mix use it); default-size images are bit-identical to before (checked against the previous FastCams). 192x320 for all
three (61,440 px, multiples of 32: RLDX keeps it as is). The wrists' sensor is 1280x1056, so 192x320 is another aspect:
`squash` (default) scales x and y apart and keeps the whole view; `crop` cuts the gripper fingers at the bottom of
the wrist image off (looked at both). The head depth follows the head's size. FastCams does either in its one
remap (no extra pass). The writer now records the real image shapes in `info.json` and refuses a mix.

**30 Hz.** The old recorder refused it (500 Hz physics: 16.67 steps a frame). Now sample k is taken at the physics
step nearest k / fps: 16 or 17 steps apart, `timestamp` (true sim time) within 0.67 ms of k / 30, and
`action[k] == commanded[k+1]` as before. 10 Hz is unchanged (every 50th step). Test: the 30 Hz run's every 3rd
frame equals the 10 Hz run's frame (state, commands, item pose: bit-identical). The converter writes the nominal
k / fps (LeRobot checks spacing to 1e-4 s). Not changed: `replay.py` and `run_policy` still need a rate that divides
the 100 Hz servo (30 Hz = 3.33 ticks per action), and the gate builds 10 Hz frames at the default sizes.

**Measured** (demo table seed 0, cube_0, success, 44.2 s sim; this Mac, load average ~2, reach map cached):

| recording | frames | wall s | of which images | bytes |
|---|---|---|---|---|
| 30 Hz, 192x320 x3, no depth, shadows off | 1327 | 24.4 | 17.8 (13 ms a frame, 3 images) | 9.94 MB (videos 9.76: head 3.5, wrists 1.4 / 4.9) |
| 10 Hz, default sizes, no depth, shadows off | 443 | 12.6 | 6.3 | 3.71 MB |

The first run in a fresh checkout also builds the reach map: 101.9 s. So 30 Hz is ~2.7x the bytes and ~2x the wall
time of 10 Hz: 1k such episodes ~10 GB and ~7 h in one process here. (The 53 s / 16 MB in the table above were under
load 10-14 and with depth.)

**Converter** (`episodes_to_lerobot21.py --src <ds> --out <dir>`): successful episodes only by default; `--success
teacher` (the teacher's `ok`, default) | `state` (`judge.ok`, the gate's check) | `both`; `--include-failed` exists
but is not for training. `--holdout-seeds 20-29` / `--holdout-frac 0.1 --split-seed 0`: whole table seeds go to a
second dataset `<out>_heldout`. Depth is always dropped. Videos: copied when already the size and H.264 (cv2's avc1
is H.264 yuv420p), else decoded, fitted (squash | crop) and re-encoded with ffmpeg libx264 (crf 18, keyframe every
2 frames as LeRobot) or OpenCV. Writes `data/chunk-000/*.parquet` (state / action as fixed_size_list<float32>[21],
timestamp float32, the four int64 index columns), `videos/chunk-000/observation.images.<cam>/*.mp4`, and in `meta/`:
`info.json` (v2.1, features with the adapter's 21 joint names from the source's info, video info), `episodes.jsonl`,
`tasks.jsonl` (re-indexed to the kept episodes), `episodes_stats.jsonl` and `stats.json` (mean / std / min / max /
q01 / q99 / count; images per channel in [0, 1] on up to 50 sampled frames an episode), `modality.json` (left_arm
0-7, right_arm 7-14, grippers 14-16, waist 16-21 for state and action; video `head` / `wrist_left` / `wrist_right` ->
`{"original_key": "observation.images.<cam>"}`; annotation `human.task_description` <- `task_index`), and
`roplay_source.json` (each episode's source index, seed, item, labels; the options). Conversion of one 30 Hz episode:
1.5 s (copy); one 10 Hz default-size episode re-encoded to 192x320: 2.3 s.

**Parquet on this Mac: not possible.** The venv has no pyarrow (nor pandas / fastparquet / polars / duckdb), and
installs are off. `--parquet require` (default) stops with a clear message (exit 2); `--parquet stage` writes
everything else plus the exact parquet columns as `episode_XXXXXX.npz`; `--finish-parquet <dir>` (numpy + pyarrow
only: the library is loaded by path, no other roplay dependency) turns them into parquet on the laptop. The
pyarrow writer / reader and the finish step have a test that runs only where pyarrow is installed (skipped here).

**Checker** (`check_lerobot21.py <dir>`, no lerobot): meta files; info counts vs episodes / tasks / videos; feature
dtypes / shapes / names / video info; per episode the parquet (or staged npz) columns, dtypes, shapes, frame_index,
running index, 1/fps spacing; every video's decoded frame count == the episode length and its size; stats keys;
modality slices cover 0..21 with no gap or overlap, video map == video features, the task annotation. Warns on sizes
RLDX would resize and on q01 == q99 dimensions.

**Results.** `.venv/bin/python -m pytest tests/test_factory_lerobot21.py`: 12 passed, 1 skipped (the pyarrow round
trip) in 4.7 s. `tests/test_factory_lerobot21_twin.py`: 3 passed in 37 s (2 teacher episodes at 30 Hz / 192x320, 1 at
10 Hz; converted success-only (1 episode) and with failures (2); checker clean). Regressions:
`test_factory_episodes.py test_factory_gate.py test_factory.py` 27 passed, `test_factory_episodes_twin.py` 3 passed.

**Laptop dry run (2026-12-07, branch rldx-dryrun; details in `roplay/factory/rldx/README.md`):** parquet,
modality.json (incl. the `original_key` video entries) and `g2_config.py` are accepted by RLDX-1.1's loader as
written (the guessed API was right); zero-range dims are masked to 0 by RLDX (no division); one LoRA training step
ran on the 5090 (batch 1, peak 16,973-17,055 MiB VRAM). Blockers found: no FFmpeg for torchcodec in RLDX's env (worked
around with another env's libraries), and host RAM (30 GB, shared with ping pong) runs out when RLDX saves a
checkpoint, so no checkpoint and no multi-step timing yet. The first three bullets below are thereby answered.

**Open / for the laptop:**
- Parquet is untested against pyarrow / pandas / RLDX's loader (no pyarrow here). First thing on the laptop:
  `--finish-parquet`, then `check_lerobot21.py` (it reads the parquet there), then the 1-step dry run (README).
- 13 of 21 action dimensions are constant in demo-table data (left arm 7, left gripper, waist 5: the teacher uses the
  right arm only, torso off), so q01 == q99 there. How RLDX normalises a zero range is unknown; a division by zero
  would give NaNs. Check before training; if needed clamp the range in stats.json or drop those groups from the
  action keys in g2_config.py.
- `g2_config.py`: every RLDX import path / class / field name is a TODO(laptop) (GR00T-N1.6-like guess); the
  modality.json video entry shape (`original_key`) is GR00T's convention, unverified for RLDX.
- Horizon: 16 steps at 30 Hz (0.53 s) matches their recipes; at 10 Hz it is 1.6 s.
- Running a 30 Hz student: ANSWERED below ("Running a student").
- Copied videos keep OpenCV's keyframe interval (every 30 frames); re-encoded ones have LeRobot's 2. Whether that
  matters for torchcodec's random access speed in training: unmeasured (`--video reencode` forces the latter).

## Running a student (30 Hz, async chunks, RLDX client) (2026-12-07)
Code: `roplay/skills/registry.py` (`run_policy`, `PolicyLate`), `roplay/skills/manifest.py` (`PolicySpec`, `ObsSpec`,
`params`, `Observation.ee_commanded`), `roplay/factory/student.py` (frame settings, `StudentPolicy`),
`roplay/factory/gate.py` / `gate_policies.py`, `roplay/factory/episodes/{recorder,replay}.py`,
`roplay/factory/rldx/policy.py`, `configs/skill_manifests/pick_rldx.yaml`. Tests: `tests/test_factory_student.py`
(fast, fakes), `tests/test_factory_student_twin.py` (slow, twin).

**Time.** Policy time 0 is the servo tick where the first chunk starts to play. A chunk asked for at policy step n
puts q[k] at (n + k + 1) / rate_hz; every 100 Hz tick sends the straight-line value between those knots at the tick's
end time. Any rate up to the servo rate runs (30 Hz: knots 3.33 ticks apart); for 10 Hz it is exactly the old
"spread a step over its 10 ticks" (the old registry tests pass unchanged, except the one that asserted 30 Hz is
refused: now a rate over the servo rate is refused, and 30 Hz runs). Observations are taken at the tick boundary
nearest their step (within 5 ms); `Observation.t` is policy time. `replay.py` uses the same rule.

**Async rule** (manifest `policy`: `chunk` 16 / `exec_horizon` 8 / `max_delay_steps` 4 / `latency_s` /
`latency_mode` / `hold_timeout_s` / `first_timeout_s` / `blend_steps`):
- lead = min(max_delay_steps, ceil(latency_s x rate)). The first chunk is asked at 0; nothing moves until it arrives
  (wait, no stream). After that a chunk is asked for every exec_horizon steps, lead steps before the boundary where
  it takes over (30 Hz, 90 ms: lead 3, asked at 5, 13, 21 ...; boundaries 8, 16, 24 ...).
- It takes over at its boundary, or on arrival if later. Its steps already in the past (by timestamp) are dropped;
  the stream goes in a straight line from the current target to its next step (`blend_steps` > 0: cross-fade
  instead). A gripper command in a dropped step is sent at the switch if it changes anything.
- A late reply: the current chunk plays on past exec_horizon (16 steps cover 8 more). If it runs out, the last
  target is sent every tick (no gap) and policy time stands still, so the late chunk continues from where the arm is
  (no catch-up jump). Held longer than `hold_timeout_s` (0.5 s): receipt `failed`, stage `latency`, with the timing.
- Latency: `declared` = latency_s of sim time per call (the call runs synchronously; the twin stays deterministic);
  `measured` = the call's wall time as sim time; `real` = the call runs on a worker thread while the servo goes on
  (`SkillRegistry.run(real=True)` always uses it). Optional `policy.observe(obs)` runs on the control thread at the
  observation instant (the gate renders frames there), `act` may then run aside.
- Receipts carry `data.policy_timing`: calls, act wall times, latency seen, late replies, hold ticks, largest step
  between two ticks, largest wall gap between servo calls.

**Frames = training frames** (`student.obs_config`): the manifest's `policy.rate_hz` and `policy.obs` (fps,
image_size, image_fit) against the training dataset's meta (`provenance.dataset`, else `weights` when it is a dataset,
else the job's teacher dataset; roplay_episodes/1 or LeRobot v2.1). Any disagreement raises `ObsMismatch` and the gate
fails before running a case ("FAIL: the student's observations don't match its training data; nothing was run: ...
runs at 10 Hz (policy.rate_hz) but its training dataset was recorded at 30 Hz (...info.json)"). Nothing is resampled.
The gate's recorder then uses that fps / size / fit; `cases.jsonl` records the frame shapes the student was handed and
the timing; `student_episodes/` is written at that fps. `StudentPolicy` builds the same frames from the registry's
`Observation` on any robot (state via G2Adapter, camera frames through `fit_image`): this answers the gate's request
"a way for run_policy to hand a policy dataset-format frames"; it ran on the fake robot only.

**A recorder fix this needed (30 Hz labels).** The first 30 Hz replay tripped the 0.3 rad/s guard (0.32 rad/s,
arm_r_joint6). Cause: `observation.commanded` was the target in force at the sample, i.e. the target for the end of
the current servo tick, up to 10 ms after the frame's time; at 30 Hz consecutive labels were really 30 / 30 / 40 ms
apart but are placed 33.3 ms apart (+-30 % velocity jitter in the actions). Now the recorder reads the commanded path
(the straight line between servo targets over each tick) at exactly k / fps (exact rational step times, so the 30 Hz
frame 3m and the 10 Hz frame m still agree bit for bit; the existing twin tests pass). **30 Hz datasets recorded before
this commit (the laptop dry-run set) carry that jitter: re-record before training.** 10 Hz data changes by less than
one tick of motion.

**RLDX client** (`roplay/factory/rldx/policy.py`): `RldxPolicy` (the manifest entry) = `StudentPolicy` around
`RldxStudent`; the gate takes `.student` and feeds it the recorder's frames. Sent: video {head, wrist_left,
wrist_right: uint8 (1, 1, 192, 320, 3)}, state {left_arm (1,1,7), right_arm (1,1,7), grippers (1,1,2), waist (1,1,5)}
float32 (slices from `lerobot21.GROUPS`, keys from `g2_config.py`), language {"annotation.human.task_description":
[[task]]} (the key we registered; the brief's `human.task_description` is the modality.json annotation name). Reply:
{group or "action.<group>": (1, H, dim)} -> (H, 21) -> ActionChunk through G2Adapter (gripper 0..1 -> our command).
A frame of the wrong size is refused, not resized. No "done" from RLDX: `params.episode_s` (40 s in the example).
Transports: `InProcessTransport(fn)` (tests) and `ZmqTransport` (pyzmq + msgpack imported lazily; missing -> a clear
ImportError, which the registry turns into "failed, stage load, nothing moved"). The wire format is guessed in ONE
class, `RldxEnvelope` (after GR00T N1.6's PolicyServer: msgpack {"endpoint": "get_action", "data": {"observation",
"options"}}, numpy as {"__ndarray_class__", "as_npy"}, reply [actions, info] or {"error"}). Example manifest
`configs/skill_manifests/pick_rldx.yaml`: monitor mode, 30 Hz, chunk 16 / exec 8 / max delay 4, declared 60 ms (a
guess: 5090 inference + network), 192x320 squash, `params.server` (env `ROPLAY_RLDX_SERVER` overrides), not
`real_ok`. It is the only file in the default registry folder; nothing loads that folder at run time yet.

**Measured (this Mac, load ~1.5).** Fakes (30 Hz, chunk 16, exec 8, max delay 4, a 0.5 Hz sine on one joint):

| latency | ticks | gaps | tracking error vs the reference | largest step / tick | late / held |
|---|---|---|---|---|---|
| sync (0) | every 10 ms | none | < 1e-4 rad (asserted) | - | 0 / 0 |
| declared 30 ms (lead 1) | every 10 ms | none | 5.4e-5 rad | 0.00125 rad (= motion) | 0 / 0 |
| declared 90 ms (lead 3) | every 10 ms | none | 5.4e-5 rad | 0.00125 rad | 0 / 0 |
| declared 200 ms (> 4 steps) | every 10 ms | none | 5.4e-5 rad (past steps dropped) | 0.00125 rad | late, no hold |
| declared 600 ms (> chunk) | every 10 ms | none | holds; no jump after | 0.00125 rad | held up to 0.48 s |
| declared 800 ms, hold limit 0.2 s | every 10 ms until | none | - | - | failed, stage latency |
| real, act sleeps 30 ms (paced fake) | wall gap median 10.0, max 14.8 ms | none | - | 0.00125 rad | late 2 (seen 40 ms > lead 1) |
| real, act sleeps 90 ms | wall gap median 10.0, max 14.4 ms | none | - | 0.00125 rad | late 1 (seen 90-110 ms) |

A synchronous 90 ms call would leave a 90 ms gap (the watchdog trips at 15 ms). In real mode the latency seen is the
call plus up to one tick of polling: set `latency_s` from the measured worst case, not the median.

Twin (demo table seed 13, can_0; teacher recorded at 30 Hz, 192x320 settings, 1101 frames, 36.7 s):
- open-loop `replay_episode` at 30 Hz: joints 0.0000 rad at the end (0.0017 rad worst over the run), item 0.1 mm,
  same outcome;
- through the gate (registry + guard + async runner, ReplayPolicy indexed by frame_index, 3 cameras rendered at
  192x320): PASS at 0, 30 and 90 ms declared latency; item end gap 0.1 mm each; at 90 ms joint end gap 0.0000 rad,
  0.0009 rad worst over the run (the student's joints at the teacher's frame times, shifted by the 90 ms first wait),
  137 calls, top speed 0.285 rad/s, no late reply, no hold;
- a 10 Hz manifest or 200x320 frames against that dataset: gate FAIL with the reason above, nothing run.
Stated tolerance (before measuring): replay's 0.02 rad / 2 cm end state, 0.04 rad over the run.

**To confirm against RLDX's real server (GPU machine):** the envelope (endpoint names, request map, numpy encoding,
reply shape, error shape, api token); the language key the server's policy checks; whether the reply's keys carry
"action." and its shape is (1, 16, dim) un-normalised absolute targets; video (B, T, H, W, 3) and state (B, T, dim)
layouts; whether the server's own real-time chunking must be off (we schedule chunks on our side and expect one plain
chunk per call); first-call warm-up time (`first_timeout_s` 30); the real latency incl. network (replace the 60 ms
guess); pyzmq + msgpack in the env that runs the twin / robot side.

**Not verified:** real mode only on a wall-paced fake (not RealG2; on the twin, which does not pace, real mode would
count compute time as hold); `StudentPolicy` frames from real camera frames (fake robot's blank frames only; the
twin's recorder frames come from FastCams, 0.5-0.8 grey levels from `camera_frame` + resize); `blend_steps` is
tested only where old and new chunks agree (continuity, no change); a hold followed by a late chunk keeps the stream continuous but the chunk was computed
from an older observation; RLDX itself never ran against this client.

**Results.** `pytest tests/test_factory_student.py`: 20 passed in 3.7 s. `tests/test_factory_student_twin.py`: 5 passed
in 38 s. Regressions: `test_factory.py test_factory_episodes.py test_factory_gate.py test_factory_lerobot21.py
test_skill_registry.py`: all pass (1 pyarrow skip); `test_factory_episodes_twin.py test_factory_gate_twin.py`: 5 passed
in 57 s; `test_factory_lerobot21_twin.py`: 3 passed in 37 s.

## First RLDX-1.1 pick student: stopped without a gate pass (2026-12-08)

The whole loop ran for real on the 5090 laptop (record -> LeRobot v2.1 -> LoRA fine-tune -> RLDX server -> client ->
registry and guard -> gate). No student passed. Five students, all 0 successes at the gate (teacher 5/10 on the same
seeds 1000-1009):

| student | data | steps | change | result |
|---|---|---|---|---|
| pick_v1_a | 90 eps | 6k | absolute joint targets | 0/10; chunks jitter ~0.05 rad step to step |
| pick_v1_b | 90 eps | 6k | arms and waist RELATIVE | 0/10; jitter gone (~0.01 rad) |
| pick_v1_c | 90 eps | 30k (1.33 epochs) | longer | 0/10; right for ~3 s, then drifts |
| pick_v2_a | 404 eps | 30k (0.29 epochs) | 4x data, shadows matched | 0/10, 0/3 on training tables |
| pick_v2_b | 404 + 210 correction eps | +30k from v2_a | one correction round | 0/10, 0/3 on training tables |

What was measured:
- Fed teacher frames from a training episode, pick_v2_a predicts about 85 % of the teacher's motion per 16-step chunk
  (median), with 0.05-0.14 rad error at the chunk's end and near-zero motion predicted at some stage changes.
- Run closed loop, the arm is 0.2-0.3 rad off the teacher after 2 s and never touches the item; most runs end when a
  joint reaches the edge of its safe range (monitor stop, which the gate counts as a safety refusal).
- The correction round (`scripts/factory/recovery_episodes.py`: planner finishes the pick from the student's pose;
  210 ok of 515) lowered the training loss (0.017 -> 0.013) and the deviation on one training table (0.83 -> 0.68 rad
  at 10 s), and the gripper now opens and closes at about the teacher's times, but still no pick.

Likely reasons, none proven:
- The teacher is an open-loop planner with many valid grips per item and ~50 % success: one camera frame does not say
  which grip the plan chose, so the student averages.
- A single frame and joint state carry no speed or stage: where the teacher pauses and where it moves look alike.
- Light training: under one pass over the data at batch 4 (the laptop's limit: 19.8 GB of 24 GB VRAM).
- The client is not ruled out: real-time chunking (`rtc_delay`) made things worse on its first try and its prefix
  alignment was never verified; the 8-of-16 step execution with re-anchored relative targets was not checked against
  RLDX's own evaluation loop.

Real bugs found and fixed on the way: gate rendered shadows the dataset did not have (now refused), monitor refused
a policy's first target (opt-in `slew_frac`), teacher data needed relative arm targets.

If this is picked up again: check the client against RLDX's own closed-loop evaluator first; then a closed-loop or
single-mode teacher (one grip rule per item kind, or an RL teacher), state history or a stage input, and several
epochs on a larger GPU. Laptop notes: RLDX writes a checkpoint and a second full copy at the end of a run (26 GB);
set aside 30 GB.

## Real evidence and sim-build stages (2026-12-09)

Two more slots have a real stage (stubs stay the default in `PIPELINES`; pick them per run with `--impl`):

- `roplay/factory/evidence.py:TakesEvidence` reads Vid2Sim take specs already on disk
  (`stage_options.evidence.specs`: a folder of `scripts/vid2sim/rayban_pass.py` outputs) and writes
  `evidence.json`: items seen handled, actions and targets, hands, median phase times, `tasks.merge`. It runs no
  video model. Gate: `min_takes` usable takes and every task item seen in at least one (matched on the last word),
  unless listed in `allow_unseen`.
- `roplay/factory/sim_build.py:TwinSimBuild` maps the task's items to the twin's item kinds and the video's
  targets to the bin, builds `seeds` tables (`tables`: "demo" default, or "random"), lets them settle and checks
  they stand. It writes `scene.json` and passes `tables` + `kinds` to the teacher. It makes no new assets and fits
  nothing to a real look: an item with no twin kind, or a target that is not a container, fails the gate by name.
- `PlannerTeacher` (version 3) takes `tables` and `kinds` from the sim build unless its options set them; on demo
  tables it picks only the task's kinds.

First job, "clear the table into the tub" (can, paper cup, cube, sock roll) on the 8 Ray-Ban specs of 12-08:

    python scripts/factory/job.py run <job> --impl evidence=roplay.factory.evidence:TakesEvidence \
        --impl sim_build=roplay.factory.sim_build:TwinSimBuild --impl teacher=roplay.factory.episodes.teacher:PlannerTeacher

- evidence stopped the job first: sock rolls are never named in the video (the pass's known 0/9). With
  `allow_unseen: ["sock roll"]`: 8 takes; can in 7, cube 4, cup 3; 34 puts, all into "grey tub".
- sim build: 4 items mapped, tub -> bin, 6/6 demo tables stand; marker / toy / "item" listed as seen but not in the task.
- teacher: 4/6 on demo tables. On "random" tables it was 0/6 (no reachable grip x4), so demo is the default.

Not done: assets for items the twin lacks, scenes other than the tabletop + bin, fitting the scene to a real
look, any use of the video's timings or hands by the teacher. Tests: `tests/test_factory_evidence.py`.

## Item assets from Ray-Ban video: first benchmark (2026-12-09)

Question: can an item's shape and size for the twin come from the glasses video alone? Eight resting items from the
12-08 clips (two red cans, white cube, white cup, black marker, Rubik's cube, two toys), masks from SAM 3.
Tools: EmbodiedGen v2.1.0 on the rlwrld-8 desktop (`~/roplay_agents/factory`, own conda env; installer needs
`pip==25.0.1` in place of its pinned 22.3.1) with TRELLIS-image-large; its generation and mesh-repair steps only,
none of its language-model steps (they send renders to a cloud model). MoGe-2 ViT-L on the Mac
(`~/.venvs/roplay-factory-depth`), so full frames stay on the Mac; only masked item crops went to the desktop.
SAM 3D Objects not tested (gated; no access yet). Scripts are in the session scratchpad, not in the repo.

Longest / middle dimension of each item (1.0 = as long as wide):

| item | truth | MoGe-2 visible points | TRELLIS 1 crop | TRELLIS 4 crops (stochastic) | 4 crops (multidiffusion) |
|---|---|---|---|---|---|
| Rubik's cube | 1.0 (5.7 cm) | 1.15 (6.1 x 5.3 cm) | 1.48 | 6.24 | 6.24 |
| white cube | ~1.0 (size not measured) | 1.1-1.2 (8 x 7 cm) | 1.17 | 1.55 | 1.01 |
| red can (clip 781bf169) | not measured | 1.61 (8.7 x 5.4 cm) | 3.01 | 2.93 | 2.93 |
| black marker | not measured | ~11 (16.3 x 1.5 cm) | 14.9 | 14.7 | 14.6 |
| teal toy | not measured | 1.37 (6.3 x 4.6 cm) | 2.54 | 3.83 | 3.82 |
| white toy | not measured | 1.48 (6.2 x 4.2 cm) | 1.61 | 1.17 | (not finished) |

- MoGe-2 size repeats across 4 frames of the same item within about 0.5 cm (marker 16.0-16.7, Rubik's cube 6.0-6.4,
  can 7.9-8.7 cm) and is 0.4 cm off on the one item with a known size. ~1.7 s per frame on the Mac.
- TRELLIS gets round vs boxy right but not proportions, and more crops from a slightly moving head do not help (the
  Rubik's cube became a rod). All meshes come out in 6-266 pieces, none watertight. ~12 s per item on the 5090.
- Size from the hand alone (MediaPipe metric joints, no depth): median 2.2 cm off nominal sizes on 25 picks, 3 / 25
  within 1 cm; but the nominal sizes were partly wrong (sock rolls labelled "can"; the red can measures like a
  222 ml mini can, not a 355 ml one), so that number is only an upper bound.
- Not known: true sizes of 5 of the 6 items (need a ruler), whether SAM 3D Objects (which takes a depth point map
  as input) fixes the proportions.

## Replay test of the student's execution path (2026-12-09)

Test A of three (replay / overfit / filtered teacher) to tell a client bug from under-training from a bad teacher.
A stand-in policy returned the teacher's own recorded commands for the next 16 frames at every call (what an ideal
model would predict); everything else was the gate's path on the pick manifest (8-of-16 chunk execution, 70 ms
declared latency, `slew_frac` 0.95, monitor, state judge). Seeds 100-113 of `pick_v1_30hz` (demo tables):

- all 6 episodes the teacher passed were passed again (item in the bin, nothing knocked); the 4 it failed failed
  the same way (same label, including "knocked bottle_0");
- the arm stayed within 0.020 rad of the teacher's recorded states throughout.

So chunk execution, latency handling, the slew follow and the monitor are cleared. Not covered by this test: the
frames the student is sent (image encoding, state order), the server's relative-to-absolute decoding, and real-time
chunking. Next is the overfit test (5-10 episodes of one table to near-zero loss, then closed loop on that table).

## Overfit test of the pick student (2026-12-09)

Test B. RLDX on the rlwrld-8 desktop from its existing install (`~/Workspace/RLDX-1.1`, read only; outputs under
`~/roplay_agents/factory/rldx`; base `RLWRLD/RLDX-1-PT-IMG`, the one cached there, not the 1.1 base the laptop runs
used). 8 successful episodes of `pick_v1_30hz` (seeds 100, 102, 109, 112, 114, 120, 121, 123; 7,682 frames),
batch 8 (16 runs out of the 32 GB), 8,000 steps = 8.3 epochs, 41 min, final loss ~0.009 (the five laptop students:
0.013-0.017). Served on the desktop, gate run from the Mac through an ssh tunnel.

| check | result |
|---|---|
| open loop, the dataset's own frames (seed 102) | median error 0.006 rad at step 7, 0.010 at step 15; max 0.029 |
| open loop, the twin's LIVE frames while the arm follows the teacher (replay) | the same: 0.005 / 0.012, max 0.029 |
| closed loop on its own training tables | 0 of 2 (seed 100 lost to a first-call timeout while the server compiled) |

So the frames the student is sent, the state order, the server's decoding and the execution path are all right, and
a model that reproduces the teacher's commands to ~0.01 rad on the teacher's states still fails on its own. How:
- seed 109: follows the reach for 10 s, 0.05-0.07 rad off the teacher's path and about 1 s behind, arrives at the
  grasp pose, then stays there for 10 s with the gripper wavering, then wanders off;
- seed 102: 0.04 rad off the path at 4 s, 0.11 at 6 s, never reaches the item.
Reading (mine): the targets are relative to the current state, so each chunk's small error adds to the last and
only the images can pull the arm back, which 8 (or 400) planner episodes with no off-path states do not teach; and
at the teacher's pauses one frame does not say that the pause is over. More steps on the same data would not fix
either. State dropout was already on (RLDX default 0.3). Untested: absolute or task-space targets, pauses trimmed,
recovery data in volume, a history input.

## Planner route: the planner itself registered as the skill (2026-12-09)

Code: `roplay/factory/planner/` (`tape.py`, `tasks.py`, `skill.py`, `gate.py`, `stages.py`). Specs:
`scripts/factory/example_planner_pick.json`, `example_planner_place.json`. Tests: `tests/test_factory_planner.py`
(fast), `tests/test_factory_planner_twin.py` (slow).

**Why.** Five learned students of the planner's pick failed the gate (0/10 each: the error builds up step by step),
and the tests showed the pipeline is sound. Rigid pick and place is what the planner already does, so on this
route nothing is trained: the planner is registered as the skill after it passes a gate in the twin. Learned
students stay on the `sim` route, for tasks that need learning.

**The route** (`route: "planner"` in the spec; `PIPELINES["planner"]` uses the real stages by default, only intake
is a stub):

| slot | stage | what it does here |
|---|---|---|
| evidence, sim_build | `TakesEvidence`, `TwinSimBuild` | unchanged |
| teacher | `PlannerTeacher` | unchanged: planner episodes on the job's tables, kept as evidence and as a dataset |
| student | `planner.stages:PlannerSkillStage` | no training; writes `manifest.yaml`, whose `entry` is the planner |
| gate | `planner.gate:PlannerGate` | runs that manifest through the registry on held-out seeds; absolute bars |
| register | `planner.stages:RegisterSkill` | writes `<name>.yaml` into `configs/skill_manifests/`, twin only |

**The skill** (`skill.py:PlannerSkill`). It is the existing code-skill form: `kind: scripted`, `run(ctx) -> Receipt`,
safety mode `rehearse`, no `policy` block, no weights. One run: read the scene and the robot's joints; plan and
rehearse the whole pick -> bin -> home in a private twin (`rehearse_grips`: up to 3 grip families, the clearance
gate on every physics step); if the rehearsal does not pass, stop there (`failed`, stage `plan`, nothing moved, with
the reason); else give the robot the rehearsed commands tick for tick (`tape.py`: every servo tick, gripper command
and pause the planner gave its twin, written down and played back through `servo` / `command_end_effector` /
`wait`). The robot it plays to is the registry's `GuardedRobot`, so every tick is checked before it is sent.
Provenance says what it is: `teacher: roplay.sim.rehearse:rehearse_grips`, note "nothing was trained; the
implementation is the planner itself", the job id, the commit.

Two additions to the manifest / registry, both small: `needs.scene: true` (a planner needs the table, the bin and
the items; the caller passes `SkillRegistry.run(..., scene=<TabletopMeas or Scene>)`, the registry refuses the call
without one, and only such a skill gets it as `ctx.scene`), and `ctx.real` (the planner skill refuses a real robot
until its manifest says `real_ok`, because playing a tape open-loop is only right in the twin).

**Tasks are data** (`tasks.py`). A task is a part of the rehearsed run, named by the planner tools at its ends, plus
what the hand holds at the start and the state check. The job picks one with `stage_options.student.task`:

| task | part of the run | starts with | success check on the twin's state |
|---|---|---|---|
| `pick` | start up to the drop | empty hand | item at least 1 cm above where it stood after the settle, nothing knocked |
| `place` | the drop and the way home | the item in the hand | item in the bin, nothing knocked |
| `pick_place` | all of it | empty hand | item in the bin, nothing knocked |

`place` does not plan from a full hand. It plays the rest of the plan its `pick` rehearsed (kept in the process,
by item), and only if the arm is still commanded where that rest starts (0.03 rad, the planner's own replay rule).
Without that plan it refuses and says so.

**The gate.** Each case is (table seed, item) in a fresh twin. The skill is loaded from the manifest and called
through `SkillRegistry.run` (checks, `GuardedRobot`, receipt), the same call system 2 would make. The case runner
is the sim route's (`gate.run_student_case`, now also taking the task's item kinds, its state check and a setup).
For `place` the setup is the `pick` task through the registry in the same twin; cases where that pick did not
succeed are "not set up" and are not counted. Every case ends as: success (state check passed), refusal (not a
success and the guard saw no tick: the rehearsal said no), stop (guard refusal, the twin's safety check, a reflex
hold), or failure (it moved and the state check failed). Gate seeds the teacher stage recorded on fail the gate by
name before anything runs.

**The verdict, and why it is defined this way.** On the sim route a student is compared with its teacher on the same
cases. Here the skill is the teacher, so there is nothing to compare with: the bars are absolute, per kind of table.
Pass iff, on every required kind of table: at least 20 counted cases (`MIN_CASES`), success / counted >= 0.5
(`teacher.MIN_SUCCESS`, the bar the factory already uses for the planner as a teacher), success / runs that moved
>= 0.9 (`MIN_ACTED_SUCCESS`), and 0 safety stops (`MAX_STOPS`). A refusal costs time only (nothing moved, the
reason is given), so it counts against the first bar only; a run that moved and did not finish is what must be rare.
Required = the kind of table the job's sim build made (`demo`). `random` tables are always run and reported, and
their numbers go into the registered manifest, but they do not decide: they put the table and the bin anywhere,
also on the floor, which a robot that stands still cannot reach. A job can require them (`gate.required`).
A failure names the bar and the reasons, e.g. "demo tables: 6/20 succeeded (30 %), under the 50 % needed; why not:
refusal: plan: no reachable grip x14".

**Register.** `RegisterSkill` adds the gate's rates to the manifest (`twin_eval`: one `Rate` per kind of table, with
successes, n, the per-kind counts, the seeds and the counts of refusals / stops / failures), leaves `real` empty and
`real_ok` false, and writes `configs/skill_manifests/<name>.yaml`, the folder `SkillRegistry.load()` reads. The
twin and the real robot share one embodiment id (`agibot_g2_omnipicker`), so "twin only" is those three fields plus
the note, not a separate id. It refuses a name the registry would not load (the toolbox's own `pick`, `place` ...:
hence `planner_pick`, `planner_place`) and a name another job registered. No machine paths are written.

**Jobs remember their stages.** `job.py status` / `list` used to recompute a job's state with the route's default
(stub) stages, so a job run with `--impl` read as `in_progress`. Every run already logs the implementations it
used; `runner.last_impls(job)` reads them back and `Runner.for_job(job)` builds the runner with them. The CLI's
`status`, `list` and `run` now use it (`--impl` changes one slot from there), and the console's `view.status` uses
the same function instead of its own copy.

### Measured, first run: torso off, right arm (this Mac, 2026-12-09, commit 7a99f7e, 3 case processes)

These are the first run's numbers, kept as the torso-off row. The jobs were then re-run with the torso free and
every arm allowed, and the registered manifests now hold those numbers: see "Reach refusals" below.

Two jobs, real stages, both `done`: `planner_pick_1209` and `planner_place_1209` (under `~/roplay_data/factory`).
Items: can, paper cup, cube, sock roll. Right arm, torso off (the teacher's settings on demo tables). Evidence: the 8
Ray-Ban specs of 12-08 (sock roll allowed unseen). Sim build: 6/6 demo tables stand. Teacher: 10/12 episodes on demo
seeds 0-11 (failures: touched paper x1, no reachable grip x1), with the three colour cameras, 30 MB.

Gate, held-out seeds, first task item of each table:

| skill | tables | seeds | counted n | success | refused before moving | safety stops | failed after moving | not set up |
|---|---|---|---|---|---|---|---|---|
| planner_pick | demo | 1000-1029 | 30 | 18 (60 %, 95 % CI 42-75 %) | 12 | 0 | 0 | - |
| planner_pick | random | 1000-1029 | 30 | 0 (0 %, 95 % CI 0-11 %) | 30 | 0 | 0 | - |
| planner_place | demo | 1000-1049 | 30 | 30 (100 %, 95 % CI 89-100 %) | 0 | 0 | 0 | 20 of 50 |
| planner_place | random | 1000-1029 | 0 | - | - | 0 | 0 | 30 of 30 |

Per item kind (success / counted n):

| skill, tables | can | paper cup | cube | sock roll |
|---|---|---|---|---|
| planner_pick, demo | 7/11 | 5/11 | 2/4 | 4/4 |
| planner_pick, random | 0/11 | 0/8 | 0/7 | 0/4 |
| planner_place, demo | 11/11 | 7/7 | 5/5 | 7/7 |

- Verdicts: both PASS on the demo tables (the required kind). Neither would pass with random tables required.
- Reasons. Pick, demo: all 12 refusals are "plan: no reachable grip" (the item is out of the right arm's reach from
  the fixed stance; the planner's own line is "move the robot ~1 cm closer"). Pick, random: no reachable grip x17,
  the rehearsal touched something x8 (can 4, bin 3, sock 1), drop failed x4, slipped at lift x1; every one ended as
  a refusal, nothing moved. Place: the 20 + 30 cases not set up are those same pick refusals.
- When the skill moved it succeeded: 18/18 picks and 30/30 places on demo tables. No guard refusal in any run; top
  joint speed 0.285 rad/s under the 0.3 cap.
- Duration of the skill's own motion in successful runs (robot time): pick 13.4 s mean, 20.9 s longest; place 18.7 s
  mean, 27.8 s longest. Per kind (mean): pick can 13.1, paper cup 12.2, cube 18.4, sock roll 13.1 s; place can 17.4,
  paper cup 19.9, cube 17.7, sock roll 20.1 s. Before it moves, the rehearsal takes wall time: 10.9 s mean per pick
  case on demo tables here, 19.4 s on random tables (129 s the longest case).
- Wall time of the stages: teacher 332 s (12 episodes with cameras, no depth, no shadows), pick gate 364 s (60
  cases), place gate 484 s (80 cases).

What the pass means, and does not. In the twin the skill's rehearsal and its run see the same world, so a passed
rehearsal nearly decides the run. The gate therefore measures how often the planner finds a clean plan (60 % of
demo cases), that the registry path, the guard and the replay keep that plan intact (48/48 runs that moved), and
that it refuses instead of moving when it has no plan. It does not measure perception error or the real gripper.
A3's own bar for the planner is 80 % of items; 60 % is under it. The gate's 50 % bar is the factory's teacher bar,
not a claim that 60 % is good enough for the demo.

### Not done / open
- Not wired into the live orchestrator or the brain (out of scope this round). Nothing loads
  `configs/skill_manifests/` at run time; the console's library view lists the two new entries.
- Twin only. Nothing ran on the robot or the Thor.
- The `pick_place` task (one skill for the whole run) has unit tests but no registered job.
- A registered skill is tied to the code it was gated on by `version` / `provenance.commit` only. A planner change
  does not re-run a finished job by itself: re-run it with `--force`.
- The plan a `pick` leaves for `place` lives in the process's memory, keyed by the item's id. After a restart, or a
  new look that renames the item, `place` refuses.
- Torso and arm choice: measured in "Reach refusals" below (the first run had the torso off and the right arm only).
- `min_success` 0.5 and `min_acted_success` 0.9 are stated choices, not fitted to anything.

### To expose it to system 2 later
1. `roplay/orchestrator/tools.py` (`ToolBox`): add `registry.tool_specs(embodiment_id)` to its specs and route a
   registry name to `skills.run_skill(name, objects, args)` after resolving the item. `SkillToolBox` in
   `tests/test_skill_registry.py` is that change as a test double (docs/research/skill_factory.md, "(a)").
2. `roplay/sim/skills.py` / `roplay/runtime/g2/rehearsed.py`: a `run_skill` that calls `registry.run(name, robot,
   objects, args, holding=<held item>, doing=self._doing, scene=<the look's TabletopMeas, with what is already in
   the bin>)` and sets `held` from the receipt's `holding` / `arm`. The `scene=` argument is new with this route.
3. Decide what the decider is offered: `planner_pick` beside the toolbox's own `pick`, or in its place.
4. The real robot needs more than wiring. The registry's `rehearse` mode asks the caller for a rehearsal record,
   the planned `RehearsedSkills.run_skill` refuses rehearse-mode registry skills, and this skill refuses `real`
   until `real_ok`. On the robot the grasp and the release must stay closed-loop as in `RehearsedSkills.pick` /
   `discard` (finger stall, lift probe, the tube round the rehearsed path, the fresh-look check), so the skill's
   last step there should be those, not the open-loop tape. Then robot-day trials fill `real` and a person sets
   `real_ok`.
5. Load the registry at session start (`SkillRegistry.load()`), and have the session say "rehearsing" while a call
   plans (10-20 s here; unmeasured on the Thor).

### Reach refusals: settings, the random tables, and the new default (2026-12-09, commit 34f9b3a)

Question: why does pick stop at 60 % on demo tables and 0/30 on random ones, and does a setting that already exists
fix it? Everything below is the pick skill through the registry, in the twin, 3 case processes.

**Settings that exist** are job settings, no code fork: `stage_options.student.torso` (the planner may lean / change
its crouch) and `stage_options.student.arms` (`null` = every arm). There is no base or stance setting to switch on:
the planner has one (`GrabPlanner(allow_base=...)`, `StanceChooser`, up to 25 cm / 0.35 rad), but
`roplay.sim.rehearse.rehearse` builds its skills with `stationary=True`, and the registry's guard refuses
`shift_base` in a skill. `teacher.stance_for` only names the start pose of a kind of table.

Same held-out seeds 1000-1029, first task item of each table (success / n; every non-success was a refusal before
moving; 0 safety stops and 0 failures after moving in every row):

| setting | demo tables | why not (demo) | random tables | why not (random) |
|---|---|---|---|---|
| torso off, right arm (first run) | 18/30 | no reachable grip 12 | 0/30 | no reachable grip 17, rehearsal touched 8, drop failed 4, slipped 1 |
| torso off, every arm | 18/30 | no reachable grip 10, drop failed 1, slipped 1 | 0/30 | no reachable grip 17, touched / too close 10, drop failed 2, slipped 1 |
| torso on, right arm | 20/30 | no reachable grip 5, slipped 3, too close 1, a planned lean refused by the twin's speed check 1 | 0/30 | no reachable grip 11, touched 14, slipped 2, drop failed 2, not home 1 |
| torso on, every arm | 23/30 | no reachable grip 5, slipped 2 | 0/30 | no reachable grip 10, touched / too close 16, drop failed 3, slipped 1 |

Torso on with every arm, against torso off with the right arm, on 90 demo cases (seeds 1000-1089), paired:

| setting | success | 95 % CI | can | paper cup | cube | sock roll | planning wall time per case |
|---|---|---|---|---|---|---|---|
| torso off, right arm | 51/90 (57 %) | 46-66 % | 20/28 | 9/24 | 11/20 | 11/18 | 8 s mean, 39 s longest |
| torso on, every arm | 64/90 (71 %) | 61-80 % | 22/28 | 15/24 | 13/20 | 14/18 | 25 s mean, 110 s longest |

It passed 14 cases the other failed and failed 1 the other passed (McNemar p 0.001). 12 of its 64 successes use the
left arm, which is only usable with the torso free (every arm with the torso off changed nothing: 18/30 both ways).
Its 26 refusals: no reachable grip 15, slipped at lift in the rehearsal 4, touched or too close 6, a planned lean
refused by the twin's own speed check 1. The cost is planning time, about 3x.

**New default.** Torso on with every arm clearly wins on demo tables, so both example specs now set
`"student": {"torso": true, "arms": null}`, and both jobs were re-run to `done` with it (the teacher stage was not
re-run: its 12 episodes are still torso off, right arm). Place had to follow pick: a left-arm pick's plan opens the
left gripper, which a right-arm-only place manifest may not command. The registered manifests now hold:

| skill | tables | seeds | counted n | success | refused before moving | safety stops | failed after moving | not set up |
|---|---|---|---|---|---|---|---|---|
| planner_pick | demo | 1000-1089 | 90 | 64 (71 %, 95 % CI 61-80 %) | 26 | 0 | 0 | - |
| planner_pick | random | 1000-1029 | 30 | 0 (95 % CI 0-11 %) | 30 | 0 | 0 | - |
| planner_place | demo | 1000-1049 | 38 | 38 (100 %, 95 % CI 91-100 %) | 0 | 0 | 0 | 12 of 50 |
| planner_place | random | 1000-1029 | 0 | - | - | 0 | 0 | 30 of 30 |

Per kind: pick demo can 22/28, paper cup 15/24, cube 13/20, sock roll 14/18; place demo can 13/13, paper cup 11/11,
cube 5/5, sock roll 9/9. Motion time of a successful run: pick 14.6 s mean (21.6 longest), place 22.9 s mean (44.7
longest: the torso comes back too). Top joint speed 0.285 rad/s, no guard refusal. Gate wall time: pick 1034 s (120
cases), place 748 s (80 cases). The first run's gate files are kept in each job's
`stages/06_gate/previous_torso_off_right_arm/`. 71 % is still under A3's 80 % bar. The torso is not cleared on the
real robot (it needs `RealG2(torso=True)` and the robot-day torso check); these manifests are twin only as before.

**A step forward is not what the demo refusals need.** The refused demo items are the far ones (mean 0.83 m ahead,
against 0.71 m for the successes; the near edge is at 0.48 m). A base step was emulated without touching the planner
by moving the whole demo scene toward the robot (torso off, right arm, seeds 1000-1029): as is 18/30, 5 cm closer
16/30 (2 new successes, 4 lost: the bin and the table edge come closer too), 10 cm closer 0/30 (no reachable grip
17, slipped 5, gripper within 20 mm of the bin at the drop 7, touched 1). Best of "as is" and "5 cm closer" per item: 20/30.
The other arm with the torso free gave more (23/30) than any single step.

**Random tables: the 0/30 is the table generator and the start pose, not items out of reach.**
- Items. Against the arms' reach maps (kinematics only: no collisions, no balance), all 30 random items are inside
  some arm's reach at some torso pose (150 sampled torso poses). At the start torso only 4/30 are inside the right
  arm's map and 10/30 inside either arm's (demo: 30/30 for the right arm). The reason is the start pose: a random
  table starts the twin in its upright ready pose (hands held out over the table), a demo table in the real crouch.
- The bin. `random_tabletop` puts the bin on the floor past the table's end in 13/30 cases; the planner says it is
  2 cm to over 60 cm out of reach with the item held, and no variant below got a single one of these. Otherwise the bin is
  on the table 20 cm in and 40 cm to the side, where the arms are parked: within 11 mm of the upright hand in 7/30
  cases, and touching the right forearm in the crouch.
- Items in the hand at the start: in 6/30 cases an item is spawned touching the parked arm. 22/30 cases have at
  least one of these three problems before anything moves. `demo_table` avoids all three (its bin is at the far
  side, its items keep 6 cm from the parked arm).
- The pick skill rehearses the whole pick -> bin -> home before it moves, so a bin it cannot drop into refuses the
  pick too.
- The same random tables with the robot in the real crouch (scratch measurement, registry path, torso off): right
  arm 0/30 (no reachable grip 9, touched the bin 11, slipped 4, drop failed 3, touched an item 3); every arm 1/30
  (another draw of the item kinds); tables drawn over the twin's coverage ranges (`random_tabletop(stance=...)`),
  right arm: 4/30, all four with the bin on the table (4/15), 0/15 with the bin on the floor.
- "The rehearsal touched something" x8 in the first run: 5 are an item already in contact with the parked gripper at
  the start (seeds 1005, 1012, 1022, 1025, 1029: e.g. gripper 39 mm inside a can), 3 are the table bin standing
  within 11 mm of where the right hand rests, so coming home breaks the 20 mm clearance (seeds 1011, 1023, 1026).
  None is clutter the planner could route around: the contact is there before the first move, or at the home pose.

So `random` as it stands tests the generator's layout more than the skill. A fair random kind for a stationary pick
would be the demo recipe varied: the robot in the real crouch, the table drawn over the coverage ranges (near edge
0.35-0.70 m, turned up to 15 deg, the real heights), the bin on the table at its far side clear of the parked arms,
items kept 6 cm from the parked arm. That is `demo_table` plus a stance draw; it was not built (it belongs in the
table generators and the sim build, which another branch is editing). A base move is what the floor-bin cases are
missing (a turn or a step of up to half a metre before the drop); it is not what the demo refusals are missing.

Not done in this follow-up: no base or stance option was added (none exists to switch on; adding one means
`rehearse(stationary=False)` and a base command through the guard); no new table kind; the teacher stage was not
re-run with the torso on; the torso-on setting was not measured on the fair random kind (it does not exist);
`sim_build.py`, the asset files and the off-limits files were not touched.

### Table kinds, measured bodies downstream, the stationary table (2026-12-09, branch factory-integration, commit bcadec6)

Code: `roplay/factory/tables.py`, `roplay/sim/grasp_bench.py:stationary_table`, `roplay/factory/planner/gate.py`
(version 2). Tests: `tests/test_factory_tables.py`.

**Table kinds are data.** `tables.TABLE_KINDS` holds each kind's start pose and arms, its generator, and whether it
draws its items from the task's kinds. `tables_for` / `stance_for` / `task_items` read it; the sim build, the
teacher, both gates and the console preview name a kind and no longer list `demo | random`. A new kind is one entry
(a test adds one and gates on it without touching a stage).

| kind | start | table | bin | items | gated by default |
|---|---|---|---|---|---|
| `demo` | real crouch, right arm | the real one | the real one | its own draw of 3-6 twin kinds; a task picks its kinds among them | yes |
| `stationary` | real crouch, right arm | the real one's size at a drawn stance | the real one, where it is for the robot | 3-6 of the task's kinds | yes |
| `random` | upright ready pose, every arm | random | on the table by the hands, or on the floor | 3-6 of the task's kinds | no (unchanged, by option) |

**The stationary kind** is the demo recipe varied, for a skill that stands still. Per seed: a stance drawn over the
twin's coverage ranges (`configs/twin_coverage.yaml` through `coverage.draw_stance`: near edge 0.35-0.70 m ahead,
turned up to 15 deg, the real heights, the table off to the side); the demo table's size; the real bin at its real
place in the robot's frame, standing on the table and 6 cm clear of the arm parts at its height; items in the demo
work area as the robot sees it (0.58-0.88 m ahead), one of each task kind first, 4 cm from each other and the bin,
6 cm from the parked arm, 6 cm in from the near edge. A stance that cannot hold the bin and 10 cm of work area on
the table is drawn again. Every number is a named constant with its source (the coverage file, `demo_table.yaml`,
`demo_table`'s and `random_tabletop`'s own margins). Over seeds 1000-1089 with the four task kinds: 3.6 items a
table (2 at least), each kind on 65-76 of 90 tables. Tests check on built twins that no arm or gripper part starts
within 20 mm of an item or the bin.

**Measured kinds reach every stage.** A body the sim build measured from video exists in the twin's kinds only
inside `scene_kinds(recipe)`. That helper now lives in `tables.py`, and every stage builds a job's tables through
`with job_tables(job) as tables_for:` (teacher, the sim route's gate, the planner gate's case list; the preview
uses `scene_kinds` on the scene it shows). The planner gate's case workers are separate processes, so each case is
handed the recipe and enters `scene_kinds` itself. Two fixes this needed: the sim build puts a measured body on a
kind that draws the task's kinds (`stationary`; it used to force `random`, where the planner is 0/30), and a demo
table always draws from the twin's own kinds, so a seed's demo table is the same table in every job (inside
`scene_kinds` it used to draw measured kinds too).

**The verdict, as fixed before this round's sweeps.** On every kind of table that has counted cases: at least 20
cases, 90 % of the runs that moved succeed, 0 safety stops. On the required kind (the job's scene: demo for the two
skill jobs) also 50 % success. The success rate on the other kinds is reported and written into the manifest, not
required: at a drawn stance the robot can stand up to 22 cm further from the work than at the demo table, and a
refusal there is the right answer for a skill that cannot step. This is stricter than before (a failure after
moving or a stop on any kind now fails the gate) and less than "required like demo". As measured, stationary would
also have passed the 50 % bar for both skills; a job can ask for that with `gate.required: ["demo", "stationary"]`.

**Measured (this Mac, 3 case processes; torso on, every arm).** Jobs `planner_pick_1209` and `planner_place_1209`
re-run to `done` (sim build version 3 and the teacher re-ran: 10/12 as before); the manifests' `twin_eval` now hold
demo and stationary. Random tables are no longer gated by default; their last numbers are in "Reach refusals" above.

| skill | tables | seeds | counted n | success | refused before moving | safety stops | failed after moving | not set up |
|---|---|---|---|---|---|---|---|---|
| planner_pick | demo | 1000-1089 | 90 | 64 (71 %, 95 % CI 61-80 %) | 26 | 0 | 0 | - |
| planner_pick | stationary | 1000-1089 | 90 | 67 (74 %, 95 % CI 65-82 %) | 23 | 0 | 0 | - |
| planner_place | demo | 1000-1049 | 38 | 38 (100 %, 95 % CI 91-100 %) | 0 | 0 | 0 | 12 of 50 |
| planner_place | stationary | 1000-1079 | 59 | 59 (100 %, 95 % CI 94-100 %) | 0 | 0 | 0 | 21 of 80 |

Per item kind on stationary tables (success / n): pick can 16/19, paper cup 18/24, cube 11/22, sock roll 22/25;
place can 15/15, paper cup 16/16, cube 8/8, sock roll 20/20. Pick refusals on stationary: no reachable grip 17,
slipped at lift in the rehearsal 4, the two grippers 1 mm apart 1, touched the bin 1. The not-set-up place cases are
pick refusals of the same kinds (no reachable grip 16, slipped 4, grippers too close 1). Motion time of a successful
run on stationary tables: pick 14.7 s mean (28.6 longest), place 22.1 s mean (37.5 longest). Top joint speed
0.285 rad/s, no guard refusal. Gate wall time: pick 1130 s (180 cases), place 801 s (130 cases).
What decides a pick on a stationary table is how far the item is, not the stance or the size draw: 0.58-0.78 m
ahead 47/52, 0.78-0.88 m ahead 20/38. By where the near edge was drawn: 0.35-0.47 m 17/23, 0.47-0.59 m 27/35,
0.59-0.70 m 23/32 (no difference). The cube is the weak kind (11/22; 3/12 in the far band).

**Two jobs with measured bodies, through the planner route to a gate verdict** (pick, torso on, every arm,
stationary tables, seeds 1000-1039, the first two task items of each table; job folders and the Ray-Ban clips stay
on this Mac, outside the repo). Both jobs FAIL the gate on the 50 % bar; no run failed after moving, no stops.

| job | item | body the sim build made | pick success | why not |
|---|---|---|---|---|
| Ray-Ban items | white toy | box 70 x 68 x 46 mm (video) | 16/41 (39 %) | no reachable grip 21, slipped at lift 3, touched the bin 1 |
| Ray-Ban items | black marker | lying box 171 x 19 x 18 mm (video) | 0/31 | no reachable grip 31 |
| HOT3D clip-002521 | white mug | box 106 x 94 x 82 mm (video; truth 106 x 92 x 90) | 0/38 | slipped at lift 17, the bin out of reach with it held 12, no grip fits or is clear 8, out of reach 1 |
| HOT3D clip-002521 | parmesan can | twin kind `can` | 31/39 (79 %) | no reachable grip 4, touched the bin 3, touched a can 1 |

- The size draw (+-8 %) is not the limit. By thirds of the draw: white toy 5/15, 6/14, 5/12; white mug 0/16, 0/14,
  0/8; marker 0/14, 0/10, 0/7.
- The shape is the limit for two of the three bodies. The marker as a lying 18 mm box has no grip at any distance
  (0/9 near, 0/11 mid, 0/11 far; the fingertips reach 16 mm below the grip point). The mug as a solid box is 82 to
  102 mm across its two narrower sides after the draw, against 108 mm of usable opening (117.8 mm less the 10 mm
  the planner keeps), at 0.36 kg: 17 of 38 find a grip and lose the box at the lift, 12 can only hold it in a way
  that does not reach the bin, 8 find no grip that fits or is clear. A real mug is held by its rim or handle; the
  box has neither.
- The toy is limited by distance like the twin's own cube: 13/19 nearer than 0.78 m, 3/22 beyond.
- The teacher stage in these jobs ran with its own defaults (torso off, right arm): 0/6 and 2/6. The gate's skill
  setting (torso on, every arm) is the student's, not the teacher's.

**Out of scope, named: the mobile-skill gap.** A bin on the floor or beside the table, an item more than about
0.8 m ahead, a table the robot is not parked at: these need a base move or turn before or during the task. The
planner has a stance chooser, but `rehearse()` runs it stationary and the registry's guard refuses base commands
in a skill. The stationary kind deliberately leaves those cases out; `random` still contains them.

**Not done in this round.** No base or stance option; no finer body shapes for measured items (a hollow mug, a
round marker standing or lying as filmed); the teacher stage does not take the student's torso / arm setting; the
measured-body jobs registered nothing (their gates failed) and their items were not tried with other grips; random
tables were not re-run; nothing ran on the robot.

## Teleop route: the first learned task, capture, intake, training job, gate (2026-12-09, branch teleop-route)

Decision this follows: rigid pick and place are planner skills; training is for what the planner cannot do; the
model is RLDX-1.1 only (the version with the quantised runtime for the Thor); the teacher is a person
teleoperating the real robot. No teleop episode exists and the GPU desktop could not be reached, so nothing was
collected or trained. What was built is everything from a raw recording to the training command, tested with
synthetic episodes from the twin. Code: `roplay/factory/teleop/`. Scripts: `scripts/factory/teleop_check.py`,
`teleop_synth.py`, `example_teleop_close_box.json`, `rldx_train_desktop.sh`. Tests:
`tests/test_factory_teleop.py` (fast), `tests/test_factory_teleop_twin.py` (slow). Operator's checklist:
`docs/teleop_collection_day.md`.

### 1. Which task first

The robot: two 7-joint arms, each with an OmniPicker (two parallel fingers, 120 mm open, about 108 mm usable, no
force control from us; `configs/robots/agibot_g2_omnipicker.yaml`), a head colour + depth camera, a colour camera
on each wrist, every joint capped at 0.3 rad/s near people. The planner (`rehearse_grips`) picks one rigid item
and puts it in the bin; it has no tool for an item with a joint, a soft item, a liquid, or a held tool pressed on
something. The twin has rigid items and one articulated one (the demo-2 burger clamshell,
`roplay/sim/articulated.py`, with `lid_angle` / `is_closed`); it has no cloth, liquid or grains.

Published single-task fine-tunes (numbers read from the papers by a search agent on 12-09 through a page
summariser: spot-check before quoting them elsewhere):

| candidate | why the planner fails | can the gripper do it | automatic check, twin | automatic check, robot | published demos -> success | episode |
|---|---|---|---|---|---|---|
| **close a hinged lid (burger clamshell)** | no tool for a jointed item; the eyes and the planner treat the box as a closed box | yes: a closed gripper pushes the lid over its hinge (done in the twin by a script, below) | exists today: lid angle under 5 deg, box not shoved | a fresh look: one closed box of the known size where it stood | 50 -> 84 % open cup lid, 88 % slide ziploc (ACT, 2304.13705); 50 -> 85 % cabinet (Mobile ALOHA, 2401.02117); RLDX-1 report 40-108 per task (2605.03269) | 8-14 s at human speed; 20-45 s under our cap |
| fold a small towel, flat start | no model of cloth, no grasp of an edge | yes for a pinch on a corner; two arms | none (no cloth in the twin) | mask area before / after from the head camera | 20 -> 100 % of 5 trials (Open-TeleVision, 2407.01512); 40 -> 100 % of 10 (HumanPlus, 2406.10454); 250-284 -> 70-75 % with more variety (UMI 2402.10329, Diffusion Policy 2303.04137) | 20-50 s at human speed |
| sock roll / laundry from a pile | same, plus a crumpled start | pinch only | none | hard (what counts as rolled) | thousands of demos or 100+ h (ALOHA Unleashed 2410.13126: 8.7k; pi0 2410.24164) | 1-5 min |
| pour (grains) | no tilt tool, nothing knows where the contents go | yes (hold a cup, tilt the wrist) | none (no grains); small balls would be cheap to add | weigh the target cup, or count by camera | 62 -> staged score 71 (RLDX-1 report); 90 -> 79 % (Diffusion Policy); GR00T N1 67.5 % (2503.14734) | 15-30 s |
| insert (straw into a lid, plug) | millimetre contact, no force sensing | marginal: parallel fingers, no touch | possible for rigid parts, not built | part seated: camera | 50 -> 96 % easy slot, but 100 -> 20-33 % tight parts (ACT velcro; RLDX-1 plug) | 10-40 s |
| wipe the table | no pressed, sliding contact | yes with a held sponge | path coverage only (no stain model) | stain mask before / after | 50 -> 95 % only with co-training, 50 % without (Mobile ALOHA) | 30-45 s |
| bag an item (paper bag) | the bag gives way and tips | yes, one hand holds the bag | none (a rigid box would stand in) | item inside: camera from above | no per-task counts published (pi0, GO-1: figures only) | 20-60 s |

Episode lengths for the candidates other than the lid are the papers' or estimates from them, not measured here.

**Recommended: close the burger box's lid.** It is the only candidate with a success check that already runs in
the twin, it needs one arm and no grasp, an episode is short, a reset takes seconds, nothing spills, it is a
demo-2 prop, and the published evidence for this family is the strongest per demo (about 50 demos for about
85 %). After five failed students the first learned task should have as few unknowns as possible.
**Runner-up: fold a small towel in half from a flat start**: the first task where learning is beyond argument and
the step toward laundry, with good published numbers for a fixed start (20-40 demos, small trial counts), but it
needs both arms and has no twin check, so its gate would be real trials only.

Said plainly: a script closes this lid in the twin (it is the stand-in operator below), where the hinge is ideal
and the box's pose is known exactly. So the twin does not show that this task needs learning. On a real
paperboard box (a crease that springs back, a tab, a pose from the eyes) a fixed stroke may or may not do; that
was not tested. If the point of the first task is to prove the pipeline on something only learning can do, pick
the towel and accept a gate without the twin.

### 2. Teleop capture: what exists, what is missing

Searched: this repo, `docs/`, the GDK docs copied on 11-28 (`~/roplay_data/visit_1128/gdk`), the Thor copy of
12-05, the laptop archive, and RRC's checkout on this Mac (`~/rd-rrc-release`, branch america/agibot-g2).

Exists:
- **Nothing in RoPlay teleoperates the G2's arms or records a real episode** (joints + commands + camera frames).
  The Quest and Ray-Ban recorders film a person, not the robot. `RealG2.camera_frame` is not implemented;
  `EpisodeRecorder` is twin only. Real runs log joints at 25-50 Hz and single frames, never together.
- GDK reads a recorder could use (untested by us for this): joint states with a ns timestamp (about 100 Hz),
  gripper position and effort, camera images with ns timestamps at 30 fps (head 640x400, wrists 1280x1056), and an
  `Env.get_observation()` the docs describe as meant for imitation learning and teleoperation.
- Vendor teleop on the robot: processes `teleop_main_node`, `pico_adapter` and `dds_record` were running at idle
  on 11-23, and the HMI proxy lists `/remote/vr_data` and Record / Replay requests. The G2 manual says VR
  teleoperation and data collection need "additional data collection and teleoperation kits" (a headset running
  the vendor's app; the online platform is bought separately). Nobody here has run it.
- The GDK documents joint impedance with low gains as fit for "drag teaching" (guiding the arm by hand). Never
  tried on our unit; no zero-torque mode was found.
- RLWRLD's RRC (the internal tool to prefer): headset / tracker teleoperation and a data saver that writes
  LeRobot v2.1 (one synchronous table per episode: `observation.joint_position`, `action`,
  `observation.images.<camera>`, `next.success`). It has **no G2 + OmniPicker config**; its G2 driver runs on an
  external x86 PC and has no gripper control; the G2 configs that exist are on branches not on this Mac and
  assume a dexterous hand (its own hand-off note says so).

Missing or unknown:
- A working teleop path for our G2 with the stock grippers. Three ways, none built: (a) the vendor kit, plus a
  converter from its recordings; (b) RRC with a G2 + OmniPicker config and gripper control added; (c) our own:
  a headset pose source into the arm IK we already have, streamed through the guard, with a GDK recorder on the
  Thor. Which is quickest depends on hardware nobody has listed.
- **What the user must physically have: unknown.** No document says the team owns the vendor kit, a Pico, Vive
  trackers or gloves. One note says a Quest is available, another dropped it. Needed in any case: a headset the
  chosen stack supports, the e-stop, a second person, the boxes.
- Whether camera timestamps from the GDK are capture times (the intake checks the result either way).
- Hand guiding as a fallback: it gives no command stream (the action would be the next measured state) and puts
  a person's arm in the pictures; not recommended for the first set.

What the `human_data` route's intake expected before today: nothing. The teacher slot was a stub that passed on
any file in `demos/` without reading it.

### 3. What was built

**Raw recording** (`recording.py`, "roplay_teleop/1"): one folder per episode: `meta.json` (task line, the
operator's ok / not ok, a layout number, each stream's nominal rate), `joints.npz` (timestamps, measured
positions and commands by the robot's own joint names, gripper positions and commands in the robot's units) and
per camera an mp4 with one timestamp per frame. Every stream keeps its own timestamps: the intake aligns them,
so it can see what a recorder that aligns would hide. An episode that is already one synchronous table (what
RRC's saver writes) enters through `from_frame_table`; the reader from an RRC dataset is not built (no G2 config
to read names from).

**Checks** (`validate.py`; limits in `IntakeLimits`: the speed cap, arm lag and servo period from the robot
profile, the rest stated choices a job can override in `stage_options.teacher.limits`):

| check | rejects when | default |
|---|---|---|
| meta, verdict, cameras | wrong robot, no task line, no ok / not ok, a camera missing | all three colour cameras |
| timing, per stream | timestamps go back; rate off its nominal one or under the training rate | 5 %; 30 Hz |
| drops, per stream | a hole longer than 3 training frames; more than 1 % of samples lost | 100 ms; 1 % |
| stale | joint readings repeat while the command has been moving; in a synchronous table, frames repeat on every camera at once | 1 % |
| command lag | the measured joint does not trail its command by 0 to 3 arm lags (cross-correlation) | 0-234 ms |
| camera sync | image motion (frame-to-frame change) is more than 1.5 camera periods from joint motion | 50 ms |
| range | a command outside the robot's safe ranges and wrist rules; a reading past the joint limits | the profile's |
| speed | a commanded or measured joint over the cap, or an action step over it at the training rate | 0.3 rad/s + 5 % |
| idle | a pause over 2 s inside the motion; over 30 % idle | 2 s; 30 % |
| length | under 3 s or over 90 s of motion | |

Idle time at both ends is cut to half a second; nothing else is changed. An episode the operator marked not done
is kept, labelled, and not trained on. Not checked: the 0.25 m/s link-point limit (the replay audit below runs
under the twin's own check of it).

**Intake** (`intake.py`): accepted recordings are put on the training clock (30 Hz): state and commanded path by
linear interpolation, the gripper command held, `action[k] = commanded[k + 1]` as in the twin episodes, each
camera's nearest frame fitted to 192x320. They are written with the twin teacher's own `EpisodeWriter`
(roplay_episodes/1), `seed` = the layout number. From there the existing converter (`lerobot21.convert`) makes the
RLDX set, holding out whole layouts. No second converter.

**Stages** (`stages.py`; the `human_data` route's defaults in `PIPELINES` now):

| slot | stage | |
|---|---|---|
| teacher | `TeleopDemos` | checks and writes the dataset; waits until `human_demos_wanted` good episodes on `min_layouts` layouts are there, saying how many more and why the rest were rejected |
| student | `RldxTrainJob` | converts (parquet staged where pyarrow is missing), writes `train.json` and `train.sh`, and waits; base model, script, data folder, steps and batch come only from the spec; a base whose name does not start with `RLDX-1.1` is refused (the overfit test of 12-09 ran on the RLDX-1 base, and the desktop script falls back to it when `BASE` is unset). When `checkpoint.json` is put in its folder it writes the skill's manifest from the `pick_rldx` template |
| gate | `LearnedGate` | below |

A wart: a stage that waits for a person reports the job state `needs_human_demos`, also when what it waits for is
a training run or real trials. The reason and the `needed` block say which. The register slot is still the stub.

**The gate of a learned skill** (constants in `stages.py`, stated before any student exists):
1. Replay audit: training episodes replayed through the registry and its guard in the task's twin. Any guard
   refusal fails the gate.
2. The student in the twin on held-out layouts, judged by the task's state check (`tasks.judge_closed`: lid under
   5 deg, the box within 2 cm and 20 deg of where it stood, nothing else knocked). Always run and reported.
   Required (at least 20 cases, 80 %, no stop) only with `twin_required`: a student trained on real camera images
   is not expected to act right on rendered ones, and nothing measures that gap yet.
3. Real trials on layouts the student did not train on, read from `real_trials.jsonl`: at least 20, 80 % success,
   no safety stop. Until the file exists the gate waits and says what to run. On the robot, success is a fresh
   look that reads one closed box where it stood, confirmed by the operator.

80 % is A3's own bar for the planner and sits under what 50 demos gave in the papers above (84-88 %); it is a
choice. With 20 trials, 16 successes pass and the 95 % interval is 58-92 %: this gate cannot tell 80 % from 65 %.

**Learned tasks are data** (`tasks.py`): task line, twin world per seed, state check, optional scripted operator.
`close_box` uses a variant of the clamshell asset (`configs/items/clamshell_burger_creased`) whose lid stays where
it is left. Its hinge friction is assumed, not measured.

**Synthetic teleop** (`twin.py`): a scripted operator pushes the lid shut with a closed gripper; `TwinTap` (the
twin teacher's recorder underneath) writes raw streams the way a robot recorder would: joints at 100 Hz, three
cameras at 30 Hz taken at the first joint sample after each camera period, so camera timestamps jitter up to
10 ms.

Changes outside the new package: `gate.run_student_case(world=...)` (a case's twin from a task instead of a table
kind), `gate_policies.ReplayEpisode` (replay one episode by index), `PIPELINES["human_data"]`, and the runner test
that relied on the stub teacher.

### 4. Synthetic end to end (this Mac, one process, 12-09)

Ten scripted episodes, layouts 0-9, three cameras, no shadows: 21-43 s of robot time each, 18-34 s of wall time
each once the model is built. The script shut the lid on 7; on 3 (the box furthest away) its last press was out of
reach, the lid stayed 11-18 deg open, and the episode was kept as "not done".

- Intake: 10 of 10 accepted; 7 good on 7 layouts, 204 s of motion. Top commanded speed 0.20-0.25 rad/s; measured
  joints 30-60 ms behind commands; image motion within 40 ms of joint motion on the head and right wrist cameras
  (correlation 0.31-0.51). On one episode the correlation was too weak to measure on any camera (a warning, not a
  rejection), and the left wrist camera never sees motion. 45 s for the ten.
- Conversion: 6 episodes / 5,342 frames to train on, layout 7 held out; the checker finds no error. 14 of 21
  action dimensions are constant (left arm, waist, both grippers: the stroke uses a closed right gripper), which
  RLDX masks. The Mac has no pyarrow, so the tables are staged and `train.sh` finishes them on the desktop.
- The job stops at the student slot with the training command (below).
- Replay audit on all 7 good episodes: 0 guard refusals, top speed 0.25 rad/s, the lid shut again 7 of 7 (23 s).
- In the slow test (3 episodes, a made-up `checkpoint.json` in place of training): a do-nothing policy that
  claims "done" fails the gate ("lid still 102 deg open"); the replay policy passes the twin part; the gate then
  waits for real trials; 18 of 20 made-up trials pass it; trials on trained layouts fail it.
- Faults put into recordings are each rejected by name: late camera timestamps (150 and 200 ms), dropped frames,
  a hole in the joint stream, timestamps going back, frozen readings, a command past the elbow rule, a gripper
  command out of range, a reading past the joint limits, motion at three times the cap, a 3 s pause, too short,
  no verdict, a missing camera, commands and states swapped, another robot.

### 5. To start training, once episodes and the desktop exist

On the Mac:

    python scripts/factory/job.py new scripts/factory/example_teleop_close_box.json --id close_box_v1
    cp -R <recordings> ~/roplay_data/factory/close_box_v1/stages/04_teacher/demos/
    python scripts/factory/job.py run close_box_v1     # exit 2: prints the command, writes stages/05_student/train.sh

Copy `stages/05_student/lerobot21/` to `~/roplay_agents/factory/rldx/data/` on the desktop, then there (after the
two lines of `train.sh` that write and check the parquet files):

    BASE=~/roplay_agents/factory/rldx/base/RLDX-1.1-PT-IMG ~/roplay_agents/factory/rldx/code/run_train_d.sh close_box ~/roplay_agents/factory/rldx/data/close_box 30000 8

30,000 steps is what RLDX's report used for its real-robot fine-tunes (at batch 64-128); batch 8 is the largest
that fitted the desktop's 32 GB card on 12-09. With 80 episodes of about 30 s that is about 3 passes over the data.

### Not verified
- Nothing ran on the robot, the Thor, the desktop or the laptop. No training. The training command was built
  from the copy of `run_train_d.sh` in a session scratch folder (now `scripts/factory/rldx_train_desktop.sh`);
  whether the desktop's copy still matches, whether `scripts/factory/` exists in its code folder, and the Python
  path given for the parquet step are unchecked.
- No real recording was ever read: the format is ours, and no recorder writes it yet. Full-size wrist video
  (1280x1056) through the intake is untimed.
- The camera sync check was tried on twin renders and made-up pictures only. Real images, motion blur and
  exposure may weaken it; its 50 ms limit assumes capture-time stamps.
- The limits (pause 2 s, 1 % drops, 80 % bar, 20 layouts) are choices, not fits.
- The student's manifest takes its timing from `pick_rldx` (60 ms latency: still a guess).
- Whether a student trained on real images does anything sensible in the twin: unknown, hence `twin_required`
  off by default.
- The real success check (a fresh look reading a closed box) is described, not built.
- The published numbers in the table came through a summarising reader.
