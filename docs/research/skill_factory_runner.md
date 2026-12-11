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

### Reach refusals: causes, a base step, the suggestion (2026-12-09, branch planner-reach)

Code: `roplay/factory/planner/stand.py` (new), `skill.py`, `gate.py` (version 4), `roplay/factory/tables.py`,
`scripts/factory/planner_reach_study.py` (new). Tests: `tests/test_factory_planner_stand.py` (new),
`test_factory_planner.py`, `test_factory_tables.py`. Everything below is the twin, this Mac, 3 case processes, all
caps 0.3; nothing ran on the robot or the Thor.

**Stationary tables now count toward the pass bar.** Which kinds of table a gate requires is table-kind data
(`TableKind.required` beside `gated`): demo and stationary are required, random is reported only;
`stage_options.gate.required` still overrides. A required kind that can never hold the job's items does not decide,
and this is read from data, not from "no case came out": a kind with its own draw names the kinds it draws from
(`TableKind.own_kinds`, `tables.shown_kinds`), so a job on measured bodies is not failed by demo tables that can
never show them, and the verdict says so by name ("demo tables are required but draw their own items and can never
show black marker, white toy: no case of this job is possible there, so they do not decide"). When only some of
the job's kinds can be on such a table it stays required, on those, and the verdict names the ones left out. A
required kind that could show the items and has no counted case still fails. The report keeps `required` (the
kinds that decided), `required_asked` and `never_shown`.

The gate also keeps its cases: every row of `cases.jsonl` carries a key (a hash of the manifest, the kind of table,
seed, item, the task's kinds, the settle, the scene recipe and a case version), and a re-run of the stage runs only
the cases whose key is not stored. The four jobs were re-judged from their stored cases, none was run again (the
stored rows were given keys by a one-off script, only after checking that each job's input hash under the old
gate version equals the stored one):

| job | verdict | required (decided) | numbers |
|---|---|---|---|
| `planner_pick_1209` | PASS | demo, stationary | demo 64/90 (71 %), stationary 67/90 (74 %); 0 stops, 0 failed after moving |
| `planner_place_1209` | PASS | demo, stationary | demo 38/38, stationary 59/59 (12 and 21 not set up) |
| `planner_pick_rayban_items_1209` | FAIL | stationary (demo can show neither item: named, does not decide) | stationary 16/72 (22 %), under 50 % |
| `planner_pick_hot3d_mug_1209` | FAIL | demo (on the can only: named), stationary | demo 19/29 (66 %), stationary 31/77 (40 %), under 50 % |

**What decides a refusal.** The cause of a rehearsal that did not pass is now data (`stand.refusal_cause`, read
from the rehearsal's records: the grasp search's funnel and its `move_closer`, the gate's hits, the pick's stage,
never from the sentence). The 49 refused pick cases of `planner_pick_1209` (torso on, every arm), rehearsed again
on this branch, all 49 refused again:

| bound | what it means | demo (26) | stationary (23) |
|---|---|---|---|
| `bin_reach` | grips reach the item, none of them reaches a drop over the bin with the item held | 9 | 9 |
| `no_clear_grip` | grips reach, none passes the approach / finger fit / gap checks | 4 | 5 |
| `grip_hold` | planned and reached; the twin lost the item at the lift | 4 | 4 |
| `clearance` | the rehearsed motion came within 20 mm of something | 4 | 1 |
| `item_reach` | no grip's IK reaches the item | 2 | 3 |
| `drop` | held and carried; the drop or the way home failed | 2 | 1 |
| `speed_check` | the twin's own link-speed check refused a planned lean | 1 | 0 |

- The largest cause is the drop, not the item: 18 of 49. The pick skill rehearses the whole pick -> bin -> home
  before it moves, and the grips that reach a far item hold it so that the bin (at 0.99 m ahead, 0.28 m to the
  right) is out of reach with it. The grasp search's own estimate of how far: 4-12 cm, mean 8-9 cm. Item mean
  0.84 m ahead in both kinds (0.73-0.88).
- The item itself out of the arm's reach: 5 of 49, all cubes at 0.85-0.88 m ahead (estimate 1-2 cm).
- Where the item is (its x ahead): 36 of the 49 refusals are at 0.78 m or further; every `bin_reach` and
  `item_reach` but one. Bearing does not separate causes (items are within 8 deg of straight ahead on average);
  the height of the item's top is 0.78-0.88 m in every group.
- `grip_hold` is paper cups 6 of 8, all top grips; a grip question, not a reach one.
- A table-generator artefact on demo tables: `demo_table` keeps no gap between an item and the bin. In 8 of the
  26 demo refusals the item stands within 2 cm of the bin's rim or under it (all 4 `no_clear_grip`, both
  `item_reach`, 1 `bin_reach`, 1 `grip_hold`); in the step study below no step helped 7 of those 8. On stationary
  tables (4 cm from the bin by construction): 0 of 23. `roplay/sim/grasp_bench.py:demo_table` is A3's bench and a
  seed's demo table is the same in every job, so it was not changed here.
- The two measured-body jobs' 112 refusals, rehearsed again the same way (all 112 refused again). Black marker 31:
  `no_clear_grip` 29, `item_reach` 2. In 28 of them the open gripper fits at none of the sampled grips; the search
  then still says "move ~1 cm closer", which is not the reason, so `refusal_cause` reads the funnel first. White
  toy 25: `bin_reach` 12, `item_reach` 8, `grip_hold` 3, `clearance` 1, `no_clear_grip` 1. White mug 38:
  `grip_hold` 17, `bin_reach` 12, `no_clear_grip` 8, `item_reach` 1. Parmesan can 18 (demo 10, stationary 8):
  `bin_reach` 9, `clearance` 3, `no_clear_grip` 2, `grip_hold` 2, `item_reach` 1, `drop` 1. So the drop's reach is
  the first or second cause for every body that has a grip at all.

**Upper bound: the base may start closer or to the side.** The robot was spawned at a shifted stance by building
the twin from the scene as measured from there (`stand.seen_from`: the table, bin and items moved the other way in
the robot's frame; a stance is scene data, no base command exists in this path). Each of the 49 refused cases was
rehearsed (the skill's own rehearsal, `skill.rehearsal`) from stances 5 / 10 / 15 / 20 cm ahead, to the left and to
the right, smallest first (ahead, left, right), stopping at its first pass: 338 rehearsals. Refusals that pass at
some stance of at most N cm, and what that would make of the gate's 90 cases per kind:

| the base may step | demo: refusals answered | demo total | stationary: refusals answered | stationary total |
|---|---|---|---|---|
| 0 (as gated) | 0/26 | 64/90 (71 %) | 0/23 | 67/90 (74 %) |
| up to 5 cm | 12/26 | 76/90 (84 %) | 11/23 | 78/90 (87 %) |
| up to 10 cm | 13/26 | 77/90 (86 %) | 16/23 | 83/90 (92 %) |
| up to 15 cm | 13/26 | 77/90 (86 %) | 19/23 | 86/90 (96 %) |
| up to 20 cm | 14/26 | 78/90 (87 %) | 20/23 | 87/90 (97 %) |

- The first stance that passed: 5 cm ahead 15, 5 cm left 7, 5 cm right 1, 10 cm (ahead 1, left 2, right 3),
  15 cm ahead 3, 20 cm right 2; none 15 (demo 12, stationary 3). The torso changes in 28 of the 34 plans
  that pass (median largest joint change 0.28 rad, largest 0.81).
- By cause (answered by some step / refusals): `bin_reach` 16/18, `drop` 3/3, `clearance` 3/5, `item_reach` 3/5
  (stationary 3/3, demo 0/2: both against the bin), `grip_hold` 4/8, `no_clear_grip` 4/9 (stationary 4/5, demo
  0/4: all four against the bin), `speed_check` 1/1.
- A step is small or it does not help. On demo tables nothing past 5 cm added more than 2 cases: the table's near
  edge is 0.48 m ahead there, the twin's coverage ends at 0.35 m (`configs/twin_coverage.yaml`), so 15 and 20 cm
  ahead are stances the twin does not cover, and all 13 rehearsals from 20 cm ahead ended with a front wheel of
  the chassis against the table. Stationary tables stand up to 0.70 m ahead and keep gaining to 15 cm.
- The landscape is patchy, not a reach radius: a 5 cm step to the LEFT answers 7 cases (the bin moves further
  away with it), and one case passes from 5 cm ahead but not from the stance 1.2 cm beside that. A step changes
  which grips there are. So the grasp search's own "move the robot ~N cm closer" (4-12 cm here) is not a stance:
  starting the search at that distance toward the bin or the item found a stance for 2 of the first 9 demo
  refusals, nearest-first for 5 of the same 9.
- What is not in this bound: only these 12 stances were probed (no diagonals, no turn of the base); the step
  itself (the base moving with the arms parked over the table) was not rehearsed; a pass is the rehearsal's pass
  (in the gate every rehearsal that passed also ran: 131/131).

**The torso is used when a plan is found, and under-used when the search says "too far".**
- Used: in 40 gate cases rehearsed again with the plan's torso change recorded (seeds 1000-1019 of both kinds, as
  gated), 31 pass, the torso moves in 22 of them and the left arm picks in 8. The changes are small against the
  joints' safe ranges (largest in the 31: body_joint1 0.32 of 1.01 rad, joint2 0.21 of 2.58, joint3 0.24 of 2.88,
  joint4 0.07 of 0.80, the waist joint5 0.55 of 6.02): the joint ranges are not what binds.
- Under-used: the grasp search's stage 1 (`roplay/motion/grasp_search.py`) solves every candidate grip at the
  torso as it is. Its waist-turn candidates are behind `$ROPLAY_GRASP_LEAN` (off), and when no candidate reaches
  the item, or none reaches the bin with the item held, it answers "too far: move the robot ~N cm closer" and
  `GraspSearch.fall_back` returns False for that answer, so the planner's hand-made grip families and their
  leaning pass (`GrabPlanner.plan_with`: the crouch first, then a lean) never run, although the torso is free. That
  is 23 of the 49 refusals (`bin_reach` 18, `item_reach` 5), each refused in about 3 s.
- Measured on those 23, same stance, nothing else changed (0/23 as gated; 0/23 with the torso off):

| planner setting | demo (11) | stationary (12) | rehearsal wall time, mean |
|---|---|---|---|
| as gated | 0 | 0 | 3 s |
| waist-turn candidates on (`ROPLAY_GRASP_LEAN=1`, an existing switch) | 5 | 6 | 39 s |
| experiment: the hand-made families also get their turn after "too far" (`fall_back` -> True) | 5 | 7 | 50 s |
| experiment: stage 1 does not ask that the bin is reachable (the drop planner decides) | 3 | 6 | 36 s |
| any of the three | 6 | 8 | |

  The two `item_reach` cubes against the bin on demo tables pass under none. In the 11 passes with waist turns,
  9 use a waist-turned grip (17 deg); the other 2 pass with an unturned grip (with turned candidates in the pool
  the search does not end at "too far").
- Caution: the twin's tables have no unseen space. On real looks the same torso moves were refused at the carry
  (`body_link4` into space the head did not see: `docs/research/grasp_search_1208.md`, "Waist lean": "not shown
  safe; it stays off"). These numbers are for tape-measured twin tables; the torso is not cleared on the robot.

**What was built.**
1. A refusal says why, as data, and where it would work. A planner skill's receipt for a run that ended at the
   rehearsal now carries `data.cause` (`{"bound": "bin_reach", "by_m": 0.06, "arm": "left", "search": {...}}`,
   the bounds above) and `data.stand`:
   `{"step": {"dx": 0.05, "dy": 0.0, "dyaw": 0.0}, "dist_m": 0.05, "toward": "bin", "grip": "...",
   "verified_by": "the skill's own twin rehearsal at that stance ...", "tried": [{"step", "ok", "bound"}, ...]}`.
   `step` is a base offset in the robot's frame now (m ahead, m to its left, rad), the arguments of
   `Robot.shift_base(dx, dy, dyaw)`; it is None, with `why`, when no stance was found. It is computed, not
   guessed: `stand.suggest_stand` rehearses the same skill at candidate stances (the scene as measured from
   there, the robot's joints as they are) and names the first at which the rehearsal passes. Candidates
   (`stand.stand_candidates`) are the nearest first: 5 cm ahead, left, right, then 10 cm, ... up to the planner's
   own shift limit (`stance.MAX_SHIFT`, 25 cm), straight toward the item or the bin first when that is a stance
   of its own, never a stance outside the twin's coverage; at most `STAND_TRIES` = 6 rehearsals (in the step
   study's order the first 3 stances answer 23 of the 49 refusals, the first 6 answer 29, the first 9 answer 32,
   all 12 answer 34). `stand_tries` / `stand_max_m` in the skill's params change the budget; `stand_tries: 0`
   gives the old, quick refusal. The skill never steps: the registry's guard refuses a base command in a skill.
   The sentence says it too: "... From 10 cm ahead and 3 cm to the right of here the rehearsal passes."
2. The gate runs the suggestion and reports it as its own column. A refused case that names a stance is run once
   more as a case of its own: a fresh twin with the robot at that stance, the same skill through the registry and
   its guard, the same state check (`after_step` in the case's row). Per kind of table the report holds
   `after_step`: refusals that named a stance, how those runs ended, successes within each step size, and what
   the success count would be for a robot that can take the step. It is not part of the verdict.
3. `waist` in the skill's params (`stage_options.student.waist`) turns the grasp search's waist-turn candidates
   on for the skill's own rehearsals, as data instead of an environment variable. This needed about 25 lines in
   `roplay/motion/grasp_search.py` (not an off-limits file): `waist_turns(on)`, a scoped override that
   `lean_enabled()` reads; outside the block, and with `None`, the planner is exactly as before. Both example specs
   now set it.
4. Gate housekeeping that this work needed: cases kept by key and saved every 30 cases while the gate runs.
5. `scripts/factory/planner_reach_study.py`: the probe behind every table here (a job's stored cases, rehearsed
   again under named variants: a stance, a planner switch, a skill param, the skill's own suggestion; `report`
   prints the tables).

**Before / after: the pick gate, demo and stationary (required), seeds 1000-1089, 90 cases each.** Before: the
registered skill of this morning (torso on, every arm). After: the same job re-run with `waist: true` and the
stance suggestion on (6 stances at most), manifest version `9a29250294`, every case run anew (3535 s; before
1130 s: the stance searches take 82-102 s per refusal on average, and the 25 runs from a named stance are extra
cases).

| | demo | stationary |
|---|---|---|
| before: succeeded | 64/90 (71 %, 95 % CI 61-80 %) | 67/90 (74 %, 65-82 %) |
| after: succeeded | 70/90 (78 %, 68-85 %) | 73/90 (81 %, 72-88 %) |
| after: refused before moving / safety stops / failed after moving | 20 / 0 / 0 | 17 / 0 / 0 |
| same cases: refusal -> success / success -> refusal | 7 / 1 | 8 / 2 |
| after: refusals that name a stance | 13 of 20 | 12 of 17 |
| ... and succeed when run from it, through the registry | 12 of 13 (10 within 5 cm, 12 within 10 cm) | 12 of 12 (10 within 5 cm, 12 within 10 cm) |
| would succeed for a robot that can take the suggested step | 82/90 (91 %) | 85/90 (94 %) |

- Verdict: PASS on both required kinds, before and after. Per item kind after (before): demo can 23/28 (22),
  cube 16/20 (13), paper cup 15/24 (15), sock roll 16/18 (14); stationary can 16/19 (16), cube 15/22 (11), paper
  cup 18/24 (18), sock roll 24/25 (22). The paired change over both kinds is 15 gained, 3 lost (exact two-sided
  p 0.008); of the 3 lost, 2 are waist-turned left-arm grips ranked ahead of the unturned right-arm grip that
  passed before and then refused 18 mm from an item at the carry (the gate asks 20), 1 is a cube that found
  no grip; all three name a stance and succeed from it.
- The waist setting did what the 23-case table predicted: `bin_reach` fell from 9 to 0 on demo tables and from 9
  to 3 on stationary ones. 31 of the 143 successes use a waist-turned grip, 38 the left arm. Causes of the 37
  refusals left: `no_clear_grip` 9, `grip_hold` 8, `drop` 7, `clearance` 7, `bin_reach` 3, `item_reach` 2,
  `speed_check` 1. Some former reach refusals now get as far as the drop or the lift and fail there.
- The suggestion: 25 of 37 refusals name a stance (5 cm ahead 13, 5 cm left 5, 5 cm right 2, 10 cm ahead 2, left
  2, right 1), found at the first stance tried in 13, by the third in 20. 24 of the 25 then succeeded from that
  stance as cases of their own, each through `SkillRegistry.run` and the guard (top joint speed 0.285 rad/s under
  the 0.3 cap, no guard refusal). The one that did not (demo seed 1052, 10 cm left): the skill's own rehearsal in
  the fresh twin refused where the search's rehearsal had passed. A third rehearsal of that stance from the
  commanded (not the measured) start joints gave a third answer, so a marginal plan can turn on the last digits
  of the joints; nothing moved in any of them. For the as-gated setting 89 of 89 repeated rehearsals agreed with
  the gate (the 49 refusals and a 40-case sample).
- The 12 refusals with no stance in 6 tries: demo 7 (4 of them the paper cups and the can that stand against
  the bin), stationary 5; 5 of the 12 are `grip_hold` (4 paper cups, 1 can).
- Motion time of a successful run: 14.6 s mean (21.6 longest) on demo tables, 14.5 s (28.6) on stationary ones,
  as before. Planning (wall, this Mac under load): 29 s mean per case on demo tables (133 longest), 24 s (79) on
  stationary ones; before 25 s mean.
- Place followed pick (same planner setting for its setup, no stance search there), every case run anew (1011 s):
  demo 40/40 (10 of 50 not set up; before 38/38, 12), stationary 64/64 (16 of 80 not set up; before 59/59, 21);
  0 refusals, stops or failures after moving; PASS.
- Both registered manifests (`configs/skill_manifests/planner_pick.yaml`, `planner_place.yaml`) now hold these
  rates, `waist: true`, and for pick the after-step numbers in each rate's `scope`. Twin only as before; the
  previous gate files are kept in each job's `stages/06_gate/previous_gate_v3_no_waist/` (and `previous_gate_v2/`).

**What needs an off-limits file (proposed, not made).** Nothing above edits `roplay/orchestrator/tools.py`,
`roplay/sim/skills.py`, `roplay/runtime/g2/rehearsed.py`, `roplay/runtime/g2/motion_gate.py` or
`roplay/robot/safety.py`. To act on a suggestion, the exact changes would be:
1. `roplay/sim/skills.py` (and `roplay/runtime/g2/rehearsed.py` for the real path), in the `run_skill` that
   "To expose it to system 2 later" (above) already plans: after the registry call, when the receipt is a refusal
   at the plan with a stance and the session may move the base, take the step outside the skill, look again, call
   the skill once more. The step is the caller's own command, so the guard that refuses base commands inside a
   skill stays as it is:

   ```python
   rc = registry.run(name, self.r, objects, args, holding=held, doing=self._doing, scene=scene)
   step = ((rc.data or {}).get("stand") or {}).get("step")
   if not rc.ok and rc.stage == "plan" and step and self.gp.allow_base:        # (allow_base: not `stationary`)
       self.r.shift_base(step["dx"], step["dy"], step["dyaw"])                # nothing moved in the skill: arms at rest
       scene = self.look()                                                      # a fresh frame from the new stance
       rc = registry.run(name, self.r, self._objects(scene, args), args, holding=held, doing=self._doing, scene=scene)
   ```
   (`look` / `_objects`: whatever that `run_skill` uses to perceive and to resolve the item; it does not exist yet.)
   Before this is safe on the robot the step itself must be rehearsed: the arms are parked low over the table in
   the crouch, and a base that rolls 5-10 cm carries them over the items. `roplay/runtime/g2/motion_gate.py` /
   `rehearsed.py` would need the base move in the rehearsal twin under the clearance gate (the twin has
   `SimRobot.shift_base`; `rehearse()` builds its skills with `stationary=True` and `RealG2.shift_base` refuses
   without a base: "demo 1 is stationary").
2. `roplay/orchestrator/tools.py` (`ToolBox`): pass a failed skill receipt's `data.cause.bound` and `data.stand.step`
   through to the decider's tool result (today it would see the sentence only), so system 2 can choose between the
   step, another item, or asking a person; and offer the base step as a tool only where a base is cleared.
3. Not off-limits, but not ours and not made: `roplay/motion/grasp_search.py`, `GraspSearch.fall_back`. One line,
   `return not rep.get("move_closer")` -> `return not rep.get("move_closer") or self.gp.allow_torso`: with the
   torso free, "nothing reaches at this torso" should not end planning before the leaning families have tried
   (12 of 23 reach refusals pass with it, table above; with the torso held nothing changes, so the real demo path
   is as it is). It changes every torso-on caller's planning time (3 s -> ~50 s on a refusal), which is why it is
   proposed here and not slipped in; `waist: true` gets 11 of the same 23 through an option the planner already had.
4. Not off-limits, A3's bench: `roplay/sim/grasp_bench.py:demo_table` keeps `GAP` between items and `ARM_GAP` from
   the parked arm but nothing from the bin; adding the bin's rim rectangle to the spot test (as `stationary_table`
   does with `_to_rect`) would remove the 8 bin-adjacent demo cases. It moves every demo seed's items, so it is a
   decision for whoever owns the demo baselines.

**Not done / not verified.**
- The step study probed 12 stances per refusal (5-20 cm ahead / left / right), no diagonals and no base turn, and
  stopped each case at its first pass. The suggestion uses the same star, so stances off it are unmeasured.
- The step itself was never simulated: a suggestion says "from there the rehearsal passes with the joints as they
  are", not "the base can get there with the arms where they are".
- The stance suggestion alone (without `waist`) was not gated as a full run; its yield without waist turns is the
  step study's (29 of 49 within the first 6 stances). The gate run above has both on.
- The teacher stage was not re-run (its 12 episodes are still torso off, right arm, no waist).
- With `waist` on, the search ranked a waist-turned grip ahead of an unturned one that passes in 2 of 180 cases
  (both then refused at the carry). That is the grasp search's scoring (`LEAN_COST`); it was not touched.
- The gate's wall time tripled (1130 s -> 3535 s). `stage_options.student.stand_tries` (fewer stances) or
  `gate.after_step: false` shorten it; neither was tuned.
- The two measured-body jobs were re-judged from their stored cases only; they were not re-run with the stance
  suggestion or `waist` (their gate results are from gate version 3, so `job.py status` shows their gate stale).
  Their refusal causes above come from the study's rehearsals, not from a new gate run.
- `fall_back` and the "no bin check" experiments were run by patching the planner inside the study's worker
  processes (a hook in a scratch file, not shipped); no planner default was changed.
- Twin only, tape-measured tables without unseen space. Nothing on the robot or the Thor; the torso and waist
  turns are not cleared there; `real_ok` stays false.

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
| camera sync | the image starts to change more than 1.5 camera periods from the arm's start from rest (median over the starts; none usable: a warning). Until 12-09: image motion against joint motion over the whole episode | 50 ms |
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

## Teleop capture: headset -> our IK -> guard and caps -> the twin, with a recorder (2026-12-09, branch teleop-capture)

The teleop route above had everything but capture. This adds it for the twin: a headset's controller drives the
arm through the same Robot interface the real robot has, and a recorder writes `roplay_teleop/1` episodes that go
through the existing intake to the LeRobot set. Nothing ran on the robot or the Thor, and **no headset was
used**: the live path was tried with a synthetic client that speaks the page's protocol. Code: `roplay/teleop/`.
Scripts: `scripts/teleop/teleop_session.py`, `make_cert.sh`, `synthetic_headset.py`. Tests:
`tests/test_teleop_capture.py` (fast), `tests/test_teleop_capture_twin.py` (slow, about 20 s). Operator's sheet:
`docs/teleop_headset_run_sheet.md`.

### 1. How the poses get in: a WebXR page

| path | on the headset | Quest and Pico | setup | why / why not |
|---|---|---|---|---|
| **WebXR page + WebSocket (chosen)** | nothing: its own browser | both: Quest Browser and PICO Browser implement WebXR with the same `xr-standard` controller layout | a certificate once, accept a warning once per headset | one page for both headsets, no build, no store, no developer mode. One message per display frame (72-90 Hz) |
| extend the Unity recorder (`capture/quest_recorder`) | a sideloaded APK, developer mode | Quest only as it stands (Meta OpenXR); a Pico build is a second target | Unity 6 build per headset | the app writes to the headset's disk and is pulled over adb; it has no network code at all, and its video recorder says of itself it was never run on a headset |
| RRC's headset teleop (`~/rd-rrc-release`) | nothing: also a WebXR page | its docs name the Quest only | ROS 2 on an x86 PC; plain http plus a browser flag ("treat insecure origin as secure") and a reboot | the same transport, which supports the choice. Its IK and leader code are compiled (`.so` with stubs), it has no G2 + OmniPicker config on this Mac's branch, and it would bypass our guard and caps |
| the vendor's Pico kit | the vendor's app | Pico | a kit nobody here has listed | `pico_adapter` runs on the robot; never tried; its commands do not pass our checks |

Taken from RRC: the controller's grip space as the hand pose, anchor-relative mapping, a stale timeout. Not
taken: its calibration happens once at episode start in a web UI; here the clutch does it every time it is
pressed. RRC states no latency figure.

**Secure context.** WebXR refuses plain http except on `localhost`. Two ways, both in the run sheet:
`make_cert.sh` writes a self-signed certificate for the Mac's address (outside the repo), the session serves
https and wss on one port, and the headset's browser asks once to accept it; or `adb reverse tcp:8443 tcp:8443`
and `http://localhost:8443/` over the cable (needs developer mode and adb; adb is not installed on this Mac).
Checked here: the page, its script and the socket over https with the generated certificate, from curl and from
the synthetic client. Not checked: either headset's browser accepting it.

Latency of this path, measured: decoding and queueing are under 0.1 ms; the loopback round trip was 0.2 ms
median, 20 ms worst. A real headset adds its Wi-Fi hop and up to one display frame (11-14 ms); not measured.
The arm's own lag (78 ms) and the speed caps are much larger than all of it.

### 2. What was built

- **`pose.py`: the device-independent input.** `PoseSample`: time, per hand a 6-DoF pose, clutch and trigger,
  the head's pose, and episode signals (`start`, `stop`, `ok`, `not_ok`, `next_layout`), each delivered once.
  One frame for every device: x forward, y left, z up. `PoseSource.read(now)` has three implementations:
  `WebXRSource`, `ReplaySource` (plays a `PoseLog`, which every session writes) and `ScriptedSource` (a
  generator). Nothing outside `webxr.py` knows WebXR's axes or which button is which.
- **`controller.py`: the teleop controller.** Clutch-relative: at the moment the clutch goes down the hand's
  pose and the arm's commanded TCP are anchored and the operator's heading (the head's yaw, plus an option for
  "facing the robot") fixes the turn into the robot's frame; from then on the TCP moves as the hand moved, times
  `workspace_scale`. Releasing freezes the arm (it brakes at the profile's envelope rate, 5 rad/s^2). The target
  is smoothed (50 ms) and leashed to 10 cm ahead of the arm. Joint targets come from the repo's streaming IK
  (`ArmIK.step`: safe ranges, wrist rules, collisions with the body and the scene except the task's item).
  Then, before anything is sent: an arrival brake, acceleration (0.5 rad/s^2 up, from the profile), 95 % of the
  joint cap and 98 % of the link-point limit in force (the planners' own shares), never above the profile's
  NEAR caps whatever speed mode the session is in. The step keeps its direction and only gets shorter. It then
  passes the skill runner's guard (`GuardedRobot`, granted the driven arm and its gripper only) and the
  backend's own `servo` checks. A sample older than 0.15 s holds the arm, latched until the clutch is released.
  The trigger works the gripper (toggle or hold).
- **`recorder.py`: `RawRecorder`.** Once per servo period it reads every profile joint (measured and
  commanded), both grippers and the gripper commands sent, stamped `robot.now()`; a `CameraReader` hands over
  new frames with their own stamps (`TwinCameras`: the twin teacher's renderer; `RobotCameras`: any robot's
  `camera_frame`). It uses the Robot interface only and writes with `write_recording`.
- **`rig.py`, `session.py`.** A rig is what is driven (`TwinRig`: the learned task's world per layout;
  `--robot real` refuses with the list of what is missing). The session is the tick loop and the episode state
  machine; every episode is kept as the operator marked it, with the twin's own check beside it in the meta.
- **`close_box.py`: a scripted hand.** The twin's stand-in for a person holding a controller: it plans the same
  push as the synthetic arm operator (`lid_push`, split out of `push_lid_closed`), moves a hand at 10 cm/s,
  waits when the gripper falls behind, re-takes the clutch when the gripper stops following, stops pushing when
  it sees the lid shut, gives up after 45 s. Its operator stands turned 35 deg in the device frame, so a run
  only works if the clutch-time calibration does.
- **The page** (`static/teleop.html`, `teleop.js`): passthrough if the headset offers it, else VR; a panel in
  the headset with the twin's head camera and the session's state; a short buzz when the arm is held; a desk
  mode (mouse and keyboard) that sends the same messages.

One change to shared code: `ArmIK.step(orientation_cost=)` (default 1.0, every other caller unchanged). The
planners weigh 1 rad of turn error like 1 m of position error. With that weight the teleoperated gripper
stalled or wandered 5-9 cm off the hand's line whenever the wrist could not give both; teleop uses 0.10 (a turn
error counts as the fingertip travel it causes), so the gripper goes where the hand points.

Two things the twin showed about the task itself:
- Turning the gripper from the demo crouch to the arm operator's push orientation (fingers straight down, about
  120 deg) is slow and runs into the wrist rule through streaming IK. The scripted hand, like a person would
  first, keeps the gripper's orientation and pushes the lid with it as it is. That closes the lid.
- A step limited in acceleration cannot stop in one tick at a joint limit: the first runs were refused by the
  guard at `|j6| + |j7| = 1.922 > 1.92`. The controller now ends such a step on the limit (1 mrad inside).

### 3. End to end in the twin (this Mac, one process, 12-09)

`teleop_session.py --source scripted --layouts 6 --check`: the scripted hand, layouts 0-5, three cameras.

- **Episodes:** 6 recorded; the lid shut and the box in place on 4 (12-14 s each). On layouts 0 and 5 the hand
  gave up after 45 s (lid 15-18 deg open, on layout 0 the box pushed 2 cm): kept, marked not ok, as a person's
  failed tries are. The stand-in is crude; this is not a success rate for a person.
- **Intake, default limits:** 4 of 6 accepted (3 done, 1 not done). Rejected: one not-done try for a 2.4 s pause
  (right), and one good episode for "camera timestamps are off", -90 ms (wrong: see below). Joint stream 100.0
  Hz, 0 dropped; cameras 30.0 Hz, 0 dropped; measured joints 60-70 ms behind commands.
- **To the LeRobot set:** the 3 done episodes converted (layout 4 held out): 2 episodes / 818 frames to train
  on, 1 / 357 held out; the checker finds no error.
- **Speeds against the caps:** top commanded joint speed 0.283 rad/s (cap 0.3; the intake measured 0.27-0.28
  commanded and measured); top link-point speed 0.176 m/s (limit 0.25). 0 guard refusals, 0 backend faults in
  15,094 ticks.
- **Latency through the chain, per tick:** reading the source 0.04 ms; sample in hand -> command handed to the
  guard (mapping, IK, limits) 0.50 ms median, 0.71 ms p99, 12.5 ms worst; guard + the twin's servo period 0.38 ms
  median. The tick is 10 ms. The twin ran at 1.7 times real time while recording three cameras.
- **Replay:** the logged pose stream played back on a fresh twin gives the same commands to 1e-6 rad (test).

Live path, `teleop_session.py --source webxr` over https on localhost with `synthetic_headset.py` at 72 Hz (a
hand path that does not do the task, with a 0.5 s silence in the middle): the session held real time (factor
1.00 over 30 s), sample age at the moment of command 7.8 ms median (half a 72 Hz period), the silence held the
arm and the episode shows it as a 0.6 s pause, one episode recorded and accepted by the intake (marked not ok,
as sent), top joint speed 0.285 rad/s, link 0.189 m/s. This is not a headset: no WebXR, no tracking noise, no
Wi-Fi.

**The intake's camera-sync check gives false alarms.** It reads the lag between image motion and joint motion
(limit 50 ms). The recorder's camera stamps are exact here (each is a joint sample's own time; tested), and it
still read -40 to -110 ms on the four successful pushes (the lid swings shut ahead of the hand and fills the
head image), +60 ms once on the left wrist camera at correlation 0.49, and 0 to +20 ms where only the arm
moves. Fingers closing inside an episode did the same, which is why the scripted hand and the run sheet close
the gripper before pressing start. Left as it is: its limits are the teleop route's stated choices. Before real
episodes are judged by it someone should decide whether it stays a rejection (options: a higher correlation
bar, measuring only while nothing but the arm moves, or a warning). The slow test widens that one limit
(`max_camera_lag_periods` 4) and says so.

**Fixed 2026-12-09 (branch `factory-smallfixes`): the camera is timed where the arm starts from rest.** The old
check correlated joint speed with image change over the whole episode. Two things made it wrong with exact
stamps: image change is not a fixed multiple of joint speed (it depends on which joint moves and where the arm
is in the picture), and the lid and the fingers move the image without the arm. Now (`validate.py`:
`motion_starts`, `start_lag`, `check_camera`):
- A start counts when, for 6 camera periods (`start_rest_periods`, 0.2 s), every measured joint was under the
  idle speed and no gripper was being moved (command unchanged, measured position within `grip_tol`), and the
  arm then keeps moving for `lag_search_s`. At that moment nothing but the arm can be moving the image.
- Both signals are turned into "is it moving" in 0..1: joints by `idle_speed_rad_s`, the image by
  `stale_image_level`, the validator's existing lines between still and moving. Both are then a step at the
  start whatever their shapes, and the lag is where the steps line up (searched from half the rest early to
  `lag_search_s` late).
- A start is dropped for a camera when the steps do not line up well (`min_start_corr` 0.75: 0.95-1.00 for the
  head and the driven wrist in 60 twin starts, 0.23-0.55 for the other wrist when it mostly saw the lid), when
  the peak is at an end of the search, or when the picture was already changing just before its own step.
- A camera on an arm (the profile's mount: `camera_arm`) is timed by that arm's starts only. Its whole image
  moves the moment its own arm does. Of the other arm it may see nothing until something is pushed into view:
  on a scripted arm-operator episode the left wrist camera read +130 ms at correlation 0.96 at a right-arm
  start it did not see. So with one arm driven the other wrist camera gets "not measurable", as it got "lag
  not checked" before. The head camera is timed by any start; whether it sees the arm start is not known from
  the recording (it did in every twin episode here).
- The camera's lag is the median over its starts; the limit is unchanged (1.5 camera periods, 50 ms). No usable
  start: "camera lag not measurable", a warning, with the reason.

Measured on the six scripted lid episodes re-recorded here (same script, layouts 0-5; lag in ms: head / left
wrist / right wrist; before in brackets the correlation, after the number of starts used):

| layout | operator | before (whole episode) | after (starts from rest) |
|---|---|---|---|
| 0 | not done | +10 (0.87) / -200 (0.22) / -10 (0.66): accepted | +30 [11] / not timed / -20 [11]: accepted |
| 1 | done | **-90** (0.71) / -240 (0.04) / +20 (0.16): rejected, head sync | 0 [1] / not timed / 0 [1]: accepted |
| 2 | done | -40 (0.74) / -330 (0.23) / -10 (0.32): accepted | 0 [1] / not timed / 0 [1]: accepted |
| 3 | done | -50 (0.79) / -250 (0.18) / -30 (0.08): accepted | 0 [1] / not timed / -10 [1]: accepted |
| 4 | done | 0 (0.78) / -450 (0.19) / +60 (0.14): accepted | 0 [1] / not timed / 0 [1]: accepted |
| 5 | not done | -10 (0.89) / -240 (0.24) / 0 (0.66): rejected, idle | +20 [11] / not timed / -10 [11]: rejected, idle |

Accepted at the default limits: 4 of 6 before (3 done), 5 of 6 after (4 done); the one rejection left is the
2.4 s pause, which is right. (Before, the lags under correlation 0.3 were warnings, which is why -330 passed.)
The three scripted arm-operator episodes (`teleop_synth.py`, layouts 0-2) read +10 / 0 / +10 ms on the head
and +10 / 0 / -20 on the right wrist, all accepted.
With the camera stamps of the same six shifted, every episode is rejected by name (`... sync`): +200 ms reads
+180 to +230 on the head and the right wrist camera; +70 reads +50 to +100 and -70 reads -30 to -80. On the
four one-start episodes both read the shift to 10 ms. On the two long ones (11 starts, the lid moving between
them) one camera each stays inside the 50 ms at a 70 ms shift (head -30 and -50, right wrist +50) and the other
flags it: a fault of 1.5 to 2 camera periods on a single camera can pass there.
`tests/test_teleop_capture_twin.py` runs at the default limits again; `tests/test_factory_teleop_sync.py` has
the logic on plain arrays, with the lid.

What it does not do, and what the recording lacks:
- `roplay_teleop/1` has no stream that says when the arm touches something or when the task's item moves (no
  joint effort, no contact flag, no item state). "Before first contact" is therefore not read from the
  recording; the start from rest stands in for it (nothing has been touched yet at the first start; at later
  starts the lid may still be settling, which is what the median and the still-before-its-step rule are for). A
  recorder that adds measured joint effort would let the intake use every stretch before contact.
- The search is 100 ms early to 500 ms late. Stamps further off than that read "not measurable" (a warning),
  as stamps more than 0.5 s off did before. Early stamps beyond 100 ms need a longer rest than 0.2 s.
- An episode with one start rests on one reading (33 ms frames). The made-up test recording shows the weak
  spot: the video encoder's key frame (every 30th frame) changes a still 64 x 48 picture by 2 grey levels for
  three frames. When that lands just before the only start the camera is not timed (warning), and with late
  stamps on that recording the reading is +80 ms where the truth is +200 (rejected, but pulled early by the key
  frame). In the twin's videos a key frame is 0.01-0.07 grey levels and did not matter.
- `stale_image_level` (0.02 grey levels) is a twin number. A real camera's noise is above it; the level has to be
  set from a still real recording before this check (and the frozen-frame count) means anything there.
- Not run on a real recording. The made-up test picture changed from per-pixel noise to blotches: on noise the
  encoder turned the first 1 % of changed pixels into 4 grey levels everywhere, which timed a slow start 50 ms
  early.

### 4. What is missing for the real robot

`RealG2` already has what the controller needs (`servo` with the same checks, `commanded_positions`,
`command_end_effector`, the mirror model for the IK), and none of the five off-limits files needs an edit:
teleop does not pass through the orchestrator or the rehearsal and uses `motion_gate` and `safety` as they are.
Missing, in `roplay/teleop/rig.py` and `roplay/runtime/g2/real_g2.py`:
1. a `RealRig` (the GDK session, a fresh scene with the box in it, reset = back to the crouch);
2. `RealG2.camera_frame` for the three colour cameras (GDK `get_latest_image` and its `timestamp_ns`), read in
   their own thread and shrunk at capture: three cameras at 30 Hz do not fit inside a 10 ms tick;
3. joint and camera stamps on one clock (the recorder stamps joints with the Thor's monotonic clock at read
   time; the GDK stamps images with its own ns clock; whether that is capture time is unknown);
4. one joint-state read per tick instead of four GDK calls;
5. measurements on the Thor: the tick's cost (15 ms watchdog), Wi-Fi latency, the stale-stream hold with a
   real headset.
The headset's clutch is not the motion gate's dead-man; the console arms that, as for every real run.

### Not verified
- No headset: neither browser has loaded the page, entered a session, sent a pose or accepted the certificate.
  Button numbers follow the `xr-standard` layout; the Pico's passthrough mode in its browser is unknown.
- The page's WebXR and drawing code was only syntax-checked (`node --check`); its desk mode was not clicked
  through in a browser. The server side of every message was tested.
- `--viewer` (a MuJoCo window) was not tried. `adb reverse` was not tried (no adb here).
- A person's hand: tracking jitter, how the 50 ms smoothing and the 10 cm leash feel, whether 0.5 rad/s^2 is
  too sluggish. All options, none tuned.
- Nothing on the Thor or the robot. The real-robot list above is from reading `real_g2.py` and `g2common.py`.
- Two arms at once: the controller takes several arms and sends one command for all; only the right arm ran.

## Gesture route: a person's motion as a registered skill (2026-12-09, branch gestures-route)

Non-contact "animation" skills (wave, nod, look around, a pose) taken from video or mocap of a person, retargeted
to the G2, checked in the twin and registered as `kind: scripted` skills. No items, nothing trained: the shortest
full pass through the factory. Code: `roplay/factory/gesture/`. Scripts: `scripts/factory/gesture.py`,
`gesture_pose_video.py`, `example_gesture_wave.json`, `gesture_set_1209.json`. Tests: `tests/test_factory_gesture.py`.
Twin only; nothing ran on a robot or the Thor.

**The route** (`route: "gesture"`, `PIPELINES["gesture"]`; `items` may be empty on this route only):

| slot | stage | what it does |
|---|---|---|
| evidence | `gesture.stages:PoseEvidence` | reads the pose source through one door (`track.source`), smooths (4 Hz, zero phase), trims to where the upper body moves, finds the frame the person stands at rest, says which parts move and what a robot cannot keep |
| sim_build | `gesture.stages:GestureWorlds` | builds the twins the gesture is gated in (open, table, tight) from every start pose and checks they stand clear |
| teacher | `gesture.stages:RetargetTeacher` | the person is the teacher: `retarget.py` puts their motion on the robot's joints. Nothing trained |
| student | `gesture.stages:GestureSkillStage` | one time scale under the profile's caps, the tape, the manifest |
| gate | `gesture.gate:GestureGate` | replays the manifest through `SkillRegistry.run` and its guard; absolute bars |
| register | `planner.stages:RegisterSkill` | the planner route's stage, reused (its `routes` now names both) |

Reused from the planner route: the tape events and player (`planner/tape.py`), the manifest writer, the register
stage, the registry and its guard. New in shared code: `roplay/motion/ik.py` gives its two limits public names
(`SafetyLimit`, `CollisionLimit`); `spec.py` has the route and lets it have no items.

**Pose source: one door, `PoseTrackSource`** (`track.py`: `read() -> PoseTrack`, keypoints in metres, z up, with the
source and its licence; a job names it in `stage_options.evidence.source`):

- `{"kind": "asf_amc", ...}` (`mocap.py`): Acclaim ASF/AMC mocap, forward kinematics here. Used for nine of the ten
  clips below: the **CMU Graphics Lab Motion Capture Database** (mocap.cs.cmu.edu), whose site says "This dataset of
  motions is free for all uses" and "may be copied, modified, or redistributed without permission" (read 12-09).
  41 trials, 29 MB, under `~/roplay_data/gestures/cmu/` (outside the repo).
- `{"kind": "video", ...}` (`video.py`): a monocular clip read with **MediaPipe Pose Landmarker (heavy; Apache-2.0)**
  on this Mac, about real time on the CPU. Chosen by what runs here: the ping-pong reader (`rally/pose2d.py`, RTMW +
  Faster R-CNN) needs TensorRT / torch and weights that are on the GPU laptop only, and gives 2-D points that need a
  calibrated camera to lift; MediaPipe gives 33 landmarks in metres with no calibration and was already installed
  for the Ray-Ban pass (`~/.venvs/roplay-rayban`, mediapipe 1.3.0; the repo's `.venv` has none and nothing was
  installed into it). The model file (30 MB) is at `~/roplay_data/gestures/models/`. It runs through
  `scripts/factory/gesture_pose_video.py` in that environment; nothing is uploaded.
- `{"kind": "track", ...}`: a pose track saved before.

The Ray-Ban clips under `~/roplay_data` (8, 12-08) were not used and not opened by this work: they are first-person
and do not show the wearer's body. From the rally code only the keypoint names (`rally.human.COCO17`) and the jerk
measure (`rally.natural.ldlj`) are reused; nothing in `roplay/rally/` was changed.

**What is kept of the person** (`body.py`), all relative to their own body: the chest's rotation from rest (lean,
turn), the head's rotation relative to the chest from rest, and per arm the wrist and elbow relative to the
shoulder in the chest's frame, the hand's direction and (where the source has knuckles) the palm. A part belongs
to the gesture when it moves more than a standing person's sway (head / chest 8 deg; an arm: the wrist 10 % of the
arm's length and the hand at some point 30 % of it away from hanging, so an arm that only swings where it hangs
goes with the body); the other parts are not commanded at all. A job can also name the parts
(`stage_options.teacher.parts`). An arm the clip does not show is simply absent (a head-and-shoulders clip works
for a head gesture). What no retarget keeps is measured per clip: steps, knee bend,
shoulder lift, fingers.

**Retarget, general** (`retarget.py`; nothing per gesture, the robot read from its model and profile):
- torso and head: the rotation from rest is split over the robot's torso / neck joints by their own axes (of the
  three parallel torso pitch joints the last takes the lean). A joint track that leaves its safe range is first
  shifted (a gesture is a change from rest: starting higher leaves room to nod down), and scaled only if the range
  is too narrow; both reported per joint.
- arms: the wrist's path relative to the shoulder scaled by arm length (G2 0.60 m), the elbow's direction, the
  hand's direction on the gripper's axis, solved per key frame (120 Hz) with mink and `motion/ik.py`'s safe-range
  and collision limits (twice its gaps). A person's hanging arm is not the robot's resting arm, so each arm's
  targets are weighted by how far the hand is from hanging: at 0 the robot keeps its neutral arm.
- the ends: the first and last frame are held and an envelope brings the robot from its neutral pose into the
  person's and back, so every tape starts and ends on the neutral pose (the demo crouch).
- the palm on the gripper's broad side is implemented and off (`USE_PALM`): it made the two wrist-roll joints the
  fastest of the arm (21 rad/s on the source's clock against 6-8 without), and under a speed cap the fastest joint
  is the gesture's time scale.

**Time scale** (`timing.py`): the whole gesture is played `s` times slower, s = the largest of (peak joint speed /
the cap's planned share, sqrt(peak acceleration / the NEAR acceleration limit), peak link-point speed / the link
limit), all from the profile (0.3 rad/s x 0.95, 0.5 rad/s^2, 0.25 m/s x 0.98). Never clipped, never reshaped. The
tape is knots at 20 Hz kept as 0.1 mrad integers in the manifest itself; the servo ticks are one spline through
them, the same function for the caps check, the gate and the run.

**The skill fits itself to the space** (`skill.py`, added on the user's request during the work). One run: build a
private twin of the scene the caller passes (`needs.scene`) at the robot's joints; if needed a lead-in to the
neutral pose (all joints together, else one group after the other in the first order that is clear); then walk the
twin kinematically along the whole tape with the rehearsal gate's own measure (`ClearanceGate`, at the planners'
gaps 23 / 12 mm). If the full gesture would touch or come too close to anything, every joint's excursion from
neutral is multiplied by one share (same shape, same rhythm, smaller and slower) and it is walked again: the
largest share that is clear, by halving to 0.05, down to `min_scale` (1/3, stated: under a third a wave is a
twitch). Below that it does not start and says what is in the way. The receipt's `data.scale` is the share used;
`data.fit.tried` lists what was tried. It refuses a real robot until `real_ok`, like the planner skill.

**The gate** (`gate.py`), absolute, per case = (world, start pose), the manifest through `SkillRegistry.run`:
done (or, in a constrained world only, refused for room before moving); zero guard refusals, safety stops or
twin faults; zero contacts and zero clearance violations on every physics step (20 mm world, 8 mm self); top joint
speed under the cap; back within 20 mrad of neutral; scale 1 in the open world, at least `min_scale` elsewhere;
fidelity at least 0.5 in every part it uses, measured on what the twin's joints did, where it ran whole from the
neutral pose (from another start the joints it does not command stand elsewhere: measured, not barred). Worlds:
`open` (starts: neutral, head and waist turned, the twin's ready pose), `table` (the demo table; neutral, turned),
`tight` (the table plus a pillar 20 cm outside each arm; neutral). The gate fails a gesture that ran in no
constrained world. Fidelity = 1 - (squared error) / (squared motion): for an arm on the wrist's position over arm
length against its distance from hanging, over the frames in which the arm is wholly in the gesture; for torso /
head on rotation vectors from rest. 0.5 is a stated bar, not a fit.

The whole gesture is retargeted in the `open` world. Retargeting at the table instead was tried: the solver's
collision limit keeps the arm out of the table by snapping round its edge (joint speeds of 20-45 rad/s on the
source's clock against 6-12 in the open, three clips), a worse gesture everywhere to save one place.

### Measured (this Mac, 12-09, one process; jobs under `~/roplay_data/gestures/jobs`, table: `gesture.py table`)

Twelve jobs from ten clips, every one to a verdict. Six cases each: open x (neutral, turned, ready), table x
(neutral, turned), tight x neutral. No replay of any job had a guard refusal, a contact, a clearance violation, a
cap overrun or a miss of the neutral pose; the failures are the two kinds named.

| gesture | source | parts | source -> robot | time scale (cap that binds) | fidelity at full size | scale: open / table / tight | gate |
|---|---|---|---|---|---|---|---|
| wave | CMU 111_37 | head, r arm | 3.8 -> 98.6 s | 25.9 (acceleration) | head 0.98, arm 1.00 | 1.00 / 0.96, 0.92 / 0.46 | pass, registered |
| nod | CMU 113_16, 0.3-2.6 s | head | 3.3 -> 52.8 s | 16.0 (acceleration) | head 0.91 | 1.00 / 1.00 / 1.00 | pass, registered |
| look_around_head | CMU 77_04, head only | head | 15.7 -> 367.9 s | 23.4 (speed) | head 0.99 | 1.00 / 1.00 / 1.00 | pass, registered |
| thinking | CMU 74_12 | torso, head, both arms | 10.9 -> 116.8 s | 10.7 (speed) | torso 0.93, head 0.93, arms 1.00 | 1.00 / 0.38 / 0.38 | pass, registered |
| shake_head | Commons video (MediaPipe) | head | 7.2 -> 51.6 s | 7.2 (acceleration) | head 0.98 | 1.00 / 1.00 / 1.00 | pass, registered |
| look_around | CMU 77_04 | torso, head, both arms | 15.7 -> 367.9 s | 23.4 (speed) | torso 0.94, head 0.99, arms 1.00 | 1.00 / refused / refused | FAIL: no room at the table |
| shrug | CMU 141_21 | head, both arms | 2.9 -> 105.6 s | 36.9 (link speed) | head 0.97, arms 0.99-1.00 | 1.00 / refused / refused | FAIL: no room at the table |
| bow | CMU 111_02 | torso (at 85 %), head, both arms | 4.5 -> 102.0 s | 22.7 (link speed) | torso 0.98, head 0.98, arms 1.00 | 1.00 / refused / refused | FAIL: no room at the table |
| bow_torso | CMU 111_02, torso + head | torso, head | 4.5 -> 53.6 s | 11.9 (link speed) | torso 0.79, head 0.98 | 1.00 / refused / refused | FAIL: no room at the table |
| happy | CMU 79_69, 1.2-6.5 s | torso, head, both arms | 6.3 -> 213.2 s | 33.8 (speed) | torso 0.99, head 0.98, arms 1.00 | 1.00 / refused / refused | FAIL: no room at the table |
| sad | CMU 79_71 | torso, head, both arms | 17.3 -> 260.1 s | 15.1 (speed) | torso 1.00, head 0.85, arms 0.99-1.00 | 1.00 / refused / refused | FAIL: no room at the table |
| point | CMU 139_25 | - | - | - | - | - | FAIL at the teacher: the arm passes 11 mm from the head (12 needed) |

("source" lengths include the hold at either end: 0.5 s, longer where the clip starts or ends in the pose itself
(thinking: 3.6 s). The bow's torso was made 15 % smaller by the teacher to keep the chest clear of the robot's own arms. Registered = written to `~/roplay_data/gestures/registry`, the
jobs' registry; `--registry configs/skill_manifests` puts a skill in the repo's own. Nothing was added to
`configs/skill_manifests` on this branch.)

What the numbers say, plainly:
- **Under the 0.3 rad/s cap every gesture is slow motion.** A 2.7 s wave takes 99 s, a nod 53 s. That is the cap
  (and the 0.5 rad/s^2 NEAR acceleration limit and the 0.25 m/s link limit: each binds somewhere), not the
  retarget: a person's wrist joint turns 6 rad/s in a wave. The time scale comes from the profile, so re-running
  a job after the caps change gives a faster tape. At the profile's top speed class (1.5 rad/s) the speed cap
  alone would ask 1-6x instead of 7-37x (`what_if` in each `tape.json`; computed, not run, and the acceleration
  and link limits would still bind). As they are, these are not demo-ready motions; they are correct ones.
- **At the demo table only head gestures and small arm gestures fit.** The neutral pose parks both hands over the
  table's edge. A lean of the torso carries them 20 cm into the table (bow), a turn of the waist sweeps an arm
  through an item on it (look_around, happy: `arm_r_link5|can_0`), a hand that drops to the side goes through the
  table's edge (shrug, sad). Scaling about neutral cannot fix a path whose first centimetres go the wrong way, so
  the skill refuses, with the pair and the distance, and nothing moves. The fix is not in the gesture: either a
  neutral pose for gestures with the hands clear of the table (a tuck the gesture starts from), or arms that
  dodge while they ride. Not built.
- **The skill does shrink.** wave runs at 96 / 92 % at the table and 46 % between the pillars, thinking at 38 %;
  zero contacts in all of them. A test walks a wall toward a raised arm: 1.0, smaller, then a refusal that names
  the wall.
- **Fidelity** is lenient for arms as defined (it is measured where the arm is wholly in the gesture, against the
  arm's distance from hanging), strict for head and torso. Jerk (log dimensionless, time-scale free) of the
  robot's path beside the person's, measured on the twin's joints, wave: head -28.0 vs -28.2, arm -23.4 vs -26.6 (less negative = smoother): the
  robot's copy is not jerkier than the source. Rhythm (speed-profile correlation): wave 0.70 head / 0.82 arm, nod
  0.70, shake_head 0.91, thinking 0.90-0.98.

What the robot does not reproduce, per gesture (in each manifest's `params.lost` and `evidence.json`):
- all: fingers (no source here has them; the gripper is not moved), legs.
- wave: nothing else (steps 2 cm). nod: nothing else; the neck's pitch range was too narrow for the 52 deg dip from
  where the head rests: shifted up 0.73 rad first and scaled to 94 %. shake_head: the torso (the hips are out of
  frame in the clip, so its lean is not measured and not used), depth is the pose model's guess.
- thinking: the person sits; the robot leans from its crouch. look_around: steps of 24 cm, a knee bend of 20 deg, a
  shoulder lift of 3 cm. bow: a 95 deg bow, steps of 21 cm. shrug: the shoulders' lift itself (the mocap skeleton
  shows 3 mm of it; the G2 has no joint for it): what is retargeted is the arms turning out.
- sad / happy: steps 11-15 cm, knee bends 8-36 deg.
- nod: CMU has no trial labelled as a nod; `nod` is the single head dip in trial 113_16 (which the database calls
  "Shrug"), found by scanning 18 trials for head-pitch motion (the others' nods were 2-4 deg ripples under arm gestures). A repeated nod needs a clip of one.

### How a gesture is used at run time
`SkillRegistry.load(<registry>).run("wave", robot, scene=<the look's TabletopMeas>)`: no arguments, no item; the
scene is required (the skill fits itself to it). The receipt says `done` with `data.scale`, or `failed`, stage
`fit`, nothing moved, with what is in the way. Each manifest's `params.parts` says which body parts it commands
(for layering with speech or a look later; nothing layers yet) and `params.duration_s` how long it takes.

Nothing calls the registry at run time today, so exposing gestures to the decider needs the same two off-limits
files as the planner skills ("To expose it to system 2 later", above). The exact change, not made:
1. `roplay/orchestrator/tools.py`, `ToolBox`: at construction take `registry: Optional[SkillRegistry] = None`; add
   `registry.tool_specs(profile.embodiment_id)` to `self.specs` (a gesture has no args, so its schema is
   `{"name": "wave", "parameters": {"type": "object", "properties": {}, "required": []}}`); in the dispatch, a name
   in `registry` goes to `self.skills.run_skill(name, objects={}, args={})`.
2. `roplay/sim/skills.py` (`SimSkills`) and `roplay/runtime/g2/rehearsed.py` (`RehearsedSkills`): add
   `def run_skill(self, name, objects, args): return self.registry.run(name, self.r, objects, args,
   holding=self.held, doing=self._doing, scene=self.last_meas)` where `last_meas` is the TabletopMeas of the last
   look (the same `scene=` the planner skills need).
3. Load `SkillRegistry.load()` at session start, with the gesture manifests copied into `configs/skill_manifests`
   (or a second folder loaded beside it).
4. The real robot stays off: the skill refuses `real` until `real_ok`, and rehearse mode asks the caller for a
   passed twin rehearsal from the robot's joints (`RehearsedSkills.run_skill` would run this same skill on its
   mirror first and pass `rehearsal={"ok": True}`).
A gesture needs an empty hand (`needs.hand: empty`): the held item is not in the skill's clearance check.

### A gesture from a clip you film
Film one person, the shoulders and chest in frame (the arms too for an arm gesture, the hips for a lean), facing
the camera, standing still for a second before and after. Then:
```
python scripts/factory/gesture.py new my_wave "Wave hello." --video ~/roplay_data/gestures/clips/my_wave.mp4 --licence "own recording"
python scripts/factory/job.py --root ~/roplay_data/gestures/jobs run my_wave
python scripts/factory/gesture.py render my_wave      # ~/roplay_data/gestures/renders/my_wave.png and .mp4
python scripts/factory/gesture.py table
```
Options of `new`: `--start S --end S` (cut), `--rest S` (when the person stands at rest), `--parts head r_arm`
(take only these), `--registry configs/skill_manifests`. The pose reader needs `~/.venvs/roplay-rayban` (mediapipe)
and `~/roplay_data/gestures/models/pose_landmarker_heavy.task` (or `ROPLAY_POSE_PYTHON` / `ROPLAY_POSE_MODEL`); the
clip and its landmarks stay on this Mac. The set above: `python scripts/factory/gesture.py run-set
scripts/factory/gesture_set_1209.json` (about 25 min).

### Not verified / open
- Nothing ran on the robot or the Thor. No gesture was judged by a person yet: the renders are for that
  (`~/roplay_data/gestures/renders/<gesture>.png`: the person above, the twin below; `.mp4`: the twin on the
  robot's clock, the first 120 s).
- The video door was run on one clip (a head-and-shoulders head shake). No video of arms or of a lean went
  through it; MediaPipe's depth error on arms is not measured here.
- The fit is kinematic (no physics) at the planners' gaps; the gate then replays with physics and found no
  contact in the 66 replays of the eleven jobs that reached it, but only in these three worlds. The fit's scale search assumes a smaller gesture is
  clearer; where that is not so it refuses.
- From a start pose other than neutral the joints a gesture does not command stay where they are, so the same tape
  is another motion in space; fidelity is barred from neutral only.
- The bars and thresholds are stated choices, not fits: fidelity 0.5, min scale 1/3, part use (10 % of the arm,
  8 deg), the 4 Hz low pass, the hold of 0.5 s, the pillars 20 cm out.
- The tape is in the manifest (20-30 kB for an arm gesture); `SkillRegistry.load()` time with many of them is
  unmeasured.
- A registered gesture is tied to the caps it was timed under by its job: a profile change does not re-time it
  until the job is re-run (`--force`). A tape timed for 0.3 stays safe under a higher cap, only slow.
- `point` (the arm passes the head closer than the gap) and every torso gesture at the table are open.

### Round 2: speed classes, a two-part gate, no home pose (2026-12-09, branch gestures-speed)

Three changes asked for after the first round. TWIN ONLY: the profile file and every cap a real robot or another
skill reads are unchanged (0.3 rad/s, 0.5 rad/s^2, 0.25 m/s). Code: `roplay/factory/gesture/speeds.py` (new),
`skill.py`, `gate.py`, `worlds.py`; `scripts/factory/gesture.py --speed <class>` (jobs, registry and renders of a
class are kept apart: `jobs_<class>`, `registry_<class>`, `renders_<class>` under `~/roplay_data/gestures`).

**1. The speed class is a named option of the job** (`stage_options.student.speed`, default `near`). A tape
records its class and what it reaches (`params.speed`), and its manifest asks for the class's joint cap
(`commands.max_joint_vel_rad_s`). On a robot that enforces less it is **refused whole before anything moves** (the
registry on the joint cap: "asks for 1.5 rad/s, over this robot's 0.3 rad/s cap"; the skill on the link speed).
It is not re-timed at run time: the tape is what the gate checked; for a slower robot register the job at that
robot's class. The twin that replays a faster class gets an in-memory copy of the profile (`speeds.twin_profile`),
always carrying `control.twin_vel_override`, the marker the profile loader and RealG2 refuse.

What "standard speed" is, from the robot's own data:

| candidate | joint speed | acceleration | link speed | source |
|---|---|---|---|---|
| `near` (today) | 0.3 rad/s | 0.5 rad/s^2 | 0.25 m/s | profile `control.max_joint_vel_rad_s`, `speed_classes.near_accel_rad_s2`, `speed_caps.near_link_speed_m_s` (12-06 decisions) |
| `transit` = the profile's free-space class, **the standard** | 1.5 rad/s | 2.0 rad/s^2 | 1.0 m/s | profile `speed_classes.transit` ("human speed or faster", user 12-08, after the stop tests) and `speed_caps.operator_link_speed_m_s` (the link limit the profile sets for a session at class speeds with the operator near; CLEAR with a person watch sets none) |
| `approach`, `contact` | 0.4, 0.2 rad/s | 1.0 rad/s^2 | 1.0 m/s | profile `speed_classes` (near contact: not a gesture's class; selectable, not run) |
| hard ceiling | 2.0 rad/s | - | - | code, `HARD_CEILING_RAD_S`: the stop tests' top step |
| `vendor` rated | arms 3.9 / 3.9 / 3.6 / 3.6 / 4.7 / 4.7 / 4.7, head 2.5, torso 1.21 rad/s | none rated | none rated | the vendor URDF's `<limit velocity>` per joint (`third_party/genie_sim_robot_model`, `G2.arm.crs.urdf.xacro`, `G2.body.urdf.xacro`); `docs/g2_robot.md` gives no rated speed or acceleration |

Each takes the planners' share (0.95 of a joint cap, 0.98 of a link limit). `vendor` is above the code's hard
ceiling and exists only as a twin what-if.

What each limit alone buys (time scale of the same key frames, computed from each clip's source peaks):

| gesture | near | joint speed alone at 1.5 | acceleration alone at 2.0 | link alone at 1.0 | all three (transit) |
|---|---|---|---|---|---|
| wave | 25.1 | 25.1 | 22.8 | 25.1 | 12.5 |
| nod | 16.0 | 16.0 | 8.7 | 16.0 | 8.0 |
| look_around | 22.7 | 17.5 | 22.7 | 22.7 | 5.7 |
| shrug | 35.8 | 35.8 | 35.8 | 28.8 | 9.0 |
| bow | 22.0 | 22.0 | 22.0 | 19.6 | 5.8 |
| thinking | 10.4 | 6.5 | 10.4 | 10.4 | 3.0 |
| happy | 32.9 | 32.5 | 32.9 | 32.9 | 13.9 |
| sad | 14.6 | 14.3 | 14.6 | 14.6 | 7.2 |
| point | 37.1 | 26.1 | 37.1 | 37.1 | 10.9 |
| shake_head | 7.0 | 7.0 | 3.5 | 7.0 | 3.5 |

Opening one limit alone buys almost nothing: the three bind within a few percent of each other. At `transit`
the 2.0 rad/s^2 acceleration binds every gesture but the shrug (link speed). **No gesture reaches real time at
the profile's standard class** (3.0x to 13.9x). A person's wave asks 6.5 rad/s and over 300 rad/s^2 of the fastest
joint.

**2. The gate has two parts** (`gate.py`; the scenes are data in `worlds.py`).
- *Generation* decides registration: the empty scene (`open`), from five start poses and once twice in a row:
  ran whole (scale 1), zero guard refusals / contacts / clearance violations (self-collision included), caps
  held, back where it started, fidelity from the reference pose at least 0.5 in every part. All twelve jobs are
  judged here now (the teacher no longer stops a track that is tight against the robot itself: the gate shows it).
- *Adaptation and safety* is a characterisation written into the manifest (a second `twin_eval` entry: the scale
  per scene, or "refused"): `table` (bare), `table_items`, `tight` (pillars 20 cm out), `blocked` (pillars and a
  shelf 3 cm from the arms: the right answer is a refusal). A smaller gesture and a refusal before moving are
  both correct. It does not decide registration, except that a contact, a clearance violation, a guard refusal or
  a safety stop in any replay fails the gate: that is the skill's own check letting something through.

**3. No home pose** (`skill.py`). The tape is still made from a reference pose (the retarget needs one), but the
robot no longer goes there. What is played is the gesture itself (`params.core`: the tape without its two holds):
the torso's and head's part as a change from where they are now (shifted the least bit that keeps the clip in the
joint's range), the arms' part where the person's arms were, unused joints untouched. A *way in* from the current
pose to the clip's first pose and a *way out* are made at run time by the repo's timing
(`roplay.motion.timing.time_path` under the caps the robot enforces, link limit included) and checked with the
same clearance walk as the gesture: all joints in a straight joint line if that is clear, else one group of
joints after the other in the first clear order. The way out goes back to the pose the joints came from, or to
the pose given (`return_to`, null = stay), or nowhere (`end: stay`); `skill.sequence(registry, robot, names,
scene)` chains gestures with no rest pose between them. Their time is in the receipt (`lead_in_s`, `lead_out_s`)
and in `played_s`. If the gesture cannot be played from here, the whole tape from its reference pose is tried.

Not built of what was asked in 3: *choosing an entry that suits the surroundings* (e.g. raising the arms clear
before a lean, only as far as needed). The ways in and out are straight joint moves in a searched order, not a
planner's path, and the clip's own first pose is fixed. So at the table the torso gestures are still refused: see
the adaptation columns.

**Measured** (this Mac, one process, 12-09; twelve jobs per class, 12 replays each: 6 generation, 6 adaptation).
"reached" = the tape's top joint speed / acceleration / link-point speed. Fidelity from the reference pose.


`near` (0.3 rad/s, 0.5 rad/s^2, 0.25 m/s: what a robot runs today), under the new gate:

| gesture | source -> robot | time scale (binds) | fidelity | generation | adaptation: table / +items / tight / blocked |
|---|---|---|---|---|---|
| wave | 3.8 -> 98.6 s | 25.9 (acc) | head 0.98, arm 1.00 | pass | 0.96 / 0.96 / 0.79 / refused |
| nod | 3.3 -> 52.8 s | 16.0 (acc) | 1.00 | pass | 1.00 everywhere |
| look_around_head | 15.7 -> 367.9 s | 23.4 (speed) | 0.99 | pass | 1.00 everywhere |
| shake_head | 7.2 -> 51.6 s | 7.2 (acc) | 0.99 | pass | 1.00 everywhere |
| thinking | 10.9 -> 116.8 s | 10.7 (speed) | torso 0.93, head 0.93, arms 1.00 | pass | 0.42 / 0.38 / 0.38 / refused |
| happy | 6.3 -> 213.2 s | 33.8 (speed) | 1.00 | pass | 0.33 / refused / refused / refused |
| shrug | 2.9 -> 105.6 s | 36.9 (link) | 0.99-1.00 | pass | refused in all four |
| sad | 17.3 -> 260.1 s | 15.1 (speed) | torso 1.00, head 0.92, arms 0.99-1.00 | pass | refused in all four |
| bow | 4.5 -> 102.0 s | 22.7 (link) | torso 0.98, head 1.00, arms 1.00 | pass | refused in all four |
| bow_torso | 4.5 -> 53.6 s | 11.9 (link) | torso 0.80, head 1.00 | pass | refused in all four |
| look_around | 15.7 -> 367.9 s | 23.4 (speed) | torso 0.93, head 0.99, arms 1.00 | pass | refused in all four |
| point | 6.5 -> 248.7 s | 38.2 (speed) | torso 0.19 | FAIL: torso fidelity (the teacher cut the torso's turn to 10 % to keep the arm off the head) | refused in all four |

Eleven of twelve register at `near` now that the empty scene decides (five did under the old gate, which also asked
for a run at the table). Registered: `~/roplay_data/gestures/registry` (11), `registry_transit` (8),
`registry_vendor` (6).

`transit` (1.5 rad/s, 2.0 rad/s^2, 1.0 m/s):

| gesture | source -> robot | time scale (binds) | reached | fidelity | generation | adaptation: table / +items / tight / blocked |
|---|---|---|---|---|---|---|
| wave | 3.8 -> 49.2 s | 12.9 (acc) | 0.50 rad/s, 1.8, 0.31 m/s | head 0.98, arm 1.00 | pass | 0.96 / 0.96 / 0.79 / refused |
| nod | 3.3 -> 26.4 s | 8.0 (acc) | 0.31, 1.6, 0.02 | 1.00 | pass | 1.00 everywhere |
| look_around_head | 15.7 -> 89.3 s | 5.7 (acc) | 1.14, 1.5, 0.05 | 0.98 | pass | 1.00 everywhere |
| shake_head | 7.2 -> 25.1 s | 3.5 (acc) | 0.29, 1.1, 0.02 | 0.99 | pass | 1.00 everywhere |
| thinking | 10.9 -> 33.9 s | 3.1 (acc) | 0.96, 2.0, 0.51 | torso 0.90, head 0.93, arms 1.00 | pass | 0.42 / 0.38 / 0.38 / refused |
| shrug | 2.9 -> 26.4 s | 9.2 (link) | 0.89, 1.1, 0.95 | 0.99-1.00 | pass | refused in all four |
| sad | 17.3 -> 123.9 s | 7.2 (acc) | 0.58, 1.2, 0.32 | torso 0.99, head 0.92, arms 0.99-1.00 | pass | refused in all four |
| happy | 6.3 -> 87.3 s | 13.9 (acc) | 0.68, 1.7, 0.58 | 0.98-1.00 | pass | 0.33 / refused / refused / refused |
| look_around | 15.7 -> 89.3 s | 5.7 (acc) | 1.14, 1.5, 0.75 | torso 0.30 | FAIL: torso fidelity (the twin's torso does not follow) | refused in all four |
| bow | 4.5 -> 27.0 s | 6.0 (acc) | 0.93, 2.0, 0.90 | torso 0.28 | FAIL: torso | refused in all four |
| bow_torso | 4.5 -> 18.4 s | 4.1 (acc) | 0.60, 1.0, 0.69 | torso 0.08 | FAIL: torso | refused in all four |
| point | 6.5 -> 70.9 s | 10.9 (acc) | 0.97, 1.7, 0.51 | torso 0.20 | FAIL: torso | refused in all four |

`vendor` (the URDF's rated joint speeds, no acceleration or link limit):

| gesture | source -> robot | time scale (binds) | reached | fidelity | generation | adaptation: table / +items / tight / blocked |
|---|---|---|---|---|---|---|
| nod | 3.3 -> 3.5 s | **1.0** | 2.37 rad/s, 33 rad/s^2, 0.13 m/s | 0.68 | pass | 1.00 everywhere |
| shake_head | 7.2 -> 7.2 s | **1.0** (none) | 1.00, 13, 0.05 | 0.95 | pass | 1.00 everywhere |
| wave | 3.8 -> 5.6 s | 1.5 (speed) | 4.46, 68, 2.74 | head 0.97, arm 1.00 | pass | 0.96 / 0.96 / 0.75 / refused |
| shrug | 2.9 -> 7.1 s | 2.5 (speed) | 3.32, 15, 3.55 | 0.98-0.99 | pass | refused in all four |
| look_around_head | 15.7 -> 42.9 s | 2.7 (speed) | 2.37, 6.3, 0.10 | 0.91 | pass | 1.00 everywhere |
| thinking | 10.9 -> 11.0 s | **1.0** (none) | 2.96, 19, 1.58 | torso 0.71, head 0.93, arms 1.00 | pass | 0.42 / 0.38 / 0.38 / refused |
| sad | 17.3 -> 20.1 s | **1.2** (speed) | 3.60, 28, 1.96 | torso 0.47 | FAIL: torso; and twice in a row a gripper passed 7 mm from the torso (8 needed) | refused in all four |
| bow | 4.5 -> 8.3 s | 1.8 (speed) | 3.05, 20, 2.95 | torso 0.00 | FAIL: torso | refused in all four |
| bow_torso | 4.5 -> 9.7 s | 2.1 (speed) | 1.15, 2.0, 1.32 | torso 0.00 | FAIL: torso | refused in all four |
| happy | 6.3 -> 17.3 s | 2.7 (speed) | 3.42, 27, 2.91 | torso 0.41 | FAIL: torso | 0.33 / refused / refused / refused |
| point | 6.5 -> 29.9 s | 4.6 (speed) | 2.31, 8.6, 1.22 | torso 0.20 | FAIL: torso | refused in all four |
| look_around | 15.7 -> 78.6 s | 5.0 (speed: the torso's 1.21 rad/s) | 1.30, 1.9, 0.86 | torso 0.26 | FAIL: torso | refused in all four |

What this says:
- **Real time (time scale <= 1.2) is reached only at the vendor's rated speeds**, by nod, shake_head, thinking
  (all three pass) and sad (fails); wave is at 1.5x and passes, bow at 1.8x fails. At the profile's standard
  class nothing is under 3x. Passing generation: 8 of 12 at `transit` (wave, nod, look_around_head, shake_head,
  thinking, shrug, sad, happy), 6 of 12 at `vendor` (wave, nod, look_around_head, shake_head, thinking, shrug).
- **The gestures that lean or turn the torso far fail generation above `near`, in the twin** (bow, bow_torso,
  look_around, point at both classes; happy and sad at `vendor`): torso fidelity under the bar. The twin's torso
  pitch joint trails its command by 1.1 rad at 0.6 rad/s (measured on the bow_torso tape; arm joints trail 56-65 ms, head 34 ms). Its
  gains are not the robot's ("vendor gains not measured" in `g2_model.py`) and the URDF's 50 N m effort limit holds
  up a leaning upper body only slowly. Whether the real torso follows is not known from here.
- **Safety layer:** over the 432 replays of the three classes no contact with the world. One clearance violation:
  `vendor` sad, twice in a row, a gripper 7 mm from the torso where the gate wants 8 (the skill's kinematic check
  had 12 mm; at 3.6 rad/s the twin's tracking lag used up the rest). The gate caught it and the job failed.
  `blocked` was refused by every gesture that moves an arm or the torso, with the pair named; head gestures ran
  whole there, touching nothing.
- **Start poses:** in the empty scene the passing gestures ran from all five starts and twice in a row. The
  ways in and out cost 1-5 s each from the reference, turned, lowered and raised poses, and 7-15 s from the twin's
  upright ready pose (the arms come from far); for head gestures 0-3 s. They are timed at the profile's default
  class under the twin's cap, not at the tape's speed, so at `vendor` they are longer than the gesture.
- **At the table** nothing changed for the torso gestures (refused: the hands parked over the table ride into
  it) nor for shrug and sad (a hand drops through the table's edge). No entry is chosen to avoid that yet.

**Stopping** (`gesture.py --speed <class> stop <gesture>`: a reflex hold at the replay's fastest moment, twin
with the measured arm response):

| class, gesture | joint speed at the hold | twin: settle, worst link travel | profile stop model at that speed |
|---|---|---|---|
| transit wave | 0.51 rad/s | 0.18 s, 1 mm | 0.51 s, 0.13 rad, 0.28 m |
| transit shrug | 0.88 rad/s | 0.26 s, 1 mm | 0.88 s, 0.38 rad, 0.82 m |
| vendor wave | 5.1 rad/s | 0.29 s, 5 mm | 5.1 s, 12.9 rad, 27.7 m |
| vendor shrug | 3.4 rad/s | 0.58 s, 8 mm | 3.4 s, 5.9 rad, 12.5 m |

Neither column is a stopping distance to rely on. The twin's hold is a stiff position servo on where the joints
are: it stops in millimetres from any speed, which the real arm does not. The profile's stop model
(`speed_caps`: 78 ms lag, braking 3.6 rad/s^2, or an even 1.0 rad/s^2 over the stop, fitted to stops at <= 0.25
rad/s, every arm joint at once on the worst link) is the conservative one the separation distance uses, and
above about 0.5 rad/s it is an extrapolation (`measured_stops` is empty). The 12-08 stop tests on the robot
(single joint steps to 2.0 rad/s: stopped within 160 ms, braking 9-40 rad/s^2; profile comment and
`docs/research/dynamic_speed.md`) would put a 1.5 rad/s stop near 0.25 s and 0.2 rad, about 0.2 m at the hand:
a calculation from those numbers, not a measurement of a gesture.

Before any of this is allowed on the robot (all of it is the user's to decide and measure):
1. the stop-test ramp with the whole arm moving, not one joint: stop time and hand travel at 0.5, 1.0, 1.5 rad/s,
   written into `speed_caps.measured_stops`;
2. link-point speed at the hand in those stops, against the 1.0 m/s operator limit;
3. the torso: its tracking and its stop at the speeds a bow asks (no torso stop data exists);
4. tracking error at 1.5 rad/s and 2.0 rad/s^2 with lookahead on a gesture's path (16 mrad was measured at 1.5 on
   one joint): the skill's clearance margin over the gate's is 3 mm to the world and 4 mm to the robot itself;
5. who may be near: the class speeds exist only for CLEAR (a person watch) or the operator-only session; a
   gesture is by nature made at a person;
6. `real_ok` per gesture, after a rehearse-mode twin rehearsal from the robot's own joints.
Nothing above 2.0 rad/s can run on the robot at all: the Servo's hard ceiling is code.

**Not verified / open in this round**
- Twin only. No person has looked at the renders (`~/roplay_data/gestures/renders_transit/`, `renders_vendor/`:
  a sheet and a video on the robot's clock per job whose tape was written; they show the whole tape from its
  reference pose, not the ways in and out).
- An entry chosen to suit the surroundings is not built; the ways in and out are straight joint moves.
- From a start other than the reference pose fidelity is measured, not barred. "Twice in a row" is the only
  chain tested; chaining two different gestures (`sequence`) has no test.
- The start poses "lowered" and "raised" are elbow offsets on the reference pose, not poses recorded from a
  carry; "after a pick" was not tried.
- The vendor class has no acceleration limit at all; the twin's arm reached 68 rad/s^2 in a wave. Whether the
  real actuators do is unknown.
- The what-each-limit-buys table is computed from the source peaks, not run.
- `approach` and `contact` were not run.

## Console library bench: replay, sliders, obstacles, the detected space, Play on robot (2026-12-10, branch console-library-replay)

A debugging and testing bench for registered skills inside the console: the Factory tab, Library, tab **Bench**
(or `/#bench`; a Registered-skills card has "Open on the bench"). Pick a skill, rehearse it in the MuJoCo twin on the
console's machine, replay it in the console's 3-D view, move sliders, drag a box close, rehearse again, flip between
the empty space and the space the robot detected, and judge by the numbers. Twin only: nothing in this work ran on
the robot or the Thor.

### How it fits into the console (one navigation, one renderer, one server)

```
Factory tab (console_app/src/pages/factory/Factory.tsx)
 └─ Library (Library.tsx): Items | Skills | Actions (GET /library, roplay/library/view.py) | Bench (bench/Bench.tsx)
      a Registered-skills card -> "Open on the bench"                                       │
 bench/Bench.tsx ── GET  /bench/skills, /bench/skill/{id} ──┐                                ▼
                 ── POST /bench/runs {mode, spec} ──────────┤  roplay/runtime/g2/console/bench.py (installed by
                 ── GET  /bench/runs/{id}?from=N (frames) ──┤  server.make_app beside browse.py and v3.py); every
                 ── GET  /bench/play/{id} (the checks) ─────┤  read and run is a SUBPROCESS, one run at a time:
                 ── WS /ws {cmd: "skill_play", run, spec} ──┤  python -m roplay.factory.bench.run
                                                            │  skill_play -> Console.command -> bench.play (DRIVE's way)
 bench/benchview.ts: robotView (lib/robot3d.ts), the one     ▼
   WebGL view Operate's world and Setup use, in "solo":   roplay/factory/bench/ catalog.py registries, scenes, looks, speed
   only the robot + the bench layer drawn, the feed's                           run.py     one twin run: frames, outcome
   joints ignored, the robot posed from the run's frames                        spec.py    RunSpec, its key, params contract
 registries  configs/skill_manifests (repo/*), ~/roplay_data/gestures/registry* (gestures*/*), $ROPLAY_BENCH_REGISTRIES
 scenes      gesture worlds (roplay/factory/gesture/worlds.py), table kinds (roplay/factory/tables.py), and the
             detected space: <console data>/eyes/<stamp>/scene.yaml (the look the world view draws as the twin)
 runs        gestures: SkillRegistry.run -> GestureSkill (fit, shrink, refuse) with ClearanceGate on every step;
             actions: the planner gate's case path (setup_for, outcome, why_not) -> PlannerSkill (cause, stance)
 robot       skill_play -> every check -> gate rearm + heartbeat -> $ROPLAY_SKILL_CMD (none in the repo) -> START again
```

The world view's own pipeline (`src/world/`: the eyes' look -> fitted scene -> twin) is reused as data: the bench's
detected space is the same `scene.yaml` the world view's twin stage draws and a session's rehearsal is built from;
on the Mac it is the fake console's saved look (`fake_live.py --v3`: a copy of a 12-05 robot-day look). No new
perception path. The 3-D view is the same `robotView` object: the bench adds `solo()` to it (draw only named layers,
leave the live joints alone) and leaves Operate's layers as they were (they are only kept out of the picture).

### What is built

- **Skill list** grouped as gestures / planned actions / learned actions / other skills; each row: registry, speed
  class, the gate's twin rates (`6/6 · 6/6`), version, length, declared params, `real ok` or `twin only`. A manifest
  that does not load is listed as broken with its error; a learned policy is listed and marked not runnable here.
- **Space**, A / B: *Empty* (the `open` world: the gesture as made, full size), *Test scene* (any gesture world, or a
  table kind and seed for an action), *Detected* (an eyes look; the start is the robot's joints at that look when it
  recorded them). The view's "showing" switch flips between the last run in each space with the same settings;
  *Both* rehearses empty (or test) then detected; an A / B table puts their numbers side by side.
- **Replay**: frames at 20 Hz of twin time (joints, base, every movable item), streamed while the twin runs;
  play / pause / replay / scrub at 1-20x (a gesture at the robot's caps is slow motion), marks where the gesture and
  the way out start.
- **Speed** (gestures): the class (near / transit / approach / contact / vendor, `speeds.py`) and a continuous time
  scale (x slower than the person's clip; "fastest" = as fast as the class allows). Per limit (joint speed,
  acceleration, link speed): the planned cap, what the tape reaches, the ratio, which binds, and what happens over it
  (refused whole / plays / not checked at run time). The run re-times the manifest's tape by its knot rate (every
  speed / f, every acceleration / f^2) and replays it in a twin that enforces that class (`speeds.twin_profile`, a
  marked in-memory profile). Planned actions are timed by the planner at the robot's caps: no class or time scale.
- **Parameters**: a slider per declared parameter. The contract: `params: {name: {min, max, default, step, unit,
  doc}}`, found in the manifest's `params` or one level down; the values go to the skill as call arguments (strings,
  as a decider's). Out of range is refused, never clipped. No registered skill declares any yet: a fixture does.
- **Obstacles**: + box / + pillar, numeric x y z and size, drag on the floor plane in the view; added to the shown
  space as the eyes' obstacles (`BoxMeas`, they collide like the table). What the outcome names (a refusal's pair, a
  contact, a clearance) is drawn red, box or scene body.
- **Outcome**: gestures: verdict, the skill's words, scale (shrink-to-fit) or refusal and what is in the way (pair,
  mm, needed), contacts and clearance violations (ClearanceGate: 20 mm world, 8 mm self), closest gap, the guard's
  top joint speed against its cap, what bound, times (way in, gesture, way out), the sizes the fit tried, the
  arguments. Actions: the gate's outcome (success / refusal / stop / failure), the planner's rehearsal and grip,
  the refusal cause (`stand.refusal_cause`), the suggested stance, the task's state check, times.
- **Play on robot** goes the console's existing robot way, DRIVE's: a `skill_play` command on the safety socket,
  only from START with nothing running and no session holding the robot; the gate opened for the move (PAUSE, STOP
  and the dead-man act on it) and closed to START after; STOPPED on a failure not understood. Shown as a checklist,
  each with its reason, the button disabled unless all pass: the page's settings equal the shown run's; a finished
  twin rehearsal of exactly that spec on the same manifest bytes, at most 15 min old; it passed (ran whole, nothing
  unsafe); rehearsed at the robot's caps (class near, nothing over); the manifest's `real_ok`; a player configured;
  the dead-man armed (`motion_gate.deadman(strict=True)`); the gate at START. Then a "the space is clear and I am at
  the stop" tick.

### What the robot path still needs (not built: off-limits files)

There is no robot-side player for a registry skill. `$ROPLAY_SKILL_CMD` is unset in the repo, so the "player" check
fails and the button stays disabled on every real console. The player would be a GDK process under the gate, like
`home.py` / `drive.py` (`<cmd> <manifest> <skill> <record.json>`, last line `RESULT {json}`) that loads the manifest
and calls `RehearsedSkills.run_skill`, which does not exist: it is the change written down above under "To expose it
to system 2 later" (`roplay/runtime/g2/rehearsed.py`: rehearse the same skill on its mirror from the robot's own
joints, then `registry.run(real=True, rehearsal=...)`). Not done here. Every gesture and planner manifest also says
`real_ok: false`, which the skills enforce themselves.

### How to run it (the Mac, fake console)

```
W=/tmp/bench; mkdir -p $W/data $W/gate
ROPLAY_GATE_DIR=$W/gate ROPLAY_ARM_STATUS=$W/arm.json .venv/bin/python -m roplay.runtime.g2.console.fake_live \
  --log $W/live.log --data $W/data --v3 --once        # a saved robot look into $W/data/eyes: the detected space
ROPLAY_GATE_DIR=$W/gate ROPLAY_ARM_STATUS=$W/arm.json .venv/bin/python -m roplay.runtime.g2.console.server \
  --port 8811 --fake-feed --log $W/live.log --data $W/data
open http://127.0.0.1:8811/#bench
```
Optional: `ROPLAY_BENCH_REGISTRIES=label=/path` (more registry folders), `ROPLAY_SKILL_CMD=<stub>` (a stub player,
fake console only). Screenshots: `scripts/console_bench_shots.py --port 8811 --out <dir> [--action] [--press-stub]`.
Tests: `tests/test_factory_bench.py`, `tests/test_console_bench.py`, `console_app/src/pages/factory/bench/bench.test.ts`.
Also fixed: `scripts/console_browse_shots.py` clicked a stale selector for the library sections (every
`library_<section>` shot was of the Items section).

### Measured (this Mac, 12-10, one run at a time)

| run | wall | outcome |
|---|---|---|
| gestures_transit/nod, table, transit, fastest | 0.6 s (22 s of twin) | pass, scale 1; acceleration binds at 7.19x (the factory's tape: 8.0x) |
| gestures/wave, empty, near, fastest | 3-5 s (73 s of twin) | pass, scale 1; acceleration binds at 24.7x |
| gestures/wave, tight | 4.8 s | pass at 79 % (shrink-to-fit) |
| gestures/wave, blocked | 0.5 s | refused: gripper_r_camera_link / obstacle_pillar_1; nothing moved |
| gestures/wave, detected (robot look 20261204_102104, from the look's joints) | 3 s | pass at 96 % |
| gestures/wave, detected (the fake console's look 20261208_101600) | 3 s | pass at 100 %, closest 31 mm |
| gestures/wave, table + a box dragged to the right hand | 0.6 s | refused: arm_r_link5 / obstacle_bench_box_1 at -52 mm (23 needed) |
| gestures/wave, transit at 3x (over the class) | 0.0 s | refused whole: 2.18 rad/s over the 1.5 the twin enforces |
| repo/planner_pick, demo seed 1000 + a box beside the bin | 134 s (CLI); 446 s from the page, Mac load ~9 | refusal, cause clearance (arm_r_link4 / obstacle_bench_box_1), 3 grips tried; stance: 5 cm left passes |
| repo/planner_pick, demo seed 0 + the default "+ box" (0.5, -0.35, 0.9) | over 10 min | stopped by hand twice: the planner's grip and stance search; no verdict |

Screenshots (not in the repo), under `/private/tmp/claude-501/s/651001242179/scratchpad/`: `shots_after/` (the
bench: list, each space, a dragged box, a refusal naming it, over the class's caps, the Play checks, the stub
pressed, declared params), `shots_action/` (the planner pick refused by a box, its stance), `shots_before/` and
`shots_library_after/` (the Library's sections before
and after: unchanged but for the Bench tab and "Open on the bench").

### Not verified

- Nothing on the robot or the Thor. Play on robot was pressed only on the fake console, against a stub player and a
  scratch gate dir; the robot-side player does not exist (above).
- Twin runs happen where the console runs. On the Thor that would be MuJoCo and the planner on its three CPU cores
  in the console's venv: not tried, and not for a robot day without a decision.
- The detected space is the look as saved; its unseen-space keep-out is in the twin scene but not drawn. A mesh item
  is drawn as its bounding box.
- Declared params: no real skill declares any; only a fixture (in a gesture's free `measures` mapping, which the
  reader also searches). The gesture agent's placement may differ; the reader looks in `params` and one level down.
- The speed table's acceleration is the tape's servo-tick acceleration (as `check_caps`), not the twin's; the link
  speed is the manifest's own measurement re-scaled. At run time nothing checks acceleration: the guard checks joint
  speed, the skill joint and link speed.
- Rehearsals live in the console's memory (6 kept): a console restart forgets them.
- An action on the bench takes minutes (the planner, and its stance search on a refusal): two on seed 1000 with a
  box, over ten on seed 0 with the default box (stopped). The page shows the planner's stage while it rehearses and
  has Stop; there is no wall-time cap below the runner's 15 min.

### Round 3: gestures as parts and parameters, the hand's frame, the pose source, the bow (2026-12-10, branch gestures-modular)

TWIN ONLY, as round 2: the profile file and every cap a real robot or another skill reads are unchanged (0.3 rad/s,
0.5 rad/s^2, 0.25 m/s); `transit` runs on in-memory profile copies (`speeds.twin_profile`). Nothing ran on the
robot or the Thor. Code: `roplay/factory/gesture/phases.py` and `modular.py` (new), `timing.py`
(`build_warped_tape`), `retarget.py` (hand frames, faces, `mirror_map`), `body.py` (`straighten_at_rest`),
`speeds.py` (`track_limits`), `skill.py` (parameters, `side`), `stages.py`, `gate.py`; data
`configs/gestures/hand_frames.yaml`; scripts `scripts/factory/gesture_set_1210.json`, `gesture_hand_frames.py`,
`gesture_pose_compare.py`; tests `tests/test_factory_gesture.py` (21, 3 slow). Jobs, registries and renders of
this round: `~/roplay_data/gestures/{jobs,registry,renders}_modular[_transit]`.

#### 1. A gesture is a lead-in, some of the person's cycles, a lead-out, each at its own pace

**Phases, found in the motion** (`phases.py`, nothing per gesture). On the retargeted joint track (what the robot
plays), over the part where the gesture is fully in force: the autocorrelation of all joint velocities together
has its highest peak (after it first falls below zero, between 0.2 s and half the span) at the period; its height
says how strongly the motion repeats. At 0.35 or more and two or more whole cycles the motion is cut: band-pass
around that frequency, project on the band's first principal component, keep the stretch where its Hilbert
envelope is at least 0.3 of its peak, and cut at its turning points (the joints slowest there, so a cut joins
smoothly). Lead-in = start to the first turning point, lead-out = the last to the end. Measured on the 12-09 set's
retargeted tracks: the wave repeats (0.48-0.51, 4 cycles of 0.31 s: the person's hand flaps at 3.2 Hz, and in CMU
111_37 the flapping fades after a second), the head shake repeats (0.84, 8 cycles of 0.60 s); look_around
0.28-0.29 (two slow looks), sad 0.18, nod, bow, shrug, thinking, happy, point 0.00-0.06: one stroke.

**Parameters, as data: the contract with the console.** Every gesture job's manifest declares what may be changed,
in exactly this shape (keep it):

    params: {<name>: {min, max, default, step, unit, doc}}

It is at `manifest.params.params` (the manifest's `params` block is what the skill entry is handed; the declaration
is its `params` key), in the student stage's outputs (`params`, with `values`, `phase_s`, `tempo_reached`) and in
its `tape.json`. Only what means something for the gesture is declared:

| name | declared for | min .. max, step | meaning |
|---|---|---|---|
| `cycles` | a repeated gesture | 1 .. the person's count, 1 | how many of the person's cycles are played (the first N; the lead-out follows) |
| `amplitude` | all | 0.35 .. 1, 0.05 | the size, x the person's: the repeated motion about its running centre (the pose averaged over one cycle: the raised arm stays, the waving shrinks), or one stroke about its first pose |
| `tempo` | all | 0.01 .. 1, 0.01 | the pace, x the person's: the cycles' one pace, or the fastest any moment of a stroke is played at; never faster than the caps allow (1 = as fast as they allow; the receipt says what was reached) |
| `side` | a one-arm gesture | 0 .. 1, 1 | 0 the arm the person used, 1 the other: the whole gesture mirrored in the robot's sagittal plane (`retarget.mirror_map`, read from the model: an arm's k-th joint mirrors the other arm's k-th at sign -(M a . a'); checked: mirrored right-arm poses put the left wrist and TCP on the mirror image, 0.0 mm over random poses) |

The skill takes values as the `params` argument, a JSON object: `registry.run("wave", robot, {}, {"params":
"{\"cycles\": 3, \"amplitude\": 0.7}"}, scene=meas)`. They are checked against the declaration before anything moves
(an unknown name, a value outside min..max or off its step: `failed`, stage `fit`, "parameters not accepted", zero
ticks). Values other than the defaults are composed from the person's phases (`manifest.params.motion`: the
retargeted track, its phases and holds, the mirror map) and timed at run time by the same functions under the same
caps as the stored tape; the receipt carries `params` and `timed` (phase seconds, the pace reached, top speed). The
defaults play the stored tape, the one the gate checked. The decider's tool still takes no arguments (the
orchestrator files are off limits); the console and other callers pass `params`.

**One clock per phase** (`timing.build_warped_tape`). Round 2 slowed the whole gesture by the one factor its
fastest moment needed. Now each segment has its own clock: the cycles one even pace (the rhythm keeps its shape),
the lead-in, the lead-out and a one-stroke gesture each moment only as slow as the caps need there (smoothed over
0.2 s of the person's clock, never under the moment's own need), so a pause stays a pause and raising the arm is
not slowed for the fastest flap of the hand. Confirmed on the servo ticks: a segment that still steps over a cap is
made slower, alone. Each knot keeps the moment of the person's clip it shows (`params.clock`), which the fidelity
measure, the renders and the "from here" form read.

**Robot-adapted defaults** (`modular.adapt`, one rule for every gesture): 2 of the person's cycles (stated: two
strokes read as a wave); the largest amplitude, from 1 down to 0.5, at which the robot plays the cycles (the stroke,
on average) at most 3x slower than the person (stated, not measured: a calm, deliberate version of a gesture rather
than slow motion); where no size reaches that, 0.5 (stated: smaller reads as timid); tempo 1 (as fast as the caps
allow). Where the bar is missed the tape says so (`adaptation.reached_bar`, `slowness_by_amplitude`).

**The twin's own ceilings** (`speeds.track_limits`, on by default, `stage_options.student.track_limit`): a twin
joint with a passive damper d and an actuator force limit F follows at most F / d; a tape asks at most 0.9 of it.
For the G2 twin that is the torso (0.075 rad/s) and the head (0.56 rad/s) (section 4).

**Measured** (this Mac, 12-10, one process under the sweep lock; seven jobs per class, 13 replays each: 7
generation (five starts, twice in a row, the declared parameters' largest corner), 6 adaptation; set
`scripts/factory/gesture_set_1210.json`). "tape" = the stored tape, holds included (round 2's number is the same
thing); "played" = the replay from the reference pose through the registry ("from here": the gesture without its two
holds, plus the ways in and out); "one time scale" = round 2's rule on this round's track (palm followed, twin
ceilings): what the phases and the adaptation buy. Fidelity is against the person's full-size motion (an amplitude
of 0.5 caps it near 0.75).

`near` (0.3 rad/s, 0.5 rad/s^2, 0.25 m/s; head 0.56 and torso 0.075 rad/s, the twin's ceilings):

| gesture | round 2 tape | round 3 tape | played | one time scale | defaults | phases, s | cycles found | fidelity | generation | adaptation: table / +items / tight / blocked |
|---|---|---|---|---|---|---|---|---|---|---|
| wave | 98.6 s | **37.2 s** | 33.7 s | 126.2 s | 2 cycles, amplitude 0.5, side 0 | in 8.8, cycles 13.6, out 14.8 | 4 of 0.31 s | head 0.97, arm 1.00 | pass, registered | 1.00 / 1.00 / 1.00 / refused |
| nod | 52.8 s | **14.9 s** | 12.5 s | 52.8 s | amplitude 0.5 | in 3.0, stroke 8.7, out 3.1 | - | head 0.72 | pass, registered | 1.00 everywhere |
| shake_head | 51.6 s | **17.0 s** | 14.3 s | 51.6 s | 2 cycles, amplitude 0.5 | in 4.1, cycles 8.1, out 4.7 | 8 of 0.60 s | head 0.82 | pass, registered | 1.00 everywhere |
| bow (torso + head) | 53.6 s | **34.9 s** | 32.7 s | 152.0 s | amplitude 0.5 | in 1.7, stroke 31.2, out 1.9 | - | torso 0.74, head 0.75 | pass, registered | refused in all four |
| thinking | 116.8 s | **32.1 s** | 17.2 s | 218.5 s | amplitude 0.5 | in 8.6, stroke 11.9, out 11.6 | - | torso 0.75, head 0.75, arms 0.91-0.97 | pass, registered | 0.75 / 0.71-0.75 / 0.71 / 0.50 |
| look_around_head | 367.9 s | **80.0 s** | 77.1 s | 367.9 s | amplitude 0.5 | in 2.1, stroke 75.2, out 2.7 | - | head 0.74 | pass, registered | 1.00 everywhere |
| shrug | 105.6 s | 19.3 s | 18.1 s | 109.0 s | amplitude 0.5 | in 2.1, stroke 16.0, out 1.2 | - | head 0.75, l_arm **0.46**, r_arm 0.83 | **FAIL**: l_arm fidelity under 0.5 | refused in all four |

`transit` (1.5 rad/s, 2.0 rad/s^2, 1.0 m/s; the same twin ceilings):

| gesture | round 2 tape | round 3 tape | played | one time scale | defaults | phases, s | fidelity | generation | adaptation |
|---|---|---|---|---|---|---|---|---|---|
| wave | 49.2 s | **16.0 s** | 16.5 s | 56.4 s | 2 cycles, amplitude 0.5, side 0 | in 3.4, cycles 6.4, out 6.2 | head 0.97, arm 1.00 | pass, registered | 1.00 / 1.00 / 1.00 / refused |
| nod | 26.4 s | **11.4 s** | 11.8 s | 26.4 s | amplitude 1.0 | in 2.3, stroke 6.5, out 2.5 | head 0.99 | pass, registered | 1.00 everywhere |
| shake_head | 25.1 s | **7.9 s** | 7.0 s | 25.1 s | 2 cycles, amplitude 0.5 | in 1.9, cycles 4.0, out 2.0 | head 0.82 | pass, registered | 1.00 everywhere |
| bow (torso + head) | 18.4 s, FAIL (torso 0.08) | **30.1 s, pass** | 29.8 s | 152.0 s | amplitude 0.5 | in 0.7, stroke 28.6, out 0.8 | torso 0.74, head 0.75 | pass, registered | refused in all four |
| thinking | 33.9 s | **28.9 s** | 16.4 s | 211.1 s | amplitude 0.75 | in 8.7, stroke 10.9, out 9.3 | torso 0.94, head 0.94, arms 0.97-0.99 | pass, registered | 0.50 / 0.46-0.50 / 0.46 / 0.33 |
| look_around_head | 89.3 s | **46.1 s** | 46.0 s | 186.4 s | amplitude 0.7 | in 1.1, stroke 43.5, out 1.4 | head 0.90 | pass, registered | 1.00 everywhere |
| shrug | 26.4 s | 7.3 s | 7.3 s | 22.9 s | amplitude 0.5 | in 1.0, stroke 5.7, out 0.6 | l_arm **0.47** | **FAIL**: l_arm fidelity | refused in all four |

What this says, plainly:
- **The repeated gestures got the most.** The wave plays 2 of the person's 4 cycles at half size: 98.6 -> 37.2 s at
  `near`, 49.2 -> 16.0 s at `transit`; the head shake 2 of 8: 51.6 -> 17.0 s and 25.1 -> 7.9 s. The cycles
  themselves are still slow: a wave cycle takes 3.2 s at `transit` (6.8 s at `near`) against the person's 0.31 s.
  That is the acceleration cap (2.0 rad/s^2 against a hand that flaps at 3 Hz), not the timing: at half size the
  caps need about 0.7 of the full size's slowdown (acceleration binds: slowness goes as the square root of the size).
  No size from 1 down to 0.5 meets the "at most 3x slower" bar for the wave at either class (`reached_bar: false`).
- **One stroke gains from its own clock** (pauses and slow parts are not slowed for the fastest moment): nod at
  `transit` 26.4 -> 11.4 s at full size (it meets the bar there), look_around_head 89 -> 46 s.
- **Two real costs.** Following the palm made the wave's wrist accelerate 40 % more (round 2's rule on this track:
  126 s, not 98.6); and the adaptation's size floor of 0.5 took the shrug's left arm under the fidelity bar
  (0.46-0.47): **shrug no longer registers**. It is not tuned away: the bar and the floor are stated; either the
  floor is wrong for gestures whose meaning is in where the hands end up (a shrug, a hand to the chin), or the
  caller asks for amplitude 1 (`thinking` at 0.5 does not bring the hand to the chin either; it passes the bar).
- **The adaptation scenes:** no contact or clearance violation in any of the 182 replays. thinking now fits the
  table at 0.71-0.75 (`near`), the wave at full (its default) size; the bow is refused at the table as in round 2.
- **`side`** ran in every wave's largest-corner case (the left arm, 4 cycles, full size, tempo 1): pass at both classes.

#### 2. The wave's hand: the person's hand frame against the robot's

Measured with `scripts/factory/gesture_hand_frames.py` (person: the hand's direction wrist -> knuckles and the palm
normal; robot: wrist -> TCP and the gripper's axes; frames where the arm is wholly in the gesture; chest axes).

- **The hand's direction has no fixed offset.** With the wrist joints at zero the G2 gripper's axis is 3.3 deg off
  its forearm line (both arms), and the CMU skeleton's hand bone lies along its forearm at rest. The retarget
  targets the hand's direction in the chest's axes anyway, so a joint-zero offset could not enter.
- **The palm had no mapping, and the dormant one was a quarter turn off.** Rounds 1-2 left the palm off (`USE_PALM`);
  had it been on, it would have turned the gripper's "broad side" (the normal of the plane of the fingers and the
  axis) to the palm. The twin's OmniPicker shows its flat side along its *closing* axis: its silhouette is 337 cm2
  seen along the closing axis (29.2 x 17.7 cm) against 258 cm2 along the other (29.2 x 10.9 cm, the fingers'
  edges). That is a fixed 90 deg turn about the hand's axis between the person's palm and what the code called the
  robot's palm. Now the mapping is data, one entry per embodiment (`configs/gestures/hand_frames.yaml`: `palm_axis:
  closing`, `faces: 2`, `roll_deg: 0`), with the evidence beside it.
- **The source's hand is bent at rest.** Where the arm hangs at the clip's rest frame, the CMU hands lie 22-40 deg
  off the forearm line (nine clips, seven subjects; a relaxed hand is near straight), and the robot copied that bend
  into every hand pose. The hand is now kept as a change from the relaxed hand, as the torso and head already were
  (`body.straighten_at_rest`: the rotation that lays the resting hand along its forearm, in the hand's own frame,
  applied to every frame; only where the arm hangs at rest, weight <= 0.3). The wave's: 21.9 deg taken out.
- **The palm followed, one face kept.** A two-faced gripper may show either face; choosing the nearer one per key
  frame flipped the wrist (22 rad/s on the source's clock). The face is now chosen once per arm (`choose_faces`:
  solved both ways, the one whose joints' peak acceleration is lower is kept: 338 against 583 rad/s^2 for the wave).

| wave, right hand (CMU 111_37) | round 2 (vs the person as round 2 read them) | round 2 robot vs the relaxed-straight person | round 3 |
|---|---|---|---|
| hand direction error, median / p90 | 10.2 / 22.1 deg | 22.1 / 41.0 deg | 10.1 / 31.5 deg |
| palm normal vs the gripper's closing axis (either face), median / p90 | 21.2 / 29.3 deg (by chance: not controlled) | 25.2 / 35.4 deg | 9.7 / 30.6 deg |
| palm normal vs the old "broad side" axis | 73.9 deg | 74.9 deg | 85.9 deg |
| mean rotation person -> robot hand frame (spread) | 16.3 deg (13.1) | 28.1 deg (13.1) | 7.0 deg (13.6) |
| wrist bend (forearm vs hand), person / robot | 48.4 / 45.3 deg | 44.1 / 45.3 deg | 44.1 / 44.4 deg |
| peak arm acceleration on the source's clock (times the tape) | 307 rad/s^2 (j6) | | 434 rad/s^2 (j6) |

Renders: `~/roplay_data/gestures/renders_modular/hand_frames/wave_before_r_arm_hand.png` (round 2) and
`wave_after_r_arm_hand.png` (round 3): the robot from the front with its hand axis (red) and palm axis (green), and
the two arms overlaid in chest axes, front and top views. What it says plainly: in the round-2 wave the gripper's flat
side happened to face roughly where the palm faced (21 deg), so the wave did not show the quarter-turn error; the
round-3 wave holds it to 10 deg by construction, and any other gesture now gets the same. What is still visibly
different is not a frame: the person's wrist is bent about 44 deg in this wave (after the rest bend is taken out)
and the robot copies it, and the gripper is longer than a hand (TCP 0.24 m from the wrist, 0.40 of the arm, against
a person's knuckles at 0.18 and fingertips at about 0.33). Following the palm costs the wave about 40 % more peak
acceleration at the wrist (434 vs 307 rad/s^2), which the cycles pay for in pace (`one time scale` column).

#### 3. Pose from video: MediaPipe Pose against RTMW (the ping-pong lane's model)

Compared on `~/roplay_data/gestures/clips/commons_hand_wave.webm` (Wikimedia Commons; 1920x1080, 30 fps, 156
frames; its licence is not recorded anywhere here) with `scripts/factory/gesture_pose_compare.py` (RTMW-l run
through OpenCV's `cv2.dnn` on this Mac's CPU, rally's own crop and decode imported read-only; RTMW weights from
download.openmmlab.com into `~/roplay_data/gestures/models/rtmw_l/`; nothing installed, nothing uploaded; numbers
in `~/roplay_data/gestures/pose_eval/commons_hand_wave.json`, overlays beside it):

| waving hand (the person's right) | RTMW-l (133 kp, 21 per hand) | MediaPipe Pose (33 landmarks) |
|---|---|---|
| wrist + index + pinky found | 100 % (score >= 1.5, rally's lift threshold) | 39 % (visibility >= 0.5, the gesture lane's) |
| knuckle jitter above the 4 Hz low pass | 1.9 px (3 % of the hand) | 9.8 px (15 %) |
| hand direction agreement (frames both see it) | median 8.7 deg, p90 16 deg | |
| what the overlays show | the 21 points on the fingers, through the motion blur | index / pinky at the base of the palm; in frame 100 below the wrist (the hand's direction reversed) |
| time per frame, this Mac's CPU | 88 ms (forward pass) | about 40 ms (whole reader) |

The other hand: MediaPipe's left wrist sits 172 px (median) from RTMW's and its knuckles jitter 34 % of the hand.
And the clip has two people: MediaPipe's per-frame "largest person" switched to the other one in 27 of 156 frames
(the current video door has the same weakness; the comparison kept one person by interpolating the box).

Recommendation: **yes for the hands, through a shared 2-D module; not yet implemented.** MediaPipe Pose cannot give a
usable palm (the hand points are dropped in 61 % of the frames and noisy when kept); RTMW gives a stable hand with
its fingers. But RTMW is 2-D, and rally's lift (`pose3d.lift_clip`) needs a camera calibrated from the table's
lines and feet on the floor, which a gesture clip does not have. The clean split is one 2-D whole-body module and a
lift per lane:

    roplay/perception/pose/wholebody.py   (sketch)
      WHOLEBODY_IDX, COCO-WholeBody names           (moved from rally.human, re-exported there)
      Keypoints2D(Protocol): (img_bgr, boxes) -> (n, 133, 3)     rally.pose2d.PoseModel + a cv2.dnn backend
      PersonBoxes(Protocol): img_bgr -> (n, 5)                   rally's Faster R-CNN (CUDA) | MediaPipe's box (Mac)
      read_video_2d(video, model, boxes) -> WholeBody2D(kp (T,133,3), fps, size, boxes)   one person kept across frames
      Lift(Protocol): WholeBody2D -> 3-D joints     rally: TableLift (pose3d.lift_clip); gestures: MediaPipe's
                                                    3-D body + RTMW's hand points at the wrist's depth -> PoseTrack

Not done because it is not clean yet: the gestures' 3-D hand lift is new and unmeasured work, rally's detector is
CUDA-only and its CPU path needs onnxruntime (not on this Mac), and RTMW's training mix (cocktail14) includes
non-commercial datasets (`rally/pose2d.py`'s own note): fine for offline extraction, a review before it ships. No
rally code was changed; the ping-pong tests are untouched.

#### 4. The bow: what failed, what is physics, what is the twin

Round 2's torso gestures failed generation above `near` on torso fidelity. Measured on the twin (a ramp on the
waist pitch joint `idx03_body_joint3`, twin at the vendor class so no cap is in the way): it follows 0.05 and 0.08
rad/s within 2 mrad; asked 0.15, 0.3 or 0.6 rad/s it moves at 0.083 rad/s and trails (0.135 / 0.22 / 0.26 rad behind
after 0.3 rad). That is exactly the URDF's effort limit (50 N m) over the twin's passive damper on the torso joints
(600 N m s/rad, `g2_model.TORSO_KV`, "vendor gains not measured"); gravity is compensated in the twin, so the damper
takes all the force. The head the same way: 50 / 80 = 0.63 rad/s.

- **Twin model guess, not physics:** the 0.083 rad/s ceiling. The vendor rates the torso joints 1.21 rad/s (URDF
  `velocity`); the URDF's own Isaac drive (damping 1000) would be slower still, so its 50 N m is not a measured
  waist torque either. No torso tracking has been measured on the robot. The arms had the same problem and were
  fixed by putting the D term in the actuator (`g2_model.py`: "as a passive joint damper the limit capped only kp
  ... joints 3-7 topped out"); the same change for the torso is one line in `g2_model.py`, not made here: it
  changes the rehearsal twin every skill runs in, the user's call.
- **The gesture also asked a lot:** the person's bow is 95 deg of waist pitch (1.66 rad) at up to 2.5 rad/s.
- **What was done** (general, no bow-specific number): the tape is timed under the twin's own ceilings
  (`track_limits`), the bow is the torso's and head's part of CMU 111_02 (`parts: [torso, head]`: the arms are left
  where they are), and the adaptation picks its size (0.5 at both classes: a 48 deg bow).

| bow (CMU 111_02, torso + head) | `near` | `transit` |
|---|---|---|
| round 2 (95 deg, no ceilings) | 53.6 s, pass (torso 0.80) | 18.4 s, FAIL (torso fidelity 0.08: the twin trails) |
| round 3, with the twin's ceilings (registered) | 34.9 s at 0.5 size, pass (torso 0.74) | 30.1 s at 0.5 size, pass (torso 0.74) |
| round 3 without them (caps only; computed, not gated: the twin could not follow) | 16.9 s at 0.5 size | 8.9 s at full size |

So the bow is registered at both classes, a 48 deg bend of the waist and a dip of the head, and at `transit` it is
slower than at `near` would be without the ceiling: about 70 % of its 30 s is the twin's guessed waist speed. If
the real waist follows its rated speed, re-run with `stage_options.student.track_limit: false` (after measuring it):
8.9 s at `transit`. At the demo table it is refused (the parked hands ride into the table as the waist leans), as
every torso gesture was in round 2: the demo's "a person bows, the robot bows back" works today only with the hands
clear of the table. Renders: `renders_modular/bow.png|mp4`, `renders_modular_transit/bow.png|mp4`.

#### Not verified / open in this round
- Twin only; no person has looked at the renders yet (`renders_modular/`, `renders_modular_transit/`: a sheet,
  person above at the moment of their clip each robot frame shows, and the twin's video on the robot's clock).
- The bars of the adaptation are stated, not measured: 2 cycles, 3x slower, amplitude 0.5. Whether a 0.5-size wave
  at the robot's pace reads as a wave is for a person to judge.
- Fidelity is measured against the person's full-size motion, so a gesture played at amplitude a scores at most
  about 1 - (1 - a)^2 (0.75 at 0.5); the bar (0.5) was kept.
- The palm is followed for the OmniPicker only (`hand_frames.yaml` has one entry); a robot without an entry
  follows the hand's direction only, as before. The silhouette is the twin's mesh with the fingers closed.
- The rest-bend correction assumes a relaxed hanging hand is straight; where the clip's arm does not hang at rest
  nothing is taken out.
- The twin's torso ceiling sets the bow's length; on the robot it is not known (measure the waist's tracking at
  0.1-0.5 rad/s before any torso gesture runs above `near`).
- `side` was run in the gate's largest corner and in a test; a mirrored gesture on a robot whose neutral pose is not
  mirror-symmetric starts from a different pose (the way in takes it there).
- The pose-source recommendation rests on one clip with two people and motion blur; no 3-D hand lift was built.
- The torso gestures are still refused at the demo table: the hands parked over it ride into it as the torso leans
  (bow at 33 %: `arm_r_link7|table_work` -29 mm). An entry that lifts the hands clear first is not built.

**Commands** (this Mac; the sweep under `~/roplay_data/factory/sweep.lock`):

    G=~/roplay_data/gestures
    python scripts/factory/gesture.py --root $G/jobs_modular --registry $G/registry_modular --renders $G/renders_modular \
        run-set scripts/factory/gesture_set_1210.json [--only wave bow] [--force]
    python scripts/factory/gesture.py --speed transit --root $G/jobs_modular_transit --registry $G/registry_modular_transit \
        --renders $G/renders_modular_transit run-set scripts/factory/gesture_set_1210.json
    python scripts/factory/gesture_hand_frames.py wave --root $G/jobs_modular     # the hand frame numbers and picture
    python scripts/factory/gesture_pose_compare.py $G/clips/commons_hand_wave.webm $G/pose_eval/mediapipe_hand_wave.npz
    pytest -q tests/test_factory_gesture.py                                       # 18 quick + 3 slow (about 1 min)

## Library v2: one skill list, the skill viewer, objects, safety (2026-12-10, branch console-library-v2)

The Factory tab's Library was a set of card sections plus a Bench tab; it was confusing. It is now three pages in one
frame (list left, 3-D view middle, details right): **Skills**, **Objects**, **Safety**. Twin only: nothing in this
work ran on the robot or the Thor; the robot profile and every real cap are unchanged.

### 1. Skills and the skill viewer (the bench is now how every skill is shown)

- **One list** (`roplay/factory/bench/entries.py`, served in `GET /bench/skills` as `entries`): every registry
  manifest, every action-library entry and every decider tool, one entry per skill name. A gesture registered in
  several registries is one entry; its versions are listed newest first (newest `provenance.made`, then the newest
  file) and the newest is shown; the others are picked under About. Chips: Planned / Learned (actions), Gestures,
  Other (the brain's own tools: say, order, recall, fetch, act). A `brain` badge when the decider's tool list
  (`roplay/orchestrator/tools.py` TOOLS, read only) has it. Drafts, skill packages and video verbs left the Library:
  the factory's Jobs page has them under **Work in progress** (`GET /factory/wip`).
- **No rehearse button to watch.** Picking a gesture plays its **saved tape** at once when the settings are the
  saved ones (empty space, the speed it was saved at, its default parameters, no box): `GET /bench/tape/{id}`
  (`catalog.tape`: the tape's knots on the servo's spline at 20 Hz, the other joints at its neutral pose; no twin).
  Any other setting starts a **twin run by itself** 0.6 s after the last change (`SETTLE_MS`); the server answers a
  finished run of the same spec on the same manifest bytes from memory (`cached`, 12 kept) and a new spec replaces
  a run still going (`replace`: the old process is killed first; still one at a time). The latest twin run is the
  rehearsal Play on robot asks for; with the saved tape shown, "run it in the twin" makes one.
- **One space switch**: Empty | Around the robot (the newest eyes look in the console's data folder). For an action
  the first is the demo table (an action needs a table and an item). Test scenes, "Both", start poses, seeds and
  the item picker are gone from the page (the API still takes them).
- **Obstacles** are added, picked and dragged in the 3-D view; a compact list over the view, only the picked box
  shows its x / y / z / size.
- **Speed: one slider in rad/s**, from the profile's slowest class (0.2) to the code's hard ceiling (2.0), a mark at
  the profile's NEAR cap (0.3, "safe on the robot today"), above it "twin only until measured on the robot". The
  acceleration and the link-point ("hand") limit follow by one rule from the profile's own numbers
  (`speeds.rule_points` / `limits_at` / `caps_at`): linear between the NEAR point (0.3 rad/s, 0.5 rad/s^2,
  0.25 m/s) and the transit point (1.5 rad/s, 2.0 rad/s^2, 1.0 m/s), held flat beyond (nothing measured says more):
  at 2.0 rad/s a tape bound by acceleration plays no faster than at 1.5. At the NEAR cap the rule gives exactly the
  NEAR caps a gesture is timed under (tested). The page shows one line, "limited by: acceleration / joint speed /
  hand speed" and the length. `RunSpec.speed_rad_s` carries it (the class stays in the API); the tape is re-timed as
  before and, when the parameters are not the defaults, the gesture skill composes and times it under `caps_at`
  (`params.speed.speed_rad_s`). Above the NEAR cap the twin runs a marked in-memory profile copy
  (`speeds.twin_profile`, its link limit now the caps' own); at or below it, the profile itself. The twin's own
  per-joint ceilings the tape was timed under (`track_limit_rad_s`: head, torso) now stay in force on the bench.
- **Outcome as one line** ("fine", "plays at 79 % size", "refused: box_1 at the right arm"); the numbers folded.
- **Play on robot**: the same checks and path; "robot caps" now also accepts a speed at most the NEAR cap read
  from the profile (`bench.robot_cap`). Pressed only on this fake console with a stub player.
- **No twin path, said plainly**: hand-written actions (go_to, look, pick, place, discard, hand_over, home) and the
  brain's own tools show "no twin run for this skill yet"; a hand-written action links its planned version when one
  is registered (pick -> planner_pick, discard -> planner_place). The learned pick_rldx: not run here.
- Fixed on the way: the re-timed manifest's `timeout_s` was rounded to 0.1 s and could land a hair under the tape's
  own length, so a gesture at a new speed was refused "takes 53 s, more than the skill may run (95.7 s)"; it is
  rounded up now.

### 2. Objects

- **One list** (`roplay/library/objects.py`, `GET /library/objects`) merging the object categories, the standard
  forms, the mesh items, the twin's item kinds and the item memory, by what the files say themselves: a category
  names its mesh (`geometry.mesh`) and its twin kinds (a kind named like the category); a standard form joins the
  category of the same key; the rest are entries of their own. Each entry says which files it came from. Chips: Mesh
  (configs/items has its shape, or the twin builds it from a description: the clamshells), Stand-in (a box,
  cylinder or sphere of its size), Remembered (item memory). An entry with no size known has neither shape chip.
- **3-D view at real size**: the console's one renderer, the robot hidden, the item on a 1 cm grid (10 cm above
  30 cm): its convex parts (`GET /library/mesh/{item}/{path}`, only `configs/items/<item>/parts/*.obj|stl`, Mac-local
  files), else its stand-in shape, else a dashed box ("no size known"). The articulated clamshell is drawn closed.
- **Details**: size, mass, friction, the material (a property now: the remembered material word looked up in
  materials.yaml; the Materials list is gone), the pick's grasp rules for its category (grip notes), the rest
  folded under More, the source files. The old Items card section left the Library.

### 3. Safety

- `roplay/library/safety.py`, `GET /library/safety`: the guards as the guard file has them (what each checks, its
  code, its modes) and every speed limit read where it lives: the code's hard ceiling (2.0 rad/s), the cap measured
  safe today (profile NEAR, 0.3 rad/s), its acceleration (0.5 rad/s^2) and hand speed (0.25 m/s), the clear cap and
  the three speed classes, the operator-only hand speed, the stop model; the stop tests the profile records
  (`speed_caps.measured_stops`: none today, said so). Each says when it holds ("always", "every run today", "only
  when nobody is within reach") and which skills (gestures / planned / learned; the classes: planned actions); a
  guard lists the skills whose safety names it. The middle shows the speed rule the Skills slider follows, one chart
  per quantity on the same joint-speed axis, the measured cap and the transit point marked.
- The Library's old card sections are gone (`GET /library` answers 404); its pages are Skills, Objects, Safety.

### How to run it (this Mac, a fake console; the user's own stays on 8811)

```
S=<scratch>; W=$S/library_v2; mkdir -p $W/data $W/gate          # eyes looks copied into $W/data/eyes (the detected space)
ROPLAY_SKILL_CMD=$W/stub_player.sh ROPLAY_BENCH_REGISTRIES=fixture=$S/fixture_reg \
ROPLAY_GATE_DIR=$W/gate ROPLAY_ARM_STATUS=$W/arm.json \
  .venv/bin/python -m roplay.runtime.g2.console.server --port 8812 --fake-feed --log $W/live.log --data $W/data
open http://127.0.0.1:8812/#skills          # also #objects, #safety; Factory -> Jobs -> Work in progress
(cd console_app && npm run build)           # the bundle into roplay/runtime/g2/console/static (next-*)
.venv/bin/python scripts/console_bench_shots.py --port 8812 --out <dir> [--action] [--press-stub]
.venv/bin/python scripts/console_browse_shots.py --port 8812 --out <dir>
```
Tests: `tests/test_factory_bench.py` (speed rule, the one list, the saved tape, a run at one joint speed),
`tests/test_console_bench.py` (cache, replace, tape route, robot caps by speed), `tests/test_library_objects.py`,
`tests/test_library_safety.py`, `tests/test_library_view.py`, `tests/test_console_browse.py`; vitest
`bench/bench.test.ts`, `objects/objects.test.ts`, `safety/safety.test.ts`.

### Not verified (Library v2)

- Nothing on the robot or the Thor. Play on robot was pressed once, on the fake console on port 8812 with a stub
  player (`ROPLAY_SKILL_CMD` printing a RESULT line) and a scratch gate dir, on a fixture marked real_ok.
- The speed rule between and beyond the profile's points is stated, not measured: linear from NEAR to transit,
  flat past transit (so above 1.5 rad/s an acceleration-bound gesture plays no faster). Above 0.3 rad/s everything
  is twin only.
- The saved tape is the stored knots on the servo's spline, not a twin run: it has no way in or out, no clearance
  and no guard numbers (the page says so and offers a twin run). The rest of the body is at the tape's neutral pose.
- The cache is the console's memory (12 runs): a restart forgets it; one changed setting re-runs the twin.
- Hand-written actions (go_to, look, pick, place, discard, hand_over, home) and the brain's own tools have no twin
  path on the bench; the page says so. No new twin path was written (the action code is in the off-limits
  roplay/sim/skills.py and RehearsedSkills).
- Objects: the merge is by what the files name (a category's mesh and twin kinds, a standard form of the same key);
  a remembered item stays its own entry (its words are listed as "named like" a category, not merged). Its size
  comes only from what the memory measured. The articulated clamshells are drawn closed. Item memory on this fake
  console is a scratch file of two picks written for the screenshots.
- "brain" means the decider's tool list today (`tools.py` TOOLS); registry skills reach the decider only where a
  ToolBox loads the registry (not the live path).

### Measured (this Mac, 12-10, fake console on 8812, one twin run at a time)

| what | result |
|---|---|
| wave (newest: registry_modular_transit), picked | saved tape at once, no twin run (16 s tape) |
| wave at 0.3 rad/s, empty | twin run by itself: fine; limited by hand speed, about 53 s |
| wave at 0.3, around the robot (look 12-08 10:16, 57 obstacles) | fine |
| wave + a box dragged, then put at the right arm | refused: box_1 at the right arm (0.6 s wall) |
| wave at 2.0 rad/s (twin only) | fine; acceleration binds, about 16 s (no faster than 1.5: the rule is flat past transit) |
| wave, amplitude 0.8 at 2.0 rad/s (composed under the rule) | fine |
| fixture_nod_realok, "run it in the twin", Play on robot | 8 of 8 checks; pressed once against the stub player |
| planner_pick, demo table (seed 0), picked | twin run by itself: fine, 147.6 s wall, 19.4 s of twin |
| a run whose frames are still coming | plays as they come (checked: 0.3 s into a nod while "running in the twin") |

Screenshots (not in the repo): `/private/tmp/claude-501/s/651001242179/scratchpad/library_v2/` `before/` (the
old Library), `skills_final/` (the Skills page, every step above), `browse3/` (Jobs, Work in progress, Objects,
Safety).
