# Handoff: the skill factory (Track E)

Read `docs/handoffs/_common.md` first.

## Why
Demo 1, demo 2 and ping pong are single points. The goal is a system where the user asks for
something the robot can't do yet ("stack these cups", later "feed me with chopsticks") and an
offline pipeline of coding agents builds the skill: gather video, build the sim, write a teacher,
train a small camera-only policy (system 1), test it, and register it so the decider (system 2) can
call it the next time. The reference is Cléo (https://cleo.blog/): the coding agent builds the
stack offline and is out of the control loop at run time.

What we already have that this builds on:
- System 2: decider, tools, reflex stop, motion gate (`roplay/orchestrator`, `runtime/g2/motion_gate.py`).
- A privileged-state teacher: the planner stack (`SimSkills.pick` + twin rehearsal). It has never
  been used to produce training data.
- Real-to-sim from one look (`TabletopMeas.to_scene()`).
- One self-improving loop: Vid2Sim V3 (`roplay/vid2sim/proposer.py` + `regress.py`).

What is missing (checked 2026-12-06):
1. No skill plug-in point. Skills are methods on `SimSkills`; `pick_skill` in `configs/models.yaml`
   is "wired: none". `docs/research/landscape/modular_brain.md` proposes `PickSkill`; not built.
2. `RehearsedSkills` replays a rehearsed path inside a tube, so a closed-loop policy cannot run on
   the real robot. `docs/library.md` foresees a `monitor` safety mode; not built.
3. No training stack: MuJoCo on CPU only, no RL / teacher-student / VLA code in the repo.
4. No asset fetching or generation.
5. The factory is not code: no job spec, stage gates or queue; the `cant_do` gap log is not built.

## Target shape
A job moves through gated stages; each stage writes its output and a pass/fail to the job folder,
and a failed gate stops the job with a reason.

1. **Intake**: `cant_do` (or the user) writes a task spec: words, items, a success check.
2. **Evidence**: Ray-Ban or web video -> Vid2Sim -> object motion (the "what").
3. **Sim build**: assets + scene, checked against a real look.
4. **Teacher**: the existing planner where it can do the task; otherwise RL on a GPU sim with
   rewards from the video's object motion.
5. **Student**: a camera-only policy fine-tuned on teacher episodes (RLDX-1 first, pi0.5 as the
   outside comparison; tools at `~/rlwrld-ro` on the 5090).
6. **Gate**: frozen-seed twin eval (the `regress.py` pattern), then real trials on a robot day;
   real failures go back to the teacher in sim (DAgger-style).
7. **Register**: the skill shows up as a tool for the decider and runs behind the motion gate.

Two routes, and the factory must say which one a request takes:
- **Sim route**: rigid items (pick, place, sort, push, drawers, simple insertion, handover).
- **Human-data route**: food, cloth, tools held in the gripper, anything near a person. Published
  work has no automatic path for these; they need teleop demos plus real-robot improvement, with
  sim only for reach and transport. Chopstick feeding is on this route and needs a safety review
  by a person; do not try to automate that away.

## Phase 1: research (write `docs/research/skill_factory.md`)
Start from this list (read at abstract level only on 2026-12-06; most have no released code, so
check before relying on any of them):
- Agent-built skills: Cléo; Agentic Data Curation (arXiv 2612.06252); ENPIRE (2606.19980);
  SimEX (2609.38982); Agentic RSR (2610.10479); AnyTask (2512.17853, 44 % real average: the honest
  number for a pipeline with no real loop).
- Video to robot: Ego2Sim2Humanoid (2611.19196, closest to Ray-Ban-first); X-Sim (2505.07096).
- Sim RL to real: Lin et al. (2502.20396, https://toruowo.github.io/recipe/).
- Assets: PhysX-Anything (2511.13648), SAM 3D, TRELLIS.2. Eval: PolaRiS (https://polaris-evals.github.io).
- Vendor: Genie Sim 3.0 (https://github.com/AgibotTech/genie_sim): official G2 assets on Isaac Lab.
- Success checks: RoboReward (2601.00675) found VLMs not accurate enough as reward models, so the
  gate uses sim-state checks; a VLM is a second opinion at most.
Decide and write down: (a) the skill interface and manifest; (b) GPU sim: MuJoCo Warp (keeps the
calibrated twin) vs Genie Sim on Isaac Lab; measure both on the 5090 before choosing; (c) the
episode format (LeRobot v3 is what `scripts/learn/abw_to_lerobot.py` writes).

## Phase 2: build (after the user OKs the recommendation)
1. **Skill interface + registry, designed against a stub.** A skill takes a perceived object and a
   robot, sends commands only through `robot.servo` / `command_end_effector`, honours `Interrupted`,
   and returns a `Receipt`. A manifest per skill: name, words the decider sees, what it needs
   (cameras, items), safety mode (`rehearsed` or `monitor`), which embodiments it is verified on.
   Test: a scripted stub skill registers, appears in `ToolBox.schemas()` of a test toolbox, runs in
   the twin, returns a receipt.
2. **Episode logging in one format** from the twin (head + wrist cameras from `sim/sensors.py`,
   joint state, commands, receipt). Test: N teacher picks in the twin write a dataset that loads
   and replays to the same end state.
3. **Factory job spec + stage runner**: a job folder, resumable stages, a gate per stage, a log.
   Generalise the V3 loop pattern; don't copy it. Test: a dry-run job with stub stages passes and a
   stub failing gate stops it with the reason.
4. **First real job: distil pick.** Teacher = `SimSkills.pick` in the twin; student trained on the
   5090; gate = the A3 twin bench (`sim/grasp_bench.py`) against the planner on the same seeds.
   Train under the speed cap: the gate refuses commands over 0.3 rad/s, it does not slow them.
5. Later, in this order: GPU-parallel sim for RL teachers, asset generation, the `cant_do` intake,
   the real loop.

## You own
New packages `roplay/factory/` and `roplay/skills/registry.py` (plus `roplay/skills/manifest.py`),
`scripts/factory/`, `tests/test_factory*.py`, `tests/test_skill_registry*.py`,
`docs/research/skill_factory.md`, and this file.

**Do not edit** (arm/brain session, busy with demo 1's three-in-a-row bar):
`roplay/orchestrator/tools.py`, `roplay/sim/skills.py`, `roplay/runtime/g2/rehearsed.py`,
`roplay/runtime/g2/motion_gate.py`, `roplay/robot/safety.py`. The wiring of the registry into
`ToolBox` and the `monitor` safety mode both need those files: write the exact change you need in
your research doc as a request and tell the user. It lands after demo 1 passes, or as a small
behaviour-preserving change the arm/brain session makes.

## Where things run
This Mac is shared (max 3 workers, one sweep at a time): interface, logging, factory code and
small twin tests only. Training and GPU-sim trials go on the 5090 laptop or the H100s, with the
user's go; agents themselves run on this Mac, not headless on the laptop. Nothing on the robot or
the Thor without the user's go; real trials go in the Robot-day queue.
