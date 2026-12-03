# Handoff: defensive ping pong (`roplay/rally/`) -- reconcile the spec, research, then the twin

Read `docs/handoffs/_common.md` first.

## The starting design
`docs/handoffs/ping_pong_spec_v3.md` is a full implementation spec written for an agent on
2026-11-29: right-arm penhold defensive blocking on the G2, onboard cameras only, a 100 Hz servo
process + 30-50 Hz planner (no LLM mid-rally), a physics EKF for the ball, a hard safety gate
(paddle box vs table / net, smash abort, freeze in place), a MuJoCo ball/table/paddle scene, a
lifecycle with the Brain and personas talking between points, and a 5-gate pytest suite. Use it
as the design, **but it predates a lot of the repo** -- reconcile it before building.

## Known drift (verify each, then update the spec in a short "v4 deltas" section of your doc)
1. **Arm speed -- the big one.** The spec assumes `max_joint_vel_rad_s: 1.2` and a robot sweep to
   2.0 rad/s. The robot's servo cap today is **0.3 rad/s** (`configs/robots/agibot_g2_omnipicker.yaml`
   `control.max_joint_vel_rad_s`, enforced by `roplay/robot/safety.py` and `RealG2`'s `g2.Servo`
   `max_vel`). Raising it is the user's decision alone, after a dedicated robot test like the
   stop test. Your first job is the numbers: what return / block rate the twin gets at 0.3, 0.6,
   0.9, 1.2 rad/s (with the spec's arm lag), so the user can decide with data. Never change the
   cap in the profile; simulate higher limits only through the rally block / test parameters.
2. **Robot interface.** There's no `RealRobot`: the real robot is `RealG2`
   (`roplay/runtime/g2/real_g2.py`) behind the `Robot` interface (`roplay/robot/interface.py`),
   with the motion gate (console START / PAUSE / STOP gate files), `roplay/robot/safety.py` and a
   safety receipt per run. A rally servo process must go through the same gate and safety checks,
   not around them. Read the stop test (`roplay/runtime/g2/stop_test.py`, roadmap A1) for how
   stops are proven.
3. **Personas:** Slacker is now **Burnout** (`configs/personas/burnout.yaml`; the alias still
   loads). Personas have a new schema (`roplay/storage/schemas.py` `PersonaProfile`: character,
   behaviour, memory, voice, body incl. face + clips) -- `docs/persona_role_scenario.md`.
4. **Brain wiring:** tools are code in `roplay/orchestrator/tools.py`, not declared in a role
   YAML. Check how a role adds a tool (the table job did it with a `ToolBox` subclass:
   `roplay/orchestrator/table_job.py`) and propose the smallest hook; don't edit the shared Brain.
   A scenario (`configs/scenarios/`, `roplay/scenario/`) is how a job goes live from the console.
5. **Voice barge-in** is now `roplay/voice/barge.py` (`BargeJudge`) + `Interrupt` + `is_stop()` in
   `roplay/voice/loop.py`; the live table job holds the arm on speech via `roplay/voice/table_live.py`
   (`LiveReflex`). The spec's "only stop words abort mid-rally" maps onto these: reuse them.
6. **Head / eyes:** the face runs on the voice board (`roplay/runtime/g2/face/`); head gaze is
   `roplay/character/`. Check what "lock the head" means against what exists.
7. **Tests:** the suite is ~535 tests now (not 324); the regression gate is the whole suite.
8. **External claims to verify in research, not trust:** YOLO26-pose and its INT8 numbers,
   `ruckig` version / API, `mink.AxisAlignTask` (mink version in `.venv`), the head stereo pair
   at 1920x1536 @ 60 FPS (`docs/g2_robot.md` has what we measured), ITTF bounce numbers.

## Also check (review of the spec, 2026-12-01)
9. **Cameras are 30 fps JPEG, not 60 Hz raw** (`docs/g2_robot.md` "Cameras and audio": every
   stream incl. head stereo 1920x1536 is 30 fps JPEG). Redo the latency budget with 30 Hz + JPEG
   decode; the twin must sample at 30 Hz with decode delay. Spin from 2-3 post-bounce frames
   (66-100 ms) is likely too noisy -- cut it from v1 unless the twin says otherwise.
10. **`ruckig` is not installed** -- a new dependency; confirm it has aarch64 wheels for the Thor.
11. **Arm lag 64-101 ms is unsourced.** We only have slow-wiggle tracking error. Sweep lag as a
    parameter; put "measure arm lag at speed" on the Robot-day proposal.
12. **Sweep acceleration too, not only velocity.** At 6 rad/s^2 reaching 1.2 rad/s takes 0.2 s --
    most of the post-bounce window. Report return rate on a (vel, acc, lag) grid.
13. **Waist yaw moves the head cameras.** Ball positions need the camera pose at each frame's
    timestamp (joint-state / frame time sync). Lock the waist in v1 unless the numbers demand it.
14. **No second servo process.** `RealG2` already servos at 100 Hz behind the gate; the smallest
    correct hook is a planner feeding targets into that path. Propose it, don't build around it.
15. **Human safety is missing from the spec.** Add "person inside the arm's reach -> no motion"
    (the one v1 use of pose); smash / shot-type intent can wait.
16. **Table drift check at 5 mm / 0.5 deg** is below head-depth noise at ~2 m; needs ArUco or a
    looser threshold.
17. **Test 4's >=75% at 1.2 rad/s** -- state it at the speed the user picks.
18. **Do the arithmetic before the twin:** a reach-in-time bound (paddle travel within the
    post-bounce window per vel/acc/lag) answers most of item 1 in an hour; the twin confirms it.
    At 0.3 rad/s expect ~7 cm of paddle travel -- a static block. Add a rung below "block a slow
    toss": place the paddle before the hit (from stance / a called zone) and hold.

**Priority:** a side track -- **no robot time until demo 1 is done.** Section 10 goes on the
Robot-day queue as a proposal only, marked after demo 1.

## Phase 1: research + reconcile (write `docs/research/ping_pong.md`)
- Frontier survey: Google DeepMind's table-tennis robot (2024), humanoid / legged table tennis and
  badminton (2025), commercial table-tennis robots, catching / blocking robots: sensing rates,
  latency budgets, arm speeds, prediction vs control splits, and how they keep people safe.
- The G2 vs those numbers; the speed sweep in the twin (item 1); the drift list resolved; versions
  ranked (block a slow toss -> block a gentle lob back over the net -> rally) with go / no-go each.
- Recommend the Phase-2 scope. Stop and ask the user before building.

## Phase 2: build in the twin (after the user's OK)
The spec's modules, tests 1-4 and the physics scene, adapted per the deltas, at the speed the user
picks. The safety invariants in spec section 9 gate 2 are non-negotiable at any speed.

## Rules for this one
Never raise a speed / acceleration cap or edit `control:` in the robot profile; never bypass the
motion gate or safety checks; nothing on the robot. The spec's section 10 (robot bring-up,
including the speed sweep) goes on the Robot-day queue as a proposal for the user to approve.

## You own
`roplay/rally/`, `roplay/sim/ping_pong_scene.py`, `configs/roles/ping_pong.yaml`,
`configs/venues/ping_pong_table.yaml`, a `rally:` block appended to the robot profile (append only),
`scripts/replay_ball_tracker.py`, `scripts/play_*.py`, `tests/test_rally*.py`,
`docs/research/ping_pong.md`. Read-only everywhere else.
