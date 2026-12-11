# Defensive ping pong -- research, reconcile, Phase-2 scope

Stream: `roplay/rally/` (handoff `docs/handoffs/ping_pong.md`, design `docs/handoffs/ping_pong_spec_v3.md`).
Phase 1, 2026-12-01. **Side track: no robot time until demo 1 is done.** Nothing here ran on the robot.

## TL;DR

- **At today's 0.3 rad/s cap the G2 cannot return a ball.** A gentle ball taken at the robot's end
  needs 0.5-1.5 m/s of paddle push to get back over the net; 0.3 rad/s gives ~0.18 m/s. It can at
  best *block* (stop) a ball aimed close to where the paddle already is.
- **The spec's own limits don't play either.** In the twin (60 gentle-to-medium shots, 30 Hz eyes
  tracking from the human's paddle), the spec's 1.2 rad/s / 6 rad/s^2 / 40 rad/s^3 blocks **5%**
  and returns **0%**. Returns first appear at **2 rad/s with 12 rad/s^2 and 200 rad/s^3: 27%**
  (3 rad/s: 33%). The spec's test 4 (>= 75% returned at 1.2 rad/s) is out of reach.
- **When the robot commits matters more than speed.** Waiting until the ball crosses the net or
  bounces gives **0% at every speed up to 3 rad/s**; the eyes have to track from the human's paddle.
  Knowing the target *before* the hit (called zone / stance read) lifts 1.2 rad/s to 40-68% blocks.
- The other hard limit is the eyes: the G2 publishes **30 fps JPEG** stereo, ~4x slower than any
  system in the survey (125-360 Hz) with ~100+ ms more latency before the arm can start moving.
- Recommendation (sec. 6): Phase 2 = the twin stack (scene, EKF, safety gate, lifecycle, Brain hook)
  with limits as parameters, proven on **rung 0** -- the robot calls a zone, sets the paddle there
  before the hit and holds -- the one version that works at 0.3 rad/s. Returns need your decision
  on speed **and** accel / jerk, plus a robot test, after demo 1.

## 1. Frontier survey

| system | arm / body | ball sensing | latency | result | safety notes |
|---|---|---|---|---|---|
| [Google DeepMind, "Achieving Human Level Competitive Robot Table Tennis" (2024)](https://arxiv.org/abs/2408.03906) | ABB IRB 1100 (6-DoF) on 2 Festo linear gantries | 2 Ximea cameras, **125 Hz**, learned ball detector ([ICLR'25 workshop version](https://openreview.net/pdf/1e623e7e846d962a0eaded1d8f8844a2dc82aef2.pdf)) | ~**100 ms** end-to-end; 50 Hz control | 45% of 29 matches won; 100% vs beginners, 55% vs intermediate, 0% vs advanced | named weakness: fast balls, blamed on latency |
| [Sony AI "Ace", Nature 652 (2026)](https://www.nature.com/articles/s41586-026-10338-5) ([Robohub](https://robohub.org/sony-ai-table-tennis-robot-outplays-elite-human-players/)) | large industrial arm, roughly table length | **event cameras**; related work reports 200 Hz, 3 mm, ~10 ms | ~10 ms perception | won 3/5 vs elite, later beat professionals | industrial cell |
| [HITTER (2025), Unitree G1 humanoid](https://arxiv.org/abs/2508.21043) | humanoid, RL whole-body controller + model-based planner | **9 OptiTrack cameras, 360 Hz**, reflective-taped ball | not reported | 96.2% hit, 92.3% return, 106-shot rally | mocap, not onboard |
| [SMASH (HKU, 2026)](https://arxiv.org/abs/2604.01158) | humanoid whole-body | **onboard stereo only**, ball + ego pose at >50 Hz | not found | first consecutive onboard-only humanoid strikes (claimed) | closest to us |
| [ANYmal badminton, Science Robotics (2025)](https://arxiv.org/abs/2505.22974) | legged manipulator, RL | onboard stereo + perception noise model learned from real data | **~0.36 s** after the opponent's hit to a usable trajectory | rallies up to 10 hits | authors: faster cameras would help most |
| [Omron FORPHEUS](https://www.omron.com/global/en/technology/information/forpheus/forpheus_technology.html) | 5-axis parallel robot (coach) | 2 x **220 fps** 1440x1080 for the ball; 2 x RealSense 90 fps for the person | not published | commercial coach; deliberately returns hittable balls | fixed cell, the person never enters the workspace |
| [MIT fixed-arm ping pong (2025)](https://news.mit.edu/2025/ping-pong-bot-returns-shots-high-speed-precision-0508) | lightweight fast arm | external high-speed cameras | -- | ~88% hit rate over three swing types | lab |

What they share, and what we'd reuse:

- **Prediction and control are split.** A physics model (gravity, drag, bounce) predicts where and
  when; a separate controller moves the paddle. Same as spec v3 (EKF + planner + servo). Keep it.
- **Sensing is 50-360 Hz, and the only onboard-only systems (SMASH, ANYmal) are the slowest and
  weakest.** At 30 Hz we are below all of them; ANYmal's 0.36 s is the honest comparison.
- **Fast arms:** every system that returns balls uses an arm that moves at several m/s at the paddle.
  None run at anything like 0.3 rad/s.
- **Safety:** all of them work in a cell or at a distance where the person never enters the
  workspace; none publish a person-in-reach rule. A humanoid at a home table needs one (sec. 4).
- **Reuse:** no maintained open-source stack fits (DeepMind's and Sony's are closed; HITTER uses
  mocap). We reuse `mink` (`AxisAlignTask` exists in our mink 1.4.0), our `ArmIK`, MuJoCo, and the
  repo's gate / safety / reflex path. `ruckig` is a new dependency (not installed; check for
  aarch64 wheels on the Thor before using it -- `roplay/motion` already has jerk-limited profiles,
  which may be enough).

## 2. The G2 against those numbers

| | the survey | the G2 today |
|---|---|---|
| ball sensing | 125-360 Hz (50 Hz onboard) | **30 Hz**, JPEG stereo 1920x1536 (`docs/g2_robot.md`) |
| decode + detect + plan | ~10-100 ms | ~50 ms assumed (JPEG decode of a 1920x1536 pair is a real cost; unmeasured) |
| arm speed | metres per second at the paddle | 0.3 rad/s cap = ~0.18 m/s at the paddle |
| arm lag at speed | -- | **unmeasured** (spec's 64-101 ms is unsourced) |

## 3. Speed sweep in the twin (handoff item 1)

`scripts/play_speed_sweep.py`, results in `out/ping_pong/sweep.json`, tests `tests/test_rally_sweep.py`.

**Setup.** Table frame per spec sec. 2; the robot's base 0.35 m behind its end line, shifted 0.30 m
to its left so the right arm covers the middle; torso, waist and head locked. Ready pose: blade
centre 5 cm behind the end line, table centre line, 0.30 m up, face +x (`ArmIK` solves it cleanly).
60 shots, 4.5-6.0 m/s (mean 5.5), bouncing anywhere on the robot's half, table Kz 0.80-0.90 /
Kxy 0.75-0.85. **73%** of shots pass through a point the right arm can legally reach (the rest go
to the robot's backhand side). Every reachable point along each post-bounce path is IK-solved once
(blade centre within 5 cm of the ball, face as below, `ArmIK` safety limits + collision gaps); then
each (speed, accel, jerk, lag, commit) setting asks whether a jerk-limited move from rest gets there
in time. Paddle push for a return must be <= 0.6 m x the joint speed cap.

**Physics findings that don't depend on the arm:**
- With drag, a ball has to leave the human's paddle at **>= ~4.5 m/s** to reach the robot's half;
  the spec's "3.0-4.8 m/s gentle lobs" mostly can't cross the table.
- A **dead block** (stationary paddle) of such a ball, taken at the robot's end, never gets back
  over the net. A return needs **0.75-1.5 m/s of push** (median 1.5) -> >= 1.25-2.5 rad/s at
  the joints. **At 0.3 rad/s (0.18 m/s at the paddle) no return is possible**, at any timing.
- Timing (means): ball crosses the net at 0.38 s after the hit, bounces at 0.56 s, and is
  playable (>= 0.20 m over the table, inside reach) from 0.74 s to 0.88 s. A 30 Hz tracker that
  waits for the net + 4 frames + 50 ms + 80 ms lag starts the arm at ~0.65 s: ~0.1-0.2 s to move.

**Results** (lag 80 ms, 50 ms pipeline; block / return as % of all 60 shots):

| commit after | vel rad/s | spec limits: acc 6, jerk 40 | stiffer: acc 12, jerk 200 |
|---|---|---|---|
| human's hit + 4 frames | 0.3 | 3% / 0% | 3% / 0% |
| | 0.6 | 5% / 0% | 10% / 0% |
| | 0.9 | 5% / 0% | 13% / 0% |
| | 1.2 | 5% / 0% | 28% / 0% |
| | 2.0 | 5% / 0% | 33% / 27% |
| | 3.0 | 5% / 3% | 38% / 33% |
| net crossing + 4 frames | any <= 3.0 | 0% / 0% | 0% / 0% |
| bounce + 2 frames | any <= 3.0 | 0% / 0% | 0% / 0% |
| **0.25 s before the hit** (rung 0) | 0.3 / 0.6 / 1.2 / 2.0 | 10 / 27 / 40 / 58% blocks; returns 0 / 0 / 0 / 47% | 12 / 32 / 58 / 75% blocks; 0 / 0 / 0 / 70% returns |

- **Jerk is the hidden limit.** At the spec's 40 rad/s^3 the arm needs 0.15 s just to reach
  6 rad/s^2; extra speed buys nothing (5% from 0.6 to 3.0 rad/s). We have no measured jerk / accel
  limit for the G2 -- it belongs on the robot test list next to the speed.
- **Lag** (50 / 80 / 120 ms) moves blocks by only a couple of points at these rates; **acc 3**
  is the same as 6 with jerk 40.
- **The ready-pose strategy caps it.** 27% of shots are out of the right arm's reach (backhand
  side; waist locked), and the median block still needs ~0.9 rad at the busiest joint (wrist /
  elbow re-orientation). Moving the base between points or unlocking the waist would raise the ceiling
  -- but the waist moves the cameras (sec. 4, item 6).

**How far to trust it.** Optimistic: perfect prediction once committed, no time charged to build
the push, the paddle isn't in the collision model (only the arm), no spin. Pessimistic: the arm
starts from rest at the commit (no early coarse move then refine, which every real system does),
one commit per shot. The order of magnitude and the two cliffs (no returns below ~2 rad/s; nothing
after the net) are robust to both; the exact percentages are not.

## 4. Drift list resolved (spec v3 -> v4 deltas)

1. **Speed cap.** Verified 0.3 rad/s in `configs/robots/agibot_g2_omnipicker.yaml` `control:`;
   enforced in three places: `roplay/robot/safety.py` (per-tick step <= cap x dt),
   `RealG2.servo()`'s `g2.Servo(max_vel=cap x 1.05)`, and `RealG2.move_joints` (min(vel, cap)).
   v4: the `rally:` block keeps its own limits for the twin only; the robot is bounded by
   `control:` until the user changes it. Raising it is a **whole-robot** change today (every job
   reads the same cap); a per-job cap would be a change to `RealG2` (arm/brain session's file) --
   requested, not done.
2. **Robot interface.** There is no `RealRobot`. v4: the rally servo is **not a second process**.
   The planner computes targets; a 100 Hz loop calls `Robot.servo(names, q)`, which on `RealG2`
   already does the position check, the reflex hook, the motion gate (PAUSE holds, STOP raises)
   and the speed cap, and logs the safety receipt. Abort = stop calling `servo` / call
   `end_servo()` (the arm holds its last target). **New risk at higher caps:** a hold at the last
   command is an instant velocity step; at 0.3 rad/s that's harmless, at 1.2+ rad/s it needs a
   jerk-limited stop inside `Servo` / the gate -- that belongs to the arm/brain session, and must be
   proven with a stop test before any speed increase.
3. **Personas.** Slacker -> **Burnout** (`configs/personas/burnout.yaml`). The persona schema
   (`PersonaProfile`) gives voice + clips; v4 test 4 uses Hothead / Rookie / Burnout.
4. **Brain wiring.** Tools are code (`roplay/orchestrator/tools.py`). Smallest hook, as the table
   job did: a `RallyToolBox(ToolBox)` in `roplay/rally/` with a `play_rally` tool returning a
   receipt, plus `configs/roles/ping_pong.yaml` for the words and a scenario
   (`configs/scenarios/ping_pong.yaml`, voice/persona session's folder -- request it) to go live
   from the console. No edits to the shared Brain.
5. **Barge-in.** `RealG2` takes a `reflex` callable (the live table job passes `LiveReflex`, which
   trips on any speech). v4: the rally passes its own reflex that trips only on `is_stop()` words
   (`roplay/voice/loop.py`), so table clacks and chatter don't hold the arm; outside a point the
   normal `LiveReflex` is back. No change to `barge.py` / `loop.py`.
6. **Head.** The face runs on the voice board (`roplay/runtime/g2/face/`); head motion is
   `roplay/runtime/g2/character.py` (small nods). There is no gaze controller in `roplay/character/`
   (empty package). "Lock the head" in v4 = **don't send head commands during a point** (and
   **don't turn the waist**: the head cameras ride on the torso, so any torso motion moves the
   camera mid-flight). Nothing to lock beyond not moving it.
7. **Tests.** The suite is the regression gate (~374 test functions / ~535 with parameters).
8. **External claims:**
   - YOLO26n-pose: TensorRT FP16 57.2 mAP50-95 at 1.8 ms on a **T4** ([YOLO26 paper](https://arxiv.org/abs/2509.25164));
     Ultralytics says INT8 costs "far more" on YOLO26n-pose than on detection
     ([docs](https://docs.ultralytics.com/integrations/tensorrt)) -- the spec's 56.7 -> 33.4 is not
     confirmed but the direction is; and INT8 gave **no speed-up on Thor** in an NVIDIA forum report
     ([thread](https://forums.developer.nvidia.com/t/jetson-thor-agx-poor-int8-performance/363884)).
     FP16 stands. No Thor number exists; measure.
   - `ruckig`: not installed; version / aarch64 wheel unverified.
   - `mink.AxisAlignTask`: **exists** in our mink 1.4.0 (used by the sweep).
   - Head stereo: **30 fps**, JPEG, 1920x1536 -- not 60 Hz raw (`docs/g2_robot.md`).
   - ITTF: the **table** must give ~23 cm bounce from a 30 cm drop
     ([ITTF laws 2.1.3](https://cdn.megaspin.net/rules/pdf/2025/ittf-rules-2.pdf)); the spec's
     22-26 cm is right for the table (24-26 cm from 30.5 cm is the ball-on-steel test). The twin
     uses Kz 0.80-0.90 (sqrt(23/30) = 0.876).
9. **Spec items that change in v4** (from the 2026-12-01 review): 30 Hz + decode delay everywhere;
   spin proxy cut from v1 (2-3 frames at 30 Hz is 66-100 ms of data); sweep acceleration + lag,
   not only velocity; waist locked; **person-in-reach -> no motion** is the v1 use of pose (smash /
   shot-type intent later); table drift check needs ArUco or a looser threshold than 5 mm / 0.5 deg
   (head depth at ~2 m is noisier than that); test 4's pass rate is stated at the chosen speed.

## 5. Versions ranked, go / no-go

| rung | what | needs | at 0.3 rad/s (today) | go / no-go |
|---|---|---|---|---|
| **0. Hold the line** | robot calls a zone ("to my forehand!"), sets the paddle there before the hit and holds; the person aims at it; the ball is stopped (drops on the robot's side) | ball tracker for scoring only; no fast motion | works: the paddle is already there, so it's a block whenever the person hits it; **no returns** | **GO** -- the only rung that runs at today's cap |
| 1. Block a slow toss | person tosses / pats the ball; robot moves the paddle into its path | track from the person's paddle at 30 Hz, EKF, planner | 3% (hit-commit) -- **no** | NO-GO at 0.3; ~10-28% at 0.6-1.2 rad/s with acc 12 / jerk 200 |
| 2. Block a lob back over the net | as 1, plus a push of 0.75-1.5 m/s at contact | >= ~2 rad/s, acc ~12, jerk ~200, all measured safe | 0% | NO-GO until the user raises the caps (27% at 2 rad/s, twin, upper-bound-ish) |
| 3. Rally | repeated 2 | as 2 + early-move/replan planner | 0% | NO-GO; demo-grade only with a much faster arm or eyes |

## 6. Recommendation for Phase 2

**Phase 2 (twin only, after your OK), smallest useful scope:**
1. `roplay/sim/ping_pong_scene.py`: ball / table / paddle MuJoCo scene with the ITTF bounce test
   and the anti-tunnelling test (spec gate 1) -- needed by every rung.
2. `roplay/rally/`: schemas, ball EKF (gravity + drag + bounce, 30 Hz, decode latency, noise
   growing with range), safety gate (blade + handle box corners vs table / net, person-in-reach ->
   no motion), lifecycle (no head / waist commands in a point; stop-word-only reflex), and a planner
   that feeds `Robot.servo()` -- **all limits taken from a `rally:` block parameter, default = the
   profile's 0.3 rad/s**.
3. **Rung 0 end-to-end in the twin** with the Brain: `RallyToolBox.play_rally` -> receipt -> the
   persona reacts (Hothead / Rookie / Burnout). Tests: spec gates 1-3 adapted, gate 4 restated as
   "rung 0: ball stopped and no safety rule broken in 50/50 simulated points at 0.3 rad/s".
4. Keep `scripts/play_speed_sweep.py` as the speed / accel / jerk evidence for your decision on rungs 1-2.

**Not in Phase 2:** pose-based shot intent, spin proxy, ruckig (unless the existing jerk-limited
profiles in `roplay/motion` fall short), `agibot_g2_rh56dfx.yaml`, anything on the robot.

**Decisions only you can make:** (a) whether rung 0 is worth building as the ping-pong demo at all;
(b) whether returns are a goal -- that means a robot test of ~2 rad/s with acc ~12 rad/s^2 and jerk
~200 rad/s^3 plus a jerk-limited stop (arm/brain session), after demo 1.

**Requests to other sessions (not done):** arm/brain -- a per-job speed cap in `RealG2` and a
jerk-limited hold in `Servo` before any cap goes up; voice/persona -- a `configs/scenarios/ping_pong.yaml`.

## 7. Phase 2 results: rung 0 in the twin (2026-12-01)

Built (twin only, at the profile's 0.3 rad/s; nothing on the robot):

| file | what |
|---|---|
| `roplay/sim/ping_pong_scene.py` | ball / table / net / paddle at 2 kHz, quadratic drag, direct-solref contacts: table bounce 23.4 cm from 30 cm (ITTF ~23), paddle e ~0.8, cloth-like net (stops the ball, ~25% rebound) |
| `roplay/rally/ballistics.py`, `ekf.py` | shared flight model; 6-state EKF propagated to each frame's capture stamp |
| `roplay/rally/tracker.py` | `SimBallTracker`: 30 Hz, random phase, 50 ms latency, noise growing with range, out of view below the table top |
| `roplay/rally/paddle.py`, `geometry.py` | paddle FK / IK on `ArmIK` (its safety limits + collision gaps), table frame, 16 blade + handle corners |
| `roplay/rally/safety_gate.py` | corners vs table (>= 12 cm) and net (>= 15 cm) on every pose of every glide; **person within 1.1 m of the shoulder -> no motion** |
| `roplay/rally/routine.py` | zones from what the arm reaches; gated Cartesian route out of the tuck; one min-jerk glide at <= the cap through `Robot.servo()`; hold through the point; outcome from the EKF; stop-word-only reflex |
| `roplay/rally/toolbox.py` | `RallyToolBox` (`play_point(zone)`, `rest`, `say`, `act`) + `rally_brain()`; the shared Brain unchanged |
| `roplay/rally/table_cal.py`, `sim_launcher.py`, `twin.py` | drift check; the twin's person (aims at the zone, or misses into the net / long); the twin harness |
| `configs/roles/ping_pong.yaml`, `configs/venues/ping_pong_table.yaml`, `rally:` block in the profile | the job, the table, robot facts (never the speed) |
| `scripts/play_rung0.py`, `scripts/play_speed_sweep.py` | 100-point run; the Phase-1 sweep |
| `tests/test_rally_{physics,ekf,safety,lifecycle,end_to_end,sweep}.py` | 35 tests, ~1.5 min |

**100 points** (`scripts/play_rung0.py --points 100`, person's aim error 3 cm, 10% deliberate misses;
`out/ping_pong/rung0.json`):
- 77 blocked, 16 passed, 7 person's misses; **83% of aimed shots blocked** (the rest miss the
  15.5 cm blade on aim + model error); every net / long miss called as the person's.
- The robot's call agrees with the physics on **94%** of aimed shots (the rest: edge clips that
  carry on past); the contact offset it reports is within **8 mm** (median) of the physics.
- **Safety, every tick:** 0 robot faults, paddle >= **19 cm** over the table (limit 12), >= 1.3 m from
  the net, **0 ticks of arm motion during a point**, head / torso / left arm never commanded. A
  person within reach before a point -> refused, nothing moves; stepping in mid-glide -> the arm
  holds where it is. "Stop" / "freeze" hold it; chatter doesn't.
- **~18 s of robot time per point**, almost all the glide between zones at 0.3 rad/s (forehand <->
  backhand is 1.4 m of paddle travel). Same zone again: under 2 s. A demo would call neighbouring
  zones, or the person waits.
- Zones the right arm can hold at 30 cm over the end line: **y from -0.70 to +0.70 m** (forehand /
  middle / backhand) -- wider than the sweep suggested, because here the face only has to look at
  the person, not angle a return.

**What the twin doesn't cover yet:** the arm's links vs the table (only the paddle is checked), the
ball vs the robot's body, spin, a real tracker (`StereoTracker` needs the Robot-day capture), and the
voice loop feeding `StopWordReflex.heard()` (the hook exists; wiring it is the voice session's).

**Found on the way (requests, not done -- other sessions' files):**
- arm/brain: `SimRobot.hold()` re-targets *every* joint at its measured angle; with the default torso
  on its safety margin (body joint 2 = 0.035 rad) the measured value is a hair under it and every
  later command is refused. The rally twin stands the torso 2 cm inside the margin as a workaround.
- arm/brain: the per-job speed cap and the jerk-limited hold (sec. 6) still stand for any speed-up.
- Brain: `system_prompt()` always adds the item-change rule ("throw it in the bin..."), which is
  noise for a job with no items; skipping it when `role.menu` is empty would help.
- voice/persona: `configs/scenarios/ping_pong.yaml` to go live from the console, and the voice loop
  calling `rally.reflex.heard(text)` during a point.

## 8. Returns / rallies in the twin (rung 2, 2026-12-01..02, overnight)

**Morning summary.** The robot returns balls in the twin. With the person feeding its middle
(+-15 cm), **48% of balls come back over the net (44 / 92), rallies up to 8 returns** (the cap).
With shots placed anywhere (+-45 cm), **23% (14 / 62)**, rallies up to 2. Safety held throughout:
**0 robot faults**, the *measured* paddle never under 12 cm over the table (closest 12.1 cm), never
near the net (>= 0.89 m), torso / head / left arm never commanded; the live clearance watch made
3-4 smooth stops per 48 rallies. Clip: `out/ping_pong/rally.gif` (a 3-return rally, behind + side).
Numbers: `scripts/play_rally.py` -> `out/ping_pong/rally_fed.json`, `rally_random.json`.

**Main reasons no swing was found** (planner rejections, summed over candidates; random placement):
1. **Not enough time** (4,322): from the first usable prediction (3 frames at 30 Hz + 50 ms) to
   contact the arm has a median ~0.35 s and the best swing needs ~0.55 s at 2.5 rad/s.
2. **Stroke out of reach** (2,346): standing 0.46 m back (the chassis is 0.40 m deep), a stroke
   along the face normal leaves the arm's reach near the body or past it at the far end.
3. **Push** (~600): at the arm's real lever (~0.43 m per rad at the busiest joint, not the 0.6 the
   Phase-1 sweep assumed) 2.5 rad/s gives ~1 m/s at the paddle; some balls need 1-1.25.
4. Ball path outside the arm's window (~300); contact pose out of reach (~200).

**Settings (twin only).** Plans at 2.5 rad/s, 25 rad/s^2, 600 rad/s^3; the twin's command cap
3.6 rad/s (the vendor's URDF rates the right arm 3.6-4.7 rad/s per joint). The robot's profile
stays at 0.3; `play_rally` refuses to start on it (test). 3.0 rad/s did worse: the feedforward's
commands hit the 3.6 cap.

**What made it work** (each measured in the twin before keeping it):
- **Feedforward** (`roplay/rally/feedforward.py`): the twin's arm is the vendor's soft impedance
  controller with damping / friction fitted to the real arm (2026-11-28): it trails commands by
  ~70 ms and strays 0.1-0.3 rad at swing speed. Commanding q + (inverse-dynamics torque) / kp put
  it on the path (10x less error on a single-joint move). Needs the robot's controller identified.
- **Smooth paths**: cubic splines through the swing poses (no corners: a corner is an acceleration
  spike the feedforward turns into a command jump).
- **Direct swings**: no backswing; the run-up from the ready pose is the stroke.
- **Re-aiming every frame**: commit after 3 frames, then move the contact pose to the latest
  prediction with a smooth offset, accepted only if the corrected swing stays within speed /
  acceleration and the gate. Swing misses fell from ~40% to ~25% of swings.
- **Bounce model fitted to the physics** (Kz 0.90, Kxy 0.94: 4 mm vs 6.4 cm error 150 ms after
  the bounce). The real table's numbers come from the Robot-day capture.
- **Off-centre contact** (the blade is 15.5 cm: aim up to 4 cm off its centre), looser
  backswing / follow-through poses (only the contact pose must be exact), contact window out over
  the table (nearer the body the arm + paddle fold up).
- **Tracking during the glide back**: the next ball is watched while the arm returns to ready.
- **EKF**: restarts on a reversal (someone hit it) and on a jump (a new ball).

**Safety layers for a moving arm** (all tested, `tests/test_rally_returns.py`):
- every 5 ms of a planned swing, and a stop from its contact instant, cleared by the gate with
  **5 cm extra** (a fast arm cuts corners), plus the joint safety limits;
- the **live clearance watch**: every tick the *measured* paddle; within 2 cm of a limit and
  closing -> smooth stop;
- a stop word or a person within reach -> **smooth stop** (each joint decelerates at the
  acceleration limit; no velocity step at swing speed), then hold;
- commands clamped to the safe range and rate-limited under the cap; `Robot.servo()`'s own
  checks every tick as always.

**On the Brain:** `RallyToolBox` has `play_rally` next to `play_point`: the persona starts a rally and
gets back "N returns, then ...". At the robot's own cap it's refused with the reason, and the role
tells the persona to say so and offer the zone game (tested both ways).

**Found on the way:** the twin stood the robot 0.35 m behind the end line; the G2's chassis is
0.40 m deep -- fixed to 0.46 m (the venue standoff). The twin's net let balls through (fixed,
tested). The twin's setup tuck ran at the simulated faster speed (fixed: setup at 0.3 rad/s).

**Not covered:** the real arm's controller (feedforward identification), its tracking at speed,
the real table's bounce, real stereo noise / latency on the Thor, planning compute on the Thor
(the planner does many IK solves: fine in the twin, where time stops while it plans; on the robot
it needs a precomputed swing library -- next step), spin, the person's real shots.

**Next, if returns stay a goal:** a precomputed swing library (real-time planning), a ready pose
that follows the person's stance, and on Robot day (after demo 1): stereo capture + bounce, the
controller identification for feedforward, then a speed test at a cap the user picks.

## 9. Toward a proper rally (twin, 2026-12-02)

**Result.** Standing **0.60 m** behind the end line (venue `rally_stand`), 5 seeds x 16 rallies:
fed to the middle (+-15 cm) **66% of balls returned (154 / 234)**, placed anywhere (+-45 cm)
**58% (111 / 191)**; rallies to the cap of 8. Was 48% / 23% (section 8). 0 robot faults, measured
paddle >= 14.9 cm over the table, 2 / 7 smooth stops from the clearance watch per 80 rallies. Numbers:
`out/ping_pong/v9_so0.60_s0.15.json`, `v9_so0.60_s0.45.json`. Clip: `out/ping_pong/rally_v2.gif`.

What moved it, in order of effect (each measured on 5 seeds before keeping it):
1. **A twin modelling error, fixed.** The fitted arm damping (~ the vendor impedance kv) was a passive
   joint damper, so the torque limit had to beat kv*qdot on top: joints 3-7 topped out at
   **1.0-1.5 rad/s** (joint 5: 18 N*m / 18 = 1 rad/s) whatever the plan asked. On the robot kv is the
   controller's D term and the torque limit caps the sum. Same motion below the limit (the 11-28 fit
   holds); differs only at swing speed. Now in the shared model (`g2_model.py`, the twin owner's change,
   12-02). Wrist lag on a 1.9 rad/s move with feedforward: 0.17 -> 0.011 rad. This was most of the
   "swung and missed" and the stops; it also explains why 3.0 rad/s "did worse" in section 8.
2. **Re-aim across the face only.** A ball a little early / late meets the sweeping blade earlier /
   later in the stroke on its own; only the miss *across* the face needs moving. The re-aim now finds
   where the predicted ball meets the stroke and corrects only that: accepted re-aims 46 -> 135 on
   a seed, median paddle-to-ball miss 14 -> 7 cm. Fed 59 -> 66%, anywhere 46 -> 58%.
3. **Stand back.** Deep balls (bouncing within ~20 cm of the end line) only rise to hittable height
   behind it; at 0.46 m the arm folds up there. 0.46 / 0.60 / 0.70 m: fed 50 / 59 / 44%, anywhere
   42 / 46 / 49% (before the re-aim change). The contact window and ready pose now sit relative to
   the shoulder (`REACH_FWD`, `READY_FWD`), not the table.
4. **Bugs that hid swings:** the ball-speed check read the first noisy frames (a 5.5 m/s ball read
   7-12 m/s: no plan at all); the clearance watch read inf (paddle not over the table) as lag and
   stopped good swings (25 of 80 rallies); a feedforward lead could cross the |j6 + j7| rule (one
   fault: commands now fall back to the plan, or hold).
5. **Cruise time profiles** for swings that min-jerk can't time (same vel / acc / jerk limits, a long
   move ~20% sooner); a plan waits for the track's velocity sigma (<= 0.8 m/s), not a frame count.

**Tried, not kept:** a faster camera. 60 / 120 Hz did no better: per-frame stereo noise at the far
end (~3 cm at 3 m) dominates and velocity accuracy grows with track *time*, not frames (it also
exposed a frame-rate bug in the hit detector, fixed + tested). A sharper fix at range (e.g. a second
camera beside the table) would help more than frame rate. 3.0 rad/s plans: no better than 2.5.

**What's still between this and a proper rally:**
- **Real-time planning.** `plan_swing` takes a median **2.2 s** (max 7.6 s) on the Mac; the budget is
  one frame (~30 ms). The twin stops time while it plans; the robot can't. A precomputed swing
  library (contact poses over the reach window x face normals, cleared by the gate offline) is the
  next build. Re-aims are already 6 ms median / 24 ms p90.
- **Robot facts, all Robot-day:** does the arm reach 2.5 rad/s with its controller (mode 3) and torque
  limits -- the twin now says yes, unmeasured; the controller's real response (for the feedforward);
  the real table's bounce; stereo noise / latency on the Thor. Then a speed cap the user picks.
- The twin's person always reaches the robot's return and hits clean shots, no spin.
- Remaining losses (fed, 80 rallies): 35 swung and missed, 23 returns out (net / wide), 16 no swing.

## 10. Natural strokes, a harder person, reading the person (twin, 2026-12-02)

Runs at the 0.60 m stand, 5 seeds x 16 rallies (`scripts/play_rally.py`, 3 workers: the Mac is
shared). Gentle-feeder baseline (section 9): fed 66%, anywhere 58%.

**A harder person** (`--shots mixed --table-var`): shot types gentle / topspin drive / backspin push /
sidespin / wide corner (`sim_launcher.SHOT_TYPES`, mix 30/25/20/15/10%), spin in the scene (Magnus,
`K_MAGNUS`; the table's friction gives the bounce kick), a different table per seed (bounce Kz
0.84-0.91, grip 0.15-0.35). The person aims with their spin in their own model (not the kick); the
robot's EKF knows no spin. **Fed 55% (98 / 178), anywhere 46% (69 / 149)**, 0 faults, paddle >= 15 cm.
Per shot played, relative to gentle: sidespin ~2.5x as likely to beat the robot, top / backspin
~1.6x, wide ~1.3x. Spin in the EKF (estimated from the curve) is the next fix if this matters.

**Natural (elbow-low) strokes: not yet.** The repo's natural-elbow IK (`roplay/motion/ik.py`) is
global; the paddle IK hadn't used it (drift, now an option `PaddleKin.natural`). Ablation, fed, 2 seeds:
as was 67%; + elbow pull in the IK 56% (the elbow doesn't move: IK keeps its seed's arm shape);
+ ready 10 cm lower 37%; + an elbow-low ready pose 8%. Mount study (`paddle_mount_deg`, tilt / twist
of the paddle in the gripper): today's mount reaches all 24 window points and 18 of them with the
elbow > 10 cm below the shoulder; tilting the paddle makes both worse (60 deg: 8 / 24, none low). So
the mount isn't the problem: the low-elbow poses are different arm shapes (wrist flips) across the
window, not one family a swing gets to in time from one ready pose. **The swing library is the way
to a natural stroke**: precompute one consistent low-elbow family over the window and pick the ready
pose by swing time to it. Defaults stay elbow-up (`READY_PICK = "seed"`, `natural = False`).

**Reading the person** (`--intent 0.10`: the twin person publishes their aim +-10 cm, 250 ms before the
hit -- a pose tracker's best case; the paddle drifts toward it while no ball is in play): anywhere
**57% (104 / 184) vs 58%** without. No gain: at swing speed the sideways travel isn't what's short
(no-swing stayed 39 / 80). Don't build the pose tracker for returns now; it may still pay for rung 0
at 0.3 rad/s (Phase 1: 5% -> 40-68% blocks with the target known) and against faster shots.

**Ping pong in the console** (not built; other sessions' files, after demo 1): the console's Setup
already lists the `ping_pong` role (it reads `configs/roles/`), but going live with it would start the
standard pick-and-place ToolBox and no ball tracker. Needed: (1) `orchestrator/session.py` picks a
role's own toolbox (e.g. a role field `toolbox: rally` -> `roplay.rally.toolbox.RallyToolBox`) and starts
its nodes; (2) the on-robot `StereoTracker` (head stereo -> ball, plugs into `BallTracker.poll`); (3)
`configs/scenarios/ping_pong_*.yaml` (role + persona + the table venue); (4) console UI: live ball /
paddle view, score and return rate, and whether rallies are cleared or refused at the robot's cap.

## 11. Swing library: fast, not yet as good (twin, 2026-12-02)

`roplay/rally/swing_lib.py` (optional: `rally.swing_lib = SwingLibrary.build_or_load(...)`,
`play_rally.py --swing-lib`; off by default). Profiling: ~96% of `plan_swing`'s ~2 s was online IK
(~50 mink solves a plan). The library precomputes arm poses for blade positions (5 cm grid, 10-95 cm
in front of the shoulder, +-60 cm, 10-65 cm up) x 42 face normals (10 deg), each solved outward from
its neighbours from the ready pose, every one through the gate (+5 cm) and the joint rules, plus a
loose ring for backswing / follow-through poses; 105k exact + 24k loose poses, 7.5 min to build,
cached per stand. Also: the landing simulation at 10 ms steps (3x faster, 99% same calls) and a
joint-space follow-through when no Cartesian one exists (library only).

Planning drops to **~20 ms median, 35 ms p90** (budget ~30 ms: one frame). Returns don't keep up:
fed, 2 seeds: **33% vs 69%** with online IK. Why (per-ball comparison against online on the same
balls): online IK solves each contact from the arm's current pose and finds the nearest solution
(median 0.34 rad of joint travel from the swing's start); the library holds one arm shape per point,
often a farther one (0.42 rad) -> slower swings, less push ("needs 1.00 m/s"), and its backswing /
follow-through poses miss where neighbouring points ended up in different arm shapes (interpolation
then lands ~11 cm off and is rejected).

**Next:** keep several arm shapes per grid point and pick the one nearest the arm's current pose
at lookup (what online IK does implicitly), with a short warm-started IK refine of the contact
pose (~5 ms) if it's off; enforce shape consistency over all 8 interpolation neighbours. The same
multi-shape library is also the route to an elbow-low stroke (section 10): build it from an
elbow-low ready pose and compare.

## 12. Real-time planning: the library as a warm start (twin, 2026-12-02)

**Where the 2 s went.** Profiling the online planner: successful IK solves take ~2 ms; *failed* ones
ran the full 300 iterations x 3 rounds (~70-150 ms each) and were ~80% of the time. On 437 recorded
contact solves, 25 iterations a round gives exactly the same answers (same poses) 6x faster
(`PLAN_IK_ITERS`): online planning 2.2 s -> ~0.26 s median, returns unchanged (68% vs 69%, 2 fed seeds).

**The library as pre-screen + warm start** (`LibrarySolver`, refine on, the default): look up the
nearest library face (<= 8 deg) and interpolate the grid (partial is fine: it's only a start); no entry
means out of reach, no IK spent. Otherwise 8 IK iterations (x2) from that pose to the exact pose and
face, the posture pulled toward the arm's pose now (the null space of the blade): the nearest arm
shape, the thing the plain library lacked (section 11). On recorded contacts the refined pose is even
closer to the arm's pose than online IK's (median 0.09 vs 0.12 rad). Faces are continuous again.

**Planning latency is now charged.** The twin's clock is simulated, so a swing used to start 10 ms
after its frame however long the planner took. Now it starts no sooner than `PLAN_LATENCY_S` (50 ms)
after; on the robot (`rally.plan_wall_guard`) a plan that took longer is dropped and the next frame
replans (test: `test_a_plan_slower_than_its_latency_budget_is_dropped`). Each 50 ms costs ~4 points
(2 fed seeds: 0 / 50 / 100 / 150 ms -> 73 / 67 / 65 / 61%).

**Results** (5 seeds x 16 rallies, 2.5 rad/s, 50 ms charged; online IK had no latency charged):

| | gentle, fed | gentle, anywhere | mixed spin, fed | mixed, anywhere |
|---|---|---|---|---|
| online IK (sections 9-10) | 66% | 58% | 55% | 46% |
| library + refine | **73%** | **61%** | 52% | 43% |

0 faults, the paddle never under 16.5 cm over the table, others untouched, rallies up to the 8-hit
cap. Planning: ~15-20 ms median single process on the Mac (33-59 ms median, p90 120-150 ms with 3
sweep processes sharing it); the slow tail is mostly plans that fail anyway (every candidate tried).

**Next.** The tail: stop at the budget instead of finishing (anytime), and prune contact points the
library already says are too far to reach in time. Then the elbow-low library (a second library from
an elbow-low ready pose; the refine keeps whichever shape the arm is in). Thor timing is unmeasured.

## 13. The robot's stereo ball tracker (built and tested on twin-rendered frames, 2026-12-02)

`roplay/rally/stereo.py` (`StereoTracker`, same `poll(now)` as the twin's tracker), `stereo_robot.py`
(`GdkStereoSource`: the head stereo pair from the GDK on the Thor, with optional recording; `replay()`),
`stereo_sim.py` (test harness: the scene rendered from two cameras at the G2's factory stereo mounts,
6.0 cm baseline, JPEG-encoded, a skin-coloured person stand-in at the far end).

Per pair: JPEG decoded at 1/2 scale (DCT scaling) -> orange by colour *ratios* (skin, the red paddle,
the blue table and the net all fail it) -> blobs inside a window around the prediction (whole frame
without a track) -> left/right pairs that triangulate with their rays meeting, at a plausible size, in
the play volume (not under the floor or the table top), and within 0.6 m of the prediction -> table
frame + covariance (depth sigma = z^2 / (f B) x 0.15 px x sqrt 2).

Results (twin rallies run on it end to end, 2 seeds x 8 rallies, fed, swing library):

| | rendered stereo | twin's noise model (section 12) |
|---|---|---|
| returns | **76%** (50/66) | 73% |
| ball found (in play) | 88-89% of frames | 100% (in view) |
| error, < 1.5 m / 1.5-2.5 m / > 2.5 m | median 2 / 6 / 16 mm (p95 17-53 / 23 / 50 mm) | sigma 5 / 14 / 31 mm |
| processing per pair (Mac, 1 core) | median 2.7 ms, p90 6.8 ms | 50 ms assumed |

Fixed on the way: a shaded edge of the red paddle passed the first colour test (now green/red
0.40-0.80); two stray pixels paired into a phantom ball 1-2 m under the floor (play-volume check);
a hidden ball (behind the paddle at contact) let a stray blob in (prediction gate); labelling the
whole frame took 20 ms (now only the orange pixels' box, ~1 ms).

**Field of view:** with the twin's head pitch (~27 deg down) and the assumed lens (fx 1100 px, ~82 x 70
deg), the frame's top edge passes ~0.5 m over the far end line: a high ball at the person's end leaves
the frame. On the robot: read the real lens; tilt the head up ~10 deg for rallies if needed (the near
contact zone stays in view).

**Not modelled:** motion blur (the exposure is unknown; the tracker loosens its noise for smeared
blobs), real lighting / backgrounds / a white ball, the robot's own arm in view, the JPEG stamp clock.
The stereo lens (intrinsics) is not read yet: stage 1.

## 14. Table pose and person points from the robot's own sensors (twin-rendered, 2026-12-02)

`roplay/rally/head_depth.py`; harness in `stereo_sim.py` (`HeadDepthRenderer`: the profile's head depth
lens and mount, noise 1 mm + 2.5 mm/m^2, mm steps; `.lidar()`: Mid-360 sweeps ray-cast from the
profile's mounts, 1 x 2 deg, 2 cm range noise). The robot's own body isn't drawn.

**Table pose** (`table_from_depth`): the demo-1 surface finder gives the table top (~0.76 m); the near
end line is a robust line through the nearest top point of each 2 cm strip; each side edge a robust
line through the widest top points of 5 cm strips. Strips whose extreme point is where the *view*
ends (image edge, the 3 m range limit, next to a hole) don't count -- without that the image edge
passed for the table's side and most fits failed. The side edges (longer than the seen near edge)
refine the yaw; the outline is snapped to 2.74 x 1.525 m. 7 of 8 random stands (0.45-0.80 m back,
+-12 deg) fit: near corners 7-27 mm, yaw 0.2-1.2 deg, the top's height exact. The failure was the
closest stand (0.46 m): the near end line is under the head camera's view (the head is already at
0.45 rad of its 0.52 limit). For a fit within 2 cm / 1 deg (the drift check's thresholds) stand >= 0.55 m
back; two looks at the same table agree within the drift check. Good enough for play: the paddle's
margins are 12 cm, and ball, arm and table all go through the same frame.

**Person points** (`PersonWatch`, = `rally.persons`): base_link points from the head depth (`update`)
and both LiDARs (`update_points`) near the shoulder (1.6 m), minus the robot (demo-1 self-filter at the
measured joints), the paddle (its oriented blade and handle boxes + 4 cm), table top, net and floor,
in clumps over 8 cm across (a ball is 4). Each clump's point nearest the shoulder goes to the gate (1.1 m
stop). Twin checks: nobody / the person at the far end / the ball at the paddle -> nothing; leaning over
the table (1.0 m) -> stop; beside the robot (0.94 m) and behind-right (0.79 m) -> stop **by the LiDARs
only**: the head camera can't see beside the robot. So both are needed. Any source silent for 0.2 s
reports a point at the shoulder (fail closed). Mac: ~55 ms a head depth frame (the self-filter is
built once, ~10 s), ~5 ms a LiDAR sweep.

**Not modelled:** the robot's own arm in the depth (the self-filter's job; checked on the real arm in
demo 1, not here), real depth noise near edges, the net being a mesh (thin, partly see-through).

## 15. Ping pong in the console (twin, 2026-12-02)

Setup lists the scenario `ping_pong_live` (configs/scenarios/ping_pong_live.yaml: role ping_pong,
persona hothead, venue ping_pong_table, brain tools, arm twin). Go live starts the voice loop with
`--role ping_pong`; `voice/run.py` hands it to `roplay/rally/live.py` (`RallyLive`, like demo 1's
TableLive): the rally's brain on the twin at the robot's own 0.3 rad/s (the zone game; a real rally is
refused, as on the robot). Stop words in partial or final transcripts reach the arm mid-point; the
barge-in "hold" (any word) doesn't; an operator stop takes the arm out of service for the session; the
session ends with the paddle at rest and a log in $ROPLAY_DATA/ping_pong/. `arm: real` refuses to start
until robot day clears it (stages 1-3). No UI change was needed (the scenario shows in Setup); a
ping-pong view (zones, ball track, score) would be the next console step.

## 16. Robot-day stage scripts (rehearsed on the twin, 2026-12-02 night)

`scripts/play_rally_robot.py` runs stages 0-2 on the robot (check / sensors / analyse / paddle / glide /
zone; `roplay/rally/robot_rig.py`: read-only GDK sensors, stamp clock, 5-look table calibration, the
person-watch thread, `build_rally` on RealG2); `--twin` runs each on the Mac with rendered sensors.
Runbook with commands, pass lines and abort criteria: docs/research/ping_pong_robot_day.md.
Rehearsal: check, sensors (30 pairs/s, tracker p90 12-15 ms, 95% of in-flight frames, 0% false person
points while clear, person at 0.65-0.93 m seen, table repeat 0.3 cm / 0.1 deg), paddle, glide (every
stop held within a tick, measured paddle >= 14.6 cm over the table) all pass; zone 5/6 calls agree
(one ball lost behind the paddle). Found on the way: LiDAR range noise put the table's edge and a
passing ball outside the person watch's filters (now: everything at / under the table top within
6 cm, LiDAR clumps >= 15 cm); the near edge placed the table 2-4 cm short along its length (now the
net places it: 4 mm); the watch thread needs its own kinematics and a prebuilt self-filter.

## Robot-day proposal (after demo 1 -- not queued until the user approves)

Superseded by the staged plan in `docs/research/ping_pong_robot_day.md` (12-02); the list below is the
original draft.

Spec section 10, adapted. Each needs the user's go; none changes `control:` by itself.
1. **Stereo capture:** record 2-3 min of tossed balls at 30 fps; measure detection rate, JPEG decode
   time on the Thor, real Kz / Kxy. Pass: ball found in >= 90% of frames inside 2 m.
2. **Arm lag + accel / jerk at speed:** step and sine the right arm at the current cap; measure
   command-to-motion lag and what accel / jerk the joints actually follow. Pass: numbers for the twin.
   With a cap the user picks: does the wrist (joint 5: 18 N*m) follow a 2.5 rad/s move in mode 3
   (section 9: the twin now says yes; unmeasured).
3. **Stop test at a higher cap** (only if the user picks one): the A1 stop test at that speed with a
   jerk-limited hold. Pass: stops inside the A1 limits.
4. **Rung 0 dry run** (paddle mount, no ball, then gentle tosses, e-stop in hand).
