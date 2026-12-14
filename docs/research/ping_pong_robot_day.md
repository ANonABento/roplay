# Ping pong -- robot-day runbook (stages 0-2) and plan

Goal: play ping pong with the G2. This is the staged path from the twin (docs/research/ping_pong.md)
to a real rally. (12-13: stage S, the setup at the table, comes first; the zone game is out.) **Nothing here has run on the robot yet.** Stages 0-2 below are ready to run: exact
commands, pass lines, abort criteria. Every command was rehearsed on the Mac against the twin
(`--twin`: rendered stereo / head depth / LiDAR, the simulated arm); each passes there (one zone-game
call in six disagreed, see stage 2). Stages 3+ are the plan after that, each needing the user's go.

All of it: `scripts/play_rally_robot.py` (one script, a subcommand per step). Every step writes
`$ROPLAY_DATA/ping_pong/<time>_<step>/summary.json` with each pass line, prints PASS/FAIL per line,
and exits 0 only if all passed.

## Ground rules (every stage)

- The user is at the e-stop. One person feeds balls / walks in for the tests; nobody else within 2 m
  of the robot's right arm.
- **Speed: the profile's 0.3 rad/s, never edited.** Nothing in stages 0-2 raises it; the rally's
  real-rally tool refuses at that cap. A faster arm (stage 4+) only via a separate profile variant the
  user approves.
- All safety layers on: the rally's gate (paddle >= 12 cm over the table, >= 15 cm from the net), the
  person stop (a person point within 1.1 m of the shoulder: head depth in front + both LiDARs beside /
  behind; any source silent 0.2 s = stop), stop words, the motion gate (console PAUSE / STOP), RealG2's
  joint rules, 0.3 rad/s Servo cap and watchdog, the e-stop.
- Torso, base and left arm stay still (RealG2 refuses torso motion; the base isn't used). The head stays still
  too, except stage S's looks (gate + dead-man, 0.3 rad/s) and, with the user's go, H1-H3 below.
- Before any motion: a console page open (it is the dead-man: closing it latches STOP) and the gate
  opened with START (only from the start pose).
- A FAIL ends that stage for the day unless the user decides otherwise; write down what happened.

## Setup (once, the morning of; no motion)

**Run from `~/roplay_git`** after docs/robot_day_runbook.md step 0 (the pull to the Mac's HEAD and the
`data/twin/g2/mj4.0.1/` model copy). Code at HEAD loads the robot model from `data/twin/g2/mj<MuJoCo
version>/` (since 0746f49): no `ROPLAY_TWIN_STALE_OK`, no old flat build (K14).

```bash
# Thor (ssh -i ~/.ssh/id_ed25519_personal agi@10.42.1.101), after step 0
cd ~/roplay_git
source ~/app/env.sh ~/app                       # the GDK
PY=/data/roplay/brain-venv/bin/python           # MuJoCo 4.0.1 (the twin check's venv); the voice venv may lack MuJoCo (K4)
$PY -c "import numpy, scipy, mujoco, PIL, agibot_gdk; print('ok', mujoco.__version__)"   # must print ok 4.0.1
ls data/twin/g2/mj4.0.1/g2.xml data/robot/g2_2026-11-28/sensor_extrinsics.json
$PY -m py_compile scripts/play_rally_robot.py roplay/rally/*.py && echo compiled
$PY scripts/play_rally_robot.py --help
```
If `agibot_gdk` doesn't import in that venv (it's built for the system Python's version), use
`source roplay/runtime/g2/voice/env.sh` and its `python` instead, provided it imports MuJoCo; if neither
venv has both, stop and tell the voice/console session (K4). Below, `python` = whichever passed.

**Fallback** (step 0 fell back to the old per-stream folders): a separate copy, with the Mac's model:
```bash
# Mac, at HEAD
ssh -i ~/.ssh/id_ed25519_personal agi@10.42.1.101 'mkdir -p ~/roplay_pp/data/twin/g2'
git archive HEAD roplay configs scripts data/robot/g2_2026-11-28/sensor_extrinsics.json \
  | ssh -i ~/.ssh/id_ed25519_personal agi@10.42.1.101 'tar -x -C ~/roplay_pp'
rsync -a -e "ssh -i ~/.ssh/id_ed25519_personal" data/twin/g2/mj4.0.1/ agi@10.42.1.101:roplay_pp/data/twin/g2/mj4.0.1/
# Thor: cd ~/roplay_pp, then the checks above
```

Abort setup if the import / file checks fail.

Copy results back after each stage (laptop):
`scp -r -i ~/.ssh/id_ed25519_personal agi@10.42.1.101:/data/roplay/ping_pong/<run> data/robot/ping_pong/`

## Stage S -- setup at the table (12-13; the head moves, nothing else)

Wheel the robot to the table's end, facing it, about a metre back; no tape, no hand-entered numbers.
Console page open (the head move goes through the motion gate and the dead-man, `capture_view._head_to`).
```bash
python scripts/play_rally_robot.py check                     # 0a first: the stereo calibration the view check uses
python scripts/play_rally_robot.py setup                     # ~10-12 s on the robot (the head at today's 0.3 rad/s rule)
```
The head looks left / centre / right (yaw +0.45 / 0 / -0.45 rad, pitched 0.30 rad down from where it is), the three
head-depth looks are merged and the table is fitted (top plane, end line, sides, corners, the net; the existing
`table_from_depth`). It then says (printed `SAY:` -- read it out) where to roll the robot, e.g. "Please roll me 29
centimetres left, 15 centimetres forward, turn 7 degrees left". Roll it, run `setup` again; repeat until it says
"The robot is in a good spot." (twin: 2 rounds median, never more than 4). At the end the head stays at the play pose it
picked; the torso height it wants for this table is in `summary.json` (`posture`) -- **not commanded** (RealG2 refuses
torso motion: set it with the vendor tools if the table isn't 0.76 m, or leave it: +-3 cm costs ~nothing in the twin, see
the plan's 12-13 block).

| Pass line | Needs |
|---|---|
| table_found | a table fit from the merged looks (or, failing that, from single looks / pairs) |
| placement | base within 5 cm / 3 deg of the spot (`setup_stand` in configs/venues/ping_pong_table.yaml: 0.764 m behind the end line, 0.30 m left of the centre: the scorecard's spot), corrected for the torso's shoulder shift |
| table_height | 0.73-0.79 m (and the net's height, logged) |
| reach | the arm holds 3 zones along the end line (the rally's IK + gate, `routine.zones_for`) |
| view | the person's hit, the net and the contact window inside both head stereo images at the picked head pose |
| time | <= 15 s (twin: 1.8 s a round; on the robot the 0.3 rad/s head moves dominate, ~2-3 s a look) |

Output: `$ROPLAY_DATA/ping_pong/<time>_setup/session_cal.json`. Later stages read it with `--session latest`
(glide; their own table fit then only checks the table hasn't moved: the 2 cm / 1 deg drift rule). Without
`--session` every stage fits the table itself, as before. Twin rehearsal: `setup --twin` (on the spot: ALL PASS in
1.8 s, the head pick yaw -0.21 rad = the session's hand-set -0.20; off the spot: "roll me 29 cm left, 15 cm forward,
turn 7 deg left").

Abort: the head doesn't move (gate closed / dead-man) or moves anywhere but the four poses; a table fit that puts the
table visibly wrong (the corners it prints vs a tape: > 3 cm); `reach` fails on the spot (the paddle or the profile is
wrong: stage 1a).

## Stage 0 -- sensors only, the arm still (no motion; the gate can stay closed)

Robot on the setup's spot (stage S), or (no setup) behind the table's end line, ~0.6 m back, roughly centred on the
robot's right half (the twin's `rally_stand`: base 0.60 m behind the end line, 0.30 m left of the centre).
Head joints as stage S left them (no setup: the twin uses head pitch 0.45 rad, yaw -0.20). Orange balls (40 mm). Good light.

**0a. Check** -- every source delivers, the stereo calibration is read and saved.
```bash
python scripts/play_rally_robot.py check
```
| Pass line | Needs |
|---|---|
| stereo_lens | the head stereo intrinsics read from the GDK (fx > 0, size) |
| stereo_baseline | 5.5-6.5 cm (factory mounts: 6.0) |
| head_depth | >= 60% valid pixels |
| lidar_front, lidar_rear | >= 500 points a sweep (a room gives ~20k) |
| joints | the 3 head joints read |

Also printed: the stamp clock ("wall" expected) and the gate state. Saves `stereo_calib.json`, which
every later step uses. Abort if any line fails (no later step is meaningful without it).

**0b. Sensors** -- guided recording with live checks (~2.5 min).
```bash
python scripts/play_rally_robot.py sensors            # --secs-clear 60 --secs-walk 20 (defaults)
```
Table: 5 head-depth looks at the start and again at the end. Then two prompted phases:
1. *clear* (60 s): everyone > 2 m from the robot; toss / gently hit balls over the table toward the
   robot from the far end, all over its half.
2. *approach* (20 s): one person walks to the robot's right side (~0.8 m from the arm), stands 3 s,
   then in front of the arm (~0.8 m), 3 s, then backs away past 2 m.

| Pass line | Needs |
|---|---|
| table_found / table_repeat | a fit; all 5 single looks fit, within 2 cm / 1 deg of the 5-look fit |
| pairs_per_s | >= 25 stereo pairs a second |
| unpaired_frac | <= 5% of left frames without a right one within 5 ms |
| track_ms_p90 | tracker <= 25 ms a pair on the Thor (p90) |
| found_in_flight | >= 85% of the frames inside tracked flights, >= 3 flights |
| false_person_frac | <= 2% of frames with a person point < 1.1 m during *clear* |
| person_seen | a point < 1.1 m during *approach* |
| table_drift | start vs end fit <= 2 cm / 1 deg |
| watch_ms_p90 | person watch <= 100 ms a frame on the Thor (p90); a source silent 0.5 s stops the arm in stages 1-2 |

Abort / stop for the day if: `found_in_flight` < 50% (the colour thresholds don't suit the room: try
the other ball colour or more light, then re-run 0b), `false_person_frac` > 10% (something static near
the arm reads as a person: look at the run's summary, move it, re-run), or `person_seen` fails (the
stop can't be trusted: no motion stages).

**0c. Analyse** (laptop or Thor) -- the recording replayed through the same tracker; numbers for the twin.
```bash
python scripts/play_rally_robot.py analyse /data/roplay/ping_pong/<time>_sensors
```
Gives per-frame noise by range (twin assumes ~5 / 14 / 31 mm at < 1.5 / 1.5-2.5 / > 2.5 m; rehearsal
measured 4 / 8 / 12 mm), tracker time, flight coverage -> `analysis.json`. No pass line: these feed
the twin. If the noise is > 2x the twin's, note it (the rally plans with the twin's numbers today).

## Stage 1 -- paddle on, arm at 0.3 rad/s, every stop tested (no ball)

Mount the paddle (docs/research/ping_pong_paddle_mount.md). Console page open; START.

**1a. Paddle vs model** (no motion).
```bash
python scripts/play_rally_robot.py paddle
```
Prints where the model puts the blade centre (height over the floor and over the table top, distance
behind the end line, left of the centre line); measure each with a tape and type it in.
Pass: each within 1.0 cm. If not: fix the mount, or measure the real offset and set the profile's
`rally:` `paddle_out_m` / `paddle_mount_deg` / box sizes to it (then re-run 1a). **No motion until it
passes** -- the gate's clearances come from these numbers.

**1b. Glide + stops.**
```bash
python scripts/play_rally_robot.py glide
```
Prompted, one step per Enter (`q` quits; the arm holds where it is):
1. glide to ready, each zone (forehand / middle / backhand), ready -- 0.3 rad/s, ~5-15 s each;
2. **stop word**: the arm glides to the far zone; type `stop` + Enter while it moves -> it holds;
3. **person**: the arm glides to the first zone; step within 1 m of its right side or front -> it
   holds; back away (the script waits until the watch reads clear), back to ready;
4. **gate refusal**: the gate is asked for a paddle 5 cm under its clearance -> refused, nothing moves;
5. **console PAUSE**: press PAUSE while the arm glides to middle, wait 3 s, RESUME -> it holds, then
   carries on.

| Pass line | Needs |
|---|---|
| stop: stop word | stopped, <= 0.3 s after the Enter |
| stop: person | stopped, <= 0.3 s after the first person point < 1.1 m |
| stop: gate refusal | refused, no motion |
| stop: console pause | held (RealG2 recorded a gate hold) and resumed |
| min_table_clear_m | measured paddle (measured joints, every tick) >= 12 cm over the table, > 0 ticks sampled ("never over the table" passes) |
| min_table_distance_m | the paddle's closest corner to the table's body >= 10 cm, whole run (twin rung 0: 14 cm) |
| watch_ready | every person-watch source delivering before the first move (10 s) |
| robot_receipt | RealG2: no violations, top speed <= 0.315 rad/s, no watchdog-risk ticks, healthy |

**Abort at once (e-stop if anything moves unexpectedly):** a stop that doesn't stop (press STOP, then
the e-stop); the paddle visibly closer than ~10 cm to the table or the net; any SafetyViolation or
health error (the script ends; the arm holds -- bring it home with the console's RESET only when the
user says so); the arm moving with someone within 1 m.

## (Stage 2, the zone game: removed 12-13)

The user (12-13): the zone game isn't demo-worthy -- it is out of the plan. `play_rally_robot.py zone` and its code
stay (the twin rehearsals and tests use them); nothing below needs it.

## Active head and torso (12-13; twin results in docs/ping_pong_mvp_plan.md; each needs the user's go)

The twin's ball eye had no field of view until 12-13 (it saw the ball wherever the head looked). With the view on, a
head held at yaw -0.20 sees ~82 % of each incoming flight but only ~46 % of its last 45 cm (one seed): the late re-plans
lose their frames. A head that leads the ball with the EKF sees ~99 % / ~97 % (same seed; the scorecard numbers are in
the plan). On the robot, in order:

**H1. Head speed evidence (no ball, no arm).** Today every head move is under the robot-wide 0.3 rad/s rule
(`capture_view.HEAD_VEL_MAX`); the tracker in the twin runs the head up to 1.4 rad/s (the vendor's head model allows
2.5 rad/s, 40 rad/s^2; its own idle / dance motions reach 0.85 / 1.27). Stream the head with the vendor's servo stream
(`gesture_player`'s head stream, `move_head_joint_servo`) through yaw sweeps at 0.3 -> 0.6 -> 1.0 -> 1.4 rad/s peak, the
user by the robot, nobody within reach of the head; record command vs measured each tick (`head_servo_probe.py`). Pass
per step: measured within 10 mrad + 10 ms of the twin's head (0.105 s dead time), every stop word / PAUSE holds the
head within 0.4 s. The cap goes up only on this evidence.

**H2. Camera / joint stamps.** The table-frame ball while the head moves uses the head pose at each frame's stamp
(`StereoTracker(head_at=HeadPoseRecord(...))`). Measure the stamp offset: the ball on a stand at 2 m, the head swept at
the H1 speed; the stand's tracked position must stay within 1 cm (p90). The twin's 5 ms what-if is in the plan.

**H3. Head tracking, no arm motion.** `--head lead` equivalent on the robot (a head-follow thread on the H1 head stream,
the twin's `head_view.HeadAim` + EKF): tosses as stage 0b; pass: ball in both images >= 95 % of each flight's frames
(vs the fixed head's number from 0b), tracker frames still found >= 85 %, the person watch still silent < 2 % (the head
depth turns with the head: the watch already reads the head joints per frame).

**Torso.** The twin says no (plan 12-13): a waist turn coupled to the stroke, under the vendor waist limits (1.21 rad/s,
2.0 rad/s^2) and its measured 0.15 s lag, returned 8-12 % at 1.5 rad/s against the base's 46-57 % -- rest to rest a
2 rad/s^2 waist turns only ~0.05 rad in a 0.3 s stroke, and the lagging waist puts the paddle where the plan didn't. Nothing for the robot now; the static torso height
for the table is the setup's (stage S). Before any torso motion during play: RealG2's torso mode and the person rule
following the live shoulder (the arm / safety owners).

## Decisions made overnight (2026-12-02, without the user; revisit any)

- Stages renumbered to the orchestrator's 0-2 (sensors / paddle + stops / zone game); the old "rehearse
  in the twin" stage is now the `--twin` rehearsal of each command; arm identification moves to 3.
- Runs from `~/roplay_git` once step 0 has put everything there (K14); `~/roplay_pp` only as the fallback.
- The stop word in stages 1-2 is typed (`stop` + Enter): the voice loop isn't running there. Voice
  stop words come with the console scenario (`ping_pong_live`) once the real arm is cleared.
- Stereo calibration read live (GDK intrinsics + TF extrinsics) in 0a, with the factory dump in the
  repo as fallback; every later step reuses 0a's file.
- Table: 5 head-depth looks, median; the net (when seen, within 8 cm of where the near edge puts the
  middle) places the table along its length -- the near edge alone read 2-4 cm short in the twin.
- Person watch: everything at or under the table top within 6 cm of its footprint is ignored (edge,
  apron, legs), and LiDAR clumps under 15 cm (a ball smeared by 2 cm range noise); head-depth clumps
  under 8 cm. A hand resting flat on the table edge isn't a person point by itself (the arm above is).
- Pass-line numbers (top of scripts/play_rally_robot.py, `PASS`): set from the twin rehearsal with
  margin; the user may tighten them.
- Clearance (K8): "over the table" is +inf by definition when no paddle corner goes over the table (the
  zones sit just behind the end line), so the stages also measure the paddle's closest approach to the
  table's body (always finite) and require samples; `play_rung0.py` reports both.
- Person watch: a source silent 0.5 s (not 0.2 s) stops the arm in stages 1-2 (0.3 rad/s: < 15 cm of
  arm travel); the watch reads the head depth at every 3rd pixel (~6 ms a frame on the Mac).

## Status of the robot-side pieces

| Piece | State | Notes |
|---|---|---|
| Stereo ball tracker | **built, twin-rendered** | `StereoTracker` + `GdkStereoSource`; 76% returns on rendered frames, 3-7 ms a pair on the Mac. Stage 0 gives the real lens, noise, colour fit (ping_pong.md 13) |
| Person points | **built, twin-rendered** | `PersonWatch`: head depth in front + both LiDARs beside / behind (the head can't see beside the robot); fails closed (ping_pong.md 14) |
| Table pose | **built, twin-rendered** | `table_from_depth` + the net: 4 mm along, <= 2.3 cm across, <= 1.2 deg at stands >= 0.5 m |
| Paddle mount | **spec, not built** | docs/research/ping_pong_paddle_mount.md; stage 1a checks it |
| Stage scripts | **built, rehearsed on the twin** | scripts/play_rally_robot.py (check / sensors / setup / analyse / paddle / glide; zone kept, out of the plan), robot_rig.py |
| Setup at the table | **built, twin-tested (12-13)** | `table_setup.py`: 10 random tables / placements, table pose error median 3.3 mm / 0.14 deg, all placed in 2 rounds median (results/pingpong/setup_1213.json) |
| Head following the ball | **built (twin, flag)** | `head_view.py`; robot pieces: `StereoTracker(head_at=)`, `HeadPoseRecord`; H1-H3 above |
| Console scenario | **wired (twin)** | `ping_pong_live`; real arm refused until stages 0-2 pass (ping_pong.md 15) |
| Real-time swing planning | **built (twin)** | ~15-20 ms a plan on the Mac; Thor timing unmeasured. Needed from stage 5 |
| Feedforward for the real controller | **twin only** | needs stage 3 |

## After stage 2 (plan; each needs the user's go)

**3. Arm identification at 0.3 rad/s, paddle on.** Small sines / steps on the right arm, command and
measured joints logged (as on 11-28): fit kp, kv, friction, lag for the feedforward; the twin gets
the paddle's mass. Pass: the twin replays the run within its 11-28 accuracy.

**4. Speed step-up, no ball (the user picks each cap; a separate ping-pong profile variant).**
0.6 -> 1.0 -> 1.5 -> 2.5 rad/s. Shadow swings in the air; tracking vs the twin; the wrist (joint 5,
18 N*m) at speed; a stop from top speed (distance vs the gate's +5 cm); servo latency. Pass per step:
tracking within 2x the twin's, stop distance within 5 cm, 0 faults.

**5. Swings at gently fed balls, at the passed cap.** The rally with the swing library (twin: 73%
returned fed, 52% against mixed spin, with 50 ms planning charged). Pass: returns over the net, 0
faults, every stop smooth.

**6. Rallies.** Placed anywhere, then the person's normal game; then through the console scenario.

## What the twin can't tell us yet

The real controller at speed; the real bounce and spin; stereo noise and colour on real frames; the
robot's own arm in the depth (the self-filter on the moving arm); planning compute on the Thor; how
people actually hit at a robot.
