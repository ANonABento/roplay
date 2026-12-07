# Robot-day checklist (one ordered script, 12-08)

Every robot-day item from the docs below, merged into one order: **deploy -> bring-up (nothing moves) -> stop /
brake / lag tests (runbook M) -> vision -> demo 1 picks -> ping pong (robot 2)**. Each line has the command, the
pass/fail number and the doc it came from. The column **DR** is what the 12-08 twin dress rehearsal did with it
(`docs/research/dress_rehearsal_1208.md`): `ran` (ran here without the robot: twin / fake GDK / `--dry-run`),
`help` (only `--help` / compile / syntax), `robot` (needs the robot: why in the rehearsal report).
Contradictions between the docs and items with no command yet are listed at the end; read them before the day.

Sources (short names used below):
`RB` docs/robot_day_runbook.md (section letters / step numbers) · `RM` its section M (two-cap ramp) ·
`RF` its "Next robot day: first checks" · `RL` its section L (gripper protocol) · `RD` roadmap.md "Status 12-06"
"Next robot day" · `CP` console_plan.md "Robot-day additions" · `RA` research/demo1_reach_anywhere.md
"New on the real robot" · `RS` research/rehearsal_speed.md section 4 · `V1` research/vision_run1.md sections 5 +
"What is ready" · `TC` research/two_cap_speed.md · `AL` research/arm_loop_rt.md "Robot day" · `PP`
research/ping_pong_robot_day.md + PINGPONG_REPORT_1206.md stage 5 + PINGPONG_REPORT_CAP.md · `MEM` the user's
standing rules (robot 1 + Mac = demo 1/2, robot 2 + 5090 laptop = ping pong; the 0.3 rad/s profile cap is never
edited; a raised cap only after the measured ramp and the user's go).

Shorthands as in RB: `TH="ssh -i ~/.ssh/id_ed25519_personal agi@10.42.1.101"`, on the Thor
`cd ~/roplay_git && source ~/app/env.sh ~/app; export ROPLAY_DATA=/data/roplay; B=/data/roplay/brain-venv/bin/python`,
`E=~/.venvs/roplay-eyes/bin/python` on the Mac. **Rules for every step (RB "Rules")**: the user at the e-stop and
says "go" for anything that moves; console page open all day (it is the dead-man); a fresh look before every real
attempt; one step at a time, a FAIL ends that step for the day.

## 0. Night before / morning, Mac only (nothing contacts the robot)

| # | what | command | pass | from | DR |
|---|---|---|---|---|---|
| 0.1 | Mac twin + reach maps for HEAD | `.venv/bin/python scripts/robot_day_twin_check.py` | all PASS (12-08: stamp 7e7339fc0c992f74, maps `*_b2f9e9e900c8.npz`, carry `*_3749e82fb3b5.json`) | RB 0.5 | ran |
| 0.2 | preflight, Mac side + the Thor script it would send | `scripts/robot_day_preflight.sh --mac-only`; `scripts/robot_day_preflight.sh --dry-run` | Mac side 0 FAIL on branch g2-runtime; Thor script parses (`bash -n`) | RB B | ran |
| 0.3 | deploy dry run: the package, the diff vs the Thor, the venvs' imports | `.venv/bin/python scripts/robot_day_deploy_check.py --thor-head <Thor HEAD from 1.1; default 467f8b2>` | 0 FAIL; read every WARN (12-08: 229 commits, 117 added / 87 changed / 4 deleted; **twin stamp inputs changed: copy mj4.0.1 + maps**; venvs: toppra missing in both locks) | new (12-08) | ran |
| 0.4 | console with the fake feed, every screen at laptop sizes | `.venv/bin/python scripts/console_ui_check.py --size 1280x720 --size 1440x900` and `--replay ~/roplay_data/thor_1205/roplay` | 0 problems | CP, RB F | ran |
| 0.5 | quick tests of the robot-day paths | `.venv/bin/python -m pytest -q tests/test_stop_test_ramp.py tests/test_speed_cap.py tests/test_console_ramp.py tests/test_a1.py tests/test_arm_loop_rt.py tests/test_rehearsal_speed.py tests/test_robot_day_deploy_check.py` | all pass | RB E | ran |
| 0.6 | twin bench baseline for HEAD (optimistic, the kept 12-06 tables) | `.venv/bin/python -m roplay.orchestrator.three_twin --mode after --table <cube_right\|demo_table> --seeds 0 1 2 3 4 --out <dir>` (the kept tables, `data/bench/three_twin_scenes_1206/`, are copied in by default since 12-08) | 8/10 three in a row, 28/30 in the bin, 0 safety stops (70aa893: so; drawn afresh, demo_table 1 is another table) | RD, demo1_refusals | ran |

## 1. Deploy, robot 1 (Thor `10.42.1.101`; ~50 min; nothing moves)

| # | what | command | pass | from | DR |
|---|---|---|---|---|---|
| 1.1 | power on (charger, battery), Edge-LLM boot service (~10 min), `default` start pose saved | user; then `$TH 'cd ~/roplay_src/roplay/runtime/g2 && source ~/app/env.sh ~/app && python3 home.py save default'` only if preflight says it is missing | Edge-LLM answers `:18090` | RB 0.1 | robot |
| 1.2 | baseline preflight | `scripts/robot_day_preflight.sh \| tee out/robot_day/preflight_<time>.txt` | FAILs only about the checkout | RB 0.1, B | robot (dry-run ran) |
| 1.3 | robot-only edits on the Thor | RB 0.2's three `diff -rq` / `ls` lines over ssh | nothing newer than git, or copied back + committed | RB 0.2 | robot |
| 1.4 | push + pull | `GIT_SSH_COMMAND="ssh -i ~/.ssh/id_ed25519_personal" git push agi@10.42.1.101:/data/roplay/roplay.git g2-runtime`; `$TH 'git -C ~/roplay_git pull --ff-only && git -C ~/roplay_git log --oneline -1'` | the Thor's HEAD = the Mac's | RB 0.3-0.4 | robot (package built in 0.3) |
| 1.5 | twin model + maps to the Thor (**required this time**: stamp inputs changed since 467f8b2) | RB 0.5's two `rsync` lines (`data/twin/g2/mj4.0.1/`, `data/reach/*.npz *.json`); `$TH 'cd ~/roplay_git && /data/roplay/brain-venv/bin/python scripts/robot_day_twin_check.py'` | all PASS on the Thor | RB 0.5, deploy check | robot |
| 1.6 | toppra into the venvs (**user OK'd 12-08**, both venvs) | `$TH '/data/roplay/brain-venv/bin/pip install toppra==0.6.3'` **and** the voice venv `/data/roplay/venv` (the voice process times demo 1's moves too) | preflight line "venv ... imports toppra" PASS (else WARN: numpy fallback, same caps) | RF, deploy check | robot |
| 1.7 | console from the checkout | `export ROPLAY_THOR_ROOT='~/roplay_git'`; `$TH 'bash ~/roplay_src/roplay/runtime/g2/console/console.sh stop; bash ~/roplay_src/roplay/runtime/g2/voice/live.sh stop'`; `scripts/console.sh` | page up; preflight "runs from" `~/roplay_git` | RB 0.6 | robot |
| 1.8 | preflight again | `scripts/robot_day_preflight.sh` | **0 FAIL** | RB 0.7 | robot |
| rollback | any FAIL not fixed in 10 min | RB 0 "Abort / rollback" (old folders `~/roplay_src` / `~/roplay_g2`, never deleted) | - | RB 0 | - |

## 2. Bring-up checks (nothing moves unless marked)

| # | what | command | pass | from | DR |
|---|---|---|---|---|---|
| 2.1 | console: gate, health, cameras, Ramp page "Deploy check" row | open the page; Ramp tab (key D) | gate START-able, health green, 5 cameras; Deploy row PASS from `~/roplay_git` | RB 0.7, CP | ran (fake feed) |
| 2.2 | voice + twin arm | Setup: Clean up, Rookie, Arm **Twin**, Start session; say "Put the can in the bin", then "wait, not that one" | no `No module named 'mujoco'` in `/data/roplay/live.out`; twin arm holds on speech; end of speech -> first word < 1.5 s (`grep "\[voice\]" /data/roplay/live.log \| tail`) | RB 1 | robot (STT/TTS/Edge-LLM) |
| 2.3 | servo priority boot line | session log: `[voice] servo policy=auto ... motion_nice=0 voice_nice_now=5`; `ps -L -o tid,ni,comm -p $(cat $ROPLAY_DATA/live.pid)` | only `motion` at 0, the rest at 5; else `ROPLAY_SERVO_RT=off` | AL 1 | robot |
| 2.4 | RT limits | `ulimit -r`; `chrt -p $(pgrep -f gdk_service)`; `ps -L` on gdk_service | read and noted (FIFO stays off) | AL 2 | robot |
| 2.5 | servo load bench on the Thor (stand-in GDK, no robot) | `python scripts/servo_load_bench.py --voice-nice 5 --cpu-threads 1 --duty 0.3` + the default heavy case; off vs auto | gaps over 15 ms = 0 (try `ROPLAY_SERVO_SWITCH_S=0.0002` if not) | AL 3 | robot (Linux timing) |
| 2.6 | warm models | two Start sessions in a row; RESET while parked; `nvidia-smi` while parked | 2nd says "models: warm (reused)", Ready in a few s; RESET moves (lock free); note GB resident | RB H "Warm", RF 3 | robot |
| 2.7 | rehearsal workers (fork) | `ROPLAY_REHEARSAL_PAR=on $B -m roplay.runtime.g2.pick_place <scene> obj_N` (rehearse only) | `workers` entry of the timing line: lost = 0; gdk_service servo gaps unchanged; else leave it off (**the default on the Thor since 70aa893**) | RS 4 | robot |
| 2.8 | GPU gate with everything on (wrist joint 7 +-0.08 rad: **moves**) | `cd ~/roplay_git/roplay/runtime/g2 && python3 gpu_gate.py --load-cmd "sleep {secs}"` (+ the gpu_burn variant) | loop lateness / tracking as the 11-26 gate; health OK | RB 4 | robot |

## 3. Stop / brake / lag tests (runbook M; robot 1; arm moves)

Before: console open and driving (dead-man every tick on a ramp run), e-stop in the user's hand, table cleared,
nobody within 1.5 m (0.3) / **2.8 / 3.6 / 4.5 m** at 0.5 / 0.75 / 1.0. Three sets per step: empty, payload (full can
0.35 kg), extended arm (elbow ~-0.3 rad). Every step needs the user's go.

| # | what | command (Thor, from `~/roplay_git/roplay/runtime/g2`) | pass | from | DR |
|---|---|---|---|---|---|
| 3.1 | arm accel + lag at 0.3 (steps reach the cap) | `source ~/app/env.sh ~/app && python3 arm_response.py right /data/roplay/arm_resp_<date>.npz --joints 1,2,4` | saved; health OK (the fit is offline: `scripts/analysis/arm_lag_fit.py`) | RF 1, arm_lag_fit | robot |
| 3.2 | stop test at 0.3, 3 sets | `python3 stop_test.py --cap 0.3 --joints 1,2,4 --amp 0.15` (no prompt at 0.3) | every stop < 400 ms; >= 2 stops in each third of the speed range (else another set) | RM 1 | ran (twin, fake GDK) |
| 3.3 | check the step | Mac: `scp` the JSONs, then `.venv/bin/python scripts/speed_ramp_check.py --cap 0.3 --max-hand-m 0.05 data/robot/a1/stop_test_<step>*.json` | PASS; abort on: stop > 1.2x predicted (time or travel), lag > 50 mrad, non-scaling stops, hand > 50 mm, health, `tick_late_p99_ms` > 5 | RM 3-4 | ran (twin: see the report: a slow stop ABORTs on time in the twin; the real 12-02 test PASSes) |
| 3.4 | video per stop | 240 fps side video with tape marks; add `hand_m` / `elbow_m` to each stop's JSON by hand | hand <= 50 mm at 0.3 | RM 2 | robot |
| 3.5 | ramp step 0.5 (then 0.75, 1.0) | `python3 stop_test.py --ramp --cap 0.5 --joints 1,2,4 --amp 0.15`, type `RAMP 0.50 EMPTY` | as 3.3 with the step's `--cap` (and a `--max-hand-m` for the step: **see contradiction C5**) | RM | ran at 0.3 only |
| 3.6 | demo 1 runs at the step | first real picks at `ROPLAY_SPEED_SCALE=0.5`, then 1.0 (motion_timing.yaml `speed_scale`) | receipt `tube_max_mrad` < 50 (Ramp page "check" above), `clipped_ticks` 0, 0 violations | RF, RD | robot |
| 3.7 | after the day | one reviewed commit of the measured keys (RM "What fills which key"); near cap stays 0.3 | user's go | RM, MEM | - |

## 4. Vision (robot 1; nothing moves except 4.5's head turn)

| # | what | command | pass | from | DR |
|---|---|---|---|---|---|
| 4.1 | warm eyes worker on the Thor | started by the session's eyes check; by hand: `/data/roplay/eyes-venv/bin/python scripts/eyes_scene.py --serve /data/roplay/eyes/worker.sock --local` | a look's `stages` line (`[voice] eyes stages ... total=`) ~7 s less than one-shot; log `/data/roplay/eyes/eyes_worker.log` | RB H, V1, CP | ran (Mac worker on a saved look) |
| 4.2 | look timing on the Thor | voice session: Conversation timing row / Cameras -> Eyes | stage split present; the 25 s model load gone (V1 expects stages ~2-3 s) | V1, CP | robot |
| 4.3 | TensorRT engine on the Thor (option, default off) | build there (`scripts/sam3_trt.py`), then the bench (`scripts/eyes_bench.py`) with `ROPLAY_EYES_SEG=trt` | bench numbers as the 5090's; GPU memory next to Gemma + voice noted | V1 | robot |
| 4.4 | stereo pairs + intrinsics | `python scripts/play_rally_robot.py check` saves the head stereo lens (`stereo_calib.json`); **with every look: no command yet** (see "Items with no command yet") | baseline 5.5-6.5 cm; fx > 0 | V1 5, PP | robot |
| 4.5 | side look (head turns at 0.3) | `python3 capture_view.py <dir> look --sweep 0.6,-0.6` | turned-head camera pose sane; then the left-arm cube with `--side` | RF 4 | robot |
| 4.6 | ChArUco + hard items still scene | board from `scripts/capture/calib_rayban.py`; capture: no command yet (see "Items with no command yet") | rectified epipolar error < 0.5 px | V1 5 | robot |

## 5. Demo 1 picks (robot 1, right arm; fresh look before every try)

| # | what | command | pass | from | DR |
|---|---|---|---|---|---|
| 5.1 | eyes -> rehearse -> one real pick (cube, 0.5x) | `$E scripts/eyes_scene.py --grab "the white cube" --push`; `open out/eyes/<stamp>/marked.png`; Thor: `$B -m roplay.runtime.g2.pick_place /data/roplay/eyes/<stamp>/scene.yaml obj_N` then (go, START) `... --real` | rehearsal PASS; `[safety] ok True`, health OK before/after, home reached; grip = data | RB 2, RF 1 | ran (twin: same harness, TwinEyes) |
| 5.2 | the new mid-stream two-step finger open | the same pick next to the bin; read `real.safety.servo_gaps` / `ticks_near_watchdog` in `/data/roplay/a1/<time>.json`, the `open_on_the_way` entry | gaps over 15 ms = 0; fingers fully open before the grasp (stall check passes) | RA 1 | ran (twin) |
| 5.3 | lines in replayed | same log: `pre_replay` / `grasp_replay` entries | present when the rehearsal's lines were moves of their own; tube max < 50 mrad | RA 3 | ran (twin) |
| 5.3b | back-off along the rehearsed line (new 12-08) | whenever a pick backs off (stall wider than the pads, landed short): the a1 log's `back_off_replay` entry | `how` = replay (else planned again, as before 12-08); tube max of the run < 50 mrad | dress_rehearsal_1208 3 | ran (twin, forced) |
| 5.4 | lift probe (off by default) | `ROPLAY_LIFT_PROBE=on`, cube at 0.5x: `side50` (held) then the 12-05 `side25` | (a) fall < 0.5 mm on the held grip; (b) slip caught, cube put down within a few mm, receipt clean; (c) no `lift_probe skipped` | RF 7 | robot |
| 5.5 | bin: tub fit vs tape | tape the real tub; compare with the look's bin (rim, wall slope) | drops land inside | RF 2 | robot |
| 5.6 | voice, real arm, three in a row (the demo 1 bar) | Setup: Clean up, persona, Arm **REAL**, Start session, GO; "put the cube, the can and the sock roll in the bin" | 3 different items in the bin in a row, properly + fast; no false "in the bin"; every receipt OK; change of mind -> hold < 400 ms | RB 3, RB H, MEM | ran (twin bench, scripted decider) |
| 5.7 | left arm on the first look | a pick the right arm can't rehearse | the left arm runs it without "let me look again" | RA 2 | ran (twin) |
| 5.8 | PAUSE / RESUME mid-move | console PAUSE while the arm moves, RESUME | holds, then carries on (no tube stop) | RF 6 | robot |
| 5.9 | grips + gripper protocol | RB 5 (each kind x 3 positions) and RL (gauge blocks, force at stall, pull, twist, the 12-05 side25/side50 pair) via `python3 scripts/sim_calib_bench.py right ...` | every try logged; `$B -m roplay.motion.grip_log /data/roplay/a3/grips.jsonl` | RB 5, RL, RD | robot |
| 5.10 | contact watch numbers | free moves' `track_max_mrad` / `torque_max_nm`; one deliberate push on the forearm at 0.3 | effort sign/units vs `mj_rne` (< ~1 N m at rest); thresholds decided later (separate approval) | AL 5-6 | robot |
| 5.11 | burger box / soda cup, cube topa + full-can grips | as 5.1 per item | data, not a pass rate | RD | robot |
| 5.12 | torso lean (only if the user wants it; off for demo 1) | RB 6 (`--torso`, stop above 0.4 rad) | RB 6 | RB 6, RA 4 | robot |

## 6. Ping pong (robot 2 + the 5090 laptop's agent; nobody within 2.3 m)

| # | what | command | pass | from | DR |
|---|---|---|---|---|---|
| 6.1 | the walk (sensors, eye, paddle, glide + stops, R1 table / rubber / arm incl. braking) | `source roplay/runtime/g2/voice/env.sh && python scripts/robot_day_pingpong.py` (`--from` / `--only` to resume) | each step's summary.json PASS; `cap_check` <= 0.3 rad/s; stop <= 0.3 s; paddle >= 12 cm over the table, >= 10 cm from its body | PP | help only (owned by the laptop agent; its twin walk passed 9/10 on 12-06) |
| 6.2 | zone game (stage 2) | `python scripts/play_rally_robot.py zone --points 20` | calls agree >= 18/20, 0 faults | PP stage 2 | robot |
| 6.3 | robot 2's ramp 1.0 -> 1.5 -> 2.0 | `stop_test.py --ramp --cap <step>` as section 3, nobody within 6.8 / 9.6 m at 1.5 / 2.0 | as 3.3; plus braking >= ~10 rad/s^2 and lag < 100 mrad for 1.5 / 2.0 | RM, PINGPONG_REPORT_CAP | robot |

## 7. End of day
`for d in a1 a3 a4 b2 calib eyes ping_pong shelf; do rsync -a -e "ssh -i ~/.ssh/id_ed25519_personal" agi@10.42.1.101:/data/roplay/$d/ data/robot/thor_logs/$d/; done`;
console RESET, END SESSION, close the page last (latches STOP). (RB "End of day")

## Contradictions between the docs (decide before the day)

- **C1 Ramp steps.** RM: robot 1 0.3 -> 0.5 -> 0.75 -> 1.0, robot 2 then 1.5 -> 2.0; roadmap: "robot 1: 0.5 -> 0.75 ->
  1.0"; demo1_cap_sweep.md: "0.3 -> 0.4 -> 0.5, don't go past 0.75 without raising accel_rad_s2"; the console Ramp
  page showed 0.30 / 0.40 / 0.50. **12-08: the Ramp page now follows RM** (0.3 / 0.5 / 0.75 / 1.0; other caps the
  logs show are still added). The demo-1 value of steps above 0.5 depends on the accel limit (0.5 rad/s^2 binds).
- **C2 Rehearsal workers on the Thor.** RS 4 says the first check is "a rehearsal with `ROPLAY_REHEARSAL_PAR=1` (the
  default)"; since 70aa893 the default on the Thor is **off** and `=on` opts in. Use `=on` for item 2.7.
- **C3 toppra.** *Decided 12-08: user OK'd installing into both venvs on robot day (step 1.6).* RF installs it into the brain-venv only; the voice process (`/data/roplay/venv`) also runs the TOPP-RA
  timing for demo 1 (table_live). Both venvs (item 1.6); preflight now WARNs per venv.
- **C4 Where the eyes run.** RB A / F / K11 / step 4 still say "eyes on the Mac"; decision G2 on 12-04 moved them to
  the Thor (eyes-venv, SAM 3 on CUDA). Step 2.8's GPU gate should run with the eyes worker loaded.
- **C5 Hand-travel limit above 0.3.** RM step 3 says the limit at higher steps is "the step's predicted stop distance,
  printed as `measured_stops_row`", but `speed_ramp_check.py` prints the *measured* row and keeps `--max-hand-m 0.05`
  unless told otherwise. Decide the number per step before typing the phrase (twin FK lever 2.14 m/rad x the predicted
  stop angle is one option).
- **C6 Slow stops and the time check.** *Decided 12-08: stops travelling < 2 mrad are out of the time rule only (`TINY_STOP_RAD` in speed_ramp_check.py); travel, lag, hand and scaling rules unchanged.* The check predicts lag + v/decel (0.075 s + v/5); the real 12-02 stops all
  settled ~70 ms after being seen whatever the speed, so a stop landing near the swing's turn-around has ~10 ms of
  margin under 1.2 x 0.075 s. The twin's stop test (measured arm response) went over it once at 0.06 rad/s (109 vs
  86 ms x 1.2) and ABORTed. If a real slow stop trips it, read the travel too before aborting the ramp (the rule as
  written says abort).
- **C7 Stop-test joints.** RM uses joints 1,2,4 at amp 0.15; the only real stop test (12-02) used 4,7 at 0.10.
  Nothing to decide, but its numbers are not a baseline for 1,2,4.
- **C8 Ping pong Python.** RB 11 says the brain-venv (MuJoCo 4.0.1); PP stage commands and robot_day_pingpong.py use
  `source roplay/runtime/g2/voice/env.sh` (the voice venv, which has MuJoCo since 12-04). Either works if 1.8 passes.

## Items with no command yet

- Stereo pairs saved with every look (`capture_view.py` writes no `look_head_stereo_{left,right}.jpg`), the ChArUco
  capture, the hard-items still scene, the exposure settings (V1 5): written as a list, not built.
- Person-watch latency on the Thor (`speed_caps.watch_latency_s`; RM table): "Ray-Ban/video or a timestamped tap".
- Hand / elbow travel per stop (RM 2): by hand from the 240 fps video into the JSON.
- The drop check on real frames (RD): automatic in a voice session (`a4/drops/*.npz`), no separate command; read
  it on the Ramp page "Drop-check frames".
- Contact-watch push test (AL 5): manual.
- The demo-1 "step back" watch for a CLEAR cap (RM end): doesn't exist; until it does, demo 1 stays at NEAR (0.3).
