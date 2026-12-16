# Ping pong, robot session 12-14 (morning): setup -> sensors -> stance -> shadow -> returns -> rally

One page, in order. Commands run **on the Thor**, from the repo, after `source roplay/runtime/g2/voice/env.sh`.
Every run writes `$ROPLAY_DATA/ping_pong/<time>_<stage>/summary.json` (every pass line) and exits 0 only if all pass.
Motion needs the console page open (the dead-man) and START; PAUSE / STOP / the e-stop work as everywhere; a typed
`stop` + Enter is the stop word. **Nothing here has run on the robot.** The twin rehearsed every step on this code
path (12-14, `pp_robot_REPORT.md`, `pp_returns_REPORT.md` and `docs/ping_pong_mvp_plan.md`).

## Session start (12-16): deploy -> preflight -> console -> START

From the Mac, in `/Users/bentomac/roplay` on the branch being deployed (12-16: `pp6-integration`, see the morning runbook). About 3 min.

| # | what | command (Mac) | pass |
|---|---|---|---|
| B1 | deploy | `GIT_SSH_COMMAND="ssh -i ~/.ssh/id_ed25519_personal" git push agi@10.42.1.101:/data/roplay/roplay.git g2-runtime` then `ssh -i ~/.ssh/id_ed25519_personal agi@10.42.1.101 'git -C ~/roplay_git pull --ff-only'` | the pull fast-forwards (12-15 the Thor ran 76da613, older than the Mac) |
| B2 | ping pong mode (voice + Edge-LLM off: cores 11-13 for play; the script comes with the pp6-compute merge) | `ssh ... 'bash ~/roplay_git/roplay/runtime/g2/pingpong_mode.sh on'` | it prints what it stopped |
| B3 | preflight | `.venv/bin/python scripts/preflight.py --pingpong` | `0 FAIL`; read every WARN (each line says what to do) |
| B4 | console | `scripts/console.sh up` (restarts it through its boot service on the code just pulled, opens the tunnel, the heartbeat helper and Chrome) | the page is up; the heartbeat chip green |
| B5 | START | on the page: RESET (arms to the start pose), then START | the gate reads START: ready |

Vendor tweaks we own (gripper force 0.85, cores, dds_record) are in `configs/thor/vendor_overrides.yaml`; see them with
`.venv/bin/python scripts/thor_vendor_config.py show` (the preflight runs the same check).

## After a Thor reboot

- Wait for ssh (~2 min). The console comes back by itself (the boot service `roplay-console`, once installed: row O4
  below), with the motion gate at START. Edge-LLM comes back by itself too (~10 min to load).
- What a reboot undoes: a widened core set (unless `persist: true`), a stopped `dds_record`, ping pong mode (its state
  file stays: the preflight says so; run `pingpong_mode.sh off`, then `on`). What a reboot puts in force: a gripper force
  written since the last boot.
- Then the session start above from B2: `thor_vendor_config.py show`, `apply --only <the runtime ones you want>`, B3-B5.

## Before anything: numba on the Thor (12-14)

The planner's ball flight is compiled with numba; without it the code silently falls back to numpy and plans run ~3x
slower (Mac, one process: p50 / p90 192 / 240 ms without, 55 / 95 ms with; with the 3-process pool and numba
17 / 34 ms). Check on the Thor: `python -c "import numba"`; if it fails, `pip install numba` in the robot's venv.
shadow / returns / rally now refuse to start without it (pass line `planner_compiled`).

## Decided 12-14 (user): the link-point limit 1.0 -> 1.5 m/s, now in the profile

`configs/robots/agibot_g2_omnipicker.yaml`, `speed_caps.operator_link_speed_m_s: 1.0` -> **`1.5`** (applied 12-14). At 1.5 rad/s the
robot plays operator-only, and RealG2 caps every link point at this speed. The twin's strokes peak at 1.6-2.0 m/s on
the robot's own measure, so at 1.0 most strokes are slowed and returns halve. Twin, 10 seeds x 30, cap 1.5, paired vs
the base (gentle 57.3 % / DeepMind-style 46.0 %):

| link limit | plan budget | gentle | DM | rallies of 3+ (gentle) |
|---|---|---|---|---|
| 1.0 (today) | 0 (planning instant) | 23.7 % (-33.7) | 25.3 % (-20.7) | 2.6 % |
| 1.0 (today) | 45 ms (this morning's planner, desktop speed) | 19.3 % (-38.0) | 17.3 % (-28.7) | 0.4 % |
| **1.5** | 0 (planning instant) | 56.0 % (-1.3, noise) | 48.3 % (+2.3) | 13.8 % |
| **1.5** | **45 ms (this morning's planner, desktop speed)** | **50.7 % (-6.7)** | **37.7 % (-8.3)** | 10.8 % |
| 1.5 | 90 ms (if the Thor plans 2x slower: ASSUMED) | 36.0 % (-21.3) | 27.7 % (-18.3) | 3.0 % |

Robot code path dry run (twin, real planning time charged, 3 planner processes, budget 50 ms, link 1.5): **returns
4/10 (R4 passes), best rally 2 hits**, 0 faults, stop word -> arm holding in 0.08 s. At link 1.0: returns 2/10.
The user chose 1.5 on 12-14; the profile carries it.

## Your second decision: the strokes' acceleration 17.4 -> 22 rad/s^2 (recommended), `--acc 22` on R3-R5

The strokes plan at the vendor arm model's 17.4 rad/s^2. The vendor's own gestures already run this arm at 21-25
rad/s^2 (profile `gesture_envelope.used`: bow_v1, 11 arm joints at 21.1-22.6). Twin, paired per seed:
- the full scorecard (8 cells, planning free): **+4.7 points (SE 0.7), every cell up**; gentle 1.5 **60.7 %** (the MVP
  bar is 60 %), rallies of 3+ 20.9 %;
- robot settings (link 1.5, 45 ms budget): +2.8 (SE 1.9; gentle +4.0, SE 1.5): gentle 54.7 %, DM 39.3 %;
- the robot code path dry run (real planning time, link 1.5, budget 50 ms): **returns 5/10, best rally 3 hits**
  (at 17.4: 4/10, 2). Shorter stops too (the smooth stop brakes at the plan's acceleration).
The command refuses more than 22 (`robot_play.MAX_PLAY_ACC_RAD_S2`). The default stays 17.4 until you choose.

**Not in this session: the learned stroke residual** (`--residual`, 12-14 learn step, default off). In the twin with
planning free it returns +6.7 points, but at robot settings (link 1.5, 45 ms) it gains nothing (-0.8, SE 2.0), and
its extra planning (+27-41 ms p90 per plan) costs -8.5 (`pp_learn_REPORT.md`). Leave it off.

## What changed overnight (12-14, step `returns`)

- **The planner runs beside the control loop** (`roplay/rally/plan_async.py`, a worker thread): the 100 Hz loop keeps
  streaming hold / glide / swing; a plan asked at time t is applied at t + the plan budget (`--plan-budget`, default
  60 ms; use 50 ms with the pool) if it was done by then, else dropped and asked again on the next frame. Real-time
  probe on the desktop: 2000 ticks, 521 plans beside them, tick gap max 11.7 ms, 0 over the HAL's 15 ms watchdog.
- **Planning is 5x faster**, with the same plans: one process p50 / p90 144 / 260 ms -> 34 / 57 ms; with 3 planner
  processes (`--plan-procs 3`, the default) 23 / 42 ms (48 of 48 recorded plans identical; twin scorecard identical).
- **The plan budget costs returns** (the ball comes nearer while the plan is made). Twin, gentle 1.5, no link limit,
  paired vs the base 57.3 %: 15 ms 60.3 %, 30 ms 54.3 %, 45 ms 50.3 %, 65 ms 43.0 %, 100 ms 31.7 %, 130 ms 21.7 %. So
  **R3 measures the Thor's plan time first, and the budget follows it.**

## Read first: what can happen this morning

- R3 shadow now judges `plan_ms_p90` (every plan / re-plan / re-aim, in the planner) against the budget in force. On
  the desktop it passes at 50 ms (p90 33-42 ms). **The Thor's number is unknown** (the repo's only hint: per-tick IK
  0.5 ms on the Mac vs 1 ms on the Thor, so maybe ~2x slower). If R3 fails only on `plan_ms_p90`: read its `p90`, round
  up to the next 10 ms, re-run R3 once with `--plan-budget <that>/1000`, and read the expected returns off the budget
  rows above (90 ms: about 36 % gentle; R4's bar of 3/10 is then still likely, R5's 3-hit rally unlikely).
- **Keep the Thor otherwise idle during R3-R5.** A loaded CPU slows planning and plans get dropped: a twin dry run
  with the desktop busy went from 5/10 returns to 2/10 (plan p90 49 -> 80 ms).
- Without `--acc 22` (your call), drop `--acc 22` from the commands below.
- If the planner processes don't start on the Thor, the run prints `planner pool off: ...` and plans in one thread
  (same plans, ~1.4x slower): use `--plan-budget` from its R3 p90 the same way.
- Speed: 1.5 rad/s is inside the 12-08 stop tests (1.0 / 1.5 / 2.0 rad/s stopped in 0.118 / 0.149 / 0.168 s). The code
  refuses any cap above a passing stop in `speed_caps.measured_stops`, and above 0.3 without `ROPLAY_OPERATOR_ONLY=1`.

## The steps (about 1 hour 20 min of robot time)

| # | step | command | pass line | if it fails | time |
|---|---|---|---|---|---|
| 0 | physical | paddle in the TPU sleeve, **grip B** (fingers on the handle's flat faces), **pushed into the hand to its stop** (hand it over with `take`, see "Take the paddle" below, or by hand. 12-15: blade centre 11.1 cm past the TCP at the stop, 11.6 cm once shaken into place: the profile's `paddle_out_m`; gripper force 0.85 in the vendor HAL config. Known: pushed side to side by hand it can slip: re-check the blade with the head camera between swing sets); close with `gripper.py right close-log --to -0.07` (holds at the drive's full effort ~22; a target just past contact relaxes to ~7 and the paddle wiggles); robot at the table's end, ~0.76 m behind the end line, ~0.30 m left of centre; e-stop in the operator's hand; console page open | the profile's `rally:` block is grip B (`paddle_mount_deg: [0, 90]`, `paddle_grip: sleeve`) | fix the mount before anything moves | 10 min |
| 1 | check (if no stereo calibration yet) | `python scripts/play_rally_robot.py check` | ALL PASS (stereo lens read, baseline 5.5-6.5 cm, depth, LiDARs, head joints) | see `docs/research/ping_pong_robot_day.md` 0a | 2 min |
| 2 | setup (head moves only) | `python scripts/play_rally_robot.py setup`, roll it as it says, repeat | "good spot": placement within 5 cm / 3 deg, table 0.73-0.79 m, reach 3 zones, round <= 15 s | > 4 rounds: tape-measure the spot by hand; a table error > 3 cm against a tape: stop | 5-10 min |
| 3 | R0 sensors, short (no motion) | `python scripts/play_rally_robot.py sensors --secs-clear 20 --secs-walk 15` | ALL PASS: 25+ pairs/s, tracker p90 <= 25 ms, 85 % found in flight, no false person, person seen < 1.1 m, watch p90 <= 100 ms | stereo / tracker numbers: stop (the play stages need them); person watch: re-run once, then stop | 5 min |
| 4 | vendor contact detection on | `python -m roplay.runtime.g2.vendor_safety on` then `... show` | reads back on, MEDIUM, checkout 10 | won't turn on: R3-R5 refuse (`--contact-check watch` is your call only) | 1 min |
| 5 | stance (torso crouch, left arm, head pitch at 0.3 rad/s) | `python scripts/play_rally_robot.py stance --session latest` | table where the setup found it; paddle >= 14 cm from the table along the whole move; every joint within 0.01 rad | `session_held` fails: re-run setup; a stop / refusal: RESET, look at the receipt, don't retry blind | 3 min |
| 6 | R3 shadow swings at 1.5, sleeve on, detection on | `ROPLAY_OPERATOR_ONLY=1 python scripts/play_rally_robot.py shadow --plan-budget 0.05 --acc 22` (the arm swings at a ball that exists only in software; the last one: type `stop` mid-swing) | 0 faults, **0 vendor trips**, stop word -> arm holding <= 0.4 s, **`plan_ms_p90` <= the budget**, receipt clean (0 watchdog-risk ticks), paddle >= 12 cm over / 10 cm from the table; swung >= 3 of 10 (twin 3-5: most software feeds fall outside the reach window) | `plan_ms_p90` only: re-run once with `--plan-budget` = its p90 rounded up (read the returns you can expect above). A vendor trip: `vendor_safety show`, `clear`, RESET; note `peak_disturbance_nm` (MEDIUM: 4.2 N m J1-2, 1.7 J3-7, >= 3 joints). The summary keeps `plan_jobs` (the Thor's plan times) | 5 min + the first swing-library build (twin 4 min; Thor not measured) + the planner processes' start (desktop 1 s) |
| 7 | R4 returns from gentle feeds | `ROPLAY_OPERATOR_ONLY=1 python scripts/play_rally_robot.py returns --plan-budget <R3's> --acc 22` (feed one gentle ball per prompt, answer y / n / x) | >= 3 of 10 fair feeds land on your half, 0 faults | only after R3 passes. 0-2: keep the run (P5 data), check the link limit decision and the budget | 10 min |
| 8 | R5 rally | `ROPLAY_OPERATOR_ONLY=1 python scripts/play_rally_robot.py rally --plan-budget <R3's> --acc 22` (feed, then keep hitting its returns back gently, to its forehand) | one rally with >= 3 robot hits on your half, 0 faults | only after R4 passes | 10 min |
| 9 | after | `python -m roplay.runtime.g2.vendor_safety off`; copy the run dirs to the Mac; `python scripts/play_rally_robot.py points RUN_DIR` for each shadow / returns / rally run | `points_analysis.json` per run | -- | 5 min |

People: the operator stays at the e-stop and the console, out of the arm's reach (the rally gate holds the arm while any
tracked point is within 1.1 m of its shoulder). The feeder stays behind the far end line. Operator-only mode means
only the operator may come near.

## Take the paddle (12-15): hold it out, the robot grips and checks it (replaces step 0's manual mount + the tape)

`python scripts/play_rally_robot.py take` (`--session latest` after a setup). The rally arm (the profile's `rally: arm:`,
right today) glides at 0.3 rad/s to a handover pose at chest height, out on its side. It moves only while nobody is
within 1.1 m (the rally's person watch holds it). It opens to the sleeve plus 15 mm. You push the sleeve **into the
hand to its stop**, fingers on its flat panels (grip B).

**It closes only when you press Enter or type `ok`.** `stop`, `n` or console STOP / PAUSE: nothing closes, nothing
opens, nothing moves. The fingers walk in 1 mm at a time to just outside the sleeve, then close to -0.07 rad (as step 0:
the drive's full effort).

Then two checks, said in plain words:
- **Grip feel.** The fingers must stop short of -0.07 (something is in the hand) and squeeze at effort >= 17.9 (a firm
  hold reads ~22.4; 12-15 the weak close read ~7 and wiggled). The settled angle on a seated sleeve with this close
  isn't measured yet: T1 logs it (`angle_rad` in `summary.json`). From then on pass `--held-angle <it>` and the gate also
  checks the angle within 0.010 rad.
- **Wrist camera.** The blade's red face against the model: the twist about the handle <= 20 deg (grip A is 90) and
  the tilt <= 8 deg (the edge-on view reads tilt at about half its size: this catches ~20 deg or more). Each frame and its overlay are saved in the run dir as `try1_wrist.jpg` / `try1_overlay.jpg`. The
  12-15 frame of the held paddle reads twist 3, tilt 5 deg, 2 mm along the handle (the head-depth fit said face 3 deg, 11.1 cm).

On a wrong grip it says what is wrong and asks to open (it opens only on your confirm). You get 3 tries. Once both
checks pass, step back past 1.1 m. The arm then wiggles the wrist (+-0.1 rad, twice), checks the twist and tilt haven't
moved more than 3 deg, and glides back to where it started. `take --release` glides to the offer and opens on your
confirm.

| # | step | command | pass line | if it fails | time |
|---|---|---|---|---|---|
| T1 | first take | `python scripts/play_rally_robot.py take --session latest`; hand it over in **grip B**, pushed in to its stop | ALL PASS: offer solved and gated; grip feel stopped short of -0.07 with effort >= 17.9; camera "square in my hand" (twist <= 20, tilt <= 8 deg); hold check (twist / tilt moved <= 3 deg); robot time <= 30 s (twin 21-26 s). **Write down `angle_rad`** from `summary.json` | look at `try1_overlay.jpg`: green = what it took for the blade, yellow = the model, blue = the fit. **No green on the blade** (the red face turned away, odd light): re-run with `--blade-hsv` set from the frame, or turn the paddle so its red face is toward the camera. **Tilt over 8 deg on a grip you trust** (the 12-15 frame read 4.7): note it; the bar needs the robot's own spread. **Weak effort**: open, push in to the stop, retry. Any doubt: the manual mount below | 2 min |
| T1b | the angle reference | `take --held-angle <T1's angle_rad>` (twice more) | ALL PASS, angle within 0.010 rad each time | spread > 0.010: send the three `angle_rad` values (the tolerance gets refitted) | 4 min |
| T2 | wrong grips (once, to hear it say them) | `take --held-angle <...>`: (a) grip A (turned 90 deg); (b) pushed in 2 cm short of the stop; (c) the bare handle, no sleeve; (d) closed on nothing (say ok with nothing in the hand) | (a) "turned 90 degrees ... grip A"; (b) "stopped N mm wider ... push it in to its stop"; (c) "closed N mm further ... is the sleeve on"; (d) "closed on nothing"; each asks to open and opens on Enter | a wrong grip it calls right: stop, note which, use the manual mount | 5 min |
| T3 | hand back | `python scripts/play_rally_robot.py take --release` | glides to the offer, opens only after your Enter | -- | 1 min |

The wrist camera can't check how far along the handle the paddle sits. It looks along the handle at the blade edge-on;
in the twin, 1-2 cm out read as 6-9 mm. The sleeve's stop sets that position (12-15: 11.1 cm, now `paddle_out_m`). The
grip feel catches 2 cm short of the stop once `--held-angle` is set (the sleeve's wedge), 1 cm only just. The head
camera's blade-plane fit (12-15, scratch `blade_check.py`) measured the 11.1 cm. It isn't in `take` yet: see the report.

**Fallback: the manual mount (as before).** Push the sleeve between the fingers to its stop in grip B, run
`python roplay/runtime/g2/gripper.py right close-log --to -0.07`, then `python scripts/play_rally_robot.py paddle`
(stage 1a): the tape must agree within 1 cm.

## What every point records (P5)

`<run>/points/pNNN.npz`: every control tick's command and measured arm joints, the ball track (stamp, table-frame
position, confidence) and every camera frame time. `pNNN.json`: the receipt, your verdict, the planner's decisions,
the table. `points` fits the arm's command -> joint lag per joint and the ball pipeline's rate and gaps against the
twin's assumptions (lag 76-100 ms, 30 Hz, 50 ms). A full twin replay of a real point is the next step.

## Optional later block: speed above 2.0 (R2 ramp)

The twin doesn't ask for it: today's base returns **less** above 1.5 (gentle 57.3 / 53.3 / 49.7 / 49.0 % at 1.5 / 2.0 /
3.0 / 3.6 rad/s). If a later planner changes that: `python3 roplay/runtime/g2/stop_test.py --ramp --cap 2.5 --joints
1,2,4` (type `RAMP 2.50 EMPTY`; the ramp already reaches the vendor's 4.7 rad/s), with you present, every stop <= 0.4 s.
The evidence goes into `speed_caps.measured_stops` as `[cap, metres, seconds]`; lifting a play cap above 2.0 also needs
`HARD_CEILING_RAD_S` (roplay/embodiment/profile.py), `g2math.HARD_CEILING` and the transit class speed raised in the
same change. `robot_play.speed_refusal` reads the evidence; nothing else in the play path changes.

## 12-16 fixes

All merged on `pp6-integration` (one branch, overnight 12-16). Order on the robot: the morning runbook
(`morning_runbook_1216.md` in the integration scratchpad) strings these rows together. Since the merge, the watch's
empty-scene capture runs **inside the watch process** (row W1's printed line and `scene_mask` pass line are unchanged)
and the ball tracker decodes both JPEGs at once by default (one decode path).

### Watch W (pp6-watch): empty-scene mask, per-source timing, one pass per frame

What changed (measured on the 12-15 recordings replayed on the Mac, `scripts/watch_replay.py`):
- **Empty-scene step** at the start of every stage that builds the watch (sensors, glide, zone, shadow, returns,
  rally): a 5 s capture with nobody near learns the still clutter near the arm (12-15: the table's end frame past its
  fitted footprint, and a ~1.5 cm cable on the robot's right side by its leg: the Ethernet tether / a charger cable,
  not a self-filter gap) and ignores those 4 cm cells. Pass line `scene_mask`. It refuses if something moves during the
  capture, if a person-sized still thing is within 1.5 m of the arm, or if the mask would hide > 2 % of the 1.1 m stop
  sphere (12-15: 0.29 %). A refused mask stops a motion stage before anything moves.
- **Each frame once:** the GDK getters hand back the same frame until the next one lands and the stamp jittered by
  microseconds, so every LiDAR scan was processed ~5 times and every head depth frame ~1.8 times (part of the 86 %
  watch-only CPU). Stamps are held stable now and repeats are skipped.
- **Timing per source** instead of the flat 0.5 s: a source is silent (= stop) when older than its own measured
  latency + frame period + processing budget: head depth 0.16 s, LiDAR 0.35 s. Every point is pulled toward the
  shoulder by 1.6 m/s x its age, so a 0.3 s old LiDAR point counts ~0.5 m nearer than seen. The old 0.2 s rally rule
  can't be met by the LiDAR at all (its newest scan is 0.10-0.23 s old before the watch does anything): head depth is
  the near source in front, the LiDARs the backup beside / behind, each paying for its own age.
- New lines: `watch_age` (each source's p99 age when processed vs its keep_s) and `self_filter_registration` (the arm's
  possible offset from its model in a frame at the stage's cap, vs the 3 cm pad) in sensors and the play stages.

| # | step | command | pass | on failure | time |
|---|---|---|---|---|---|
| W0 | before R0: unplug the Ethernet tether / charger cable from the robot's right side if you can | -- | nothing hanging off the robot's right side (the mask copes with a still cable; a swinging one refuses the capture) | leave it plugged in, keep it still and away from the right arm's side | 1 min |
| W1 | every stage's start (sensors, shadow, returns, rally): **the empty-scene capture** | printed `empty-scene capture (5 s): everyone at least 2 m from the robot...` | `scene_mask` PASS: `masked {...} cells (< 2 % of the stop sphere); unexplained {all 0.0}` | `something moved`: everyone back > 2 m, nothing swinging (the cable), run the stage again. `person-sized still thing`: move the bag / chair / person it names (base frame coordinates). `> 2 % of the stop sphere`: send the summary (the scene has more clutter than a table: decide with us) | 5 s + ~1 s learning |
| W2 | R0 sensors, the `clear` phase (nobody within 2 m) | `python scripts/play_rally_robot.py sensors --secs-clear 20 --secs-walk 15` | `false_person_frac` <= 0.02 (12-15: 1.0; replay of the same scene with the mask: 0.0) | > 0.02: send the run dir; record `watch_rec.py empty 30` and `watch_rec.py walk 40` for the replay (`scripts/watch_replay.py RUN --learn-s 5`) | in R0 |
| W3 | R0 sensors, the `approach` phase | as W2: walk to the right side ~0.8 m, then the table's near right corner by the paddle | `person_seen` < 1.1 m (12-15 replays: right side 0.75 m, by the paddle 0.22-0.50 m, left 0.82 m, behind 0.75 m) | not seen: STOP, nothing moves until it is (send the run dir) | in R0 |
| W4 | R0 sensors: timing | as W2 | `watch_age` PASS: head depth p99 <= 0.16 s, LiDARs p99 <= 0.35 s; `watch_ms_p90` <= 100 | `watch_age` fails: the watch can't keep up (send `watch_ms_p90`, `top` of cores 11-13); it fails safe (stops), but the stages will stop all the time: the watch already runs in its own process (pp6-compute, merged): C2 budget, C5 cores | in R0 |
| W5 | the play stages: `self_filter_registration` line | shadow / returns / rally summaries | arm offset <= 0.03 m (the joint record's spacing at the cap) | > 0.03 m: the moving arm may read as a person in the LiDARs (false stops, never a missed person): note how often `person_in_reach` aborted with nobody near | -- |

### Compute C (pp6-compute): the play stages on our 3 Thor cores
What changed (robot runs untested; Mac numbers in `pp6_compute_REPORT.md`):
- On the robot the ball tracker and the person watch run in **their own processes** (`roplay/rally/sense_procs.py`), each
  with its own GDK. Only small records cross a pipe (the watch: each source's stamp + its 16 nearest person points;
  the tracker: one observation per pair). The watch **fails closed**: a dead watch process reads as a point at the
  shoulder at once, a silent one after keep_s, and old sensor stamps still read as a stop (PersonWatch's own rule).
  `ROPLAY_SENSE_PROCS=0` puts back the 12-15 threads.
- The stereo pair's two JPEGs decode at once (2 threads): tracker latency about halves at the same CPU.
- `play_rally_robot.py budget`: everything at once, no motion: per-process CPU, cores 11-13, the vendor's processes
  there, and tracker / watch / plan / control-loop timings against named bars (`roplay/rally/budget.py` BARS).
- `roplay/runtime/g2/pingpong_mode.sh on | off | status`: stops the voice loop, the local LLM / TTS sidecar and the
  Edge-LLM unit for play, logs a CPU snapshot before / after (what it freed), and brings them back.
- The cores themselves (vendor side, sudo): `docs/research/pp6_thor_cores.md`.

| # | step | command | pass line | if it fails | time |
|---|---|---|---|---|---|
| C1 | baseline snapshot (no motion) | `cd ~/roplay_git && /data/roplay/venv/bin/python -m roplay.rally.cpu_budget --secs 10 --cores 11-13` | prints every process on 11-13 with its CPU; note the vendor total (12-15: ~90 %) | no output: not Linux / wrong venv | 1 min |
| C2 | budget, as things run today | `python scripts/play_rally_robot.py budget --session latest --plan-procs 1,2,3 --secs 30` (first run: the plan jobs come from a twin dry run, ~2-10 min incl. the swing library) | per window: tracker p90 <= 25 ms, >= 25 pairs/s, watch p90 <= 100 ms, watch stale <= 1 % of ticks, watch handoff p90 <= 12 ms, plan p90 <= 50 ms, 0 control ticks over 15 ms, cores 11-13 mean busy <= 90 %. It prints the best pool size by plan p90 | sensor processes don't start: `ROPLAY_SENSE_PROCS=0` for the session and send the error line; tracker p90 over: C4 then C5; plan p90 over: use the printed best `--plan-procs` and `--plan-budget` = its p90 rounded up on R3-R5; control ticks over 15 ms: run once more with `ROPLAY_SENSE_NICE=0` (sensor processes at nice 3 by default: unproven on the Mac) and keep the better | 5 min + the dry run |
| C3 | ping pong mode on | `bash roplay/runtime/g2/pingpong_mode.sh on` (`--keep-llm` keeps Edge-LLM: it takes ~10 min to load again) | prints running before / after and two snapshots: the difference is what it freed (log `/data/roplay/pingpong_mode.log`) | a service won't stop: `status`, stop it by hand, note which | 1 min |
| C4 | budget again, ping pong mode on | the C2 command | the C2 bars; compare `others` and `ours` with C2 | still over: C5 (the cores) | 5 min |
| C5 | (user, sudo) widen the cores | read-only checks then the commands in `docs/research/pp6_thor_cores.md` (two of cores 1, 3-8; never 0, 2, 9, 10) | `systemctl show user.slice -p EffectiveCPUs` lists the new cores; C2 passes | perfguard puts 11-13 back: the persistent drop-in / quota file in that doc | 10 min |
| C6 | sensors with the processes | step 3 (`sensors --secs-clear 20 --secs-walk 15`) | as step 3; `sense_errors` empty | as step 3; a process error: `ROPLAY_SENSE_PROCS=0` and send the summary | 5 min |
| C7 | after play | `bash roplay/runtime/g2/pingpong_mode.sh off` | Edge-LLM starting (if it was running); voice: the console's Start session | -- | 1 min |

### Sensing S (pp6-sensing): ball tracker, table fit, setup spot

What changed, from replaying the 12-15 / 12-16 recordings (`data/robot/pp_1215/*_sensors`) on the Mac
(`scripts/ball_replay_eval.py`):
- **The tracker followed the paddle, not the ball.** The red paddle passed the old colour rule, so the tracker locked
  onto it for 83-88 % of every run. After the colour fix it locked onto a wooden counter edge and a sign beside the
  table instead. Now: a colour rule measured on the real ball (hue ~28-38 deg; the paddle is ~0 deg, skin is ~22 deg at
  low saturation). Still ball-coloured scenery is learned during the run and skipped. A track that stops moving is
  dropped. A new track may only start over the table or behind the server's end. The tracked ball's own window uses a
  looser rule. Main serve run (`20261216_154420`): tracked flights that cross to the robot's half went 1 -> 38;
  coverage inside those flights is 0.84.
- **Tracker time is mostly JPEG decoding.** Each 1920x1536 frame is ~470 KB, ~8 ms per view on this Mac at any scale.
  Both views now decode in parallel threads. Same frames, same load: p50/p90 is 0.6x the 12-15 tracker.
- **Table fit:** each look is now fitted on its own and the fits are fused. Fitting the median depth image repeated 3x
  worse on real looks. 9 looks repeat within 0.65 cm / 0.60 deg (empty-room recording).
  `table_repeat` now compares the odd looks' fused fit with the even looks' fused fit.
- **Setup:** the spot is now chosen *with* the view as a constraint, in the play posture. It is the nearest spot to
  the scorecard's spot where one head pose sees every play point and the arm reaches 3 zones. Before, the view was
  checked afterwards, at whatever torso pose setup ran in. The placement comes from fused per-frame fits.

| # | step | command | pass | on failure | time |
|---|---|---|---|---|---|
| S1 | copy the lens to the Mac | after `check`: copy `<check run>/stereo_calib.json` back with the run dirs | file present | the Mac replays use an assumed lens (fx 1014, no distortion): metres are approximate | 1 min |
| S2 | setup (head only) | `python scripts/play_rally_robot.py setup` | `view` passes: every play point, including `contact_1`; summary `spot`: cost <= 0.05 m and the reason given; `placement` within 5 cm / 3 deg over 2 rounds without contradicting itself (the roll advice doesn't flip between rounds) | `spot.sees_all_play` false: note `spot.view` (which point, how many px outside) and stop the play stages: the head can't cover the play from any spot near the scorecard's | 5-10 min |
| S3 | sensors, a serving block | `python scripts/play_rally_robot.py sensors --secs-clear 180 --secs-walk 15`: serve from the far end, one bounce each side, in bursts of 6-7 balls (see "serve recording" below) | `table_repeat` (fused halves) <= 2 cm / 1.0 deg with >= 2/3 of looks fitting; `found_in_flight` >= 0.85 with >= 3 flights; `track_ms_p90` <= 25 | `track_ms_p90` only: note it and the core load (`top -H` on cores 11-13). The tracker is decode-bound (two ~470 KB JPEGs): the fix is hardware JPEG decode (NVJPG) or a smaller stream, not tuning | 5 min |
| S4 | replay on the Mac (no robot) | `PYTHONPATH=. .venv/bin/python scripts/ball_replay_eval.py <run> --calib <check>/stereo_calib.json --legacy --montage out/pp_replay` | `serves_followed` close to the serves you counted; `false_sightings` <= 3 % of sightings; montages: the magenta rings sit on the ball | rings on scenery: send the montage to the vision owner (the scenery map / acquire box didn't catch it) | 10 min |

Serve recording, for the next tuning pass: 5 minutes at least (~60 serves), in bursts of 6-7 with the pause to collect
the balls. Mix: 2/3 good serves (one bounce each side) spread over the robot's whole half (forehand, middle, backhand,
short and deep), 1/3 failed ones (into the net, off the table) as negatives. Then 30 s of nobody serving with balls
lying on the table and floor (for still-ball false tracks). Keep the robot still the whole time.

### Ops O (pp6-ops): a session that comes up right every time

Nothing here has run on the robot. `TH='ssh -i ~/.ssh/id_ed25519_personal agi@10.42.1.101'`. Sudo only as
`security find-generic-password -a agi -s roplay-thor-sudo -w | $TH 'sudo -S -p "" <cmd>'` (the scripts do exactly
this; the password is never printed or written down). Do O1-O4 once, before B3 of the session start.

| # | step | command (Mac) | pass | if it fails | time |
|---|---|---|---|---|---|
| O1 | the vendor tweaks, read-only | `.venv/bin/python scripts/thor_vendor_config.py show` | `gripper_force` PASS: all four `uniform_{left,right}_config.yaml` at `default_force: true`, `[0.85]`, written before the last boot; `cpus` PASS at the vendor 11-13; `dds_record` PASS running (not applied) | `gripper_force` WARN "in force only after a reboot": do O5; FAIL "mixed": `apply --only gripper_force` (backs each file up into `/data/roplay/vendor_overrides/`, reads it back), then O5 | 1 min |
| O2 | which cores to add (read-only) | `.venv/bin/python scripts/thor_vendor_config.py show --cores` | prints per-core busy % and vendor real-time threads; suggests the two quietest eligible cores (never 0, 2, 9, 10) | -- | 1 min |
| O3 | widen our cores (**your call**, this boot only) | put O2's pick in `configs/thor/vendor_overrides.yaml` `cpus.want`, then `scripts/thor_vendor_config.py apply --only cpus --dry-run`, then without `--dry-run`; a minute later `show` again | read-back `user.slice EffectiveCPUs` = the new list, still there after a minute | back at 11-13 after a minute (perfguard re-applies): `persist: true` and apply again; anything odd: `undo --only cpus` (puts 11-13 back) | 3 min |
| O3b | stop `dds_record` for this boot (**your call**) | `scripts/thor_vendor_config.py apply --only dds_record --dry-run` (names its unit), then without | `dds_record: not running`; undo `undo --only dds_record` | refuses "not one systemd service" / "also runs ...": leave it (stopping the unit would stop more than the recorder) | 1 min |
| O4 | console boot service | `scripts/console.sh install` (copies `roplay-console.service`, enables it, restarts the console through it, runs the service test), then `scripts/console.sh up` | `== 0 FAIL`: unit installed = the repo's, enabled, linger on, main pid = the console, answers on :8790, gate closed; the page works as before | anything: `scripts/console.sh uninstall` (back to hand starts, as 12-15) and send the console.log tail | 2 min |
| O4b | the service under load: the page's robot data and Start session | with the console under the service: open the page, wait for joints / battery; Start session (then End) | the robot feed runs and Start session reaches Ready, as with a hand start (the service runs without the ssh session's environment; every GDK / ROS child sources `env.sh` itself) | `uninstall`, send `/data/roplay/console.log` and `journalctl --user -u roplay-console -n 50` | 3 min |
| O4c | crash test (nothing running, gate START or STOP) | `scripts/console.sh service-test --crash` | the console comes back as a new pid within 20 s (RestartSec 5 s + ~1 s start); the page reconnects | no: `journalctl --user -u roplay-console`; a page that was driving latches STOP (the dead-man, as it should): RESET | 1 min |
| O5 | reboot test (**your OK**; also puts a newly written gripper force in force) | `security find-generic-password -a agi -s roplay-thor-sudo -w \| $TH 'sudo -S -p "" reboot'`; when ssh answers: `scripts/console.sh status` | without anyone starting it: the console up under `roplay-console`, gate START; Edge-LLM loading; then the session start's B2-B5 | console down: `$TH 'systemctl --user status roplay-console; tail -20 /data/roplay/console.log'`, start it by hand (`scripts/console.sh up`) and carry on | 5 min + Edge-LLM ~10 min |
| O6 | preflight | `.venv/bin/python scripts/preflight.py --pingpong` | `0 FAIL` in ~15 s (two ssh reads + one GDK read; `--no-gdk` skips the GDK) | each FAIL line names its fix | 1 min |


### Nudge N (pp6-nudge): setup drives the last few cm into its spot itself (no hand pushing)

`python scripts/play_rally_robot.py setup --nudge` measures (2 setup readings averaged: single ones wander 2-5 cm),
nudges by what setup says, measures again, at most 3 nudges (`--nudge-rounds`), then says "good spot" or why not, and
runs the normal setup. The nudge (`roplay/runtime/navigation/nudge.py`, the loop in `roplay/rally/table_nudge.py`):
- the vendor's **plain** velocity mode (0), our own loop closed on **odometry** (the map pose isn't needed), at
  **0.027 m/s** = 2 cm / 0.75 s (one LiDAR sweep + one tick + the 12-15 wheels-still time 0.60 s, counted as if it
  didn't brake at all); the turn capped so no checked point, the paddle included, moves faster than that;
- at most **10 cm and 5 deg** per nudge (more: refused, "drive.py move, or roll me");
- **before it moves**: the base outline, every collision part of the posed body and the paddle's box (the arm's FK,
  `paddle_out_m` 0.116) swept over every pose the motion can take, plus 22 % / 2 cm of overshoot; refused if any comes
  within **5 cm** of the table (from the floor up to its top, setup's fit);
- **while it moves**: our LiDAR watch on every sweep, anything with 8+ points within **14 cm** of the footprint at any
  pose still ahead holds it (a leg beside the base, not only in its path), the table's own points left out (its fit
  grown by 7 cm) only for this checked motion; held 5 s = blocked; the gate (PAUSE holds, STOP ends), the dead-man, the
  stop word; commanded but no progress for 1.5 s = blocked and said (a deadband, or the vendor's own check).
Twin: `setup --twin --nudge --twin-standoff 0.82 --twin-y 0.26 --twin-yaw-deg -3` (fake vendor base, ray-cast table,
the base driving 1.22 x the command): good spot after 1 nudge, 3 mm off the target.

| # | step | command | pass line | if it fails | time |
|---|---|---|---|---|---|
| N0 | refusal, no motion | robot ~20 cm off the spot: `python scripts/play_rally_robot.py setup --nudge` | "more than a nudge" said, `nudge` line FAIL, **the wheels never move** | the wheels move: e-stop, stop all nudging | 1 min |
| N1 | **first nudge, the user watching, e-stop in hand** | robot 4-8 cm / <= 3 deg off (the vendor `drive.py move` or by hand), the paddle held as for play, console page open, START: `python scripts/play_rally_robot.py setup --nudge --nudge-rounds 1` | `summary.json` `nudge[0].nudge`: status `done`, mode `plain` (no "plain velocity mode refused" event), `moved` within 5 mm / 0.3 deg of the plan, `max_speed` <= 0.035 m/s (0.027 x the twist gain); the base visibly creeps | `didn't move`: the base has a deadband under 0.027 m/s: note it, **don't raise the speed** (that needs a new stop measurement: your call); mode `smart`: plain mode refused, the smart one stops short near the table: stop, ask AgiBot about mode 0; anything touches: e-stop, stop | 3 min |
| N2 | stop and pause | during an N1-type nudge: PAUSE on the console mid-way, then RESUME; next one: STOP mid-way | PAUSE: the base stops, RESUME finishes `done`; STOP: `stopped`, the wheels still within ~0.6 s, rolled <= 2 cm after the press (`moved` vs where it was) | rolled > 2 cm: the stop time is longer than 12-15's 0.60 s: stop nudging (NUDGE_SPEED comes from it) | 3 min |
| N3 | a person steps in | during a nudge, someone puts a leg ~10 cm beside the base (not in its path), takes it away after 2 s; then again and stays | first: a `held at ...` event, then `clear again`, `done`; second: `blocked` ("something stayed beside my path") after 5 s | not held: stop all nudging, record `watch_rec.py` with the leg there (the LiDAR points) | 3 min |
| N4 | the closed loop | robot ~8 cm / 4 deg off: `python scripts/play_rally_robot.py setup --nudge` | "good spot" in <= 2 nudges, then the normal setup ALL PASS; a tape check of the spot within 3 cm | rounds run out: read `nudge[].spread` (the readings' wander): > 5 cm is the sensing (pp6-sensing), not the nudge | 5 min |

### Grip G (pp6-grip): the paddle grip (twin + desk only; nothing here has run on the robot)

Why: on 12-15 the TPU sleeve turned about the pinch axis when pushed side to side by hand, and it was very hard to get
off the handle. After ~1 h of holding, the fingers read -0.069 at release (the close target). The TPU had crept until
the fingers reached their position target, where the squeeze drops (effort ~7 of ~22). The twin's calibrated holds
(`roplay/rally/grip_cal.py`) reproduce the slip: the sleeve holds 0.27 N m (0.19-0.32) about the pinch axis against a
hand push of 0.3-0.5 N m (estimate).

The parts and the print note are in `cad/pingpong/` (`PRINT.md`). The twin comparison and the pick are in the pp6-grip
report.

| # | step | how | pass line | if it fails | time |
|---|---|---|---|---|---|
| G0 | measure + fit gauge (desk) | Print `fit_gauge.stl` (PETG, 15 min). Caliper the fingertip width / thickness, the handle 26 x 25 mm and the old sleeve's bore (`PRINT.md` "Measure"). Re-render the caps if `finger_w` / `channel_w` differ: `PYTHONPATH=. python scripts/cad/pp_grip_cad.py --finger-w W --channel-w C` | a gauge slot the fingertip drops into with no side play; a channel the bare handle slides through with a light push | fingertip > 23.5 or < 21: change `finger_w` and print the gauge again | 30 min |
| G1 | mount the fingertip caps (robot powered, arm still, gripper open) | Push a cap onto each right fingertip, lips toward the other finger. Cable-tie each through its groove. Close the **empty** gripper at low force, slowly, and watch the lips | the caps don't move when tugged by hand; the lips don't jam each other | a cap rocks on the finger: a tighter `finger_w` (-0.5) or a second tie; the lips collide before the fingers stop: lower `lip_h` to 6 and reprint | 5 min |
| G2 | the paddle in (bare, grip B) | Open, slide the bare handle between the lips until its butt meets the palm, close with the usual command (force 0.85 in the HAL config; 1.0 if G3 fails). Read the finger position and effort | position steady and **short of the close target by >= 0.02 rad** (the force limit is what holds, not the position target); effort >= 15 | the fingers reach the target (effort ~7): the close target is too shallow for the caps; close further, or the caps are thinner than measured | 2 min |
| G3 | static checks (no motion) | (a) Head camera blade check: `blade_check.py` on a `capture_view` shot. (b) Push the blade side to side by hand at its edge, firmly (~3-4 N), then flap it face to face | (a) blade 11.4-12.0 cm past the TCP (the palm stop puts it ~11.75 by design; profile 11.6), face <= 3 deg; (b) it turns <= ~3 deg and springs back, never stays turned | (a) outside 11.4-12.0: put the measured value in `paddle_out_m` (a profile change: its own commit) before any swing; (b) it stays turned: force 1.0 and repeat; still turns: Route B (G5) | 5 min |
| G4 | between swing sets (R3-R5) | After every set: the blade check again, and read the finger position + effort | blade within 1 cm and 3 deg of G3; finger position within 0.01 rad of G2; effort >= 15 | out of either: open, re-seat the paddle (butt to the palm), close, redo G3 before the next set. The position creeping toward the target = something compressing: stop and look | 1 min a set |
| G5 | backup: the quick-release clamshell (Route B) | Two `clamshell_half.stl` halves round the handle, butt cap on the butt, two rubber bands in the grooves. Push it into the hand until the fingertips meet the slots' closed ends, close. Then G3 and G4 as above | as G3: blade 11.4-11.9 cm (the slot ends sit where the old pocket ended), face <= 3 deg, hand push springs back | the blade reads < 11.4: the butt cap meets the palm first: set `butt_t` 0 and reprint | 5 min |

### Twin E (pp6-twinreal): what to expect on the first returns run

The twin now plays with the robot's measured numbers (`roplay/rally/twin_real.py`, `scripts/rally_scorecard_real.sh`;
report `pp6_twinreal_REPORT.md`). Twin, gentle feeds, cap 1.5, acc 22, link 1.5, 10 seeds x 30 balls, clean returns:

| what the robot runs with | twin returns (SE) | R4: of 10 fair feeds, expected (80 % range) |
|---|---|---|
| today's base twin (the robot's settings, perfect eye) | 63.0 % (2.8) | -- (not the robot) |
| the 12-15 tracker untouched (5 of ~30 serves tracked live) | ~10 % (58 % x 0.17) | 1 (0-2): R4 fails |
| pp6-sensing + pp6-compute merged, plan p90 <= 120 ms (2 more cores / Edge-LLM off) | 39-40 % (2.8) | 4 (2-6); P(>= 3) ~ 0.8 |
| the same, plan p90 ~200 ms | 23.0 % (2.4) | 2 (1-4); P(>= 3) ~ 0.4 |
| the same, plans on today's 3 pinned cores (plan p90 300-430 ms in pp6-compute's container) | 7.3 % (1.5) | 0-1: R4 fails |

The plan time is a cliff: 45 / 90 / 120 ms score the same (39.3 / 41.3 / 39.7 %: the 85 ms command lead already hides
it), 200 ms loses 16 points, 300 ms 32. The ranges are the twin's; the real arm, grip and lens are not in them (the
report's caveats): read them as the best case.

| # | step | command | pass line | if it fails |
|---|---|---|---|---|
| E1 | before R3: read the plan time the Thor really has | `play_rally_robot.py budget` (row C2) | plan p90 <= 120 ms | over 120 ms: expect fewer (twin 23 % at 200 ms, 7 % at 300 ms); over 200 ms don't spend the feeding time on R4 expecting the bar. Widen the cores / stop Edge-LLM first (pp6-compute decisions), then re-read |
| E2 | after S3: flights tracked | S3's `found_in_flight` flights vs serves fed | >= 4 of 5 serves tracked (the twin's expectation assumes 81 %) | fewer: expected returns scale with it (twin 39 % at 81 %, 52 % at 100 %); the tracker is the next fix, not the arm |
| E3 | R4 count vs the table | R4 as above | inside the 80 % range of the row that matches E1 / E2 | below it: run `points` on the run dir and compare with the twin's miss mix (no swing / net or wide / missed); a no-swing excess is the eye or the plan time, net / wide the stroke or the grip |
