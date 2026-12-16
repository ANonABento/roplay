# Ping pong, robot session 12-14 (morning): setup -> sensors -> stance -> shadow -> returns -> rally

One page, in order. Commands run **on the Thor**, from the repo, after `source roplay/runtime/g2/voice/env.sh`.
Every run writes `$ROPLAY_DATA/ping_pong/<time>_<stage>/summary.json` (every pass line) and exits 0 only if all pass.
Motion needs the console page open (the dead-man) and START; PAUSE / STOP / the e-stop work as everywhere; a typed
`stop` + Enter is the stop word. **Nothing here has run on the robot.** The twin rehearsed every step on this code
path (12-14, `pp_robot_REPORT.md`, `pp_returns_REPORT.md` and `docs/ping_pong_mvp_plan.md`).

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
| 0 | physical | paddle in the TPU sleeve, **grip B** (fingers on the handle's flat faces), **pushed into the hand to its stop** (12-15: blade centre 11.1 cm past the TCP at the stop, 11.6 cm once shaken into place: the profile's `paddle_out_m`; gripper force 0.85 in the vendor HAL config. Known: pushed side to side by hand it can slip: re-check the blade with the head camera between swing sets); close with `gripper.py right close-log --to -0.07` (holds at the drive's full effort ~22; a target just past contact relaxes to ~7 and the paddle wiggles); robot at the table's end, ~0.76 m behind the end line, ~0.30 m left of centre; e-stop in the operator's hand; console page open | the profile's `rally:` block is grip B (`paddle_mount_deg: [0, 90]`, `paddle_grip: sleeve`) | fix the mount before anything moves | 10 min |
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

### pp6-nudge: setup drives the last few cm into its spot itself (no hand pushing)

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
