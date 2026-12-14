# Ping pong, robot session 12-14 (morning): setup to the first returns

One page, in order. Commands run **on the Thor**, from the repo, after `source roplay/runtime/g2/voice/env.sh`.
Every run writes `$ROPLAY_DATA/ping_pong/<time>_<stage>/summary.json` (every pass line) and exits 0 only if all pass.
Motion needs the console page open (the dead-man) and START; PAUSE / STOP / the e-stop work as everywhere; a typed
`stop` + Enter is the stop word. **Nothing here has run on the robot.** The twin rehearsed every step on this code
path (12-14, results in `PINGPONG` report `pp_robot_REPORT.md` and `docs/ping_pong_mvp_plan.md`).

## Read first: what can and can't happen this morning

- **Swings at real balls are blocked** until the planner is fast enough. In the twin dry run on the robot code path the
  returns planner takes **p50 144 ms / p90 260 ms** of wall time per plan (desktop CPU, alone; the Thor is not faster).
  On the robot a plan over 50 ms is dropped (`rally_play.PLAN_LATENCY_S`), and the plan runs inside the 100 Hz command
  loop, so each one leaves a command gap of 144-300 ms against the HAL's 15 ms watchdog. Result: the arm almost never swings
  (dry run: 0 of 26 feeds returned, 22 got no swing at all) and on the robot the receipt would fail on watchdog-risk
  ticks. With the plan budget charged in simulated time instead (as the scorecard twin does), the same code path
  returned 5 of 10 feeds, made a 4-hit rally and swung at 7 of 10 software balls: the path is right, the compute isn't. **R3-R5 are written and rehearsed, but
  R3's pass line will fail on `plan_ms_p90` until the planner runs beside the loop (next step).** Run R3 at most once,
  to measure the Thor's plan time and the vendor's disturbance numbers, and stop there.
- **Decision before R4 (whenever it runs): the link-point limit.** At 1.5 rad/s the robot runs operator-only, and every
  link point is capped at `speed_caps.operator_link_speed_m_s` (profile: **1.0 m/s**). The twin's strokes peak at 1.6-2.0
  m/s on the robot's own measure, so 73 % of strokes would be slowed. Twin, 10 seeds x 30, cap 1.5, paired vs the base:
  link 1.0 -> gentle **23.7 %** (-33.7, SE 3.1), DM 25.3 %; link **1.5 -> 56.0 % / 48.3 % (within noise of the base)**;
  link 2.0 -> identical to the base. Raising it to 1.5 is one line in `configs/robots/agibot_g2_omnipicker.yaml`.
  Your call; nothing here changes it.
- Speed: 1.5 rad/s is inside the 12-08 stop tests (1.0 / 1.5 / 2.0 rad/s stopped in 0.118 / 0.149 / 0.168 s). The code
  refuses any cap above a passing stop in `speed_caps.measured_stops`, and above 0.3 without `ROPLAY_OPERATOR_ONLY=1`.

## The steps (about 1 hour of robot time without R4/R5)

| # | step | command | pass line | if it fails | time |
|---|---|---|---|---|---|
| 0 | physical | paddle in the TPU sleeve, **grip B** (fingers on the handle's flat faces); robot at the table's end, ~0.76 m behind the end line, ~0.30 m left of centre; e-stop in the operator's hand; console page open | the profile's `rally:` block is grip B (`paddle_mount_deg: [0, 90]`, `paddle_grip: sleeve`) | fix the mount before anything moves | 10 min |
| 1 | check (if no stereo calibration yet) | `python scripts/play_rally_robot.py check` | ALL PASS (stereo lens read, baseline 5.5-6.5 cm, depth, LiDARs, head joints) | see `docs/research/ping_pong_robot_day.md` 0a | 2 min |
| 2 | setup (head moves only) | `python scripts/play_rally_robot.py setup`, roll it as it says, repeat | "good spot": placement within 5 cm / 3 deg, table 0.73-0.79 m, reach 3 zones, round <= 15 s | > 4 rounds: tape-measure the spot by hand; a table error > 3 cm against a tape: stop | 5-10 min |
| 3 | R0 sensors, short (no motion) | `python scripts/play_rally_robot.py sensors --secs-clear 20 --secs-walk 15` | ALL PASS: 25+ pairs/s, tracker p90 <= 25 ms, 85 % found in flight, no false person, person seen < 1.1 m, watch p90 <= 100 ms | stereo / tracker numbers: stop (the play stages need them); person watch: re-run once, then stop | 5 min |
| 4 | vendor contact detection on | `python -m roplay.runtime.g2.vendor_safety on` then `... show` | reads back on, MEDIUM, checkout 10 | won't turn on: R3-R5 refuse (`--contact-check watch` is your call only) | 1 min |
| 5 | stance (torso crouch, left arm, head pitch at 0.3 rad/s) | `python scripts/play_rally_robot.py stance --session latest` | table where the setup found it; paddle >= 14 cm from the table along the whole move; every joint within 0.01 rad | `session_held` fails: re-run setup; a stop / refusal: RESET, look at the receipt, don't retry blind | 3 min |
| 6 | R3 shadow swings at 1.5, sleeve on, detection on | `ROPLAY_OPERATOR_ONLY=1 python scripts/play_rally_robot.py shadow` (the arm swings at a ball that exists only in software; the last one: type `stop` mid-swing) | >= 7 of 10 swung, 0 faults, **0 vendor trips**, stop word -> arm holding <= 0.4 s, `plan_ms_p90` <= 50 ms, receipt clean (0 watchdog-risk ticks), paddle >= 12 cm over / 10 cm from the table | **expected today: `plan_ms_p90` FAIL (no swings)** -> stop; keep the summary (the Thor's plan time). A vendor trip: `vendor_safety show`, `clear`, RESET; note `peak_disturbance_nm` (MEDIUM: 4.2 N m J1-2, 1.7 J3-7, >= 3 joints) | 5 min + the first swing-library build (twin 4 min; Thor not measured) |
| 7 | R4 returns from gentle feeds | `ROPLAY_OPERATOR_ONLY=1 python scripts/play_rally_robot.py returns` (feed one gentle ball per prompt, answer y / n / x) | >= 3 of 10 fair feeds land on your half, 0 faults | only after R3 passes. 0-2: keep the run (P5 data), check the link limit decision | 10 min |
| 8 | R5 rally | `ROPLAY_OPERATOR_ONLY=1 python scripts/play_rally_robot.py rally` (feed, then keep hitting its returns back gently) | one rally with >= 3 robot hits on your half, 0 faults | only after R4 passes | 10 min |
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
