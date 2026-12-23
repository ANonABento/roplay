# Ping pong R1 -- measurement protocol (one page; robot day, after stages 0-1 of ping_pong_robot_day.md)

**What it is for:** the twin's unknowns that decide P1 / P2 (docs/research/ping_pong_rally.md section 6, R1;
P1 = block called-zone drives at 0.3 rad/s, P2 = return a gentle feed at a higher twin cap, P3 = 5-shot rallies):
table bounce, our paddle's rubber, the eyes' noise and latency, the arm's lag, real push and braking at 0.3 rad/s.

**The whole day in one walk (12-06):** `python scripts/robot_day_pingpong.py` runs check -> 0b `sensors` ->
the ball-eye protocol on that recording (`ball_eye_eval.py replay`: colour / net / robust) -> `latency` ->
R1 `eyes` -> 1a `paddle` -> 1b `glide` -> R1 `table` / `rubber` / `arm`, each its own process, printing PASS /
FAIL and the run dir per step, and `$ROPLAY_DATA/ping_pong/<time>_robot_day/summary.json`. Motion steps run only
after `glide` passed (this walk or a glide run on disk) and ask first (console page, START, everyone > 2 m);
after the arm step it checks every commanded joint step in `arm_log.npz` stayed <= 0.3 rad/s (`cap_check`).
`--from <step>` resumes, `--only ...` picks steps, `--twin` is the dry-run (how it was tested).
One script, `scripts/rally_r1_kit.py` (a step per subcommand), on the Thor in the voice env, as
`scripts/play_rally_robot.py`. **The arm never exceeds the profile's 0.3 rad/s** (block plans at 0.28; RealG2's
Servo cap, motion gate, watchdog; every pose / plan cleared by the rally's gate and `swing.check_plan`; person
watch and stop word live; nothing in the profile changes). Every step was dry-run on the twin (`--twin`).

**Before:** stages 0a `check` (stereo calibration saved: every step reads it), 0b `sensors`, 1a `paddle` (the
blade model within 1 cm: the rubber fit uses it) and 1b `glide` (stops proven) passed today. Console page
open; START for the motion steps. Orange 40 mm balls; a ball stand (tripod / bottle); tape; one person feeding.
Everyone else > 2 m from the right arm. `stop` + Enter holds the arm at any time.

| # | step (motion?) | command | person does | ~time |
|---|---|---|---|---|
| 1 | eyes (no) | `python scripts/rally_r1_kit.py eyes` | ball on its stand at 1.0, 1.5 ... 4.0 m from the head (Enter each, step out of view, 3 s each); then carry it slowly 1 -> 4 m and back (12 s) | 5 min |
| 2 | table (no) | `python scripts/rally_r1_kit.py table --secs 120` | from the table's side or beyond the net, ~20 tosses each bouncing ONCE on the robot's half 0.5-1.2 m in front of its end line; flat and some top / back spin; high and low (different bounce speeds) | 3 min |
| 3 | rubber (glide to a zone, hold) | `python scripts/rally_r1_kit.py rubber --zone middle --secs 240 --params $ROPLAY_DATA/ping_pong/ball_params_r1.json` | paddle glides to ready, then the zone, holds. From >= 1.5 m from the shoulder, ~40 gentle tosses AT THE FACE (only ~1 in 2 gives a usable impact: the blade hides the ball near contact) (1.5-4 m/s), some straight, some 30-45 deg from the side; arriving level or rising, so they fly back over the table. Then Enter: back to ready | 5 min |
| 4 | arm (pushes, no ball in play) | `python scripts/rally_r1_kit.py arm --ball-on-blade` | first tape a ball to the blade's BACK (toward the head). Watch: per zone, glide to the block set pose; 3 pushes at 0.25 m/s, 3 at the zone's most, 3 sweeps (all joints at 0.28 rad/s), each 2-5 cm; then 2 **braking** sweeps (8 cm) that the kit stops half-way with the stop word (sent into the rally's own reflex -> the rally's smooth stop, as a typed `stop` would): the arm should stop within a few cm and hold | 7 min |

`eyes` takes `--detector colour` (default: the eye-noise numbers the twin uses), `net`, `robust` (the net +
full-res far crops where nothing paired; roplay/rally/ball_eye.py) or `robust+still` (+ colour blobs after that,
for still balls) -- run it once with colour (the pass lines) and, time allowing, once with robust+still (12-06
twin: it finds the still ball in every hold, colour too; the net alone missed the 1-2.5 m holds; its track p90
was 27 ms vs the 25 ms bar on the laptop).

Re-fit any run later (Mac or Thor, no robot): `python scripts/rally_r1_kit.py <step> --replay <run dir>`
(writes `<run>/refit_<time>/summary.json`). Copy runs back: `$ROPLAY_DATA/ping_pong/*_r1_*` -> `data/robot/ping_pong/`.

**Pass lines** (each step prints PASS / FAIL, writes `summary.json`; exit 0 only if all pass; values at the top of
the script, `STEP_PASS`). They say the *measurement* is usable, not that the robot is good:
- *eyes:* ball found in >= 90% of frames in every hold <= 3.5 m; holds span <= 1.2 to >= 3.0 m; the still ball's 3-D
  scatter per range bin <= 2x what the twin assumes (4 mm + 3 mm/m^2 per axis); tracker p90 <= 25 ms a pair; stamp
  -> pair in hand p90 <= 50 ms (when the stamps are wall clock; else reported as a lower bound).
- *table:* >= 15 bounces fitted; flight-fit residual <= 12 mm; e scatter <= 0.05; >= 1 m/s of normal speed spanned
  (the slope is fitted only if its bootstrap sd <= 0.015, else the published slope is kept); e at 2.45 m/s in
  0.80-0.96 (ITTF drop: 30.5 -> ~23-26 cm; the summary prints the predicted drop rebound); mu 0.08-0.5.
- *rubber:* >= 12 consistent impacts on the blade; e scatter <= 0.05; tangential residual <= 0.4 m/s; e at 3 m/s in
  0.6-0.95; grip e_t0 inside (0.05, 0.98) with bootstrap sd <= 0.12 (**weak**: on the twin it came out 0.80-0.97
  for a true 0.82 -- use it as indicative, keep the published grip unless several runs agree); some impacts sliding >= 1 m/s across the face;
  **face check**: where the fitted in / out paths meet is within 15 mm of the modelled face (else the paddle model /
  mount is off: redo stage 1a). Plus clearances (>= 12 cm over the table, >= 10 cm from its body: the kit's own
  motion; the way in from the tuck is reported apart as `route_in_clearance`) and RealG2's receipt.
- *arm:* >= 6 moves done; a lag fit with <= 0.05 rad/s velocity residual; with the ball on the blade, sightings vs
  the blade from the joints <= 15 mm after the time fit; clearances; receipt; no stop needed (other than the
  braking moves' own stop word); every glide route >= 14 cm from the table's body (`route_in_clearance`).
- *arm braking (`arm_brake`, 12-06):* every braking stop still (each measured joint < 0.02 rad/s) within 500 ms of
  the stop word and the blade <= 50 mm past where it was (swing.FAST_MARGIN, the margin every swing plan clears
  beyond the gate). Also reported: peak measured deceleration and overshoot. The twin (no feedforward in the
  stop, 55 ms lag): 340 ms, 44 mm, 3.6 rad/s^2 measured for a commanded 25 rad/s^2 -- the robot's numbers replace
  the twin's and decide which row of the P2 stop table (`rally_lowcap_safety.py`, 25 / 10 / 5 / 2 rad/s^2) applies.
- *arm targets (reported MET / MISS, not gating):* push timing p90 |err| <= 20 ms at the contact plane; a 0.25 m/s
  push within 25%; the zone's most push >= 0.75 of the LP's (block.py: 0.2-0.5 m/s); the sweep's peak >= 0.75 of the
  joint-box vertex (~0.5 m/s, rally doc 4.1). A MISS is a finding for the twin, not a fault.

**Abort** (as stages 1-2): anything moves unexpectedly (e-stop); a stop that doesn't stop; the paddle visibly
< ~10 cm from the table or net; any SafetyViolation / health error; someone within 1 m of the moving arm. A
failing *measurement* line: re-do that step (more / better tosses, more light), it is not a safety event.

**What flows back into the twin:**
- `$ROPLAY_DATA/ping_pong/ball_params_r1.json` (table e0 / slope / mu, then rubber e0 / slope / e_t0 merged in by
  each passing step; published defaults elsewhere) -> `rally.ball_prm`, `BlockGame(prm=...)`,
  `scripts/rally_eval.py --params`, `scripts/rally_predict_eval.py --params`, `PingPongScene(air=...)` (a twin of the
  real table + rubber). Per-run copies: `ball_params_table.json`, `ball_params_rubber.json`.
- eyes `noise_by_bin` -> the twin tracker's `sigma0` / `sigma_per_m2` (roplay/rally/tracker.py); `transport` +
  `track_ms` + the arm step's `camera_stamp.stamp_late_ms` = the real pipeline latency -> the profile's
  `rally.pipeline_latency_s` (0.05 assumed; the user edits the profile, the kit doesn't).
- arm `lag.lag_ms` (command -> measured joints) -> `rally_play.LAG_S` (0.07 assumed) / the feedforward fit
  (robot-day stage 3); push `timing_err_ms` / `speed_at_contact` -> whether R2's pushes land as planned;
  `sweep` peak -> the cap study's blade-speed envelope at 0.3 rad/s; `brakes` (stop_ms, blade_after_mm,
  peak_decel_rad_s2) -> the P2 safety case's assumed deceleration (and whether the stop needs the feedforward).
