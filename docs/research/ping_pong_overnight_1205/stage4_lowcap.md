# Stage 4 (G2 prep): a stroke for a 1.0 rad/s cap -- twin only (2026-12-05 overnight)

**Twin only; nothing ran on the robot. The robot's profile keeps 0.3 rad/s** (`control:` untouched; a
test checks it). 0.6 / 1.0 rad/s are twin parameters: a `vel_override` on the twin's copy of the profile.
Convention here (stricter than the doc's 1.05x command cap): **the command cap is exactly the stated cap**
(0.3 = the robot's own profile, no override) and plans use 0.93 of it, so commands stay under it
(rally_play.Drive clamps at 0.98 x cap per tick).

## What was built

| file | what |
|---|---|
| `roplay/rally/lowcap.py` | `LowCapStroke`: planner (`rally.planner`) + re-planner (`rally.refine`) for a low cap |
| `roplay/rally/rally_play.py` | one additive hook: `rally.refine(rally, ekf, now, lim, plan, off)` may replace the plan before it commits (default `None`: unchanged behaviour) |
| `scripts/rally_eval.py --mode lowcap` | rallies (person hits returns back) at an exact twin cap, gentle or DeepMind shots, `--planner lowcap/current`, `--balls`, `--plan-frac`, `--push-use`, `--ready-dy`, `--no-replan`; per-ball miss diagnostics (ball's closest pass in the blade plane) |
| `scripts/rally_lowcap_matrix.sh` | the 12-run matrix below (3 seeds x 30 balls each) |
| `scripts/rally_lowcap_safety.py` | the safety case at a cap (stop-from-stroke at assumed decelerations, injected stops, reach) |
| `tests/test_rally_lowcap.py` | quintic boundary states; the robot profile still 0.3; a 1.0 rad/s twin rally whose every command step stays under the cap, 0 faults, clearances kept |

**The stroke** (doc section 6 R3: long run-up from an early coarse prediction, contact nearer the body,
re-aim only across the face):
1. *Early, coarse:* planned on rally_play's first settled frames (2 frames, velocity sigma <= 0.8 m/s:
   ~0.55-0.8 s before contact). The arm moves at once to a **backswing pose** (cruise profile, rest to
   rest), arriving `HOLD_S` = 0.12 s before its ramp -- no sooner than the time allows (less wasted motion
   if the prediction moves; a re-plan from a slow / resting arm is cheap).
2. *Refine:* until 0.15 s before contact, a prediction that moved the contact > 2.5 cm **re-plans from the
   arm's current path state** (position, velocity, acceleration continuous: a quintic, no stop, no jump).
3. *Contact nearer the body:* window 15-62 cm in front of the shoulder (the 2.5 rad/s strokes: 40-80 cm).
   On the published table a gentle ball reaches the end line near its apex (z ~0.3 m) at ~2-3 m/s.
4. *A coordinated push:* the joints run at constant velocity for +-30 ms around contact along either the
   zonotope vertex (every joint at the speed limit, sign(n . J_i): the fastest the blade goes along the
   face normal, sliding a little across it) or the least-norm normal push (pinv(J) n). The spin-aware
   rubber (`ball_physics.impact` with the blade's full 3-D velocity) picks face (swing library faces),
   direction and speed (<= 0.8 of the plan speed: 0.2 kept as headroom for late re-aims). Screened on the
   library's poses, then solved exactly with IK pulled toward the arm's own posture (the nearest arm shape).
   Ramp 3u^2 - 2u^3 into the cruise (peak = push speed), quintic stop after.
5. *Late re-aim only across the face:* rally_play's `_correct`, unchanged.

Safety: all unchanged and all on -- every plan (incl. re-plans) through `swing.check_plan` (gate +
FAST_MARGIN every 5 ms, joint limits, a stop from contact); commands through `Drive` (clamped under the cap)
and `Robot.servo()`; `_check_stop` every tick (stop word / person -> smooth stop; the live clearance watch);
the profile's fast-ball rule (> 6.5 m/s: no stroke).

## Results (published contact, spin-aware predictor, the twin's 30 Hz eyes, 3 seeds x 30 incoming balls)

Person: gentle feed 5-6.5 m/s to the middle (+-15 cm, as the doc's cap sweep), or DeepMind human hits
(CC-BY 4.0) aimed at the same targets with their own speed and spin. Rallies: the person hits every return
back. `out/ping_pong/lowcap/*.json`, compact: `out/ping_pong/lowcap/summary_table.json`.

| planner | cap (rad/s) | shots | returned | per seed | touched | longest rally | faults | paddle peak in play (m/s) | paddle at contact, median (m/s) |
|---|---|---|---|---|---|---|---|---|---|
| **low-cap stroke** | **1.0** | gentle | **28 / 90 = 31%** | 27 / 43 / 23% | 46% | 4 | 0 | 1.81 | 1.35 |
| **low-cap stroke** | **1.0** | DeepMind | **28 / 90 = 31%** | 33 / 33 / 27% | 40% | 2 | 0 | 1.87 | 1.32 |
| low-cap stroke | 0.6 | gentle | 3 / 90 = 3% | 0 / 7 / 3% | 29% | 1 | 0 | 0.89 | 0 |
| low-cap stroke | 0.6 | DeepMind | 6 / 90 = 7% | 3 / 3 / 13% | 27% | 1 | 0 | 0.86 | 0 |
| low-cap stroke | 0.3 | gentle | 3 / 90 = 3% | | 27% | 1 | 0 | 0.00 | 0 |
| low-cap stroke | 0.3 | DeepMind | 6 / 90 = 7% | | 27% | 1 | 0 | 0.00 | 0 |
| current planner (swing library, lever 1.6) | 1.0 / 0.6 / 0.3 | gentle | 3 / 90 = 3% each | | 27% | 1 | 0 | 0.00 | 0 |
| current planner | 1.0 | DeepMind | 6 / 90 = 7% | | 27% | 1 | 0 | 0.00 | 0 |
| low-cap, **no re-plan** (ablation) | 1.0 | gentle | 19 / 90 = 21% | 27 / 17 / 20% | 34% | 3 | 0 | 1.84 | 1.15 |
| low-cap, **wide feed** (+-45 cm) | 1.0 | gentle | 14 / 90 = 16% | 17 / 13 / 17% | 22% | 1 | 0 | 1.80 | 1.37 |
| low-cap, ready pose 10 cm right (ablation) | 1.0 | gentle | 25 / 90 = 28% | 33 / 17 / 33% | 44% | 3 | 0 | 1.70 | 1.33 |

- **The 3-7% at 0.3 / 0.6 rad/s (and the current planner everywhere) are not strokes**: the paddle never
  moves (peak 0.0 m/s); balls fed at the held ready paddle bounce back over (identical rows, every cap).
  At 0.6 the low-cap planner finds no face / push that lands (0.8 x 0.56 rad/s gives < ~0.8 m/s of push;
  a gentle ball on the real table needs 1.2-1.7) -- the 0.89 m/s peak is the 2 strokes it did plan.
- **At 1.0 rad/s the low-cap stroke returns 31% of a gentle middle feed and 31% of DeepMind hits**, from
  0% / 3% (held paddle only) with the current planner at the same cap (doc section 4.3: 0 / 18).
  Against the doc's upper bound at 1.0 rad/s (perfect prediction, react from ready, section 4.2): gentle
  **31% vs 70%**, DeepMind **31% vs 32%** (the bound's DeepMind set is unaimed; ours is aimed at the
  middle, a third of the drawn rows (42 of 132) un-aimable there and skipped -- not the same set, so "at the bound" is loose).
- Re-planning from a firmer prediction is worth +10 points (21% -> 31%).
- By DeepMind spin class (1.0 rad/s): flat 6/9, topspin 19/65 = 29%, sidespin 2/8, backspin 1/8.
- Wide feed (+-45 cm) halves it (16%): lateral moves are the arm's weakest direction (see below).
- G2's target was >= 50% of a gentle feed at 1.0 rad/s: **not met (31%)**.

**Why balls are missed at 1.0 rad/s** (gentle, 64 rallies ended): swung and missed 37, no stroke found
(the ball's path outside the window / no stroke fits the time once the prediction settled) 15, returned
but net or wide 11, fast-ball rule 1. The misses are **lateral**: the ball passes 10-50 cm beside the
blade's centre, in y (per-ball diagnostics in the JSON, `miss_offsets_cm`). Causes, measured in probes:
- *Early predictions are noise-limited:* at the first plan (~0.6-0.8 s before contact) the predicted
  contact is off by 10-40 cm (mostly y and along the path); the twin's eyes have sigma ~4 cm per frame at
  3.5 m (0.4 cm + 0.3 cm/m^2) and the first plan uses 2-4 frames.
- *Lateral is the arm's slowest direction at this stand:* from the ready pose, 30 cm to the robot's right
  (-y) needs ~0.7 rad of the busiest joint in the nearest arm shape the library has (0.17 rad to stay in
  the middle). At 0.93 rad/s that is ~0.8 s -- longer than the ball's flight. Returns by target:
  -5..+15 cm of the middle 67%, -25..-5 cm 11%. Shifting the ready pose 10 cm right moves the gap, not
  removes it (28%).
- *Late corrections are speed-bound:* in the first runs `_correct` refused 124-170 corrections per seed for "speed" before
  the 0.8 push cap (headroom) was introduced (+7 points in a 2-seed check: 30% -> 37.5%, 0.65 lost the push:
  15%).

## Safety case at 1.0 rad/s (`out/ping_pong/lowcap/safety_c1.0.json`)

21 balls, 47 accepted plans (incl. re-plans), 0 faults, paddle >= 17 cm over the table (limit 12), >= 1.12 m
from the net; every command step <= the cap (test).

**A stop from anywhere in a stroke** (every 10 ms of every plan; q + qd|qd| / 2a per joint; the robot's
real decel / jerk limits are **unknown** -- the twin plans and stops at 25 rad/s^2):

| assumed decel (rad/s^2) | stop time from 0.93 rad/s | blade stop distance max / p90 | strokes whose stop pose breaks the gate (12 cm / 15 cm) | ... breaks gate + FAST_MARGIN (5 cm) | worst table clearance of a stop pose |
|---|---|---|---|---|---|
| 25 (twin) | 37 ms | 2.5 / 2.0 cm | 0 / 47 | 0 / 47 | 17.2 cm |
| 10 | 93 ms | 6.2 / 4.9 cm | 0 / 47 | 0 / 47 | 17.1 cm |
| 5 | 186 ms | 12.4 / 9.9 cm | 0 / 47 | 2 / 47 | 16.4 cm |
| 2 | 465 ms | 30.8 / 24.8 cm | 0 / 47 | 2 / 47 | 14.1 cm |

`check_plan` checks the stop from contact at the plan's acceleration (25): if the robot can only brake
at 5 rad/s^2, 2 of 47 strokes would end a stop inside the 5 cm FAST_MARGIN (never inside the 12 cm gate
itself in this sample). The plan acceleration must be set to the measured braking, not assumed.

**Stops measured in the twin** (injected when the blade passed 1.1 m/s in a stroke, 6 each; smooth stop at
25 rad/s^2): stop word -> stopped in 40-50 ms, blade travel after the trigger 2.7-3.5 cm; a person's hand
0.88 m from the shoulder (inside the 1.1 m rule) -> 40-50 ms, 2.4-3.4 cm. All "stopped smoothly and
holding", 0 faults, clearances kept. (The twin's command -> motion lag and braking are its own: the robot's
are unmeasured.)

**Person-in-reach:** farthest paddle corner from the shoulder over all strokes: **0.94 m** (rule 1.10 m:
16 cm margin). The rule is about a person's point, so what matters is how far the blade moves before a stop
starts: at the blade's top speed at 1.0 rad/s (1.86 m/s at the ready pose, cap study) it covers **19 cm in
the watch's 0.1 s frame latency, 37 cm in a 0.2 s source-silence timeout, 93 cm in 0.5 s** (+ 2.5 cm of
braking at 25 rad/s^2, 12 cm at 5). At 0.3 rad/s the same 0.5 s is 28 cm. **So at 1.0 rad/s the 0.5 s
silence timeout used in stages 1-2 is too long: it needs <= 0.1-0.2 s** (and the person watch's own
latency measured on the robot), or the 1.1 m rule widened by the travel.

## Verified (twin) vs assumed

- Verified in the twin: the returns / faults / clearances above; commands under the cap every tick; the
  stops (stop word, person) smooth and short; the stroke's re-plan continuity (no command jump: Drive's
  step clamp never tripped a fault).
- Assumed: acceleration 25 rad/s^2 and jerk 600 rad/s^3 (twin's swing limits), the twin's arm dynamics +
  feedforward (`TwinFeedforward`: the robot's controller unidentified), 30 Hz eyes with the twin's noise
  model, published table / rubber (unmeasured on our table and paddle), the person's feed (twin), the
  DeepMind rows re-aimed at our targets.

## What the user must decide / what needs the robot

- **The cap (G2):** the twin says 1.0 rad/s gives ~31% of a gentle middle feed with today's eyes and this
  stroke (upper bound 70%); 0.6 gives no real strokes on the published table. The G2 bar (>= 50% at 1.0)
  isn't met in the twin yet.
- Before any faster robot test: measure the arm's braking (decel / jerk) at speed, command -> motion lag,
  and the controller (feedforward); set the plan acceleration to the measured braking; shorten the
  person-watch silence timeout to <= 0.2 s at 1.0 rad/s (that is a safety-layer change: the user's call,
  not done here).
- To close the gap to the bound: better early predictions (eyes: more frames / less noise, stage 1), a
  ready pose / stand that makes lateral moves cheaper (or base / waist motion), a library family closer
  to the ready pose for the robot's right side.
