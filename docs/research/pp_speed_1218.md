# Ping pong speed 12-18: what stops swings, and what a faster arm buys (pp-speed)

Branch `pp-speed` (from g2-runtime 116afdba). Twin only: nothing touched the robot. Runs 12-18 / 12-20 on the Mac (2
workers; the Spark was unreachable on 12-18 and not needed after). Data: the scratchpad run dirs listed in section 7;
`data/` is not committed.

## Summary (numbers for the user to approve)

- **Aborted swings are not what loses balls.** At today's settings (cap 2.0, link 1.5 m/s, plan acceleration 17.4,
  real-noise eye) the twin stopped 1 swing in 293 balls; over the whole sweep (3405 balls, 23 cells) 18. Every one
  was the in-swing table watch's *lag rule* (`rally_play._check_stop`, WATCH_LAG_M 0.03 m), with the paddle 19.7-47 cm
  over the table (limit 12 cm) and the planned stroke's own lowest point 22-39 cm: false alarms, ~8-35 cm of margin.
  No servo refusal, no link-limit refusal, no person stop, no plan-time person-reach refusal occurred.
- **What loses balls is the stroke not fitting in time**: 48 % of all balls at today's settings end with no stroke
  planned because every option's run-up breaks the plan limits (`lowcap._build`: "run-up: not enough time at this cap"
  / "chain: no time to stage"). That check is our planner's, and it binds on **acceleration, not speed**.
- **The joint cap above 2.0 buys nothing in the twin** (and the link limit nothing either): caps 1.5-2.0 at acc 22:
  21.3 % (SE 1.6, 667 balls); caps 2.5-4.0: 20.1 % (SE 1.3, 920 balls). Link limit off vs 1.5 over all caps: 20.9 % vs
  20.4 %. "Late: run-up" stays ~40-50 % at every cap up to 4.0: at the vendor's acceleration (~22 rad/s^2) a 0.25-0.3 s
  run-up reaches ~3 rad/s at most, so a 4.0 cap is never used where it would matter.
- **The plan acceleration does buy returns**: cap 2.0, acc 17.4 -> 22 (the vendor gestures' own, already allowed on
  the robot with `--acc 22`): 15.4 % (293 balls, SE 2.1) -> 21.8 % (317, SE 2.3) on the same 10 seeds; all acc-22
  cells at cap 2.0 together 20.6 % (1020 balls, SE 1.3): about +5-6 points, ~2 SE. 25 adds nothing over 22.
- **Speed costs**: commanded joint accelerations p99 already 70-80 rad/s^2 at cap 2.0 and 85-110 at 3.0-4.0 (vendor
  servo bound 21-24; mostly a re-aim timing bug, fixed behind the flag: section 3.3); j3 torque 80-90 % of its 35 N*m
  at 2.0 and 100-120 % (saturated) at >= 3.0; the measured arm came within 1 cm of / into the robot's own body in 0 of
  1640 points at <= 2.0 without what-ifs, but in 13 / 9 of 1320 points at >= 2.5 (section 3.4); predicted real-arm
  tracking error 36-48 mrad max at 2.0, 51-66 at 3.0-4.0; a uniform 4.0 cap runs j3 at 3.92 rad/s, over its 3.6 rating.
- **Proposal**: keep the cap at 2.0; `ROPLAY_RALLY_FAST=1` (implemented, default off): plan at 22 rad/s^2, the lag
  rule only near the table, re-plans / re-aims at the command's time -- cap 2.0: 15.4 -> 19.5 % (195 balls, ~1.2 SE;
  acc 22 alone 21.8 %), 0 false stops, acceleration spikes 78 -> 29 rad/s^2 p99; fix the fast-ball rule's false
  refusals (5.6 % of all balls, every one a 4-5.6 m/s feed read 6.5-9.6 m/s: profile 6.5 -> 10, the user's call); measure the real arm's tracking at 2.0-4.0
  in the air before anything above 2.0 (section 5's 10-minute protocol). Raising the cap toward 4 rad/s is not where
  the misses are; earlier planning (anticipation) and acceleration are.

## 1. Setup

`scripts/play_rally_robot.py returns --twin` (the robot's own code path: rendered stereo through the real
StereoTracker, the person watch, SimRobot with the robot's link-point measure and step checks, the twin base's planner,
the morning's hand feeds 4.0-5.5 m/s), with `ROPLAY_TWIN_REAL_NOISE=2` (truth-matched noise and range drops) and
`ROPLAY_BALL_DETECT2=1,multi,still_span,bounce_slack`; plans charged 50 ms in simulated time (`--twin-charge-latency`,
deterministic), one planner process. The twin arm is the 12-08 lag fit (`arm_dyn.ARM_RESPONSE_FAST_1208`). Returns
counted by the twin's truth (the clean rule: lands on the person's half). Driver: `scripts/analysis/pp_speed_sweep.py`
(a cell = a cap, a plan acceleration and one what-if via `ROPLAY_PP_RELAX`, twin only); table:
`scripts/analysis/pp_speed_table.py`.

Caveat on the eye: noise model 2's range drops (14-37 %) were matched to the 12-16 tracker's recall (73 %), not to
detect4's ~98 % in play, so the twin sees the ball later than the robot will with detect4: absolute return rates here
(15-29 %) are pessimistic and the "late" share is inflated. The comparisons between cells use the same eye.

Noise: most cells are 3 seeds x 40 feeds (base_c2.0 10 x 30; base / cmdt at cap 2.0 acc 22 10 seeds; fast / fastb 5
x 40) -- 115-120 balls a cell (a binomial SE of 3.5-4.2 points); seed-to-seed spread inside a
cell 5-25 points. A difference smaller than ~8 points between two 120-ball cells is not resolved; pooled rows say so.

## 2. Abort anatomy (cap 2.0, link 1.5 m/s, acc 17.4, real-noise eye: 10 seeds, 293 balls, 45 returned = 15.4 %, SE 2.1)

Every ball that did not come back, by what stopped it (first match: an in-swing stop; a stroke planned -> touched /
missed; no stroke planned -> the planner refusal that refused most of that ball's plan calls):

| what stopped it | balls | % | check (function, file) | threshold | margin the swing had |
|---|---|---|---|---|---|
| no stroke fits in time ("late: run-up at this cap") | 142 | 48 | `lowcap.LowCapStroke._build` (roplay/rally/lowcap.py:725, :733) | run-up quintic peak <= cap x PLAN_FRAC 0.93 (1.86 rad/s) and <= plan acc 17.4 rad/s^2; MIN_LEAD_S 0.12 s; contact >= plan budget 0.05 + LAG_S 0.085 s ahead | binds on the acceleration (section 3.1) |
| prediction / perception (no bounce predicted / seen) | 25 | 9 | `lowcap._candidates` (lowcap.py:345), rally_play | - | eye, not arm |
| fast-ball rule (false: true feeds 5.2-5.6 m/s) | 23 | 8 | `lowcap.LowCapStroke.__call__` (lowcap.py:863) on `rally_play.SettledSpeed` | profile `rally.max_safe_ball_speed_ms` 6.5 m/s | read 6.5-9.6 m/s for 5.2-5.6 m/s balls: 0.3-3.1 m/s over |
| out of reach / no face lands it | 23 | 8 | `lowcap._candidates` / `_options` | contact window FWD 0.15-0.62 m from the shoulder; push that lands | - |
| touched, not returned | 16 | 5 | - (contact) | - | - |
| swung and missed | 15 | 5 | - (prediction, tracking) | - | - |
| in-swing table watch | 1 | 0.3 | `rally_play._check_stop` (rally_play.py:398-430, TABLE_WATCH window) | paddle < 0.12 + WATCH_M 0.02 m and dropping, OR > WATCH_LAG_M 0.03 m under the plan's lowest of the last WINDOW_S 0.12 (+LAG_S) s | stopped 21.7 cm over the table; plan's own lowest 21.9 cm: 9.7 cm above the 12 cm rule |
| seen too late / other | 3 | 1 | `lowcap._candidates` | contact >= lead + MIN_LEAD_S ahead | - |

Plan-time refusals inside those points (per option tried, all plan calls): run-up / chain no time 18 264; joint limit
(`swing.check_plan` -> `safety.position_violations`, profile safe ranges) 169; table (`swing.check_plan` ->
`SafetyGate.pose`: 0.12 + FAST_MARGIN 0.05 m, SWING_EDGE_M 0.11 m) 98; body (SWING_BODY_GAP 0.01) 3; person reach
(`lowcap._plan` plan_reach, 1.10 - 0.05 m) 0. Re-aims (`rally_play._correct`, rally_play.py:500-535): 146 accepted
(87 only in part), refused for acceleration (> plan acc x 1.3) 154, speed (> vel x 1.05) 48, too late (< CORRECT_MIN_S
0.06 s) 30, no IK 26, gate 13.

Across the whole sweep the in-swing stops were 18 in 3405 balls, all the lag rule of the same watch (17 table, 1 net),
at 19.7-47.2 cm over the table (one 141 cm from the net), the planned stroke's lowest point 22-39 cm. Per cell: 0-4
(the most at acc 22-25, cap 2.0: 3-4 in ~120). None came from `roplay/robot/safety.py` (no servo step or link refusal:
the rally Drive clips each tick to 0.98 of the cap and link limit), none from motion_gate / rehearsed (not on this
path), none from the person watch.

On the robot only (the twin can't produce them): the vendor's contact detection (MEDIUM, torque) and the trip watch,
the Servo's stale-joint / slack checks, the motion gate. Their risk rises with the command's acceleration spikes
(section 3.3).

## 3. Speed sweep

| cell | balls | returns % (SE) | seed spread | late (cap) | late (seen) | reach | aborted | fast-ball | plan gate | swung-miss | touched-out | perception | v max rad/s (j) | a p99 max (j) | tau max % effort (j) | track err real max / p95 mrad | twin err max | table clear min m | table dist min m | body gap min m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base_c2.0 | 293 | 15.4 (2.1) | 7-27 | 48 | 1 | 8 | 0 | 8 | 0 | 5 | 5 | 9 | 1.96 (j1) | 78 (j6) | 85 (j3) | 40 / 23 | 66 | 0.187 | 0.117 | 0.033 |
| base_c1.5_a22 | 116 | 21.6 (3.8) | 13-28 | 42 | 1 | 14 | 0 | 3 | 0 | 10 | 4 | 3 | 1.47 (j6) | 59 (j6) | 81 (j3) | 36 / 21 | 52 | 0.189 | 0.124 | 0.047 |
| base_c2.0_a22 | 317 | 21.8 (2.3) | 4-39 | 42 | 0 | 6 | 2 | 5 | 0 | 9 | 7 | 9 | 1.96 (j1) | 77 (j7) | 82 (j4) | 48 / 23 | 76 | 0.173 | 0.114 | 0.014 |
| base_c2.5_a22 | 113 | 21.2 (3.8) | 19-24 | 42 | 0 | 6 | 0 | 8 | 0 | 9 | 4 | 9 | 2.45 (j1) | 93 (j7) | 80 (j4) | 46 / 24 | 70 | 0.187 | 0.121 | -0.013 |
| base_c3.0_a22 | 113 | 20.4 (3.8) | 16-25 | 46 | 0 | 6 | 0 | 6 | 0 | 4 | 10 | 7 | 2.94 (j1) | 96 (j6) | 106 (j3) | 51 / 24 | 82 | 0.195 | 0.115 | 0.001 |
| base_c3.5_a22 | 113 | 16.8 (3.5) | 14-21 | 49 | 0 | 4 | 1 | 5 | 0 | 5 | 8 | 11 | 3.43 (j1) | 101 (j6) | 90 (j7) | 53 / 26 | 89 | 0.205 | 0.124 | 0.036 |
| base_c4.0_a22 | 115 | 18.3 (3.6) | 13-23 | 48 | 0 | 3 | 2 | 5 | 0 | 6 | 7 | 10 | 3.92 (j3) | 104 (j7) | 90 (j3) | 55 / 27 | 74 | 0.161 | 0.107 | -0.007 |
| linkoff_c1.5_a22 | 119 | 18.5 (3.6) | 18-20 | 45 | 0 | 13 | 0 | 5 | 0 | 3 | 6 | 9 | 1.47 (j6) | 52 (j7) | 81 (j3) | 38 / 20 | 59 | 0.182 | 0.120 | 0.047 |
| linkoff_c2.0_a22 | 115 | 22.6 (3.9) | 18-26 | 37 | 0 | 10 | 2 | 8 | 0 | 7 | 5 | 10 | 1.96 (j1) | 70 (j2) | 90 (j3) | 42 / 26 | 76 | 0.191 | 0.114 | 0.027 |
| linkoff_c2.5_a22 | 117 | 21.4 (3.8) | 16-28 | 45 | 0 | 10 | 0 | 3 | 0 | 6 | 3 | 10 | 2.45 (j1) | 88 (j2) | 99 (j3) | 51 / 27 | 94 | 0.222 | 0.126 | -0.007 |
| linkoff_c3.0_a22 | 115 | 28.7 (4.2) | 16-42 | 41 | 1 | 4 | 0 | 3 | 0 | 10 | 3 | 9 | 2.94 (j1) | 111 (j6) | 113 (j3) | 61 / 27 | 102 | 0.203 | 0.120 | -0.015 |
| linkoff_c3.5_a22 | 118 | 17.8 (3.5) | 12-26 | 51 | 0 | 5 | 0 | 6 | 0 | 6 | 5 | 9 | 3.43 (j1) | 100 (j6) | 115 (j4) | 66 / 25 | 86 | 0.167 | 0.127 | 0.036 |
| linkoff_c4.0_a22 | 116 | 16.4 (3.4) | 13-21 | 53 | 1 | 9 | 0 | 4 | 0 | 6 | 3 | 7 | 3.92 (j2) | 105 (j7) | 120 (j3) | 57 / 25 | 85 | 0.167 | 0.112 | 0.036 |
| base_c2.0_a25 | 119 | 26.9 (4.1) | 23-30 | 36 | 0 | 3 | 3 | 4 | 1 | 8 | 7 | 10 | 1.96 (j1) | 72 (j7) | 84 (j3) | 43 / 23 | 68 | 0.217 | 0.128 | 0.039 |
| base_c3.0_a25 | 117 | 22.2 (3.8) | 18-28 | 36 | 0 | 7 | 2 | 4 | 0 | 9 | 12 | 9 | 2.94 (j1) | 107 (j2) | 100 (j3) | 53 / 28 | 75 | 0.210 | 0.123 | -0.016 |
| link2_c2.0_a22 | 117 | 26.5 (4.1) | 21-31 | 41 | 0 | 3 | 0 | 7 | 0 | 10 | 4 | 8 | 1.96 (j1) | 78 (j7) | 84 (j7) | 47 / 25 | 65 | 0.197 | 0.112 | 0.004 |
| ballspd_c2.0_a22 | 118 | 18.6 (3.6) | 18-21 | 51 | 0 | 8 | 1 | 0 | 0 | 10 | 6 | 5 | 1.96 (j1) | 78 (j7) | 86 (j4) | 43 / 23 | 77 | 0.193 | 0.115 | -0.006 |
| minlead_c2.0_a22 | 117 | 27.4 (4.1) | 26-28 | 43 | 0 | 3 | 0 | 4 | 0 | 8 | 6 | 9 | 1.96 (j1) | 71 (j7) | 107 (j3) | 50 / 24 | 67 | 0.193 | 0.115 | -0.020 |
| cmdt_c2.0_a22 | 314 | 20.1 (2.3) | 11-30 | 46 | 0 | 6 | 0 | 5 | 0 | 7 | 9 | 7 | 1.96 (j1) | 36 (j6) | 88 (j3) | 36 / 22 | 57 | 0.167 | 0.113 | 0.039 |
| cmdt_c3.0_a22 | 119 | 16.8 (3.4) | 13-20 | 54 | 0 | 5 | 0 | 8 | 0 | 8 | 3 | 6 | 2.94 (j1) | 63 (j1) | 89 (j3) | 42 / 22 | 60 | 0.192 | 0.121 | -0.012 |
| watch_c3.0_a22 | 115 | 21.7 (3.8) | 11-31 | 48 | 0 | 7 | 0 | 5 | 0 | 6 | 5 | 7 | 2.94 (j1) | 96 (j7) | 81 (j7) | 48 / 24 | 72 | 0.202 | 0.123 | -0.006 |
| fast_c2.0_a22 | 195 | 19.5 (2.8) | 10-28 | 41 | 0 | 5 | 0 | 6 | 0 | 12 | 8 | 8 | 1.96 (j2) | 29 (j1) | 88 (j3) | 35 / 22 | 53 | 0.191 | 0.112 | 0.039 |
| fastb_c2.0_a22 | 194 | 20.6 (2.9) | 15-26 | 43 | 1 | 6 | 0 | 1 | 1 | 14 | 5 | 10 | 1.96 (j2) | 26 (j6) | 86 (j3) | 35 / 22 | 57 | 0.164 | 0.114 | 0.039 |

Columns: misses as % of balls; "v max" the fastest commanded joint; "a p99 max" the worst joint's 99th-percentile
commanded acceleration (50 ms smoothed, as the vendor envelope was measured; play phases only); "tau" the twin motor
torque (gravity included) as % of the URDF effort (108/108/35/35/18/18/18 N*m); "track err real" the real arm's
predicted deviation from its plan (section 3.2) max / median-of-points p95; "twin err" the twin arm's own; clearances
of the measured paddle (table top rule 0.12, table body pass line 0.10) and the measured arm's gap to the robot's own
body (IK min_gap, m).

### 3.1 What the cap and the acceleration buy

Pooled (returns by the twin's truth):

| group | returns | note |
|---|---|---|
| cap 2.0, acc 17.4 (today) | 45/293 = 15.4 % (SE 2.1) | 10 seeds |
| cap 2.0, acc 22, same 10 seeds | 69/317 = 21.8 % (SE 2.3) | +6.4 (~2 SE) |
| cap 2.0, acc 22, every acc-22 cell (base, cmdt, fast, fastb) | 210/1020 = 20.6 % (SE 1.3) | |
| cap 2.0, acc 25 | 32/119 = 26.9 % (SE 4.1) | vs acc 22 on the same 3 seeds 27.0 %: no gain |
| caps 1.5-2.0, acc 22 (link 1.5 and off) | 142/667 = 21.3 % (SE 1.6) | |
| caps 2.5-4.0, acc 22 (link 1.5 and off) | 185/920 = 20.1 % (SE 1.3) | no gain from the cap |
| link 1.5, caps 1.5-4.0 | 181/887 = 20.4 % (SE 1.4) | |
| link off, caps 1.5-4.0 | 146/700 = 20.9 % (SE 1.5) | no gain from the link limit |
| link 2.0, cap 2.0 | 31/117 = 26.5 % (SE 4.1) | vs 27.0 % at 1.5 (same seeds) |

The "late: run-up" share does not fall with the cap. The planner's run-up is a quintic whose peak acceleration is
5.8 D / T^2: in the 0.25-0.3 s a gentle feed leaves, 22 rad/s^2 moves a joint ~0.25-0.35 rad and reaches ~3 rad/s at
most; the cap above that is never the binding limit. The acceleration is, and the vendor's own servo bound is 1.2 x
17.44 = 20.9 (j4 24): 22 is the vendor gestures' measured level, 25 is above it and bought nothing.

### 3.2 Predicted tracking error (the measured lag model)

Model: per joint second order + dead time, the 11-28 bench fits (`docs/research/arm_lag_fit.json`, read-only: right
arm wn 22-66 rad/s, zeta 0.48-0.81, dead 22-54 ms), driven by each point's logged command stream, against the plan
(= the command 85 ms earlier: robot_play.LEAD_S). Checked against the robot: the stop test's swing shapes with the
78 ms lookahead give 7-11 mrad at 1.0 rad/s (measured 7) and 9-18 at 1.5 (measured 16). Predictions for the stop
test's swings: 2.0: 14-23 mrad; 2.5: 17-28; 3.0: 18-36; 3.5: 16-44; 4.0: 17-51 (j5 / j7: their 65-67 ms lag against
one 78-85 ms lead; a per-joint lead would remove most of it). Without lookahead: 167 mrad at 2.0, 338 at 4.0. For the
rally's strokes (table): 36-48 mrad max at 1.5-2.0, 51-66 at 3.0-4.0, p95 20-28. Unmodelled: torque saturation (the
twin shows j3 at its limit from 3.0), any motor-layer rate limit (none seen to 0.35 rad/s), the paddle's load. Above
1.5 rad/s nothing on this arm's tracking is measured: that is section 5.

### 3.3 The commands' acceleration spikes, and a fix

The commanded joint streams carry steps the plan doesn't: p99 50-80 rad/s^2 at cap 2.0, up to 100+ at 3.0-4.0
(single ticks to ~390). Cause: without a feedforward the command leads its plan by LAG_S (85 ms), but a re-plan
branched at now + 50 ms and a re-aim offset started at now -- both already in the command's past, so the command
stepped onto the new path in one tick (re-aims after LAG_S before contact arrived as position steps). Fix
`rally_play.UPDATE_AT_CMD` (default off; what-if `cmdtime=1`): both branch at the command's own path time. It halves
the spikes (cap 2.0, acc 22, 10 seeds: worst joint p99 77 -> 36 rad/s^2, with the lag rule change too 29, near the
vendor servo bound 21-24; cap 3.0: 96 -> 63). Returns 21.8 % (317) -> 20.1 % (314): -1.7, within noise. (The SETTING route glides also step
at their waypoints in the twin, but on the robot they run at Rally.vel = the NEAR cap 0.3: excluded above.)

### 3.4 Distances to the table and the robot's body

Table: the measured paddle stayed >= 16 cm over the table top (rule 12) and >= 10.7 cm from its body (pass line 10)
in every cell; the closest were at cap 4.0. Body: the planner keeps every planned pose 1 cm off the robot's own body,
but the measured arm trails and overshoots: points whose measured arm came within 1 cm of the body / overlapped it:

| cells | points | < 1 cm | overlap |
|---|---|---|---|
| cap <= 2.0, acc 17.4-25, no threshold what-if (base, a25, linkoff 1.5 / 2.0, cmdt, fast) | 1640 | 0 | 0 |
| cap 2.0 with a what-if (ball speed 10 / 12, min lead 0.08, link 2.0) | 560 | 4 | 2 |
| cap 2.5-4.0, acc 22-25 (all 11 cells) | 1320 | 13 | 9 |

No check on the robot watches the measured arm against its own body during a swing (the plan's does; the vendor's
collision detection may trip). This is the self-collision rule: it is not relaxed, and it is the strongest reason to
keep the cap at 2.0 until section 5 is done.

## 4. Proposal

| change | from -> to | where | expected gain (twin) | risk | measure first on the robot |
|---|---|---|---|---|---|
| plan acceleration | 17.4 -> 22 rad/s^2 | `ROPLAY_RALLY_FAST=1` (fast_mode.FAST acc; same as `--acc 22`, robot_play.MAX_PLAY_ACC_RAD_S2) | about +5-6 points at cap 2.0 (15.4 -> 21.8 % same seeds; 20.6 % over all acc-22 cells), ~2 SE | commanded spikes and torque near limits (j3 80-90 %); vendor contact trips | step 2 of section 5 (shadow at 2.0 with acc 22: no trip, tracking) |
| in-swing lag rule only near the table | everywhere -> within 6 cm of the limit (< 18 cm over the table, < 21 cm from the net) | `ROPLAY_RALLY_FAST=1` (rally_play.WATCH_LAG_NEAR_M 0.06) | removes the 18/3405 false stops (1.6 % of balls at acc 22, cap 2.0; 0 in the 389 fast-mode balls) | the floor rule (0.14 m and dropping) and the plan gate's 17 cm stay; an arm that leaves its plan far above the table is no longer stopped there | nothing new (in the shadow / returns stages as today) |
| re-plans / re-aims at the command's time | off -> on | `ROPLAY_RALLY_FAST=1` (rally_play.UPDATE_AT_CMD) | returns unchanged within noise (-1.7, SE 3.2); commanded acceleration p99 77 -> 36 rad/s^2 (all FAST: 29) | a planning change; nothing at the arm but fewer spikes | none (the shadow stage's point logs show the spikes gone) |
| all of FAST together | - | `ROPLAY_RALLY_FAST=1` | cap 2.0: 19.5 % (195 balls, SE 2.8) vs today's 15.4 % (+4.1, ~1.2 SE); 0 in-swing stops; worst p99 acceleration 29 rad/s^2 (today 78); no body approach under 3.9 cm | as the rows above | section 5 step 2 with the flag on |
| fast-ball rule | 6.5 -> 10 m/s | profile `rally.max_safe_ball_speed_ms` (the user's call; not in FAST) | fast-ball refusals 6 % -> 0.5 % of balls (fast vs fastb, 195 / 194 balls); returns 19.5 -> 20.6 % (within noise: most of those balls are then late anyway); sweep-wide 172 of 3093 balls (5.6 %) were refused, every one a 4-5.6 m/s feed | a real fast attack (> 6.5 m/s) gets swung at up to 10 | none for the arm; better: a more robust speed read |
| joint cap | 2.0 stays | profile `speed_caps.rally_top_rad_s` / `HARD_CEILING_RAD_S` | none measured above 2.0 (caps 2.5-4.0: 20.1 % vs 21.3 % at 1.5-2.0) | the measured arm into the robot's body in 9 of 1320 points (0 of 1640 at <= 2.0), j3 at torque limit, j3/j4 over their 3.6 rating at a uniform 4.0 | section 5 steps 3-6, then a new stop test, before any change |
| link-point limit | 1.5 stays (2.0 is the pending question) | profile `operator_link_speed_m_s` | none resolved (link 2.0: 26.5 % vs 27.0; off vs 1.5 over all caps: 20.9 vs 20.4 %) | faster hand near the operator | - |
| plan gate margins, MIN_LEAD, watch WATCH_LAG 0.08 | unchanged | - | none resolved (min lead 0.08: 27.4 vs 27.0) | - | - |

Off-limits files: nothing in `roplay/robot/safety.py`, `motion_gate.py` or `rehearsed.py` stopped a swing, so there is
no threshold there to propose for ping pong. On the way to a higher cap the numbers that stand in the way (not
changed here) are the rehearsal gap's tracking table `roplay/sim/gate.py TRACK_ERR_MEASURED` (fails closed above 1.5
rad/s), the stop-test evidence `speed_caps.measured_stops` (fastest 2.0) and the code ceiling `HARD_CEILING_RAD_S` 2.0:
all need section 5's measurements first, then the user's change.

## 5. Robot protocol: the in-air tracking ramp (10 minutes, before any real swing above 1.5)

Goal: measure the real arm's tracking error (measured joints vs the plan, lookahead on) and its stops at 2.0 and
above, with nothing in reach: arm only, no paddle, no ball (step 2's shadow strokes are planned for the session's
table, so the table stays where `setup` found it; nothing is fed). The twin's answer depends on it
(section 3: the lag model is a linear fit from <= 0.35 rad/s data; above 1.5 rad/s nothing on this arm is measured).

Who and where: the user at the hardware e-stop, the console page open (dead-man), nobody else within 3 m, nothing the
right arm can reach within 1.5 m (the paddle off, the gripper closed empty), `ROPLAY_OPERATOR_ONLY=1`, the vendor's
contact detection on at MEDIUM (`python -m roplay.runtime.g2.vendor_safety on`) and the trip watch on (unset
`ROPLAY_PICK_TRIP`). Code: the Thor's deployed branch (nothing from pp-speed is needed for steps 1-3).

| step | min | what | command | pass (go on) | predicted (this doc, SO+dead-time model, 78 ms lead) |
|---|---|---|---|---|---|
| 0 | 1 | stance + zero check | arm at the stop test's start pose (elbow bent, j4 ~ -1.2, j1 mid-range) | joints read, no faults | - |
| 1 | 1.5 | 2.0 again, with tracking | `python3 stop_test.py --ramp --cap 2.0 --joints 1,4 --track --lookahead`, type `RAMP 2.00 EMPTY` | every stop <= 0.4 s, speed_ramp_check PASS, tracking vs plan <= 40 mrad | j1 19, j4 3 mrad |
| 2 | 2 | real stroke shapes, in the air | `ROPLAY_OPERATOR_ONLY=1 python scripts/play_rally_robot.py shadow --cap 1.5 --points 3 --session latest`, then `--cap 2.0 --acc 22 --points 3` (add `ROPLAY_RALLY_FAST=1` if pp-speed is deployed); afterwards `python scripts/play_rally_robot.py points <run>` | no refusal / trip; worst joint vs plan (lag-compensated) <= 60 mrad, in `points_analysis.json` | strokes: max 36 (1.5) / 48 mrad (2.0), p95 ~23 |
| 3 | 1.5 | 2.5 | `stop_test.py --ramp --cap 2.5 --joints 1,4 --track --lookahead`, `RAMP 2.50 EMPTY` (swing +-0.249 rad) | as step 1 | j1 17, j4 3 mrad |
| 4 | 1.5 | 3.0 | `--cap 3.0 --joints 1,4` (+-0.358 rad) | as step 1 | j1 18, j4 3 mrad |
| 5 | 1.5 | 3.5 | `--cap 3.5 --joints 1,4` (+-0.488 rad; j4 rated 3.6) | as step 1, <= 45 mrad | j1 16, j4 3 mrad |
| 6 | 1 | 4.0, wrist | `--cap 4.0 --joints 5` (+-0.637 rad; j5-7 rated 4.7; the hand travels far: 1 m clear) | as step 1, <= 70 mrad | j5 51 mrad (its 65 ms lag vs the 78 ms lead) |

The predictions are the linear model's; the steps exist because it was fitted at <= 0.35 rad/s. A measured error well
over the prediction at 2.5+ (torque saturation, a motor-layer rate limit) is the answer the twin cannot give: it caps
the joint speed regardless of what the twin says. A uniform per-joint lead (78 ms) costs most at the wrist; RealG2's
lead adaptation should be checked per joint in these logs.

Stop at the first of these (console STOP, or the e-stop if anything is unexpected), and do not go to the next step:
- any vendor fault, contact trip, watchdog, RealG2 refusal or motion-gate close the operator didn't press;
- a stop slower than 0.4 s, or stop_test / speed_ramp_check FAIL (stop travel over its allowance);
- tracking error vs the plan (lookahead on) over the step's pass number, or over twice the prediction for that step;
- a measured joint speed above the step's cap + 0.5 rad/s (overshoot), or the arm still moving 0.3 s after a stop;
- a knock, buzz or visible vibration; anyone entering 3 m.

Afterwards (not in the 10 minutes, the user's call): enter each passing step's worst `[cap, stop m, stop s]` from
`scripts/speed_ramp_check.py` in `speed_caps.measured_stops`, add the measured tracking points to
`roplay/sim/gate.py TRACK_ERR_MEASURED` (the rehearsal gap's fail-closed table: today 1.5 rad/s is its last point), and
only then raise `HARD_CEILING_RAD_S` / `g2math.HARD_CEILING` and `speed_caps.rally_top_rad_s` in one change. Step 2's
shadow at 2.0 is allowed today (rally_top 2.0); above 2.0 shadow needs those three first.

## 6. What changed on the branch

- `roplay/rally/fast_mode.py`: `ROPLAY_RALLY_FAST=1` (rally only, default off: plan acc 22 unless `--acc` is given,
  WATCH_LAG_NEAR_M 0.06, UPDATE_AT_CMD on;
  never a cap, link limit, person / body rule or profile number) and `ROPLAY_PP_RELAX` (twin-only what-ifs, refused on
  the robot; person reach and body gap are not keys).
- `roplay/rally/rally_play.py`: `WATCH_LAG_NEAR_M` (None = today), `UPDATE_AT_CMD` (False = today), both module
  switches.
- `scripts/play_rally_robot.py`: reads both switches; twin what-if caps above the evidence only with
  `ROPLAY_PP_RELAX=cap_whatif=1` on `--twin`; point logs gain the planner / re-aim notes, the twin truth per point.
- `roplay/rally/point_log.py`: optional per-tick torques and phase (twin).
- `scripts/analysis/pp_speed_sweep.py`, `scripts/analysis/pp_speed_table.py`; `tests/test_rally_fast_mode.py`.

## 7. Reproduce

    PYTHONPATH=. .venv/bin/python scripts/analysis/pp_speed_sweep.py --root OUT --cells base_c2.0 base_c2.0_a22 \
        fast_c2.0_a22 linkoff_c3.0_a22 ... --seeds 2 7 11 --points 40 --workers 2
    PYTHONPATH=. .venv/bin/python scripts/analysis/pp_speed_table.py OUT --md --json OUT/all.json

Run data (Mac, not committed): `/private/tmp/claude-501/s/651001242179/scratchpad/pps/sweep/<cell>/s<seed>/`.
