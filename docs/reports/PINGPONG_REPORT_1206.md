# Ping pong run 2 (2026-12-06): robot-day readiness + P2 levers -- twin + offline only

Branch `pingpong`, not pushed. **Nothing touched the robot**: no ssh / scp, no hardware, no motion. The robot
profile's `control:` block (0.3 rad/s) is unchanged; speeds above 0.3 rad/s appear only as labelled twin
parameters (`rally_eval.py --cap`, `rally_lowcap_safety.py --cap`). No shared safety code changed
(`roplay/robot/safety.py`, `motion_gate.py`, `real_g2.py`, gate code, `roplay/rally/safety_gate.py`); no
config / CLAUDE.md / permission edits. Goals are named P1 / P2 / P3 (the old report's headlines renamed too).
Rally tests: **129 passed** (`MUJOCO_GL=egl pytest -q tests/test_rally_*.py`; 125 at the start of the run).

## Headlines

| goal / stage | result (twin / synthetic only) |
|---|---|
| **P1** block called-zone topspin drives at 0.3 rad/s, >= 60% of 30, 0 faults | **met, at the line for DeepMind**: attack 65.6% (59/90), DeepMind 60.0% (54/90), 0 faults, with the backhand block set moved off joint 2's limit. The fix costs ~8 points on the attack mix (73.3% before, backhand 24 -> 20 of 30). |
| **P2** the twin returns >= 50% of a gentle feed at 1.0 rad/s, with the safety case | **met in the twin: 55.6%** (50/90; seeds 67 / 63 / 37%, 0 faults) from 28.9%, with two levers that need no new hardware: a ready pose chosen from where the strokes' backswings are, and the `dm` spin prior. DeepMind shots 46.7% (from 30.0%). Safety case below: 0 faults, stops measured in the twin (3-4 cm from 1.1-1.25 m/s); the stop distance on the robot depends on its unmeasured braking (2.5 cm at 25 rad/s^2, 12 cm at 5; the R1 kit's twin arm without feedforward brakes at only 3.6). Seed 11 is at 37%: the 50% is not robust across seeds. |
| P3 five-shot rallies at that cap | reached in the twin as what-ifs (longest rally 8 with the net eye's noise, 7 with net eye + 60 fps); 5 with the real levers only. |
| 1. Route-in clearance >= 14 cm | **done**: every glide route (tuck -> ready -> zones -> ready -> tuck) plans >= 17 cm and measures >= 17.1 cm in the twin (was 4.6-5 cm); `glide --twin`, the R1 kit and a test (fails < 14 cm) check it; the way back is checked. |
| 2. Backhand block pose off joint 2's limit | **done**: the push stroke (run-up to 1.5x follow-through) keeps 0.05 rad from every limit; R1 arm dry-run 27 moves, 0 refused (was 21, 6 refused). |
| 3. P2 levers | ready pose +11 pts, `dm` prior +7, both together +27 (55.6%); what-ifs: net-eye noise +9, 60 fps +9 (alone); ready + `dm` + net eye 61%, + 60 fps 64%. |
| 4. Ball eye robustness | full-res far crops (default) and colour blobs (opt-in, still balls) as fallbacks. Held-out synthetic set: cold start **+2.8 pts right beyond 2.5 m (97.3 vs 94.5%), same wrong rate**; on whole flights equal to the plain net (95.8 / 1.0% vs 95.6 / 1.0%) -- the colour fallback made flights worse (3.2% wrong) and is off in play; with it, still balls are found in every R1 hold (the net alone missed 1-2.5 m). **Cost**: a full-res decode (18 ms a pair on this CPU) whenever nothing pairs -- the R1 eyes step's track p90 27 ms vs the 25 ms bar (colour 7.8), and 26 ms median on a mostly ball-less recording; needs the Thor's hardware JPEG decode before it is the default. TensorRT 11 fp16: 0.53 ms whole frame / 0.07 ms window on this GPU (torch fp16 1.9 / 0.53). |
| 5. Robot-day dry-run | **`scripts/robot_day_pingpong.py --twin`: 9 of 10 steps PASS**; rubber fails its known 1-2 measurement lines in the twin (as on 12-05) -- check -> 0b -> eye replay -> latency -> R1 eyes -> paddle -> glide -> R1 table / rubber / arm (incl. braking); every arm command within 0.3 rad/s (`cap_check` on the arm log). |

## Stage 1 -- route-in clearance (runbook 14 cm)

Files: `roplay/rally/routine.py` (`route`, `route_home`, `leg`, `body_gap`, the search), `roplay/rally/toolbox.py`
(`rest()` tucks by `route_home`), `scripts/play_rally_robot.py` (glide: `route_clearance` + `back_to_tuck` lines,
`route_table_distance_m` 0.14), `scripts/rally_r1_kit.py` (`route_in_clearance` in rubber / arm), `tests/test_rally_route.py`
(5 tests), `scripts/analysis/route_clearance_probe.py`.

What changed: every glide route is now planned so each straight joint-space leg keeps the paddle's corners
`ROUTE_CLEAR_M` = 17 cm (14 + 2 cm table-fit + 1 cm tracking) from the table's body (or no closer than its own
endpoints, if a target sits closer, e.g. a lowered set pose), passes the rally gate, keeps 1 cm from the robot's
own body (IK's body model) and keeps every via pose inside the robot's position rules (incl. the coupled
|j6|+|j7| <= 1.92 with 0.01 margin). Search order: straight -> one joint-space via (cheapest first) -> a
Cartesian blade path (rise, out behind the end line, across, in; IK'd every few cm, shortcut) -> the joints in
three groups. The way back (`route_home`) is the way in, reversed (every check is symmetric).

| route (twin) | before (closest corner to the table's body) | after (planned / measured) |
|---|---|---|
| tuck -> ready | 5.0 cm (rally stand), refused by the gate at the twin stand | 17.1 / 17.1 cm; 16.4 s at 0.3 rad/s (was ~6 s) |
| ready -> tuck | 5.0 cm (straight line) | 17.1 cm (`route_home`) |
| middle -> backhand zone | 11.2 cm | >= 17 cm |
| R1 rubber / arm kit routes | 4.6 cm | 17.9 cm (`route_in_clearance` 0.179) |

- Verified (twin): `play_rally_robot.py glide --twin` ALL PASS with min route distance 0.171; the R1 arm and rubber
  dry-runs PASS `route_in_clearance`; `test_routes_in_and_back_keep_14cm_from_the_table` (both stands; planned at
  5 mm steps and measured every tick; also asserts the straight line is < 14 cm so the test can fail).
- Found and fixed later in the run: a route search refused every route from a pose where the arm was already
  < 1 cm from the body in the IK's model (a 60 fps twin run stopped the arm at -13 mm after a swing; 220 rallies
  then aborted "no arm pose on the way to the middle zone" -- safe, but the robot would have been stuck). A route
  may now leave such a pose but never come closer than its ends (`test_route_leaves_a_pose_already_near_the_body...`).
  Re-run after the fix: 0 such aborts. **Open finding**: a swing can end with the arm at -13 mm in the IK's body
  model (swing paths check joint limits and the table / net, not the body model along the path). The twin's
  physics showed no contact and the IK model is conservative, but this should be looked at before faster swings.
- Needs the robot: the real routes' clearance with the fitted table (the glide step prints it), and the route's
  time (16 s tuck -> ready) is acceptable or not.

## Stage 2 -- backhand block pose off joint 2's limit; P1 matrix

Files: `roplay/rally/block.py` (`stroke_in_limits`, `SET_JOINT_MARGIN` 0.05, `Y_PULLS`, `_BEST_PULL`),
`tests/test_rally_block.py` (every zone's push stroke keeps the margin), `scripts/analysis/block_set_margins.py`,
`scripts/analysis/p1_variant.py` (rule variants for the study).

The rule: a block set is accepted only if the whole push stroke (set -> hit -> 1.5x the follow-through) keeps
0.05 rad from every joint's safe range and the coupled limits. If the zone's own y has no such set, the contact
point moves toward the middle by 5 / 10 / 15 cm and the best-scored of those is kept. At the rally stand the
backhand's stroke margin goes from -0.015 rad (past joint 2's limit at the follow-through) to +0.065; in the R1 kit
the backhand point moves y 0.70 -> 0.65 m.

P1 (twin, 0.3 rad/s = the robot's profile, published contact, 3 seeds x 30, 0 faults in every row):

| rule | attack mix | by zone (mid / fore / back of 30) | DeepMind (aimed) | by zone |
|---|---|---|---|---|
| 12-05 rule (q_set only; stroke ends on the limit) | 73.3% | -- / -- / 24 | 63% (12-05) | |
| margin 0.02 rad, 1.0x follow-through | 72.2% | -- / -- / 23 | not run | |
| margin 0.05, best of pulls for every zone | 71.1% | 21 / 20 / 24 | 52.2% | 19 / 13 / 16 |
| **margin 0.05, pulls only where the zone's own y has no set (final)** | **65.6%** (seeds 67 / 67 / 63) | 21 / 21 / 20 | **60.0%** (seeds 47 / 63 / 70) | 19 / 19 / 19 |

Paddle peak 0.41 m/s; min table clearance 17 cm. Binomial noise at 90 balls is about +-5 pts. The "best of pulls"
variant scores sets with the attack model's prior, which re-picked the forehand set and lost on DeepMind shots;
kept the simpler rule. The 0.02 rad variant would recover the attack points but leaves 1 cm-scale margin on a real
arm whose overshoot is unmeasured -- the R1 arm step measures it; revisit then.

- R1 arm dry-run (twin): 27 moves done, 0 refused by the gate (before: 21 done, 6 refused: "push passes a joint limit").
- Needs the robot: the real push near the limit (R1 arm step), the rubber (fast drives are the weak class).

## Stage 3 -- P2 levers at 1.0 rad/s (twin parameter)

Files: `scripts/rally_eval.py` (`--ready`, `--spin-prior`, `--eye`, `--camera-hz`, `--lc-stand`), `roplay/rally/rally_play.py`
(`make_predictor` reads `rally.spin_prior_kind`), `scripts/analysis/lowcap_ready.py` (ready-pose study),
the pick: `docs/research/ping_pong_run2_1206/ready_p2_c1.0.json` (run with `out/ping_pong/p2_1206/ready_c1.0.json`, the same
file), `scripts/rally_lowcap_safety.py` (`--ready`, `--spin-prior`). Every run's aggregate line:
`docs/research/ping_pong_run2_1206/matrix_summaries.json`.

**The ready pose.** With *perfect* prediction (the true flight), only 14% of the low-cap strokes reach their backswing
pose in time from the default ready pose (median slack -0.26 s): the arm spends the flight getting there. The study
plans every stroke of 60 gentle balls on the true flight, collects the backswing poses and picks the candidate
(among those poses, admissible: gate with the swing margin, position rules) that most strokes reach in time:
51% (median slack 0.0 s). Blade at (-1.349, -0.026, 0.279) vs default (-1.432, 0.049, 0.341) in the table frame:
8 cm further in, 7 cm toward the robot's right, 6 cm lower (cleared by the gate with the swing margin and the
position rules when loaded; the routes to it keep their 17 cm).

**Results** (gentle feed unless noted, published contact, 3 seeds x 30 balls; every row **0 faults**; "abort" =
a rally ended by the measured-paddle watch's smooth stop, "paddle 17 cm over the table and dropping": the
safety layer working, counted as not returned):

| run (cap) | returned | seeds | aborts | paddle peak m/s | contact speed med / max | longest rally |
|---|---|---|---|---|---|---|
| base (1.0) | 28.9% | 37 / 30 / 20 | 0 | 1.76 | 1.34 / 1.56 | 3 |
| `dm` spin prior (1.0) | 35.6% | 43 / 40 / 23 | 0 | 1.86 | 1.34 / 1.58 | 2 |
| ready pose (1.0) | 40.0% | 43 / 43 / 33 | 6 | 1.72 | 1.34 / 1.62 | 3 |
| **ready + `dm` (1.0) -- the P2 configuration** | **55.6%** | 67 / 63 / 37 | 2 | 1.75 | 1.32 / 1.63 | 5 |
| what-if: net-eye noise (1.0) | 37.8% | 33 / 37 / 43 | 0 | 1.75 | 1.35 / 1.56 | 5 |
| what-if: 60 fps (1.0) | 37.8% | 37 / 40 / 37 | 0 | 1.72 | 1.34 / 1.56 | 4 |
| what-if: ready + `dm` + net eye (1.0) | 61.1% | 70 / 60 / 53 | 0 | 1.85 | 1.34 / 1.62 | 8 |
| what-if: ready + `dm` + net eye + 60 fps (1.0) | 64.4% | 63 / 73 / 57 | 1 | 1.82 | 1.37 / 1.70 | 7 |

The full matrix (P2 configuration vs base; 0.3 = the robot's own profile, no override; 0.6 / 1.0 twin parameters):

| cap | gentle: base -> P2 config | DeepMind: base -> P2 config | P2 config: paddle peak / contact speed | faults |
|---|---|---|---|---|
| 0.3 (profile) | 3.3% -> 20.0% | 6.7% -> 26.7% | 0.14 m/s / held paddle (no swing) | 0 |
| 0.6 (twin) | 3.3% -> 21.1% | 5.6% -> 27.8% | 0.96 / 0.92 max (few swings) | 0 |
| 1.0 (twin) | 28.9% -> **55.6%** | 30.0% -> 46.7% | 1.75 / 1.32 median | 0 |

At 0.3 and 0.6 the low-cap stroke still plans (almost) no swings; the gain there is the ready pose putting the held
paddle where more gentle balls bounce off it back over the net. The 0.6 safety run found no stroke to stop from in
20 balls. The 60 fps and net-eye rows are what-ifs: the net-eye row uses the noise model measured for the net on
synthetic footage (sigma0 3 mm + 1.3 mm/m^2 vs colour 4 + 3), not the net itself in the loop.

**Safety case at 1.0 rad/s, P2 configuration** (`rally_lowcap_safety.py --cap 1.0 --ready ... --spin-prior dm`, 20 balls,
61 accepted stroke plans):

| assumed braking | stop time at plan speed | blade stop distance max / p90 | strokes breaking the gate / gate + 5 cm | worst table clearance |
|---|---|---|---|---|
| 25 rad/s^2 | 37 ms | 2.5 / 2.0 cm | 0 / 0 | 17.1 cm |
| 10 rad/s^2 | 93 ms | 6.2 / 5.0 cm | 0 / 0 | 17.1 cm |
| 5 rad/s^2 | 186 ms | 12.3 / 9.9 cm | 0 / 1 | 16.7 cm |
| 2 rad/s^2 | 465 ms | 30.8 / 25.1 cm | 0 / 2 | 16.5 cm |

- Measured stops in the twin (rally's smooth stop at 25 rad/s^2 with the feedforward): 8 stop words and 8 person
  points injected at 1.12-1.25 m/s blade speed: all aborted smoothly, still in 40-50 ms, blade 2.9-3.9 cm past the
  trigger, 0 faults. Reach: farthest paddle corner 0.94 m from the shoulder vs the 1.1 m person rule (16 cm margin).
  Play: min paddle-over-table 17 cm, net 1.14 m.
- **But the R1 arm step's twin stop (no feedforward in the stop) is slower**: from 0.3 rad/s, still in 340-360 ms,
  blade 44 mm, measured deceleration 3.6 rad/s^2 for a commanded 25 -- between the 5 and 2 rad/s^2 rows above
  (12-31 cm at 1.0 rad/s). Which model is closer to the G2 is unknown: the robot's braking (R1 arm step, now
  measured there) decides which row applies.
- Unchanged from 12-05 and still the user's call before any test above 0.3 rad/s: at 1.0 rad/s the blade travels
  93 cm inside the stage 1-2 person-watch 0.5 s silence timeout (needs <= 0.2 s), and the braking question above.
  Both are safety-layer settings; written up, not changed.
- Needs the robot: braking, lag, the real eye noise, table / rubber; any cap above 0.3 is the user's decision.

## Stage 4 -- ball eye robustness

Files: `roplay/rally/ball_eye.py` (new: `RobustBallDetector`), `roplay/rally/stereo.py` (the `find_ex` hook gets the raw
frames + prediction; `_pair`; staged fallback passes through the same gates), `scripts/ball_eye_eval.py` (variants,
`--dets`, full-res decode timing, `replay` runs robust too), `scripts/ball_eye_trt.py` (new: ONNX / TensorRT),
`scripts/rally_r1_kit.py` (`--detector robust` / `robust+still`), `tests/test_rally_ball_eye.py` (+2 tests).

What it does (the tracker's pairing, range / size / play-volume / prediction gates decide as before; no fallback
runs while a ball is tracked faster than 1 m/s -- a tracked ball the net loses is nearly always hidden):
- **far half** (default on): when the 1/2-res pass pairs nothing, the far region (table-frame box beyond 2.3 m from
  the head, projected per view) is cut from the full-resolution frame and the net runs on it at scale 1 (2x the
  pixels); for a slow ball > 2.5 m away whose 1/2-res window found nothing, a 256 px full-res window around it.
- **still balls** (opt-in, `colour="fallback"` / `--detector robust+still`): the colour blobs as extra candidates,
  tried before the far crop.

How it got there (the evaluation changed the design twice):
1. First version: far crop on every whole-frame search, far window first while tracking, colour fallback -> no
   gain on cold starts, worse on flights, 3x the time.
2. Far crop and far window as fallbacks only -> cold start better (below), flights still worse.
3. Ablation on flights: **the colour fallback is what hurts** (wrong fixes 1.0% -> 3.2%: with the ball hidden or
   absent it pairs strays); the far fallback alone is neutral on flights and keeps the cold-start gain. Final
   default: far only; colour only where the ball is still.

Held-out synthetic set, `d3` (240 stereo pairs, cold start, orange + white, 0.5-16 ms exposures):

| detector | found & right (< 10 cm) | wrong fix | 2.5-3.5 m: right / wrong | median error | ms a pair (median, loaded laptop) |
|---|---|---|---|---|---|
| colour | 78.1% | 15.8% | 75.0% / 22.5% | 19.8 mm | 12.4 |
| net + ncc (before) | 94.6% | 2.3% | 94.5% / 1.4% | 7.7 mm | 12.8-13.7 |
| far crop every search (first version) | 94.6% | 3.2% | 95.9% / 2.7% | 8.8 mm | 40.6 |
| **robust = far fallback (final default)** | **95.5%** | **2.3%** | **97.3% / 1.4%** | 7.8 mm | 13.8 |
| colour fallback alone | 94.6% | 2.3% | 94.5% / 1.4% | 7.7 mm | 11.6 |
| robust + still (far + colour fallbacks) | 95.5% | 2.3% | 97.3% / 1.4% | 7.8 mm | 12.9 |

Whole DeepMind flights tracked at 30 Hz (`seq`, 40 flights, ~780 visible frames; the colour detector's rows are
orange balls only):

| detector | found | wrong | 2.5-3.5 m found / wrong | ms med / p90 |
|---|---|---|---|---|
| colour | 80.2% | 16.4% | 74.5% / 21.6% | 9.2 / 14.6 |
| net + ncc (before) | 95.6% | 1.0% | 72.1% / 3.5% | 10.5 / 15.2 |
| far window first + colour (first version) | 89.8% | 5.7% | 65.1% / 11.6% | 13.9 / 40.0 |
| far + colour fallbacks, staged | 90.7% | 5.8% | 70.9% / 11.6% | 10.9 / 35.2 |
| same, no fallback while tracked in flight | 92.9% | 3.2% | 68.6% / 10.5% | 10.6 / 32.0 |
| colour fallback alone (in-flight off) | 92.8% | 3.2% | 68.6% / 10.5% | 10.1 / 17.9 |
| **robust = far fallback alone (final default)** | **95.8%** | **1.0%** | 72.1% / 3.5% | 10.4 / 30.7 |

So on flights the final robust eye equals the plain net within noise (its far gain is a cold-start gain, i.e. the
first fix on a ball at the far end); the cost is the p90 (a full-res decode on pairs where nothing paired, e.g.
when the ball is out of view).

Still ball, R1 `eyes` step on the twin (holds at 1.0 ... 4.0 m, 3 s each, then a slow carry):

| detector | holds <= 3.5 m with >= 90% of frames | track ms p90 | step |
|---|---|---|---|
| colour (the R1 default) | 5/5 | 7.8 (walk run) | ALL PASS |
| net (12-05) | fails at 1-2.5 m | | FAIL |
| first version (far every search + colour) | 5/5 | 33.3 | FAIL (time) |
| far + colour fallbacks, unstaged | 5/5 | 50.5 (machine loaded) | FAIL (time) |
| **robust + still (staged)** | 5/5 | 27.0 (seq eval sharing the GPU) | FAIL (time, 2 ms over) |

The colour tracker passes everything in the twin's plain render (its best case), which is why it stays the R1
default; the net's value is on real backgrounds, where colour had 16% wrong fixes on synthetic footage.

**Latency.** This laptop (RTX 5090 Laptop, CPU loaded by the eval runs): JPEG decode at 1/2 8.6 ms a pair, full-res
18.4 ms a pair; net (torch fp16, batch 2) 9.4 ms whole frame incl. transfers, 2.9 ms window; colour 4.8 ms.
ONNX export matches torch to 1e-5; TensorRT 11.5 fp16 engines (built from an fp16 ONNX: TensorRT 11 has no FP16
builder flag) match torch's heatmap to 0.004:

| input (batch 2) | torch fp16 | TensorRT fp16 | engine build |
|---|---|---|---|
| whole frame 768 x 960 | 1.91 ms | **0.53 ms** | 3.5 s |
| window 256 x 256 | 0.53 ms | **0.07 ms** | 2.9 s |
| far crop 512 x 1024 | 1.40 ms | **0.34 ms** | 3.1 s |

**Thor estimate (assumed, not measured):** Thor's GPU has roughly 1/3 of this laptop GPU's memory bandwidth
(273 vs 896 GB/s) and a smaller GPU; for this small, bandwidth-bound net expect 3-6x slower -> whole frame ~2-3 ms,
window ~0.3-0.5 ms in TensorRT. The CPU side dominates: a 1/2-res decode of both views ~10-14 ms on its Arm cores
(this laptop 8.6), full-res ~25-30 ms. So tracking ~13-18 ms a pair (inside the 25 ms R1 bar) and the robust
eye's far fallback ~+25 ms on a pair where nothing paired -- too slow on CPU decode. **Use the Thor's hardware
JPEG decoder (nvJPEG / NVJPG) before turning the far fallback on**; then ~3-5 ms a full-res pair. Measured on robot
day by the walk's `eye_latency` step (protocol step 6).

- Verified: synthetic tables above, twin R1 eyes, unit tests for both fallbacks (still ball found only through the
  colour stage; far crop's full-res finds mapped back to the frame, then the far window while tracking).
- Assumed: synthetic-to-real transfer (the main risk, as 12-05), Thor timings.
- Recommendation: the rally default stays the colour tracker until real footage; on robot day run the replay (colour /
  net / robust) on the 0b recording -- the walk does this. In play use `robust` (far fallback only); `robust+still`
  (with the colour fallback) only for still-ball measurements (R1 eye holds, static marks).
- Install: `tensorrt-cu12` 11.5.0.63 (+ `tensorrt_cu12_bindings`, `tensorrt_cu12_libs`) via `uv pip install` into
  `~/roplay_agents/.venv`; `onnx` / `onnxruntime` were already there.

## Stage 5 -- the robot-day walk (twin dry-run)

Files: `scripts/robot_day_pingpong.py` (new), `scripts/rally_r1_kit.py` (braking moves + `arm_brake` line,
`brake_metrics`), `docs/research/ping_pong_r1_protocol.md` (P names, the walk, braking, robust eye),
`docs/research/ping_pong_ball_eye.md` (replay runs robust; the walk runs it).

The walk runs each existing step as its own process (it sends no arm command itself), prints PASS / FAIL and the
run dir per step, and writes `$ROPLAY_DATA/ping_pong/<time>_robot_day/summary.json`. Motion steps (glide, rubber,
arm) run only after `glide` passed and ask first (console page, START, everyone > 2 m); `check` failing stops the
walk; `--from` / `--only` resume. After a motion step with an arm log it checks every commanded joint step
(`cap_check`).

Twin dry-run (`MUJOCO_GL=egl ROPLAY_DATA=out/rp_data python scripts/robot_day_pingpong.py --twin`):

| step | what | twin result | data (under `$ROPLAY_DATA/ping_pong/`) |
|---|---|---|---|
| check | 0a: every source, stereo lens saved | PASS | `<t>_check/` (stereo_calib.json) |
| sensors | 0b: guided recording (15 + 8 s in the twin) | PASS (track p90 11.7 ms) | `<t>_sensors/` (stereo/, table.json, joints.json) |
| eye_replay | colour / net / robust over that recording | PASS (runs; read by a person: 12 flights each, fit rms 9 / 17 / 14 mm, 8 / 9 / 26 ms median; robust here = an earlier version with the colour fallback on) | `<t>_sensors/ball_eye_replay.json` |
| eye_latency | protocol step 6 | PASS (net 11.2 ms p90 whole frame, 3.4 ms window) | `<t>_eye_latency.json` |
| r1_eyes | still ball 1-4 m (colour) | PASS (5/5 holds, p90 7.8 ms) | `<t>_r1_eyes/` |
| paddle | 1a: model vs tape | PASS | `<t>_paddle/` |
| glide | 1b: 0.3 rad/s, stops tested | PASS (stop word / person / gate refusal; route 17.1 cm; back to tuck) | `<t>_glide/` |
| r1_table | table bounce | PASS (e(2.45) 0.944, mu 0.17, fit 2.0 mm) | `<t>_r1_table/`, `ball_params_r1.json` |
| r1_rubber | rubber (tosses at the held paddle) | **FAIL**: 20 twin tosses gave 2 usable impacts. Re-run with 40 (now the walk's twin default): e(3) 0.819 vs 0.818, face check -1.6 mm, grip 0.80 vs 0.819; still 2 lines short (10 of 12 impacts, vt residual 0.46 vs 0.4), as on 12-05 | `<t>_r1_rubber/` |
| r1_arm | lag, pushes, sweeps, braking | PASS (27 moves, 0 refused; lag 55 ms; camera stamp -1.4 vs 0 ms; braking 6 stops; **cap_check max 0.294 rad/s**) | `<t>_r1_arm/` (arm_log.npz, moves.json) |

Walk summary: `out/rp_data/ping_pong/20261206_022807_robot_day/summary.json` (twin run, not committed: out/ is scratch).

**Braking (new in the R1 arm step):** 2 sweeps per zone stopped half-way by the stop word, sent into the rally's own
reflex (the path a typed `stop` takes), so the rally's existing smooth stop runs (nothing bypassed). From the logged
joints: time until every joint < 0.02 rad/s, blade travel after the stop word, peak measured deceleration,
overshoot. Pass line: still within 500 ms, blade <= 50 mm (swing.FAST_MARGIN). Twin (two runs): 6 stops each from 0.30 rad/s,
still in <= 340-360 ms, blade <= 44 mm, 3.6 rad/s^2 measured, overshoot <= 6.3 mrad. The twin's 55 ms soft joint controller
sets these; the robot's numbers replace them.

- Needs the robot: everything in this stage is the robot-day procedure; only its logic and data paths are verified.

## Installs

- `tensorrt-cu12==11.5.0.63` (pulls `tensorrt_cu12_bindings`, `tensorrt_cu12_libs`), via
  `~/.local/bin/uv pip install --python ~/roplay_agents/.venv/bin/python tensorrt-cu12`. Used only by
  `scripts/ball_eye_trt.py`; nothing imports it at runtime.

## Verified vs assumed

- Verified in the twin / offline: every number in the tables; route clearances (planned and measured); 0 faults in
  every P1 / P2 run; the stops in the twin; the walk's logic.
- Assumed: the twin's table / rubber / air (published), the arm's lag and braking (twin model), eye noise (synthetic),
  the Thor's timing (estimate), the person-watch latency.

## What needs the robot

1. The walk: check -> 0b -> eye replay / latency -> R1 eyes -> paddle -> glide -> R1 table / rubber / arm (now with braking).
2. With R1's numbers: re-run P1 and P2 (`rally_eval.py --params ball_params_r1.json`), and the safety table at the
   measured braking.
3. The cap decision above 0.3 rad/s (user): braking row + the person-watch timeout (<= 0.2 s at 1.0 rad/s).

## Next steps

- P2 robustness: seed 11 sits at 37%; a second ready-pose family (the study's 2nd / 3rd candidates) or a
  per-feed ready pose; the 6 -> 2 back-to-ready aborts suggest the pick is close to the measured-paddle watch's edge.
- P2 levers that need data: the eye (real noise), 60 fps (ask the GDK), the measured table / rubber.
- Ball eye: nvJPEG decode on the Thor before the far fallback; fine-tune on real frames if the replay disappoints.
- The swing-end body-gap finding (stage 1): check swing paths against the IK's body model.
- P1: the 0.02 rad stroke margin (72%) once the real push overshoot is measured.
