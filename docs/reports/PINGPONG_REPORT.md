# Ping pong overnight report (2026-12-05) -- twin + offline only

Branch `pingpong`, not pushed. **Nothing touched the robot**: no ssh, no hardware, no motion. The robot
profile's `control:` block (0.3 rad/s) and every shared safety layer (`roplay/robot/safety.py`,
`motion_gate.py`, `real_g2.py`, gate code, `rally/safety_gate.py`) are unchanged; speeds above 0.3 rad/s
appear only as labelled twin parameters. Rally tests: **121 passed** (`MUJOCO_GL=egl pytest tests/test_rally_*.py`, merged branch; 96 before tonight, 25 new).

Work was split: stage 1 (ball eye) in this session; stages 2, 3, 4(+5) in three parallel worktree
branches, merged here. A usage limit stopped all four sessions for ~3 h mid-night; each resumed where
it stopped.

## Headlines

| goal | where it stands after tonight (twin / synthetic only) |
|---|---|
| **P1** block a called-zone topspin drive at 0.3 rad/s, >= 60% of 30, 0 faults | **met in the twin, no margin gained tonight**: attack mix 73% (fast drives 56%), DeepMind hits aimed at the zone 63% (one seed 53%), 0 faults. The remaining lever is our paddle's rubber (robot-day R1). |
| **P2** the twin returns >= 50% of a gentle feed at 1.0 rad/s, with the safety case | **not met: 31%** (gentle) / 31% (DeepMind) with the new low-cap stroke, from 3-7% with today's planner (held-paddle bounces only). The safety case at 1.0 rad/s is written up below, and two decisions are needed before any faster test (braking, watch timeout). |
| P3 five-shot rallies at that cap | not reached (longest twin rally at 1.0 rad/s: 4) |
| Biggest gap: real ball detection | **built and measured on synthetic footage**: a learned two-frame detector + stereo refinement finds 96% of in-flight frames with 1% wrong fixes (colour tracker: 80% / 16%) on held-out backgrounds incl. snap_1205. On real frames it is untested; a 20-minute robot-day protocol is ready. |
| Predictor < 5 ms a frame | **done: 1.1 ms** (22 before), bit-identical outputs. |
| R1 measurement kit | **ready**: four steps with twin dry-runs, PASS/FAIL summaries, one-page protocol. The paddle-rubber grip fit is weak (3 of 4 steps pass their dry-run). |

## Stage 1 -- the robot-side ball eye

Detail: `docs/research/ping_pong_ball_eye.md` (camera choice, all tables, robot-day protocol).

**Camera:** the **head stereo pair** (`kHeadLeftStereo` / `kHeadRightStereo`: 1920x1536 JPEG, 30 fps,
5.98 cm baseline from the factory extrinsics, unchanged between the 11-28 and 12-05 dumps), every pair,
decoded at 1/2 (960x768). The head RGB-D (640x400, fx 305) shows a ball at 3 m as ~4 px and its active depth
doesn't resolve a moving 4 cm ball: keep it for the table pose and the person watch. The **stereo lens is
still unread** (the 12-05 snapshot again has only head colour / depth / wrist intrinsics); everything
assumes fx 1100 px. 30 fps is what the streams publish; ask the GDK about 60 fps and a short fixed
exposure on robot day.

**Built:**
- `roplay/rally/ball_synth.py`: synthetic stereo footage. MuJoCo renders the ping-pong twin (random table
  colour + lines, paddle, an arm stand-in, a person, lights) from the factory stereo mounts with the head
  jittered; the sky and floor are replaced by real G2 head photos. The G2's own head frames (incl.
  snap_1205) also serve as backgrounds, with their registered depth for occlusion by the real arms. The
  ball is shaded analytically, orange or white, with motion blur over 0.5-16 ms exposures (5-9 m/s up to a
  14 cm streak). Then noise, gain, white balance and JPEG.
- `roplay/rally/ball_net.py`: a 0.36 M-parameter heatmap net (frame, frame before, difference), whole
  frame or a 256 px window around the prediction.
- `roplay/rally/stereo.py`: `StereoTracker(detector=, refine=, net_win=)`. The detector hook (the
  existing pairing and gates are kept) and `refine_right`: stereo patch correlation for the disparity.
  Defaults are unchanged.
- `scripts/ball_eye_train.py` (bank / train / export to ONNX), `scripts/ball_eye_eval.py` (d2 / d3 / seq /
  latency / replay), `scripts/ball_eye_rally.py` (closed loop).
- `models/ball_eye/ballnet_v1.pt`, `ballnet_v3.pt` (default), `tests/test_rally_ball_eye.py`.
- The R1 kit's `--detector net`.

**Numbers** (held-out backgrounds; the net = v3 + refine unless noted):

| test | colour blobs (today) | learned net |
|---|---|---|
| 2-D, real G2 head frames (600 pairs): found / px error / false detections a frame | 95% / 2.5 px / 1.38 (orange only) | **98% / 0.33 px / 0.05** (orange + white) |
| 3-D cold start, twin rendered at full res (240 balls, v1): good fix / wrong fix | 78% / 16% | **93% / 2%** |
| 3-D error by range, cold start (v1, median mm): < 1.5 / 1.5-2.5 / 2.5-3.5 m | 8 / 18 / 41 | **3.8 / 5.9 / 17.7** |
| whole DeepMind flights at 30 Hz, tracking (40 flights): found / wrong | 80% / 16% | **96% / 1.0%** |
| ... by range < 1.5 / 1.5-2.5 / 2.5-3.5 m: found | 79 / 84 / 75% | **100 / 97 / 72%** |
| ... fixes while the ball was hidden or out of view | 19% | **0%** |
| ... at a 10 ms exposure: found / wrong | 70% / 24% | 93% / 2% |
| closed loop, R2 block at 0.3 rad/s on the plain twin render (3 x 30 points) | 66% returned | 60% returned (noise model: 69%) |

**Time per stereo pair, RTX 5090 Laptop:** JPEG decode of both frames at 1/2 6.5 ms (CPU). Net on the
whole frame 6.7 ms (forward alone 1.8 ms, 9 GMAC); in tracking windows 1.4 ms; refine < 1 ms. In the
tracker that is ~7-13 ms a pair.
**Thor estimate (not measured):** GPU 4-6x slower (about 1/4 the CUDA cores, 1/3 the bandwidth). That
puts the windows at ~2-4 ms and the whole frame at ~7-11 ms. CPU decode ~10-13 ms, or ~2-4 ms on the
hardware JPEG decoder. Total ~15-25 ms a pair while tracking: inside the 33 ms frame, with little room.
The ONNX export matches torch to 5e-6 for TensorRT.

**Verified vs assumed.**
- Verified, synthetic only: detection, 3-D accuracy and timing as above; the hook leaves the tracker's
  checks intact; the rally tests pass.
- Assumed: the stereo lens, the exposure range, a global shutter, mid-exposure time stamps, the ball
  looking like a shaded sphere, the room looking like the lab.
- **Weak spots found:**
  - Beyond 2.5 m: 72% found, against 75% for colour on orange balls.
  - A *still* ball 1-2 m away on the plain twin render scores low. The R1 kit's twin eye step fails
    with the net at 1-2 m and passes with colour.
  - In the closed loop on the plain render the net is not better (60% vs 66%, within noise).
- **So the rally's default stays the colour tracker.** Real footage decides.

**Needs the robot:** the stereo lens (`play_rally_robot.py check`), the robot-day protocol in
`ping_pong_ball_eye.md`. It has 7 steps, ~20 min, no arm motion: static balls at taped marks, flights,
hard negatives, lighting, occlusion at the paddle, Thor timing, and a fine-tune if real frames
disappoint. It runs offline over the stage-0b recording with
`scripts/ball_eye_eval.py replay <run> [--truth marks.json]`.

## Stage 2 -- predictor under 5 ms a frame

Detail: `docs/research/ping_pong_overnight_1205/stage2_predictor.md`.

**Built:**
- `roplay/rally/flight_jit.py`: numba flight model, same arithmetic order, `cache=True`.
- `ball_physics.fly` / `fly_batch` dispatch to it; `ROPLAY_NO_JIT=1` gives the numpy reference.
- `spin_fit.py`: a faster spin basis, `prior=` variants, and a bug fix: the fit froze on tracks over 1 s
  because its cache key stopped changing.
- `scripts/rally_predict_bench.py`, extended `rally_predict_eval.py`.
- `tests/test_rally_spin_fast.py` + 88 recorded twin tracks (94 kB).

| per frame, `update` + `path(1.2)`, 2,285 recorded frames | median | p90 | max |
|---|---|---|---|
| before (numpy) | 22.0 ms | 38.2 ms | 68 ms |
| **after (numba)** | **1.10 ms** | **1.39 ms** | **2.1 ms** |

- **Equality:** fit, spin, rms and predicted contact are bitwise equal on all 2,285 frames, and on 300
  random flights with 330 bounces.
- **JIT:** 2.5 s to compile the first time; 0.11 s from the disk cache later.
- **Thor estimate:** ~2-2.5 ms median, 4-5 ms worst. numba 0.68.1 has aarch64 wheels.

**Spin prior** (contact error at x = -1.75 m; median over all commits / share within 10 cm):

| DeepMind human hits (2 seeds) | 0.25 s after the hit | lead 0.4 s | lead 0.3 s |
|---|---|---|---|
| spin fit, zero-mean prior (before) | 13.5-15.3 cm / 35-36% | 8.6-9.1 / 58-60% | 5.8-6.3 / 77-83% |
| **prior centred on DeepMind spin for the speed (`prior="dm"`)** | **10.5-12.1 / 42-49%** | **7.1-7.6 / 66-71%** | **5.1-5.2 / 83-87%** |

- On the scripted big-spin mix, `dm` is ~1 cm worse at 0.3-0.4 s lead.
- Narrowing or ramping the zero-mean prior and running more iterations changed nothing.
- The default stays `flat`. Use `dm` for amateur rallies (a one-line change in `make_predictor`).
- Not fixed: the first 0.15-0.25 s after the hit stay 20-38 cm off. That is far-end eye noise, not
  something the prior can fix.

**Needs the robot / Thor:** the bench on the Thor (CPU only), and the real eye noise.

## Stage 3 -- R1 measurement kit (ready for robot day)

Detail: `docs/research/ping_pong_overnight_1205/stage3_r1_kit.md`; **the one-page protocol:
`docs/research/ping_pong_r1_protocol.md`**.

**Built:**
- `scripts/rally_r1_kit.py` with four steps: `eyes`, `table`, `rubber`, `arm`. Each step:
  - has a `--twin` dry-run and `--replay <run>`;
  - writes `summary.json` with PASS / FAIL lines and exits 0 only if all pass;
  - merges its fit into `$ROPLAY_DATA/ping_pong/ball_params_r1.json`.
- `roplay/rally/r1_kit.py`: noise by range, lag fit, push metrics, camera-stamp offset, a delayed twin robot.
- `ball_calib.py`: table and rubber fits with bootstrap sd; the rubber is fitted with the paddle face as
  the surface.
- `play_rally_robot.py` (additive): published-contact rig; unique run dirs.
- `tests/test_rally_r1_kit.py`.
- Arm motion goes only through the rally's Robot interface and safety layer (check_plan, gate, person
  watch, stops), commands within 0.3 rad/s.

| step | twin dry-run | the fit vs the twin's truth |
|---|---|---|
| eyes (ball held at 1-4 m, then carried) | ALL PASS (colour tracker) | tracker p90 9.2 ms; the scatter is far below the assumed noise (the render has no lens effects), so it says nothing about the real camera |
| table (~20 tosses) | ALL PASS | e(2.45 m/s) 0.943 vs 0.931; **mu 0.17 vs 0.25** (in tolerance, biased low); slope not identifiable from 20 tosses, so it falls back to the published value |
| rubber (~40 tosses onto the held paddle) | **NOT PASSED** (1-2 lines) | e(3 m/s) 0.818 / 0.807 vs 0.818; face position within 3.4 mm; **grip e_t0 0.80 / 0.97 vs 0.819**. The head sees the blade's back, so the ball is hidden near contact and only ~half the tosses give a usable impact |
| arm (pushes at 0.3 rad/s) | ALL PASS | lag 54.1 ms, and 84.1 with 30 ms injected (exact); camera stamps 23.1 ms late vs 25 injected; push timing p90 18 ms (target 20); the sweep reaches only 0.53 of the joint-box speed on 2-5 cm moves |

## Stage 4 -- P2 prep: the low-cap stroke (1.0 rad/s only as a twin parameter)

Detail: `docs/research/ping_pong_overnight_1205/stage4_lowcap.md`.

**Built:**
- `roplay/rally/lowcap.py` (`LowCapStroke`). The stroke runs in five steps:
  1. A coarse plan on the first settled frames, 0.55-0.8 s before contact.
  2. An immediate move to a backswing.
  3. Quintic re-plans from the arm's current state while the prediction moves.
  4. Contact 15-62 cm in front of the shoulder, with a coordinated constant-velocity push picked by the
     spin-aware rubber.
  5. Late re-aims across the face only.
- An additive `rally.refine` hook in `rally_play.py` (default None).
- `scripts/rally_eval.py --mode lowcap`, `scripts/rally_lowcap_matrix.sh`, `scripts/rally_lowcap_safety.py`.
- `tests/test_rally_lowcap.py`, which also checks that the profile is still 0.3 rad/s.
- Plans use 0.93 of the stated cap, and the command cap is exactly the stated cap.

**Returns** (published contact, spin predictor, twin eyes, 3 seeds x 30 balls, person hits every return back):

| planner | cap | gentle feed (middle +-15 cm) | DeepMind hits | longest rally | faults | paddle peak in play / at contact |
|---|---|---|---|---|---|---|
| **low-cap stroke** | **1.0** | **28/90 = 31%** | **28/90 = 31%** | 4 | 0 | 1.81 / 1.35 m/s |
| low-cap stroke | 0.6 | 3% | 7% | 1 | 0 | 0.89 m/s (2 strokes) |
| low-cap stroke | 0.3 | 3% | 7% | 1 | 0 | 0 (no strokes) |
| current planner | 0.3 / 0.6 / 1.0 | 3% | 7% | 1 | 0 | 0 (held-paddle bounces only) |
| low-cap, no re-plan / wide feed +-45 cm | 1.0 | 21% / 16% | -- | | 0 | |
| upper bound (doc 4.2, perfect prediction) | 1.0 | 70% | 32% (unaimed set) | | | |

**Why it falls short of 50%:**
- The misses are **lateral**: 10-50 cm beside the blade.
- At the first plan the predicted contact is 10-40 cm off. That is eye noise: the twin's eyes have a
  4 cm sigma at 3.5 m, and the first plan uses 2-4 frames.
- Moving 30 cm to the robot's right takes ~0.7 rad of the busiest joint, ~0.8 s at the cap, longer than
  the flight.
- 0.6 rad/s gives < 0.8 m/s of push; a gentle ball on the real table needs 1.2-1.7.

**Safety case at 1.0 rad/s (twin):**
- 47 plans incl. re-plans, 0 faults.
- Paddle >= 17 cm over the table (limit 12) and >= 1.12 m from the net.
- Every command step under the cap (tested).
- Farthest paddle corner 0.94 m from the shoulder (person rule 1.10 m).
- Stops injected mid-stroke (stop word / a hand 0.88 m from the shoulder): stopped in 40-50 ms, 2.4-3.5 cm
  of blade travel, smooth, 0 faults.

**Stop distance depends on the robot's braking, which is unmeasured:**

| assumed decel (rad/s^2) | stop time | blade stop distance (max) | stop pose inside the 12 cm gate | inside gate + FAST_MARGIN |
|---|---|---|---|---|
| 25 (the twin's) | 37 ms | 2.5 cm | 0 / 47 | 0 / 47 |
| 10 | 93 ms | 6.2 cm | 0 / 47 | 0 / 47 |
| 5 | 186 ms | 12.4 cm | 0 / 47 | 2 / 47 |
| 2 | 465 ms | 30.8 cm | 0 / 47 | 2 / 47 |

**Person watch:** at 1.0 rad/s the blade (up to 1.86 m/s) covers 19 cm in the watch's 0.1 s latency,
37 cm in 0.2 s, and **93 cm in the 0.5 s source-silence timeout** that stages 1-2 use (28 cm at 0.3
rad/s).

**The user decides:**
1. The cap. The twin says 1.0 rad/s gives ~31% today; 0.6 gives nothing real.
2. Before any faster robot test:
   - measure braking (decel / jerk), lag and the controller at speed;
   - set the plan acceleration to the measured braking (check_plan assumes 25 rad/s^2);
   - shorten the silence timeout to <= 0.2 s (or widen the 1.1 m rule by the travel). That is a
     safety-layer change and was **not** made.

## Stage 5 -- R2 "block the drive" at 0.3 rad/s

Detail: `docs/research/ping_pong_overnight_1205/stage5_block.md`.

- **The baseline reproduces:** attack 66/90 = 73% (topspin 87%, fast drives 18/32 = 56%); DeepMind aimed
  57/90 = 63% (seeds 53 / 57 / 80%); 0 faults; paddle <= 0.41 m/s.
- **Tried:** ranking the per-zone set faces with fast balls held (as the profile's fast-ball rule does),
  and re-scoring 16 faces instead of 8. Results were identical (the same faces won), so it was reverted.
- **Of the 24 misses:** 18 touched the paddle and went net / wide, half of them fast drives on the still
  paddle. The lever is the held face against fast topspin. That depends on our rubber, so tuning it to
  the published Sony rubber tonight would fit the twin, not the paddle. Next: re-choose the sets with R1's
  measured BallParams.
- The game's own score says 69 returned where the twin's truth says 66. Headline numbers use the truth.

## Installs (all into `~/roplay_agents/.venv`, with `~/.local/bin/uv pip install --python ...`)

| package | why | stage |
|---|---|---|
| torch 2.11.0+cu128, torchvision 0.26.0+cu128 (+ triton, sympy, ...) | train / run the ball net on the RTX 5090 (Blackwell needs cu128) | 1 |
| onnx, onnxruntime 1.32.0 (+ protobuf) | ONNX export of the ball net for TensorRT on the Thor; checked against torch | 1 |
| numba 0.68.1, llvmlite 0.50.0 | compiled flight model / spin fit | 2 |

Optional at run time: without torch the tracker runs the colour detector (default); without numba the
predictor runs the numpy reference (same numbers, ~20x slower).

## Things the user should know (found tonight, not fixed: outside this stream's remit or need a decision)

1. **Route-in clearance (pre-existing; found by the stage-3 kit).**
   - The twin's tuck -> ready route passes **4.6 cm** from the table's body. The robot-day pass line
     (stage 1b `min_table_distance_m`) is 10 cm, and the runbook says 14 cm.
   - `play_rally_robot.py glide --twin` shows the same.
   - This is not the paddle-over-table gate (that holds: the route never goes over the table). The
     route's owner should look at it before stage 1b on the robot. Not changed here.
2. **The backhand block pose sits at joint 2's safe-range limit.** The gate refused 4 backhand pushes in
   the R1 arm dry-run (correctly). The backhand zone's set may need moving.
3. **Person-watch silence timeout vs speed.** The 0.5 s used in stages 1-2 is fine at 0.3 rad/s (28 cm of
   travel) and too long at 1.0 rad/s (93 cm). Any faster test needs <= 0.2 s. That is a safety-layer
   change for the user to decide; not made.
4. **check_plan's stop assumes 25 rad/s^2 of braking.** The robot's braking is unmeasured. At 5 rad/s^2,
   2 of 47 strokes would end a stop inside FAST_MARGIN (never inside the 12 cm gate). Measure braking
   before raising any cap.
5. **The stereo lens is still unread.** The ball eye's 3-D accuracy and every stereo number assume fx
   1100 px.
6. **Tests need `MUJOCO_GL=egl` on this laptop.** Without a display the default GLFW backend aborts the
   rally test run with a core dump (this happened before tonight's changes too).

## Recommended next steps

1. **Robot day, no arm motion:**
   - `play_rally_robot.py check` (reads the stereo lens);
   - stage 0b recording;
   - the ball-eye protocol (`ping_pong_ball_eye.md`: taped marks, flights, hard negatives; both
     detectors offline with `ball_eye_eval.py replay`);
   - the predictor and ball-net timing on the Thor (`rally_predict_bench.py`, `ball_eye_eval.py latency`;
     install numba, and torch or TensorRT, in the rally venv).
2. **R1 with the kit** (`ping_pong_r1_protocol.md`), in this order:
   - table bounce;
   - rubber (~40 tosses; e_t0 indicative only);
   - arm lag / push / braking at 0.3 rad/s.

   Fix the route-in clearance first (finding 1).
3. **Re-run R2 sets with the measured BallParams**, then the zone game on the robot: held face first,
   then pushes. This is the P1 test.
4. **Ball eye, from what the real footage shows:**
   - if the net holds up, switch the rally to `detector=NetBallDetector(), refine=True`;
   - if not, fine-tune on ~200 labelled real frames;
   - either way, add full-resolution crops for the far half of the table (the net's 2.5 m+ weakness) and
     use the colour blobs as extra candidates for still balls.
5. **Low-cap stroke, toward P2's 50%:**
   - better early predictions: the eye's far range, the `dm` spin prior, 60 fps if the GDK allows;
   - a ready pose / stand that makes rightward moves cheaper, or a library family near the ready pose;
   - re-run the 1.0 rad/s matrix with the measured table / rubber / lag.
6. **The cap decision (user):**
   - measure braking at speed first;
   - set check_plan's acceleration and the person-watch timeout (<= 0.2 s) for that cap;
   - then a separate profile variant and a no-ball speed step-up (robot-day stage 4).
