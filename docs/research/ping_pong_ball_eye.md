# The robot-side ball eye: detector + 3-D localisation (2026-12-05 overnight, stage 1)

Twin / synthetic only. **Nothing here has seen a real ping-pong ball through the G2's cameras.** The
numbers below are on synthetic footage built to be hard in the ways real footage is: motion blur, real
cluttered backgrounds, occlusion, sensor noise, JPEG. The robot-day protocol at the end is what would
make them real.

## Which camera, at what rate

| stream (GDK, measured 11-27 / 12-05) | size, rate | use for the ball? |
|---|---|---|
| **head stereo left + right** (`kHeadLeftStereo` / `kHeadRightStereo`) | 1920x1536 JPEG, 30 fps; baseline **5.98 cm** (factory extrinsics, identical in the 11-28 and 12-05 dumps) | **yes: the ball eye.** Both cameras, every frame pair, decoded at 1/2 (960x768). At 3 m a 40 mm ball is ~15 px wide at full resolution (assumed lens), ~7 px at 1/2 |
| head RGB-D colour + depth | 640x400 each, 30 fps; colour fx 305 (~93 deg wide) | **no.** A ball at 3 m is ~4 px wide; the active depth doesn't resolve a moving 4 cm ball. Keep for the table pose and the person watch (as today) |
| wrist colour (L / R) | 1280x1056 JPEG, 30 fps | not now (moves with the arm; near field only). Later: confirming contact |
| head fisheyes, wrist depth | not published | -- |

- **The stereo lens is still unknown**: the GDK gave the head colour / depth / wrist intrinsics on 12-05 but
  not the stereo's. Everything here assumes the twin's lens (fx 1100 px at full resolution, ~82 x 70 deg,
  no distortion: `stereo_sim.SIM_K`). `play_rally_robot.py check` reads it on robot day.
- **30 fps is what the streams publish.** Every published system runs >= 60 Hz (DeepMind found a cliff
  under 50 fps). On robot day ask the GDK whether the stereo pair can run 60 fps (at a lower
  resolution if needed) and whether exposure can be fixed short (<= 4 ms): the blur numbers below show
  what a long auto-exposure costs.

## What was built

| file | what |
|---|---|
| `roplay/rally/ball_synth.py` | synthetic frame pairs at the detector scale: **twin** backgrounds (MuJoCo ping-pong scene rendered from the factory stereo mounts at the rally stand, head jittered +-3 deg / +-4 cm; random table colour + white lines, the twin paddle, a capsule stand-in for the right arm reaching it, a person stand-in, random lights; sky and floor replaced by **real G2 head photos**) and **real** backgrounds (the G2's own head frames, incl. snap_1205, rescaled to the stereo's pixels per metre, with their registered head depth). The ball is drawn analytically (pinhole, shaded sphere, orange or white) at sub-frame positions over a 0.5-16 ms exposure (**motion blur**: up to a ~14 cm streak at 9 m/s), with the **depth test** (hidden by the real robot arm / paddle / net / person), then gain, white balance, optics blur, read + shot **noise**, **JPEG** q55-95; distractors (orange / skin / red / white non-ball shapes, static or moving), +-1 px head shake |
| `roplay/rally/ball_net.py` | the learned eye: a 0.36 M-parameter fully convolutional heatmap net (CenterNet-style head, TrackNet's two-frame input: frame, frame before, difference), output at stride 2: centre heatmap, sub-pixel offset, radius. `NetBallDetector.find` (whole frame) / `find_roi` (a 256 px window around the prediction) |
| `roplay/rally/stereo.py` | `StereoTracker(detector=..., refine=..., net_win=...)`: the detector hook (pairing, epipolar / size / play-volume / prediction gates and covariance unchanged), `refine_right`: the right view's blob re-placed by weighted patch correlation with the left (disparity from one correlation, not two centroids). Defaults unchanged (colour blobs, no refine) |
| `scripts/ball_eye_train.py` | `bank` (MuJoCo renders), `train` (on-the-fly synthesis in 10 workers, 14k steps x 32 crops of 384 px, 32 min on the 5090), `export` (ONNX for TensorRT) |
| `scripts/ball_eye_eval.py` | `d2` (2-D detection), `d3` (stereo 3-D, cold start), `seq` (whole DeepMind flights, tracking), `latency`, `replay` (robot recordings: the protocol below) |
| `models/ball_eye/ballnet_v1.pt`, `ballnet_v3.pt` | the trained weights (1.5 MB each; v3 = default, below) |
| `tests/test_rally_ball_eye.py` | projection / occlusion / blur-centre geometry, target encoding, the hook triangulating a known ball, the trained net on a held-out real frame |

**Held out from training:** the snap_1205 head frame and 3 more real head frames (one per scene type),
60 twin renders with different seeds, the wrist frames as sky fill (train only).

## Results (synthetic, held-out backgrounds)

### 2-D detection (`d2`, 600 frame pairs per background kind, full 960x7xx frames)

Found = a detection within max(4 px, radius) of the ball's mid-exposure centre (decoded pixels, 1/2
scale); balls >= 50% visible. The colour detector is orange-only and is scored on orange balls only.
FP = detections not on any ball, per frame (before stereo pairing).

| backgrounds | detector | found | median px error | false detections / frame |
|---|---|---|---|---|
| real G2 head frames (snap_1205 + 3) | colour blobs (today) | 95% (orange) | 1.88 | **1.10** |
| | **net** | **98%** (orange 99%, white 97%) | **0.34** | **0.04** |
| twin scene + real photos | colour blobs | 89% (orange) | 1.85 | **2.73** |
| | **net** | **97%** (orange 99%, white 94%) | **0.30** | **0.04** |

By condition (net, real backgrounds): streak < 30 px 97-100%, **streak > 30 px 91%** (colour: 87%);
7-11 m/s 94%; 50-80% visible 82% (colour 95%, but at 3.8 px error). The colour detector's false blobs are
the wooden desks, cans, skin, the brick wall: harmless only while the stereo checks reject them.
**Caveat:** in `d2` most balls sit within 1.5 m (the real frames look down at a desk ~1 m away, and a
ball is only placed in front of what the pixel sees); `d3` / `seq` cover range.

### 3-D through the StereoTracker (`d3`, 240 balls, no track: whole-frame search)

The twin scene rendered at full resolution from both factory stereo mounts, the ball composited on both
with the same 3-D motion (4-9 m/s toward / away from the robot, 20% slow), exposure 1 / 4 / 8 / 12 ms, JPEG
q85, decoded at 1/2 by the tracker. Good = a fix within 10 cm; wrong = a fix > 10 cm off (a mismatched
pair); error = median (p90 of the good ones), mm.

| detector | good fixes | wrong fixes | error < 1.5 m | 1.5-2.5 m | 2.5-3.5 m |
|---|---|---|---|---|---|
| colour (today, orange only) | 78% | 16% | 8 (24) | 18 (48) | 41 (72) |
| colour + stereo refine | 82% | 11% | 7 (23) | 10 (40) | 23 (44) |
| net | 92% | 4% | 7 (31) | 17 (49) | 36 (86) |
| **net + stereo refine** (orange + white) | **93%** | **2%** | **3.8 (33)** | **5.9 (29)** | **17.7 (61)** |

Depth (along the camera's axis, i.e. along the table) is the weak axis, as the 6 cm baseline predicts:
at 3 m one full-resolution pixel of disparity is ~14 cm of depth. The refinement roughly halves the
depth error by taking the disparity from one patch correlation. By exposure the net + refine is 89-98%
good at 1-12 ms; white balls 88% good / 3% wrong (orange 98% / 2%).

### Whole flights, tracking (`seq`)

40 DeepMind human hits (CC-BY rally data) flown with the published physics from the person's hit until
the ball passes the robot, frames at 30 Hz (random phase), a different twin scene + held-out real photo
per flight, exposure 2 / 6 / 10 ms per flight, half the flights white (colour detector: orange flights
only). Trackers keep their track (the net then looks at 256 px windows around the prediction; "full" =
whole frame every pair). Frames with the ball >= 50% visible in both views; found = a fix within 10 cm;
wrong = a fix > 10 cm off; error median (p90 of found), mm, by distance from the head.

| tracker | frames | found | wrong | < 1.5 m | 1.5-2.5 m | 2.5-3.5 m | fix while the ball is hidden / out of view | ms a pair (med / p90) |
|---|---|---|---|---|---|---|---|---|
| colour (today) | 409 (orange) | 80% | 16.4% | 79%: 7.1 (29) | 84%: 16 (55) | 75%: 29 (80) | 19% of 225 frames | 9.8 / 17.3 |
| colour + refine | 409 | 84% | 13.7% | 82%: 4.6 (20) | 89%: 14 (56) | 75%: 17 (47) | 19% | 9.9 / 17.0 |
| **net + refine, windows** | 778 (orange + white) | **95%** | **1.3%** | **100%: 1.6 (10)** | **96%: 9.1 (45)** | **67%: 13 (43)** | **0% of 401** | 13.1 / 19.6 |
| net + refine, whole frame | 778 | 95% | 0.9% | 100%: 1.6 (10) | 97%: 9.0 (46) | 69%: 13 (44) | 0% | 15.6 / 20.8 |

By exposure (net + refine): 2 ms 97% found / 0.4% wrong / 2.1 mm median; 6 ms 95% / 1.5% / 4.3 mm; 10 ms
93% / 1.9% / 4.5 mm. The colour tracker falls to 70% found / 24% wrong at 10 ms. White balls: 93% found.

**Where the net is weaker: beyond ~2.5 m** (the person's end of the table: 67% found vs the colour's 75%
on orange). There the ball is 3-4 px across at 1/2 scale and a smear of background at 10 ms. Options:
run the far half of the frame at full resolution (a crop from the full JPEG decode), or fine-tune on more
far-range samples (training placed most balls nearer: they had to sit in front of the real desks). The
early-track prediction is noise-limited exactly there (stage 2), so this is the next eye fix. The
frames with the ball out of view (225 / 401) are mostly the top of the image at the far end (the head's
pitch, ping_pong.md section 13): tilting the head up ~10 deg on robot day gains the first ~0.1 s of the
flight.

**Wrong fixes matter more than misses:** a fix 10+ cm off drags the predictor. The colour tracker made one
in 6 frames in these cluttered rooms (paired desk / can / skin blobs that passed the stereo checks, 19%
"fixes" while the ball was hidden); the net about 1 in 80, none while hidden.

### Weights: v1 -> v3 (the default is v3)

v1 = 14k steps from scratch (the tables above). v2 = v1 fine-tuned 6k steps with half the balls placed
2-5.5 m away. v3 = v2 fine-tuned 6k steps with 30% still balls and 25% twin crops left plain (MuJoCo's
own sky / floor, or a flat colour). Whole flights (`seq`, same 40 flights, net + refine, windows):

| weights, threshold | found | wrong | < 1.5 m | 1.5-2.5 m | 2.5-3.5 m | white | fix while hidden |
|---|---|---|---|---|---|---|---|
| v1, 0.35 | 94.9% | 1.3% | 99.7% | 96.3% | 67.4% | 93.5% | 0% |
| v2, 0.35 | 95.1% | 0.9% | 99.7% | 96.7% | 68.6% | 94.6% | 0% |
| **v3, 0.35 (default)** | **95.6%** | **1.0%** | 99.7% | 97.0% | **72.1%** | 94.3% | 0% |
| v3, 0.15 | 96.1% | 1.2% | 99.7% | 97.0% | 76.7% | 94.6% | 0.5% |

`d2` with v3 (a different random draw of the same generator, 600 pairs each): real backgrounds 97.9% found,
0.33 px, 0.05 false detections a frame; twin 98.3%, 0.29 px, 0.03 (colour: 95% / 2.5 px / 1.38 and 93% /
2.0 px / 2.85).

**A weakness found by the R1 kit's twin rehearsal** (`rally_r1_kit.py eyes --twin --detector net`): a
*still* ball held 1-2.5 m away in the plain twin render (black sky behind, the skin-coloured person
stand-in) gets heatmap scores of only 0.05-0.3: the net places it right (within 1 px) but isn't sure,
so at 0.35 (and even 0.15) the 1.0-2.0 m holds aren't seen and the step fails; the colour tracker passes
it. v3's still / plain training raised the far holds (3.0 m and beyond pass) but not the near ones. The
net leans on motion and on context it saw in training; a still ball in an unfamiliar scene is its weak
case. On robot day the eye-noise step should run with the colour tracker (the default) and the
protocol's step 1 with both; if the net misses still balls on real frames too, fine-tune with real
still-ball crops (step 7) or feed the colour blobs to the tracker as extra candidates for still balls.

The closed-loop check (`scripts/ball_eye_rally.py`, R2 block points at 0.3 rad/s through rendered stereo):
the table below. R2 block points (`roplay.rally.block`), the robot's own 0.3 rad/s, published
physics, spin predictor, the attack mix, `twin_stand` (as section 8 of ping_pong_rally.md), 3 seeds x
30 points, only the eyes swapped. Rendered = `stereo_sim.RenderedStereo`: the plain twin scene (black sky,
grey floor, no motion blur, no clutter) at full resolution, JPEG, through the real StereoTracker.

| eyes | returned | found over / near the table | error median (p90), mm | ms a pair (laptop) | faults |
|---|---|---|---|---|---|
| the twin's noise model (no images) | 62 / 90 = 69% | -- | -- | -- | 0 |
| rendered, colour blobs | 59 / 90 = 66% | 86-90% | 4.0-4.9 (20-22) | 8.1-8.9 | 0 |
| rendered, net v3 + refine | 54 / 90 = 60% | 83-89% | 7.3-7.8 (13-17) | 6.8-7.1 | 0 |

**In the clean twin render the net does not beat the colour tracker** (60% vs 66%; with 90 balls each
the difference is within ~1.5 standard errors): this render is the colour detector's best case (a
saturated orange ball, no blur, nothing orange behind it) and the net's weak one (the plain background
it saw little of, see above). The net's advantage is in the realistic footage (`seq`: 96% found / 1% wrong
vs 80% / 16%). **So the rally's default stays the colour tracker** (unchanged) until the robot-day
protocol shows which one holds up on real frames; the R1 kit and the eval scripts take either.

### Time per stereo pair (RTX 5090 Laptop, `latency`)

| step | median ms | p90 |
|---|---|---|
| JPEG decode of both 1920x1536 frames at 1/2 (OpenCV, CPU) | 6.5 | 6.7 |
| net, whole frame, both views (upload + fp16 forward + decode) | 6.7 | 6.7 |
| of which the forward pass alone (9.0 GMAC a pair) | 1.8 | -- |
| **net, 256 px windows (tracking)** | **1.4** | 1.5 |
| colour blobs, both views (real frame) | 3.4 | 5.8 |
| triangulation + refine | < 1 | -- |

**Thor estimate (not measured):** the Jetson AGX Thor's GPU has ~1/4 of this laptop GPU's CUDA cores
and ~1/3 of its memory bandwidth (273 vs 896 GB/s; public specs, UNVERIFIED here), so expect the
net 4-6x slower: whole frame ~7-11 ms, tracking windows ~2-4 ms (TensorRT fp16 from the ONNX export
might do better; ONNX matches torch to 5e-6). JPEG decode on its ARM cores ~1.5-2x slower: ~10-13 ms a
pair on the CPU, or ~2-4 ms on its hardware JPEG decoder (NVJPG; not tried). **Total ~15-25 ms a pair
while tracking, inside the 33 ms frame budget but not with much room; the whole-frame search (new
ball) ~20-30 ms.** Measure it first on robot day (the protocol's step 6); the gpu_gate check
(docs/g2_robot.md: heavy GPU load can trip the arm's 15 ms watchdog) applies.

## What is verified, what is assumed

- Verified (synthetic): the detector + refine finds the ball and places it in 3-D at the accuracies
  above, on backgrounds it never saw (incl. snap_1205), with blur up to 12-16 ms, orange and white,
  partial occlusion by the real arm / twin paddle; it plugs into the tracker without changing the
  tracker's gates. Rally tests still pass.
- Assumed: the stereo lens (fx 1100, no distortion), the exposure range, that the ball looks like a
  shaded sphere (no logo, no real specular highlights, no light spill), a global-shutter sensor (a
  rolling shutter skews a fast ball: unknown), the frame time stamp = mid-exposure, the JPEG settings of
  the GDK, that the person / room look like the robot lab. **The synthetic-to-real gap is the main risk;
  a fine-tune on ~200 hand-labelled real frames is the planned fix if step 2 below disappoints.**
- Not done: a real-frame evaluation; the Thor timing; 60 fps; the tracker's behaviour at contact
  (ball hidden behind the paddle) was not re-measured with the net.

## 12-06: robustness layer, TensorRT

`roplay/rally/ball_eye.py` (`RobustBallDetector`): full-resolution crops of the far region when the 1/2-res pass
pairs nothing (default), colour blobs after that for still balls (`colour="fallback"`, opt-in), no fallback while
a ball is tracked in flight. Cold start beyond 2.5 m: 97.3% vs 94.5% right, same wrong rate; whole flights equal to
the net; the colour fallback hurts flights (1.0% -> 3.2% wrong) but finds the still ball in every R1 hold.
TensorRT 11.5 fp16 (`scripts/ball_eye_trt.py`): 0.53 ms whole frame, 0.07 ms window on the RTX 5090 Laptop.
All tables, the Thor estimate and the design history: `docs/reports/PINGPONG_REPORT_1206.md` stage 4.

## Robot-day protocol (real footage; no arm motion; ~20 min; fits stage 0b of ping_pong_robot_day.md)

Prerequisite: `play_rally_robot.py check` (reads and saves the stereo lens). Record with
`play_rally_robot.py sensors` (it saves every stereo pair, the table and the joints). Then offline:
`PYTHONPATH=. python scripts/ball_eye_eval.py replay <run dir> [--truth marks.json]` runs the detectors
(colour, net, and since 12-06 robust = roplay/rally/ball_eye.py) over the recording and writes
`ball_eye_replay.json`. `scripts/robot_day_pingpong.py` runs this right after the 0b recording.

1. **Static marks (accuracy and noise vs range).** A ball on a thin stick / string at 6 taped spots
   on the table and beyond, 1.0 / 1.5 / 2.0 / 2.5 / 3.0 / 3.5 m from the head, 3 s each; write the spot
   positions (table frame, tape measure) and time windows into `marks.json`
   (`{"marks": [{"t0", "t1", "p": [x, y, z]}]}`). Pass: bias <= 2 cm up to 2.5 m and <= 5 cm at 3.5 m;
   noise within 2x of the synthetic numbers above. Repeat with a white ball.
2. **Flights (detection in play).** The 0b "clear" phase: 60 s of tosses and gentle hits over the table
   toward the robot, orange then white. No labels needed: per-flight ballistic-fit residual, bounce
   heights (a bouncing ball's centre should read ~20 mm over the table top) and fixes in flight. Pass:
   the net finds >= 85% of in-flight frames and >= the colour detector; fit rms <= 15 mm; bounce
   z 20 +- 15 mm. Note the camera's exposure if the GDK reports it.
3. **Hard negatives.** 60 s with no ball: a person walking and swinging a paddle, an orange / skin-coloured
   object waved, the robot's arm parked in view. Pass: <= 1 false fix a minute after stereo pairing.
4. **Lighting.** Repeat 2 with the room lights dimmed / one side lit, if the venue allows.
5. **Occlusion at contact.** Balls tossed onto the held paddle (the R1 rubber step's recording reused):
   how many frames are lost behind the paddle, and whether a wrong fix appears there.
6. **Thor timing.** On the Thor: `ball_eye_eval.py latency` (needs torch, or TensorRT from
   `ball_eye_train.py export`). Pass: <= 15 ms a pair p90 while tracking (windows), <= 30 ms whole frame,
   no arm watchdog warnings while it runs (gpu_gate).
7. If 1-3 fail on the net: hand-label ~200 frames of the recording (ball centre), fine-tune
   (`ball_eye_train.py train` from these weights with the real crops mixed in), re-run 1-3 on a second
   recording.
