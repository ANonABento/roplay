# Ping pong ball detection against ground truth (12-18, pp10-detect)

Status: first full pass over `data/robot/pp_1215` (the 12-16 head-stereo `sensors` recordings). Numbers: Results below
(machine-readable: `docs/research/pp_detect_truth.json`, twin runs `pp_detect_truth_sim*.json`). Everything ran on the
Mac (SAM3 on MPS, <= 3 workers); no robot, no GPU host (ssh to the desktop was refused by the permission system; the
Spark offer came after the SAM pass was half done, and facebook/sam3 is gated on HF, so it can't be fetched there
without a token).

## TL;DR (live tracker vs truth, 10.8 k real pairs)

| metric | real | goal |
|---|---|---|
| recall, in-flight ball frames (666 truth frames, conf >= 0.5) | **73.1 %** | 99 % |
| ... within 1.5 m of the head / ball over the table top | 86 % / 92 % | |
| ... 2.5-3.5 m / > 3.5 m (the server's side) | 54.5 % / 56 % | |
| ... ball in front of a person | 58 % (n 26) | |
| precision, every live sighting checked by SAM (4130) | **89.4 %** (at SAM >= 0.4: 83.3 %) | 99 % |
| live sightings that are a real ball but not in flight (held, rolling, at rest) | 2633 of 4130 (64 %) | |
| 3D error p50 / p90 | 4.6 / 32 cm (lateral 0.2 cm; it is all depth) | |
| 3D error p50 by range 0-1.5 / 1.5-2.5 / 2.5-3.5 / > 3.5 m | 2.2 / 5.4 / 15.4 / 56 cm | |
| flights toward the robot: tracked / found share (mean) / frames to first sighting | 16 of 18 / 89 % / 0 (p50) | |
| tracker time per pair (Mac CPU, shared) p50 / p90 | 26 / 47 ms | |
| depth scale check: z of a ball on the table (should be +2 cm) | truth 1.5 cm, live 2.2 cm (n 74) | |

So: near the robot and over the table the detector is good (86-92 % recall, 2-3 cm); it fails with distance and
against people/room backgrounds, and 11 % of its sightings are not a ball. 99 % is far off on both axes.

## Data

`data/robot/pp_1215`: six `sensors` runs with head-stereo pairs (1920x1536 JPEG, ~30 Hz, 10.8 k pairs in all; one run,
153525, has no play) + table.json / joints.json. The `watchrec_*` runs carry head depth / LiDAR only (no stereo): not
used for the ball. The recordings are guided sessions: one server at the far end tossing, juggling on the paddle,
serving, and balls rolling / bouncing on the robot's half; real serves toward the robot are a minority of the ball
frames.

## The truth labeler (`scripts/pp_truth_label.py`, `scripts/pp_truth_sam.py`)

Slow, independent of the live tracker's colour rules, sharing only the camera geometry (robot 1's 8-term GDK lens,
TF baseline + its stored 15.2 mrad right yaw: `docs/research/pp_detect_truth_calib.json` + StereoRig.from_calib).

1. **cands**: every pair, both views, 1/2-scale decode; a loose ball-colour rule (saturation >= 0.16, hue 0.15-0.97:
   much wider than the live rule's 0.33 / 0.45-0.75) AND a grey-level change against BOTH neighbouring frames. Cells
   with a blob in > 4 % of a run's frames (flickering edges) are scenery.
2. **tracks**: 2D tracks per view (quadratic prediction, gaps <= 4 frames, >= 6 blobs, >= 60 px travelled); left and
   right tracks paired by overlap and epipolar consistency.
3. **fit**: each paired track split at image-velocity reversals (bounces, hits); each piece fitted as a ballistic
   flight with drag (roplay.rally.ballistics' model, numba RK2 at 1 ms) to the RAYS of both cameras (reprojection
   error, Huber 2 px), one left/right exposure offset per run (searched -15..+15 ms; every 12-16 run came out 0 ms, as
   pp9 measured), blobs > 6 px off dropped and refitted. Kept ("plausible"): rms <= 6 px, speed 0.8-30 m/s, in the room;
   slow pieces (rolling / low bounces / a toss's top) need rms <= 3 px AND SAM on >= half their frames.
4. **sam**: SAM3 (facebook/sam3, local weights, MPS, prompt "ping pong ball") on 336 px crops around the fitted ball
   in every frame of each piece +-6 frames, 9 crops per call (native pixels), in both views; whole left frames every
   12 pairs (any ball, in play or not); and a crop at every live-tracker sighting (the scorecard's precision check).
5. **label** per pair: `visible` (a colour blob within 3 px of the fit or a SAM ball on it), `occluded` (inside a
   fitted flight, inside the image, nothing seen), `none`; the ball's left / right pixel and 3D from the fit;
   confidence from the fit quality, the colour residual and the SAM score; flags where they disagree.
6. **review**: the lowest-confidence frames as montages (see "Review sheet").

Validation of the truth's depth scale (independent of the lens): a ball on the table is at z = +2 cm. RESULTS gives
the truth's and the live tracker's z on truth frames within 6 cm of the top.

## The scorecard (`scripts/pp_detect_score.py`)

The live tracker = `roplay.rally.stereo.StereoTracker` exactly as `play_rally_robot.py` builds it (CPU path; the
robot's GPU path finds the same pixels) replayed over every pair. Matches: left blob within 18 px of the truth pixel
or 3D within 15 cm.

- recall: truth `visible` frames (confidence >= 0.5) with a live sighting on the ball (in-flight balls);
- precision: live sightings on a truth ball, or on a ball SAM confirms at the live pixel (score >= 0.2; at 0.4 also
  given) / all live sightings. "Off the truth flights" = a real ball the fits don't cover (in a hand, mid-toss, at rest);
- 3D error at the pair's stamp, split along / across the left camera's ray; in the twin noise model's units (px);
- per flight (pieces chained, coming toward the robot, from the first visible frame until x <= -1.0 m): found share,
  frames to the first live sighting, longest gap;
- latency: tracker ms per pair on the Mac (the Thor's is measured on the robot: not run tonight);
- breakdowns by distance from the head, speed, background (table top behind the ball / person box from the pose
  stage / room).

`--sim`: the same rows on twin recordings (their index carries the true ball), with the real-noise model
(stereo_sim.REAL_NOISE_*) applied as RenderedStereo does.

## Pose and the stroke prior (`scripts/pp_truth_pose.py`, `scripts/pp_stroke_prior.py`)

YOLOX-nano (HumanArt) person boxes inside the far end's ROI, then RTMW-x (133 whole-body keypoints incl. both hands)
on both views, ~1.4-2.2 s per frame on 1 CPU thread (local ONNX models, `~/roplay_data/social/models`). Run on the 14
frames before each truth piece that leaves the server toward the robot. The hitting hand (the wrist nearest the
ball's start in the left image, averaged with its confident hand keypoints) is triangulated from both views; the
prior is scored leave-one-out: start position = hand + mean offset; direction = the hand's 3D velocity over its last
3 frames, and a linear map hand velocity -> ball velocity; baseline = the mean serve direction (no pose). Paddle pose
(FoundationPose or a fine-tuned model) was not attempted tonight: no paddle CAD / model on the Mac and no GPU host.

## Results

### The truth itself

10 761 pairs; 1155 fitted pieces, 155 kept (3 slow ones dropped for lack of SAM support); 1472 `visible` frames (666
with confidence >= 0.5: the scorecard's set), 144 `occluded`, 9145 `none`; 403 whole-frame SAM balls off every
flight (mostly balls at rest / in a hand: flagged, not in play). Checks:
- depth scale: the ball on the table reads z = 1.5 cm (truth) / 2.2 cm (live) against the true 2.0 cm: the stored
  15.2 mrad yaw calibration holds on these recordings, for both;
- SAM agrees with the fits: the review sheet's lowest-confidence frames are mostly real balls whose fit trails a fast
  blurred ball by ~a radius (so the scorecard takes SAM's centre as the truth pixel where SAM is sure);
- weak spots, honestly: `occluded` is often wrong -- the live tracker sees the ball in 80 of 144 of them, so they are
  frames the colour rule AND SAM missed, not occlusions; the truth's pieces are short (6-13 frames typical: colour
  tracks fragment), so a serve is split into pieces and the truth rarely covers the first frames after the hit;
  colour-only pieces without SAM (a walking person's shirt logo, run 153525) stay under conf 0.5.

### Where the live detector fails (`pp_detect_truth.json`)

| breakdown | n | recall | 3D p50 / p90 | depth bias p50 |
|---|---|---|---|---|
| 0-1.5 m | 250 | 86.0 % | 2.2 / 8.4 cm | +1.9 cm |
| 1.5-2.5 m | 192 | 77.6 % | 5.4 / 20.5 cm | +2.2 cm |
| 2.5-3.5 m | 176 | 54.5 % | 15.4 / 51.2 cm | -9.7 cm |
| > 3.5 m | 48 | 56.2 % | 56 / 84 cm | -56 cm |
| speed < 2 m/s | 424 | 66.3 % | 4.8 / 43.6 cm | |
| speed 2-5 m/s | 237 | 86.9 % | 4.5 / 26.8 cm | |
| background: table top | 250 | 92.0 % | 2.8 / 11.7 cm | |
| background: person | 26 | 57.7 % | 32 / 67 cm | |
| background: room | 390 | 62.1 % | 8.5 / 48 cm | |

1. **Range** (server's side, > 2.5 m): recall ~55 %, and the depth there reads short by 10-56 cm. With a 6 cm
   baseline 1 px of disparity is 26 cm at 4 m; the measured disparity noise is 1.6 px (below), so far points are
   inherently poor -- and the tracker's blob at 1/2 scale is 2-5 px across there.
2. **Backgrounds**: over the table (dark, uniform) 92 %; in front of the room 62 %, of a person 58 %. The colour rule
   (sat >= 0.33, hue 0.45-0.75) loses dim / desaturated far balls and balls over skin / white shirts.
3. **Slow balls** (< 2 m/s: tosses, juggles, rolls) 66 %: the still-track rule (STILL_V 0.67 m/s) and the StaticMap
   drop them by design -- harmless for play, but it is where per-frame recall is lost.
4. **Precision 89 %**: 436 sightings with no ball (SAM < 0.2) -- the wooden counter edge in each run's first ~13
   frames (before the StaticMap learns it), faces / arms / hands, the shirt logo. A further 2633 sightings are real
   balls not in play (held, rolling, at rest): not errors, but each could start a track.
5. **Flights toward the robot** (18 truth flights): 16 tracked, found share 89 % mean, first sighting at the truth's
   first frame (p50 0), longest gap p50 0 frames; one far fast flight (154420 #3295) was missed entirely, one
   59-frame rally ball had a 15-frame gap.

### Noise in the twin model's units

| | disparity sigma | lateral per axis | source |
|---|---|---|---|
| real live vs truth (12-16, n 487) | **1.61 px** (bias +0.28) | **1.61 px** (live blob vs SAM centre: 1.0 px p50) | this scorecard (upper bounds: the truth has its own error) |
| twin model `ROPLAY_TWIN_REAL_NOISE=1` | 1.6 px | 5.6 px | pp9-stamp, 12-17 smooth-path residuals |
| twin with model 1, scored the same way | 1.34 px | 5.44 px | `pp_detect_truth_sim_noise1.json` |

The 12-17 model's depth noise matches; its lateral noise is ~3.5x what the truth shows on 12-16 (the 12-17 run's
exposure gap may explain part of the difference; it is not in pp_1215).

### Sim vs real (the same scorecard on 3 twin returns recordings, 6.4 k pairs)

| recall by range | 0-1.5 | 1.5-2.5 | 2.5-3.5 | > 3.5 m | precision | 3D p50 |
|---|---|---|---|---|---|---|
| real | 86.0 % | 77.6 % | 54.5 % | 56 % | 89.4 % | 4.6 cm |
| twin, clean | 99.5 % | 88.8 % | 81.8 % | 88.9 % | 90.6 % | 0.5 cm |
| twin, model 1 (12-17) | 99.5 % | 88.6 % | 81.8 % | 88.9 % | 90.5 % | 2.9 cm |
| twin, model 2 (new, 12-18) | 84.4 % | 76.4 % | 56.7 % | 55.6 % | 92.0 % | 2.7 cm |

The twin detects far too well without help (99.5 % near, 82-89 % far); its false sightings (~9 %, the skin-coloured
stand-in) happen to match the real precision. **Model 2** (`ROPLAY_TWIN_REAL_NOISE=2`, opt-in; =1 unchanged): lateral
1.7 px, disparity 1.6 px, and sightings dropped by range (14 / 12 / 33 / 37 %), so the twin's per-range recall now
agrees with the real one within 2 points. Not modelled: the real detector's misses are bursty (whole far stretches),
the twin's drops are independent per frame; backgrounds; the far depth bias.

### Stroke pose -> ball start (`stroke_prior` in the json)

9 serves with pose in both views (RTMW-x found the server in 98 % of the frames). Leave-one-out: start position from
the hand 1.17 m p50 off; direction from the hand's velocity 140 deg off, a linear map 28 deg, vs 18 deg for simply the
mean serve direction. **Not useful yet**, and the numbers say why: the truth flights start ~1 m after the hit (the
colour tracks pick the ball up late, the SAM extension reaches back only 6 frames), so "the start" is not at the hand.
Next: extend each flight backward to the paddle (SAM crops along the backward fit to the hand), then repeat; with ~9
serves a learned prior needs more recordings (the 12-17 and later sessions).

## What it would take to get to 99 %

1. A learned eye on these labels: 1472 visible + 403 SAM-only balls + the 4130 SAM-checked live crops are a labelled
   set (ball / no ball / not in play) for `ball_net` (`models/ball_eye`, `scripts/ball_eye_train.py`): it attacks the
   room / person backgrounds and the false 11 %. The scorecard is the gate.
2. Full-resolution search windows at range (> 2.5 m the ball is 2-5 px at 1/2 scale).
3. Pre-warm the StaticMap from the setup's empty-scene capture (the first-frames counter edge).
4. Far depth: trust the EKF's ballistic prior over single far fixes (inflate far covariance; the 56 cm bias at > 3.5 m).
5. The truth needs its own pass: longer pieces (join across bounces), SAM backward to the paddle, and a person's
   check of the review sheet; then re-score.

## Review sheet

`~/roplay_data/pp_truth/review/` (README.md + sheet_0-2.jpg): the 60 lowest-confidence truth frames, green ring = the
truth pixel, magenta = SAM's ball. Check: is the green ring on the ball? Labels per frame:
`~/roplay_data/pp_truth/<run>/truth.json`.

## Reproduce

```
D=data/robot/pp_1215
PYTHONPATH=. .venv/bin/python scripts/pp_truth_label.py cands $D/*_sensors --workers 3   # ~10 min
for s in tracks fit; do PYTHONPATH=. .venv/bin/python scripts/pp_truth_label.py $s $D/*_sensors; done
PYTHONPATH=. .venv/bin/python scripts/pp_detect_score.py $D/*_sensors                    # fills the live cache
PYTHONPATH=. .venv/bin/python scripts/pp_truth_label.py samjobs $D/*_sensors
~/.venvs/roplay-sam3/bin/python scripts/pp_truth_sam.py ~/roplay_data/pp_truth/2026*      # ~2 h on the Mac
PYTHONPATH=. .venv/bin/python scripts/pp_truth_label.py posejobs $D/*_sensors
~/.venvs/roplay-pose/bin/python scripts/pp_truth_pose.py ~/roplay_data/pp_truth/2026*
for s in label review; do PYTHONPATH=. .venv/bin/python scripts/pp_truth_label.py $s $D/*_sensors; done
PYTHONPATH=. .venv/bin/python scripts/pp_detect_score.py $D/*_sensors && PYTHONPATH=. .venv/bin/python scripts/pp_stroke_prior.py $D/*_sensors
PYTHONPATH=. .venv/bin/python scripts/pp_detect_score.py --sim [--noise-model 2] <twin returns run dirs> --out ...
```
