# Ping pong run 3 (2026-12-06): sim v2 -- human opponent from video, swing reading, human-shaped strokes (twin + offline only)

Branch `pingpong`, not pushed. **Nothing touched the robot**: no ssh / scp, no hardware, no motion. The robot profile's
`control:` block (0.3 rad/s) is unchanged; 0.6 and 1.0 rad/s appear only as labelled twin parameters
(`rally_eval.py --cap`). Joint and motor limits come from the profile and are **unverified until robot-day R1**. No
shared safety code changed (`roplay/robot/safety.py`, `motion_gate.py`, `real_g2.py`, gate code,
`roplay/rally/safety_gate.py`, `roplay/rally/head_depth.py`'s person watch); no config / CLAUDE.md / permission edits.
The one safety-adjacent change is ping pong's own: `swing.check_plan` and the late re-aim now refuse swings that come
within `SWING_BODY_GAP` of the robot's own body (stage 0). That adds a check; nothing was removed. Goals are P1 / P2 / P3.
Rally tests: **135 passed** on an idle machine (an earlier full run during v4 training had 134 + `test_rally_stereo`'s wall-clock check failing under load; it passed alone once the GPU was free) (`MUJOCO_GL=egl pytest -q tests/test_rally_*.py`; 129 at the start of the run).

## Headlines

| stage | result (twin / synthetic / offline only) |
|---|---|
| 0. Swing self-body check | **done.** `check_plan` and the late re-aim keep every planned 5 ms sample and the stop pose >= `SWING_BODY_GAP` (~5 mm real) from the robot's body. The test fails on run 2's case (-14 mm). **Cost:** none in the P2 config (55.6% -> 55.6% at 1.0 rad/s gentle, 20.0% at 0.3, P1 65.6 / 60.0% unchanged, 0 faults). **P2 over 10 seeds: 55.3%** (166/300), but **3 of 10 seeds are under 50%** (33, 37, 43%). P2 holds on average, not per seed. |
| 1. Data survey | Table below. **No public dataset with commercial terms pairs hitter pose with ball outcome.** Used: OpenTTGames (CC BY-NC-SA 4.0, **eval only**), the DeepMind ball states (CC-BY-4.0, already in the repo), RTMW-l (Apache-2.0) and torchvision Faster R-CNN (BSD-3) for the eval pipeline only. The twin's table is ITTF size (verified). |
| 2. Pose pipeline | OpenTTGames side video -> table-line camera calibration (corner error < 2.5 px on all 9 videos) -> person detector + RTMW-l whole body (body + hands) -> 3-D lift (least squares: reprojection, bone lengths, smoothness, floor) -> **402 per-stroke clips, 335 with a landing label** (eval only). The lift fits tightly (reprojection median 0.2-0.35 px, bone SD 1-2 mm). Honest quality: **wrist-to-ball distance at contact, median 73 px**, and the side camera barely resolves the hitter's lateral axis. |
| 3. Human opponent in the twin | Articulated capsule hitter (and crowd) in the twin's camera, head-depth and LiDAR renders. **Ball eye v3 with a moving hitter in frame: recall 100% -> 73-75%, 45-49% within 30 px of the racket, 0.4-0.8 false positives per frame on the hitter.** Moving-hitter training bank + fine-tune -> **ball eye v4: recall with a moving hitter 92.6-94.5% (near the racket 86-90%), false positives on the hitter 0.02 per frame, no regression on the standard d2 set (real 97.4 vs 97.9%, twin 98.6 vs 98.3%); in-distribution only (the same procedural hitter), not the default until a real-frame replay**. Person watch (report only): head depth + LiDARs stop at a true distance of 1.08-1.13 m in all approach scenarios, 0 misses, 0 false stops; head depth alone misses the right side and behind (as designed: the LiDARs cover those). |
| 4. Swing reading | Reader (MLP on 9 frames of 2-D keypoints in the head stereo) trained on 400 procedural players. On **held-out procedural players**: landing error 27.8 cm vs 48.6 cm for no reading, direction 1.65 deg, contact 7.4 cm, timing 5 ms. **On 274 real OpenTTGames strokes: worse than a constant guess** (52.6-59.1 cm vs 37.7 cm). A ridge model *trained on real strokes* (leave one video out) also finds nothing (>= 41 cm vs 38, left/right at chance). **Twin returns with vs without reading** (3 seeds x 30): no change at 0.3 / 0.6; at 1.0 rad/s gentle 53.3 vs 55.6%, DeepMind 50.0 vs 46.7%. The oracle (true launch state) gives 54.4 / 56.7%. **Not a P2 lever on this evidence.** |
| 5. Human-shaped strokes | Backswing / follow-through leaning toward the human directions (back and down, forward and up), solved as an LP *inside* the ramp's and stop's limits; check_plan unchanged; falls back to straight. At 1.0 rad/s: **54.4 vs 55.6% gentle, 50.0 vs 46.7% DeepMind (noise level), 0 faults, 56-66% of plans shaped**. The blade path is 10-11 deg from the human backswing and 11-12 deg from the follow-through (straight: 20 / 25 deg). At 0.3 rad/s the planner makes no stroke plans, so there is nothing to shape. Side-by-side render: shaped and straight look almost the same; at this cap the G2's stroke is ~20 cm of blade travel and **reads as a block / push, not a human stroke**. |

The run's main lever for P2, earlier prediction from the hitter's body, **did not deliver**. The twin shows the
ceiling is small even for a perfect reading: the oracle adds +10 points on DeepMind shots and nothing on the gentle feed.
On real strokes the reader trained on procedural players carries no landing information. Neither does a model fitted
to real strokes with these features, from this camera geometry. The useful outputs are the tools: the pose / clip
pipeline, the articulated opponent, the moving-hitter ball-eye bank and the v4 eye. There is also a concrete safety
finding for the eye: a moving hitter costs a quarter of v3's detections. v4 recovers most of that in the twin;
real frames with a real person are untested.

---

## Stage 0 -- self-body clearance along every planned swing

Files: `roplay/rally/swing.py` (`SWING_BODY_GAP`, `body_need`, `check_plan(..., body=True)`), `roplay/rally/rally_play.py`
(`_correct`: the late re-aim refuses `"robot body"`), `tests/test_rally_swing_body.py` (3 tests),
`tests/data/rally_swing_body_case.json` (run 2's worst plan), `scripts/analysis/swing_body_gap_probe.py`.

The rule: `Rally.body_gap(q)` (the IK body model's minimum gap, in its scaled units; 0.01 ~ 5 mm real, the routes'
`BODY_GAP_M` rule) must stay >= `SWING_BODY_GAP` at every 5 ms sample of the planned swing and at the stop pose. A swing
may leave a pose that is already nearer than that (`body_need` = min(need, gap at start)), but may never come closer.
The study switch `rally._study_no_body_check` restores the old rule for the cost runs only.

Where run 2's -13 mm came from: base config at 60 fps (no ready pose, flat spin prior). 9 of 336 plans were under 0.01,
the worst planned at -14.4 and measured at -13.8. The P2 config at 30 and 60 fps had none on seeds 2 / 7 / 11; 7 extra
seeds under the old rule had 2 plans below 0 (min -18.4).

| run (3 seeds x 30 unless noted) | old rule | new rule | refused |
|---|---|---|---|
| P2 0.3 rad/s gentle | 20.0% | 20.0% | 0 |
| **P2 1.0 rad/s gentle** | 55.6% | **55.6%** | 0 |
| P2 1.0 rad/s gentle, 10 seeds | 164/300 = 54.7% | **166/300 = 55.3%** | 2 plans |
| P2 1.0 rad/s DeepMind | 46.7% | 46.7% | 0 |
| base, 60 fps, 1.0 rad/s | 37.8% (run 2) | 40.0% | 11 plans + 9 re-aims |
| P1 0.3 rad/s attack | 65.6% | 65.6% | 0 |
| P1 0.3 rad/s DeepMind | 60.0% | 60.0% | 0 |

All 0 faults. **P2 per seed (new rule, 10 seeds):** 2: 67, 7: 63, 11: 37, 3: 67, 5: 33, 13: 53, 17: 77, 19: 43, 23: 57,
29: 57%. More seeds keep the mean above 50% (55.3%), but three seeds out of ten don't. P2 is met on average; it is
not robust per seed.

Needs the robot: the IK body model's margin against the real G2's shell. `SWING_BODY_GAP` is a model gap; the real
clearance is unmeasured.

## Stage 1 -- data survey

Searched without the company's or the user's names. "Verified" means the licence text was read; everything else is
as stated by the source.

**Used**

| item | URL | licence | use here | size |
|---|---|---|---|---|
| OpenTTGames (7 test videos + game_3, game_4) | https://lab.osai.ai/ (`datasets/openttgames/data/*.mp4/.zip`) | **CC BY-NC-SA 4.0 (verified)** | **eval only, not for training shipped models**; clips flagged `eval_only=True`; never in a trained artifact | 14 GB under `data/pingpong/openttgames/raw` (not committed) |
| DeepMind competitive robot TT ball states | https://github.com/google-deepmind/competitive_robot_table_tennis | CC-BY-4.0 data, Apache-2.0 code (verified) | DeepMind shot mix, spin prior, reader training shot mix (already `data/pingpong/rallies.json`) | in repo |
| RTMW-l whole-body 2-D (rtmw-dw-x-l cocktail14, 384x288, ONNX) | https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip | Apache-2.0 (weights as released). Its training mix includes datasets with research-only terms: **legal check before shipping** | OpenTTGames pose (eval pipeline only) | 229 MB ONNX + 213 MB zip (`models/pose/`, not committed) |
| torchvision Faster R-CNN ResNet50-FPN v2 (COCO) | https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth | BSD-3 (torchvision); COCO-trained | person boxes for the eval pipeline | 167 MB (`models/torch_home/`, not committed) |

**Surveyed, not used**

| item | URL | licence (as stated) | commercial? |
|---|---|---|---|
| Extended OpenTTGames (stroke / outcome labels) | https://github.com/moamal01/table_tennis_data | CC BY-NC-SA 4.0 (verified) | no |
| TT4D (146 h broadcast; 3-D ball + spin, skeletons, SMPL) | https://nimsi123.github.io/tt4d/ | CC BY-NC-SA 4.0 repo, YouTube source, SMPL meshes | no (57 GB, not downloaded) |
| TT3D (130 multi-view 3-D trajectories) | https://github.com/cogsys-tuebingen/tt3d | code MIT, data unstated | eval only until clarified |
| BlurBall (~64k frames with blur labels) | https://github.com/cogsys-tuebingen/BlurBall | code MIT, data unstated | eval only until clarified |
| SpinDOE (spin trajectories) | https://github.com/cogsys-tuebingen/spindoe | Apache-2.0 repo; project BibTeX says CC BY-NC-SA | confirm |
| Robot-vs-elite match states | https://sonyresearch.github.io/ace_public/data/ | not stated | ask |
| P2ANet / TTStroke-21 / RacketVision / TTHQ / SPIN | https://github.com/Fred1991/P2ANET, https://github.com/OrcustD/RacketVision | research / unclear / not released | no |
| TTMD6 (9k strokes, 120 Hz mocap, 14 joints + paddle) | https://pmc.ncbi.nlm.nih.gov/articles/PMC10861488 | article CC BY 4.0, data licence unstated | ask the authors (best stroke mocap) |
| TTSwing (racket IMU, 93 players) | https://datadryad.org/dataset/doi:10.5061/dryad.0zpc8677f | Dryad (usually CC0, unverified) | probably |
| T3Set (2 cameras + IMU, 8.6k strokes) | https://github.com/jima-cs/T3Set | unverified | unknown |
| AMASS / HumanML3D / BABEL, Motion-X | https://github.com/IDEA-Research/Motion-X | non-commercial | no |
| SAM-3D-Body + MHR body model | https://github.com/facebookresearch/sam-3d-body, https://github.com/facebookresearch/MHR | SAM License (no NC clause; legal check) / Apache-2.0 | likely, after legal |
| MediaPipe Pose | -- | Apache-2.0 | yes |
| NLF, 4DHumans / WHAM / TRAM / HaMeR, TokenHMR, GVHMR, SMPLer-X, WiLoR | https://github.com/isarandi/nlf | NC weights or SMPL / MANO | no |

**Twin table check:** `ballistics.TABLE_X / TABLE_Y` = 1.37 / 0.7625 m (2.74 x 1.525), net 15.25 cm: ITTF (verified
against the rules' dimensions). The OpenTTGames calibration uses the same table, so lifted clips and the twin share one
frame.

**Installs:** none via uv this run. Downloads: the four "used" items above only.

## Stage 2 -- pose pipeline (eval only: OpenTTGames)

Files: `roplay/rally/human.py` (23-joint skeleton = COCO-17 + index / middle / pinky knuckles per hand; `Clip`, npz+json
I/O, racket from the hand, capsule body, procedural strokes), `roplay/rally/pose2d.py` (RTMW-l ONNX through a TensorRT
engine with a dynamic batch, ORT fallback; Faster R-CNN person boxes), `roplay/rally/pose3d.py` (table-line calibration,
3-D lift), `scripts/pose/ttgames_clips.py` (strokes, outcomes, clips), `scripts/pose/kp_noise.py`.

* **Calibration:** the table-top mask (OpenTTGames segmentation) -> its boundary refined along normals -> four corners ->
  focal length by grid search (900-2400 px) + solvePnP. Corner error < 2.5 px on all 9 videos (f 1315-1435 px).
* **Strokes:** hits are where the ball's 2-D x reverses between tracked segments. Each gets a velocity (linear fit)
  and a landing: the next bounce on the far half, image -> table plane, plus flight time. Ball labels exist only
  around events (-4 / +12 frames), so not every hit gets an outcome.
* **Pose:** the hitter is tracked by box near the table end. RTMW-l runs on 3 crops in 22 ms and the detector takes
  21 ms per frame (RTX 5090 Laptop).
* **Lift:** soft-L1 least squares per clip (60 fps). Terms: reprojection weighted by RTMW score (scores run 0-7;
  weight from 1.5, full at 3.5), bone lengths shared left / right, acceleration smoothness (looser at wrists and
  hands), floor contact, a height prior. Then flipped so the hitter is at +x like the twin's person.

| video | strokes | clips | with landing | f (px) |
|---|---|---|---|---|
| test_1..7 | 18 / 20 / 20 / 26 / 11 / 29 / 20 | 17 / 20 / 16 / 26 / 11 / 25 / 20 | 15 / 16 / 17 / 20 / 6 / 23 / 16 | 1315-1435 |
| game_3 | 126 | 126 | 98 | 1435 |
| game_4 | 144 | 141 | 124 | 1410 |
| **total** | | **402** | **335** (274 pass the contact check and land on the robot's half) | |

**Quality, honestly:**

| measure | value | reading |
|---|---|---|
| reprojection (median per clip) | 0.2-0.35 px | the lift fits the 2-D keypoints tightly, which is not the same as accurate |
| bone-length SD | 1-2 mm | enforced by the cost |
| racket wrist vs ball at contact (image) | **median 73 px** | large. Contact timing / hand keypoints are off by a few frames or tens of cm. Clips with > 150 px are dropped |
| RTMW native jitter (still segments) | body 0.67 px, slow hands 0.91, fast hands 3.64 px | fast hands are 4x noisier |
| extra error from downscaling to the robot's pixels | x0.5: body 0.70, hands 0.75 px; x0.25: 0.96 / 1.09 px | went into the reader's noise model (`KeypointNoise`) |
| lifted wrist peak speed | median 5.9 m/s (p90 13.7); the 2-D lateral part alone 4.4 m/s | plausible for strokes |
| lateral (across the table) axis | the side camera's depth axis | **poorly resolved by a single side view**, the axis that matters most for reading direction |

Not verified: 3-D accuracy against ground truth (no mocap for these videos).

## Stage 3 -- the human opponent in the twin

Files: `roplay/rally/human.py` (`body_segments`, `body_xml`, `HumanMocap`: one mocap body per segment, posed per frame;
`synth_stroke`, `Style`), `roplay/rally/ball_synth.py` (`twin_xml(person_xml=, extra_xml=)`, `make_pair(bg_prev=,
crop_at=)`; defaults unchanged), `roplay/rally/stereo_sim.py` (`HeadDepthRenderer(extra_xml=)`),
`roplay/rally/hitter_scene.py` (moving-hitter render pairs), `scripts/simv2_hitter_eye.py`,
`scripts/simv2_person_watch.py`, `scripts/ball_eye_train.py` (`hbank`, `--hitter-frac`), `tests/test_rally_simv2.py`.

The opponent is the **procedural hitter** (our own kinematic stroke model: ready -> backswing -> quintic forward swing
-> follow-through, trunk turn, 2-link arm IK, disguise; the racket meets the ball at the shot's launch point). Clips
from video are eval only, so they are not used to animate anything that trains a shipped model. The renders use the
twin's own scene, robot head-photo floors and skies, and procedural people.

**Ball eye with a hitter in frame.** Held-out footage: 300 frame pairs per head pitch, held-out photos, the same ball
/ table / lights / noise in all three variants. Ball eye **v3** (current default, threshold 0.35), recall on balls with
>= 35% visible:

| head pitch | variant | recall | before contact | 0-100 ms after | 100-400 ms after | ball within 30 px of racket | FP / frame | FP on the hitter / frame |
|---|---|---|---|---|---|---|---|---|
| ball-eye pose | old 4-capsule stand-in (static) | 100% | 100% | 100% | 100% | 100% | 0.003 | 0.0 |
| ball-eye pose | moving hitter | **75.5%** | 68.5% | 48.6% | 93.4% | **47.1%** | 0.46 | 0.44 |
| ball-eye pose | hitter + crowd | 75.0% | 70.7% | 48.6% | 90.1% | 49.0% | 1.29 | 0.48 |
| +0.18 rad (reader's view) | stand-in | 99.7% | 100% | 100% | 99.3% | 100% | 0.013 | 0.007 |
| +0.18 rad | moving hitter | **72.6%** | 64.1% | 39.2% | 90.8% | **44.7%** | 0.89 | 0.73 |
| +0.18 rad | hitter + crowd | 69.9% | 62.1% | 37.3% | 87.3% | 42.6% | 2.53 | 0.81 |

The failure is real, not a render bug. The moving racket blade (red or black) and the hands trigger the net's
two-frame motion cue, and the ball next to the racket is lost. The old stand-in never moved between frames, so v3 never
saw a moving person. Before and just after contact are exactly the frames that matter for an early track.

**Ball eye v4: trained with a moving hitter.** `ball_eye_train.py hbank` renders 800 training pairs
(`roplay/rally/hitter_scene.py`; seeds and photos apart from the eval's). The hitter moves between the two frames, 40%
of pairs have a crowd, the head is pitched 0-0.22 rad, and the racket side is red or black. `train --hitter-frac 0.3`
draws 30% of samples from that bank, half with the ball 2-15 cm from the racket. v4 = v3's recipe (6000 steps, lr
1e-3, same far / still / plain shares) started from v3. 15 min on the RTX 5090 Laptop. Weights
`models/ball_eye/ballnet_v4.pt` (1.5 MB, procedural renders + robot head photos only: clean for shipping).

| head pitch | variant | v3 recall | **v4 recall** | before contact | 0-100 ms after | near racket | FP / frame | FP on hitter |
|---|---|---|---|---|---|---|---|---|
| ball-eye pose | stand-in | 100% | 99.5% | 100% | 100% | 100% | 0.000 | 0.000 |
| ball-eye pose | moving hitter | 75.5% | **94.5%** | 92.4% | 91.9% | **90.2%** | 0.020 | 0.020 |
| ball-eye pose | hitter + crowd | 75.0% | 94.1% | 92.4% | 89.2% | 89.2% | 0.123 | 0.027 |
| +0.18 rad | stand-in | 99.7% | 99.7% | 100% | 100% | 100% | 0.003 | 0.000 |
| +0.18 rad | moving hitter | 72.6% | **92.6%** | 90.3% | 86.3% | **86.5%** | 0.020 | 0.017 |
| +0.18 rad | hitter + crowd | 69.9% | 90.9% | 88.3% | 84.3% | 84.4% | 0.147 | 0.027 |

Regression on the standard held-out d2 set (`ball_eye_eval.py d2 --n 600`, unchanged): real head frames recall 97.4%
(v3 97.9%; 2 balls of 428), false positives 0.045 per frame (0.052); twin 98.6% (98.3%), 0.027 (0.030). **Caveats:**
the hitter test set comes from the same procedural generator as the training bank (different seeds, held-out photos),
so this is in-distribution. Real players, real rackets and real clothes are unverified. The default stays v3 until v4
passes a real-frame replay with a person hitting (robot day).

**Person watch (report only, no safety code changed).** `PersonWatch` -> `SafetyGate.person` (`person_reach_m` 1.1 m)
on an animated capsule person in the twin's head depth and the chassis LiDARs (robot not drawn, `robot_mask=False`).
"True" is the nearest body surface to the shoulder:

| scenario | true min (m) | head depth: first stop at true (m) | misses (true < 1.1, no stop) | head + LiDARs: first stop at true (m) | misses | false stops |
|---|---|---|---|---|---|---|
| hitter playing at their end | 3.23 | never | 0 | never | 0 | 0 |
| walk up the robot's right side | 1.00 | never | **27 frames** | **1.087** | 0 | 0 |
| walk up the left side | 0.54 | 1.082 | 16 | 1.082 | 0 | 0 |
| lean in and reach over the table to the paddle | 0.84 | 1.128 | 0 | 1.128 | 0 | 0 |
| walk behind the robot | 0.30 | never | **74** | 1.093 | 0 | 0 |

So the existing logic behaves as designed with a person-shaped, moving body. The LiDARs cover the head camera's blind
sides. What this does **not** show, and should be written up for the safety owners: (a) the stop fires *at* 1.1 m with
zero margin for a walking person (1.2 m/s); the watch's frame latency and the arm's braking distance are not modelled
here. Run 2 measured 3-4 cm of stopping travel in the twin, with the robot's braking unmeasured. A person reaching
fast could close tens of cm inside one 30 Hz frame plus braking. (b) The head-only watch's left/right asymmetry
(misses on the right side) is mount geometry. (c) Only the head's depth was rendered with noise; LiDAR range noise was
2 cm. No change proposed to the gate itself: these belong to a robot-day measurement of watch latency + braking.

## Stage 4 -- swing reading

Files: `roplay/rally/swing_read.py` (robot views from the snap_1205 factory extrinsics, keypoint noise, features,
`SwingReader`, `Prior`, `PriorFlight`, `TwinSwingRead`), `scripts/swing_read_train.py`, `scripts/swing_read_real.py`,
`scripts/analysis/swing_read_real_cv.py`, `roplay/rally/rally_play.py` (the early-plan hook), `scripts/rally_eval.py`
(`--swing-read model|oracle`, `--read-view`, `--read-noise`, `--read-t`), `scripts/rally_read_matrix.sh`,
`models/swing_read/reader_{stereo_up,stereo}.pt` (2.7 MB each, committed: trained on procedural data only).

**Camera geometry (factory extrinsics, snap_1205):** at the twin's rally-stand head pitch, the head *colour* camera
looks 51 deg down and sees neither the far end nor the hitter. The head *stereo* (assumed lens, fx 1100 at full res)
looks 39.8 deg down: hips, elbows, wrists, hands mostly in view, shoulders and head cut off, knees hidden by the
table. Pitched up 0.18 rad ("stereo_up") it sees the whole upper body. The reader uses the stereo; the head pitch
for reading is a robot-day choice (it trades against the ball eye's near-table view).

**Reader:** 9 frames at 30 Hz up to the decision time (t_last in [-100 ms, +33 ms] around contact). Inputs are 2-D
keypoints projected into the robot's view with the measured noise, dropouts and table / net occlusion, relative to
the hips. Outputs: contact time / point, launch velocity, spin class, landing. MLP trained on 72k samples from 400
procedural players (heterogeneous `Style`s: height, hand, stance, tempo, disguise).

| held-out procedural players (14.6k) | landing | lateral | depth | direction | speed | contact pt | spin class | timing |
|---|---|---|---|---|---|---|---|---|
| stereo_up | **27.8 cm** (p90 55) | 9.7 cm | 21.7 cm | 1.65 deg | 0.40 m/s | 7.4 cm | 71% | 5.2 ms |
| stereo (twin pitch) | 30.4 cm | 12.4 cm | 22.4 cm | 2.16 deg | 0.42 m/s | 8.2 cm | 68% | 6.3 ms |
| no reading (training mean) | 48.6 cm | 34.9 cm | 27.6 cm | 9.0 deg | 0.60 m/s | 50.6 cm | -- | 33 ms |

stereo_up by decision time: 75-100 ms before contact 31.0 cm, 0-60 ms before 27.0 cm, after contact 25.1 cm.

**Real strokes (OpenTTGames, eval only, 274 strokes, 5 noise draws each):**

| reader / guess | landing median | y corr | x corr | left/right (majority 51%) | flight time error |
|---|---|---|---|---|---|
| reader stereo_up, t_last 0 | 59.1 cm | 0.14 | 0.09 | 57% | 0.26 s |
| reader stereo, t_last 0 | 52.6 cm | 0.00 | 0.13 | 51% | 0.21 s |
| reader stereo_up, t_last -67 ms | 58.6 cm | 0.11 | -0.01 | 54% | 0.27 s |
| best constant (the real labels' own mean: a cheat) | **37.7 cm** | -- | -- | -- | -- |
| synthetic training mean | 43.9 cm | -- | -- | -- | -- |
| ridge on real strokes, leave-one-video-out (eval only; nothing kept), best lambda | 41.2 cm (vs 38.1 its own mean) | -0.04 | -0.02 | 46% | -- |

**Verdict: no transfer.** The reader trained on procedural players is worse than guessing the mean on real strokes.
A linear model fitted to real strokes with the same features finds no landing signal either. Likely causes, in order:
(1) the side camera can't resolve the hitter's lateral motion, which is exactly the cue for direction; (2) contact
timing and hand keypoints are noisy (73 px median contact error); (3) the procedural strokes are too clean and too
faithful to the shot (a model of ours, not people). Real players disguise, and their strokes vary for reasons other
than the target. The data can't separate (3) from (1)-(2). A labelled multi-view or robot-view recording is the only way.

**Early plan in the rally (twin).** When the reader has a read and the track hasn't settled, `_one_ball` builds a
`PriorFlight` and asks the same planner. Every early plan goes through the same `check_plan`. Refine / re-aim wait
for a settled track; a real track over `max_safe_ball_speed_ms` stops the early plan smoothly (`smooth_stop`) and
holds. Twin stand-in: on each of the person's hits, the procedural hitter's stroke for that shot (one `Style` per
seed the reader never saw), observed and read. Oracle = the true launch state and spin.

| cap (rad/s) | shots | no reading | reader | oracle |
|---|---|---|---|---|
| 0.3 (robot) | gentle | 20.0% | 20.0% | -- |
| 0.3 | DeepMind | 26.7% | 26.7% | -- |
| 0.6 (twin) | gentle | 21.1% | 23.3% | 22.2% |
| 0.6 | DeepMind | 27.8% | 26.7% | -- |
| 1.0 (twin) | gentle | **55.6%** (67 / 63 / 37) | 53.3% (60 / 57 / 43) | 54.4% (63 / 53 / 47) |
| 1.0 | DeepMind | 46.7% (40 / 57 / 43) | 50.0% (60 / 40 / 50) | **56.7%** (57 / 60 / 53) |

All 0 faults. Safety aborts `too_close_to_table` (the gate ending a rally, not a fault) at 1.0 gentle: 2 base, 5
reader, 7 oracle; DeepMind 1 / 3 / 1. Early plans raise them (cause not isolated: re-plans from an early stroke's
moving arm are the suspect).

Why so little: at 0.3 and 0.6 rad/s the planner's failures are "no face / push at this cap lands it". That screen
depends only on the ball's contact state, not on time (verified: oracle prior and real track fail the same balls).
Earlier knowledge can't help there. At 1.0 the binding constraint is the run-up ("not enough time"); early plans
exist for ~50% of reads (46-59 of 90) and the oracle helps DeepMind shots by +10. On the gentle feed the settled track
arrives early enough anyway. The reader's twin errors (contact 5-6 cm, velocity 0.5 m/s, timing 4-5 ms) come from the
procedural hitter it was trained on, so even the reader column is optimistic.

## Stage 5 -- human-shaped robot strokes

Files: `roplay/rally/stroke_shape.py` (`HUMAN_SHAPES`, `StrokeShape`, the LPs, `blade_dirs`), `roplay/rally/lowcap.py`
(`LowCapStroke.shape`; `_build(..., shaped=)`; `_plan` tries shaped then straight, each through `check_plan`),
`scripts/analysis/stroke_shapes.py`, `scripts/rally_shape_matrix.sh`, `scripts/simv2_stroke_render.py`,
`tests/test_rally_simv2.py::test_shaped_strokes_keep_contact_and_limits`.

**The shape** (stroke frame: e1 = the return's way out, horizontal; e3 = up). The racket hand 0.12 s before and after
contact:

| source | n | backswing (e1, e3) | follow-through (e1, e3) | magnitude at -0.12 s |
|---|---|---|---|---|
| procedural, forehand (**the seed**) | 334 | (-0.835, -0.550): 33 deg below horizontal | (0.718, 0.696): 44 deg up | 35 cm |
| procedural, backhand | 66 | (-0.861, -0.508) | (0.693, 0.721) | 37 cm |
| OpenTTGames forehand (eval only: a check, not a seed) | 115 | (-0.805, -0.593) | (0.769, 0.639) | 8 cm |
| OpenTTGames backhand | 159 | (-0.814, -0.580) | (0.831, 0.556) | 14 cm |

Directions agree within 3-5 deg in the plane the side camera resolves. Real hand travel is ~3x smaller (the lift's
smoothing probably damps it). The lateral part is set to 0.

**Retargeting at a low cap.** Lessons from the first two attempts are in the module doc. Placing the blade along the
human direction with full IK gave ramps of ~8 rad/s; holding the face costs ~7x the joint travel of the straight push
direction, which drives every joint at the cap. The version kept: the quintic ramp from rest at the backswing pose into
the cruise (contact pose and push unchanged) is linear in that pose. An LP picks the pose furthest along the human
direction (minus off-axis travel) subject to every joint's ramp velocity <= cap and acceleration <= limit at 24 samples,
max-joint distance <= 2x the straight one's, and the blade >= 6 cm over the table top. The straight pose is always
feasible. The same is done for the stop. The gate and body rule are checked on the poses, then `check_plan` on the
whole plan; on any failure the straight stroke is used for that choice.

| cap | shots | straight | human-shaped | shaped share of plans | back / follow deg from human (shaped vs straight) |
|---|---|---|---|---|---|
| 0.3 | gentle | 20.0% | 20.0% | 0 (no plans at 0.3) | -- |
| 0.3 | DeepMind | 26.7% | 26.7% | 0 | -- |
| 1.0 | gentle | 55.6% (67 / 63 / 37) | 54.4% (67 / 50 / 47) | 170 / 303 = 56% | 10.0 / 11.1 vs 20.1 / 25.8 |
| 1.0 | DeepMind | 46.7% (40 / 57 / 43) | 50.0% (50 / 57 / 43) | 127 / 193 = 66% | 10.9 / 12.2 vs 20.7 / 24.1 |

0 faults; table aborts 0 / 0 shaped vs 2 / 1 straight. Shaped plans fall back to straight mostly because staging at the
shaped pose takes longer (1.0-1.5 k planner calls per ball say "no time to stage") or the gate refuses a lower
backswing near the table end.

**"Looks natural" check** (`out/ping_pong/simv2/stroke_render/side_by_side.jpg`, `paths.png`, copied to
`docs/research/ping_pong_simv2_1206/`): human (procedural, turned to the robot's end), G2 shaped, G2 straight,
side-on at -0.3 ... +0.2 s. My reading: the shaped stroke has a deeper, lower backswing (-10 / -7 cm vs -8 / -5 cm from
contact) and a higher finish (+12 vs +7 cm). In the render the two G2 strokes are hard to tell apart. At 1.0 rad/s the
whole stroke is ~20 cm of blade travel against ~50 cm for the human, so it reads as a block / push either way. A stroke
that *looks* human needs blade speed the cap doesn't allow. The shape is a cheap, safe default (no return cost
measured), not a visible change. Not verified by anyone else: the "natural" judgement is mine, from the render.

## What is verified vs assumed

| verified (in this run) | assumed / unverified |
|---|---|
| body check refuses run 2's case; cost table above | the IK body model vs the real G2 shell |
| OpenTTGames licence text; DeepMind CC-BY-4.0; table dimensions | RTMW / COCO training-data terms for any shipped use (eval only here) |
| calibration corner errors; lift residuals; keypoint noise measured on RTMW | 3-D accuracy of the lift (no ground truth); contact timing (73 px) |
| reader numbers on held-out procedural players and on 274 real strokes | the head stereo lens (fx 1100 assumed), the head pitch for reading, robot-view keypoint noise |
| twin returns with / without reading, oracle, shapes (3 seeds x 30) | twin ball / rubber / arm models; limits from the profile (unverified until R1) |
| ball eye v3 / v4 on held-out twin footage with a moving hitter | real hitters, real rackets, real lighting; v4 on real frames |
| person watch with an animated body in rendered depth / LiDAR | watch latency, LiDAR noise, the arm's braking on the robot |

## What needs the robot

1. Watch latency + braking distance with a person approaching (the 1.1 m stop's real margin).
2. The head pitch for reading vs the eye's near-table view; the stereo lens.
3. A recorded, labelled set: robot-view (or multi-view) video of real hitters + the ball tracker's outcome. The only
   way to know whether swing reading carries signal from the robot's viewpoint. Commercial-clean by construction.
4. Ball eye v4 on real frames with a real person hitting (the replay protocol in docs/research/ping_pong_ball_eye.md).
5. The body check's model margin against the real shell (R1 arm step).

## Next steps

* Swing reading: stop investing in procedural-trained readers. If pursued, record the set in item 3 first. Consider
  TT4D (NC) only as an eval of whether broadcast skeletons carry direction, never for training.
* Ball eye: make v4 (or a v5 with more hitter data) the default only after a real-frame replay. Add hitter-motion
  negatives to the robot-day eye check.
* P2 robustness: the 3 weak seeds (5, 11, 19) dominate. Look at their shot mixes (wide balls, run-up) before new levers.
* Shapes: keep `--shape human` off by default; it costs nothing measurable but changes nothing visible at 1.0 rad/s.
* Safety owners: zero-margin stop for a walking person (stage 3); propose measuring, not changing, the gate.

## Files and sizes (not committed)

`data/pingpong/openttgames/raw` 14 GB (OpenTTGames, NC); `models/pose/` 644 MB (RTMW ONNX + engine);
`models/torch_home/` 168 MB; `out/ball_eye/hbank_train` 6.6 GB (moving-hitter bank, regenerable); `out/ping_pong/simv2/`
~290 MB (clips, eval rows, frames). Committed: code, tests, `models/swing_read/*` (5.4 MB, procedural only),
`models/ball_eye/ballnet_v4.pt` (1.5 MB), `docs/research/ping_pong_simv2_1206/` (summaries + example images; no OpenTTGames-derived rows).
