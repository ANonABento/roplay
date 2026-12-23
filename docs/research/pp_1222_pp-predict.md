# Ping pong: earlier, better ball prediction (12-22, pp-predict)

Branch `pp-predict-1222` (from `g2-runtime` cff5004f). Real replays, offline twin and the Spark only: no robot. Every
change is opt-in; no default changed. Evidence in `results/pp_1222/pp-predict/`.

## TL;DR

- **New scorecard** `scripts/pp_predict_eval.py`: the robot's predictor fed the detect4 sightings of the 12-16 runs
  one by one, every prediction from the 2nd sighting of a track scored against the truth crossing of the paddle plane
  (x = -1.30). Unlike pp_detect_score's contact rows it also scores predictions made **before** the truth chain starts
  (most chains start at the robot-side bounce). 27 flights, 409 predictions.
- **Today's robot predictor** (spin fit, DM prior, bounce learning): p50 / p90 contact error 5 / 30 cm at 0-0.1 s lead,
  16 / 42 cm at 0.3-0.5 s, 17 / 34 cm at 0.5-0.8 s; before the robot-side bounce 14 / 41 cm; **19 % of all predictions
  (78 / 409) never cross the paddle plane** (path bounces twice short, checks back, or falls).
- **Two causes found, both fixed opt-in** (`ROPLAY_BALL_SEGMENT=1`):
  1. a serve's toss falls vertically, so the EKF's reversal check (x velocity changes sign) never sees the hit; the
     toss frames and the serve share one spin-fit window and the fit bends the flight to explain both (absurd spin).
     Fix: a window whose residual **across the camera ray** (the stereo's precise directions) exceeds 5 cm on any frame
     is refit from later starts and the frames before the launch are dropped;
  2. a far ball's depth noise (0.27 m along the ray at 3.3 m) reads as metres per second between two frames and
     restarts the track (twin flights: n_updates 1-3 for the first 0.3 s). Fix: a reversal must also beat 3 sigma of
     the measured stereo noise.
- **Real-flight prior** (`ROPLAY_BALL_REAL_PRIOR=1`): 23 recorded flights fitted offline with the spin physics. Shared
  fits: drag cd 0.50 -> **0.40**, table friction mu 0.25 -> **0.18**, table e0 stays 0.98, Magnus cm0 stays 0.37.
  Spin: **real serves carry topspin, 56 +- 56 rad/s**; the DM prior says -20 rad/s (backspin) at their 3.3 m/s.
- **Held-out result** (leave-one-run-out, vs the robot today, paired per flight): segment + real prior
  **-2.65 +- 1.2 cm** per flight (15 better / 5 worse of 27), no-crossing predictions 78 -> 48; 0.5-0.8 s lead p50
  16.5 -> 12.7 cm. Segment alone -1.4 +- 1.1 (n.s.), real prior alone -2.25 +- 1.0.
- **Twin, offline (400 flights, the fitted physics, noise model 3)**: the segment rules cut the mean contact error after
  4-8 sightings from 35 / 32 / 30 / 27 / 24 cm to 29 / 24 / 20 / 17 / 13 cm.
- **Opponent cues are not worth building now.** YOLOX-nano + RTMW-m (whole body with hands) run in **0.7 + 0.8 ms**
  as TensorRT fp16 on the GB10 (both views batched). But a realistic hit-time + paddle cue gains -2.2 +- 0.5 cm at the
  2nd sighting and ~0 from the 4th (twin, paired, 400 flights); paddle velocity adds nothing (head stereo at 3.5 m gives
  it to ~1.5 m/s). Only an ideal cue (2 ms, 1 cm, 0.3 m/s) is worth 6-11 cm. On the 16 real serves the pose cue is
  within noise (3-7 flights per bin).
- **Twin noise model 3** (`ROPLAY_TWIN_REAL_NOISE=3`): 1.5 px disparity, 1.7 px lateral, 1 % outliers, no range drops
  (detect4's recall is at or above the twin tracker's own).

## 1. The scorecard (`scripts/pp_predict_eval.py`)

Input: `pp_detect_score.py --export-flights` (new flag): the in-play chains crossing the plane, their truth pieces,
and for each live sighting the chain it matched; the detect4 replay cache (`d2:1,multi,still_span,bounce_slack`).
Each predictor gets every sighting of the run as on the robot (`learn=1`: the BounceLearner in front, as
`LearnedBall`). A prediction counts for a chain when it is made on a track (between resets) that the chain's own
sightings belong to, 0 < lead <= 1.5 s. Phase from the truth: before the net, after the net before the robot-side
bounce, after it. A missing crossing is counted (`nx`) and, for the per-flight mean, as 50 cm.

Caveats: the truth crossing is a no-spin fit of the post-bounce piece; near the robot it is ~4-5 cm off SAM's own
disparity (pp_detect_truth.md), so ~5 cm is the floor. 27 flights in 4 runs, mostly slow guided serves (2-4.4 m/s).

p50 / p90 cm (no crossing), all 27 flights; the two right columns are held out (each run's prior fitted on the others):

| lead | n | EKF (twin) | spin dm | spin dm + learn (**robot**) | + segment | + segment + real prior |
|---|---|---|---|---|---|---|
| 0-0.1 s | 68 | 5.1/19.3 (4) | 6.2/30.4 (3) | 5.0/30.2 (3) | 4.0/30.2 (3) | 4.2/30.8 (4) |
| 0.1-0.2 s | 68 | 7.2/31.6 (2) | 9.5/42.5 (5) | 8.6/41.7 (4) | 6.5/37.8 (3) | 6.8/37.2 (3) |
| 0.2-0.3 s | 68 | 11.7/33.4 (4) | 10.5/41.6 (6) | 10.4/41.6 (5) | 9.3/43.9 (3) | 9.0/42.3 (3) |
| 0.3-0.5 s | 118 | 19.3/45.5 (13) | 16.9/41.8 (28) | 15.6/41.7 (28) | 15.4/41.7 (21) | 15.7/42.5 (13) |
| 0.5-0.8 s | 72 | 17.8/34.7 (21) | 16.0/33.6 (29) | 16.5/34.4 (29) | 14.7/33.5 (22) | **12.7/30.9 (16)** |
| 0.8-1.5 s | 15 | 44.2/59.7 (8) | 33.0/55.6 (9) | 33.5/55.9 (9) | 32.9/55.9 (9) | 33.6/55.9 (9) |
| before the net | 48 | 32.6/46.8 (14) | 27.9/43.7 (16) | 28.8/43.8 (16) | 28.3/43.7 (15) | 23.5/44.0 (12) |
| net -> bounce | 151 | 17.8/41.1 (23) | 14.6/41.6 (38) | 14.1/41.3 (38) | 14.2/41.7 (30) | 13.8/42.1 (21) |
| after the bounce | 210 | 7.3/26.5 (15) | 7.2/32.7 (26) | 6.8/34.2 (24) | 5.9/28.9 (16) | 6.5/31.2 (15) |
| 2 sightings | 35 | 24.1/45.1 (12) | = | 24.0/45.1 (12) | = | = |
| 4 | 31 | 24.1/44.9 (9) | 22.9/44.2 (12) | 21.9/43.7 (12) | 21.9/43.7 (12) | 23.3/40.9 (7) |
| 5-6 | 60 | 20.9/48.4 (11) | 21.4/35.5 (19) | 19.4/34.6 (19) | 19.7/37.5 (20) | 18.8/32.1 (12) |
| 7-9 | 75 | 14.4/35.6 (7) | 12.3/37.9 (13) | 14.6/38.0 (12) | 13.7/34.9 (5) | 11.7/36.4 (4) |
| 10+ | 176 | 7.0/30.1 (3) | 6.5/38.1 (14) | 6.0/38.9 (13) | 5.4/38.3 (2) | 5.4/37.2 (3) |
| per-flight mean +- SE | 27 | 20.4 +- 2.3 | 22.5 +- 2.5 | 22.3 +- 2.5 | 20.8 +- 2.3 | **19.6 +- 2.4** |

Reading it:
- After the robot-side bounce the prediction is good (p50 6-7 cm). The commit window (0.3-0.8 s lead, before the
  bounce) is where the error is: p50 15-17 cm, and a quarter of those predictions have no crossing at all.
- The 2nd-4th sightings' error (~22-24 cm p50, lead ~0.5 s) is unchanged by anything here: the depth of a ball at
  3 m is known to ~0.2 m per frame; only more frames fix it.
- The twin default EKF has fewer missing crossings than the robot's spin fit (52 vs 78), for the reasons below.
- The 22 cm "last plan" error on missed balls (stroke_learning_warp.md §5) is a Warp-twin number; the missed balls'
  last plans were made 0.65 s out. On the real replays the error at that lead is 13-17 cm p50, plus the no-crossings.

## 2. What changed (all off by default)

| flag | files | what |
|---|---|---|
| `ROPLAY_BALL_SEGMENT=1` | `spin_fit.py` (`SEG_M` 5 cm, `SEG_STARTS` 4, `SEG_NOISE_SCALE` 3.5, `_segment`), `ekf.py` (`noise_scale`, `REVERSE_K` 3, `_reverse_ms`) | launch cut by the across-ray residual; reversals must beat the stereo noise |
| `ROPLAY_BALL_REAL_PRIOR=1` (or a path) | `flight_prior.py` (new), `robot_play.configure_returns` (applies it; `real_prior` in its report), `spin_fit.prior_for` (`"lin:a,b,s_top,s_side"`) | cd 0.40, table_mu 0.18, topspin prior 56 +- 56 rad/s, side 0 +- 31 (`results/pp_1222/pp-predict/real_prior_1216.json`) |
| `ROPLAY_TWIN_REAL_NOISE=3` | `stereo_sim.py` (`D3_PX`, `L3_PX`, `OUTLIER3_*`) | detect4-matched twin eye noise; models 1 / 2 bit-identical |

Noise model 3, from the residuals of the 23 flights' robust physics fits (not the truth, which is itself 4-5 px off):
disparity robust sigma 1.2 / 1.6 / 0.9 px at 0-1.5 / 1.5-2.5 / 2.5-3.5 m, lateral 1.2-1.6 px per axis. Against truth
pass 2 the same sightings read 2.0-2.4 px; that is an upper bound.

Cost (Mac, all 4573 sightings, update + path): spin 2.5 / 5.0 / 36 ms p50 / p90 / p99; + segment 3.0 / 9.1 / 36 ms;
+ segment + real prior 3.7 / 11.2 / 46 ms. **The segment rule adds ~4 ms p90 per frame on the rally loop's CPU**
(up to 4 cold fits when a window breaks: 268 cuts in the 6 runs). On the Thor (3 cores) expect ~1.5-2x. Not measured
there.

## 3. Opponent cues (pose / paddle)

Latency (`scripts/pp_cue_trt_bench.py`, Spark GB10, TensorRT 11 strongly typed fp16, `cue_trt_bench_spark.json`),
inference only, p50 / p90 ms: YOLOX-nano HumanArt 0.67 / 1.05 (batch 2: 0.66 / 0.95); RTMPose-m body 0.68 / 0.69;
RTMW-m whole body (hands) 0.73 / 0.81 (batch 2: 0.78 / 0.82). RTMO-s did not convert to fp16 (a mixed-type Mul).
Pre/post-processing not timed; on the GPU it should be < 1 ms. Licences: YOLOX and MMPose (RTMPose / RTMW / RTMO) are
Apache-2.0 code and weights, but the weights are trained on datasets with research-only terms (AIC, MPII, UBody, ...
in Body7 / Cocktail14): a legal check, or a fine-tune on our own data, before a product ships it. Ultralytics (AGPL)
avoided.

What a cue is worth (`scripts/pp_launch_prior_sim.py`; 400 twin flights from the fitted physics, launched from
x 1.45-2.0 m at 3-9 m/s, seen by the real camera pose with noise model 3; cue = a pseudo-sighting at the hit time;
paired mean contact error change, cm, after k sightings; lead p50 0.58 -> 0.34 s for k = 1 -> 8):

| cue (time, across ray, along ray, velocity) | k=2 | k=3 | k=4 | k=6 | k=8 |
|---|---|---|---|---|---|
| hit time only (10 ms) | +0.6 +- 0.2 | +0.3 +- 0.4 | +0.3 | -0.2 | +0.1 |
| wrist pose (10 ms, 10 cm, 30 cm) | -1.8 +- 0.5 | -1.1 +- 0.5 | -0.3 | -0.1 | +0.2 |
| paddle detector (10 ms, 4 cm, 20 cm) | **-2.2 +- 0.5** | **-2.0 +- 0.6** | -0.8 +- 0.3 | -0.2 | +0.2 |
| paddle + velocity (1.5 m/s per axis) | -2.1 +- 0.5 | -1.7 +- 0.6 | -1.2 +- 0.4 | +1.1 +- 0.5 | +0.3 |
| ideal (2 ms, 1 cm, 5 cm, 0.3 m/s) | -11.2 +- 0.9 | -9.3 +- 0.8 | -7.6 +- 0.8 | -5.1 +- 0.6 | -2.2 +- 0.4 |

Base (no cue, segment on) mean error 40 / 33 / 29 / 20 / 13 cm. A realistic cue is worth ~2 cm at the 2nd-3rd
sighting and nothing from the 4th; the velocity cue hurts later (its bias outlives its information). The 1.5 m/s is
generous: two keypoint tracks 6 cm apart at 3.5 m give the paddle's depth velocity to ~10 m/s.

Real serves (`--launch-real`, 16 strokes; hit = the bat wrist's image-speed peak, no ball truth used; launch on the
left camera's ray at the first sighting's range): 3-7 flights per sighting count, paired changes +4.8 +- 5.8 (k=2),
+0.5 (k=3), -1.0 (k=6), -1.5 (k=7) cm. Within noise, as the twin predicts. pp-anticipate's verdict on pose stands;
paddle velocity + hit time do not change it.

**Recommendation**: do not put a pose/paddle model on the robot for prediction. If one runs anyway (social / safety),
the GPU cost is ~1.5 ms a frame; feed its hit time as a segmentation hint, not as a launch prior.

## 4. Twin returns (paired)

PENDING

## 5. Robot slot protocol (one 20-minute session, the robot's own sensors)

Goal: ~300 deliberately varied strokes toward the robot for (a) the flight prior (spin / drag / bounce at real
speeds; today's 23 flights are all slow serves), (b) the far depth calibration (balls at rest at 3-4.5 m), (c) a fair
measure of the opponent-cue timing, should we revisit it. The arm does not move (no swing).

Setup (3 min): robot at its 12-16 stance, table 0.4 m ahead, head at the setup pick.
```
python scripts/play_rally_robot.py check
python scripts/play_rally_robot.py setup            # table fit, session file
python scripts/play_rally_robot.py ballcheck        # static ball height (the bounce learner's dz)
df -h /home/agi                                     # ~26 MB/s of stereo pairs: 20 min ~31 GB
```
Five 4-minute blocks (`sensors` records both head views at 30 Hz + head depth / LiDAR with `--record-watch`):
```
python scripts/play_rally_robot.py sensors --secs-clear 240 --secs-walk 0 --record-watch --yes
```
| block | what the person does (call each stroke aloud; ~60 strokes) |
|---|---|
| 1 serves | 20 short, 20 long, 20 half-long; alternate the robot's left / middle / right |
| 2 pushes + chops | backspin on purpose: 30 push, 30 chop, mixed placement |
| 3 drives | topspin forehand / backhand at rising speed, 60 strokes, 4-9 m/s |
| 4 mixed rally pace | from 2.5-3 m behind the table, free placement, incl. 10 smashes if safe |
| 5 far calibration + disguise | first 60 s: 6 balls at rest on the far half / far end (3-4.5 m from the head), then 10 strokes each from 3 stances with a disguised direction |

Between blocks: copy `data/robot/<run>_sensors` off the Thor (rsync, ~6 GB each) so the Thor disk stays free. Write a
one-line stroke log per block (block, order of calls) next to the run; it is the label set.

Afterwards (offline, no robot):
```
PP_TRUTH=~/roplay_data/pp_truth3 python scripts/pp_truth_label.py cands|tracks|fit ...  # truth (pp_detect_truth.md)
python scripts/pp_detect_score.py <runs> --variant 'd2:1,multi,still_span,bounce_slack' --export-flights f.json
python scripts/pp_predict_eval.py f.json --fit out/prior --pred spin:learn=1 --cand 'seg=1,real={prior}'
python scripts/pp_predict_eval.py f.json --pred spin:learn=1 --pred 'spin:learn=1,seg=1,real=<prior>'   # before/after
```
Pass to keep the flags: the held-out paired change negative beyond 1 SE and no lead bin worse beyond noise; refit
`real_prior_1216.json` from all sessions.

On the robot, check: `[returns] real-flight prior:` in the log when the flag is set; the rally loop's per-frame ms with
`ROPLAY_BALL_SEGMENT=1` (budget: +4 ms p90 on the Mac).

## 6. Open issues / guesses

- 27 flights, 4 runs, slow serves: the prior (cd, mu, topspin) is a fit to one person's serves. Fast drives and
  backspin pushes are unmeasured (protocol block 2-3). The spin slope with speed is left at 0 until the speeds span
  4 m/s (`flight_prior.SLOPE_MIN_SPAN`).
- The planner's path stops at 2 bounces (`ball_physics.fly(max_bounces=2)`); a serve before its own-side bounce never
  reaches the plane there (`lowcap`: "no bounce on our half predicted"), so serves are planned only after their first
  bounce. The scorecard uses 3 bounces to score the predictor itself.
- Far depth bias (stereo reads short beyond ~3 m) is not modelled in the twin nor corrected here.
- The segment rule also cuts at a bounce the physics misses by > 5 cm (it then fits the post-bounce arc alone). With
  the real prior that happens less (261 vs 268 cuts); a bounce-aware variant could keep the pre-bounce frames.
- The robot-entry twin (`play_rally_robot.py returns --twin`, rendered stereo) took > 7 min for 3 points on the Mac
  and was stopped; the returns check used `rally_eval.py` (section 4).

## Reproduce

```
PP_TRUTH=~/roplay_data/pp_truth2 PYTHONPATH=. .venv/bin/python scripts/pp_detect_score.py data/robot/pp_1215/*_sensors \
  --variant 'd2:1,multi,still_span,bounce_slack' --export-flights /tmp/flights.json
PYTHONPATH=. .venv/bin/python scripts/pp_predict_eval.py /tmp/flights.json --pred ekf --pred spin --pred spin:learn=1
PYTHONPATH=. .venv/bin/python scripts/pp_predict_eval.py /tmp/flights.json --fit /tmp/fit --pred spin:learn=1 \
  --cand seg=1 --cand 'seg=1,real={prior}' --cand 'real={prior}'                         # ~4 min, 2 processes
PYTHONPATH=. .venv/bin/python scripts/pp_predict_eval.py /tmp/flights.json --launch-real ~/roplay_data/pp_anticipate/strokes.json \
  --pred 'spin:seg=1,real=results/pp_1222/pp-predict/real_prior_1216.json'
PYTHONPATH=. .venv/bin/python scripts/pp_launch_prior_sim.py --prior results/pp_1222/pp-predict/real_prior_1216.json \
  --cam /tmp/flights.json --n 400 --seg [--cues none,hit_paddle]
python scripts/pp_cue_trt_bench.py yolox_nano.onnx rtmpose_m.onnx rtmw_m.onnx --batch 1 --batch 2   # on the Spark
PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_rally_predict_1222.py
```
