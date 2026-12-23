# Ping pong ball detection against ground truth (12-18, pp10-detect + pp-detect2 + pp-detect3 + pp-detect4)

## Fourth pass (pp-detect4, branch `pp-detect4`, 12-18 early morning)

Scorecard `scripts/pp_detect_score.py`, truth pass 2, the robot's predictor (`--filter spin`) unless noted. Every row
is given on the held-out runs (150301, 153004, 153525: whole runs) and on all six runs. "before" = detect2
(`ROPLAY_BALL_DETECT2=1`), "after" = `ROPLAY_BALL_DETECT2=1,multi,still_span,bounce_slack`. Machine-readable:
`pp_detect4_*.json`.

### TL;DR

- **Multi-ball tracking passes the gate. In-play recall: held-out 95.2 -> 100.0 %, all six 96.3 -> 98.3 %.
  Precision: held-out 95.5 -> 96.9 %, all six 96.6 -> 97.1 %.** No in-play row got worse beyond noise on either split.
  The in-play misses on all six runs went from 20 to 9; on the held-out runs from 9 to 0. It is opt-in: three new
  `ROPLAY_BALL_DETECT2` keys, not in `DETECT2_ON`.
- **Latency (Spark GB10, GPU pass, 2 cores pinned): +0 ms on the pp-detect3 bench pairs. On pairs where a resting
  ball is being followed, +1.1 ms p50 / +1.5 ms p90; with an fp16 matmul loading the GPU at the same time, +0.9 /
  +2.6 ms p90.** The CPU and GPU passes give the same sightings.
- **Honest covariance (`ROPLAY_BALL_HONEST_COV=1`) does not pass. It stays off.** With the measured noise (3 px
  disparity along the ray, 1.5 px across it), the spin fit's contact p90 at 0-0.2 s drops (all six: 30 -> 21 cm and
  42 -> 25 cm). But its p50 at 0-0.1 s rises (6.0 -> 7.5 cm). Predictions that never reach the paddle plane go from 2
  to 9 at 0-0.1 s and from 3 to 13 at 0.1-0.2 s, and the in-play 3D p90 goes from 38 to 57 cm. BallEKF with the same
  covariance is mixed too.
- **Far calibration cannot be fixed honestly offline.** Not enough static balls are in view (36 samples, 7 distinct
  balls, all on two training runs, 1 beyond 3.5 m). The flight-gravity check has 3 flights beyond 3 m, all on training
  runs. Both offsets fitted from the near range push the far depth the wrong way. The robot capture protocol is below
  (about 5 minutes with the user).
- Early pickup of tosses: skipped. It is not cheap: it needs labelled toss crops and a verifier retrain plus a
  held-out check, and by the in-play rule tosses are not in play.

### Step 1: multi-ball tracking (`stereo.StereoTracker._multi_*`, `MULTI_*`; keys `multi`, `still_span`, `bounce_slack`)

Replaying the tracker frame by frame around the 20 in-play misses on all six runs showed four causes for 13 of them
(the rest: an image edge, no candidate, a second ball nearby):
- **4 misses**: the tracker held a ball at rest, and its window kept finding it while a serve came (153004 767-769,
  154420 2686).
- **6 misses**: one wrong fix (a bad right blob, or depth 1.2 m off) set the track's velocity to 18-29 m/s. The 1 m
  gate around the runaway prediction then rejected the real ball for 2-3 frames (153004 1332-1333, 1515-1516, 154420
  2844-2846).
- **1 miss**: the still drop took a toss at its top for scenery. Over 10 sightings the net 3D move is ~0, and at 4 m
  the depth noise hides the rest (145954 212). The same drop at 153004 759 handed the tracker to the resting ball
  before that serve.
- **2 misses**: a bounce whose depth was a few cm off read just under the table top (150301 663, 153004 778).

The rules:
- `multi`: the tracker keeps up to 2 earlier tracks next to the one it follows.
  - When the followed track finds nothing near its prediction, an earlier track that matches again is followed.
    Otherwise a new track starts from a candidate that shows it is a ball in play: either its own speed is at least
    1.5 m/s (its image step from the previous search's nearest candidate, at its paired range), or it lies within
    80 px of the followed ball's last left blob (the same ball after a bad fix threw the prediction off).
  - While the followed track is slow, a challenge search also runs over the whole frame. Slow means under 1 m/s over
    at least 3 sightings, both as the net 3D move and as the median image step. The search checks only moving
    candidates more than 40 px from the followed ball, and the same test lets one of them take over.
  - A first track, started with no track at all, prefers moving candidates.
  - These rules replace "pick the lowest-gap pair", which locked onto a resting ball. It is not an in-play
    classifier: "in play" here means moving at play speed. Over-the-table geometry is still only the acquire box.
- `still_span`: the still drop also needs the left blob to have stayed inside the ball's 0.67 m/s x span in pixels.
- `bounce_slack` (0.12 m): a tracked fix within 0.3 m of the prediction may lie up to 0.12 m under the top.

| in play (spin predictor) | held-out before | held-out after | all six before | all six after |
|---|---|---|---|---|
| recall (186 / 534 frames) | 95.2 % | **100.0 %** | 96.3 % | **98.3 %** |
| ... 0-1.5 / 1.5-2.5 / 2.5-3.5 / > 3.5 m | 100 / 87.0 / 92.5 / 100 | 100 / 100 / 100 / 100 | 98.7 / 94.4 / 91.5 / 91.7 | 98.7 / 99.2 / 96.8 / 91.7 |
| precision (sightings on in-play frames) | 95.5 % (247) | **96.9 %** (258) | 96.6 % (682) | **97.1 %** (695) |
| 3D p50 / p90 (raw fixes) | 10.1 / 45.1 cm | 9.8 / 40.5 cm | 7.6 / 30.5 cm | 7.8 / 31.1 cm |
| flights from a seen hit: found share | 0.94 | 1.00 | 0.93 | 0.96 |
| first live sighting after the hit p50 / p90 | 0 / 100 ms | 0 / 100 ms | 0 / 100 ms | 0 / 100 ms |
| contact 0-0.1 s p50 / p90 (n) | 5.7 / 39.4 (20) | 5.6 / 39.4 (20) | 6.0 / 30.9 (67) | 6.0 / 30.4 (67) |
| contact 0.1-0.2 s | 7.2 / 38.2 (20) | 6.8 / 38.2 (21) | 8.2 / 42.0 (66) | 8.6 / 42.0 (67) |
| contact 0.2-0.3 s | 10.4 / 44.4 (16) | 11.6 / 44.2 (17) | 9.4 / 41.7 (54) | 10.4 / 41.6 (55) |
| contact 0.3-0.5 s | 12.2 / 59.8 (16) | 12.2 / 60.0 (17) | 17.8 / 43.9 (61) | 15.5 / 43.9 (63) |
| predicted 3D in play p50 / p90 | 9.1 / 38.4 | 9.2 / 37.7 | 7.8 / 36.5 | 8.1 / 38.1 |
| tracker ms on the Mac (CPU path, shared) p50 / p90 | 22.7 / 26.9 | 23.2 / 28.2 | 23.0 / 28.5 | 22.6 / 27.6 |

- The contact rows are within noise: the same flights, 1-2 more predictions per bin. The 0.2-0.3 s p50 moves
  +1.0-1.2 cm at level p90; the 0.3-0.5 s p50 moves -2.3 cm (all six).
- **What it costs, as designed**: fewer sightings of balls not in play (all six, recall by class): off the table
  94.1 -> 83.8 % (68 frames), floor 15.0 -> 11.7 % (206), slow 71.1 -> 70.8 %, server end (tosses) 73.0 -> 75.7 %.
  All-balls SAM recall: 73.7 -> 73.4 %.
- Ablation (all six / held-out in-play recall, precision):
  - `multi` alone: 97.9 / 98.9 %, 97.1 / 96.9 %. It keeps more off-table sightings (91.2 %).
  - `still_span,bounce_slack` without `multi`: 96.6 / 96.2 %, 96.6 / 95.6 %.
  - All three: 98.3 / 100.0 %.
- **The 9 misses left on all six runs:**
  - 145954 212: a 4 m serve dropped at its top. Its live depth is 1.4 m short, so the image span rule did not save
    it.
  - 145954 356: at the image edge, u = 1882.
  - 154420 1929: no candidate.
  - 154420 2686, 2840: the tracker on a second real ball that SAM confirms.
  - 154420 2844, 2846: no pair for the ball; the right blobs were wrong.
  - 154420 3298, 3300: a second ball 25 px away was followed.

Latency, GPU pass (`scripts/pp_detect_gpu_bench.py`, variants `gpu_d2` / `gpu_d4`; `pp_detect4_gpu_bench.json`).
The setup: Spark GB10, 2 cores pinned. A 6-core nav sim shared the machine, so absolute times are ~5 ms above
pp-detect3's quiet run. Compare within a row.

| Spark, ms p50 / p90 | detect2 | + multi rules | added |
|---|---|---|---|
| A: 153004 pairs 1325-1409 (the bad-fix serve; pp-detect3's set), 2 repeats | 19.8-20.1 / 23.0-23.2 | 19.7-19.9 / 22.4-22.5 | -0.2 / -0.6 |
| B: 153004 pairs 740-799 (a resting ball followed, then a serve), 2 repeats | 19.2 / 22.1-22.2 | 20.3 / 23.6-23.7 | **+1.1 / +1.5** |
| B with an fp16 4096 matmul loop on the GPU | 23.3 / 26.4 | 24.2 / 29.0 | +0.9 / +2.6 |
| B before the challenge search was cut to moving candidates | 19.6 / 22.6 | 20.9 / 25.1 | +1.3 / +2.6 |

- The CPU and GPU passes with the multi rules: the same sightings on both sets (60 / 76 both, none on one side
  only).
- The extra time is spent only while a slow ball is being followed: the whole-frame blob labelling, and one verify
  call when a moving candidate exists.
- **Thor estimate:** pp-detect3 put detect2 at ~9-10 ms p90 idle and ~24-26 ms under Edge-LLM. The multi rules add
  up to ~1.5 ms p90, and ~2.6 ms on contended frames with a ball at rest, so ~11 ms idle and ~27-29 ms in the worst
  case, against the 25 ms bar. Under contention, detect2 was already at the bar. This is an estimate: it needs a run
  on the Thor.

### Step 2: honest measurement covariance (`ROPLAY_BALL_HONEST_COV=1`; `stereo.honest_cov_cam`, `spin_fit` aniso)

What the measured noise looks like (detect2, matched in-play sightings against the truth, all six runs; the truth's
own error is included):
- Disparity error rms (clipped at 10 px), by range 0-1 / 1-1.5 / 1.5-2 / 2-2.5 / 2.5-3 / 3-3.5 / > 3.5 m:
  3.7 / 4.5 / 3.9 / 2.8 / 2.9 / 1.9 / 3.6 px.
- Lateral error p50: 1.4-2.5 px.
- In pixels, the disparity noise does not grow with range. The depth sigma does, as z^2 / (f B).

What the flag does:
- The tracker hands out sigma z^2 / (f B) x 3 px along the left camera's ray and range / f x 1.5 px across it: 0.15 m
  along the ray at 2 m, 0.6 m at 4 m.
- The spin fit weighs each frame by its full 3x3 covariance (whitened residuals), instead of one isotropic
  sqrt(trace / 3).
- BallEKF takes the covariance as given.
- `head_depth` caps the ball's 1-sigma at 0.12 m under the flag. Otherwise a far ball's depth spread would explain a
  person's points away.

| on the multi sightings, contact p50 / p90 cm (predictions with no plane crossing) | held-out | all six |
|---|---|---|
| spin, the tracker's 12-17 covariance (today) 0-0.1 s | 5.6 / 39.4 (0) | 6.0 / 30.4 (2) |
| spin, honest full covariance 0-0.1 s | 7.9 / 32.1 (3) | 7.5 / 21.4 (9) |
| ... 0.1-0.2 s today -> honest | 6.8 / 38.2 (3) -> 8.0 / 29.0 (5) | 8.6 / 42.0 (3) -> 7.8 / 24.6 (13) |
| ... 0.2-0.3 s | 11.6 / 44.2 (2) -> 11.7 / 23.4 (4) | 10.4 / 41.6 (4) -> 8.3 / 37.9 (11) |
| ... 0.3-0.5 s | 12.2 / 60.0 (1) -> 19.0 / 60.7 (2) | 15.5 / 43.9 (13) -> 13.3 / 43.3 (17) |
| ... predicted 3D in play p50 / p90 | 9.2 / 37.7 -> 11.6 / 54.5 | 8.1 / 38.1 -> 9.6 / 56.9 |
| BallEKF today -> honest, 0-0.1 / 0.1-0.2 / 0.2-0.3 / 0.3-0.5 s p50 | 6.7 / 12.0 / 12.6 / 33.5 -> 7.2 / 13.3 / 12.0 / 29.6 | 5.1 / 7.3 / 12.4 / 19.1 -> 5.5 / 7.2 / 7.8 / 13.3 |
| ... BallEKF 3D at 2.5-3.5 m p50 | 17.6 -> 24.6 | 17.3 -> 22.8 |

- **Not kept.** Contact p90 improves, but p50 at the shortest lead gets worse, and 4-5x more predictions never reach
  the paddle plane.
- Swept on the training runs only:
  - a model-error floor added to each frame (0, 0.5, 1, 2, 4 cm);
  - other pixel noises (3/3, 3/6, 1.6/1.6, 6/6 px);
  - more LM iterations per frame (8).
  None beat the isotropic weighting on the contact rows.
- The likely reason: weighing the tight lateral residuals fully lets the fit chase centroid jitter with spin against
  its prior. The far depth bias (step 3) is systematic, so no covariance removes it.
- Planner time (Mac, one core, 600 sightings, update + 0.6 s path): spin 2.33 / 4.42 ms -> 2.53 / 4.45 ms with the
  full covariance; BallEKF 2.44 / 4.10 -> 2.45 / 4.38 ms.

### Step 3: far-range calibration (`scripts/pp_far_calib.py`; `pp_detect4_far_calib.json`)

Two checks that need no truth label, each with a correction fitted on the training runs and scored on the held-out
runs:
- **Balls at rest on the table top or the floor**, found in the images (the tracker drops still balls). The left
  pixel's ray meets the plane at the true depth, since the table frame was fitted with the table's known size. The
  tracker's own triangulation of the same ball is compared to it.
  - Only 36 samples: 7 distinct balls, all on 151328 and 154420 (training).
  - Table balls at < 1.5 m read +5.5 % (n 20). Floor balls at 1.5-2.5 m read +10 % (n 15; the floor height is
    uncertain by ~3 cm). One floor ball beyond 3.5 m reads -6.5 %.
  - None on the held-out runs.
- **Flight gravity**: per flight (truth pieces: in play, tosses, off the table), SAM's ball centres in both views
  triangulated with the tracker's calibration, then a free constant acceleration fitted. The fall scales with the depth
  scale across the ray.
  - Training runs, fall p50 at 0-1.5 / 1.5-2.5 / 2.5-3 / 3-3.5 m: 11.6 / 12.0 / 8.4 / 9.0 m/s^2 (24 / 9 / 4 / 3
    flights).
  - Held-out: 11.5 / 11.7 / 6.7 m/s^2, and no flight beyond 3 m.
- Fitting a disparity offset on the training runs gives **+3.0 px from the rest balls and +6.0 px from gravity**. Both
  come from the near range, where the stereo reads long (or the near flights fall faster than gravity from topspin and
  drag, which is physics). Both push far depth further short, while the far bias needs about -3 to -5 px.
  - The gravity offset brings held-out 0-1.5 m to 10.2 m/s^2 and leaves 1.5-2.5 m at 7.2.
  - A distance-dependent (2-term) model has no held-out samples beyond 3 m to be checked against.

**Verdict: not honestly possible from these recordings.** Nothing was wired in. Capture protocol for the robot
(about 5 minutes with the user; head in its rally pose; the stage-1 stereo recorder on, as for the sensors runs):
1. Before (no user time needed): record 10 s of the empty scene, and note the table-frame fit (`table.json`) as it is.
2. **Static balls, 60 s, nobody moving.** 12 orange balls, all in the left and right views:
   - 4 on the table's far half, at table x = +0.5 / +1.2 and y = -0.5 / +0.5 (2.7-3.4 m from the head).
   - 4 on the floor beyond the far end line, at x = +1.8 / +2.4 and y = -0.6 / +0.6 (3.6-4.4 m), clear of the
     table's shadow from the head.
   - 4 on a box or stool 0.7-0.9 m high beyond the end line, at 3.5, 4.0, 4.5 m and one off to the side (y = 1.0),
     spread across the image width.
   - Tape-measure each ball from the nearest two table corners (+-1 cm) and write it down. This gives the table frame
     independently of the stereo.
3. **Checkerboard, 2 min.** A rigid A3 board with a known square size, held still for 3 s at 3.0, 3.5, 4.0 and 4.5 m,
   each at the left / centre / right of the image: 12 poses. Its known size gives the range monocularly, and its
   corners give disparity over the whole view. This extends the 1.15-3.21 m fit of the TF baseline and right yaw.
4. **Tosses, 30 s.** The user tosses a ball 0.5-1 m high, 5 times each at 3.5 and 4.5 m: the gravity check where the
   bias is.
5. Offline: `pp_far_calib.py` picks up the rest balls (check its counts against the 12). Fit `d' = d + c0 + c1 d` on
   half of the balls and board poses, check on the other half and on the tosses (9.8 m/s^2 expected). Then refit the
   stored baseline and yaw (`stereo_refine`) over 1-4.5 m and rescore all six runs.

### Notes

- New tests: `tests/test_rally_stereo_detect4.py` covers 6 cases:
  - the keys are off by default;
  - multi leaves a resting ball for one in play;
  - the GPU pass's tracker half matches the CPU path with multi;
  - the honest covariance's shape;
  - the full-covariance spin fit equals the isotropic one when the covariance is isotropic;
  - the full-covariance spin fit discounts depth-only noise.
  `test_rally_stereo_detect2.py` and `test_rally_stereo.py` pass.
- Reproduce:
  `scripts/pp_detect_score.py <runs> --split heldout|all --variant 'd2:1,multi,still_span,bounce_slack' --filter spin`;
  honest covariance: `--filter spin_aniso --filter-cov honest`;
  far check: `scripts/pp_far_calib.py <runs>`;
  GPU: `scripts/pp_detect_gpu_bench.py <stereo> --head T.npy --variants gpu_d2,gpu_d4,cpu_d4`.

## Third pass (pp-detect3, branch `pp-detect3`, 12-18 night)

Held-out runs only (150301, 153004, 153525: whole runs), truth pass 2, scorecard `scripts/pp_detect_score.py`.
"base" = the 12-17 tracker, "detect2" = `ROPLAY_BALL_DETECT2=1`. Machine-readable: `pp_detect3_*.json`.

### TL;DR

- **The balls that matter (in play): recall 94.6 -> 95.2 %, precision 96.3 -> 95.5 %** (186 in-play frames; the
  all-balls 75.4 % is mostly balls on the floor / rolling / at rest). 9 in-play frames missed, 3 of them beyond 2.5 m
  (all three: the tracker was on another ball). 11 flights from a seen hit: found share 0.84 -> 0.94; first sighting
  after the hit p50 0 ms, p90 137 -> 100 ms.
- **Far depth is a calibration problem past ~3 m, not something a filter fixes**. Two checks that need no truth label
  agree: balls lying on the table read ~20 % too near at 3-3.5 m and within +-2-4 % at 1-2.5 m, and far flights fall
  at 7.4 m/s^2 in the raw stereo instead of 9.8. Physics filters (a ballistic fit along each flight, in pixels or on
  the fixes) improve the planner's contact prediction 0.3-0.5 s ahead on the held-out runs. On all six runs they are
  level with the planner's own EKF, and they make the 2.5-3.5 m 3D rows worse. So they did not pass the gate and are
  not wired in.
- **detect2 now runs on the GPU path** (the opt-in, now in `DETECT2_ON`): on the replay it gives the same sightings
  as the CPU detect2 path, frame for frame. Spark GB10 (2 cores pinned): detect2 adds **+1.4 ms p50 / +1.5 ms p90**
  on the GPU path, against +8.5 ms p90 on the CPU path. **Thor estimate: ~9-10 ms p90 idle, ~24-26 ms with Edge-LLM
  generating** (the base GPU path measured 7.3 / 22.7 ms in pp7), against the 25 ms bar. The CPU path with detect2 is
  ~55-65 ms.
- **The far tosses can be recovered from this camera.** They are 5.4-5.9 px in radius, SAM scores them 0.6-0.8, and
  the looser colour rule marks 11-27 decoded px on them. What is missing is a model in the tracker (a desaturated slow
  ball at the top of a toss, rejected by the colour, still and verifier rules), not hardware. By the in-play rule they
  are not in play either.

### Step 1: in-play flag (`pp_detect_score.play_pieces`, `play_kind`)

Each truth piece (one fitted ballistic flight between bounces and hits) is classified from its fit and the table
geometry. A piece is **in play** if all of these hold: speed >= 1.5 m/s; median |vx| >= 1 m/s and at least half
of |vy| (it travels end to end); it passes over the table's length (|x| <= 1.37, |y| <= 1.06, z >= -0.05); it starts
above z = -0.15 (not after a floor bounce or roll); and it is not a junk fit (> 15 m/s). A frame of an in-play piece
lower than z -0.4 counts as floor. The other classes are `server_end` (tosses, juggles), `slow` (rolls, dribbles,
rests), `floor`, `off_table` and `junk`. A piece that starts low over the table and rising, or continues the in-play
piece just before it, is a table bounce. Otherwise a hit starts it, and that hit starts a flight for the
first-sighting row. This approximates "between a hit and the next hit, the net or the floor" with physics only; the
paddle itself is not seen. I checked it piece by piece on the held-out runs (listing in the session).

| held-out, in play | base | detect2 |
|---|---|---|
| recall (186 truth frames) | 94.6 % | **95.2 %** |
| ... 0-1.5 / 1.5-2.5 / 2.5-3.5 / > 3.5 m (n 97 / 46 / 40 / 3) | 100 / 89.1 / 87.5 / 100 | 100 / 87.0 / 92.5 / 100 |
| ... toward the robot (n 162) | 94.4 % | 94.4 % |
| precision (sightings on in-play frames, on that ball) | 96.3 % (242) | 95.5 % (247): 2 sightings, noise |
| 3D p50 / p90 | 9.6 / 34.9 cm | 10.1 / 45.1 cm (2 more far frames matched) |
| flights from a seen hit: found any / found share mean | 10 of 11 / 0.84 | 11 of 11 / 0.94 |
| first live sighting after the hit p50 / p90 | 0 / 137 ms | 0 / 100 ms |
| all balls: recall / precision (SAM) | 73.4 / 92.1 % | 75.4 / 96.1 % |
| recall of balls not in play (detect2): floor / slow / server end / off table | | 19 / 85 / 92 / 89 % (n 115 / 212 / 13 / 36) |

The 9 in-play misses are 153004 767-769 (a serve at 3.2-3.4 m while the tracker held a second ball), 778, 1332-1333,
1515-1516 (no sighting, 1.6-2.5 m) and 150301 663. Recall on the balls that matter is ~95 %. To reach 99 %, the next
thing is to follow more than one ball (or switch to the one in play), not to detect better.

### Step 2: far depth and the planner's contact prediction (`filter_run`, `roplay/rally/flight_fit.py`)

**What the planner consumes.** On the robot, `robot_play` sets `rally.predictor = "spin"`: a `SpinAwareEKF`, which is
a batch least-squares fit since the last hit (drag, Magnus, spin-aware bounce, DeepMind spin prior). The twin and dev
default is `BallEKF` (6 states, gravity, drag and bounce). So a fit across frames already exists. It weighs each fix
isotropically, by sqrt(trace(C)/3). The tracker's covariance assumes 0.3 px of disparity noise, while the measured
noise is 1.6-3 px. The scorecard now runs the cached sightings through the predictor. It reports the in-play 3D
error before and after the predictor, and the predicted crossing of the paddle plane (x = -1.30, rally_play.READY_X)
against the truth's crossing, binned by how long before the crossing the prediction was made.

**Diagnosis (needs no truth labels).**
- The live pixels agree with SAM's ball centres to within 0.4 px of disparity at every range.
- The truth's fit departs from SAM's own disparity by +3.9 px (near) and -5.1 px (beyond 3.5 m).
- Fitting a free constant acceleration to each flight's raw live 3D points gives a fall of 11.6 m/s^2 at 0.6-2.5 m
  and 9.2 m/s^2 at 2.5-3.5 m. Beyond 3.5 m it is 7.4 m/s^2 (4 flights, ratio 0.78).
- Balls on the table (true z +2 cm), live stereo by range: 1-2.5 m within +-2-4 % of range. At 3-3.5 m the reading
  is +12 cm high, i.e. **~20 % too near** (n 8).
So beyond ~3 m the stereo reads short, consistently, both static and in flight: the calibration (TF baseline + 15.2
mrad yaw, fitted on the centre line at 1.15-3.21 m) does not hold past its range. That is a missing model (lens or
mounts beyond 3.2 m), not noise. Near the robot the static depth is right. The extra fall seen there in flight is
most likely topspin after the bounce, which is physics. The truth is itself a no-spin fit, so its near-range 3D
(~5-8 cm) is partly truth error.

**Tried (held-out; d2 sightings; 8 flights reach the plane, 70-80 predictions; p50 / p90 cm):**

| predictor | 3D in play | 0-1.5 / 1.5-2.5 / 2.5-3.5 / >3.5 m | contact 0-0.1 s | 0.1-0.2 | 0.2-0.3 | 0.3-0.5 |
|---|---|---|---|---|---|---|
| raw fixes | 10.1 / 45.1 | 7.3/19.7, 12.9/51.6, 23.0/60.7, 97/104 | | | | |
| BallEKF (twin default) | 8.0 / 47.8 | 5.2/19.0, 14.9/54.9, 18.3/59.6, 90/103 | 5.5 / 25.4 | 11.9 / 25.1 | 10.8 / 18.0 | 36.2 / 64.5 |
| SpinAwareEKF "dm" (**the robot's**) | 9.1 / 38.4 | 5.9/19.7, 12.7/52.3, 20.2/59.6, 94/104 | 5.7 / 39.4 | 7.2 / 38.2 | 10.4 / 44.4 | 12.2 / 59.8 |
| BallEKF, honest covariance (3 px disparity, 1.5 px lateral) | 7.8 / 35.2 | 4.8/15.9, 11.1/51.4, 23.2/59.0, 82/101 | 6.9 / 26.0 | 13.0 / 22.7 | 12.1 / 19.0 | 30.3 / 64.4 |
| flight fit in pixels (no spin, gravity + drag + bounce, <= 24 frames, split on rms > 3 px) | 6.1 / 43.4 | 3.1/14.7, 9.8/52.0, 15.4/61.9, 60/99 | 5.3 / 22.5 | 10.4 / 20.7 | 13.4 / 16.7 | 10.3 / 13.3 |
| FlightEKF (the same fit on the fixes, honest covariance) | 7.0 / 41.5 | 3.2/15.5, 8.5/66.1, 22.7/63.3, 106/113 | 7.3 / 13.1 | 9.5 / 20.8 | 13.7 / 19.4 | 13.5 / 23.8 |

On all six runs (the filter is not trained; ~30 flights), BallEKF / spin / flight fit / FlightEKF read:
- contact 0.3-0.5 s: 14.5/47.3, 17.8/43.9, 12.6/41.6 and 13.9/42.6.
- 3D at 2.5-3.5 m: 17.3/51.4, 17.6/55.9, 17.6/57.8 and 21.2/70.0.
- 3D beyond 3.5 m: 90/147, 94/147, 47/84 and 52/115.

The held-out gain in the 0.3-0.5 s contact row does not survive on all runs, and the 2.5-3.5 m 3D rows get worse.
**Not kept**: `flight_fit.py` (FlightFit, FlightFitPoints, FlightEKF) stays as a scorecard tool
(`--filter ff|flight|spin|ekf`, `--filter-cov px:D,L`) and is not wired into the tracker or the planner. Feeding
fitted positions into BallEKF as fixes (`ff+ekf`) is worse than the raw fixes, because it counts each window twice.

What the planner gets today (held-out, the robot's spin predictor): contact error p50 6-12 cm at every lead up to
0.5 s, with p90 38-60 cm tails. The 6-state EKF has p50 5.5 / 12 / 11 / 36 cm and p90 25 / 25 / 18 / 65 cm at
0-0.1 / 0.1-0.2 / 0.2-0.3 / 0.3-0.5 s. Next, in order:
1. Extend the stereo calibration to 3-4.5 m (static balls or the table's far corners and net posts, against the head
   depth or the table's known size). That is the far bias.
2. Give the spin fit an honest anisotropic covariance (an opt-in in spin_fit plus an `obs_cov` key in the tracker),
   so far depth stops pulling the spin estimate.

### Step 3: detect2 on the GPU path (`stereo_gpu.GpuColour(d2=True)`, `TorchVerifier`; `StereoTracker._locate_points`)

- The colour kernel also produces the left view's loose pixels whose green level moved by >= 10 since the frame
  before, and the right view's loose mask over the whole view. Both come back in the same single copy (3-bit codes).
  The decoded left views (this pair and the frame before) stay on the GPU.
- The verifier runs in torch on windows cut from those frames. Candidates are batched, so there is one forward pass
  and one copy back per call. On CUDA it matches the NumPy net to 1.6e-4 (TF32); on the CPU device to 1e-7.
- No new dependency: torch and torchvision are already in the Thor venv (`configs/thor/venv.lock.txt`: torch
  2.14.1+cu130, torchvision 0.29.2). The Spark venv has the same torch.
- Equivalence: the tracker half on the CPU path's own pixels (`CpuPoints(d2=True)`, variant `d2:1;points=1`) gives
  the same sightings as the CPU detect2 path on every held-out frame (418 + 1141 sightings, all identical).
- The real GPU pass vs the CPU path on 85 pairs of 153004 (two in-play serves): detect2 65 vs 65 sightings, none
  only on one side, 3D difference p50 0.07 / p90 1.9 cm (the decode differs). Base: 69 vs 58.
- `"gpu": True` is now in `DETECT2_ON`, so `ROPLAY_BALL_DETECT2=1` takes the GPU path where CUDA is available.
  `1,gpu=0` gives pp-detect2's CPU-only behaviour; `loose_far` stays on the CPU.

| Spark GB10, 2 cores pinned, 85 pairs (CPU rows x 2 timed loops, GPU rows x 5) | p50 | p90 |
|---|---|---|
| CPU base / CPU detect2 | 7.3 / 9.5 ms | 12.8 / 21.4 ms |
| GPU base / GPU detect2 | 13.0 / 14.4 ms | 14.7 / 16.2 ms |
| ... with an fp16 4096 matmul loop on the GPU | 13.8 / 15.1 ms | 15.8 / 17.0 ms |
| verify call (~10 candidates) | 0.9-1.3 ms | |

On the Spark, the GPU path's floor is the nvJPEG decode (~13 ms), and its Grace CPU cores beat it. **Thor
estimate**: pp7 measured the Thor GPU path at p90 7.3 ms idle and 22.7 ms with Edge-LLM generating. detect2 adds
~1.5 ms on the Spark; allowing for the Thor's slower CPU on the extra labelling and similar kernel-launch cost, that
is +1.5-3 ms. So **~9-10 ms p90 idle and ~24-26 ms under Edge-LLM, at the 25 ms bar**. This is an estimate, not a
measurement: it needs a Thor run of `scripts/pp_detect_gpu_bench.py`, with no ssh from here. The CPU path with
detect2 would be ~55-65 ms (the 12-15 run was 48-54 ms, plus detect2).

### Step 4: the far tosses (`pp_detect3_far_misses.json`; sheet in the session scratchpad)

There are 5 far toss frames with no sighting (153004 1565, 1643, 2218, 2225, 2226), plus 760-763 where the tracker
was on another ball. All are at 3.5-3.8 m and 0.7-0.9 m above the far end.
- Pixel size: 5.4-5.9 px radius at full res (2.7-3 px decoded).
- Motion: 10-25 px per frame (763: 56 px, smeared).
- Colour: saturation 0.51-0.57, hue 0.44-0.55, at the strict rule's edge. Strict pixels 1-80 at full res and 1-18
  decoded; the loose rule gives 11-27 decoded px.
- SAM scores 0.6-0.8, and they are plainly visible in the crops.

**Verdict: recoverable from this camera**, so neither physics nor hardware is the limit. The missing model is in the
tracker: a desaturated slow ball at the top of a toss falls to the strict colour rule, the still rules and a
verifier with few tosses in its training data. A higher-resolution crop mode would help only the smeared case. A
second camera is not needed for these. They are not in play by the step 1 rule (the serve's hit comes after the
toss), so they are an early-acquisition win, not a recall one. The other far misses are balls on the floor (2.5-3 m,
clear 7-8 px balls, not in play) and a ball resting at the net.

### Notes

- `tests/test_rally_stereo.py::test_the_robot_source_pairs_frames_records_and_replays` (0.2 s wall-clock assertion)
  is known to fail on baseline. It passed in this session's run (load dependent) and was not touched.
- Reproduce: `scripts/pp_detect_score.py <runs> --split heldout --variant base|d2:1|'d2:1;points=1' [--filter
  ekf|spin|ff|flight --filter-cov live|px:3,1.5]`; GPU: `scripts/pp_detect_gpu_bench.py <stereo dir> --head
  T.npy [--contend 4096]`. A stale `live_cache/d2:1` from an older verifier was moved to `stale_d2:1_pp-detect2`.

---

Two passes. **Second pass (pp-detect2, branch `pp-detect2`)** first: a better truth, a held-out split by run, and the
opt-in tracker changes that passed the scorecard gate. The first pass (pp10-detect) follows unchanged below it.

## Second pass (pp-detect2, 12-18 PM)

### TL;DR: held-out runs (150301, 153004, 153525: whole runs, never trained or tuned on), truth pass 2

| row | before: 12-17 tracker | after: `ROPLAY_BALL_DETECT2=1` | |
|---|---|---|---|
| recall, truth-visible frames (conf >= 0.5, n 564) | 73.4 % | **75.4 %** | + |
| ... ball moving >= 0.8 m/s (n 430) | 78.6 % | **81.2 %** | + |
| ... 0-1.5 / 1.5-2.5 / 2.5-3.5 / > 3.5 m | 92.8 / 60.1 / 47.6 / 81.1 % | 92.4 / 65.5 / 48.6 / 84.9 % | 1 frame less near (noise) |
| ... speed < 2 / 2-5 / > 5 m/s | 64.8 / 91.5 / 85.7 % | 66.9 / 93.2 / 85.7 % | + |
| ... background table / room / person (n 2) | 90.3 / 63.5 / 100 % | 90.3 / 66.6 / 100 % | + |
| precision, SAM-checked (every sighting checked) | 92.1 % (1494) | **96.1 %** (1559) | + |
| ... at SAM >= 0.4 | 83.3 % | 85.8 % | + |
| sightings with no ball at all (SAM < 0.2) | 118 | **61** | halved |
| 3D error p50 / p90, frames each matched | 7.5 / 56.5 cm | 7.8 / 59.8 cm | more far frames matched |
| ... on the 401 frames BOTH matched | 7.3 / 56.6 cm | 7.3 / 55.8 cm | same fixes |
| flights toward the robot: tracked / found share mean / p50 | 9 of 12 / 0.85 / 0.95 | 9 of 12 / 0.85 / 0.87 | p50 of 12 flights: noisy |
| tracker ms p50 / p90, Mac CPU, interleaved pair by pair (150301 / 153004) | 22.0 / 30.7, 17.8 / 24.0 | 26.4 / 36.7, 21.2 / 29.9 | **+3.4-4.4 / +6 ms** |

Training runs (145954, 151328, 154420; the verifier was trained there, so not an honest number, for scale only):
recall 69.8 -> 72.5 %, moving 78.0 -> 82.2 %, precision (SAM) 88.1 -> 95.1 %.

So: precision moved most (92 -> 96 %, half the false sightings gone); recall +2 points (+2.6 for moving balls), most of
it at 1.5-2.5 m and > 3.5 m. Every row is better or level except **latency: +3.4-4.4 ms p50, +6 ms p90 on the Mac CPU**
-- by the merge-gate rule that is a row that got worse, so it is the user's call (it stays opt-in). 99 % is still far.
What is left is mostly not detection (see "What is still failing").

### Step 1: truth pass 2 (`scripts/pp_truth_samtrack.py`, `pp_truth_label.py trackjobs / fit2 / label2`)

- **SAM tracker**: every plausible first-pass piece seeds 4 fronts (each view, forward and backward); SAM3 follows the
  ball frame by frame in native-pixel crops around an image-space constant-acceleration prediction (gate 28 px + 0.6 x
  speed + 18 px per missed frame; stops after 3 misses, when it leaves the image, or stands still for 8 frames). 620
  fronts, 4495 new SAM balls (stops: lost 403, still 108, left the image 106). Backward fronts run to the paddle / the
  toss; forward ones through bounces and hits, where the colour tracks broke.
- **fit2**: each piece's colour blobs + its fronts' SAM balls; pieces whose observations coincide merged into one flight;
  split at image-velocity reversals; every piece refitted (same ballistic model, exposure offset and outlier rule).
- **label2**: every SAM ball any crop or the tracker saw in that frame counts as evidence (no crop at the live tracker's
  pixels: the truth stays independent of it); a frame where SAM is sure (>= 0.5) of the ball on the piece's pixel is a
  sure frame whatever the piece's rms (longer pieces carry SAM's centres of blurred balls).
- Result, all six runs: truth-visible frames 1472 -> 1730, the scorecard's set (conf >= 0.5) **666 -> 1353**; plausible
  pieces 155 -> 181 covering 1520 -> 1956 frames; piece length p50 / p90 / max 9 / 15 / 22 -> 10 / 18 / 30 frames.
  Held-out: 213 -> 564 truth frames, flights toward the robot 4 -> 12.
- The first pass's 144 `occluded` frames: 37 are now visible (the fit had run past a bounce / hit), 52 still occluded,
  55 no longer on any piece. The live tracker still sees the ball on 61 of the held-out set's 90 `occluded` frames: that
  label stays the truth's weakest.
- Checks: the ball on the table reads z = 1.4 cm (true 2.0, n 193); the fit's 3D vs SAM's own centres triangulated
  (single-frame, noisy itself) p50 3.9 / 8.5 / 12.9 / 54 cm at 0-1.5 / 1.5-2.5 / 2.5-3.5 / > 3.5 m. Weak spot: slow
  pieces of a ball rolling on the floor beside the robot are fitted as flights (gravity, no floor): their depth can be
  off by ~0.4 m (e.g. 153004 #249 reads z -0.34, it is on the floor). They are not in play; they are in the recall set.
- **12-17 recordings: none usable.** `data/robot/pp_1217` holds only `stereo_calib.json`; every `*watchrec*` (pp_1215's
  two 12-17 runs and all of `nav_1217/ping_pong`) carries head depth + LiDAR, no stereo pair (`20261216_154027_sensors`
  is an empty run). Nothing to add until a 12-17-style session is recorded with `sensors`.
- **Held-out split** (`pp_detect_score.HOLDOUT`): 150301 + 153004 (+ 153525, the no-play run: precision only), 31 %
  of the frames, 42 % of the truth frames; `--split heldout|train|all`. The verifier's data refuses held-out runs.
- SAM ran on the Mac (MPS, ~2.1 s per 9-crop call, ~1.2 h): the Spark link moved 0.5-2.5 MB/s, so the 3.4 GB SAM3
  weights would have taken hours (copy stopped, partial copy removed). The Spark trained the verifier.

### Step 2: the learned candidate check (`roplay/rally/ball_verify.py`, `scripts/pp_verify_data.py`, `pp_verify_train.py`)

Why this shape (measured first, a gate-by-gate replay of the base tracker on truth 1): 133 of the 179 misses had the
strict colour blob in both views (the tracker's rules dropped them, not the eye), and the far ball is desaturated (hue
~0.3, saturation ~0.25 at 3-4 m: 0-9 strict pixels even at full resolution, 7-30 looser-rule pixels at 1/2 scale). So:
the looser rule finds, a small CNN decides.

- Data: every whole-frame colour candidate of the training runs, labelled by SAM / the truth only (ball: on a truth ball
  or a SAM ball >= 0.5 -- in play or not; not-ball: inside a window SAM looked at, nothing there): 23.9 k patches, 2857
  balls. (Data v1 also took small blobs in 1/2-scale whole-frame SAM samples as not-ball -- SAM misses far balls there;
  v2 doesn't.) Hard negatives come as they are: orange chairs, the counter edge, faces, arms, the paddle, the logo.
- Net: 24 x 24 patch at the decode scale + the same window of the frame before (9 channels: current, previous,
  difference), 4 conv blocks, ~1.3 M MAC; NumPy inference (BatchNorm folded; no torch needed on the Mac or the Thor's CPU
  path), ~0.35 ms + 0.23 ms per patch. Trained on the Spark (GB10, 40 epochs, ~15 s); on the validation training run
  (151328): balls kept 98.3 %, not-balls dropped 98.8 %. On the held-out truth balls it scores every one of the 546 looser-rule
  candidates on a truth ball >= 0.5 (53 of them beyond 3.5 m); 18 truth balls have no looser-rule blob at all.
- In the tracker (`detect2` keys, `DETECT2_ON`): `verifier` on the whole-frame search's strict candidates;
  `loose_search`: plus up to 6 looser-rule blobs whose green level changed >= 10 since the frame before (colour-and-
  motion; the looser rule alone marks ~100 blobs a frame here, and a first version that searched them all lost the far
  ball among them: recall 62 %, precision 99 %); `verify_window`: the tracked window's candidates too (once a track had
  started, its window took orange chairs, the paddle and arms). With a verifier the CPU path runs (the GPU pass keeps no
  decoded frame).

### Steps 3-5: tried, did not pass the gate (opt-in keys, off)

| step | what | held-out result |
|---|---|---|
| 3 far search | full-res windows: the strict rule gets 0-9 px on a far ball even at full res (above), so a full-res decode (+10-20 ms per JPEG on the CPU) buys the colour rule nothing; `loose_far` (the looser rule in a tracked window beyond 2.3 m) instead | recall 70.9 %, precision 87.6 %: worse |
| 4 pre-warm | `StereoTracker.prewarm_static(frames)`: blocks with colour in >= 80 % of an empty-scene capture are scenery from frame 1 (the recordings have no setup stereo capture: replayed with each run's first 30 frames) | no row changed: with the verifier the early counter-edge sightings are gone anyway (153525: 10 -> 0) |
| 5 far depth | `fuse_depth`: each fix fused with the track's ballistic prediction, noise along the ray z^2/(fB) x 1.6 px, 1 px across | on the 401 common frames p50 7.3 -> 6.3 cm, p90 55.8 -> 57.7; better at 0-3.5 m (p90 14.1 -> 13.5, 52.4 -> 47.9, 61.9 -> 61.0) but > 3.5 m p90 97.5 -> 105.9 (n 39): fails on that row |
| rules | `search_cap` 96, `size_lo` 0.25, `sight_line` (under the top only behind the top), `max_range` 6 m (diagnosed misses) | truth 1: recall 73.7 -> 72.8 %; the misses moved to other gates (`sight_line`: 15 'volume' -> 'acquire', a new track may not start below the top) |

The 3D rows are dominated by range, and there by the truth itself (+-0.5-0.9 m at > 3.5 m) and the far depth bias of
the live fixes; a fusion that helps there needs a longer history (a backward smoother adds latency) or a bias model.

### What is still failing (held-out, after; `scripts/pp_detect_misses.py`, sheets in `~/roplay_data/pp_truth2/misses_d2_verifier,loose_search,verify_window/`)

139 missed frames of 564:

| group | n | examples (run, frame index) |
|---|---|---|
| on / near the floor (z < -0.6 m): balls rolling beside the robot | 34 | 153004 258, 316, 447, 1891 |
| 1.5-2.5 m, no sighting (many: a ball on the floor whose truth depth is short, see step 1; a ball resting on the table at the net) | 31 | 150301 663; 153004 248, 381, 1683 |
| slow (< 0.8 m/s), no sighting: rolling / at rest, dropped by the still rules by design | 34 | 150301 1002, 1026; 153004 346, 501, 1880 |
| > 2.5 m, no sighting: the server's toss and far balls on the table | 11 | 153004 270, 1694, 1697, 2226 |
| > 2.5 m / 1.5-2.5 m, a sighting elsewhere (two balls; the tracker follows one) | 25 | 153004 269, 299, 312, 769; 231, 267 |
| near < 1.5 m | 4 | 153004 1869-1871, 627 |

So most of the remaining misses are balls not in play (floor, rolling, at rest, a second ball): the recall set counts
every ball SAM can see. The tracker-side gaps that matter for play: far tosses (11), the far depth (3D p90 ~1 m at
> 3.5 m), and the tracker following only one ball. Next, in order: an in-play truth flag (exclude floor / resting balls
from recall, or score them separately); the GPU port of `DETECT2_ON` (the looser-and-moving mask in the GPU colour
pass, the verifier as a 1.3 M MAC net on the GPU) so it runs on the Thor's GPU path within the 25 ms bar -- on the
Thor's CPU path the 12-15 tracker already ran 48-54 ms p90; a far-range learned detector (ball_net on full-res far
windows, GPU) for the tosses; more sessions recorded with `sensors` (the truth has 12 flights toward the robot in the
held-out runs: the per-flight rows are noisy).

### Reproduce (pass 2)

```
D=data/robot/pp_1215; export PP_TRUTH=~/roplay_data/pp_truth2       # a copy of pass 1's dir (cands, fit, sam, ...)
PYTHONPATH=. .venv/bin/python scripts/pp_truth_label.py trackjobs $D/*_sensors
~/.venvs/roplay-sam3/bin/python scripts/pp_truth_samtrack.py $PP_TRUTH/2026*                  # ~1.2 h, Mac MPS
for s in fit2 label2; do PYTHONPATH=. .venv/bin/python scripts/pp_truth_label.py $s $D/*_sensors; done
PYTHONPATH=. .venv/bin/python scripts/pp_verify_data.py $D/20261216_{145954,151328,154420}_sensors --out train.npz
python scripts/pp_verify_train.py train.npz --out verify.pt   # GPU host; then ball_verify.export_npz(pt, npz)
for V in base d2:1; do PYTHONPATH=. .venv/bin/python scripts/pp_detect_score.py $D/*_sensors --split heldout \
    --variant $V --samjobs --out ...; done    # then scripts/pp_truth_sam.py on the runs with new jobs, and score again
PYTHONPATH=. .venv/bin/python scripts/pp_detect_misses.py $D/*_sensors --variant d2:1
```
Machine-readable: `pp_detect2_heldout_{base,detect2,detect2_fuse,base_truth1}.json`, `pp_detect2_train_{base,detect2}.json`.
(The tables above were scored with the variant spelled `d2:verifier,loose_search,verify_window`, which is `d2:1`.)

---

## First pass (pp10-detect, 12-18 AM)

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
