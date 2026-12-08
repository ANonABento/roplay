# Ping pong run 7 (12-07/08): ball-contact prediction, two sim fixes, and how the gripper holds the paddle (twin only)

Twin-only run. Nothing moved hardware; no robot was contacted. The robot profile's `control:` cap (0.3 rad/s) is
unchanged. Caps 1.0 and 2.0 rad/s below are labelled twin parameters. No safety code was touched (safety.py,
motion_gate.py, real_g2.py, speed_cap.py, the gate, swing.check_plan, the self-body check, the person rule).
Every new behaviour is opt-in, with defaults as before, except the two stage-1 sim fixes the brief asked for.
Protocol, unless stated: 3 seeds (2, 7, 11) x 30 balls, gentle feed and DeepMind (DM) shots, caps 1.0 and 2.0,
published-contact ball scene, spin predictor with the DM prior. That is 90 balls per cell, so one cell's binomial
standard error is about 5 points at 50 % and 3-4 points near 15 %.

<!-- STATUS: draft; sections marked TODO are being filled as the matrices finish -->

## 0. Summary

TODO

## 1. Two sim fixes (stage 1, default behaviour changed as the brief asked)

### 1a. The clean return rule is the standard `return_rate`

- `metrics.is_clean_return`: a return counts only if the first table or net touch after the hit is on the
  opponent's half of the table (x > 0, table top). A net cord, our own half, or the floor first means not returned.
- `return_rate` (rally_eval summaries) now uses that rule. The old any-far-bounce rule is kept as
  `return_rate_loose`, and `return_rate_clean` stays as an alias.
- The twin's person re-hits a ball only if it was a clean return. `rally_eval --judge loose` restores the old rule
  everywhere, to reproduce runs 4-6.
- Under the clean judge `return_rate_loose` is close to `return_rate`, because a point now ends at the first bad
  touch. The loose numbers below come from `--judge loose` runs.

### 1b. A dead ball ends the point (`rally_play.dead_ball`)

- A ball at rest or rolling, judged on the last 0.4 s of tracker frames (median height < 4.5 cm above the top, max
  < 8 cm, at least 6 frames), or off the table (below the top's height), ends the point:
  - before our hit, on our half: robot missed (if the robot's bounce was seen) or human missed;
  - after our hit: `return_out` with the reason. Our own return bouncing on our half, or a point running past 3 s,
    also ends it.
- This removes the hang in docs/research/stroke_learning_warp.md section 7.1.
- Tests: `tests/test_rally_judge.py` (6). The full rally suite passed after stage 1: 155 passed, 4 skipped.

### 1c. Runs 4-6 re-stated under the clean rule

The same configs, protocol and seeds, run on this machine (`results/ping_pong_run7_1208/restate.md`).

| config (run) | gentle 1.0 | DM 1.0 | gentle 2.0 | DM 2.0 | mean |
|---|---|---|---|---|---|
| `before` (run 4, upright) | 43.3 | 27.8 | 64.4 | 48.9 | 46.1 |
| `natural_chain` (run 5) | 13.3 | 8.9 | 56.7 | 41.1 | 30.0 |
| `n_-45_-30_0.05+noprior` (run 6) | 13.3 | 23.3 | 67.8 | 50.0 | 38.6 |
| `n_-45_-30_0.05+noprior_reach` (run 6's pick) | 10.0 | 24.4 | 60.0 | 56.7 | 37.8 |
| `u_-45_-30_0.05+reach` (run 6, upright) | 12.2 | 10.0 | 63.3 | 51.1 | 34.2 |

Reproduction under the old judge (`--judge loose`, loose rate first, clean rate on the same balls second), against
the published numbers:

| config | gentle 1.0 | DM 1.0 | gentle 2.0 | DM 2.0 | published (loose) |
|---|---|---|---|---|---|
| `before` | 55.6 / 40.0 | 48.9 / 28.9 | 70.0 / 62.2 | 52.2 / 43.3 | 55.6 / 46.7 / 72.2 / 52.2 |
| `natural_chain` | 18.9 / 17.8 | 20.0 / 14.4 | 53.3 / 48.9 | 51.1 / 41.1 | 18.9 / 17.8 / 52.2 / 51.1 |
| `n_-45_-30_0.05+noprior` | 14.4 / 10.0 | 25.6 / 23.3 | 62.2 / 56.7 | 60.0 / 52.2 | 14.4 / 25.6 / 63.3 / 60.0 |
| `n_-45_-30_0.05+noprior_reach` | 13.3 / 6.7 | 26.7 / 21.1 | 57.8 / 54.4 | 61.1 / 51.1 | 13.3 / 26.7 / 60.0 / 58.9 |
| `u_-45_-30_0.05+reach` | 26.7 / 14.4 | 31.1 / 6.7 | 66.7 / 61.1 | 48.9 / 41.1 | 26.7 / 31.1 / 66.7 / 53.3 |

- The published numbers reproduce within 0-2 balls per cell (one cell, `before` DM 1.0, by 2 points of 90 balls is
  within the run-to-run spread; `u_` DM 2.0 by 4 balls).
- **The loose rule flattered every config, the upright ones most.**
  - `u_-45_-30_0.05+reach` at cap 1.0 drops from 26.7 / 31.1 to 14.4 / 6.7: most of its cap-1.0 "returns" first
    touched the net cord or our own half.
  - Run 4's `before` keeps the most: it is still the best config at cap 1.0.
- Run 6's natural tilt-mount pick (`n_-45_-30_0.05+noprior_reach`) is still the best natural config at 2.0 (60.0 /
  56.7 clean), but at cap 1.0 it returns 10-24 %.

## 2. Contact prediction (stage 2)

### 2.1 How it was measured

- `rally_eval --pred-log DIR` (`roplay/rally/pred_probe.py`, read-only) logs, per seed:
  - every tracker frame with the true ball state;
  - the 2 ms truth log and every launch;
  - every plan and re-plan with the predictor's state (frames, fit, spin prior);
  - the refused re-plans.
- `scripts/analysis/pred_error.py` replays each shot's launch ball-only in the same published-contact scene, with the
  paddle parked. The replay matches the twin's own truth log exactly (0 mm). It then compares each plan's
  predicted ball at its contact time with the true ball.
- It re-makes the same prediction offline with one error source removed at a time:
  - `no_noise`: the true positions at the frames' stamps;
  - `no_latency`: plus the frames still in flight;
  - `true_spin`: spin fixed at the truth;
  - `true_state`: the true state at the last frame through the predictor's physics. This leaves only the
    flight + bounce model;
  - `later_X`: the online predictor, had the plan been made X s before contact.
- Data: runs 4 and 5's configs (`before`, `natural_chain`), clean judge, 24 seed-runs, 2530 plans, of which 509
  were the last plan before contact (`results/ping_pong_run7_1208/pred_error_base.json`).

### 2.2 Where the error comes from

Median error of the last plan at contact, cm (p90 in brackets):

| | all last plans | returned | missed |
|---|---|---|---|
| online (what the planner used) | 7.2 (25) | 6.0 | **19.4** |
| no eye noise | 5.6 (11) | 5.3 | 7.6 |
| no latency | 6.5 | 5.7 | 12.6 |
| true spin | 6.4 | 5.4 | 15.4 |
| true state (model only) | 4.1 (6) | 4.0 | 4.2 |
| same predictor, plan 0.4 s before contact | 7.7 | 7.6 | 8.5 |
| ... 0.3 s | 6.1 | 6.1 | 6.3 |
| ... 0.15 s | 4.4 | 4.4 | 4.5 |
| ... 0.1 s | 3.7 | 3.7 | 3.7 |

Return rate by the last plan's error: < 3 cm 86 %, 3-5 cm 71 %, 5-10 cm 71 %, >= 10 cm 24 %.

What the table says:

- **Eye noise on a short track is the main source.** Removing the noise takes the missed balls' median from 19.4
  to 7.6 cm. Fixing the spin at the truth barely helps (15.4), and neither does removing latency (12.6).
- **The plan is made too early, from too few frames, and then cannot be changed:**

  | frames behind the last plan | share of last plans | median error | returned |
  |---|---|---|---|
  | < 6 | 19 % | 24.3 cm | 17 % |
  | 6-8 | 17 % | 10.9 cm | 50 % |
  | 9-11 | 16 % | 6.7 cm | 60 % |
  | >= 12 | 48 % | 5.7 cm | 71 % |

  - 54 % of the missed balls had a last plan made from fewer than 6 frames (0.17 s of track). Velocity from 5
    noisy frames (median frame error 36 mm at range) is off by ~0.4 m/s, which is ~25 cm after 0.6 s of
    flight.
  - The track does firm up, but on a missed ball a median of 12 later re-plans were refused, mostly
    `re-plan refused: run-up`: at cap 1.0 the arm is already committed. `rally_play._correct` (the
    across-face re-aim) was refused 187 times (gate / limits 82, acceleration 54, speed 51) and accepted 47 times.
- **The bounce model sets a floor of ~4 cm when the plan is made before the bounce** (0.3 cm after it). That is
  the `true_state` row; 94 % of last plans are made before the bounce.
- The tracker samples a frame's position up to one 2 ms physics chunk after its stamp (up to ~1 cm at 5 m/s).
  This is counted as eye noise here. The twin was not changed.

### 2.3 What was tried (opt-in levers, defaults unchanged)

| lever | flag | what it does |
|---|---|---|
| bounce model fitted to the twin | `--params results/ping_pong_run7_1208/ball_params_twin.json` (fit5) or `..._fit3.json` | `ball_physics.BallParams` gains `table_k` (the bounce's spin-coupling inertia) and `table_dz` (bounce plane offset); defaults bit-identical. fit5 refits e0, e-slope, mu, k, dz on 182 of the twin's own launches (robust cost); fit3 refits only e0, e-slope, mu |
| uncertainty-aware contact choice | `--unc-weight W` | the spin fit's Gauss-Newton covariance, propagated by 24 deterministic samples (`SpinAwareEKF.spread_at`): candidates are penalised by their 1-sigma spread across the face (W per 5 cm) |
| wait for a firmer track | `--defer-sigma S` / `--defer-frames N` (`--defer-lead L`) | the first plan waits while the contact is more than L s away and the spread across the face is over S, or fewer than N frames are in |
| re-plan later / on smaller moves | `--replan-m`, `--replan-until` | `LowCapStroke.refine`'s thresholds (defaults 2.5 cm, 0.15 s before contact) |
| better eyes (what-if) | `--eye net`, `--camera-hz 60` | the 12-05 ball-net eye model (~0.45x the colour tracker's far-range noise) and a 60 Hz camera |

Bounce fit, held-out real twin launches (median error 0.1 / 0.2 / 0.3 s after the bounce, true state at the
bounce): published 2.9 / 3.4 / 4.6 cm, fit3 1.5 / 2.5 / 3.4 cm, fit5 0.7 / 1.1 / 1.3 cm. Online, fit5 cut the
model floor (`true_state`) from 4.1 to 1.2 cm and the no-noise error from 5.3 to 2.2 cm.

STAGE2_TABLE

### 2.4 What the levers did

STAGE2_FINDINGS

## 3. Holding the paddle (stage 3)

TODO

## 4. Renders (stage 4)

TODO

## 5. Verified vs assumed

TODO

## 6. Installs, data, licences, cost

- numba 0.68.1 + llvmlite 0.50.0 (BSD-2-Clause), via `uv pip install --python ~/roplay_agents/.venv/bin/python`.
  Used by the existing `flight_jit` fast path (the spin_fast tests run with it). numpy unchanged.
- DeepMind competitive robot table tennis data: github.com/google-deepmind/competitive_robot_table_tennis, commit
  54cf18e41a8f134d98ad38710001ed50aabb8ebc, `rallies.json` sha256 300f4bf1...e1237. Data CC-BY-4.0, code
  Apache-2.0. 38 MB in data/pingpong (git-ignored, as before).
- Rebuilt artefacts that earlier runs had but this new machine did not: the swing-library cache
  (`out/ping_pong/swing_lib`, about 5 min and 7 MB per key).
- Disk: ~/roplay_agents in total TODO GB (limit 20 GB). Nothing outside ~/roplay_agents was written or deleted.
- GPU: `nvidia-smi` works (RTX 5090 Laptop). The twin runs here are CPU MuJoCo (the reference twin, mujoco 4.0.1).

## 7. Next steps

TODO
