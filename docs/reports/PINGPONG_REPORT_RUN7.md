# Ping pong run 7 (12-07/08): ball-contact prediction, two sim fixes, and how the gripper holds the paddle (twin only)

Twin-only run. Nothing moved hardware; no robot was contacted. The robot profile's `control:` cap (0.3 rad/s) is
unchanged. Caps 1.0 and 2.0 rad/s below are labelled twin parameters. No safety code was touched (safety.py,
motion_gate.py, real_g2.py, speed_cap.py, the gate, swing.check_plan, the self-body check, the person rule).
Every new behaviour is opt-in, with defaults as before, except the two stage-1 sim fixes the brief asked for.
Protocol, unless stated: 3 seeds (2, 7, 11) x 30 balls, gentle feed and DeepMind (DM) shots, caps 1.0 and 2.0,
published-contact ball scene, spin predictor with the DM prior. That is 90 balls per cell, so one cell's binomial
standard error is about 5 points at 50 % and 3-4 points near 15 %.

## 0. Summary

- **Sim fixes (stage 1, done, tested).**
  - A return now counts only if it first lands on the opponent's half (`return_rate`; the old rule is
    `return_rate_loose`).
  - A dead ball (at rest, rolling, or off the table) ends the point, so no hang.
  - Runs 4-6 re-stated under the clean rule, on this machine:
    - run 4 (upright) **46.1 %** mean of the four cells;
    - run 5 (natural) 30.0 %;
    - run 6's natural pick 37.8 % (10.0 / 24.4 / 60.0 / 56.7);
    - run 6 upright 34.2 %.
  - The old judge reproduces the published numbers within 0-4 balls of 90. The loose rule had flattered the upright
    tilt config most (cap 1.0: 26.7 / 31.1 loose vs 14.4 / 6.7 clean).
- **Where the contact error comes from (stage 2).**
  - **Eye noise on a short track, frozen into the plan by a slow arm.** 19 % of last plans are made from fewer than
    6 frames. Those err by a median 24 cm and return 17 %; 54 % of missed balls had one.
  - Later re-plans exist, but the arm at cap 1.0 cannot take them (refused for run-up, a median of 12 times per
    missed ball).
  - Removing the noise takes the missed balls' error from 19.4 to 7.6 cm. True spin or zero latency barely help.
  - The bounce model floor is 4 cm before the bounce.
- **What helped and what didn't.**
  - Only more frames early helped: a 60 Hz camera (twin what-if) gives `before` 46.1 to 50.0 % (DM at cap 1.0 +11
    points) and run 6's pick 37.8 to 39.1 %.
  - The planner-side levers are all opt-in and none is better: an uncertainty-aware contact choice, deferring the
    first plan, re-planning later, and a less noisy far-range eye.
  - A bounce model fitted to the twin cuts the model error to ~1 cm but loses 8-13 points on run 4's config. It is unbiased, while the
    published model predicts the ball 2.2 cm high. That bias was quietly letting the planner take low balls under
    the shared 20 cm contact-height rule (`swing.CLEAR_OVER`, not changed).
  - Turning model accuracy into returns needs the contact planned off the blade's centre for low balls (next step 1).
- **Holding the paddle (stage 3).**
  - The twin's paddle had been welded to the gripper. With the opt-in slip model (`--grip-slip`), every grip held by
    friction alone loses the paddle at the assumed pad friction (0.15 N*m about the pads' normal): today's grip,
    the bare in-hand tilt, and run 6's plain adapter. Today's grip in run 4's upright stance falls from 43.0 to
    15.0 %.
  - The verdict depends on the pads' torsional friction (unmeasured). At double it, today's grip survives at cap
    1.0 only.
  - A fingertip stop removes the dependence: 0 lost in 36 seed-runs, returns unchanged.
- **Recommended part: a two-piece clamp-on sleeve with TPU faces and fingertip cradles.**
  - It holds the intact paddle's handle at run 6's angle (-45 tilt / -30 twist) with no bend.
  - Returns tie run 6's bent adapter (36.1 % mean each, slip on).
  - It has the most natural poses measured in any run (ready U 0.35, contact U 0.37-0.65).
  - It keeps 0.20-0.24 m of margin to the person rule (adapter 0.06), never saturates joint 3, and weighs 234 g.
  - Spec: `docs/research/ping_pong_run7_1208/part.md`. The real fingertip and handle must be measured first.
- **Defaults: unchanged except the two stage-1 fixes.** No lever measured better as a default. The 60 Hz finding
  is a hardware question for the orchestrator.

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

- The published numbers reproduce within 0-2 balls in 19 of the 20 cells. The exception is `u_` DM 2.0, 4 balls
  off (48.9 vs 53.3), which is within the run-to-run spread.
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

Returns, clean rule, % (3 seeds x 30; `results/ping_pong_run7_1208/stage2.md` has every cell):

| lever | `before` (run 4, upright): gentle 1.0 / DM 1.0 / gentle 2.0 / DM 2.0 | mean | run 6 natural pick `n_-45_-30_0.05+noprior_reach` | mean |
|---|---|---|---|---|
| none (baseline, re-stated) | 43.3 / 27.8 / 64.4 / 48.9 | 46.1 | 10.0 / 24.4 / 60.0 / 56.7 | 37.8 |
| fitted bounce, fit5 | 30.0 / 15.6 / 56.7 / 48.9 | 37.8 | 12.2 / 26.7 / 56.7 / 53.3 | 37.2 |
| fitted bounce, fit3 | 23.3 / 12.2 / 54.4 / 42.2 | 33.0 | - | - |
| uncertainty-aware choice (W 0.5) | 44.4 / 23.3 / 53.3 / 53.3 | 43.6 | 15.6 / 20.0 / 48.9 / 40.0 | 31.1 |
| defer on spread (S 4 cm, L 0.45 s) | 23.3 / 13.3 / 56.7 / 44.4 | 34.4 | 2.2 / 10.0 / 60.0 / 41.1 | 28.3 |
| defer on frames (N 8, L 0.45 s) | 33.3 / 17.8 / 65.6 / 41.1 | 39.5 | 12.2 / 15.6 / 53.3 / 47.8 | 32.2 |
| defer on frames (N 10, L 0.40 s) | 27.8 / 12.2 / 68.9 / 43.3 | 38.0 | 13.3 / 13.3 / 57.8 / 47.8 | 33.1 |
| re-plan on 1.5 cm moves until 0.10 s | 45.6 / 27.8 / 60.0 / 44.4 | 44.5 | 16.7 / 18.9 / 70.0 / 46.7 | 38.1 |
| uncertainty + defer + re-plan | 26.7 / 17.8 / 51.1 / 44.4 | 35.0 | 2.2 / 8.9 / 61.1 / 40.0 | 28.1 |
| what-if: net eye (0.45x far noise) | 40.0 / 27.8 / 57.8 / 50.0 | 43.9 | 13.3 / 28.9 / 51.1 / 37.8 | 32.8 |
| **what-if: 60 Hz camera** | **43.3 / 38.9 / 62.2 / 55.6** | **50.0** | **18.9 / 24.4 / 58.9 / 54.4** | **39.1** |
| what-if: net eye + 60 Hz | 54.4 / 37.8 / 52.2 / 46.7 | 47.8 | 18.9 / 21.1 / 54.4 / 48.9 | 35.8 |

The per-seed spread of one cell is about +-5-10 points (for example `before` gentle 1.0: 43 / 53 / 33 % by seed),
so only differences of ~8+ points in a cell, or ~4+ in the mean of four cells, mean much.

### 2.4 What the levers did

- **No planner lever beat the baseline.** Every lever is neutral within noise or worse. None becomes a default.
- **The fitted bounce model is more accurate and loses returns, for a reason worth knowing.**
  - fit5 is unbiased and cuts the model floor by ~3 cm.
  - The published model predicts the ball **2.2 cm high** on average near contact (median signed height error
    +2.2 cm); fit3 is unbiased (-0.3 cm).
  - The planner only takes contact points where the predicted ball is at least 20 cm above the table
    (`swing.CLEAR_OVER`, shared stroke-check code, not changed). The old bias admits low balls that the 15.5 cm
    blade still meets.
  - With an honest model those balls are refused: "no contact point in reach" goes from 201 to 310-337 on
    `before` gentle 1.0. Returns fall 12-21 points at cap 1.0.
  - The fix is not to keep a biased model. Plan the contact off the blade's centre when the ball is low (the
    blade covers +-7 cm), which keeps the blade centre where the clearance rule wants it. That is the next step
    (section 7), and it should turn fit5's accuracy into returns.
  - Online, fit5's `across` error rose from 4.1 to 6.4 cm (`before`, cap 1.0) although its no-noise error fell
    from 5.3 to 2.2 cm. Likely cause, not tested: its lower `table_k` couples a spin error into the rebound
    more strongly, so noisy frames hurt more.
- **Waiting for a firmer track costs more than it buys at these caps.** Deferring the first plan (on spread or on
  frames) lowers the early error, but the arm then misses its run-up: cap 1.0 cells drop 10-25 points.
  The early plan is the one the slow arm needs.
- **Re-planning later or on smaller moves does nothing.** The re-plans are refused for run-up anyway.
- **Uncertainty-aware choice** (penalising the spread across the face) is -2.5 / -6.7 points in the mean; the
  candidates it prefers were not analysed further.
- **More frames early is what helps.**
  - A 60 Hz camera (twin what-if) raises `before` from 46.1 to 50.0 % mean (DM at cap 1.0: 27.8 to 38.9 %). It
    raises run 6's natural pick from 37.8 to 39.1 % (gentle at cap 1.0: 10.0 to 18.9 %).
  - On `before` it cuts the last plans made from fewer than 6 frames from 13 % to 1 %, and the last plan's median error from
    6.2 to 5.6 cm (missed balls 17.3 to 15.5 cm) (`pred_error_before_30hz.json` / `_60hz.json`).
  - Lower noise at range alone (the net eye) does not help; the earliest frames are what matter.
- **Prediction error vs run 6** (the brief's 6.7 / 22 cm on returned / missed balls, run 6's loose judge): the
  re-stated baseline here is 6.0 / 19.4 cm (runs 4 + 5, clean judge). With the 60 Hz camera, run 4's config goes
  from 5.6 / 17.3 to 5.2 / 15.5 cm. No planner-side lever changed the error enough to show in returns.

## 3. Holding the paddle (stage 3)

### 3.1 What was built (twin options; today's grip unchanged)

- **`RallyConfig.paddle_grip`** (`roplay/rally/mount.py`; `rally_eval --paddle-grip`; also in `natural_ready.py`
  and `natural_render.py`):
  - `"handle"` (default): today's grip. The paddle's own handle, or run 6's adapter grip block when the mount is
    tilted / offset.
  - `"in_hand"` (option b): the paddle's own handle held at the mount's tilt / twist in the fingers. No adapter,
    bend offset 0 (a non-zero offset is refused). The same 182 g paddle; its handle and blade boxes go through
    the gate and the self-body check at the new angle. The twin's finger hulls clear the blade by 22.5 mm at
    -45 / -30, against 27.7 mm today.
  - `"sleeve"` (option c): TPU pad faces and fingertip stops on the grip section.
    - Untilted: a 77.5 mm PETG sleeve over the handle, +20.5 g.
    - On run 6's adapter: the grip block's faces, +2.5 g.
- **The slip check made real** (`roplay/rally/grip_slip.py`, `rally_eval --grip-slip`, opt-in):
  - Run 6's `GripLoadLog` reported the torque the grip must hold. Here the excess turns the paddle in the
    fingers. The twin plays on with the turned paddle; the planner is not told.
  - Model: per grip axis, a 1-DOF stick-slip.
    - Inertial and gravity torque from the twin's TCP acceleration and the payload's inertia, every tick.
    - Each ball hit's angular impulse (0.5 ms sub-steps).
  - Axis kinds:
    - **friction** (it accumulates): the pivot about the pads' normal (y) on a flat handle, for today's grip and
      the in-hand grip;
    - **seated**: twisting about the approach axis (z) and tipping (x) on a flat face. Both would have to force
      the fingers open, so they are held by geometry up to the pads' compliance (1.5 deg) and re-seated by the
      squeeze;
    - **stop**: the sleeve's fingertip cradle about y (0.5 deg clearance, re-seated by its sloped walls);
    - **corner**: the in-hand twist. The handle rides on two corners, and the squeeze's own torque pushes it
      toward the flats; once flat it is seated.
  - The paddle counts as **lost** past a 30 deg turn. The twin plays on, but the turn is meaningless after that.
  - Unit tests: `tests/test_rally_grip7.py` (8). Per-hit friction slip matches L^2 / (2 I tau) within 5 %; stops
    clamp and re-seat; the corner ratchets to the flats.
- **Assumed numbers** (`docs/research/landscape/grip_realism.md`, run 6's `part.md`):
  - squeeze 25 N, pad mu 0.425, pad torsion 3 mm (2 x mu_t x N = 0.15 N*m about y), pad length 25 mm;
  - TPU on rubber mu 0.85 and torsion 6 mm (assumed);
  - cradle clearance 0.5 deg; the stops do not cam out (section 4 of `part.md` estimates why).

### 3.2 Results (3 seeds x 30 balls, gentle / DM, caps 1.0 / 2.0, clean rule; slip on unless "no slip")

Returns, clean rule, %. "lost" = the paddle turned more than 30 deg in the fingers (seed-runs where it happened;
the fewest hits before it). Full tables: `results/ping_pong_run7_1208/grip.md`.

| grip (stance) | slip | gentle 1.0 / DM 1.0 / gentle 2.0 / DM 2.0 | mean | ready U | contact U | lost | turn left at the end (deg) |
|---|---|---|---|---|---|---|---|
| (a) today's grip, run 4 upright (`before_body`) | off | 37.8 / 24.4 / 60.0 / 50.0 | 43.0 | 1.92-2.00 | 1.83-1.89 | - | - |
| (a) the same | **on** | 14.4 / 20.0 / 14.4 / 11.1 | 15.0 | | | 11 / 12; after 2 hits | up to 610 |
| (a) the same, pad torsion 6 mm instead of 3 | on | 48.9 / 26.7 / 35.6 / 20.0 | 32.8 | | | 6 / 12 (all at cap 2.0); after 10 hits | 3.6 (cap 1.0) / 92 (cap 2.0) |
| (a) today's grip, run 5 natural (`natural_chain_body`) | off | 14.4 / 6.7 / 48.9 / 31.1 | 25.3 | 0.78-0.91 | 0.56-0.87 | - | - |
| (a) the same | **on** | 0.0 / 0.0 / 1.1 / 1.1 | 0.5 | | | 12 / 12; before the first hit | up to 376 |
| (b) in hand -45 / -30, no part | off | 14.4 / 14.4 / 65.6 / 56.7 | 37.8 | **0.35-0.36** | **0.39-0.60** | - | - |
| (b) the same | **on** | 7.8 / 7.8 / 8.9 / 1.1 | 6.4 | | | 12 / 12; before the first hit | (spins) |
| run 6's adapter -45 / -30 / 50 mm, plain faces | off (re-stated) | 10.0 / 24.4 / 60.0 / 56.7 | 37.8 | 0.41-0.75 | 0.53-0.86 | - | - |
| the same | **on** | 3.3 / 3.3 / 3.3 / 4.4 | 3.6 | | | 12 / 12; before the first hit | (spins) |
| (c) cradle sleeve on run 6's adapter | on | 17.8 / 25.6 / 53.3 / 47.8 | 36.1 | 0.41-0.75 | 0.53-0.84 | 0 / 12 | 0.0-1.5 |
| (c) cradle sleeve on today's straight handle, natural | on | 11.1 / 8.9 / 52.2 / 37.8 | 27.5 | 0.78-0.91 | 0.56-0.90 | 0 / 12 | 0.0 |
| **(c) clamp-on cradle sleeve at the in-hand angle -45 / -30** | on | 13.3 / 14.4 / 65.6 / 51.1 | **36.1** | **0.35-0.36** | **0.37-0.65** | 0 / 12 | 0.0 |

0 faults in every run. (An in-hand -45 / 0 variant was also tried: its ready-pose search found no reachable pose
at cap 1.0, the face then has to come from the wrist, and its cells returned nothing. Dropped.)

- **Under the assumed friction, nothing held by friction alone keeps the paddle.**
  - The weak axis is the pivot about the pads' normal (y). It holds 0.15 N*m (2 x 3 mm x 25 N).
  - Today's paddle held level needs ~0.17 N*m just for its weight. The swings need 0.2-0.45 N*m (p99) and up to
    1.0 N*m.
  - Today's grip, the in-hand grip and run 6's plain adapter all turn past 30 deg in the twin. In the natural
    stance that happens before the first hit (the pads' normal lies near horizontal there). In run 4's upright
    stance it happens after a few hits, in the harder swings.
  - In the upright stance each hit turns the paddle 0.24-0.42 deg (median per seed). The turns add up, with creep
    on the hard swings, and the paddle is lost after 2-18 hits. In the natural stance it is lost during the walk
    to the ready pose.
- **This verdict hangs on one unmeasured number, the pads' torsional friction.**
  - At 6 mm instead of 3 mm, today's upright grip survives at cap 1.0 (3.6 deg at the end; returns 48.9 / 26.7 %,
    as without slip). It is still lost at cap 2.0.
  - Run 6's grip study puts mu_t at 1-4 mm for a real pad. The bench torque test in `part.md` section 4 measures it
    directly.
  - Either way, a mechanical stop removes the dependence.
- **(c) A fingertip stop holds in every case:** 0 lost; the paddle sits within the 0.5 deg cradle clearance and
  re-seats. Returns are within noise of the same configuration without slip.
- **(b) The in-hand angle is the most natural pose measured in any run:** ready U 0.35, contact U 0.37-0.65,
  against run 6's 0.41-0.75 / 0.53-0.84 and run 4's ~1.9.
  - Its returns equal run 6's bent adapter (37.8 % mean each, no slip). It is better at cap 2.0 (65.6 / 56.7) and
    worse at cap 1.0 DM (14.4 vs 24.4).
  - Held bare, though, it is lost at once. The twist rides on the handle's corners (38 mm across the pads), and the
    squeeze's own torque pushes it toward flat.
  - A sleeve that clamps the handle at that angle and gives the pads flat faces and cradles keeps the poses and
    the returns (36.1 %), with nothing lost.
- **Reach and loads:**
  - The clamp-on sleeve keeps the paddle 0.20-0.24 m inside the person rule's 1.10 m radius. Run 6's bent adapter
    keeps 0.06 m, and only with `--reach-margin`.
  - Joint 3 peaks at 0.91-0.99 of its URDF torque at twin cap 2.0 with no saturated tick. The adapter reaches
    0.97-1.02, with 2 saturated ticks.
  - At cap 1.0 both stay at 0.5-0.6.

### 3.3 Recommendation: one part

**A two-piece clamp-on sleeve with fingertip cradles that holds the paddle's own handle at run 6's angle (tilt
-45 deg, twist -30 deg) with no bend.** Printable spec, sketches and bench tests: `docs/research/ping_pong_run7_1208/part.md`.

- Outside 45 x 39.8 x 60 mm, PETG, clamped with 2x M3.
- The bore is the handle's section + 0.2 mm, turned 30 deg about the handle.
- TPU 95A faces (1.5 mm). On each face, a cradle channel the fingertip's width + 0.2 mm (twin: 26.2 mm), 2.5 mm
  walls at a 5 deg draft, a closed end 2 mm past the fingertip, running at 45 deg to the handle.
- Strap and tether. 234 g on the gripper (today 182 g). The paddle is not cut.
- **Measure the real fingertip and handle first.** The twin's hulls set the cradle (part.md section 2).
- Alternative: the same faces and cradles on run 6's bent adapter (245 g, the handle cut). It is better at twin cap
  1.0, worse on reach margin, joint 3 and naturalness.

## 4. Renders (stage 4)

`docs/research/ping_pong_run7_1208/before_after_c{1.0,2.0}.{mp4,gif}` and `_sheet.jpg`
(`scripts/natural_render.py`):
- Before: run 5's natural stance with today's paddle (the twin's welded paddle, as in runs 1-6).
- After: the recommended clamp-on sleeve at -45 / -30, natural stance, no prior at contact, 5 cm reach margin,
  **slip model on**.
- A reference human from the published joint angles.
- Same seed and feed; the k-th return of each robot, aligned on contact. Side view and behind the robot.
- Cap 2.0 gentle and cap 1.0 DM (twin caps; the robot's profile stays 0.3).
- The same renders with the bent-adapter sleeve are in `render_adapter_sleeve/`.

The returns shown, scored from the recorded joints (0 faults in both robots):

| clip | before: ready U / contact U | after: ready U / contact U |
|---|---|---|
| cap 2.0, return 1 | 0.91 / 1.15 | 0.35 / 0.48 |
| cap 2.0, return 2 | 0.91 / 0.82 | 0.35 / 0.79 |
| cap 1.0, return 1 (DM) | 0.78 / 0.69 | 0.36 / 0.39 |

## 5. Verified vs assumed

**Verified (in the twin, or by test):**
- the clean rule and the dead-ball end (`tests/test_rally_judge.py`);
- the re-statement and the old-judge reproduction (above);
- the prediction-error decomposition: replay exact to 0 mm against the twin's truth log, 2530 plans;
- the bounce fit's held-out error;
- every lever's returns (3 seeds x 30 x 2 feeds x 2 caps);
- the published model's +2.2 cm height bias against fit3's -0.3 cm;
- the 60 Hz effect on returns and error;
- the grip options' boxes in the gate and the self-body check (`tests/test_rally_grip7.py`, `test_rally_mount.py`);
- the finger clearance to the twin's finger hulls (blade 22.5 mm at the in-hand angle);
- the slip model's mechanics (unit tests) and its effect on returns;
- 0 faults in every run;
- reach margins and joint torques from the twin's arm dynamics.

Rally test suite: all 167 collected, 166 passed and 1 skipped.
- The first full run stopped at `test_rally_stereo`'s wall-clock check (a frame stamp within 0.2 s of
  `time.monotonic`). That was at load average 30, during the matrices.
- The test passed on a rerun at low load, as did the files after it. My changes do not touch the stereo path.

**Assumed (not measured):**
- **Grip.**
  - The grip friction: squeeze 25 N, pad mu 0.425, **pad torsion 3 mm** (the number the friction verdict hangs
    on; the 6 mm sensitivity run is above), TPU mu 0.85 / torsion 6 mm.
  - The cradle clearance 0.5 deg and the pads' compliance 1.5 deg.
  - That the cradle stops do not cam out or tear; that the fingers are not pushed open (the strap).
  - That the real fingertips are where the twin's hulls are.
  - The 1 ms ball contact behind the hit peaks.
- **Masses and materials.**
  - Blade 150 g, wood 0.45 g/cm^3, PETG at 60 % effective fill, TPU 1.21 g/cm^3.
  - The sleeve's screws and cradle walls are left out (about 10 g).
- **Eyes.**
  - The twin's eye noise model (colour tracker) and the "net" eye what-if (from synthetic footage).
  - A 60 Hz camera with the same per-frame noise and latency.
- The twin's ball physics (published contact) is the truth the bounce model was fitted to. A real table's
  bounce is not measured.

**Not done:**
- printing, weighing, any bench test of the sleeve;
- a measured fingertip or handle;
- a real camera at 60 Hz;
- the off-centre contact planning that would let the fitted bounce model pay off.

## 6. Installs, data, licences, cost

- numba 0.68.1 + llvmlite 0.50.0 (BSD-2-Clause), via `uv pip install --python ~/roplay_agents/.venv/bin/python`.
  Used by the existing `flight_jit` fast path (the spin_fast tests run with it). numpy unchanged.
- DeepMind competitive robot table tennis data: github.com/google-deepmind/competitive_robot_table_tennis, commit
  54cf18e41a8f134d98ad38710001ed50aabb8ebc, `rallies.json` sha256 300f4bf1...e1237. Data CC-BY-4.0, code
  Apache-2.0. 38 MB in data/pingpong (git-ignored, as before).
- imageio-ffmpeg 0.8.2 (BSD-2-Clause wrapper; the bundled ffmpeg binary carries ffmpeg's own LGPL / GPL
  licence), 165 MB in the venv, via uv. Used only to encode the renders (this new machine had no ffmpeg).
- Rebuilt artefacts that earlier runs had but this new machine did not: the swing-library cache
  (`out/ping_pong/swing_lib`, about 5 min and 7 MB per key; 97 MB in total for every key this run built).
- Compute: 174 cells = 522 twin seed-runs of 30 balls (~4-6 min each, 3 workers per job, up to ~9 jobs at once).
  Each ready-pose pick took 11-30 min.
- Disk: ~/roplay_agents in total 3.6 GB (limit 20 GB): the run 7 working outputs are 1.5 GB in
  ~/roplay_agents/run7_out (pred logs, per-seed JSONs), and the repo's committed run 7 results are about 4 MB. Nothing outside ~/roplay_agents was written or deleted.
- GPU: `nvidia-smi` works (RTX 5090 Laptop). The twin runs here are CPU MuJoCo (the reference twin, mujoco 4.0.1).

## 7. Next steps

1. **Plan the contact off the blade's centre for low balls.** Keep the blade centre at the shared 20 cm
   contact-height rule and let the ball meet the lower blade. Then switch to the fitted bounce model (fit5):
   its ~1 cm model error should turn into returns rather than refused plans. A planner change, opt-in; the
   clearance rule is untouched.
2. **Bench the grip before anything else on the robot.**
   - Measure the pads' torsional friction: hang a torque on a lever and read the width. This number decides
     whether today's grip is usable at all.
   - Measure the fingertips and the handle; print a cradle coupon, then the sleeve.
   - Run part.md's torque, strike and face-angle tests.
3. **More frames early.**
   - Check whether the head camera can run at 60 Hz (or a second camera interleaved) with the same latency.
   - In the twin it is the one lever that moved returns (+4 points mean, +11 on DM at cap 1.0).
4. **A stroke the slow arm can still correct.** The early plan is forced at cap 1.0, and re-plans are refused for
   run-up. A stroke that keeps a small lateral correction in reserve until ~0.15 s before contact would use the
   later, firmer track (error 4.4 cm at 0.15 s vs 7.7 cm at 0.4 s).
5. Consider making the slip model (`--grip-slip`) the default in grip studies. A welded paddle hid a failure mode
   for six runs.

