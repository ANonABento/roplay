# Ping pong: plan to a playable MVP (12-11)

Replaces the ladder in `docs/research/ping_pong.md` section 5 and the "Recommended plan" in
`docs/research/ping_pong_rally.md` section 6 as the plan of record. The research docs and run reports
(`docs/reports/PINGPONG_REPORT_*.md`) stay as the evidence.

## The MVP, defined

**You stand across a real table and rally with the G2.** You feed easy forehand balls (gentle topspin / flat, to a
called zone); the robot returns them over the net, onto your half; you play them back. Every point is recorded.

| bar | twin (10 seeds x 30 balls) | robot (one session) |
|---|---|---|
| clean returns of a gentle aimed feed | >= 60 % | >= 50 % of 50 balls |
| rallies of 3+ robot hits | >= 1 in 4 rallies | >= 5 in a session |
| safety | 0 faults, 0 gate breaks, person rule held | same, every STOP holds within 0.4 s |
| paddle kept in the hand | 0 lost of 10 seed-runs | 0 turns > 5 deg in a session |
| data | n/a | every point logged and replayable in the twin |

Out of the MVP: backhand, smashes, spin reading off the person's stroke, footwork / base motion, serves by
the robot, personas talking mid-rally (between points only, as today).

## Where we are (12-11)

- **Twin.** Full stack exists in `roplay/rally/` (14k lines): stereo ball eye, spin-aware predictor, planner +
  swing library, safety gate, natural stance, grip-slip model, GPU batch twin (`WarpRally`, ~15k points/s).
  Best clean returns: **~45-65 % gentle / ~50 % DeepMind shots at 1.5-2.0 rad/s** (runs 4, 7, 8; run 8's
  sleeved grip B ~30 % mean over caps 1.0-2.0). 
- **What caps returns today, in order** (runs 4-8 + the Warp learning study):
  1. **Contact prediction**: 7 cm median miss, 22 cm on missed balls; 19 % of last plans come from < 6 frames.
     Strokes with < 10 cm error return ~85 %, the rest ~29 %.
  2. **The arm refuses late re-plans** ("run-up: not enough time") -- a speed + acceleration problem.
  3. **Holding the paddle**: every friction-only grip loses it; the V-matched TPU sleeve holds (spec ready).
  4. One stance (24 % of a realistic mix out of reach) -- fine for an aimed MVP feed.
- **The arm in the twin is not the robot.** One scalar cap for every joint, position actuators at a guessed
  kp 2000 ("vendor gains not measured"), lag 77-178 mrad at 1.0-3.0 rad/s that nobody has checked on hardware.
- **The arm on the robot.** NEAR cap 0.3; evidence ceiling **2.0 rad/s** (12-08 stop tests: 1.0 / 1.5 / 2.0 stop in
  0.16 / 0.29 / 0.40 s). The maker's own numbers (vendor envelope 12-12): planning limits **3.6-4.7 rad/s,
  17.4 rad/s^2 (j4 20)**, servo bound 1.2x that, factory gestures actually run at 3-4.8 rad/s / 20-25 rad/s^2,
  firmware 7.33 rad/s. The stop-test ramp may now go to each joint's rating (j1-2 3.9, j3-4 3.6, j5-7 4.7).
- **Robot ping pong so far:** none with a ball. Rung 0 (zone game) is scripted and twin-rehearsed; shadow swings at
  1.0 / 1.5 / 2.0 are planned (run 8). TPU sleeve printed (12-11); table + net on hand, robot not yet moved to it.
- **Human opponent in the twin:** hand-made capsules posed from keypoints (`roplay/rally/human.py`). To replace.

## Phases

Each phase ends on a measurable gate. Twin phases run on this 5090 desktop (32 GB); robot phases follow the
existing gate / safety-receipt rules (`roplay/robot/safety.py`, motion gate, stop words) -- no change there.

### P0. Baseline on this machine (0.5 day)
- Venv `~/roplay_agents/.venv`, DeepMind shots file in `data/pingpong/`, `pytest tests/test_rally*.py` green.
- **One scorecard**: `rally_eval` clean judge, gentle + DM, 10 seeds x 30, at 1.0 / 1.5 / 2.0, grip B + sleeve,
  the run-8 configuration. Every later change is compared to this table (merge rule until 12-13: no cell drops > 1 SE;
  since 12-13 the paired rule, see P2).

### P1. Make the twin arm the real arm (2-3 days) -- *the arm-speed work*
1. **Per-joint limits from the maker**: replace the scalar `vel_override` with per-joint velocity / acceleration
   limits (vendor planning limits, `gesture_envelope` in the profile), capped by a session ceiling. Twin-only, as today.
2. **System ID from real logs** (no new robot time): commanded vs measured joints from the 12-08 stop tests (1.0 / 1.5 /
   2.0 rad/s, with and without lookahead), the 12-12 vendor-gesture plays (3-4.8 rad/s) and the A1 pick runs. Fit per
   joint: kp / kv (or a first-order servo + dead time), torque limits, braking. Bar: twin replay of each log within
   10 mrad RMS and 10 ms lag of the robot; braking distance within 15 %.
3. **Re-run the speed sweep with the matched arm**: caps 1.0 / 1.5 / 2.0 / 2.5 / 3.0 / vendor (per joint), accel
   5 / 10 / 17 / 20 rad/s^2. Output: returns, lag, stop distance, torque headroom, gate breaks per cell -> the cap
   we ask the robot for. Run 4 found "3.0 buys nothing" -- but with a guessed arm and a planner tuned at 1.0; the
   question now is whether speed + accel lets the planner **accept later re-plans** (lever 2), which is where the
   prediction error is smallest.

**P1 progress (12-11):**
- Real arm vs twin arm at speed (`scripts/analysis/rally_arm_match.py`, the 12-08 stop-test traces, right j1 + j4):
  the real arm trails its command 76-82 ms at 1.0 rad/s, 86-88 at 1.5, 92-100 at 2.0, and overshoots (peaks 2.1-2.7
  rad/s on a 2.0 command). The twin as built trails 50-68 ms at every speed (RMS 8-12 / 21-25 / 34-46 mrad off).
- Fit at speed (`roplay/rally/arm_dyn.py ARM_RESPONSE_FAST_1208`: j1 40 ms + kv 16, j4 70 ms + kv 4; j2 / j3 borrow
  j1, wrists keep the slow fit): lag within 2-10 ms at every cap, RMS 4-7 / 10-12 / 13-28 mrad. Opt-in:
  `rally_eval --arm-response fast`. Open: the 2.0 overshoot; j2 / j3 / j5-7 never recorded at speed (R3 records them).
- The planner already assumes 25 rad/s^2, above the maker's planning limit (17.4; servo bound 20.9): the matched
  sweep runs at 17.4.
- With the matched arm, joint 3 touches its torque limit at cap 2.0 (1.37x URDF, 11 ticks in one seed): watch it.
- Scorecard: `scripts/rally_scorecard.sh LABEL` (frozen protocol, 10 seeds) + `scripts/analysis/rally_scorecard.py`
  (table, merge verdict vs `--base`). Baseline: `out/ping_pong/scorecard/baseline_1211/`.

**P0 baseline + P1 sweep (12-11/12, 10 seeds x 30 balls per cell, clean returns, gentle / DM):**

| arm, planner accel | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 | 3.6 |
|---|---|---|---|---|---|---|
| as built, 25 (baseline) | 8.3 / 12.7 | **54.3 / 39.3** | 44.0 / 37.0 | | | |
| real lag, 25 | | 40.3 / 27.0 | 31.7 / 27.7 | | | |
| real lag, 17.4 (vendor) | 12.3 / 11.3 | **42.3 / 30.3** | 33.0 / 25.0 | 31.0 / 27.3 | 28.0 / 23.3 | 38.3 / 29.3 |

- **The as-built twin was optimistic by ~12 points.** With the real arm's lag the best cell (gentle, 1.5) drops
  54 -> 42 %; rallies of 3+ hits 12.5 -> 2.7 %. Misses go to net_or_wide and missed: strokes land late.
- **More speed does not buy returns with today's planner.** 1.5 is the best cap; 2.0-3.0 are worse (more no-swings
  and smooth stops near the table), 3.6 recovers to 38 % but not past 1.5. The vendor accel (17.4 vs 25) costs ~nothing.
- **Why: the rally planner does not compensate the lag.** On the robot, RealG2 turns command lookahead on above
  0.5 rad/s (`speed_classes.lookahead_above_rad_s`), so the twin with the real lag and no lead is pessimistic. Next:
  the lead in the rally twin (as RealG2 does it), then the planner timing its contact against the lagged arm; re-run
  this table. Until then the MVP speed target is **1.5 rad/s** (already stop-tested on the robot, no ceiling raise).
- Open: "too_fast" holds (balls > 6.5 m/s) appear only with the real lag (~45 per cell): the person's replies to
  the robot's lagged returns come back faster. Check before trusting rally-length numbers.

**P1, why a higher cap did worse (12-12):**
- Three confounds in the sweep above: (1) each cap had its own ready pose (1.5 and 3.6 share `stroke41`, and are
  the two best); (2) the push-speed grid and its speed penalty scale with the cap (`lowcap.SCALES * vmax`, score
  `/ vmax`); (3) **the in-swing table backstop (`rally_play._check_stop`) stops a fast swing for its lag**: it
  stops when the measured paddle is > 3 cm under where the plan has it *this tick* and dropping. An arm 80-100 ms
  behind its commands is always > 3 cm under a fast stroke that has turned back up, so it stops swings with the
  paddle 16-50 cm over the table (limit 12, median 27). Proof: same cap 1.5, same ready pose, only a weaker speed
  penalty (`--push-ref 1.5`, faster pushes) -> 8 -> 136 smooth stops, returns 42 -> 15 % (`p1_D_superset_ff`);
  with RealG2-style lead it is worse (`des` is the command, 85 ms ahead: `p1_E_superset_lead`, 18 % mean).
  The paddle never went under 15.6 cm in any of those runs.
- A braking-distance rule doesn't work at speed: at 3.6 rad/s the paddle closes at ~3 m/s and needs ~0.5 m to stop
  (0.1 s dead + 0.2 s braking at 17.4 rad/s^2). At speed the plan, not a stop, keeps the paddle off the table, so
  the watch has to judge the arm against its plan.
- Fix (twin opt-in, `rally_eval --table-watch window`, `rally_play.TABLE_WATCH`): the same 3 cm rule against the
  plan's lowest clearance over the last 0.12 s (+ the lead without a feedforward), i.e. lag-compensated. The floor
  (12 + 2 cm and closing) is unchanged. Smoke (cap 3.6, 2 seeds): 15 -> 3 stops, paddle min 16.2 cm, 0 faults.
  **This touches the robot's table backstop: the default stays "lag" until you OK it for the robot.**

**P1 sweep with the window watch (12-12 night; 10 seeds x 30 balls, clean returns gentle / DM, real-lag arm, accel
17.4, one ready pose for every cap; base = `p1_fast_acc17`):**

| config | 1.5 | 2.0 | 3.0 | 3.6 | mean | merge |
|---|---|---|---|---|---|---|
| G: window, twin feedforward | 46.7 / 34.0 | 39.7 / 34.3 | 33.7 / 30.7 | 34.7 / 27.0 | 35.1 | FAIL (3.6 gentle -3.6) |
| **H: window, RealG2-style 85 ms lead** | 47.3 / 37.0 | **48.0 / 36.3** | 38.3 / 34.0 | 39.3 / 29.0 | **38.6** | **PASS (+7.5)** |
| I: window, feedforward, push ref 1.5 | 47.0 / 36.0 | 39.7 / 34.7 | 38.7 / 32.0 | **46.7 / 35.0** | 38.7 | PASS (+7.5) |
| F: H + 9 m/s ball-speed rule (twin what-if; base H) | 48.0 / 39.7 | **50.0 / 41.0** | 42.0 / 34.3 | 43.7 / 33.7 | **41.5** | PASS vs H (+2.9) |

- 0 faults, 0 paddles lost; the measured paddle never under 13.8 cm over the table (limit 12) in any cell.
- **The lag-blind table watch was the main thing a higher cap paid for.** With it fixed, 2.0 = 1.5 (H) and, with the
  cap-independent push grid (I), 3.6 = 1.5 within one SE: a faster arm no longer does worse.
- **Speed doesn't buy returns yet**: the misses left are aim (net_or_wide 50-90 a cell), no_swing (no contact point
  reachable in time: 40-90) and plain misses -- P2's work (aim, prediction, later re-plans), not the arm's.
- Not yet run: H + push ref (the two together).
- **The 9 m/s ball-speed rule (F) is worth +2.9 on H** (every cell up, none down): letting the planner treat
  faster balls as playable buys returns at every cap. Twin-only what-if: the robot's rule is unchanged; it moves
  to the robot only with your OK, after R3's shadow swings.
- H's aborts are all `too_close_to_table` and grow with the cap (gentle 11 / 22 / 31 / 26), median 17-29 cm
  over the table, paddle never under 13.8 cm. Likely the 85 ms pure-time lead cutting the corner at a fast
  stroke's bottom (the arm really is > 3 cm under every recent plan pose): the fix is a better follower, not a
  looser watch. (G, with the feedforward, has fewer at 3.0 / 3.6: 19 / 14.)
- Interim MVP speed target stays **1.5 rad/s** (stop-tested); 2.0 costs nothing in the twin and is the first
  R2 step up.

### P2. Twin stack to the MVP bar (4-6 days, parallel on the GPU)
- **Late re-plans** at the P1 speed: commit the stroke from the newest prediction up to ~80-120 ms before contact.
- **Prediction**: plan off the blade centre (run 7's next step); a bounce model fitted to the real table (R1 tosses);
  test the 60 Hz what-if only if the Thor can deliver it.
- **Stroke**: keep the planner; retrain the Warp residual (contact timing / point / face / push) at the new speed, CPU
  twin judges.
- **Rally loop**: the twin person plays the robot's return back (DM shot prior from the landing point), so "3+ hits"
  is measured, not inferred.
- Gate: the MVP twin bar above, 10 seeds.

**P2 progress (12-13 night, twin only):**
- **A twin bug made every earlier number pessimistic** (`9840ec1` CPU, `37825bf` GPU). The ball scene re-posed the
  blade at each tick's new pose 2 ms after the last chunk had put it there. So for 2 ms of every 10 ms tick a
  swinging blade met the ball at rest. On gentle c2.0, 4 seeds, 9 of the 17 returns that bounced on our half came
  off a blade at zero velocity, 7 of them mid-swing. `rally_eval --legacy-paddle-step` reproduces the old twin.
  The P1 tables above are on the old twin; **H2 (H on the fixed twin) is the P2 base.**

| config (fixed twin; gentle / DM % clean, 10 seeds) | 1.5 | 2.0 | 3.0 | 3.6 | mean | merge |
|---|---|---|---|---|---|---|
| **H2: H** (base p1 H) | **61.3 / 44.3** | 53.3 / 39.7 | 49.0 / 37.3 | 50.7 / 39.7 | **46.9** | PASS (+8.3) |
| J2: H2 + push ref 1.5 (base H2) | 59.0 / 45.7 | 53.7 / 39.7 | 52.0 / 39.3 | 53.0 / 39.7 | 47.8 | PASS (+0.9, noise) |

- **H2 at 1.5 rad/s meets the gentle-feed bar** (61.3 % >= 60 %). Rallies of 3+ hits: 23.3 % (bar: 25 %).
  0 faults, 0 paddles lost in every cell.
- What H2 doesn't return (per cell, 300 balls): no_swing 50-77, net_or_wide 14-42, missed 22-46, too_fast
  (the profile's 6.5 m/s rule: a robot safety rule, unchanged) 22-32.
- Every no_swing ball ends with "no contact point in reach (ball path outside the window)". That is the *last*
  attempt's reason, made once the ball is too close. The planner's own counts put "run-up: not enough time at
  this cap" and "chain: no time to stage" far ahead, and re-plans are refused for run-up more often than they
  succeed (gentle c2.0: 1,524 refused vs 987 re-planned).
- **Aim bias isn't the lever** (H2 c2.0, 6 seeds; each missed ball's closest pass to the blade, in the blade
  plane). Real swing-and-misses: mean offset y -5 / -10 cm and z +6 / -1 cm (gentle / DM), with a spread of 9-19 cm.
  That is a spread, not a constant to correct. The big one-sided offset seen earlier (y -14, z +8 to +19) is from
  balls with no swing, which pass the blade at the ready pose. That pose was already chosen for run-up time to
  the backswing (`lowcap_ready.py`). Matches run 7 and the GPU study: a missed ball's last plan is ~0.65 s old
  because its re-plans were refused.
- **GPU twin re-checked after the fix** (`results/warp/stroke_check_fixed_1213.json`). Natural_chain bank, c2.0,
  seeds 100-102, 188 balls, both twins fixed: same touches 188 / 188, same clean verdict 186 / 188.
  **Prediction error on the fixed twin** (`results/warp/stroke_pred_error_fixed_1213.json`, 153 planned balls):
  returned 7.3 cm median (last plan 0.41 s before contact), missed **21.7 cm** (0.64 s). Return rate 96-100 % under
  10 cm of error, 36 % over it. The lever is the last plan's age: re-plans the arm can still make.
- H2's aborts are all the table watch's `too_close_to_table` (9-33 a cell). At cap 3.6 DM, seed 17, a paddle
  corner reached 11.2 cm over the table (limit 12); every other cell stays at 16 cm or more.
- **L, off-centre contact (`--off-centre 0.04`, only where the centre is out of reach): FAIL, stopped after the
  1.5 cells** (gentle 55.7 % = -5.6, DM 41.7 % = -2.6). It was used in 92 of 1,106 plans, and misses rose 22 -> 30.
  With 7-20 cm of prediction error, a contact 4 cm off the centre leaves only ~4 cm of blade on one side.
- **K2, re-plans until 0.10 s before contact (was 0.15): no change.** The 1.5 / 2.0 cells were identical to H2. Every
  extra re-plan in that window was refused (refusals 1,715 -> 1,999, re-plans 995 = 995): the arm can't make them.
- The late across-the-face re-aim is refused whole far more often than it's accepted (H2 gentle c1.5: speed 616,
  acceleration 407, gate 352 vs 361 accepted). New option `--correct-partial`: retry at shares of the move through the
  same checks.
- **M, re-plans ranked by nearness to the current contact pose (`--replan-near 1.0`): FAIL**, mean 47.2 % (+0.2).
  DROPs at gentle 1.5 (-3.6), DM 3.6 (-3.0), gentle 3.6 (-5.7). Gains at DM 2.0 / 3.0 (+5.6 / +4.0).
- **N, partial late re-aims (`--correct-partial 0.6 0.35`): FAIL**, mean 47.5 % (+0.6). Its one DROP is gentle 1.5
  (-4.0); DM 2.0 / 3.0 are +4.3 / +4.7. The partial re-aims are taken (about 6-20 at each share per seed) and stay
  inside the checks: 0 faults.
- **K3, re-plans until 0.08 s with a 1.5 cm threshold: FAIL, stopped after 6 cells** (DM 1.5 -3.3, gentle 1.5 -7.0;
  mean of 6 cells -0.3).
- Every P2 variant scores gentle 1.5 below H2 (J2 59.0, M 57.7, N 57.3, L 55.7, K3 54.3 vs 61.3), and most score DM
  2.0 / 3.0 above it. That looks like H2's own luck in those cells as much as the variants' effect: the gate compares
  against one run of the base. A paired comparison (same seeds, the difference per seed) or a 2 SE rule would make
  the gate fairer; that's your call. Re-gated below under the paired rule.
- Twin setup quirk (not fixed, twin only): with seed 73 the robot ends its walk-up with the torso off the stance
  (body joints 0.60 / -0.26 instead of 0.72 / 0, base x +0.13 m). No ready zone solves from there and `rally_eval`
  stops with `KeyError: 'middle'`. The 21 other seeds checked (the 10 scorecard seeds and 41, 43, 47, 53, 59, 61, 67,
  71, 79, 83, 89) set up the same. The fresh-seed check uses 83 instead.
- **Fresh-seed check** (seeds 41, 43, 47, 53, 59, 61, 67, 71, 79, 83). H2 itself scores gentle 1.5 at **54.0 %**
  (61.3 % on the scorecard seeds) and FAILs the gate against its own first run (mean 45.8 %, -1.2; DROPs at gentle
  1.5 -7.3 and gentle 3.0 -4.0). So the gentle 1.5 drops above are mostly the base's luck. N against H2 on these
  seeds: **PASS, mean 48.1 % (+2.3)**, no DROP (gentle 1.5 -1.7, DM 3.6 +5.7). Over both seed sets N is +1.5 points
  and gentle 1.5 is -2.9. Under the cell rule it passed one run and failed the other (re-gated below). Gentle 1.5 over 20 seeds: H2 57.7 %, just under the 60 % bar.
- **Gate rule since 12-13 (your decision): paired, per seed.** On the seeds both runs share, each seed's change is the
  mean over the cells of (candidate - base). A candidate fails only if the mean of those changes drops by more than
  2 SE, or a cell has more faults or more paddles lost than the base. `rally_scorecard.py --gate paired` is the default
  now and prints each cell's paired change (SE); `--gate cell` keeps the old rule. Tests:
  `tests/test_rally_scorecard.py`. Re-gated against H2, scorecard seeds:

  | variant | paired change (SE) | verdict |
  |---|---|---|
  | J2 push reference | +0.8 (0.8) | PASS |
  | K2 re-plans to 0.10 s | +0.0 (0.0) | PASS (identical) |
  | K3 re-plans to 0.08 s | -0.3 (1.0) | PASS, 6 of 8 cells |
  | L off-centre 4 cm | -4.2 (1.4) | **FAIL** (-3.0 SE), 2 of 8 cells |
  | M re-plans near the current pose | +0.2 (1.0) | PASS |
  | N partial re-aims | +0.6 (0.9) | PASS |
  | N, fresh seeds (vs H2 on those seeds) | +2.3 (0.9) | PASS |

- **Adopted for the twin: N.** It passes on both seed sets and gains on both (+0.6, +2.3). The P2 twin base is now
  **H3 = H2 + `--correct-partial 0.6 0.35`**. J2, K2, K3 and M pass but gain nothing, so they stay off. `rally_play`'s
  own default stays off (CORRECT_PARTIAL = None): turning it on for the robot is a decision for when you're at it.

**Setup step (12-13/14, step 1 of 4 of the "real rally" chain; twin only; report `~/roplay_agents/pp_setup_REPORT.md`):**
- **Grip B fix.** Since the profile became grip B in the sleeve (twist 90), a ready pose picked for the bare handle held
  the face 90 deg off and the swing library came out empty (3 rally tests failed). The ready pose now follows the mount
  (`mount.ready_follows_mount`: same blade point and face, re-solved, gate-cleared; `READY_FACE` unchanged). Tests green.
- **The base, re-measured** (`scripts/rally_scorecard_base.sh s1_base_H3`: H3 = H2 + N, grip B, 10 seeds, caps
  1.5-3.6): **identical cell for cell to `p2_N_partial`** (the twin is deterministic per seed, and N already ran grip B
  as a twin mount). Mean 47.5 %; gentle / DM: 1.5 **57.3 / 46.0**, 2.0 53.3 / 44.0, 3.0 49.7 / 42.0, 3.6 49.0 / 39.0.
  This is every later step's "before" (the "61 %" was H2's single run on these seeds).
- **A. Auto setup at a table** (`roplay/rally/table_setup.py`, `play_rally_robot.py setup`): three head looks merged,
  the existing depth table fit, the robot's pose, the torso crouch for the table's height, the head pose, reach and
  view checks, spoken advice, a session file the stages read (`--session`). Twin test (`scripts/rally_setup_eval.py`,
  10 random tables 0.73-0.79 m in four colours, robot +-40 cm / 0-40 cm back / +-20 deg, a person's 2 cm / 1 deg roll
  error): **10/10 placed within 5 cm / 3 deg in 2 rounds (median); table pose error median 2.9 mm / 0.14 deg (max
  4.9 mm / 0.25 deg), height 2.3 mm, net 1.1 mm; reach 10/10; 1.4 s a round in the twin** (~10-12 s on the robot: the
  head's 0.3 rad/s rule). `results/pingpong/setup_1213.json`.
  - Scorecard from the self-calibrated state (each seed: the setup's final placement, table height, crouch, and its
    *believed* table) vs the hand-entered base, caps 1.5 / 2.0: **-0.4 points paired (SE 1.5): PASS, within noise**
    (`s1_A2_selfcal`; gentle / DM 1.5 55.0 / 44.7, 2.0 54.3 / 45.0; 0 faults). Split (gentle 1.5): calibration error
    alone +2.0 (SE 2.6), placement + height + crouch alone +1.7 (2.8), the null session = the base exactly.
  - A first run lost 7 points: the crouch moves the shoulder 6-11 cm along x for +-3 cm of table and the advice moved
    the base *with* it (sign bug, fixed `22f1323`; seed 7 ended 9 cm too close).
- **B. The head.** The twin's eye had **no field of view** before 12-13 (it saw the ball wherever the head looked).
  `rally_eval --head fixed|lead` (`roplay/rally/head_view.py`): a frame holds the ball only inside both stereo images at
  the head's joints at that frame's time. Caps 1.5 / 2.0, 10 seeds:

  | config | paired vs | change (SE) | verdict | in view: flight / last 45 cm | pred. error at contact, median |
  |---|---|---|---|---|---|
  | B0 fixed head -0.20, view on | base (no view) | -0.7 (0.9) | PASS (the cost of the view) | 85-86 % / 55-56 % | 10.9-12.2 cm |
  | B1 head leads the ball (EKF, vendor head 2.5 rad/s / 40 rad/s^2 under the arm cap, 0.105 s lag) | B0 | **-2.5 (1.0)** | **FAIL** | 98-99 % / 96-99 % | 10.6-13.2 cm |
  | B2 as B1, head at today's robot rule 0.3 rad/s | B0 | **-5.4 (1.2)** | **FAIL** | 88-92 % / 86-90 % | 10.2-13.2 cm |
  | B3 as B1 + 5 ms camera / joint stamp offset (ball error 19-24 mm p90 while the head turns) | B1 | -0.5 (1.0) | PASS (no further cost) | 98-99 % / 96-99 % | 11.2-13.8 cm |
  | D1 fixed head + the head / torso lag model (diagnostic) | B0 | +0.0 (0.0) | identical | 85-86 % / 55-56 % | |
  | D2 B1 without the lag model (diagnostic) | B1 | +0.5 (1.3) | (vs B0: -2.0 (1.3)) | 96-99 % / 94-99 % | 10.9-14.7 cm |
  | T torso yaw with the stroke (run 5's waist turn) at the vendor waist limits 1.21 rad/s / 2 rad/s^2, 0.15 s lag | base | **-36.0 (1.1)** | **FAIL** | (no view model) | |

  - Seeing the whole flight doesn't lower the prediction error at contact (~11-13 cm either way): the late frames
    don't become better plans (the arm refuses most late re-plans: P2's finding). The tracking head adds net / wide
    contacts (gentle 1.5: 16 -> 33). Diagnostics: the head / torso lag model changes nothing with a still head (D1 = B0 exactly) and isn't the cause with a moving one (D2, tracking without the lag: +0.5 (1.3) vs B1, -2.0 (1.3) vs B0). The exact mechanism of the drop isn't pinned down; what is clear is that the tracking head doesn't buy returns.
  - The tracker costs 0.19-0.29 ms a control tick (median) beside the planner: no latency on the camera -> plan path.
  - Both flags stay off (defaults unchanged). The fixed head at -0.20 stays; the setup's head pick lands on -0.21.
- Zone game: out of the plan (user 12-13); its code stays.

**Robot step (12-14, step 2 of 4 of the "real rally" chain; twin only; report `~/roplay_agents/pp_robot_REPORT.md`,
numbers `results/pingpong/robot_1214.json`, runbook `docs/ping_pong_session_1214.md`):**
- **The real path exists.** `play_rally_robot.py stance / shadow / returns / rally / points` (roplay/rally/robot_play.py,
  point_log.py). It refuses before anything moves at a cap above a passing stop test (`speed_caps.measured_stops`; 1.5
  is covered), above 0.3 without `ROPLAY_OPERATOR_ONLY=1`, or without the vendor's contact detection on at MEDIUM+. It
  plays without the two-cap governor (its clear radius at 1.5 rad/s is 6.8 m, past the 3 m watch), under the rally
  gate's person rule (1.1 m), with the stop words, the dead-man and the vendor trip watch (RealG2's pick span: a trip
  latches STOP and ends the stage). The table comes from the setup, calibrated before the stance: in the stance the head
  can't see the near edge (twin: the fit failed or locked 0.44 m off). Every point is logged (P5) and `points` fits the
  arm lag and the ball pipeline.
- **Blocker 1: planner compute.** On the robot code path the planner takes **p50 144 / p90 260 ms** per plan (desktop,
  alone). The robot drops plans over 50 ms and the plan runs inside the 100 Hz command loop (15 ms HAL watchdog): twin
  dry run, 0 of 26 feeds returned (22 no swing). With the budget charged in simulated time (as the scorecard twin), the
  same path returned 5/10, made a 4-hit rally, swung at 7/10 software balls. Async planning at today's compute (twin, 0.26 s budget, link 1.5): gentle **37.7 %**
  (-19.7, SE 3.4), DM 26.7 % (-19.3, SE 2.8): async alone isn't enough; the planner must also get faster. **Next step's
  first job.**
- **Blocker 2: the link-point limit.** Operator-only caps every link point at `operator_link_speed_m_s` (1.0 m/s); the
  twin never applied it at raised caps. On RealG2's own mirror measure 73 % of the base's strokes exceed it (peak 2.0).
  Twin (`rally_eval --link-limit`), paired vs base, cap 1.5: 1.0 -> gentle 23.7 % (-33.7, SE 3.1), DM 25.3 % (-20.7);
  **1.5 -> 56.0 / 48.3 % (-1.3 / +2.3, within noise)**; 2.0 -> identical. The user's call: raise it to 1.5.
- Twin dry run of the runbook on the robot code path: sensors, stance pass; shadow / returns / rally 0 faults, every
  clearance (paddle >= 18 cm from the table), stop word mid-swing passes; the returns lines fail on blocker 1 (as above).
- Speed target stays **1.5 rad/s** (the base's best cell, inside the 12-08 stops). Higher caps return less in the twin
  today (57.3 / 53.3 / 49.7 / 49.0 % at 1.5 / 2.0 / 3.0 / 3.6): the R2 ramp above 2.0 is an optional later block (the
  ramp already reaches 4.7 rad/s; evidence -> `measured_stops` + the code ceiling in the same change).
- Vendor contact detection at MEDIUM during strokes: not measurable in the twin (the vendor's observer and its model
  are not ours). Estimate from the twin's grip load (0.195 kg paddle, up to 5.3 N at the grip): up to ~3 N m at J1-J3
  from the undeclared paddle, against MEDIUM's 4.2 (J1-2) / 1.7 (J3-7) N m on >= 3 joints -> a false trip is possible.
  R3 measures it (the trip watch's `peak_disturbance_nm`); declaring the paddle as the vendor payload is the fix if so.

**Returns step (12-14, step 3 of 4 of the "real rally" chain; twin only; report `~/roplay_agents/pp_returns_REPORT.md`,
numbers `results/pingpong/returns_1214.json`, runbook `docs/ping_pong_session_1214.md`, morning `pp_morning_READY.md`):**
- **Planning beside the loop** (`roplay/rally/plan_async.py`): one job at a time (first plan / re-plan / re-aim), computed
  as if applied at t + budget and applied then only if done, unchanged and still ahead of the arm. Thread on the robot;
  real-time probe: 2000 ticks at 100 Hz with 521 plans beside them, tick gap max 11.7 ms (watchdog 15 ms).
- **Planner compute, same plans:** p50 / p90 144 / 260 ms -> one process 34 / 57 ms (FK on a private MjData, cached
  paddle corners, numba landing, scalar library lookup, array screen rows, analytic blade Jacobian; scorecard identical
  +0.0, SE 0.0) -> 3 processes (`roplay/rally/plan_pool.py`: screen, exact solves, plan checks; 48 / 48 plans
  identical) 23 / 42 ms. Thor: not measured (repo hint ~2x the Mac); R3 measures it, `--plan-budget` follows it.
- **The plan budget is now the main cost on the robot path** (twin, gentle 1.5, no link limit, base 57.3 %): 15 ms
  60.3, 30 ms 54.3, 45 ms 50.3, 65 ms 43.0, 100 ms 31.7, 130 ms 21.7. Mostly the first plan's delay (65 ms on first plans
  only: -13.7; on re-plans / re-aims only: -6.0). Robot settings R0 = link 1.5 + 45 ms: gentle 50.7 / DM 37.7 (-7.5).
- **Diagnosis at R0:** the top miss is no swing (gentle 94 / 300): no candidate in time (the in-window points too soon:
  344 + 171 tries vs 141 outside the window) and ~38k build tries out of time (chain / run-up). Time is the constraint.
- **Adopted (gate passed, real gain): acceleration 22 rad/s^2** (the vendor's own gestures on this arm: 21-25). Full
  scorecard (planning free) **+4.7 points (SE 0.7), every cell up: gentle 60.7 / 55.7 / 56.3 / 57.3, DM 48.0 / 48.3 /
  46.3 / 45.7 at 1.5 / 2.0 / 3.0 / 3.6**; R0 + acc 22 = R1: +2.8 (SE 1.9). Robot: `--acc 22`, the user's call (default
  17.4). Dry run on the robot code path (real planning time, link 1.5, 50 ms, 3 processes): **returns 5/10, best rally 3**.
- **Not adopted** (paired vs R0 or R1): first plan on a looser track -5.2 FAIL; window from 8 cm -0.3; min stroke lead
  80 ms +0.0; split budgets 35 / 50 ms +0.2; contact at / after the peak -3.3; aim deep 0.95 -3.5 FAIL; net margin
  10 cm +0.2; slower pushes -0.3; robot 5 / 10 cm right +0.7 / +2.2 (noise); run 8's cap-1.0 / 2.0 ready poses -15.0 /
  -10.0 FAIL; 18 exact solves +1.2; plan at the full cap -1.5; push share 1.0 -7.7 FAIL; 20 candidates -0.7. The
  planner already holds the coaching rules (spin-aware face, middle target, slow pushes): the losses are time, not choice.
- **Speed** (45 ms budget, no link limit): returns stop rising at 1.5. Acc 17.4: gentle 50.3 / 46.0 / 39.3 / 33.3, DM
  30.0 / 31.7 / 29.7 / 24.0 at 1.5 / 2.0 / 3.0 / 4.7; acc 22: gentle 52.0 / 53.0, DM 38.0 / 41.7 at 1.5 / 2.0 (higher caps:
  the report). Paddle at contact ~2.0-2.2 m/s median at every cap; the stop's blade travel at 25 rad/s^2 0.08 / 0.13 /
  0.18 / 0.31 m. Head tracking and the torso failed step 1: not swept.
- **Movement (numbers only):** a side-step has ~57 ms between reading the shot and the stroke's run-up: < 1 mm at 0.3
  or 0.7 m/s. No gain. (Return rate by lane: 13 % at y -0.225 to 66 % at +0.125; re-placing the robot 5-10 cm: noise.)
- **Rally loop:** with the twin person hitting the return from where it is (`--person-from-landing`): R0 gentle 43.7 %,
  rallies of 3+ 2.3 %; R1 (acc 22) 51.3 %, **10.1 %**. Bars: gentle 60 % (met only planning-free with acc 22), rallies
  of 3+ 25 % (best 20.9 %, planning-free).

**Learn step (12-14, step 4 of 4 of the "real rally" chain; twin only; report `~/roplay_agents/pp_learn_REPORT.md`,
numbers `results/pingpong/learn_1214.json`, policy `docs/research/ping_pong_learned_1214/residual_ppo_1214.npz`, 58 KB):**
- **The question: is training / RL what's needed?** Answer: **in the planning-free twin, a learned stroke residual is a
  real gain; on the robot path (link limit + planning time), it is not. It stays off (`--residual`, default none).**
- **GPU env on today's base** (`roplay/rally/stroke_rebuild.py`, `warp_stroke_env`): strokes recorded on the base
  (`rally_eval --record`, seeds 100-127, 4 caps, 6725 balls), rebuilt from the run's own setup with the command-lead
  delta, replayed through the arm's per-joint dead time (`apply_dead_time` = the CPU twin's hold per tick, tested).
  Agreement with the CPU twin: **99.6 / 98.8 % same touches, 98.6 / 97.0 % same clean returns at 1.5 / 2.0** (without
  the dead time: 88-89 %). The Warp arm now carries the mounted paddle's mass (`warp_rally.CARRY_MOUNT_MASS`).
- **Training:** numpy PPO (`roplay/rally/np_policy.py`; no torch on this machine), 36 -> 64 -> 64 -> 7, paired advantage
  (the planner's own stroke on the same randomised ball), domain randomisation per stroke: arm dead time +-10 ms common
  + 3 ms per joint (the 12-08 fit's spread), launch / eye errors (4 mm, 1 %, spin 15 %), eye noise on the policy's
  input, ball-table friction 0.2-0.3 (per world). 80 iterations x 8192 worlds, 15 min. Held-out seeds (GPU): +2 to +8
  points on planned strokes. Robust in the GPU twin across the range and past it (dead time +20 ms: +5.0; errors x2:
  +5.4; friction 0.2 / 0.3: +3.7 / +4.6). What it does: ~1 deg face tilt, a few mm sideways, +-6 ms per ball, pushes ~5 %
  gentler.
- **Headroom first:** on strokes the planner already plays, the best of 16 random nudges (picked on half the randomised
  replays, judged on the other half) returns 76.7 vs 74.2 % (1.5) and 76.5 vs 73.2 % (2.0); 1 stroke in 4 flips
  return / miss from the randomisation alone.
- **CPU gate (planning free, the base `s3_F_acc22_full`):** residual on every build (`--residual-scope all`): **+6.7
  (SE 0.7), every cell up, PASS**, mean 52.3 -> 59.0 %; only on strokes the planner built (`accepted`): **+6.7 (SE 1.2),
  every cell up, PASS**, gentle 1.5 **65.3 %**, rallies of 3+ **23.8 %** (bar 25 %). Fresh seeds (1.5 / 2.0, scope all):
  **+5.9 (SE 1.4), PASS**, rallies of 3+ up in every cell. 0 faults. More aborts (paddle near the table) at 3.0 / 3.6
  (gentle 31 -> 44-45), unchanged at 1.5.
- **Robot settings (R1: link 1.5, 45 ms planning, acc 22; base `s3_E6_acc22`):** residual with its planning time *not*
  charged **-0.8 (SE 2.0)**: no gain; charged (the residual adds per plan p90 **27.5 ms** accepted / **41 ms** all):
  **-8.5 (SE 2.0) / -8.7 (SE 2.4): FAIL**. Once per plan (`final`, the GPU trainer's semantics): 3-seed smoke 52.2 vs
  56.7 % and still +12-16 ms per use. Robot code path dry run (10 feeds): 4/10 vs 5/10, both ALL PASS.
- **Latency:** the forward pass is 13.9 kFLOPs: **0.008 ms** p90 on this CPU (GPU kernel 0.095 ms), Thor ~0.016 ms
  (ASSUMED 2x) -- under the 2 ms budget by 100x. The cost is the planning it triggers (an extra stroke build +
  check_plan): 27-41 ms p90 per plan, against the ~0.35 points / ms the robot path loses.
- Found: seed 73 can't set up the base (no "middle" zone pose after the ready pose follows the mount): pre-existing.
- **Next if RL is pursued:** a bank recorded under robot settings (link limit, planning budget), the link limit in the
  GPU rebuild, and a residual whose check shares `_plan`'s (no second check_plan): the gain must beat ~10 points of
  planning cost at today's p90, or the residual must cost < 3 ms.

### P3. Human opponent (1-2 days, parallel with P1/P2)
- Replace the capsule hitter with a real human model (options below; your pick), driven from the same clips
  (procedural strokes, DM-aligned shots, video-lifted pose) by IK on its joints.
- Used for: renders, synthetic stereo footage for the ball eye / person watch, the person rule (reach distance).
  Gate: the ball eye and person watch scores on the new renders within 2 points of the old ones (or better), and
  your OK on how it looks.

### P4. Robot bring-up (2-3 robot sessions; each step needs your go)
| step | what | pass |
|---|---|---|
| RS setup (12-13) | `play_rally_robot.py setup`: the table found from head looks, where to roll the robot, the session file | placed within 5 cm / 3 deg; reach + view lines pass; <= 15 s |
| R0 sensors | `play_rally_robot.py check / sensors`: stereo calibration, ball eye on real frames, real latency camera -> plan | ball seen in >= 90 % of frames in flight; latency measured |
| R1 table + ball | 20 tosses: bounce fit of the real table, rubber | twin bounce model refitted |
| R2 speed | stop-test ramp to the P1 cap (`stop_test.py --ramp`, 2.5 / 3.0 / ...), evidence entered, ceiling raised in code with it | every stop <= 0.4 s |
| R3 paddle | TPU sleeve on, shadow swings at the P1 cap (12-14: `play_rally_robot.py shadow`, a software ball, detection on), lag measured vs twin | paddle turn < 5 deg; twin lag within 10 ms; plan p90 <= the plan budget (12-14: 50 ms on the desktop with 3 processes; the Thor's sets `--plan-budget`); 0 vendor trips |
| R5 returns | gentle aimed feed, 50 balls | >= 50 % clean returns |
| R6 rally | free gentle rally | MVP bar |

(12-13, user: the zone game (old R4) is out of the plan -- not demo-worthy. Its code stays for the twin rehearsals.)

Every robot point goes straight into the twin (P5) the same evening: the gaps found are the next P1 / P2 work.

### P5. Data from every point (build during P2, used from R0)
- Per point: stereo frames (or crops around the ball), ball track + predictions with timestamps, planned vs commanded
  vs measured joints at 100 Hz, paddle pose, outcome label (auto from the tracker, operator can correct in the
  console), the person's pose track. One episode format with the factory recorder (`roplay/factory/episodes/`).
- A replay tool: real point -> twin (same ball, same commands) -> where the twin and the robot disagree.
- This is the dataset for the next stage: learned strokes / a policy, better spin reading, backhand, longer rallies.

## Decisions (user, 12-11)
1. **Speed: the twin decides.** P1 matches the twin arm to the maker's limits and the robot logs, sweeps 2.0 -> 4.7
   rad/s; the robot is asked only for the cap that buys returns, proven by the stop-test ramp (R2), the user across
   the table (>= 2 m from the shoulder).
2. **Human model: CMU humanoid + skin** (options below): CMU first, then a CC0 body mesh as its `<skin>`.
3. **Priority: side track.** Twin phases P0-P3 and P5's tooling now; robot steps R0-R6 queue after demo 1.
4. **Hardware:** TPU sleeve printed (record its bore; R3 checks the fit). Table + net on hand; the robot has to be
   moved to it (a robot-day setup item before R0).

## Human model options (researched 12-11)
No official MuJoCo model looks like a real person: every MJCF human is capsules or a skeleton / muscle model. The
only clean way to a realistic look is MuJoCo's `<skin>` (a skinned mesh bound to the body tree; visual only, drawn by
the normal offscreen renderer, not by MJX).

| # | option | licence | DoF | look | from our keypoints |
|---|---|---|---|---|---|
| 1 | **dm_control CMU humanoid** `humanoid_CMU_V2020.xml` (github.com/google-deepmind/dm_control, `locomotion/walkers/assets`) | Apache-2.0 | 56 + free joint, wrists + hands | capsules, tidy | mink IK on sites at the COCO joints; paddle welded to the right hand; an actuated version exists for later physics |
| 2 | **#1 + a CC0 body mesh as `<skin>`** (Anny, github.com/naver/anny, Apache-2.0 / MakeHuman CC0 assets; or MPFB2) | Apache-2.0 + CC0 | same as #1 | realistic, textured, varied body shapes / ages | same qpos as #1; one-time Blender script for the mesh, UVs and bone weights onto the CMU bodies (no ready converter) |
| 3 | Meta MHR (github.com/facebookresearch/MHR) skinned onto a skeleton | Apache-2.0 (SAM 3D Body checkpoints: SAM License, check) | parametric rig | realistic | no MJCF converter; plus: SAM 3D Body lifts video straight to MHR poses |
| 4 | SMPLSim `smpl_humanoid` (PHC / ProtoMotions body) | code BSD-3, **SMPL model non-commercial** (Meshcapade licence to sell) | ~69 | capsules / rough hulls | best tooling (AMASS, physics tracking) |
| 5 | MuJoCo `model/humanoid/humanoid.xml` | Apache-2.0 | 21, **no wrists** | capsules | can't hold a paddle properly |

Rejected: MS-Human-700 (Menagerie; muscles + bones, heavy), MyoSkeleton (non-commercial), SMPL-X based models
(licence), Menagerie / Playground humanoids (robots or the 21-DoF one).

**Recommendation:** #1 now (a day: drop-in for `HumanMocap`, keeps every clip path), then #2 as the skin step (1-2
days) for the realistic look and varied people in the detector's synthetic footage. Same skeleton either way, so #2
never redoes #1's work.
