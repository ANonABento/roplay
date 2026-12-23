# Overnight 12-05, stage 3: the R1 measurement kit (ready for robot day)

**Result:** `scripts/rally_r1_kit.py` has four steps: eyes, table, rubber and arm. Each writes `summary.json`
with PASS / FAIL per line, exits 0 only if every line passed, has a `--twin` dry-run and re-fits a saved run
with `--replay <run>`. The protocol is one page: `docs/research/ping_pong_r1_protocol.md`. Nothing ran on
hardware. No limits, safety, gate or profile code changed; the arm moves only through the rally's Robot
interface and the safety layer (`build_motion_rig`, `swing.check_plan`, `_check_stop`, person watch).

## Twin dry-runs (final code, MUJOCO_GL=egl, rendered stereo + StereoTracker)

| step | result | the twin's truth vs the kit's fit |
|---|---|---|
| eyes | ALL PASS | 5/5 holds found (1-4 m); tracker p90 9.2 ms a pair; 3-D scatter 0.8 / 10.3 / 18.2 mm (<1.5 / 1.5-2.5 / >2.5 m) vs the assumed 12 / 28 / 72 mm |
| table (20 tosses) | ALL PASS | e(2.45) 0.943 vs 0.931; mu 0.17 vs 0.25 (within the 0.08 tolerance, but low); 19 bounces; flight rms 2.1 mm; slope kept at the published value (bootstrap sd 0.019 is too large to fit it) |
| rubber (40 tosses, 2 seeds) | **NOT PASSED** (1-2 lines) | e(3) 0.818 / 0.807 vs 0.818; face check -3.4 / -1.1 mm; 16 / 12 consistent impacts; **grip e_t0 0.80 / 0.97 vs 0.819**; vt residual 0.44 / 0.52 m/s (the bar is 0.4). Motion, clearances (0.188 m) and receipt pass |
| arm (`--ball-on-blade --twin-stamp-err 0.025 --pushes 2`) | ALL PASS | lag 54.1 ms (36-75 ms per joint); camera stamps 23.1 ms late vs 25 injected (residual 1.6 mm; 21 of 1488 stray sightings dropped) |
| arm (`--twin-delay 0.03`) | ALL PASS | lag 84.1 ms = 54.1 + 30.0: the injected 30 ms is recovered exactly |

Arm targets (reported, not gating), measured in the twin:
- Push timing at the contact plane: p90 18 ms (target 20 ms), MET. With 30 ms of extra delay it is 30 ms, MISS: the metric sees lag.
- A 0.25 m/s push arrives at 0.17-0.18 m/s (median relative error 0.12), MET.
- The zone's strongest push reaches 0.88 of the LP's 0.19-0.21 m/s, MET.
- **Sweep, MISS:** the peak blade speed is 0.33 m/s, 0.53 of the joint-box vertex (0.61 m/s). On 2-5 cm moves at 0.28 rad/s the twin arm never reaches cruise speed.
- 14 moves done. **4 backhand pushes were refused by the gate:** joint2 is at its safe-range limit in the backhand block pose.

Unit tests: `tests/test_rally_r1_kit.py` has 9 tests (8 quick tests plus a slow table `--twin` end-to-end run):
- The table fit recovers the published parameters.
- The rubber fit recovers them too (on scene tracks).
- The face check flags a 2 cm paddle-model offset.
- `fit_lag` finds 42 ms.
- `fit_time_offset` finds 25 ms.
- `push_metrics`, `static_noise` and `DelayedRobot` each have a test.

Together with `test_rally_ball_physics.py` and `test_rally_robot_rig.py`, all 31 tests pass.

## What was built
- `roplay/rally/ball_calib.py` (additive):
  - `bounce_events` and `fit_table`: bootstrap slope sd with a fallback to the published slope; e / vt residuals.
  - `surface_events` and `fit_rubber`: a held paddle's face.
    - Each flight is fitted on its own, the incoming one flown to the face and the outgoing one flown back.
    - Sightings within `near_m` of the face are dropped.
    - The outgoing flight may bounce once on the table.
    - Rejection reasons are counted.
    - Impacts whose paths meet more than 15 mm off the median meeting point are filtered out.
    - e0 / slope / e_t0 come with bootstrap sd.
    - The face check compares where the two paths meet with the modelled face.
  - `split_tracks(split_reversal=)`.
- `roplay/rally/r1_kit.py` (new):
  - twin toss generators;
  - `static_noise` / `noise_by_bin`;
  - `fit_lag` (velocity cross-fit, per joint and pooled);
  - `push_metrics` (contact-plane crossing time, speed, miss);
  - `fit_time_offset` (a ball on the blade vs joint FK; outlier-robust, two passes);
  - `DelayedRobot` (a twin command delay).
- `scripts/rally_r1_kit.py` (new): the four steps, replay, and the merge into `$ROPLAY_DATA/ping_pong/ball_params_r1.json`.
- `scripts/play_rally_robot.py`, two additive changes:
  - `Rig(..., contact=)` and `build_motion_rig(..., contact=)`, so the rubber step uses the published analytic blade contact;
  - `out_dir` makes a unique run dir when two runs start in the same second (they overwrote each other before).

## Findings / unresolved
1. **The rubber grip (e_t0) is weakly determined.** The head camera sees the blade's back, so near contact the ball
   is hidden or merged with the blade:
   - within 6 cm of the face it is found in 0-28% of frames, with a median error of 27 mm;
   - within 30 cm the p90 error is about 80 mm.

   About half the tosses give a usable impact. e and the face check are reliable. Across 6 twin runs e_t0 came out
   between 0.80 and 0.97 for a true 0.819 (with the 4 cm drop it was biased high; `--near-m 0.10` is now the default).
   A robust per-frame refit made it worse and was reverted. Robot day: about 40 tosses; treat e_t0 as indicative.
   Better fixes: a second camera view of the face, or fitting e_t from the outgoing spin with a stronger prior.
2. **Pre-existing, not from this kit:** the tuck -> ready route passes 4.6 cm from the table's body, against a 10 cm bar.
   `play_rally_robot.py glide --twin` (stage 1b) shows it too; the robot-day doc claims 14 cm. The kit reports this
   route apart, as `route_in_clearance`, and gates on its own motion from ready on. Stage 1b / the route owner should look at it.
3. **The sweep reaches only 0.53 of the joint-box vertex** on short moves (twin). Whether the real arm does better is
   what the arm step measures; it feeds the cap study's blade-speed envelope.
4. **The backhand block pose sits at joint2's safe-range limit:** the gate refused 4 of its pushes (stage 4 / block.py should know).
5. **The twin's still-ball scatter is not representative:** 0.07-0.37x the assumed noise, because the render has no
   lens or compression effects. The eyes step is there to measure the real value.
6. **`--detector` is a hook only:** StereoTracker has no `detector=` argument yet, so anything other than `colour`
   raises a TypeError. `make_tracker` passes the name through, so it works as soon as stage 1's detector adds the
   argument (or adapt `make_tracker` to stage 1's API).
7. Table mu came out 0.17-0.22 against the twin's 0.25 (bias low, within tolerance). The table slope is not
   identifiable from about 20 hand tosses (it falls back to the published 0.02).
