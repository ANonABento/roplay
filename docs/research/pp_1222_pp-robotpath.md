# Ping pong robot path: first real balls and the time budget (pp-robotpath, 12-22)

Branch `pp-robotpath` (from g2-runtime cff5004f). Twin, recorded data and tests only: the robot was not used. Evidence is
in `results/pp_1222/pp-robotpath/`.

## Report

**Default changes:**
1. **Safe ends (item 3).**
   - An error mid-point brakes smoothly instead of holding the last swing command.
   - SIGTERM / SIGINT act as the stop word and end the stage; a second signal leaves at once.
   - Every unclean end (an error, a signal, an ENDS_STAGE abort) goes back to the tuck through `route_home`, but only
     with no trip, after a hold, and once the watch is clear. Otherwise the arm holds and the summary says why.
   - The stop word now works in the glide to ready.
   - `echo stop > $ROPLAY_DATA/ping_pong/stop.fifo` stops the arm with stdin on /dev/null.
2. **`--plan-budget` 0.05 -> 0.09 s (item 1).** On the twin with a Thor-like plan time (65-80 ms):
   - at 0.05, 1053 of 1055 jobs are late and returns are 0 %;
   - at 0.09, nothing is dropped and returns are 39.1 ± 2.6 %.

   Honest caveat: against an instant planner, applying plans 40 ms later costs 10.4 ± 4.1 points. A faster first plan
   is worth more than any budget setting.
3. **cmdtime + a 30 rad/s² command acceleration clip, on in the play stages (item 2).** In-point commanded acceleration
   max 216 -> 30, p99.9 140 -> 27, p99 22 -> 17. Returns -0.2 ± 3.0 (10 paired seeds). `rally_play`'s module values
   stay off, so the scorecard is unchanged.
4. **ENDS_STAGE named clearance stops that never occur (item 4).** The rally's stops are `too_close_to_*`, so a
   clearance stop never ended a stage or counted as a fault. Fixed (stricter). Skipping one point is behind
   `ROPLAY_PP_SKIP_ABORTS=1`; no check is weakened.

**Evidence:**
- **Real serves through the live process path (item 6).**
  - 27 truth flights: all detected; 25 reach the plan gate.
  - Time left at plan-ready: p10 60 ms, p50 0.23 s at 0.09 s (7 of 25 flights under the 0.12 s shortest stroke);
    p10 105 ms at 0.05 s.
  - Predicted contact error: p50 7-14 cm, p90 25-33 cm. 20-35 % of predictions made more than 0.1 s out never reach
    the paddle plane.
  - Only 1 of 27 strokes planned. The twin stands elsewhere than the 12-15 robot, so this run is timing and
    prediction evidence, not returns.
- **Self-mask (item 7).** Joints 20-30 ms off the depth frame give false person stops on the swinging paddle: 2-11 %
  of frames at 1.5-2.0 rad/s. `ROPLAY_WATCH_MOTION_PAD=0.035` removes them all. It stays off until the real skew is
  measured.

**Not done:** item 5, the fake-Thor chaos test with real children (plan below). Also found: a dead WatchProc child is
never restarted, so the stage ends after 30 s instead of recovering.

**Robot checks:**
- R3 shadow `plan_jobs.by_kind` p90 at 0.09;
- the watch's joint-to-frame skew;
- the stop pipe;
- one SIGTERM in shadow, to watch the tuck;
- route glide corners: 50-190 rad/s² spikes, outside this change.

# Details

## What changed

| Item | Files | Flag / default |
|---|---|---|
| 3 Safe stop | `roplay/rally/safe_end.py` (new), `rally_play.play_rally`, `scripts/play_rally_robot.py` (`_terminator`, `_safe_tuck`, `Stdin`) | **default on (safer)**: an error mid-point brakes smoothly; SIGTERM / SIGINT act as the stop word and end the stage; every unclean end goes back to the tuck when safe; the stop word is honoured in the glide to ready; there is a stop pipe |
| 1 Plan budget | `plan_async.THOR_PLAN_BUDGET_S`, `PlanDelay`, play `--plan-budget` / `--twin-plan-delay` | **default 0.05 -> 0.09 s** for the play stages and `budget` (the Thor's 3-process plan p90 is 81 ms). The scorecard keeps `PLAN_BUDGET_S` 0.05 |
| 2 Smoothness | `fast_mode.motion_switches` (`ROPLAY_RALLY_CMDTIME`, `ROPLAY_RALLY_ACC_CLIP`), `rally_play.Drive._acc_clip` | `cmdtime` was taken out of `ROPLAY_RALLY_FAST`. **Both default on in the play stages**; the module values stay off (scorecard unchanged) |
| 4 Ends stage | `safe_end.ENDS_STAGE`, `StagePolicy`; `ROPLAY_PP_SKIP_ABORTS=1` | **bug fix, default on (stricter)**: the names now match. The skip rule is behind the flag (off) |
| 6 Replay | `roplay/rally/replay_live.py` (new), `scripts/pp_replay_live.py` (new) | analysis only |
| 7 Self-mask | `head_depth.PersonWatch.motion_pad_s`, `ROPLAY_WATCH_MOTION_PAD=<s>` | off |
| 5 Fake-Thor chaos | not done | see the open items |

## 3. Safe stop

- **An error mid-point** (a planner job, a reader, a bug) now runs `rally_play.smooth_stop` before the error is raised.
  Before, the arm held its last swing command, which is a velocity step at swing speed. The robot's own refusals
  (SafetyViolation, MotionStopped, Interrupted, ContactTrip) are not braked again: those already make the robot hold.
- **SIGTERM / SIGINT** act as the stop word. Mid-swing that gives the rally's own smooth stop. In a glide the robot's
  reflex holds the arm. The stage then ends and the arm goes back to the tuck. A second signal leaves at once and the
  arm holds where it is.
- **Every end except a clean one** now goes back to the tuck through `tuck_when_safe`. This covers an exception, a
  signal, an `ENDS_STAGE` abort and an unattended stop word. The sequence is:
  1. A 0.3 s hold.
  2. No vendor trip, or the arm stays put.
  3. Wait up to 30 s for the person watch to clear.
  4. `Rally.route_home`, which runs the same leg checks as the way in.
  5. `glide`, which checks for a person on every tick and goes through the gate.

  If any of these refuses, the arm holds and the summary records why (`end_tuck`). Before, the arm froze over the
  table.
- **Glide to ready.** `play_rally` used to switch the robot's stop-word reflex off before that glide, so a stop word
  waited until READY. The reflex is now switched off only after the glide (block.py already worked this way).
- **Stop pipe.** `echo stop > $ROPLAY_DATA/ping_pong/stop.fifo` (or `$ROPLAY_PP_STOP_PIPE`) is the stop word even when
  stdin is /dev/null. In a `--yes` run on the robot, a stop word typed or piped also ends the stage.
- **Tests** (`tests/test_rally_safe_end.py`):
  - an exception mid-swing: stopped in ≤ 1.6 × the acceleration limit, then tucked;
  - SIGTERM during the twin glide: held, then tucked;
  - SIGTERM mid-swing: smooth stop;
  - the stop pipe with stdin on /dev/null.
- **Real twin evidence.** A SIGTERM I sent by mistake to a twin returns run gave: `SIGTERM: stopping` ->
  `aborted voice_stop_word ... stopped smoothly` -> `end: tucked`, `no_faults` passes
  (`results/.../sigterm_twin/`).

## 1. Plan budget (twin returns, wall mode, NO --twin-charge-latency, 10 paired seeds x 10 hand feeds, cap 1.5)

`--twin-plan-delay 65,80` charges each job a Thor-like plan time: uniform 65-80 ms, seeded so paired runs draw the same
times. The desktop ran all of these from commit d4d69dbe.

| arm | budget | plan time | late jobs | returns (mean ± SE) | paired vs B |
|---|---|---|---|---|---|
| A | 0.05 | Thor 65-80 | **1053 / 1055** | **0.0 %** (0/97) | -39.1 ± 2.6 |
| B | 0.09 | Thor 65-80 | 0 / 600 | 39.1 ± 2.6 % | (base) |
| C | 0.05 | instant (0 ms, not achievable) | 0 / 843 | 49.5 ± 3.4 % | +10.4 ± 4.1 |

- With the Thor's plan time, a 0.05 s budget drops every plan: the arm never swings. At 0.09 s no plan is dropped.
- **Plans applied 40 ms later cost returns: about 10 points (2.5 SE)** against a planner that would finish inside
  50 ms. This contradicts pp9's "-0.2 at 90 ms", which used the scorecard protocol with fixed charging. The Thor can't
  plan that fast today, so 0.09 is the right default. The gain lies in a faster first plan, not a smaller budget.

## 2. Command smoothness (same protocol as B)

Commanded acceleration is measured on the ticks the rally's Drive commands (READY / POINT / POST / ABORTING), in
rad/s² for the worst joint. The SETTING glide (Rally.glide) is listed apart.

| arm | switches | returns | paired vs B | acc p99 | p99.9 | max | glide max |
|---|---|---|---|---|---|---|---|
| B | none | 39.1 ± 2.6 | | 22.2 | 140 | 216 | 167 |
| E | cmdtime | 39.4 ± 2.2 | +0.3 ± 2.2 | 16.1 | 27 | 103 | 190 |
| F | cmdtime + clip 30 | 38.2 ± 2.2 | -0.8 ± 2.7 | 17.7 | 27.8 | **30.5** | 190 |
| G | clip 30 | 39.4 ± 2.5 | +0.3 ± 3.3 | 25.3 | 30 | 194 | 167 |

F and G ran on the first clip, which overshot. The rerun on the fixed clip (commit 634c0f64, arms B2 / E2 / F2 / G2)
is below.

**Rerun on the fixed clip** (commit 634c0f64, the same protocol). B2 reproduced B exactly: the code between the two
commits changes nothing at default settings.

| arm | switches | returns | paired vs B2 | acc p99 | p99.9 | max |
|---|---|---|---|---|---|---|
| B2 | none | 39.1 ± 2.6 | | 22.2 | 140 | 216 |
| E2 | cmdtime | 39.4 ± 2.2 | +0.3 ± 2.2 | 16.1 | 27 | 103 |
| F2 | cmdtime + clip 30 | 38.9 ± 2.0 | **-0.2 ± 3.0** | **16.7** | **27.4** | **30.0** |
| G2 | clip 30 | 40.3 ± 2.4 | +1.2 ± 1.9 | 25.6 | 30 | 30.0 |

- **Decision: both switches default ON in the play stages** (`fast_mode.MOTION_DEFAULTS`). F2 is clearly safer: no
  in-point tick over the 30 rad/s² clip (max was 216), and p99 sits under the vendor servo's ~22. Returns are neutral.
- `rally_play`'s module values stay off, so `rally_eval` and the scorecard are unchanged.
- `ROPLAY_RALLY_CMDTIME=0` / `ROPLAY_RALLY_ACC_CLIP=0` bring back the 12-18 behaviour.

- The remaining spikes are in **Rally.glide's route to ready** (SETTING: 50-190 rad/s²). They come from the corners
  of the piecewise-straight joint path and its first tick. `routine.py` was outside this task: see the open items.

## 4. Stage-ending aborts

- **Bug.** The play stages' `ENDS_STAGE` list held `table_clearance` and `net_clearance`, but the rally's clearance
  stops are named `too_close_to_table` and `too_close_to_net`. A clearance stop therefore never ended a stage and never
  counted in `no_faults`. Both names are listed now, so the default is stricter. Today a clearance stop happens in
  about 1 of 160 balls (12-18 sweep).
- **`ROPLAY_PP_SKIP_ABORTS=1`** (`StagePolicy`). It skips the point instead of ending the stage in two cases:
  - a clearance refusal on the way back to ready after a return (rally mode);
  - the stage's first in-swing clearance stop.

  A second clearance stop still ends the stage. `robot_refused` and `out_of_reach` always end it.
- **Why no safety check is weakened.** The check that fired has already stopped that motion. The next point starts
  through `Rally.route` to ready, which checks every leg. Skipped aborts are listed in `skipped_aborts` and still count
  in the faults line.

## 6. Real serves through the live path (`scripts/pp_replay_live.py`)

Setup:
- The six 12-15 recordings that have truth were fed through `sense_procs.TrackerProc` (a child process running the
  robot's StereoTracker) at their recorded read times, in real time, on the Mac's CPU path. Track time was p50
  18-24 ms, p90 24-34 ms. The Thor's GPU path measured ~20 / 23 ms (pp-detect4).
- The robot's spin predictor, plan gate and first plan then ran on what arrived and when.
- Truth is the pass-2 flight fits: 27 flights crossing the paddle plane x = -1.30.

| arrival / budget | detected | gate before crossing | ≥ 0.12 s left at plan-ready | lead at detection p10 / p50 | at gate | at plan-ready |
|---|---|---|---|---|---|---|
| Mac live, 0.09 | 27 | 25 | 18 / 25 | 0.23 / 0.39 s | 0.15 / 0.32 | 0.056 / 0.23 |
| Thor model (+20 ms), 0.09 | 27 | 25 | 18 / 25 | 0.25 / 0.40 | 0.16 / 0.34 | 0.065 / 0.25 |
| Thor model, 0.05 | 27 | 25 | 21 / 25 | 0.25 / 0.40 | 0.16 / 0.34 | 0.105 / 0.29 |

**Predicted vs true contact at the paddle plane**, by time left (Thor model):

| time left | p50 | p90 | predictions that miss the plane |
|---|---|---|---|
| 0-0.1 s | 7.2 cm | 33 cm | 11 / 70 |
| 0.1-0.2 s | 8.1 cm | 26 cm | 13 / 64 |
| 0.2-0.3 s | 13.7 cm | 27 cm | 13 / 56 |
| 0.3-0.5 s | 11.8 cm | 32 cm | 21 / 60 |

- Detection is not the bottleneck: every flight is seen within ~50 ms of its first truth frame.
- The time goes into the gate (2 sightings and a settled velocity, ~70 ms) plus the 90 ms budget. That leaves
  p10 60 ms: 7 of 25 flights have under 0.12 s, the planner's shortest stroke.
- **Strokes planned: 1 / 27.** The planner's reasons:

  | reason | flights |
  |---|---|
  | no contact point in reach | 10 |
  | no face lands it | 4-6 |
  | not enough run-up | 3-5 |
  | no bounce on our half | 4-5 |
  | no gate | 2 |

  The twin rally stands at its own spot. These 12-15 serves were not fed to a robot in its stance, and moving each
  flight across to the ready blade (`--center-y`) didn't change this. So this run is evidence on **timing and
  prediction error**, not on returns.
- The one planned stroke was 30 cm / 222 ms off the truth contact.

## 7. Self-mask at speed (`scripts/analysis/pp_watch_skew.py`)

- **Setup.** 8 logged twin returns strokes, played at 1.5 and 2.0 rad/s. Blade speed was p90 1.8 / 2.35 m/s. The
  arm's surface and the paddle's face were placed where the arm is, and the watch masked with joints read `skew`
  earlier or later.

| skew | 1.5 rad/s, false stops / frames | 2.0 rad/s, false stops / frames |
|---|---|---|
| ±10 ms | 0 / 276 | 0 / 206 |
| +20 ms | 4 / 276 | 12 / 206 |
| -30 ms | 16 / 276 | 21 / 206 |
| +30 ms | 21 / 276 | 23 / 206 |

- **The false stops are real at ≥ 20 ms skew**, almost all on the paddle (the arm's 3 cm pad holds). Each one is a
  clump 0.36-0.47 m from the shoulder, inside the 1.1 m person rule.
- With `ROPLAY_WATCH_MOTION_PAD=0.035` there are **0 in every cell**. The pad also masks the arm and paddle where they
  were or will be within ±35 ms at the speed from the last frame.
- **Cost.** A hand inside the paddle's own ±8 cm sweep is masked too, and the watch takes the numpy path. It stays off
  until the robot's real joint-to-frame skew is measured.

## Scorecard and checks

- **Scorecard** (`rally_scorecard_base.sh`, the P2 base): 3 seeds x 30, cap 1.5, gentle + DM. Base cff5004f against
  this branch (634c0f64): **identical results** (gentle 60.0 %, DM 48.9 %). Only the output paths and wall times
  differ (`results/.../scorecard/`). The twin scorecard never takes the new switches: rally_play's module values stay
  off.
- **Tests**:
  - `scripts/quick_test.sh` over the changed files passed (1486 s);
  - `tests/test_rally_morning_fake_thor.py` (robot branch, shadow, defaults on) passed;
  - new: `test_rally_safe_end.py` (10), `test_rally_acc_clip.py` (5), `test_rally_watch_motion_pad.py` (3).
- `lint: ok`, `import edges: ok`.

## Open items / check on the robot

- **Item 5: not done.** The fake-Thor `returns` stage with `--plan-procs 3` and real TrackerProc / WatchProc children
  needs injectable child sources: today `person_watch` and `Rig.stereo` hard-code `gdk_sensors` / `gdk_stereo`, and a
  spawned child can't see the test's stubs. The plan:
  - make those two module constants;
  - point them at `replay_sensors` / `timed_stereo` stubs;
  - chaos through `os.kill` on a child pid, a slow-LiDAR source (`slow_lidar_sensors` exists), frozen stamps and a
    late heartbeat.

  Found while reading: **WatchProc never restarts a dead child.** `healthy()` reports "watch process dead", the watch
  answers with a point at the shoulder forever, the point stops smoothly, and `wait_clear` then times out after 30 s
  and ends the stage. Failing closed is right, but "recover next point" needs a child restart (with a fresh
  empty-scene check) in `sense_procs`.
- **On the robot:**
  - read `plan_jobs.by_kind` p90 in R3 shadow, at 0.09 s;
  - measure the watch's joint-to-depth skew (the JointRecord gap) before turning the motion pad on;
  - check that `echo stop >` the pipe holds the arm;
  - kill the stage with SIGTERM once in shadow and watch it tuck.
- The glide to ready (`routine.Rally.glide`) commands 50-190 rad/s² spikes at its waypoint corners. Blending the
  corners, or running the route through the acceleration clip, is the next smoothness fix.
- The real-serve prediction error tail (p90 ~30 cm, and 20-35 % of predictions earlier than 0.3 s that never reach
  the plane) matters more than the 40 ms of budget.
