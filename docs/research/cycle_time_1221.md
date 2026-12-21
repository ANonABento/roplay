# Demo-1 cycle time, 12-21 (twin only)

Branch `cycle-time-1221` (from g2-runtime `54455a79`). Nothing touched the robot or the Thor, and no profile
default, limit, gate, margin or contact rule changed. Prior work this builds on, not redone here:
`demo1_cap_sweep.md`, `rehearsal_speed.md`, `rehearse_speed_1212.md` / `_1215.md`, `speed_one_path_1212.md`,
`preplanning_1210.md`, `two_cap_speed.md`, `arm_lookahead.md`.

## How it was measured

- **Harness:** `roplay/orchestrator/three_twin.py` with the 12-06 sim-clock fix kept. New: `phase_budget` (in each run's
  JSON under `budget`). For each item it gives:
  - the servo-tick seconds of each phase, from SimSkills' activity records, split by what bound the lead joint:
    - **cap**: within 6 % of a class's planned top speed;
    - **accel**: |a| >= 0.25 x the lowest class acceleration;
    - **slow**: moving below every cap without ramping (the TCP / hand-line and link caps);
    - **still**: a hold inside a stream;
  - RealG2's no-stream waits per phase;
  - the look / rehearse / check spans, and the rest of the robot's time ("gap").
- **Twin-only speed overrides:** `--twin-accel` and `--twin-link` (as `--twin-cap`: in-process profile copies only;
  `tests/test_twin_cap.py`).
- **Driver:** `scripts/analysis/cycle_time_bench.py`, run under the sweep lock with 3 workers.
  - Scenes: the kept 12-06 set (demo_table 0-4, cube_right 0-4). One voice request for three items, fetches 1, no
    read-back, ideal decider.
- **Clocks:** look / rehearse / check / gap are wall time on this Mac with 3 bench processes running at once. They
  are slower than an idle Mac and faster than the Thor: the Thor's warm look takes 8-24 s and a single-try
  rehearsal 11-16 s (12-15 receipts). Motion and waits are robot time, tick for tick.
- **Results:** `results/cycle_1221/{base,whatif,ahead,base_lx8}`. Medians are per item that went in the bin.

## Phase 1: the time budget per item today

Operator mode (`ROPLAY_OPERATOR_ONLY=1`, what the voice session runs: transit 1.5 rad/s / 2.0 rad/s², approach 0.4 / 1.0,
contact 0.2 / 1.0, link points <= 1.5 m/s) against NEAR (0.3 rad/s, 0.5 rad/s², 0.25 m/s). 10 scenes, 28/30 items
in the bin and 8/10 three-in-a-row in both modes.

| per item (s) | operator | NEAR | what binds it |
|---|---|---|---|
| **fetch -> item in bin, median** | **32.0** | **49.4** | |
| fetch -> first motion (item 1 / 2 / 3) | 13.0 / 10.4 / 13.0 | 14.9 / 12.7 / 16.7 | compute |
| look (TwinEyes; Thor 8-24) | 2.6 | 2.8 | compute |
| rehearse pick + drop (Mac; Thor 11-16) | 8.0 | 10.8 | compute |
| gap: the real arm's own plan of the one rehearsed grip + drop, hand-offs | 2.5 | 2.4 | compute |
| motion (servo ticks) | 15.9 | 29.9 | see the split |
| - reach | 3.7 | 7.9 | accel (transit 2.0) |
| - pre-grasp line | 0.6 | 1.1 | approach cap |
| - into the grasp | 0.9 | 1.2 | approach cap |
| - lift | 1.9 | 2.3 | approach cap / accel |
| - carry | 2.8 | 5.3 | cap + accel |
| - lower into the bin | 1.6 | 1.6 | approach cap (0.38 rad/s) |
| - rise | 1.0 | 1.3 | accel |
| - retreat (to the ready / start pose) | 3.5 | 8.5 | accel |
| motion by bound (mean): cap / accel / slow (TCP, link) / still | 5.3 / 8.9 / 0.3 / 1.5 | 15.6 / 10.5 / 1.7 / 1.7 | |
| fixed waits | 4.0 | 4.0 | |
| - gripper close (stepwise stall walk: 1 mm / 40 ms ramp, then 2 mm steps with >= 0.3 s settles, squeeze) | 2.5 | 2.5 | contact rule |
| - settle before close (0.25) + hold after close | 0.4 | 0.4 | contact rule |
| - release: fingers open, 0.6 s | 0.6 | 0.6 | fixed |
| - after the retreat, 0.5 s | 0.5 | 0.5 | fixed |
| drop check (render here; Thor capture) | 0.2 | 0.2 | compute |
| **3-item run, words -> last in bin, median** | **107 s** | **153 s** | |

**Top 5 time sinks (operator mode, per item):**
1. **Rehearsal: 8.0 s on the Mac, 11-16 s on the Thor.** Every item, on the critical path. Items 2 and 3 pay it in
   full after the previous drop, because "a fresh look for each one, nothing reused".
2. **Accel-bound motion: 8.9 s.** Reach, retreat, rise and the carry's ramps all run at the transit class's 2.0 rad/s²
   (approach 1.0).
3. **Look: 2.6 s here, 8-24 s on the Thor.** On the robot this is the largest single item. It is also on the critical
   path for every item.
4. **Cap-bound motion: 5.3 s.** Mostly the approach class at 0.4 rad/s: the lower into the bin, the lift, the lines
   in.
5. **Gripper close: 2.5 s** (fixed waits 4.0 s in all), and **the real arm's own plan of the rehearsed grip and drop:
   2.5 s** of compute.

On the Thor the order changes: look (8-24) > rehearsal (11-16) > motion 16 > waits 4. **About 60 % of a robot item
is compute, and nearly all of it is serial with the motion.**

## Twin-only what-if: joint cap x acceleration x NEAR link limit

NEAR timing with a twin-only cap and acceleration. Every class is capped at that speed and runs at least that
acceleration (approach and contact keep their 0.4 / 0.2 rad/s). demo_table 0-4: 15 items and 5 runs per cell.
Robot settings unchanged; this is input for the user's decision.

| cap rad/s | accel rad/s² | link 0.25 m/s | in bin | 3-in-a-row | motion / item (s) | of which accel / cap / slow | item, fetch -> in bin (s) | 3-item run, median (s) |
|---|---|---|---|---|---|---|---|---|
| 0.3 | 0.5 | on (= NEAR today) | 13/15 | 3 | 30.1 | 11.0 / 15.6 / 1.8 | 53.6 | 158 |
| 0.3 | 0.5 | off | 13/15 | 3 | 30.1 | 11.0 / 15.6 / 1.8 | 52.2 | 156 |
| 0.3 | 2 | on | 13/15 | 3 | 24.1 | 2.7 / 18.7 / 1.5 | 45.1 | 133 |
| 0.3 | 2 | off | 13/15 | 3 | 24.1 | 2.7 / 18.7 / 1.5 | 45.2 | 136 |
| 0.3 | 5 | on / off | 13/15 | 3 | 23.7 | 0.2 / 18.8 / 3.6 | 44.8 | 134 |
| 0.75 | 0.5 | on | 14/15 | 4 | 26.3 | 15.6 / 3.7 / 5.3 | 49.1 | 141 |
| 0.75 | 0.5 | off | 13/15 | 3 | 26.0 | 15.4 / 4.0 / 5.0 | 48.4 | 145 |
| 0.75 | 2 | on | 14/15 | 4 | 19.2 | 4.4 / 5.7 / 7.8 | 40.5 | 116 |
| 0.75 | 2 | off | 13/15 | 3 | 19.1 | 4.4 / 6.2 / 7.2 | 40.0 | 116 |
| 0.75 | 5 | on | 14/15 | 4 | 19.0 | 1.6 / 6.2 / 10.0 | 41.6 | 119 |
| 0.75 | 5 | off | 13/15 | 3 | 18.0 | 1.6 / 6.7 / 8.6 | 40.4 | 119 |
| 1.0 | 0.5 | on | 14/15 | 4 | 28.3 | 15.4 / 3.0 / 8.2 | 51.9 | 151 |
| 1.0 | 0.5 | off | 14/15 | 4 | 28.1 | 15.4 / 3.1 / 8.0 | 51.2 | 149 |
| 1.0 | 2 | on | 14/15 | 4 | 21.3 | 4.8 / 3.7 / 11.4 | 44.7 | 127 |
| 1.0 | 2 | off | 13/15 | 3 | 20.8 | 4.6 / 4.9 / 9.9 | 44.6 | 130 |
| 1.0 | 5 | on | 15/15 | 5 | 21.2 | 1.7 / 4.5 / 13.8 | 48.6 | 131 |
| 1.0 | 5 | off | 13/15 | 3 | 19.7 | 1.8 / 5.0 / 11.7 | 43.3 | 126 |
| *operator today (transit 1.5 / 2.0, approach 0.4 / 1.0, 1.5 m/s)* | | | 28/30 (10 scenes) | 8/10 | **15.9** | 8.9 / 5.3 / 0.3 | 32.0 (median) | 107 |

What it says:
- **Acceleration is the lever, not the cap.** At every cap, going from 0.5 to 2 rad/s² saves 6-7 s of motion per item
  (18-21 s per 3-item run). Going from 2 to 5 saves at most 1 s. At 0.5, raising the cap from 0.3 to 1.0 saves only
  2 s, as on 12-06.
- **The 0.25 m/s link limit costs at most about 1.5 s per item** at 0.75-1.0 and nothing at 0.3: within noise on
  15 items.
- **Above 0.75 the "slow" share grows (5 -> 14 s).** This is a harness effect, not a robot one: callers' TCP caps on
  the hand lines are written for NEAR and scale by class speed / NEAR cap. The what-if raises the NEAR cap itself, so
  the approach class (0.4) / 1.0 makes the hand lines 2.5x *slower*. In operator mode the same ratio is 0.4 / 0.3, so
  the hand lines run 1.33x faster. That is why operator mode (15.9 s) beats every NEAR cell. Read the 1.0 rows as an
  upper bound on motion.
- Success doesn't move with speed: 13-15/15 in every cell, and the failures are the same scenes' reach / planning
  refusals as on 12-06. 0 safety refusals in all 90 runs (RealG2 receipts).
- Measured robot braking was 12-40 rad/s² and the vendor's own gestures run about 22 rad/s². 2 rad/s² is already
  inside what the arm does every day.

## Phase 2: cuts

**Implemented and kept:** the measurement only. That is the phase budget, the twin-only accel / link what-ifs and
the bench driver (`a74a091e`). No runtime behaviour changed.

**Tried and dropped: plan the next item while its own fresh look runs** (`e5a83828`, reverted in `1bccd4a9`).
- **What it did:** after a drop, the twin rehearsed the pick of each remaining thing on the *last* adopted look in
  the background, from the arm at rest with the bin as it is now, while the fresh look ran. The look step handed over
  the rehearsal for the thing the fresh look chose (matched by position, renamed to the fresh look's ids). The pick
  held it to the existing ready-plan rule (`ready_plans.mismatch`). The look itself, freshlook, the gate and the tube
  were all unchanged.
- **Result:** **0 of 18 later picks could use it**, in both operator mode and with 8 s stand-in Thor looks.
  `results/cycle_1221/ahead` vs `base`: 28/30 and 8/10 both ways. Fetch -> in bin got 2 s worse in operator mode
  because the hidden rehearsals compete for the Mac's cores, and was unchanged with slow looks.
- **Why it was never usable:** consecutive looks don't reproduce an item's signature exactly.
  - Probe, the same twin table, one item removed between two looks: positions repeat to 0.06 mm.
  - But the thing the new phrase names gets **catalogue physics** (mass 0.10 -> 0.20 kg, friction 0.6 -> 0.4) where
    the earlier look had defaults.
  - An untouched neighbour's mass moves by 0.1 g (0.0766 vs 0.0767 kg, volume-derived).
  - `scene_diff` compares signatures exactly, so every such plan is "named / weighed differently now" or "gone /
    something new near the path".
  - The eyes also renumber the things in every look.
- **What it would take** (a validity-rule change, so the user decides; see below):
  1. name every candidate with the person's word, as the eyes would, before rehearsing it ahead;
  2. a tolerance on derived mass (for example 1 % or 1 g) instead of exact equality;
  3. position-based identity across looks.
- **Expected gain once allowed:** min(look, rehearse) per item 2 and 3. That is about 2-3 s on the Mac and **8-15 s
  per item on the Thor (16-30 s per 3-item run)**, with nothing moving earlier and every check still on the fresh
  look.

**Scorecard:** branch head `1bccd4a` against a fresh baseline of g2-runtime `54455a7` (quick, l2 + agree, operator):
`results/scorecard/diff_cyc_base_54455a7_op_vs_cyc_head_1bccd4a_op.md`. The runtime code is identical to
g2-runtime; only the bench harness differs.

## Proposals that need the user's decision (not implemented)

| # | change | kind | seconds saved (twin) | evidence / risk |
|---|---|---|---|---|
| P1 | **NEAR acceleration 0.5 -> 2 rad/s²** (`speed_classes.near_accel_rad_s2`); operator transit stays 2.0 | speed / accel limit | **-6 s motion per item at NEAR (30.1 -> 24.1), about -20 s per 3-item run** | 0.5 has no measurement behind it (`speed_one_path_1212.md` #6); robot braking 12-40, vendor gestures ~22 rad/s². Stop-distance model unchanged (that's velocity) |
| P2 | operator approach class 1.0 -> 2.0 rad/s² | accel | ~1-2 s per item (the lower, lift and lines ramp in 1.0) | estimate from the split; bench it before deciding |
| P3 | **next-item rehearsal during the look** (above), with derived-mass tolerance + catalogue naming of candidates + identity by position | validity rule (ready plans) | 2-3 s per later item (Mac); **8-15 s per later item on the Thor** | the fresh look and every check still run; a plan whose scene differs beyond 4 mm is still refused |
| P4 | **gripper close: one squeeze to the planned stall + squeeze (or vendor full close on rigid items)**, the stall read after | contact rule | up to -2 s per item (2.5 -> ~0.5) | robot 12-14: full close holds rigid items, crushes a half-empty can; needs the effort-target squeeze measured on the robot |
| P5 | after-retreat wait 0.5 -> 0.2 s (`skills.py` after `_rise_and_retreat`); release wait 0.6 s -> the measured finger open time | fixed waits | 0.3-0.6 s per item | no measured basis for 0.5 (dates from stage 2e); arm lag 78 ms. Needs a robot capture to confirm items have settled for the drop check |
| P6 | start the next look as the arm leaves the camera's view (during the retreat) | freshness rule | up to the retreat (3.5 s) per later item | freshlook today requires a capture after the last motion; would need "after the arm left the view" |

Biggest gain for least risk: **P1 at NEAR and P3 on the Thor.**

## Compute note

The 150 bench runs here (base 20, grid 90, cut 40) took about 2.5 h of Mac time at 3 workers, sharing the Mac with
other agents. One three-item run is ~2-2.5 min under that load. On the Spark's 8-core share (aarch64) it would be about
2.5x faster (≈1 h), and on the 5090 desktop about the same or a little faster on CPU; MuJoCo here is CPU-bound and gets
nothing from the GPU. The bench is embarrassingly parallel: one process per (config, scene).

## Reproduce

```
P=/Users/bentomac/roplay/.venv/bin/python
$P scripts/analysis/cycle_time_bench.py --configs op near --out results/cycle_1221/base
$P scripts/analysis/cycle_time_bench.py --configs --grid --tables demo_table --out results/cycle_1221/whatif
$P scripts/analysis/cycle_time_bench.py --summarize results/cycle_1221/base
```

## Cuts, 12-21 (branch `cycle-cuts-1221`, twin only)

The user said go on P1, P3, P5 and P6 (twin first) and asked for P2 to be benched only. Every cut is behind its own
flag. **Every flag is OFF by default.** Other sessions deploy g2-runtime without asking, so nothing changes on the
robot until a flag is set. With all flags off, a twin run (op, demo_table 0) matched g2-runtime `2988742` exactly:
items in the bin, final item positions, receipts, what was said, rehearsals, and motion per item. Only wall-clock
servo-gap stats differed (Mac load).

### Flags (all default off)

| flag | cut | what it does when set |
|---|---|---|
| `ROPLAY_NEAR_ACCEL=2.0` | P1 | `speed_classes.near_accel_rad_s2` 0.5 -> 2.0 (`profile.accel_overrides`). NEAR still runs each class at min(its own accel, this): transit 2.0, approach 1.0, contact 1.0. Bounded to (0, transit accel = 2.0]; a bad value stops the profile load. Speeds, caps, the 0.25 m/s link limit and the stop model are untouched. **Not on the robot before the in-air check below.** |
| `ROPLAY_APPROACH_ACCEL=2.0` | P2 (bench only) | approach class accel 1.0 -> 2.0. Nothing decided. |
| `ROPLAY_NEXT_AHEAD=1` | P3 | The next item of an order is rehearsed on the last adopted look while its own fresh look runs (`TableLive._next_ahead_start`, the reverted e5a83828 idea). The item is found by naming the words on the last look's own frame (`eyes.find_kept`; eyes without it fall back to the look's kinds), and it gets the physics the eyes give a named item (`physics.named_as`). The pick uses the plan only through `ready_plans.mismatch`, which gets bookkeeping tolerances: derived mass within min(1 %, 1 g), friction within 1 %; identity by position within `MOVED_TOL_M` (4 mm) instead of the eyes' renumbered id; the table's `tilt_fit` report is skipped (pitch and roll are still compared). Every real check stays: the fresh look still runs; the scene near the path within 4 mm; joints within START_TOL; the same settings, code and grip memory; kind, source tier, memory id and position spread exact. |
| `ROPLAY_FAST_WAITS=1` | P5 | After-retreat wait 0.5 -> 0.2 s. Release wait 0.6 -> 0.4 s, which is the **measured finger open time**. The robot's 12-02 opens (`data/robot/thor_logs/calib/bench_20261202_*_open_x.json`) settled in 0.24-0.28 s for +27 mm and 0.37 s for +35 mm. A release opens the held width + 30 mm, so the slowest measured open, rounded up, gives 0.4 s. |
| `ROPLAY_EARLY_LOOK=1` | P6 | `early_look.ViewWatch` runs on each servo tick of the drop's rise and retreat. It does FK of the commanded pose and tests every geom bounding sphere of the moving arm against the head camera's frustum, using the last look's own `views` (T, intrinsics). It waits 2 x tracking lag of consecutive out-of-view ticks, then opens a "view clear" window in the motion gate and starts the next item's look as a prelook. `motion_gate.moved_since` (used by freshlook and RealG2.check_scene) accepts a frame taken after the last motion record only when that window covers it. The window is dropped by a tick back in view, any gripper / one-shot command, or any motion after it closed. |

Bench configs (`scripts/analysis/cycle_time_bench.py`): `<op|near>_<p1|p2|p3|p5|p6|all>`, where `all` = P1+P3+P5+P6.
Paired diffs: `scripts/analysis/cycle_cuts_pairs.py`.

### Result: the 10 kept scenes (demo_table 0-4, cube_right 0-4), operator and NEAR

The 120 runs ran on the Spark (8 cores of the roplay-cb share, CPU rendering via llvmpipe, about 25 min). The data is
in `results/cycle_1221_cuts/` (summary + per-run JSON). The Spark's absolute seconds are not the Mac's (its looks and
rehearsals are faster), so compare rows within this table only. Δ = paired median against the base config on the same
scene.

| config | in bin | 3 in a row | s / item (mean) | Δ s / item | Δ s / later item | 3-item run (median) | Δ s / run | safety refusals | false "in the bin" |
|---|---|---|---|---|---|---|---|---|---|
| **op** (base) | 29/30 | 9/10 | 37.9 | | | 107.0 | | 0 | 0 |
| op + P2 | 29/30 | 9 | 35.8 | -1.7 | -1.8 | 99.9 | -6.2 | 0 | 0 |
| op + P3 | 28/30 | 8 | 38.3 | -2.4 | -2.4 | 102.2 | -6.0 | 0 | 0 |
| op + P5 | 29/30 | 9 | 37.5 | -0.6 | -0.6 | 102.8 | -1.8 | 0 | 0 |
| op + P6 | 29/30 | 9 | 37.3 | -0.2 (noise: never fired) | -0.5 | 103.9 | -1.7 | 0 | 0 |
| **op all (P1+P3+P5+P6)** | 29/30 | 9 | 37.9 | **-2.6** | **-2.6** | 100.7 | **-3.4** | 0 | 0 |
| **near** (base) | 29/30 | 9/10 | 47.9 | | | 139.7 | | 0 | 0 |
| near + P1 | 29/30 | 9 | 42.8 | **-4.9** | -5.4 | 124.9 | **-14.4** | 0 | 0 |
| near + P1 + P2 | 29/30 | 9 | 42.0 | -5.2 | -6.1 | 123.0 | -17.6 | 0 | 0 |
| near + P3 | 29/30 | 9 | 48.2 | -1.2 | -0.2 | 136.2 | -3.5 | 0 | 0 |
| near + P5 | 29/30 | 9 | 48.8 | -0.4 | -0.4 | 140.7 | -0.9 | 0 | 0 |
| **near all** | 29/30 | 9 | 42.1 | **-6.1** | **-5.9** | 118.3 | **-19.5** | 0 | 0 |

**Per cut:**

- **P1 (NEAR accel 2.0):** motion per item went from 28.8 to 24.1 s (reach 7.6 -> 6.7, retreat 8.2 -> 6.5, carry
  5.3 -> 4.6). That is about -5 s per item and -14 s per 3-item run at NEAR, and nothing changes in operator mode. The
  12-21 what-if raised approach and contact to 2 as well and got -6 s. P1 alone leaves them at 1.0.
- **P2 (approach accel 2.0), benched only, nothing decided:**
  - operator: motion per item 15.8 -> 14.6 s (lift 1.9 -> 1.6, lower 1.55 -> 1.41), about -1.7 s per item and -6 s per
    run;
  - on top of P1 at NEAR: another -0.3 to -0.7 s per item.
  - Success was unchanged.
- **P3 (next item rehearsed ahead):**
  - It started for 19 of the 20 later picks in each mode. It was handed to the pick 16-17 times and **used by the pick
    14 (op) / 16 (near) times out of 20 later picks**. On 12-21, 0 of 18 could use it.
  - Remaining refusals are real scene differences on the fresh look: "thing near the path is gone", "something new near
    the path", "a new obstacle near the path" (the item just dropped, seen sticking out of the bin).
  - Saved here: -2.4 s per later item in operator mode, and only -0.2 s at NEAR. The pick waits for the ahead rehearsal
    to finish, and the gap grows ~3 s. On the Spark the look is only ~4 s and the rehearsal ~9 s, so the saving is at
    most the look time.
  - On the Thor the look takes 8-24 s, so the expected saving is min(look, rehearse) ≈ 8-15 s per later item. The
    Thor's 3 cores then run the look and the rehearsal at once: measure there before counting on it.
  - op+P3's one extra miss (demo_table 2, sock roll: "grasp point 132 mm off") came from a pick that **did not** use an
    ahead plan. It is the same scene's known flake (the Mac base had demo_table 2 at 2/3 on 12-21), not P3.
- **P5 (waits):** waits per item 3.99 -> 3.49 s (-0.5 s: 0.3 after the retreat + 0.2 at the release). That is -0.4 to
  -0.6 s per item, with no landing or check change in 60 runs.
- **P6 (early look): it never fired, 0 s.** In 39 watched drops (op_p6, op_all, near_all) there were 0 out-of-view
  ticks during the rise and retreat. The reason is general, not a tuning issue:
  - the bin has to be in the head camera's view (the eyes must see it and the drop check looks into it);
  - the session's start / ready pose has the hand over the table front, also in view (test
    `test_start_pose_arm_is_in_the_head_view`);
  - so the arm is in view for the whole rise and retreat.
  - The code is kept (default off) for a layout where it can fire: a bin off to the side seen by a turned head, or a
    rest pose out of view. It would need a rest pose outside the view to pay off here. That is a motion/pose decision for
    the user, not taken.
- **All together:** -2.6 s per item and -3.4 s per run in operator mode (P3 + P5); -6 s per item and **-19.5 s per run
  at NEAR**. Success is the same everywhere: 29/30, 9/10 three in a row, 0 safety refusals, 0 false "in the bin".

### Scorecard

Quick scorecard, l2 + agree, operator. Base: a fresh run of g2-runtime `2988742`. Head: `04d3f98` with **every flag
on** (`ROPLAY_NEAR_ACCEL=2.0 ROPLAY_NEXT_AHEAD=1 ROPLAY_FAST_WAITS=1 ROPLAY_EARLY_LOOK=1`, `--fresh`). The diff is in
`results/scorecard/diff_cuts_base_2988742_op_vs_head_04d3f98_op_flagson.md`.
**Worse beyond noise: none. Better: none. The merge rule passes.** l1 (the eyes) was not run, because no flag touches
the eyes.

### P1 in-air check on the robot (the user on the e-stop; nothing here was run)

Ramp rules as in runbook section M: console driving (dead-man), the hardware E-stop in hand, console STOP in reach,
nobody but the operator in the arm's reach, the table clear of people. Put this branch's `roplay/` on the Thor's
checkout first (no deploy of g2-runtime defaults: the flag stays unset everywhere else).

1. **A (today):** a fresh eyes look of the demo table with one item. Then
   `python3 -m roplay.runtime.g2.pick_place <fresh scene.yaml> <item> --real --stop-at pregrasp` with
   `ROPLAY_NEAR_ACCEL` unset and NEAR (no `ROPLAY_OPERATOR_ONLY`). The arm reaches to the pre-grasp in the air, the
   fingers never close, it holds, then goes home the rehearsed way.
2. **B (P1):** a new fresh look, then the same command with `ROPLAY_NEAR_ACCEL=2.0` set for that one process.
3. Repeat A/B once more, with the item on the other side of the reach.
4. **Read from each run's log** (`thor_logs/a1/<stamp>_<item>.json` + `.traj.json`, the RealG2 receipt):
   - `tube_max_mrad` and the tracking max against the plan;
   - contact-watch `would_stop_ticks` and any vendor contact trip;
   - `stops` / violations;
   - the reach and home durations (B should be about 1-1.5 s shorter each way).
5. **Pass:**
   - B's tube and tracking max within the same rules as A (tube limit unchanged), and no larger than A by more than
     ~10 mrad;
   - 0 would-stop ticks, 0 trips, 0 refusals;
   - the operator sees no jerk at the starts and stops (natural, no stop-and-go).
   - **Fail / stop:** any trip, a tube refusal, or a visible jolt. Leave the flag unset and report.
6. Only after a pass: the user decides whether the voice session sets `ROPLAY_NEAR_ACCEL=2.0` (console Setup or the
   service env). Then a full demo-1 run at NEAR with the flag on, the user on the e-stop.

### Compute

- The bench: the Spark (`~/roplay-cb/cyc`, venv with mujoco 4.0.1, CPU llvmpipe rendering, 8 workers, ~25 min for 120
  runs).
- The flags-off A/B and the scorecard: this Mac (sweep lock, 3 workers).
