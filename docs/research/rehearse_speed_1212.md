# Rehearsal speed 12-12: less wasted work, the same verdicts

Mac only. Nothing contacted a robot or the Thor. Branch `rehearse-speed-1212`, from g2-runtime `a74eb8e` (the
scorecard and the pick fixes, 3478207, included). Earlier speed work this builds on, and does not redo:
`rehearsal_speed.md` (look memo, workers, reduced QP, near collision pairs, line reuse), `mujoco_warp_5090.md` (Warp is
slower than CPU below ~200 pairs; noslip dominates the step), `magic_numbers_audit_1208.json`.

## Summary

- **Every verdict is the same.** All 198 scorecard L2 rehearsals were run before and after, paired. The fingerprints
  are identical for every case. A fingerprint covers the verdict, the reason, hits, the grip, the drop spot, every try,
  the gate's clearances, the sim time, the grips tried, the grip geometry and the slip risk. `test_rehearsal_speed.py`
  passes unchanged: 24 tests, including the bit-for-bit golden looks with workers off and on. The scorecard
  (`--levels l2`) shows 0 flips against the code before and the same flips against `base_43becaa` as `pickfix2_d6e2c1d`
  (section 4).
- **Rehearsal wall time on the Mac: -9 % in total** (1913 → 1741 s over the 198 cases), -11 % on single-try
  rehearsals, -7 % on multi-try ones. Per case the median after / before ratio is 0.93 (p10 0.79, p90 0.97). Section 3
  has the medians and p90s per kind.
- **What changed (4 pieces, all exact):**
  1. The joint-space planner's pose check stops at the first arm part found too close, and its legs are checked
     middle first.
  2. The grasp search's random IK restarts are solved as one batch.
  3. `joint_reach_clear` stops its clearance scan at the first pair under the gap.
  4. The finger profile's cross-sections are computed for all heights at once.
- **Thor (estimate, not measured):** about -9 % of a pick's ~33 s rehearsal, i.e. **~3 s (range 2-4 s)**.

## 1. Where the time went (before)

cProfile of six representative L2 rehearsals (`L01_01` coke can, 1 try; `L03_sweep/look` coke can, 3 tries; `L05_01`
paper cup, 2 tries; `L07_02` clear bottle, 3 tries, refused; `L08_04` rubiks cube, 1 try; `L10_01` black sock,
refused). Each was run in a fresh process, as the scorecard runs them. The profiler adds about 2x. Shares overlap
(the IK sits inside the planners).

| part | s (profiled) | share |
|---|---|---|
| shortlist checks: pick and drop candidates (`GrabPlanner._verify`: arm IK, dry-run reach, lines, RRT) | 91.0 | 42 % |
| grasp search stage 1 (`GraspSearch.propose`: batched IK, drop reach, finger fit, exact checks) | 47.4 | 22 % |
| arm IK (`ArmIK.solve`, mink QP), everywhere | 68.3 | 32 % |
| physics and streaming (`timing.stream`: `mj_step` 10 %, the gate 4 %) | 32.6 | 15 % |
| joint-space RRT (`plan_joint_path`; 28-29 % on the cube and the sock) | 29.0 | 13 % |
| straight-line reaches (`line_reach`, `rehearse_poses`) | 28.2 | 13 % |
| clearance scans (`ArmIK.min_gap`, three quarters of it inside the RRT) | 20.4 | 9 % |
| first-call imports (a fresh process per case) | 13.1 | 6 % |
| finger fit (`fit_fingers`), of which the finger profile, once per process | 11.3 / 6.9 | 5 % / 3 % |
| a new twin per try (`SimRobot`, `SimSkills`, unseen space) | 8.0 | 4 % |

- **Grips tried.** Multi-try rehearsals are 57 of the 198 cases but 54 % of the time (1030 of 1913 s). Every try
  builds a fresh twin and plans from scratch without the failed family. Within a try, few calls repeat exactly: on
  two 3-try cases, 6-8 of 30-53 `verify_in_scene` calls (0.5-1 s), no `propose` call, and 4-5 IK solves.
- **The RRT.** It spent most of its time in its 60 random shortcuts, each a leg of poses 15 mrad apart walked from its
  start. A failing leg was walked up to the pose that hits, and every pose measured every arm pair and then the
  trunk, even after one pair was already too close.
- **The grasp search's restarts.** In the 3-try coke can, the 4 random restarts per batch took 4.2 s of the 11.5 s
  of stage-1 IK. That was 6399 numpy iterations over only ~55 rows on average, so per-iteration overhead dominated.
- **Not wasted, and left alone:**
  - the physics (inherently sequential; noslip dominates the step, `mujoco_warp_5090.md`);
  - the line IK, one point after another;
  - the gate per step.
- **Scene rebuilds** are 4 % (a fresh `SimRobot` per try, about 0.2 s real). **First-call imports** cost about 0.5 s
  real per cold process (toppra pulls in matplotlib). Both are small, and on the Thor's long-lived voice process the
  imports are paid once.

## 2. The changes

Every change gives the very answer the code gave before. A yes / no check gives the same yes / no, and a number gives
the same bits.

1. **`jointplan._clear`** (`free()` in `plan_joint_path`). This is `_gap(q) >= need` with less work. Each arm's
   `min_gap` gets `below=need`, which returns as soon as a pair measures under it. The pairs are measured in the same
   order, so the smallest gap is under `need` exactly when one of them is. The trunk is measured only when the arms
   are clear. Every pose check sets every arm's joints first, so nothing stale is left behind.
2. **`jointplan._edge_order`.** A leg's poses k/n are checked middle first, then the middles of the halves. They are
   the same poses as before, and `all()` of them is the same answer. A leg that hits something is found out after a
   few poses instead of after walking up to it. In `_shortcut`, the elbow rule (3 FK) now runs before the leg's
   clearance. Both are plain booleans on the same two poses, and the rng draws don't depend on them.
3. **`GraspSearch._solve` restarts.** The 4 random starts are drawn exactly as before (same rng, same order) and
   solved in one `ArmChain.ik` call over 4x the rows. The answers are then kept in the same sequential order with the
   same rule. Each row of `ArmChain.ik` is its own solve: its own live mask, stall check and step. On the 3-try
   coke can this is the same 355,315 row-iterations in 1620 numpy iterations instead of 6399.
4. **`joint_reach_clear`** uses `min_gap(below=REACH_GAP)`, the same yes / no.
5. **`fingers._section`** (the finger profile) handles every height at once. Each edge and height gets the same
   arithmetic, and the edges that don't reach a height count as inf there. It is 2x faster per call. It runs once
   per process and arm, so it matters for the scorecard's fresh processes and the Thor's first pick only.

Tried and left out:
- **Grips ordered so the likely winner runs first, and early exits on a score margin.** Either can change which grip
  is chosen, which is a verdict change.
- **Reusing a try's grasp-search results in the next try.** The batch's grouping and nearest-neighbour warm starts
  depend on which candidates are in it. Without the failed family, the remaining candidates can get different IK
  answers.
- **A memo of `verify_in_scene` across tries.** It saves at most ~1 s per multi-try case (measured above). The key
  would have to cover the whole IK state.
- **Reusing the compiled twin across tries.** About 0.2 s per try, and it would need a perfect `MjData` copy.
- **Pruning `min_gap` pairs dynamically by their sphere bound** for the value itself, not the yes / no. When a pair
  sits right at its sphere bound, the distance could change in the last bits.

## 3. Times before and after (the Mac)

Method:
- `scripts/rehearse_ab.py`, run under the sweep lock with 3 workers.
- Every L2 case of the scorecard's 60 capture looks (the eyes' scenes of the pick-fix sweep, which the current code
  reproduces) is rehearsed with an export of `a74eb8e` and with this branch's code.
- The two runs of a case are adjacent in the queue, with the order alternating. Each runs in a fresh process and is
  timed around `rehearse_grips`, exactly as `stage_sweep.py rehearse` times `rehearse_s`.
- The Mac was shared during the run (other agents' looks; load 3-8), but both sides saw the same conditions case by
  case.
- Per-case data: `results/scorecard/rspeed_ab_1212.csv`.

| kind | n | median before | p90 before | median after | p90 after | total before | total after | change |
|---|---|---|---|---|---|---|---|---|
| coke can | 40 | 10.8 | 23.7 | 9.9 | 22.2 | 532 | 485 | -9 % |
| rubiks cube | 38 | 4.0 | 11.8 | 3.6 | 8.6 | 224 | 194 | -14 % |
| paper cup | 32 | 10.8 | 19.9 | 9.5 | 18.0 | 351 | 323 | -8 % |
| clear bottle | 24 | 9.9 | 24.7 | 9.1 | 23.1 | 308 | 289 | -6 % |
| black sock | 18 | 7.6 | 18.4 | 5.1 | 15.4 | 159 | 138 | -13 % |
| yellow ball | 18 | 10.6 | 23.2 | 9.3 | 22.5 | 215 | 199 | -8 % |
| long screw | 10 | 2.4 | 3.1 | 1.9 | 2.5 | 25 | 19 | -23 % |
| flashlight lying | 6 | 1.9 | 2.1 | 1.8 | 2.0 | 11 | 11 | -4 % |
| flashlight standing | 6 | 6.8 | 7.0 | 6.4 | 6.5 | 41 | 39 | -6 % |
| white ball | 6 | 7.8 | 8.4 | 7.5 | 7.9 | 47 | 45 | -4 % |
| **all** | 198 | 7.8 | 19.9 | 7.4 | 18.3 | 1913 | 1741 | **-9 %** |

Seconds per rehearsal. p90 is `stage_sweep.report`'s, the 90th-percentile case.

| tries | n | median before | median after | total before | total after | change |
|---|---|---|---|---|---|---|
| 1 | 141 | 6.8 | 6.1 | 883 | 784 | -11 % |
| 2+ | 57 | 18.3 | 16.4 | 1030 | 957 | -7 % |

- **The RRT's share** fell from 13 % to 4 % of the profiled time. On the six profiled cases, `min_gap` fell from 9 % to
  4 %. The rehearsals that needed the RRT gained most: the black sock on L10 and the cube on L08, -28 to -37 %.
  The short refusals (the long screw, ~2.4 s) gained -23 to -30 %, mostly from the finger profile's faster build in
  a fresh process.
- **Slower cases:** 5 of 198 ran slower after, by 1-4 %, which is within load noise.
- **The grasp search's restarts:** 4.2 → 2.9 s on the 3-try coke can, under a heavier load.
- **The scorecard's own `rehearse_s` medians** are in section 4. Those runs were made at different times on the
  shared Mac (another agent's looks ran beside one of them), so the paired table above is the measure. As the
  scorecard doc says, times are reported, never flagged.

## 4. The scorecard

`scorecard.py run --levels l2` with an export of each code (`--code`, data linked in):

| run | code | state |
|---|---|---|
| `rspeed_before_a74eb8e` | g2-runtime a74eb8e (this branch's base) | `6e0c2e3e8ccc` |
| `rspeed_after` | this branch | `51d0519f198b` |

- **Before → after: 0 flips** at L2, every metric (rehearse, eyes_to_bin, grid). Only `rehearse_s` moved.
  `results/scorecard/diff_rspeed_before_a74eb8e_vs_rspeed_after.md`.
- **Against `base_43becaa`:** the flip list is line for line the one `pickfix2_d6e2c1d` has (the pick fixes' own
  flips). The only difference is the `agree` level, which these runs didn't include.
  `results/scorecard/diff_base_43becaa_vs_rspeed_after.md`.
- **a74eb8e itself against `pickfix2_d6e2c1d`:** 0 flips. The commits since the pick fixes didn't change L2.

The scorecard's `rehearse_s` (s; 3 workers on the shared Mac):

| kind | n | median before | p90 before | median after | p90 after |
|---|---|---|---|---|---|
| coke can | 40 | 15.7 | 27.1 | 10.1 | 21.3 |
| rubiks cube | 38 | 5.1 | 14.7 | 4.2 | 8.4 |
| paper cup | 32 | 12.2 | 25.9 | 10.1 | 17.5 |
| clear bottle | 24 | 11.4 | 31.4 | 8.1 | 23.4 |
| black sock | 18 | 8.6 | 23.9 | 5.7 | 18.3 |
| yellow ball | 18 | 12.1 | 34.5 | 9.6 | 19.3 |
| long screw | 10 | 3.3 | 3.9 | 1.8 | 1.9 |
| flashlight lying | 6 | 2.8 | 2.9 | 1.6 | 1.7 |
| flashlight standing | 6 | 8.7 | 10.1 | 6.4 | 6.8 |
| white ball | 6 | 10.1 | 11.8 | 7.6 | 8.4 |
| all | 198 | 9.4 | 24.0 | 7.4 | 18.9 |

These overstate the gain. The before run shared the Mac with this work's own tests and profiling, which is why its
rehearsals took 812 s against 594 s after (-27 %), and why the same code was also slower than `pickfix2_d6e2c1d`'s
run. The paired measurement in section 3 (-9 %) is the one to quote.

## 5. The Thor (estimate)

**Estimated, not measured.** The Thor's rehearsal is ~33 s a pick. The saving is in Python and numpy planning work
(IK batches, clearance scans, RRT legs), which the Thor's 3 cores do at about the Mac's ratio: the Mac's ~10 s become
~33 s there. The Thor also runs with 1 worker (the scorecard runs with none); a worker only overlaps a shortlist
candidate or the next try.

Expect the same share off: **~9 % of a pick, ~3 s (2-4 s)**. It would be:
- nearer 11 % for a clean single-try pick, the demo's usual one;
- up to ~20 % when the empty hand's way home needs the RRT.

It will be smaller if the Thor's time is more in the physics than the Mac's, because that part didn't change.

The demo-speed gap is still mostly the rehearsal's inherently sequential parts: the physics and the line IK. Two
measured next steps:
- the shortlist checks (42 % of the profiled time: mink IK per candidate waypoint, five tries and restarts when a
  waypoint fails);
- fewer tries: 57 of 198 cases needed a second grip and took 54 % of the time.

Both change what is computed, so they need a verdict-level review, not this bit-for-bit bar.

## Files

- Code:
  - `roplay/motion/jointplan.py` (`_clear`, `_edge_order`, the shortcut's check order);
  - `roplay/motion/ik.py` (`min_gap(below=)`);
  - `roplay/motion/grasp_search.py` (batched restarts);
  - `roplay/motion/grab.py` (`joint_reach_clear`);
  - `roplay/motion/fingers.py` (`_section`).
- Tests: `tests/test_rehearse_speed_1212.py`:
  - the pose check against `_gap` at needs around each pose's own gap;
  - `min_gap(below=)`;
  - planned paths, pose for pose, against the plain check and order, on moves that need the RRT;
  - batched restarts bit for bit against the sequential loop, one torso or several;
  - `_section` against the loop on the real fingers and random hulls;
  - edge order is a permutation.
- Tool: `scripts/rehearse_ab.py` (the paired A/B).
- Data:
  - `results/scorecard/rspeed_ab_1212.csv`;
  - `results/scorecard/rspeed_before_a74eb8e.json`, `rspeed_after.json` and their diffs.
- Checks run:
  - `tests/test_rehearsal_speed.py`: 24 passed, unchanged.
  - The new tests: 6 passed.
  - `test_curobo_legs`, `test_fingers`, `test_grab_wrist_rule`, `test_grasp_search`, `test_pick_recovery`,
    `test_rehearsed_grip`: passed.
  - `test_stance`: 2 failures that fail the same way on a74eb8e itself (`test_two_looks_of_the_left_cube_rank_the_same_grips`,
    `test_real_grip_outcomes_rank_the_family_that_held_first`), not from this change.
  - Six real rehearsals with every `GraspSearch._solve` call made by both the old and the new code: 82 calls
    (7,007 rows), 0 differences.
