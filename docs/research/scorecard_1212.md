# The demo-1 scorecard (12-12): baseline 43becaa and the pick fixes scored against it

Mac only. Nothing contacted a robot or the Thor. Plan: `docs/benchmark_plan.md`.

    P=.venv/bin/python     # a worktree without one: the main checkout's
    $P scripts/scorecard.py run --name <label> [--code DIR --commit SHA] [--levels l1,l2,agree] [--quick] [--fresh]
    $P scripts/scorecard.py diff base_43becaa <label> [--out file.md]
    $P scripts/scorecard.py show <label>

`run` writes `results/scorecard/<label>.json` (about 200 kB). It holds every case's result. For each level, metric
and item kind it also holds the counts with 95 % Wilson intervals, the medians, and the most common reasons for a
failure.
- **Lock and processes.** It holds the Mac sweep lock (`~/roplay_data/factory/sweep.lock`) for the whole run. If
  someone else holds the lock, it waits. It runs at most 3 processes: first the eyes (one process, SAM 3 on the GPU)
  beside 2 twin workers, then the rehearsals with 3 workers.
- **Another branch.** `--code` scores another checkout, for example an export of a branch (`git archive`) with `data`
  and `third_party` linked in. The pick-fix branch was scored this way, so its worktree was never touched.
- **Cache.** Results are cached by code state. The state is a content hash of the code under test: `roplay/`,
  `configs/`, the pipeline scripts, and (as in `regress.py`) the generated robot model and reach maps. It is not a git
  hash, because an export has no git. The stage sweep's folders are per state (`out/scorecard/sweeps/<state>`), and
  the twin cases are in `out/scorecard/cache.jsonl`. An unchanged state re-scores in seconds. `--fresh` runs
  everything again.
- **Run times (the shared Mac, 3 processes):**
  - full run: 23 min (baseline; 10 looks were already cached from a quick run) and 29 min (pick fixes, nothing
    cached);
  - `--quick` (20 looks, 6 grid spots per item, agreement `as_run`): 8.4 min from nothing (`--fresh`), seconds when
    cached. Its cases are a subset of the full run's, and the diff counts only shared cases, so quick vs full
    compares like with like.
- **Code:** `scripts/scorecard.py` (the levels, grading, diff); `scripts/scorecard_jobs.py` (one twin case on the
  code under test); `tests/test_scorecard.py` (10 tests: grading, the 12-05 rows, agreement labels, diff flags,
  tolerances and shared cases, code state, cache, lock, the quick subset, the outcome labels). The inputs are in
  `data/bench/scorecard_1212/` (grid scenes, tucked joints, the real outcomes).

## What each level measures

| level | data | ground truth | metrics, per item kind |
|---|---|---|---|
| **L1 eyes** | `capture_1211`: the 60 straight-ahead looks (10 layouts x 5 frames + the sweep look), with side shots as in the live look. Eyes = `stage_sweep.py eyes`, SAM 3, no VLM | `answers.yaml`: item pixels, 168 phrases x frames, taped positions, sizes by kind | `offered` (masked and offered as an item); `named` (its phrases; also `(absent)`); `shape`; `fit` (shape, and size within 5 mm); `size_mm`, `centre_mm` (centre vs the tape, before any offset); `table`, `bin_seen`, `look_s` |
| | `items_1130` (30 frames, held out) | its `answers.yaml` | `offered_1130`, `named_1130` (also `(ask)`, `(geometry)`, `(absent)`) |
| | the 12-05 labelled looks (43), replayed from their saved masks (`eyes_score.py`) | `labels_1205.yaml`, grasp-proven centres | `found_1205`, `target_1205`, `bin_1205`, `centre_mm_1205`, `cube_size_mm_1205` |
| **L2 plan + twin** | each capture look's twin scene, a pick + drop for every key item (`stage_sweep.py rehearse`: the look's own joints, both arms, 3 tries, unseen-space check on) | the twin | `rehearse` (items the eyes offered); `eyes_to_bin` (every key item; not offered = fail); `rehearse_s` |
| | the 24-spot mat grid: the 12-11 can and cube looks, the item moved to each spot, 1 try from the tucked start, unseen-space check off (the 12-12 harness) | the twin | `grid` |
| **agree** | the 14 real tries whose outcome at the lift is known, replayed in the twin from the robot's own look, joints and grip (`roplay.sim.calib.replay.replay_one`) | `real_outcomes.yaml` | `as_run`: the twin's verdict with the robot's own close; `current`: the code's own pick on the same inputs |

**The diff** compares two runs per level, metric and kind:
- **Counts:** A and B with intervals, and the cases that flipped each way, paired by case id.
- **Noise test:** exact McNemar on the flips. WORSE or BETTER means the flips go one way at p < 0.05.
- **Measurements:** paired the same way. A case counts as worse when it moved by more than the metric's tolerance
  (size 2 mm, centre 5 mm), tested with a sign test.
- **Times:** reported, never flagged, because the Mac is shared.
- **Layout:** unchanged rows are collapsed. The flipped case ids are listed at the end.
- **Merge rule:** no kind WORSE at any level, or the user accepts the trade.

### How the real outcomes were labelled (agree)

`data/robot/thor_logs/a1` has 239 files. 62 are pick logs, and 22 of those ran on the real robot.
- **14 have a known outcome at the lift.** Each label names its source.
- **Not held (10).** The robot's own lift check said "Missed X at lift" (the gripper reading). The 12-12 can is
  also in this group: its log says "done (unchecked)", but `pick_fixes_1212.md` records that it squeezed out at the
  lift.
- **Held (4).** A log that says "done" was never taken as held, because the 12-12 can also said "Holding". Each held
  label comes from a person's note:
  - the 12-01 can `121407` (`sim_realism.md`);
  - the 12-04 cube `125919` (roadmap: first real cube pick-and-place passed);
  - the 12-05 cube at spot 1 (runbook: landed in the bin). Its log's "slipped out on the way" was the carry check
    reading the mirror, a bug later fixed;
  - the 12-05 cube at spot 2.
- **Left out (8):**
  - 1 didn't close;
  - 1 crashed before the pick;
  - 2 safety stops before the close;
  - 4 reach checks with `--stop-at pregrasp`.
- **Kinds:** can 8 (1 held), white cube 5 (3 held), sock 1 (0 held).

Replay details:
- **Start joints:** from the log's `start_joints`. The 12-04 can's come from `grip_tries/can_1204_0953`. The 12-01 and
  12-02 tries take the nearest earlier `live*_alljoints` snapshot, as `tries.py` does; that is approximate for 12-02.
- **Grip names gone (12-02 cube and sock).** Their grip names no longer exist, so the twin used its own first grip,
  the same fallback as `grip_grid.py`, and the result says so.
- **`as_run`** turns off what the robot didn't run that day, where the code has it: the squeeze past the stall, the
  narrow-stall miss, and the hold line. The 12-01 snap closes needed a harness fix (see the next point).
- **A bug in the code under test** (not changed here): `replay._close_as("snap")` puts in one-argument lambdas, but
  the gripper now passes `open_m=`. Every 12-01 replay crashed with a TypeError. `scorecard_jobs.py` swaps in a
  tolerant version.

## Baseline `base_43becaa` (g2-runtime 6703f90 = 43becaa code + docs)

The demo kinds first. L1 is counted over the 60 looks; L2 rehearse uses the same looks; the grid has 24 spots.

| kind | L1 offered | L1 named | L1 shape / fit | size / centre err (median mm) | L2 rehearse | L2 eyes->bin | grid | s / rehearsal |
|---|---|---|---|---|---|---|---|---|
| coke can | 40/42 | 80/84 | 36/40 / 22/40 | 4.8 / 9.2 | 19/40 (48 %) | 19/42 | 10/24 | 14.1 |
| rubiks cube | 38/42 | 76/84 | 34/38 / 34/38 | 1.4 / 7.5 | 18/38 (47 %) | 18/42 | 11/24 | 5.4 |
| clear bottle | 24/24 | 48/48 | 23/24 / 10/24 | 5.8 / 4.3 | 22/24 (92 %) | 22/24 | - | 9.6 |
| paper cup | 32/36 | 62/72 | 32/32 / 12/32 | 7.0 / 5.9 | 4/32 (12 %, slip 11) | 4/36 | - | 18.4 |
| yellow ball | 18/18 | 18/18 | - / 4/18 | 6.9 / 5.8 | 11/18 | 11/18 | - | 9.9 |
| black sock | 18/18 | **0/36** | - / 4/18 | 6.8 / 6.9 | 4/18 | 4/18 | - | 8.5 |
| flashlight standing / lying | 6/6, 6/6 | **0/12, 0/12** | 6/6 / 0/6, 0/6 | 9.2, 9.5 | 6/6, 0/6 | 6/6, 0/6 | - | |
| white ball, long screw | 6/6, 10/12 | 12/12, **0/12** | | 3.2, 4.2 | 6/6, 0/10 | 6/6, 0/12 | - | |

Other results:
- **The rest of L1:**
  - absent phrases 78/78; table and bin found in 60/60 looks; 9.9 s per look (median, Mac).
  - **11-30 set:** naming is weak beyond the demo items. Mushroom 1/16, socks 0/16, pipe 0/15, asks 1/13,
    geometry 14/23; red can 16/18, white cube 15/21. Many items are tidied away as out of reach (red can offered
    6/16).
  - **12-05 looks:** cubes found 38/39, target right 36/39 (cube) and 3/3 (can), bin 40/43, cube size 2.1 mm median.
- **L2, why not:**
  - **can:** reach 12, too close 9 (the left arm's drop);
  - **cube:** bin too far 11, too far 6;
  - **paper cup:** slip 11;
  - **grid:** mostly out-of-reach drops. The grid reproduces the 12-12 numbers exactly (can 10/24, cube 11/24),
    the same as `pick_fixes_1212.md` "before".
- **agree as_run: 4 of 14** (can 1/8, white cube 3/5, sock 0/1).
  - **Every one of the 10 disagreements is "twin held, robot didn't".** The twin said "held" on 14/14 tries; the
    robot held 4.
  - For the 12-01 cans the robot's close never stalled: the fingers walked in to 59-63 mm on a 66 mm can, so the can
    had left before the close. The twin stalls at 70-74 mm and holds.
  - For the 12-12 can the twin stalls at 76 mm (the eyes' 72 mm can) and holds; the robot stalled at 70.5 mm and lost
    it.
  - `current` gives the same 4/14 on the baseline.

## The pick fixes `pickfix_9915daa` against the baseline

Full diff: `results/scorecard/diff_base_43becaa_vs_pickfix_9915daa.md`.

- **L1: unchanged.** All 93 count and measurement rows are identical. The eyes were run afresh on the new code
  state, and the answers came out the same case for case, so the eyes are deterministic here. `look_s` went from 9.9
  to 11.3 s, which is Mac load.
- **L2 rehearse / eyes->bin:**

  | kind | before | after | flips (won / lost) | p | flag |
  |---|---|---|---|---|---|
  | yellow ball | 11/18 | 5/18 | 0 / 6 | 0.031 | **WORSE beyond noise** |
  | clear bottle | 22/24 | 18/24 | 0 / 4 (all L07) | 0.125 | within noise |
  | rubiks cube | 18/38 | 16/38 | 0 / 2 (L03) | 0.5 | within noise |
  | coke can | 19/40 | 19/40 | 4 / 4 | 1.0 | within noise |
  | paper cup | 4/32 | 6/32 | 3 / 1 | 0.625 | within noise |
  | black sock | 4/18 | 6/18 | 2 / 0 | 0.5 | within noise |

  - **The ball (40 mm).** The 6 losses are "reach". The planner now offers only a top grip that misses by about 70 mm.
    Before, a side grip (`r:side60@+20`) passed. This fits the hold line removing side grips on a small round item.
  - **The bottle at L07.** A later try is touched at `discard:release`, a finger link on the bottle. The likely cause
    is the new low drop in the bin. Not checked further.
  - **The can.** It wins L05 x3 and L08_04, and loses L03_02 and L10_02-04, all on reach.
  - **Paper cup.** Rehearsal time dropped from 18.4 to 9.2 s median.
- **L2 grid:** can 10 -> 8 (lost B6, C1, C6; won C3), cube 11 -> 13 (won B2, C2). Both are within noise
  (p 0.63 / 0.5), and the flips are the same ones `pick_fixes_1212.md` reports.
- **agree:**
  - **`as_run` is unchanged at 4/14.** The fixes don't change the twin's physics with the robot's own close.
  - **`current` can 1/8 -> 3/8.** With the narrow-stall miss on, the twin now calls two 12-01 cans a miss: "the
    fingers stalled 6 mm narrower", let go. The robot lost those cans too. The 12-12 can still replays as held (at
    the squeeze), and the robot lost it. That is expected: the robot didn't squeeze, so this row says what the new
    code would do, not whether the twin is right.
- **Merge rule: fails as it stands.** The yellow ball is worse beyond noise at L2. It is not a demo-1 item, so the
  user can accept it as a stated trade. The bottle (-4, all one layout) and the cube (-2) are the losses to watch.

## Noise check (the same code twice)

`base_43becaa_repeat_quick`: the baseline code run again from scratch (`--quick --fresh`, 8.4 min). It covered 20
looks (eyes + 66 rehearsals), 12 grid cases and 14 replays. The diff against the full baseline, over the shared
cases, has **0 flips at any level**; only the Mac's look time moved (9.1 -> 12.2 s). The pick-fix run re-ran the eyes
too and matched the baseline's L1 case for case.

So on this Mac every case is deterministic for a given code state. A flip is a real change in what the code does on
that case. "Within noise" in the diff means something different: too few one-way flips to say the kind as a whole got
worse (sampling, not run-to-run jitter). Read the listed flips either way.

## What the scorecard can't see yet

- **The robot's squeeze force per mm.** The twin's drive is a placeholder (~4.4 N/mm, 25 N cap; runbook L). No level
  measures squeeze or hold force, so the pick fixes' main change (squeeze by item) shows up only as twin passes.
- **Real outcomes are few and lopsided.** There are 14 known tries, 4 held, all 12-01..12-12, with 3 kinds.
  - The robot's logs don't record whether the item was in the hand after the lift: the 12-12 "Holding" was wrong.
  - They don't record whether it landed in the bin: drops say "not checked".
  - So most real runs can't be labelled. An L3 protocol try should log a checked outcome: a post-drop look, or the
    operator's word.
- **The agreement is dominated by one failure.** On the robot, the item leaves before or during the close (the fingers
  never stall). The twin has no such mechanism (sim_realism.md), so it says "held" for every try. 4/14 is the twin's
  value as a grip predictor today. An L2 "pass" says the plan is feasible; it does not say the item will be held.
- **L2 uses the eyes' items as truth.** The twin's can is the eyes' 72 mm can, not the real 66 mm one. There are no
  true-geometry scenes yet: the mat key has sizes, but nobody has built them into scenes.
- **No VLM** (off for demo 1). The sock, flashlight and screw names are 0 by design here.
- **Side shots:** they are used as seen space, but their own 20 frames are not graded for naming.
- **Not covered:** three-in-a-row sequences (`demo1_readiness.py seq`), the occluded-can spread case, and the times on
  the Thor. Mac seconds are a relative measure only.
- **Small kinds** (6-18 cases) need about 5 one-way flips before anything is flagged. A kind can lose 2-4 cases and
  still read "within noise". The flips are listed so they can be read case by case.
