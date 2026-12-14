# Rehearsal speed with identical decisions (12-07)

**Twin only.** Nothing contacted or moved hardware. The safety code, the gates and their margins, the
profile's `control:` 0.3 rad/s cap, the configs and CLAUDE.md are unchanged.
Branch `worktree-agent-a262aa9db69520796`, from g2-runtime `c3ec99b`.

## Summary

- **Every decision is the same.** That means the grip, the arm, the verdict, the drop spot, the clearances, the
  physics steps and the recorded path, compared field by field. It holds on:
  - the 5 golden looks;
  - all 102 rehearsals recorded on the optimistic and realistic benches;
  - a full end-to-end optimistic bench run with the new code, which passed the same 40 of 40 rehearsal inputs and
    outputs and gave the same outcome.
- **Wall time on this Mac** (shared, load about 4), replaying the same 102 recorded rehearsals:
  - **11 %** less on the optimistic bench's rehearsals;
  - **15 %** less on the realistic bench's;
  - up to **46 %** less on a single rehearsal (refusals and multi-try picks);
  - **about 5 %** less on a clean first-try pass, the demo's common case.

  This is not the "a lot" the brief hoped for. Under the identical-decisions bar, what's left in a clean pass is
  sequential: the twin's physics and the arm IK that streams it.
- **Three changes, all on by default.**
  1. A **look memo** shared by the tries of one look: finger fits, the unseen-space grid and its view.
  2. **The planner's shortlist checked ahead in worker processes.** This covers the grip and drop-spot candidates,
     and the finger fit split three ways.
  3. **The next grip try started early in a worker.** For example, try 2 starts when try 1's planner has picked its
     grip. This is not done for a rehearsal that ends at a ready pose (see below).

  How they're controlled:
  - `ROPLAY_REHEARSAL_PAR=0` turns the workers off.
  - `ROPLAY_REHEARSAL_MEMO=0` turns the memo off.
  - `ROPLAY_REHEARSAL_PAR_SKIP=tries,verify,fit` turns off each kind of worker alone.
  - By default there are 2 workers on this Mac (3 processes at most). On the Thor there is 1, because the voice
    process is pinned to 3 cores that gdk_service shares (`default_workers()`).
- **What stayed off, or was dropped:**
  - Anything that would change a decision: warm-starting IK from a previous answer, fewer restarts, a reduced QP,
    early exit on a score margin. These change the answers in the last bits, and the golden test compares the path
    bit for bit. The planner already stops at the first candidate that passes.
  - Background priority for a speculative try without lifting it when it's needed. This made multi-try picks slower.
  - Running a full try speculatively in a ready-pose rehearsal. Its view check renders, and OpenGL does not survive a
    fork.

## 1. Where the time goes (before)

cProfile (a scratchpad script, not committed), on golden look `cube_1205/right`, c3ec99b, warm.
There are two tries: the first is refused at the carry, the second passes. Total 18 s.

| part | s | share |
|---|---|---|
| mink `solve_ik` (planner IK, lines, streaming steps) | 5.8 | 32 % |
| the grip planner (`gp.plan`: fit + approach + shortlist checks) | 5.6 | 31 % |
| finger fit (`fit_fingers`, all grips, twice per plan) | 3.0 | 17 % |
| physics (`mj_step`) | 2.4 | 13 % |
| rehearsal gate per step (`on_step` / `_classify`) | 1.1 | 6 % |
| unseen space (`KeepOut.from_meas` + `to_view`), rebuilt every try | 1.2 | 7 % |

(Shares overlap: IK is inside the planner.)

On the realistic bench, the planner dominates. Most rehearsals there are refusals, and their shortlist is
checked candidate after candidate. Per-call stage times (`verify_stats.py`) for the first six realistic rehearsals:

| rehearsal | wall s | tries | plan s | IK s | shortlist checks (candidates, checked, passed, s) |
|---|---|---|---|---|---|
| #1 | 14.7 | 1 | 13.5 | 9.5 | (2, 2, no, 1.5), (6, 6, no, 10.1) |
| #3 | 43.2 | 3 | 25.6 | 16.1 | 6 shortlists, up to 8.8 s each |
| #4 | 43.5 | 1 | 24.5 | 16.1 | (2, 2, no, 10.8), (6, 5, yes, 12.7) |
| #5 | 53.5 | 3 | 21.5 | 28.4 | 8 shortlists |

These were run with other sims on the Mac, so the absolute seconds are inflated. The shares are what matters.

Across the recorded benches (c3ec99b):
- **Optimistic:** 40 rehearsals. 27 passed, 25 of them on try 1. 12 tried 3 grips. Planning was 41 % of the
  wall time.
- **Realistic:** 62 rehearsals. 9 passed. 27 tried 3 grips. Planning was 51 %.
- 85 of the 102 end at a ready pose (more items to come).

## 2. The changes, each measured

Method: every `rehearse_grips` call of the two bench runs was recorded (`capture.py`: scene, item, start joints,
kwargs, the grip prior at that moment, env, and the decision). Each call was then replayed with this branch under
each mode, back to back, on the same machine state (`replay_ab.py`). Times are wall seconds on the shared Mac.

| mode | optimistic, 40 (sum s / median) | realistic, 62 (sum s / median) | decisions identical |
|---|---|---|---|
| sequential, no memo (= c3ec99b's computation) | 440.6 / 8.83 | 584.2 / 8.16 | 40/40, 62/62 |
| + look memo | 421.6 / 8.84 (−4 %) | 545.1 / 7.28 (−7 %) | 40/40, 62/62 |
| + workers (default) | **390.8 / 8.80 (−11 %)** | **497.1 / 7.12 (−15 %)** | 40/40, 62/62 |

By class, default against sequential:

| class | n | sequential s | default s | change |
|---|---|---|---|---|
| optimistic: pass on try 1 | 25 | 190.8 | 181.2 | −5 % |
| optimistic: pass after 2-3 tries | 2 | 53.7 | 47.0 | −12 % |
| optimistic: refused | 13 | 196.2 | 162.5 | −17 % |
| realistic: refused | 53 | 491.9 | 414.9 | −16 % |
| realistic: pass on try 1 | 7 | 62.7 | 56.4 | −10 % |

Per rehearsal, the default's time over the sequential time:
- realistic: median 0.86, range 0.54-1.05, none worse by more than 10 %;
- optimistic: median 0.91, range 0.73-1.16, one worse by more than 10 %. That one is a 2 s rehearsal, and fork and
  load noise dominate at that size.

### 2.1 Look memo (`rehearse(memo=)`, `rehearse_grips`, `RehearsedSkills._look_memo`)

The tries of one look rebuilt everything from scratch. Each try fitted the fingers to every grip again
(~0.75 s per plan), rebuilt the unseen-space grid (~0.37 s) and its console view (~0.22 s).

Now one dict is kept per `rehearse_grips` call. `RehearsedSkills` also keeps one per eyes look, so a widened retry
and the ready pose's re-rehearsal from the start share it.
- The finger fits use the split planner's existing `fit_memo`, keyed on every input number.
- The unseen space is keyed on the scene (same object or equal content) and the model's geometry.

Both are pure functions of their keys, so a hit is the very answer. It saves 4-7 %, all of it on multi-try
rehearsals.

### 2.2 Workers (`roplay/sim/rehearse_par.py`)

`ordered(fn, items)` yields `fn(item)` in order. The next items are worked out ahead by forked workers, and the
consumer stops at the first that passes. The rest are killed.

It is used in three places:
- **The planner's shortlist** (`GrabPlanner._verify`, refactored into `_verify_one`, unchanged logic). This covers
  pick grips and drop spots. Each candidate's check depends only on the scene and that candidate. A clean pick's
  drop planning alone checked up to 9 candidates (3.4 s of 8.4 s).
- **The finger fit** (`GrabPlanner._fit_one`, a pure per-grip function). The misses are split three ways when there
  are 24 or more.
- **rehearse_grips' tries** (`Speculation`). The next try's inputs are known when this try's planner picks its grip.
  If this try ends on that same grip and fails (the usual case), the worker's result is used. If it ends on another
  grip (a re-plan or a put-back), the next try runs here.

Why the decisions stay identical:
- A result is used only for exactly the inputs the sequential loop gives that piece.
- Workers are forked from the main thread between pieces, so they carry this process's state: monkeypatches, the
  bench's settings, the env and the caches.
- A worker that dies, fails or takes 10 minutes has its piece run in the parent.
- A worker never forks workers of its own, so there are at most 1 + N processes.

Measured alone, on optimistic rehearsals #1, 7, 14 and 16:
- the shortlist and finger-fit workers are within noise on clean passes;
- the early next try saves 3-4 s on a 3-try refusal (11.9 → 7.2 s);
- but at normal priority, the early next try costs a clean pass 0.6-1.1 s. The worker competes for the Mac's 4
  performance cores, and the pass never needs it.

What fixed that cost: the try worker runs at macOS background priority (the efficiency cores) and is lifted
(SIGUSR1) when the parent starts waiting for it. This gives clean passes +0.2 s or less, and a 3-try refusal
11.6 → 9.6 s. Background priority without the lift made refusals slower (17 s), so the lift stays.

Three problems were found and fixed along the way:
- **Accelerate after fork.** macOS Accelerate runs bigger `W.T @ W` products (mink's QP objective) on a libdispatch
  thread pool. That pool doesn't survive a fork: workers segfaulted on scenes with more items. Workers now set
  `BLASSetThreading(single)`. The 5 golden looks are bit-identical with single-threaded BLAS on from the start, and
  all 102 replays are identical with it in the workers. Linux uses OpenBLAS, which has fork handlers of its own.
- **OpenGL after fork.** The ready pose's view check (`ready.hidden_px`) renders, and CGL segfaulted in a fork.
  Workers now raise `WorkerCannotRender`, a BaseException, so no `except Exception` on the way can turn it into an
  answer. The piece goes back to the parent whole. Tries of a ready-pose rehearsal aren't started early at all
  (85 of 102 recorded rehearsals end at a ready pose).
- **Worker failures are logged.** `rehearse_par.ERRORS` holds the last 20, and every crash has a faulthandler trace
  on stderr. The final replays had 0 worker failures.

`timing` gains two entries for the console's timing line:
- `workers`: forks, used, run in the parent, dropped, lost;
- for overlapping tries, `wall_s` (what the person waited), with `tries_wall_s` the old sum.

## 3. Decision-identity checks

| check | result |
|---|---|
| `test_recorded_looks_rehearse_exactly_as_before` (5 golden looks, workers off; bit-for-bit path, clearances, steps) | pass |
| new `test_recorded_looks_rehearse_the_same_with_workers` (same looks, 2 workers; everything but the ways home a hook can't see in a worker) | pass |
| new `test_ordered_...`, `test_speculative_tries_are_the_sequential_ones` (incl. a try that ends on a different grip than planned) | pass |
| 102 recorded bench rehearsals replayed (decision, hits, clearances, violations, steps, checks, sim time, path hash, stages, rest pose, grips tried, unseen-space view hash): sequential / memo / workers 1 / workers 2 | 102/102 each |
| **optimistic bench end to end** with the new code (`three_twin --mode after`, cube_right + demo_table 0-4, the same kept scenes), every rehearsal's inputs and outputs against the c3ec99b run | 40/40 inputs and decisions identical |
| optimistic outcome | **7/10, 27/30**, same as c3ec99b on this Mac (see note) |
| realistic bench (`realistic_twin --table both --seeds 0-4`, 10 scenes): c3ec99b baseline; its 62 rehearsals replayed in all modes | 0/10, 8/30; 62/62 identical |
| quick tests: rehearsal speed / gate / split, brain, brain link, fingers, stance, pick recovery, grab gates, table job | 125 passed (workers off and on) |

**Note on 8/10 vs 7/10.** The brief expects the optimistic bench to stay at 8/10, 28/30. At g2-runtime `c3ec99b`
itself, unmodified and run here from a clean archive, it gives **7/10, 27/30**. The demo_table seed 1 sock roll is
refused. The 8/10 was measured at 3ebdc9b (`demo1_refusals.md`), and something between that and c3ec99b changed
it. This branch reproduces c3ec99b exactly (same rehearsal inputs and outputs, same outcome). It is not a
regression from this work, but someone should look into it.
**Resolved 12-08 (`docs/research/dress_rehearsal_1208.md`):** not a regression. This run's `demo_table_1` scene was
drawn afresh (9 of its 10 scene files match the kept 12-06 set; demo_table 1 is another table, where the *can* is
refused: "waypoint 0: misses by 129.7 mm"). On the kept demo_table 1, 2a39cbe, c3ec99b and 70aa893 all put 3/3 in
the bin; the full kept set at 70aa893 is 8/10, 28/30, every rehearsal the same as the reach-anywhere branch's run.
`three_twin` now copies the kept set in by default (`--scenes`).

## 4. Robot day (the Thor)

- **The Thor is slower.** The runbook measured the twin fetch at "20-70 s on the Thor's pinned cores", where this
  Mac rehearses the same kind of pick in ~6-10 s. Expect a clean rehearsal at ~2-3x the Mac's: **~15-25 s per item**.
  A refused item with three tries will take ~40-60 s.
- **Workers on the Thor.** The voice process runs on cores 11-13 with gdk_service (`console/server.py` `CPUS`).
  `default_workers()` leaves 2 of the process's cores free, so there is **1 worker** there. The gain will be smaller
  than on this Mac: one shortlist candidate ahead, and the next try ahead only when the first worker is free.
  Estimate ~5-10 % on refusals, ~0 on clean passes.
- **Nothing moves during a rehearsal.** The motion thread runs it before the arm moves. Even so, a worker takes a
  core from gdk_service and voice for its duration.
- **Fork on the Thor is untested.** The voice process may hold CUDA (STT), which a forked child must never touch.
  Workers only run the CPU twin, never render, and exit with `os._exit`. A worker crash costs only its speculation.
  A hang falls back after WAIT_MAX_S (600 s), which would be far too long on the robot.
- **First check on robot day:** a rehearsal with `ROPLAY_REHEARSAL_PAR=1` (the default) at the live joints.
  - Look at the `workers` entry of the rehearsal's `timing` line (lost should be 0) and at gdk_service's servo
    gaps.
  - If anything is off, set `ROPLAY_REHEARSAL_PAR=0` in live.sh's environment. That is exactly the sequential
    behaviour.
  - The memo has no such risk and stays on.

## 5. Not done / limits

- **Clean single-try passes, the demo's usual item, barely moved (~5 %).** Their time is the pick → bin → home
  physics and the per-tick and per-line IK. Both are inherently sequential: every step depends on the last.
  Making them faster without changing a bit of the result would mean optimising mink's QP assembly or the
  collision-row loop in C. The `_CollisionLimit` loop is ~20 % of IK time, mostly Python overhead around
  `mj_geomDistance`.
- **The ready pose's candidate search** (`ready.ready_pose`, ~1.4 s of a clean pass) could use `ordered` too. It
  isn't, because each candidate renders.
- **The realistic bench was run on 10 scenes** (cube_right + demo_table seeds 0-4), not the doc's 20, to fit the
  shared Mac's CPU budget. The end-to-end run with the new code was on the optimistic bench. The realistic bench was
  checked through all 62 of its rehearsals, replayed.
- **Wall times come from a shared Mac** with other agents' sims running (load 4-10). The A/B modes ran back to
  back per rehearsal to share the same conditions, but single numbers are noisy (±0.5 s).

## Files

- Code:
  - `roplay/sim/rehearse_par.py` (new);
  - `roplay/sim/rehearse.py` (memo, `on_plan`, speculation in `rehearse_grips`, timing);
  - `roplay/motion/stance.py` (`_verify_one`, `_fit_one`, both through `ordered`);
  - `roplay/runtime/g2/rehearsed.py` (one memo per eyes look).
- Tests: `tests/test_rehearsal_speed.py`. The golden test runs with workers off, and a twin test runs the same
  looks with workers on. There are also tests for `ordered` and the speculative tries.
- Measurement scripts (scratchpad, not committed): `capture.py`, `replay.py`, `replay_ab.py`, `summ_ab.py`,
  `verify_stats.py`, `cmp_caps.py`.

---

# 12-11: one rehearsal ~22-25 % faster, decisions held (twin only)

**Twin and software only.** Nothing touched the robot or the Thor. No gate, gap, margin, tube, slip or landing check
changed; the profile, the configs and CLAUDE.md are unchanged. Branch `worktree-agent-a58aa01a46db125d8` from
g2-runtime `105040d`.

## Summary

- **The 3-5 s target is not reached, and can't be on CPU with the same decisions.** One warm rehearsal of the 12-11
  cube look (obj_6, both arms) went **6.4-6.5 s -> 5.0 s on this Mac** (best of 2 x 2 interleaved runs, warm process).
  The Thor's 22 s should scale by about the same share (**~17 s**, an estimate: not measured there). What's left is
  physics + the gate every step (~1.5 s Mac, untouchable), the arm IK that every planner check and line runs
  (~1.3 s), the grasp search's batched IK (~0.7 s), the unseen-space grid (~0.3 s per look), and a long tail.
- **Decisions:** the 41 recorded-look rehearsals (every `data/robot/a1/*/scene*.yaml` item + the 12-11 look's three)
  give **0 decision differences** (verdict, why, hits, grip, drop spot, tries, grips tried, violations). The twin bench
  (NEAR, the kept 10 scenes) gives **8/10 three in a row, 28/30 in the bin, as the baseline run of 105040d did today
  and as `results/dynamic_speed_1210b`**; 32 of its 34 rehearsals decide the same, 2 differ (section 3).
- **Bench median rehearsal: 9.46 s -> 7.31 s** (-23 %; sum 336 -> 251 s; same Mac, back to back, shared load).
  Recorded looks: median 5.62 -> 4.04 s (-28 %), sum 316 -> 247 s.

## 1. Where the time went (before, 105040d)

The brief's profile (24.1 s) was on a loaded Mac under cProfile. Re-measured here: cold process 11.9 s under the
profiler, 8.5 s without (imports, finger profiles and reach maps loading count there); **warm 6.5-7.0 s** (a first
rehearsal of another look done first: the voice process's case). Warm, per stage (inclusive wall, timers on the stage
functions, no profiler; `stages.py` in the scratchpad):

| stage | before s | after s | what changed |
|---|---|---|---|
| **rehearse (all)** | **6.50** | **5.03** | |
| pick (plan + grab + physics) | 2.98 | 2.13 | |
| - grasp search plan (stage 1 IK, fit, shortlist checks) | 1.67 | 1.37 | IK, `_walk` |
| - grab | 1.31 | 0.75 | the planner's line reused (3.) |
| discard (drop plan + carry + release + way home) | 2.96 | 2.32 | |
| - drop plan (`plan_with` x2: straight spots, then turned) | 1.10 | 0.73 | IK |
| - rise + way home (`_rise_and_retreat`) | 1.21 | 1.09 | IK |
| arm IK `ArmIK.solve` (272 calls / 229 after) | 2.62 | 1.29 | 1. + 2. + 3. |
| line rehearsals `line_reach` (3 calls) | 1.37 | 0.52 | |
| physics + gate (`SimRobot._step`, 16 800 steps) | 1.41 | 1.52 | (noise; 4.) |
| grasp search batched IK (`Chain.ik`, 229 calls) | 0.76 | 0.68 | |
| unseen space (`KeepOut.from_meas`, once per look) | 0.31 | 0.31 | |
| `min_gap` (4 100 calls: jointplan, reach checks) | 0.30 | 0.30 | |

IK per iteration (one QP step, recorded solves replayed, no profiler): **190 us -> 86 us**. The 272 recorded solves
of the cube rehearsal replayed whole: 2.74 s -> 1.68 s (process time), every verdict and problem list the same,
joints within 5e-15 rad.

## 2. The changes

1. **The IK's QP over its own joints** (`ik._solve_reduced`, `$ROPLAY_IK_REDUCED=0`: mink's as before). mink solved
   over all 59 dofs of the model (the base, torso, head, both arms, grippers and every item's free joint), the 52 it
   doesn't move held at 0 by equality rows. Leaving them out is the same strictly convex QP: the same answer up to
   round-off (5e-15 rad on the recorded solves). The tasks, the null-space projector, the safety rows and the collision
   rows are the very ones, cut to the 7 (or 7 + torso) free columns; daqp is called directly. The streaming
   `ArmIK.step` uses it too.
2. **Collision rows only for pairs that can be near** (`_CollisionLimit._near_pairs`). Each IK step measured ~38
   geom pairs with `mj_geomDistance` (mink's bounding-sphere broadphase), ~4 of which give a row. Now every pair's
   distance is known at an epoch (measured out to 8 cm past the 10 cm detection distance), and a pair is measured
   again only when "distance then - how far any point of either geom has moved since" (|origin move| + rbound x
   |rotation change|, Frobenius) could be under the detection distance. Exact: the very rows, bit for bit
   (`test_near_pairs_give_the_very_rows_of_every_pair`); the narrowphase gives the same distance whatever its cap
   (checked on 994 pairs). The world's geoms aren't re-checked while only the solver's own joints moved.
3. **The grab takes its planner's line** (`grab.line_reach` memo on the arm solver). The planner's dry run of the
   reach (`stance._reach_miss`) solved the hand's line from the read joints; the grab then solved the same ~50 natural
   IK points again from the commanded joints (8.6e-10 rad apart). Same scene state (bit for bit, minus the start
   joints), target, pre-grasp, held item and restarts, and a start within 1e-6 rad: the planner's answer is used.
4. Smaller: `timing._config` parsed `configs/motion_timing.yaml` on every move (~250 times a rehearsal, 0.4 s under the
   profiler): now once per file change (env overrides still read every call); the gate's per-physics-step touch check
   drops the non-touching contacts first (the same contacts in the same order); the IK step's integrate skips mink's
   `mj_makeConstraint` (no equality task here); the grasp search's FK builds its rotations without `np.stack` copies
   (the same numbers).

## 3. Decision checks

| check | result |
|---|---|
| 41 recorded-look rehearsals (`data/robot/a1/*/scene*.yaml`, up to 3 items each, both arms, no prior; the 12-11 look's obj_6 / obj_4 / obj_5), 105040d vs this branch, workers off | **41/41 the same verdict, why, hits, grip, drop, tries, grips tried, violations**; 6 differ in a counter (gate checks / physics steps / a stage time, round-off in the path), none in a decision |
| twin bench (`scripts/analysis/dynamic_speed_twin.py --speed near`, the kept 10 scenes), 105040d and this branch back to back, every `rehearse_grips` recorded | both **8/10, 28/30** (= `results/dynamic_speed_1210b`); 32/34 rehearsals decide the same |
| the 2 that differ (demo_table 1 the can: grip `side10@+65^36~` vs `^24~`; demo_table 4 the can: drop `spot5t3` vs `spot0`) | both runs reproduce exactly. Their **inputs differ**: the earlier items' twin motion differs at round-off, so the next look sees the can 3 um (18 um) elsewhere and the arm 1.6e-8 rad (1e-5 rad) off. **Replayed with the same inputs, 105040d and this branch decide the same** (base's inputs -> base's grip and drop on both; this branch's inputs -> this branch's on both, 105040d included) |
| quick tests: `test_rehearsal_speed` (incl. 4 new), `test_ik`, `test_grab_gates`, `test_motion_timing`, `test_rehearsal_gate`, `test_motion_gate`, `test_gate_cadence`, `test_grasp_search`, `test_fingers`, `test_ready_plans` | pass; `test_stance` 3 failures (the known pre-existing 3) |

New tests (`tests/test_rehearsal_speed.py`): the reduced QP against mink's whole-model QP (same verdicts / problems /
iterations, joints < 1e-9 rad, streaming steps too); the near-pair rows bit for bit against every-pair rows over a 120-
step walk with an item moved; the line memo (reused within 1e-6 rad, solved again for another scene / target / start);
the timing config cache (file change, env override, no leaking edits).

**Note: the 12-05 golden fixture is stale at 105040d already.** `test_recorded_looks_rehearse_exactly_as_before` and
`..._the_same_with_workers` (10 slow tests) fail on unmodified 105040d (a clean archive): the fixture pins the path
bit for bit and later work changed it. Not regenerated here (the decision checks above replace it for this work);
whoever owns it should regenerate it at a known-good commit.

The bench's closed loop is sensitive: 3 um of item position flips which of two near-equal grip tilts ranks first.
Any change that moves a bit of the twin's motion (this one, a MuJoCo upgrade, another Mac) will show such flips; the
outcome counts stayed the same.

## 4. What's left, and what I'd propose (not done)

Per warm rehearsal on this Mac now (5.0 s): physics + the per-step gate 1.5 s; arm IK 1.3 s (of which ~40 % is
failing solves running their 6 restarts: lines that miss at their last points, the way home's line tries, shortlist
waypoints 3-8 cm out of reach); grasp-search batched IK 0.7 s; unseen-space grid 0.3 s; `min_gap` 0.3 s; the jointplan
RRT 0.3 s.

- **Precompute per look, before the request** (the ready-plans work merged at 8d691ad is the place): the unseen-space
  grid (0.3 s), the grasp search's stage 1 for every item (0.9 s), and the drop's shortlist for the bin with the arm
  empty. Decision-identical only where its inputs are exactly the request's (the look's scene, the start joints).
- **Stop at a 1e-9 rad IK step instead of 1e-12** (`ik.STALL_STEP`): ~12 % of IK iterations, joints move < 1e-8 rad.
  Not done: it changes answers in the last bits (the bar here was the very decisions).
- **Restarts in a line's point solve**: a restart's answer is used only if it ends within PATH_JUMP of the seed, which
  random starts almost never do; skipping them would save ~0.4 s, but can change a line's verdict in principle. Not
  done.
- **The drop's dry-run reach**: `_reach_miss` dry-runs the grab's reach (line + RRT, ~0.45 s) for every drop candidate
  that passes the IK, though the drop's carry is `reach_while_leaning`. Worth a look by whoever owns the drop's checks
  (a check, so not touched here).
- **Workers on the Thor** (`ROPLAY_REHEARSAL_PAR`, off there pending a fork check with CUDA in the voice process): the
  drop shortlist and the next try would overlap. With 3 busy pinned cores the gain is small.
- **GPU batched IK** (`curobo_service`) would change the IK and so the decisions; not tried (the CPU path was not
  exhausted, and the bar was the same decisions).
- 3-5 s on the Thor is out of reach for this pipeline on CPU: the physics alone (~1.5 s Mac, ~4-5 s Thor) and the
  sequential line IK set the floor.

## 5. Files

- `roplay/motion/ik.py`: `_solve_reduced`, `_projector_free`, `_CollisionLimit.rows_free / _near_pairs / _epoch`,
  `_SafetyLimit.rows_free`, `ArmIK._integrate`; `$ROPLAY_IK_REDUCED=0` restores mink's QP.
- `roplay/motion/grab.py`: `line_reach` memo (`LINE_REUSE_TOL`, `_line_key`, `_line_reach`).
- `roplay/motion/timing.py`: `_config` cache. `roplay/sim/gate.py`: the touch prefilter.
  `roplay/motion/grasp_search.py`: `_walk` without `np.stack`.
- `tests/test_rehearsal_speed.py`: 4 new tests.
- Measurement scripts (scratchpad, not committed): `prof.py`, `stages.py`, `bench_ik.py`, `micro.py`, `bench_cap.py`,
  `looks.py`, `compare.py`, `replay.py`.
