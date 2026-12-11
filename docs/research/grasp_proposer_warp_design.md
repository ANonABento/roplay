# Offline Warp grasp proposer (design 12-08; label pilot below)

**Design note; the pilot of its label generator is at the end ("Pilot 12-08").** Follows the two-stage grasp search (`roplay/motion/grasp_search.py`,
`docs/research/grasp_search_1208.md`). Goal: a learned prior that, given one look, ranks grips so that stage 1's
first chunk already holds the grips that pass the full rehearsal -- trained on the 5090 from massive twin searches,
run on the Thor as a fast prior inside stage 1. It never replaces a check: stage 1's filter and stage 2's
rehearsal stay exactly as they are; the proposer only changes the order (and so how much of the grid is solved).

## Why

- Stage 1 today orders grips by a hand-written score (clearance, natural motion, tilt on round items, height on the
  item, the real-robot grip prior, the finger fit's back-out). On hard looks it solves most of the grid before
  enough pass (the 12-08 can: ~1000 of 2100 grasp IKs, ~150 k IK row-iterations, ~1-2 s on the Mac).
- The verdicts that matter most are the expensive ones: does the grip *hold* (twin physics: the can slipped at
  every tilt with +-18 mm spread), and does the *reach out of the parked arm* stay clear (the 12-08 unseen-space
  refusals). Neither is in the cheap filter. Those are exactly what a model trained on rehearsal outcomes learns.
- The 5090 can run the rehearsal physics batched (MuJoCo Warp; `roplay/sim/warp_grips.py` already replays recorded
  close -> lift -> carry segments as one Warp batch, per-world contact draws).

## Data: twin searches at scale (5090)

1. **Scenes.** The realistic bench's generator (`roplay/orchestrator/realistic_twin.py`: 5 kinds, size jitter, 1-2
   clutter items, bins at the robot days' spots) plus the recorded looks (`data/robot/a1/*`, the eyes' scene files
   from every robot day), each with its eyes' pose spread and unseen space (`KeepOut.from_meas`). Start poses: the
   robot days' start / ready poses.
2. **Labels per grip.** For every grip of stage 1's grid (both arms, all heights / depths / rolls; waist turns when
   on): stage-1 verdict and features (IK reach, margins, clearances, back-out), stage 2's `_verify` verdict and its
   reason, and for a sample (all that pass stage 2, plus negatives) the physics verdict: held through the lift and
   carry, nominal and under the pessimistic contact draws (`grip_draws`), and the gate's verdict on the whole
   rehearsal. The physics label is the costly one: batch it with `warp_grips.run_batch` (close -> lift -> carry per
   world; the reach and drop legs kinematic, as `roplay.sim.split` already does on the CPU).
3. **Scale.** ~2 k grips x ~20 k scenes = 40 M stage-1 labels (cheap: numpy, any CPU), ~1-2 M stage-2 labels (CPU
   farm or the H100s), ~200 k physics labels (5090 Warp: grip segments are ~2-4 s of sim each; a few hundred worlds
   per batch). One night on the 5090 for the physics, the rest on spare CPUs.

## Model

- **Input** (per grip, in the item's frame): the grip's parameters (arm, approach tilt / turn, roll, height, depth,
  waist turn), the item's fitted shape (primitive / superquadric dims, roundness), its pose spread (sigma), the
  scene around it as a small occupancy patch (the stage-1 distance field and the unseen-space grid resampled to a
  24^3 crop around the item and a coarse crop along the arm's way), the arm's start pose.
- **Output**: P(passes stage 2), P(holds in the rehearsal | passes), and an expected stage-2 cost; the ranking key is
  their product (or the expected time to the first pass, for the early-exit order).
- **Shape**: a per-grip MLP over [grip params, item params, pooled 3-D conv features of the crops]; the crops are
  shared across a look's grips, so one forward pass per look plus a cheap head per grip (2 k grips: one batched
  matmul). Train with the twin labels; calibrate on held-out recorded looks; fine-tune the hold head on the real
  robot's grip outcomes (`grip_log`, item memory) as they accumulate (Track D's grip prior, now with geometry).

## On the Thor

- Export the conv trunk + heads to TensorRT (the eyes already run TRT engines there) or, if it stays small, to
  numpy weights (an MLP over 2 k grips is a few ms on 3 cores).
- **Where it plugs in:** `GraspSearch.propose`'s pre-IK order (`first_score` before any IK) -> the model's ranking.
  The lazy loop then solves the grasp IK only for the first chunk(s); stage 2 gets the same top K. The hand-written
  score stays as the fallback (model missing, scene out of its range: e.g. a confidence head below a threshold).
- **Budget**: today's stage 1 on the Thor is ~1-3 s for a hard look (estimate, see the main doc). With the prior,
  one chunk of 256 grips should suffice for most looks: ~0.2-0.4 s plus ~10 ms for the model.

## What it must never do

- Skip a check: stage 1's reach / clearance / unseen / drop filter and stage 2's full rehearsal (unchanged physics,
  20 mm gap, safe ranges) decide; the model only orders.
- Hide a refusal's reason: the "move closer" and "need a closer look" answers still come from the geometry.
- Learn from hardware runs without the gates' verdicts: a real grip outcome is a hold label only.

## Open questions

1. The hold label in the twin is only as good as the grip realism (Track C): the 12-08 can slips at every tilt at
   +-18 mm spread and holds level grips deep in the hand at <= 8 mm. Train the hold head on the fitted contact plus
   the pessimistic draws, and weight real outcomes heavily.
2. The unseen-space features depend on the head's view; a robot-day look set with wrist-camera views would change
   them (more seen space). Keep the view(s) as an input, not baked in.
3. Waist turns: label them only once the twin's torso checks are trusted on the robot (runbook step 6).

## Pilot 12-08: the label generator, 204 looks (rlwrld-8, twin only)

**Built (branch `grasp-proposer`, offline only; nothing in the runtime changed).**
- `roplay/learn/grasp_labels.py`: `label_look(meas, joints, item)` sets the twin up as `rehearse()` does (SimRobot,
  SimSkills, the gate's unseen space from the look's views, the bin spots, the eyes' spread) and runs the pick up to
  the grasp search's `plan`. A subclass of `GraspSearch` used only here then labels instead of planning:
  stage 1 as the runtime runs it (time, kept grips in order); stage 1 on the full grid (lazy stop lifted, every
  kept grip through the exact checks; `BIN_TARGET` restored after the call) with each grip's features and where it
  dropped out (gripper / grasp IK / waypoints / arm clear / unseen / bin / fit / jump / ghost / gap / exact unseen)
  and the numbers each check computed; stage 2 (`GrabPlanner._verify`, unchanged) on every kept grip plus 8
  stage-1 refusals per look (negatives), with the verdict, the reason and the time. `gen_scene(table, seed)`:
  `realistic_twin`'s generator plus the table's head view (demo_table: the 12-02 voice look's view) and an eyes'
  spread per item drawn from 6-18 mm. `pinned_rehearsal`: the full CPU rehearsal (`rehearse`, pick + drop) with
  the pick pinned to one grip, its close -> lift -> carry recorded (`grip_draws.Segment`).
- `scripts/analysis/grasp_labels.py`: `labels` (one npz + json shard per look, process pool, one core per worker),
  `physics` (per look: pinned CPU rehearsals, then one `warp_grips.run_batch` of segments x [nominal + 4 pessimistic
  draws], and `run_draw` on the CPU for every pair), `summary`, `physics-summary`.
- `scripts/analysis/grasp_rank_model.py`: a first ranking model (gradient-boosted trees on grip + item parameters).
- `tests/test_grasp_labels.py` (scene spread and view, the runtime's constants untouched).
- Paper cups are not labelled (the skill library grips them; the search plans shape-only picks).
- Installed in `~/roplay_agents/.venv-warp` (uv): scikit-learn 1.9.1 (BSD-3) with joblib (BSD-3), threadpoolctl
  (BSD-3), cloudpickle (BSD-3), narwhals (MIT). Shards are npz (no pyarrow).
- Versions: everything ran in `.venv-warp` (MuJoCo 4.1.0 on the CPU as well; the reference venv has 4.0.1).

**Pilot.** 200 generated scenes (demo_table and cube_right x seeds 0-99, one asked shape-only item each) + the 5
robot-day looks = 204 looks labelled, 0 errors, 28 min on 12 workers (5.3 core-hours).

| | count |
|---|---|
| stage-1 labels (grips x looks) | 340,848 (2,144 per round / generated look, 336 per box look) |
| stage-1 kept (through the exact checks) | 21,592 (6.3 %) |
| drop-outs | grasp IK 111,036; gripper 56,284; arm clear 44,299; waypoints 38,479; unseen 29,950; jump 12,675; gap 10,599; bin 7,691; ghost 7,108; exact unseen 1,098; fit 37 |
| stage-2 labels | 23,220: 21,592 on kept grips (16,686 pass, 77.3 %), 1,628 on refused ones (158 pass) |
| looks with at least one stage-2 pass | 190 / 204 |

- Stage 2 refuses kept grips mostly for **the reach out of the parked arm through unseen space** (3,407 of 4,906
  refusals), then "misses by" (192), then the reach passing 22-23 mm from something (the rest). This is the verdict
  the design said stage 1 can't see; the model below learns it from the grip's turn.
- Stage-1 refusals that stage 2 passes (negatives): bin 34/58 (stage 2 doesn't check the drop: not a false refusal),
  jump 32/72, gap 27/58, waypoints 45/244, grasp IK 16/704, arm clear 0/300, unseen 2/151, ghost 2/42. Stage 1 is
  conservative where it approximates (the chain-jump rule, the 2 cm field), which is its design; worth a look as a
  coverage loss (more grips for stage 2), not a safety issue.
- Per kind (stage-1 keep, stage-2 pass | kept): bottle 11.0 % / 78.6 %, can 5.1 % / 93.4 %, cube 2.6 % / 73.6 %,
  sock roll 3.8 % / 77.8 %, recorded looks ('thing') 6.7 % / 83.2 %.

**Timings (one core per worker, 12 workers on the 16-core desktop).**

| stage | median | p90 |
|---|---|---|
| stage 1 as the runtime runs it (lazy, top 12) | 2.1 s (93 k IK row-iterations) | 3.5 s |
| stage 1, full grid + exact checks on every kept grip | 8.9 s | 16.3 s |
| stage 2 (`_verify`) per grip | 0.56 s (mean 0.72) | 1.4 s |
| stage 2 per look (114 grips on average) | 74 s | 196 s |
| whole look | 87 s | 220 s |

**Physics hold labels and the agreement check.** 40 looks (the 5 robot-day looks + 35 generated), up to 4 grips each
that passed stage 2 (the hand's first + 3 random), each pinned through the full CPU rehearsal (pick + drop, gate,
unchanged physics): 151 grips, 141 reached a close and gave a segment. Each segment x [nominal + the 4 pessimistic
draws] = 705 (segment, draw) pairs, as one MuJoCo Warp batch per look (det 3), and every pair replayed on the CPU
(`run_draw`) as well. Plus one look (cube_right_1641) with 24 segments = 120 pairs in one batch.

| comparison (165 grips with a segment, both runs) | agree | disagreements |
|---|---|---|
| **Warp nominal vs the CPU rehearsal's own hold verdict** | **151 / 165 (91.5 %)** | Warp held / CPU lost 10, Warp lost / CPU held 4 |
| CPU replay nominal vs the CPU rehearsal | 163 / 165 (98.8 %) | 1 / 1 |
| Warp vs CPU replay, every (grip, draw) pair | 785 / 825 (95.2 %) | Warp held 425, CPU 415 |
| **"holds under all 5 draws": Warp vs CPU replay** | **162 / 165 (98.2 %)** | 1 / 2 |

- The CPU rehearsal held 89 of 165 (54 %): the twin's slips at lift on cans, bottles and sock rolls are the main loss
  (33 of the 141 generated-look grips; the 12-08 cans slip in 6 of their grips).
- **Honest read:** the Warp nominal label is not good enough on its own as a hold label (8.5 % disagree, leaning
  "held": the same bias the 12-07 bench saw on the real 12-05 slip, `r:side25@f1^12~`, which Warp again calls held
  here). The conservative label -- held under all five draws -- agrees 98 %, and the CPU replay of the recorded
  segment reproduces the rehearsal's verdict 98.8 %. Use the all-draws label for training, and the CPU replay
  (not Warp) wherever the nominal verdict alone matters.
- Recording the segments with the free-space legs kinematic (`ROPLAY_REHEARSAL_SPLIT=on`, 48 grips): the same hold
  verdict in 44 of 45 and identical replays under all 5 draws in 45 / 45, but only ~9 % faster (3.7 vs 4.1 s
  median per grip): the rehearsal's time is the planning, not the reach's physics.

**Physics timings.**

| | rate |
|---|---|
| CPU pinned rehearsal (records the segment) | 4.8 s median per grip (one core) |
| CPU replay `run_draw` | 4.7 pairs / s per core (0.21 s a pair) |
| Warp, one look's batch alone (120 worlds, 5,235 steps) | 2.8 worlds / s (42.7 s; 4.4 ms / step) |
| Warp, per-look batches (median 20 worlds) with 6 processes sharing the GPU | 0.12 worlds / s |
| Warp, 3,360 worlds of one look (12-07 bench, `mujoco_warp_5090.md`) | 44 worlds / s |

**Warp only pays in batches of thousands of worlds from one scene** (one model structure: `run_batch` can't mix
scenes). A look gives ~25-100 stage-2-passing grips, so 5 draws make 100-500 worlds: below break-even, slower than
one CPU core. For hold labels at scale either (a) run the CPU replay on a CPU farm (16 cores ~ 75 pairs / s), or
(b) make Warp worlds from many grips x a draw grid of 20-50 draws per look (3-5 k worlds: the regime where it was
7x one core), or (c) batch across scenes by putting the scene's geometry fields (body_pos, geom_size, geom_pos,
geom_rbound / aabb, item mass) into `BATCHED` for scenes of the same item count. The recording, not the replay, is
the cost either way.

**First ranking model (optional item).** Gradient-boosted trees (`HistGradientBoostingClassifier`, 300 rounds),
inputs = grip parameters + item parameters only (no scene crops), target = kept by stage 1 AND passes stage 2.
Split by look: 150 generated looks train (251 k grips), 50 generated + the 5 robot-day looks held out (91 k grips).
Fit 2.4 s; 3.7 us per grip to score (2,144 grips: ~8 ms, numpy-sized for the Thor).

| held-out (50 looks with a pass) | today's hand order | model |
|---|---|---|
| AUC (pass vs not) | 0.45 (the pre-IK hand score) | **0.96** |
| grips walked (best first, pre-IK) before the first pass, median / mean | 56.5 / 132 | **1 / 8.6** |
| ... before the 12th pass (stage 2's top K), median / mean | 270 / 432 | **16 / 32** |
| looks whose 12 first passes are inside one lazy chunk (256) | 20 / 43 | **42 / 43** |
| stage-2 `_verify` calls before the first pass, mean (median 1 both) | 1.54 | **1.14** (earlier in 9 looks, later in 2) |
| stage-2 time before the first pass, mean | 1.30 s | **0.87 s** |

- The robot-day looks (held out, none of their kind in training: their kind is 'thing'): the can at 69 cm, first
  pass at grip 414 -> 1, the 12th at 609 -> 20; the can at 79 cm 52 -> 1, 627 -> 17; cube_left 55 -> 16; the
  cube_1205 first pass the same (3 -> 2), its stage 2 4.1 s -> 0.5 s.
- What it leans on (permutation importance): the turn as the arm sees it (mirrored for the left arm), the tilt,
  the finger direction, the item's side of the robot. That is the arm's comfortable approach band, which the hand
  score doesn't encode (it orders by clearance, tilt and height only and lets the IK find out).
- Caveats: the hand order compared here is the full grid's (the runtime's lazy top 12 are a subset of the same
  order); stage-2 labels exist only where stage 1 kept the grip, so "first pass" means the first grip that survives
  both stages. The tables are only two (demo_table, cube_right) with their fixed start poses: a third table or start
  pose is the next held-out test. Not wired into the runtime.

**Full-run cost (the design's 20 k scenes), from these rates.**
- Stage-1 + stage-2 labels as built here (full grid, stage 2 on every kept grip): 93.5 core-s per look ->
  **~520 core-hours**: ~37 h on this desktop (14 workers), ~8 h on a 64-core box. Stage 2 is 88 % of it; capping
  stage 2 at ~30 grips per look (hand top 12 + a random sample) brings it to ~30 core-s per look, ~170 core-hours.
- Stage-1 labels alone: 8.9 core-s per look -> ~50 core-hours.
- Physics labels (the design's ~200 k grips): recording 200 k x 4.8 s = **~270 core-hours** (pinned CPU
  rehearsals; the dominant cost), + replays 200 k x 5 draws / 4.7 per s = ~60 core-hours on CPUs (or Warp at ~44
  worlds / s with big per-look draw grids: ~6 GPU-hours, but it doesn't remove the recording). ~330 core-hours in all.
- Total as designed: ~520 (labels) + ~330 (physics) = **~850 core-hours** (~2.5 days on this desktop alone; a
  night on ~100 cores). With the capped stage 2: ~500 core-hours.

**Next.**
1. Cheaper physics recording: start the segment from the planned pre-grasp state (the arm set kinematically, the
   approach + close + lift + carry physics) instead of a whole pinned rehearsal; the split test shows the reach's
   physics isn't the cost, the re-planning is -- reuse stage 2's solved poses instead of planning again.
2. Batch Warp across grips x a draw grid per look (or across scenes with batched geometry) to get into the 1-5 k
   world regime; keep the CPU replay as the reference for marginal grips.
3. A third table / start pose as the held-out test of the ranking model; add the design's scene crops (distance
   field + unseen-space grid) to the model and the hold head on the all-draws label.
4. Look at stage 1's conservative refusals (jump, gap, waypoints: 104 of 374 sampled pass stage 2) as lost coverage.
5. Then, behind a flag: the model's order in `GraspSearch.propose`'s pre-IK sort (nothing skipped; the hand score
   as the fallback), measured on the realistic bench and the Thor.
6. Pinning a grip by name (`SimSkills.only_grip = "r:topbv45"`, the name path of a real-run replay) found no grip
   for 7 of 176 stage-2-passing grips ("grip ... isn't available": `l:topbv45~`, `r:side60@+10^32`, `l:top@202`,
   `r:side40^38~`, ...). The real run now replays the rehearsed geometry (`RehearsedGrip`), so the name path is the
   fallback, but it is worth a check (not changed here; those grips have no physics label).

Results (not committed, on rlwrld-8): `~/roplay_agents/grasp/out/glab/run1` (shards, labels.log, physics/,
physics_split/, model.json), `out/glab/t0/physics_big`.
