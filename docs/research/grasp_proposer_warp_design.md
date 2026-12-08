# Offline Warp grasp proposer (design only, 12-08)

**Design note, nothing built.** Follows the two-stage grasp search (`roplay/motion/grasp_search.py`,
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
