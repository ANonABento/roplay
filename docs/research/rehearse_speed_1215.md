# Rehearsal speed 12-15: the same IK asked twice is answered once

Branch `rehearsal-speed`, from `rehearsal-phase-gap` (g2-runtime ffa16c4 + the gap by phase). Twin and Mac only for
the measurements below: **the Thor dropped off the network** (10.42.1.101 unreachable from the Mac from ~19:00 on
12-14, ping and ssh time out) right after the first look at its 12-15 receipts, so the Thor profile and Thor timings the
brief asked for could not be taken (section 5 has the exact commands for when it is back). Nothing touched the robot.
No gate, gap, margin, check or ranking changed. Earlier speed work this builds on and does not redo:
`rehearsal_speed.md` (look memo, workers, reduced QP, near pairs, line reuse), `rehearse_speed_1212.md` (RRT pose
check, batched restarts, clearance early-outs, finger profile).

## Summary

- **Every decision is the same, bit for bit.** Verdict, reason, hits, grip, drop spot, tries, every gate clearance
  per stage, sim time, grips tried, grip geometry, slip risk and the **hash of the whole recorded twin trajectory**:
  - 69/69 scorecard L2 rehearsals (both arms, 3 tries), base vs this branch, paired (`ab_v2_sc`, section 3);
  - 8 looks as the voice session runs them (right arm, then left; 1.5 rad/s cap; record on), memo on vs
    off: the 12-15 can look (`eyes/20261215_062131`), the 12-15 yellow-ball look and its mirror, two 12-14 a1 looks,
    and three 3-try scorecard looks;
  - the scorecard (quick, l2 + agree, operator-only 1.5 rad/s, same data and reach maps as the gap-by-phase run):
    **0 flips, merge rule passes** (`results/scorecard/diff_phasegap_new_3f6283a_op_vs_rspeed1215_01749cd_op.md`).
- **Two exact memos, both on by default (`$ROPLAY_IK_MEMO=0`: both off, the computation before):**
  1. `ArmIK.solve` answers a solve it was asked before (the solve is a pure function of the solver's whole state --
     every qpos, the model's geometry and collision filters -- what the hand holds, its make-up and its arguments; its
     restarts draw from a fixed seed and it restores the state at the end). Shared by the tries of a look.
  2. `ArmChain.ik` (the grasp search's batched IK) answers rows it solved before on this look; each row is its own
     solve when the batch has one torso pose (checked: 19 842 repeated rows, 0 differ). Batches over several torso
     poses (a lean) are solved whole as before.
- **Where it pays (Mac, paired, the same decisions):**
  - the real 12-15 looks whose bin drop walks the low and mid levels before the opening (the drop's straight spots
    are checked again among the turned ones, and the carry point over the bin is the same IK at every level): the
    12-15 can look (obj_6) **7.9 -> 6.4 s (-19 %)**, its drop planning 4.1 -> 2.9 s;
  - multi-try rehearsals (a second and third grip re-solve most of stage 1's rows and re-check much of the first
    try's shortlist): **-11 %** over the scorecard set's 21;
  - all 69 scorecard rehearsals: **-7.5 %**; single tries -3.7 % (stage 1's rows hardly repeat within one try: 120 of
    11 842); looks whose first arm refuses at once: within noise.
- **Not reached: the brief's structural 2x.** Section 4 says why each option was dropped or left for the robot.

## 1. Where the time goes (Mac profile; the Thor's split from its receipts)

The 12-15 Thor receipts (`/data/roplay/a4/picks/20261215_*`), voice session, right arm first:

| look / item | tries | plan s | rest s | total s | verdict |
|---|---|---|---|---|---|
| 061403 obj_4 | 1 | 4.06 | 7.12 | 11.18 | PASS r:side10@+20^12~ |
| 062117 obj_7 | 1 | 3.52 | 7.47 | 10.99 | PASS |
| 080549 obj_3 | 1 | 5.95 | 8.55 | 14.50 | PASS |
| 082252 obj_4 | 1 | 6.62 | 9.12 | 15.75 | PASS |
| 082402 obj_6 | 1 | 4.53 | 8.67 | 13.20 | PASS r:topa |
| 062207 obj_6 | 2 | 7.85 | 13.45 | 21.31 | PASS r:side60@f3^48~ |
| 080842 obj_5 | 3 | 18.57 | 17.45 | 36.02 | FAIL (last run, left arm) |
| 080946 obj_4 | 3 | 21.12 | 28.20 | 49.31 | FAIL (last run, left arm) |

(`plan` = the pick's grip planner, `gp.plan`; `rest` = everything else: the twin's physics, the grab's lines and the
**whole drop planning**, which `plan_s` does not count.) The receipts keep only the last arm run's timing: a refusal
by both arms waited for the right arm's run too.

cProfile of the same 12-15 can look (obj_6, `eyes/20261215_062131`) on the Mac, one try (no grip prior here), 17.1 s
under the profiler, 11.3 s without:

| part | s (profiled) | note |
|---|---|---|
| drop planning (`_release_at`'s `plan_with` x5, 29 shortlist checks) | 8.1 | low level: 12 checks, mid: 12, opening: 3 |
| - of which checks repeated exactly (straight spots again among the turned ones; the carry point at every level) | ~3 | IK solves with 6 restarts each, failing |
| arm IK (`ArmIK.solve`, 412 calls), everywhere | 8.6 | |
| pick planning (`gp.plan`: grasp search stage 1 + 2 checks) | 2.6 | stage 1 batched IK 1.0 |
| physics + gate (`stream` -> `servo` -> `mj_step` 2.2 + gate 1.1) | 4.1 | sequential |
| grab (reach, lines, close, lift) | 2.7 | |
| setup (twin, planner, unseen space once per look) | 0.6 | |

On the mat's single-try coke can (L05_00, 15.7 s profiled): stage 1 5.2 s (its batched IK 3.7 s, of which the drop
over the bin 1.9 s), drop planning 3.9 s, physics 7.7 s (`mj_step` 4.2 s), `reach_while_leaning` 2.8 s.

Exact repeats measured: `ArmIK.solve` 36 of 961 calls on three real looks but **19 % of the IK time** (the repeats
are failing solves that run all their restarts); stage 1's rows 34 % repeated over two 3-try rehearsals (23 s of
batched IK), 1 % within a single try.

## 2. The changes

1. **`ArmIK.solve` memo** (`roplay/motion/ik.py`; commit 0626675). Key: sha1 of the solver's qpos and mocap, the
   model's geom sizes / poses / bounding radii / collision filters, body poses, joint ranges, the target, then the
   frame, seed, ignore list, iterations, posture, natural flag, what the hand holds, restarts, elbow switch, the QP
   path, and the solver's make-up (arm, joints, torso joints, collisions on/off, free joints, safe ranges, speed cap).
   A hit returns a copy (callers edit their answers). The memo is per solver, or the look's when `rehearse(memo=)`
   has one (`memo["ik"]`: every try's solvers, their collision-free twins and lean solvers). Cleared at 2048 entries.
   Side effects a hit skips: none the result depends on (the solve restores the solver's state; its collision-pair
   cache and near-pair epochs are exact by design, `rehearsal_speed.md` 12-11).
2. **`ArmChain.ik` row memo** (`roplay/motion/grasp_search.py`; commit 01749cd). Key per row: the chain's make-up
   (kinematics, safe ranges, wrist rules), iterations, elbow flag, the torso pose, and the row's target position,
   rotation, start and preferred shape. Seen rows are copied in, the rest solved as one smaller batch. Only with one
   torso pose for the batch: with several, `ArmChain.frames` broadcasts the root for a batch whose live rows share a
   pose and rounds it per pose otherwise, so a row's last bits could depend on its batch. `rehearse` gives the
   look's memo (`memo["chain_ik"]`) to the grasp search. Cleared at 200 000 rows. `IK_WORK` (the receipt's
   `search.ik_work`) counts only rows really solved.

Tests: `tests/test_rehearse_speed_1215.py` (a hit is the very solve and leaves the state as a solve does; the key
changes with the state, the arm, the holding, the touch list, a seed and the model's geometry; the row memo gives
each row the very numbers the whole batch gives, rows seen in another batch and order, and a multi-torso batch is
solved whole). Passing: `test_ik`, `test_grasp_search`, `test_rehearse_speed_1212`, `test_rehearsed_grip`.

## 3. Decisions and times (Mac)

**Scorecard L2 set, paired** (`scripts/rehearse_ab.py`'s method with the whole trajectory hashed too: every
`rehearse_grips` of the 20 quick capture looks' key items, both arms, 3 tries, workers off, a fresh process per run, an
export of `rehearsal-phase-gap` against an export of this branch, the two runs of a case next to each other, 3 at a
time under the sweep lock; the Mac shared, load 4-11):

| | n | before s | after s | change |
|---|---|---|---|---|
| all | 69 | 787.5 | 728.3 | **-7.5 %** (median ratio 0.974) |
| one try | 48 | 373.7 | 359.8 | -3.7 % |
| two or more tries | 21 | 413.8 | 368.5 | **-11.0 %** |

**69/69 identical** (every field above and the trajectory hash). By kind (sum s): coke can 241 -> 218 (-9 %), paper
cup 142 -> 129 (-9 %), clear bottle 114 -> 106 (-7 %), yellow ball 87 -> 78 (-10 %), white ball 21 -> 17, rubiks cube
-3 %, black sock -1 %, the rest within 2-7 % of 2-18 s.

**Real looks as the session runs them** (`scripts/rehearse_looks_ab.py`, right arm then left, 1.5 rad/s, record on, a
warm process, memo off / on interleaved twice, the Mac quiet; s):

| look | before | after | identical |
|---|---|---|---|
| 12-15 can look `062131` obj_6 (1 try) | 7.98, 7.84 | **6.52, 6.22** (-19 %) | yes |
| 12-15 yellow ball `082528` obj_5 (right refuses, left passes) | 8.21, 8.32 | 8.08, 8.33 | yes |
| its mirror (right arm) | 5.76, 5.86 | 5.39, 5.78 | yes |
| 12-14 a1 `162708` obj_5 (right refuses, left passes) | 8.88, 8.65 | 8.85, 8.71 | yes |
| 12-14 a1 `162723` obj_5 | 4.49, 4.78 | 4.66, 4.56 | yes |
| mat L03_00 coke can (3 tries, both arms, refused) | 20.4, 28.7 | 23.5, 26.5 | yes |
| mat L07_00 clear bottle (3 tries, passes) | 35.6, 39.4 | 29.6, 30.8 | yes |
| mat L08_00 coke can (3 tries, refused) | 26.4, 27.8 | 23.7, 15.8 | yes |

(The 3-try rows ran under load 6-11; their spread is the Mac's, the direction held in each pair but one.)

The table's runs used a scratch driver with `PYTHONPATH` set to this checkout (this branch's code). Re-run 12-15 with
`scripts/rehearse_looks_ab.py` after pinning it to its own checkout (it printed `roplay from <this worktree>`; before
the pin a bare run imported the venv's editable install, another checkout): the same 8 looks, memo off / on, **8/8
identical** hashes (the 5 session-order looks twice each). Times in that re-run (load 6-9): can look 10.45, 11.87 ->
9.50, 6.42 s; the rest within noise.

**Scorecard** (`scripts/scorecard.py run --quick --levels l2,agree`, `ROPLAY_OPERATOR_ONLY=1`, the export's data = the
gap-by-phase run's, so the machine state `+ca8d1427` is the same): `rspeed1215_01749cd_op` against
`phasegap_new_3f6283a_op` (the base's own run): **0 flips at l2 and agree, no kind worse or better, merge rule
passes.** Its `rehearse_s` medians are 2-3 s higher than the base run's: the two runs were made at different hours of a
shared Mac (times are reported, never flagged); the paired table above is the measure.

## 4. What was looked at and not done

- **Workers on the Thor** (`ROPLAY_REHEARSAL_PAR`, already in the code; auto = off on aarch64). The only structural
  lever left for a clean single try (shortlist checks ahead, the next try ahead). Off there for a reason this pass
  could not settle without the robot: the voice process holds CUDA (STT) and many threads, and a fork from it was
  never checked; the 3 pinned cores are shared with gdk_service. Section 5 has the measurement to make.
- **Coarser physics stepping.** Not provably the same: the twin's contact solve (noslip) and the gate's per-step
  touch check change with the step.
- **Reusing the built twin between tries.** 0.1-0.2 s per try (setup is 0.6 s with the unseen space, which the look
  memo already keeps).
- **Reusing the rehearsal's plan for the real pick.** The real pick already runs only the rehearsed geometry
  (`only=RehearsedGrip`: stage 2's check of that one grip, from the live joints); skipping that check would drop the
  real arm's own plan check. Not done.
- **GPU (MJX / Warp, or stage 1 in torch).** Different floating-point answers; Warp is slower than CPU at this pair
  count (`mujoco_warp_5090.md`).
- **The session's arm order** (right, then left on a refusal) and the drop's level order: decisions, not touched.

## 5. On the Thor (to do when it is reachable)

Not measured: the Thor was unreachable for the rest of the session. What to run (twin only, nothing moves, never
during a session; ~/roplay_git untouched):

```
# on the Mac: this branch's code to a scratch dir on the Thor
git archive rehearsal-speed | ssh -i ~/.ssh/id_ed25519_personal agi@10.42.1.101 'mkdir -p /tmp/rspeed/code && tar -x -C /tmp/rspeed/code'
# on the Thor: data and model from the checkout (read only), a scratch ROPLAY_DATA with the grip log copied in
cd /tmp/rspeed/code && ln -s ~/roplay_git/third_party third_party && mv data data_git && ln -s ~/roplay_git/data data
mkdir -p /tmp/rspeed/data/a3 && cp /data/roplay/a3/grips.jsonl /tmp/rspeed/data/a3/
# the 12-15 tucked start pose as a json file (tucked.txt line 2) -> /tmp/rspeed/tucked.json
for m in 0 1 0 1; do ROPLAY_IK_MEMO=$m ROPLAY_DATA=/tmp/rspeed/data ROPLAY_REHEARSAL_PAR=0 taskset -c 11-13 nice -n 0 \
  /data/roplay/brain-venv/bin/python scripts/rehearse_looks_ab.py --picks /data/roplay/a4/picks \
  --joints /tmp/rspeed/tucked.json --out /tmp/rspeed/ab.jsonl --label m$m --warm; done
```

Expect, from the Mac shares: -15-20 % on the 12-15 can looks whose drop walks the low and mid levels (the
060xx-082xx single tries: ~2-3 s of their 11-16 s), ~-10 % on the 2-3 try refusals (their 25-49 s), ~0 on the rest.

Two more things to measure there, not changed here:
- **`ROPLAY_REHEARSAL_PAR=1`** (one worker; off by default on aarch64): the same loop with it set, and in a
  separate python that first initialises CUDA (torch) and starts a few threads, then rehearses with a worker, to see
  that a fork from a process like the voice process comes back (`timing.workers.lost` = 0) and how much it costs
  gdk_service (its servo gaps) while it runs. Only then turn it on in live.sh.
- **BLAS threads**: the same loop with `OPENBLAS_NUM_THREADS=1` (live.sh sets none): on 3 pinned cores a BLAS
  pool sized for the whole Thor can only hurt.
