# Ping pong 12-22: faster stroke planning (pp-learnplan)

Branch `pp-learnplan-1222` (from g2-runtime cff5004f). Twin and recorded jobs only; no robot, no robot-path default
changed. Evidence: `results/pp_1222/pp-learnplan/` (summary.json, the pose net and its training report).

## Summary

- **What planning latency is worth (twin, today's robot settings).** Cap 2.0, acc 22, link 1.5, measured eye /
  view / placement, gentle + DM, 8 seeds x 2 shot kinds x 30 balls, paired, full planner, only the plan budget
  changed: **80 ms (today's Thor p90) 17.7 % -> 15 ms 35.2 % (+17.5 points, SE 2.4, n = 16)**. Gentle +20.8 (SE 3.7),
  DM +14.2 (SE 2.9). 0 faults either way. This differs from pp9 (12-17, cap 1.5, 50 vs 90 ms:
  -0.2, SE 2.5); cap 1.5 was not re-run here.
- **Where the plan time went** (recorded jobs, Mac, one process): the exact contact poses (mink IK, up to 12 a plan)
  and `check_plan`. ~93 % of the IK solves were for options whose stroke then failed "run-up: not enough time" /
  "chain: no time to stage" -- the 48 % miss class is the planner discovering, one IK at a time, that nothing fits.
- **The fast path** (`ROPLAY_RALLY_LEARNED_PLAN=1`, default off; `roplay/rally/lowcap_fast.py`): before the IK, each
  screened option's stroke is built from a **predicted exact pose** under loosened limits (vel x1.5, acc x3); options
  that can't fit even then get no IK. The rest go, in the planner's order, through the planner's own last step
  (`LowCapStroke._take`: IK, stroke at the plan's limits, `check_plan`, reach rule) -- unchanged. The predictor is a
  20 -> 128 -> 128 -> 7 numpy MLP (`roplay/rally/plan_pose.py`, 8 us a call) **distilled from the planner's own IK**
  (~119k solves, 3 twin seeds): held-out seed max-joint error p50 / p90 / p99 **0.006 / 0.017 / 0.039 rad** vs the library pose's
  0.18 / 0.43 / 0.71 (the library pose as the proxy lost 5 of 12 plans).
- **Plan time, same recorded jobs, interleaved (Mac, one process):** job p90 130 -> 37 ms (seed 2 gentle, loaded
  Mac), 39 -> 25-26 ms (seeds 2 / 7 DM); IK solves per job ~6x fewer. **Accepted-plan jobs gain little** (p90 36 -> 34,
  55 -> 48 ms): what is left is `check_plan` (~0.2 ms a 5 ms sample, unchanged by design), the screen, one or two
  IKs, and the pre-check's own stroke builds on moving-arm re-plans. **The 1-5 ms target is not met**; my estimate for
  the Thor (ratio to its measured 64-81 ms) is **p90 ~25-50 ms**, to be measured (section 5).
- **Plans lost by the pre-check:** 0 of 37 plans over 465 recorded jobs (seeds 2 gentle / 2 DM / 7 DM; seed 2 gentle
  with an earlier net trained on 2 seeds) at the default margins 1.5 / 3.0; 1 per DM seed at 1.15-1.3 / 1.5-2.0.
- **Twin returns with the fast path** (paired vs the full planner at 80 ms, 16 pairs, 480 balls a cell, 0 faults):
  same budget (80 ms) **-0.2 (SE 0.6)** -- no quality loss; at 45 ms **+7.5 (SE 2.5)**; at 25 ms **+12.3 (SE 1.4)**.
  The ideal (full planner at 15 ms) is +17.5.
- **Re-plan every frame** is worth +7.1 (SE 2.2) on top of the earlier first plan (+10.4, SE 2.0); re-plans from a
  moving arm work (688 accepted per 480 balls at 15 ms vs 39 at 80 ms).
- **Flag / defaults:** `ROPLAY_RALLY_LEARNED_PLAN=1` (default off; off is bit-identical to the base, checked per ball),
  `ROPLAY_RALLY_PLAN_POSE=<npz>|none` (default `results/pp_1222/pp-learnplan/pose_net.npz` when present). No default,
  safety rule or check changed. `check_plan` runs on every plan exactly as before.

## 1. The planner's inputs and outputs (as built)

`LowCapStroke._plan(ekf, now, lim, lead, bounced, state, t_go, pre)`:
1. `_candidates`: <= 14 contact points along the predictor's path (ball p, v, w at t_c) in the window FWD 15-62 cm in
   front of the shoulder, after the bounce, >= lead + MIN_LEAD_S ahead.
2. `_options` (screen, arm-state independent): per (contact, face of the swing library's 42), the library pose
   (trilinear lookup), its blade Jacobian, 2 push directions x 13 speeds, the spin-aware rubber + the return's flight
   -> landing; best landing row per (contact, face), ranked by score.
3. `_take` (arm-state dependent), top 12 in rank order: `_exact` (LibrarySolver: mink IK from the library pose, pulled
   toward the arm's posture, then the push re-chosen at that pose), `_build` (from the arm's state: stage at a
   backswing pose or one quintic run-up, ramp, cruise 30 ms either side of contact, quintic stop; chain variant
   first), `check_plan` (every 5 ms: joint limits, table / net gate with FAST_MARGIN, body gap; a stop from contact),
   reach rule. The first that passes is the plan (a SwingPlan of quintic / linear segments).

Re-plans (`refine`) call the same `_plan` from the arm's planned state at now + PLAN_LATENCY_S (a moving arm:
`_build`'s quintic-to-rest search), only while > REPLAN_UNTIL_S before contact and when the contact moved > 2.5 cm.

## 2. Profile (plan_phase_bench, recorded robot-path jobs, Mac one process)

Base, warm (55 jobs): job p50 / p90 10 / 92 ms; plan jobs 84 / 114, re-aim jobs 52 / 88. Phase p90: IK 40, check
body 22 + gate 10 + rest 4, rubber 13, screen 9, build 9. Notes per plan job: ~45 options built and refused for
time, ~1 accepted. The fast path's run (same stage, its own jobs, the Mac less loaded): job p50 / p90 3.7 / 36, plan
jobs 35 / 45; IK p90 8, check 15, build 6 (slowest 10 % of jobs: build 18, check body 20 -- the pre-check on moving-arm
re-plans and the full check of the plan). Absolute Mac numbers varied ~2.5x with other agents' load; the interleaved
replay (plan_fast_check.py: the planner and the fast path on the same job, back to back) is the fair comparison.

## 3. What was tried

| option | result |
|---|---|
| prune by the library pose (no learning) | lost 5 / 3 / 1 / 0 of 12 plans at margins 1.1/1.3, 1.2/1.6, 1.3/2.0, 2.0/5.0; at 2.0/5.0 little time saved |
| **(a) distillation: pose net + pre-check** | kept; 0 lost at 1.5 / 3.0 on 3 seeds' jobs; time above |
| two-stage worker (fast answer at a short budget, planner fallback at the long one) | built, then removed: without a learned *ranker* nothing needs a fallback, and a fallback on "nothing fits" (the majority) would put most jobs back on the long budget |
| learned screen ranker / dense table (b) | not built: the screen is ~5-10 % of a job after the pre-check; check_plan and the remaining IK dominate |
| batched GPU scoring (c) | not built: the remaining time is MuJoCo FK / IK / geom distance per pose, sequential per option |

## 4. Twin returns

Setup: `scripts/rally_eval.py --mode lowcap` with run 8's Bsleeve stance / chain / grip, `--acc 22 --link-limit 1.5
--real-eye fixed --eye-noise real_1216 --head fixed --head-yaw -0.21 --head-lens vendor --place-err 0.028 2.2
--belief-err 0.0065 0.6 --arm-response fast --lag-comp lead --table-watch window --correct-partial 0.6 0.35`, cap 2.0,
`--plan-async <budget>` (fixed: the job is applied budget s after it was asked; deterministic), seeds 2 7 11 13 17 19 23
29 x gentle / DM x 30 balls. Runs on the Mac and the 5090 desktop give identical results (checked per ball).

Paired per (seed, shot kind), n = 16 pairs (480 balls a cell), mean difference of the return rate +- SE:

| cell | what | returns | vs full planner @ 80 ms | gentle | DM | faults | min table clear |
|---|---|---|---|---|---|---|---|
| b80 | full planner, budget 80 ms (today's Thor p90) | 17.7 % | - | - | - | 0 | 0.166 m |
| fastB80 | fast path, 80 ms (quality at equal budget) | 17.5 % | **-0.2 (SE 0.6)** | -0.4 | 0.0 | 0 | 0.166 |
| fastB45 | fast path, 45 ms (pessimistic Thor estimate) | 25.2 % | **+7.5 (SE 2.5)** | +7.9 | +7.1 | 0 | 0.162 |
| fastB25 | fast path, 25 ms (optimistic Thor estimate) | 30.0 % | **+12.3 (SE 1.4)** | +12.5 | +12.1 | 0 | 0.151 |
| b15u80 | full planner, first plan 15 ms, re-plans / re-aims 80 ms | 28.1 % | +10.4 (SE 2.0) | +10.0 | +10.8 | 0 | 0.149 |
| b15 | full planner, 15 ms (what latency is worth) | 35.2 % | +17.5 (SE 2.4) | +20.8 | +14.2 | 0 | 0.134 |
| fastA80 / fastA25 | superseded margins 1.15 / 1.5 | 15.8 / 28.5 % | -1.9 (SE 1.4) / +10.8 (SE 2.3) | | | 0 | |

fastB25 vs b15 (the same budget class, the fast path's losses + 10 ms): -5.2 (SE 1.7). Default off: the flag-off code
gives the base run's result per ball, decision for decision (seed 2 gentle, 80 ms). The table rule (12 cm) held in every
cell; the closest pass gets nearer as re-plans get more frequent (0.166 -> 0.134 m at 15 ms).

### Re-plan every frame, and from a moving arm

Splitting b15 into its two parts: **planning the first stroke 65 ms earlier is +10.4 (SE 2.0); re-planning / re-aiming
at every frame (15 ms jobs, the worker free before the next 33 ms frame) instead of every ~80 ms adds +7.1 (SE 2.2)**
(gentle +10.8, DM +3.3). Re-plans start from the arm's planned state at that moment (a moving arm: `_build`'s quintic
to rest at the backswing pose, or one quintic straight into the cruise) and that works: accepted re-plans per 480 balls
39 (80 ms) -> 113 (first plan fast) -> 688 (every frame), refused for run-up 216 -> 521 -> 1225 (counts from the runs'
top-12 planner notes: lower bounds). The fast path's own cells re-plan less than b15 only because their jobs take
longer (25-45 ms budget: every other frame).

## 5. What to check on the robot

1. `ROPLAY_RALLY_LEARNED_PLAN=1 python scripts/play_rally_robot.py budget ...` (no motion): plan p90 with the fast path
   on the Thor, pool 0 / 2 / 3. The setup summary's `fast_plan` says whether the pose net loaded.
2. Shadow (R3) with the flag and `--plan-budget` = that p90 rounded up: 0 faults, `plan_ms_p90` under the budget,
   the planner's notes (`fast: no option fits in time (pre-check)` vs plans).
3. The pose net was trained on twin tables / the twin's library (stand-off 0.764, Bsleeve mount): on the robot's own
   library it should hold (inputs are base-frame targets + the library pose), but a different mount / ready pose needs
   `scripts/analysis/plan_pose_data.py` + `plan_pose_train.py` re-run (~10 min) -- or set `ROPLAY_RALLY_PLAN_POSE=none`
   (library pose, wide margins 2.0 / 5.0).

## 6. Open issues

- The goal of ~1-5 ms is not reached. The floor of an accepted plan is `check_plan` (100-200 samples x ~0.2 ms on the
  Mac); it stays untouched here. Next steps in order: run the fast path with the existing pool (`--plan-procs`, check
  samples split over 3 processes); vectorise `_build`'s moving-arm quintic search (the pre-check's tail); a numba /
  batched FK for check_plan's gate (needs a safety review: it is the plan check).
- Pre-check losses are measured on 3 seeds' recorded jobs only; the twin's paired runs can't isolate them (runs
  diverge chaotically after the first different choice).
- The per-session swing library depends on the table bucket: a new table pose builds a new library (5-8 min); the
  pose net takes the library pose as an input, so it doesn't need rebuilding per table.
