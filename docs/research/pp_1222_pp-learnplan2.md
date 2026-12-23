# Ping pong 12-22: plan time, round 2 (pp-learnplan2)

Branch `pp-learnplan2` (from g2-runtime d1d2a960). Twin and recorded jobs only; no robot. Evidence:
`results/pp_1222/pp-learnplan2/` (summary.json, bench/*.json: every timing run below with its per-phase table).

## Report

**Goal (plan p90 5-10 ms on a Thor-like 3-core CPU) not met.** On the Spark (3 X925 cores, `taskset`, the budget
stage's recorded robot-path jobs) all plan jobs' p90 goes **32-36 → 18-20 ms**; jobs ending in a plan **40-45 → 20-23
ms**. Thor estimate (Thor/Spark ratio 2.2-2.7, from today's 81 ms Thor p90 vs 29.7 ms here for the same planner):
**~40-50 ms, from 81**. Unmeasured on the Thor: the commands are in section 3. Plan choices and safety verdicts are
unchanged: same outcome, bit for bit, on every recorded job, and 0 / 122,200 body-verdict mismatches. The default path
(flags off) is bit-identical to d1d2a960 on 9 twin seed-runs (270 balls, every per-seed field).

What changed (all default off except the bit-identical rewrites):
1. **`ROPLAY_CHECK_FAST=1`** (`roplay/rally/swing_check.py`, off). This runs `check_plan`'s sample loop with the same
   answer, 3.2-3.6× faster (per check p50 / p90 6.6 / 11.7 → 2.0 / 3.3 ms).
   - Body rule: a numba bounding-sphere cull with 0.1 mm slack. Anything near `need` goes to the original
     `Rally.body_gap`.
   - Gate: its corner math is batched per 32 samples with ±1e-9 m bounds. `SafetyGate.pose` runs exactly on any sample
     the bounds can't clear, and on the worst-sample candidates.
   - No margin or rule changed.
2. **Bit-identical rewrites (always on).** The `_build` moving-arm quintic search (2.1 → 0.28 ms), the chain stroke's
   per-joint quintics, and `Staggered.peaks` (114 → 38 µs) are vectorised (`roplay/rally/lowcap_rest.py`). Every
   value is pinned against the old loops (tests).
3. **Fast path on the pool** (`lowcap_fast._pooled`, under the existing flag): every option is pre-checked first, then
   the survivors go through `_take` on the pool. **`ROPLAY_POOL_TAKE=1`** (`plan_pool_take.py`, off) sends a whole
   option to each process. It gives the same plans but no p90 gain (19.5 → 21.0 ms; p99 38 → 31), so it stays off.
4. `rally_eval --robot-motion` (the play stages' cmdtime + acc clip in the twin). The bench gained `--ab
   check_fast|learned|pool_take` and `--equiv N`. `swing_check.warm()` runs in `_warm_jit` when the flag is on.

**Twin: latency is worth a lot at cap 1.5 too** (8 seeds × gentle / DM × 30, `--robot-motion`, paired with 90 ms):

| budget | cap 1.5 | cap 2.0 |
|---|---|---|
| 90 ms (today) | 13.1 % | 12.3 % |
| 45 ms | **+9.6 (SE 1.8)** | **+8.5 (SE 2.0)** |
| 25 ms | +15.2 (SE 2.4) | +13.9 (SE 2.1) |
| 15 ms | +15.6 (SE 2.1) | +20.4 (SE 2.9) |

- No faults in any cell. pp9's "no cost to 90 ms at cap 1.5" does not hold under this protocol.
- cmdtime + the acceleration clip are neutral at cap 2.0 within noise: -2.1 (SE 1.8, n 16) vs off, at 90 ms.

**Proposal:** turn on `ROPLAY_RALLY_LEARNED_PLAN=1 ROPLAY_CHECK_FAST=1` for the R3 shadow and later stages, after the
Thor budget run below confirms p90. In the twin, cutting the budget from 90 to 45 ms is +8.5 to +9.6 points.

**Defaults changed:** none. The vectorised rewrites run on the default path but give the same bits (tests; twin
seed-runs above). New flags: `ROPLAY_CHECK_FAST`, `ROPLAY_POOL_TAKE` (both off).

**Not done / open:**
- 5-10 ms. What is left at p90 (Spark, slowest 10 % of jobs): check ~9 ms (MuJoCo FK 7 µs a sample, limits, `plan.at`),
  IK ~6, the screen's ball physics ~7, build ~3.
- Re-aim / re-plan jobs (p90 ~22 ms) are now as slow as the plans.
- The next levers are an own batched arm FK (verdicts via the same bounds + exact fallback), a learned IK warm start
  (changes plans: needs a twin check), and a smaller screen.

# Details

## 1. Timing (Spark, cores 16-18 = 3 × X925, `ROPLAY_WIDEN_CPUS=0`, plan_phase_bench, shadow 6 points seed 2, warm)

All jobs p90 / jobs ending in a plan p90 (ms). "old" = d1d2a960; A / B = the same jobs, alternate passes.

| pool | old full | old fast | new fast, check off | new fast + CHECK_FAST | new full + CHECK_FAST |
|---|---|---|---|---|---|
| 0 | - | 32.2 / 40.1 | 28.1 / 33.3 | **19.7-20.2 / 23.1-23.4** | 26.4 / 30.0 |
| 2 | - | 27.9 / 38.8 | 24.2 / 32.0 | 20.1 / 23.7 | - |
| 3 | 29.7 / 39.6 | 36.4 / 44.7 | 28.4 / 33.0 | **18.0-19.8 / 20.3-22.1** | 21.5-22.8 / 21.8-22.7 |

- Outcomes per job: check_fast A/B 53/53 bit-identical (×3 runs), pool_take 53/53 and 62/62 (seed 7). For
  learned A/B, 53/54 jobs match: the fast path's own pre-check accounts for the one difference.
- `--equiv 4`: 39/39 checked plans give the same GateResult field for field. 122,200 body verdicts (every sample, 4
  perturbed copies, needs at 0.01 and at the sample's exact gap ±1e-12) have 0 mismatches.
- Tests on the Mac and on ARM Linux:
  - `test_rally_check_fast.py`: 3,000 random poses × 8 needs, and 360 random swings against moving tables (every rule hit, 146 passes with the
    paddle over the table);
  - `test_rally_lowcap_rest.py`: 4,000 + 2,000 random cases;
  - `test_rally_plan_pool_take.py`;
  - `test_rally_plan_learned.py` (pooled path).

## 2. Twin protocol

pp-learnplan's run.sh (Bsleeve run 8, acc 22, link 1.5, real eye / view / placement, `--plan-async` fixed) plus
`--robot-motion`. Seeds 2 7 11 13 ran on the 5090 desktop and seeds 17 19 23 29 on the Spark, so each pair ran on one
machine. Per-cell data is in summary.json.

## 3. Thor: measure, then set the budget

On the Thor in `~/roplay_src` at this branch, robot idle, no motion:
```
export OMP_NUM_THREADS=1
# same recorded jobs, A/B (no sensors): flag off vs on, and the pool sizes
ROPLAY_RALLY_LEARNED_PLAN=1 python scripts/analysis/plan_phase_bench.py --points 6 --reps 5 --procs 0 --ab check_fast --equiv 2 --out out/lp2_cf_p0.json
ROPLAY_RALLY_LEARNED_PLAN=1 python scripts/analysis/plan_phase_bench.py --points 6 --reps 5 --procs 3 --ab check_fast --out out/lp2_cf_p3.json
ROPLAY_CHECK_FAST=1 python scripts/analysis/plan_phase_bench.py --points 6 --reps 5 --procs 3 --ab learned --out out/lp2_learn_p3.json
# under full load (tracker + watch + 100 Hz loop on the real sensors), one window per pool size
ROPLAY_RALLY_LEARNED_PLAN=1 ROPLAY_CHECK_FAST=1 python scripts/play_rally_robot.py budget --plan-procs 0,2,3 --loop-rt 1 --secs 30 --session latest
python scripts/play_rally_robot.py budget --plan-procs 3 --loop-rt 1 --secs 30 --session latest   # today's reference
```
Check that `ab_outcomes.bit_identical == jobs` and `equiv.samples.mismatches == 0` on the Thor too. The setup summary's
`fast_plan` must show the pose net loaded.

**Rule for `--plan-budget`:**
- Take the budget window with the lowest `plan_ms.p90` (that sets `--plan-procs`).
- Set `--plan-budget` = that p90 rounded up to 5 ms, + 5 ms. Keep it at least 0.03 and never above 0.09.
- In R3 shadow, check that `plan_ms_p90` passes and that the late jobs (`plan_jobs.late`) are ≤ 10 %. If not, add
  10 ms and re-run.

The +5 ms is cheap. The twin's slope is ~0.2-0.25 points per ms between 45 and 90 ms, while a late job drops that
plan or re-plan.

## 4. Default path unchanged (the scorecard)

`rally_scorecard_base.sh`'s rally_eval arguments (Bsleeve, acc 17.4, fast arm, lead, window, partial 0.6 / 0.35), one
seed per process with the same swing-library file, on the Spark. d1d2a960 against this branch: **bit-identical in every
per-seed field** (outcomes, decisions, planner notes, min clearances, arm dynamics, natural-motion stats; wall times
excluded) on dm c1.5 s2 / s7 (each run twice: also deterministic), dm c2.0 s2 / s7 / s11, dm c1.5 s11 / s13, gentle c1.5
s2, gentle c2.0 s7. Scorecard returns are therefore unchanged: no kind worse.

The same comparison on the Mac (3 seeds in 2 worker processes) matched in outcomes and decisions. It differed in the
last bits of the measured clearances. Seeds there share a process, and each worktree rebuilt its swing library (Q
differs by 1.5e-13 between builds). This is attributed to process history, not to the code: one seed per process gives
identical bits. It is noted in summary.json.

## 5. What to check on the robot

1. Run the section-3 commands. Check that the outcomes are bit-identical and `equiv` shows 0 mismatches on the Thor
   (ARM numpy / MuJoCo builds). Read the plan p90 at pool 0 / 2 / 3 with both flags on.
2. In R3 shadow with both flags and the new `--plan-budget`, check:
   - `plan_ms_p90` passes;
   - late jobs ≤ 10 %;
   - 0 faults.
   The setup summary's `fast_plan` should be on, and the first plan should take no numba compile (the `_warm_jit` line).
3. The flags change no safety rule. A refusal is still the original check's own result and message. Nothing else is
   needed on the robot beyond the timing.
