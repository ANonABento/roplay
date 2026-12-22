# Saved grips + dreaming -> picking off a moving conveyor (design, 12-21)

Design only. Nothing here is built, and nothing touches the robot. The longer-term demo the user wants: the G2 picks
items off a **moving** belt. That shows speed and quick decisions. It is built on **saved grips from practice** and
**dreaming** (practising in the twin while the robot is idle). This doc covers what exists in the code today, what
each new piece should be, the milestones, and the compute each one needs. Today's cycle-time numbers are in
`cycle_time_1221.md`.

## 0. The short version

- Today every pick is a fresh plan: a look, then a 4-16 s rehearsal of that exact scene, then motion. The only thing
  that survives a pick is **family-level outcome statistics**: a grip family's held rate, shrunk and clamped to
  x0.5-1.5. It changes only the order in which candidates are checked. Nothing stores a *grip* (its geometry, its arm
  shape, its timing) that a later pick could reuse, and nothing learns from twin practice at runtime.
- A conveyor pick can't afford a per-pick rehearsal. At 0.05 m/s an item moves 0.2-0.8 m during a 4-16 s rehearsal,
  and it moves 12 cm during today's 2.4 s stepwise gripper close. Three things must change: the decision must take
  < 1 s and come from a **saved grip** checked quickly against the live scene; the hand must **match the belt's
  speed** while it closes; and the close must be one short squeeze, not a 2 mm stepwise walk.
- Milestones, honest about distance: **M1** (saved-grip library filled by twin practice, used to rank) is a few days.
  **M2** (pick from a saved grip with a fast check instead of a full rehearsal, still static) is about 1-2 weeks and
  needs user sign-off on the validity rule. **M3** (a conveyor in the twin and intercept planning) is about 1-2 weeks
  of twin-only work. **M4** (a real belt at 2-5 cm/s) is weeks away and needs real-robot measurements we don't have:
  the head-camera's tracking latency, and how the real gripper closes in one shot. **10+ cm/s is far off.**

## 1. What exists today (from the code)

| piece | file | what it stores / does | effect on a pick |
|---|---|---|---|
| grip outcome log | `roplay/motion/grip_log.py` `GripLog` | one JSONL line per real attempt (`$ROPLAY_DATA/a3/grips.jsonl`): item, kind, shape, grip name, family key, result (held / missed / slipped / no_reach / stopped). The twin's log is in memory only | `bad(kind)`: a family with >= 3 tries and 0 held is **excluded** (`avoid`); so are families that missed this item |
| real-grip prior | `roplay/learn/real_grips.py` `RealGripPrior`, `ItemGripPrior`, `Priors` | per grip *geometry family* (`geo_family`: tilt 0/25/50, turn, 10 mm height band, depth), pooled by item shape; held rate shrunk toward the pool (2 pseudo-tries), clamped x0.5-1.5 | multiplies stage-1 grasp-search scores (`grasp_search.first_score`, `W_PRIOR log w`): **ordering only**, "never off: reach, clearance and the rehearsal still decide" |
| item memory | `roplay/storage/item_memory.py` `ItemMemory` | per physical item (name words + visual signature): grasp family + result, weighings, widths, sizes, poses (`$ROPLAY_DATA/items/memory.jsonl`). Real picks only | `ItemGripPrior` (same ordering hook); measured mass into physics |
| human-data prior | `roplay/learn/grip_prior.py` `GripPrior` | gripper tilt density per kind from AgiBot World G2 teleop (`grip_prior_g2.json`) | ordering hook, opt-in only |
| learned scorer | `roplay/learn/grip_scorer.py` `GripScorer` | logistic regression on 12 geometric features; trained offline (`scripts/learn/train_grip_scorer.py`) from a bulk twin sweep (`scripts/learn/twin_grip_data.py`) + AgiBot + robot log | ordering hook, opt-in only |
| the grip a pick runs | `roplay/motion/grasp_search.py` `RehearsedGrip` | name, arm, 3 waypoints relative to the item centre, approach, finger fit (open / stall / back / side, width spread), the arm's joints at the pre-grasp (`seed`) | the real arm runs exactly this geometry (`only_grip`). **Per pick, never saved** |
| rehearsal caches | `roplay/sim/rehearse.py` `memo=` | finger fits, unseen space, IK solves, batched-IK rows, per look | exact-answer caches; nothing learned |
| ready plans | `roplay/runtime/g2/ready_plans.py` `ReadyPlanner` (default **off**) | while idle: a look, then the real rehearsal of every named item from the joints now, in a niced worker; plans held in memory, used once | used only if `mismatch()` finds nothing different (code/profile/settings/grip-memory fingerprint, joints <= 0.01 rad, same runs / cap / end pose / pose spread, nothing near the path moved > 4 mm). It **re-plans the current scene**; it saves nothing for later |
| bulk twin practice | `roplay/factory/episodes/teacher.py` `record_teacher_episodes` | one planner pick-place per (seed, item) through `rehearse`, failures labelled, written as a LeRobot-style dataset | training data for students (RLDX); doesn't feed the grip priors |
| "dream" | `roplay/recording/dream.py` | exports brain turns for distilling the LLM. Grasp dreaming is roadmap-only (`docs/roadmap.md` Track B) | none |
| conveyor | `roplay/runtime/navigation/room1_twin.py` | a **static** 2.41 x 0.6 m solid at 0.85 m: a landmark for navigation | none: no moving surface, no item velocity anywhere |

The weak link: the knowledge a pick produces is reduced to `(family, held?)`. A rehearsal's real product is a grip
pose relative to the item, an arm shape that reaches it cleanly, a finger fit and a timed trajectory. All of that is
thrown away after one use.

## 2. What a "saved grip" should be

A saved grip is **a grasp that worked in practice for a kind of object, stored relative to the object**, so the same
object (or one like it) in a new place can reuse it without searching again. Grasping still comes from data: the
library holds only what the twin and the robot actually did. Nobody types in a grasp.

**Key:** the object's *shape class*, not its name. That is shape (box / cylinder / superquadric), sorted extents
binned at 5 mm, and mass band. Item memory's identity is the per-item layer on top (the same can seen again). New
objects fall back to the nearest shape class by extents, and failing that, to a fresh search.

**Record** (one per grip; extends `RehearsedGrip`, which already has most of the fields):
- the grip in the object's frame: the 3 waypoints (pre-grasp, grasp, lift) and the approach axis, *in the object's
  frame* (today `rel` is in base_link: that breaks once the object turns or the robot stands elsewhere); the symmetry
  it holds under (a cylinder: any yaw; a box: 4 or 2 yaws);
- the finger fit: opening, expected stall, squeeze, width spread it was fitted for;
- the arm side, and the arm shape at the pre-grasp (`seed`), stored as a function of the object's position: a small
  table of reach cells (x, y, table height), each with a seed that worked from the standard start / ready pose;
- outcomes, split by source: twin trials (held / slipped / no-reach / gate refusal, with the gap margin), real trials
  (held / missed / slipped, weight); a Beta posterior on "held"; the twin-vs-robot agreement for this shape class
  (the scorecard's `agree` level is exactly this measurement);
- validity: the code fingerprint parts that change grips (grip contact model, finger model, profile), so a code change
  marks the library stale for re-dreaming instead of silently using it.

Where: `$ROPLAY_DATA/grips/library.jsonl` (append-only, as item memory), loaded into an in-memory index by shape class
and reach cell. Size is small: about 20 shape classes x 30 reach cells x 5 grips is about 3000 records.

## 3. Dreaming: how idle twin practice fills and scores it

A **dream** is a twin pick of a sampled scene, run with the real rehearsal code and the real gate. Nothing is new in
the physics. What is new: the result is *kept*.

1. **Sample a task.** A shape class (weighted toward ones seen recently, ones that failed recently, and ones with few
   trials), a reach cell, a yaw, neighbours drawn from the session's recent looks (the "what's usually on this
   table" distribution), the table height and tilt as measured. Domain randomisation on what's uncertain: pose
   noise at the eyes' measured spread (4 mm p90), friction and mass within the item's band, the arm's tracking-lag
   fit.
2. **Rehearse** with `rehearse_grips` (all families, as a pick does), then **re-run the top 1-3 grips** under N
   randomised draws (5-10) to score robustness. That is a hold rate, not one pass.
3. **Store** each grip that passed with its outcomes. Store failures too, as negative evidence for that cell.
4. **Real outcomes** update the same records (`GripLog` and `ItemMemory` already log them; join on shape class + grip
   geometry). A grip that holds in the twin and slips on the robot is down-weighted for that class; the disagreement
   also flags the twin's grip contact for calibration (Track C).
5. **When:** the ready-plans loop's yielding rules already exist (no work during turns, speech, motion, a held item,
   PAUSE; called off at once). Dreaming is that loop with a different job queue. The scene is sampled, not the
   current look, and the output is persistent. On the robot, dreams run in a niced worker, which needs the
   `ROPLAY_REHEARSAL_PAR` fork from the voice process verified on the Thor first (`rehearse_speed_1215.md` section 5).
   Better still, they run **off the robot**: the Spark or the 5090 desktop dreams overnight from the day's looks, and
   the library syncs to the Thor.

Throughput: one rehearsal is about 5 s on this Mac (2-3 workers: about 30 grips/min), about 15 s on the Thor (3 shared
cores, and they are needed for the session: dream there only when nobody is around), and about 2-4 s per core on the
Spark or desktop. With 8 cores on the Spark share that is about 150 grips/min, so the 3000-record library with 10
robustness draws each is one night.

## 4. Using it at pick time: decide in < 1 s

`pick(item)` on a fresh look:
1. Shape class + reach cell -> the library's grips for it, ranked by posterior hold rate x (twin-robot agreement)
   (~1 ms).
2. **Fast check** of the top candidate on the live scene: IK from the stored seed (warm start: 1-3 solves, not the
   search's thousands); the finger fit against the measured width and spread; and the gate's clearance check on the
   stored trajectory shape, re-timed and re-solved for this pose, with neighbours from the look. That is stage 2 of
   the grasp search for **one** grip, which the real pick already runs today (`only=RehearsedGrip`, the "gap" of
   about 1-2 s in `cycle_time_1221.md` is mostly it), plus the gate over one trajectory. Target **< 1 s on the Thor**:
   today's single-grip stage 2 plus physics is about 2-4 s, so this needs the gate's sweep on the GPU or a coarser
   first pass. Measure before promising.
3. Pass: run it. Fail: next candidate (at most 3), then fall back to today's full rehearsal.

What this changes, and so needs the **user's decision**: today's rule is "every pick rehearsed in a twin of this
exact scene, with physics". A library grip plus a fast check replaces the physics rehearsal with a kinematic
clearance check, plus *statistical* evidence that the grip holds (N dreams + real outcomes). That is the same kind of
evidence a ready plan relies on, but weaker per scene and stronger over scenes. Propose: library grips allowed only
when (a) the posterior hold rate is >= 0.9 with >= 20 twin trials **and** >= 3 real holds for the class, and (b) the
fast check passes with the session's full gap. Otherwise, today's path.

## 5. Picking off a moving belt: what it needs

| need | why | how | status |
|---|---|---|---|
| a belt in the twin | everything is tested in the twin first | a MuJoCo box with a kinematic top: items on it carried by a velocity-controlled slide joint per item, or a moving mocap plate with friction. Belt speed and height in the scene YAML. The navigation twin's static conveyor gives the size (2.41 x 0.6 m, top 0.85 m) | not built |
| the item's velocity | intercept planning | the head camera tracks the item between frames (centroid of the mask over 3-5 frames + a constant-velocity Kalman filter); the belt's speed is a single measured scalar (calibrate once, then refine per item). Latency from the frame to the estimate must be measured on the Thor; SAM 3 at 8-24 s per look is **far** too slow, so this needs a light tracker (colour / depth blob on the belt's known plane, or the eyes' masks propagated) at >= 10 Hz | not built: no item velocity anywhere today |
| intercept planning | the hand must meet the item where it will be | choose the meeting time T: the item at p(T) = p0 + v T, reachable with the hand arriving at the pre-grasp at T - t_approach. Solve with the saved grip's seed at p(T) (one IK), time the reach by TOPP-RA (already `roplay/motion/timing.py`), iterate T (2-3 rounds). Reach window: the belt's strip inside the arm's reach map | not built |
| match the belt at close | a static close on a moving item knocks it over | the last approach and the close run in the **belt's frame**: the planned TCP path is the static grasp path plus v*t. The lift starts while still tracking, then leaves the belt. The arm's lookahead (`roplay/runtime/g2/arm_lookahead`, 78 ms lag) already models the tracking lag | not built |
| a fast close | today's close is a stepwise stall walk: about 2.4 s (twin budget), 2 mm steps with 0.3 s settles | at 2 cm/s the item moves 5 cm in 2.4 s. Needs a single squeeze to a planned width / effort (the vendor teleop's full close holds rigid items: `teleop-squeeze` 12-14), about 0.5 s, with the stall read *after*. A contact-rule change: the user decides, robot-measured first | proposal |
| dynamic safety | a moving target, faster arm | NEAR / operator rules unchanged; the gate checks the moving item's swept volume and the belt's edges; a missed item is let go (never chased off the belt's end) | design |
| the decision in < 1 s | the item can't wait for a rehearsal | section 4 (saved grip + fast check) | M2 |

**Belt-speed tiers to aim for** (the arm's operator-mode link limit of 1.5 m/s and 2 rad/s² transit are not the
limit; the decision, the tracking latency and the close are):

| tier | belt | what it needs | when |
|---|---|---|---|
| T0 | stopped belt, items arrive and stop (index belt) | saved grip + fast check (M2); no tracking | first conveyor demo; no new safety rule beyond M2 |
| T1 | 2 cm/s | tracker at >= 5 Hz, intercept, a close of <= 1 s (2 cm of slip relative to the hand if not tracked) | after M3 in twin + M4 measurements |
| T2 | 5 cm/s (slow industrial) | belt-frame tracking through the close, a one-shot close of ~0.5 s, tracker latency < 150 ms | weeks |
| T3 | 10-20 cm/s (real conveyor lines) | all of the above + vision at >= 15 Hz and a GPU gate check | far off |

## 6. Milestones

1. **M1: the library + dreaming in the twin (Mac / Spark, about 3-5 days).** Persist `RehearsedGrip` in the object
   frame with outcomes; a dream job runner (factory job: sample, rehearse, robustness draws, store); join the real
   grip log onto it. Use: **ranking only** (feed the stage-1 prior hook with the library's per-geometry hold rate).
   This is within today's rules. Score: scorecard L2 rehearse rate and `rehearse_s` (fewer tries per pick when the
   first candidate is right; the 12-15 profile shows multi-try rehearsals at 25-49 s on the Thor).
2. **M2: decide from the library, static table (about 1-2 weeks, user sign-off on the rule).** Fast check (section 4),
   timed on the Thor; fall back to the full rehearsal. Bench: words -> first motion and the scorecard with library
   picks on vs off (no kind worse). Target: rehearse_s median from about 4-15 s to < 1 s for known shape classes.
3. **M3: the conveyor in the twin (about 1-2 weeks, twin only).** Moving belt scene, a twin tracker on rendered head
   frames, intercept and belt-frame close; a `conveyor_twin.py` bench like `three_twin` (items per minute, misses,
   knocked over, at T0-T2).
4. **M4: robot measurements (one robot day, joint test day).** Head-camera tracking latency on the Thor; a one-shot
   close on the demo items (holds? crushes?); a stationary index belt (T0) end to end.
5. **M5: T1 on the robot, then T2.** Only after M3's twin shows < 5 % knocked over at that tier.

## 7. Compute

| job | Mac (M-series, shared, 3 workers) | Spark GB10 (aarch64, 8 cores / 55 GB share) | 5090 desktop (rlwrld-8) | Thor (robot) |
|---|---|---|---|---|
| dreaming (CPU MuJoCo rehearsals) | ~30 grips/min, contended with every other agent | **best fit**: aarch64 like the Thor (same wheels as the robot's code path), ~150 grips/min on 8 cores, overnight | many x86 cores: as fast or faster; the GPU is idle for this (MuJoCo CPU; Warp was slower at this contact count, `mujoco_warp_5090.md`) | only when idle and nobody is near; 3 cores |
| fast check < 1 s | dev only | dev only | GPU gate sweep prototype (batched collision of the swept arm) | **where it must run**: measure there |
| tracker | dev | dev | dev | runs here, >= 10 Hz (light, not SAM 3) |
| learned scorer / RLDX student | - | fine | **training** | inference only |

**Sweeps for this work:** the Mac is the bottleneck. The 12-21 cycle sweeps (150 three-item runs, 3 workers) took about
2.5 h. On the Spark's 8-core share they would be about 2.5x faster (about 1 h). The 5090 desktop is about the same
or a bit faster on CPU. Neither changes the conclusions; both free the Mac for the demo-1 agents.

## 8. M1 result (12-21, branch `grip-library-m1`, twin only)

Built: the grip library, grip dreaming and the ranking hook. **Ranking only, behind `ROPLAY_GRIP_LIBRARY=1`, default
OFF.** Nothing skips a check: the rehearsal still runs on every pick and decides. Nothing touched the robot or the Thor.

**What changed from the plan above, and why:**
- The library's grip *family* is `real_grips.geo_family` of the planner's rounded name (tilt 0/25/50, turn off the
  shoulder bearing, 10 mm height band, depth), plus the finger span on a long box (`:S` / `:L`). That is the key the
  stage-1 hook (`grasp_search.first_score`, `W_PRIOR log w`) already asks with, so the library plugs into the existing
  prior with no change to the search. The full grip geometry (`RehearsedGrip`) is still stored per record, in the
  item's frame, for M2.
- No hard shape-class key or "nearest class" fallback: every bucket of the same shape family counts by how alike it is
  (log size ratios, sigma 12 %; mass, sigma x1.6; the item's spot from the robot, sigma 15 cm with a 0.35 floor).
  A 5 mm bin would split one can into several classes on the eyes' fit noise. The readable class key
  (`round:65x120:m8`) is kept for reports.
- The dream job is factory-style (job folder, `spec.json`, append-only `log.jsonl`, resumable runner) but **not one of
  the skill factory's seven stage slots**: dreaming fills a shared library, it doesn't make a skill.
- The live pick does **not** write to the library (the dream does). Writing at pick time would put the scorecard's own
  scenes into the library and break the held-out check; it can come later with a scene tag.

**Pieces:**
- `roplay/learn/grip_library.py`: record schema v1 (one JSON line per rehearsal try: shape, dims, extents, mass, class
  key, kind (reports / held-out only, never a key), the item's spot in base_link, grip name + family, `grip_obj` = the
  RehearsedGrip turned into the item's frame with its symmetry, result held / slipped / missed / no_reach / refused and
  why, `draws` {n, held}, `version` {grip_code: sha of g2_model / squeeze / grab / grip_draws, settings}, a record id).
  The store is append-only JSONL at `$ROPLAY_GRIP_LIBRARY_PATH`, else `$ROPLAY_DATA/grip_library/library.jsonl`, else
  `/data/roplay/...`, else `~/roplay_data/grip_library/library.jsonl`; `<library>.index.json` holds the buckets.
  Stale records (another grip_code) are left out. The robot's grip log (`grip_log`, source robot) is joined at load
  onto the same class + family, **each real try counting as 4 twin tries**. Weight = the family's kernel-weighted pass
  rate (a held try counts its draw robustness held/N), shrunk toward the item's pooled rate (2 pseudo-tries), over that
  rate, clamped to [0.5, 1.5]: the band `real_grips` uses.
- `roplay/sim/rehearse.py`: with the flag on and `prior=None`, `Priors(real, item memory, library)`. `draws_score=True`
  (dream only) runs every contact draw and counts the holds instead of failing at the first loss. Default unchanged.
- `roplay/factory/grip_dream.py`: tasks are drawn by turns from `stationary` tables (the twin's kinds + the catalogue's
  mesh items `soda_can_355` and `ycb_mug`), `demo` tables, and the 12-06 kept scenes with items moved up to 3 cm and
  turned. The scorecard's scenes are never sampled. Items get a 2-6 mm pose spread. Each task picks 2 items, both arms,
  up to 3 tries with no prior (so the dream explores), then 6 randomised contact draws (mu x0.88-1.08, 18-32 N,
  2-5 mm torsion, mass x0.85-1.3) on a grip that passed, then one more try without that family (the runner-up). Safe to
  kill: records are appended per task, and a restart skips tasks with a `task_end` and drops repeated record ids.
- `scripts/learn/grip_library_bench.py` (held-out bench), `scripts/learn/grip_library_score.py` (scorecard tries per
  pick), `tests/test_grip_library.py` (12 quick tests).

**Dreaming (Spark, 8 cores of the roplay-cb share, 1 h 17 min):** 2000 tasks, 8224 tries, **7163 grips kept** (4392
held, 4287 of them through all 6 draws; 2445 refused, 208 slipped, 111 missed, 7 no-reach). 136 shape classes from 7
kinds (sock roll 1851, can 1826, cube 1425, bottle 1205, paper cup 452, ycb_mug 210, soda_can_355 194), 90 families,
3869 buckets. About 93 grips per minute. Library: `~/roplay_data/grip_library/library_1221.jsonl` on this Mac (not
committed); the Spark copy is in `~/roplay-cb/grip/data_out/grip_library/`.

**Flag off = base:** the held-out bench with the flag off, on g2-runtime `9b88e22` and on this branch, gave the same
result on 44 picks out of 44 (12 tables at seeds 910000+): pass, tries, every grip tried and every why, case for case.
`tests/test_grip_library.py`, `test_grip_ranking`, `test_grip_draws` and `test_item_memory` all pass.

**Held-out (`results/grip_library_1221/heldout`):** 60 tables the dreams never saw (stationary and demo at seeds
900000+), 205 picks, rehearsed as a pick does:

| config | passed | first try passed | tries / pick | tries / passed pick | rehearse s (Spark, mean) |
|---|---|---|---|---|---|
| library off | 110 | 98 | 1.40 | 1.13 | 3.07 |
| library on | 111 | **105** | **1.36** | **1.07** | 3.02 |
| on, the pick's own kind left out | 108 | 97 | 1.40 | 1.12 | 3.15 |

- On vs off: 44 first grips changed, 11 picks took fewer tries and 3 more. Pass flips 4 won / 3 lost (McNemar p 1.0):
  no change in success. Cans 1.20 -> 1.09 tries; cubes and bottles a little better; paper cups (1/38, reach) and sock
  rolls unchanged.
- **With the pick's own kind left out there is no carry-over** (2 can losses, otherwise as off). The kernel treats a
  bottle, a sock roll or a paper cup as too unlike a can, so the library says nothing about a new shape class and the
  ranking stays as it was. That is safe but it isn't generalisation across shape classes. What does generalise is the
  step to new scenes, new spots and new sizes within a class (the on row).

**Scorecard (quick, l2 + agree, operator; this Mac, 3 workers):** base = a fresh run of g2-runtime `9b88e22`
(export), head = `21d4e43` with the flag on and the 7163-grip library (`--fresh`).
`results/scorecard/diff_gl_base_9b88e22_op_vs_head_21d4e43_op_flagon.md`. **Worse beyond noise: none. Better: none.
The merge rule passes.**
- L2 rehearse: 33/69 both (coke can: 1 won, 1 lost). Grid: can 2/6 -> 1/6 (one flip, p 1.0); cube unchanged.
  agree as_run unchanged.
- Tries per pick 1.36 -> 1.44; first try passed 30 -> 27 of 69 (7 first grips changed: 4 picks took more tries, 0
  fewer; sign test p 0.125, not beyond noise). rehearse_s median 8.7 -> 7.4 s and mean 9.8 -> 8.6 s, but that is wall
  time on a shared Mac and isn't flagged.
- **Honest read:** on the real-look scorecard scenes the library did **not** help, and it leans slightly the wrong way
  on tries. On held-out dream-like tables it helps a little. The scorecard's looks differ from the dream tables: the
  eyes' fitted shapes and sizes (the 12-11 mat, a 57 mm cube, eyes-fitted cans), the start joints of each look, and
  bins and mats the generator doesn't draw. I didn't tune on the scorecard, because that would fit the test set. The
  next step for M1 is to dream from **the day's own looks** (§3's "neighbours from the session's recent looks"), held
  out by day.

**Added time at pick time (flag on):** the library loads once per process from its index (16 ms here; 0.26 s the very
first time if there is no index yet, and the dream writes one). Each rehearsal then pays the per-item bind, 0.2-3 ms,
plus a dict lookup per candidate name (~15-25 us the first time each name is seen, then cached). Well under 10 ms per
pick. Flag off: one environment read.

**What M2 needs from the user:** the validity rule of §4. A library grip may replace the full physics rehearsal only
when (a) the posterior hold rate is >= 0.9 with >= 20 twin trials **and** >= 3 real holds for the class, and (b) the
fast check (warm-start IK from the stored seed, finger fit against the measured width, the gate's clearance on the
re-timed trajectory with the look's neighbours) passes with the session's full gap. Otherwise the pick falls back to
today's path. Also needed: real outcomes per class. Today's robot grip log has 2 usable tries, so condition (a) can't
be met for any class until robot-day picks are logged with extents. And a decision on whether dreaming runs from the
day's looks off-robot (Spark, overnight, synced to the Thor), which is the next M1 step whatever M2 decides.

## 9. Nightly dreaming from the day's own looks (12-21, branch `dream-nightly`, set up with the user's OK)

§8's finding: the library helped on held-out dream tables but not on the scorecard, because the eyes' fitted shapes,
the start poses and the mat differ from the generator's tables. The fix: dream on **the robot's own looks**, every
night, off the robot.

**What a "look" is and where it lives (on the Thor).** Every eyes look already writes a folder, live session or by
hand: `$ROPLAY_DATA/eyes/<stamp>/` (`/data/roplay/eyes/` on the Thor; `eyes/ready/<stamp>/` for a kept frame named
again) with `scene.yaml` (the eyes' fitted items: shape, size, pose, the spread `pose_std`; the table's height, turn
and tilt; the bin; obstacles and what was seen: exactly the twin's input), `raw/look.json` (the joints at the look:
the start pose of the pick that follows), `raw/*.jpg|npy` (head + wrist frames) and `<x>_look/look.json|result.json`
(hits, chosen, checks, what happened next). So **no saving hook was needed**: nothing on the Thor was changed. The
session recorder (`ROPLAY_RECORD=1`, `~/roplay_data/sessions`) is not used: it holds audio and isn't needed.
The pipeline copies only `scene.yaml`, `raw/look.json` and the small `*_look/{look,result,pose_tf}.json` (about
30 KB a look; no frames, logs, keys or audio). The Thor was offline on 12-21 (the Mac wasn't on the robot LAN), so
the count there is unverified; the Mac's 12-05 snapshot of `/data/roplay/eyes` (`~/roplay_data/thor_1205`) has 44
looks (12-01 to 12-05), all usable, 43 with the joints saved.

**Dreaming from looks** (`roplay/factory/grip_dream.py`, tables `look`): `find_looks(root)` lists every
`scene.yaml` with an item, leaving out twin looks and any look from the scorecard's capture day (`SCORECARD_DAYS`:
12-11, `capture_1211`). A task's table is the look's scene.yaml as fitted, the robot at the look's joints (the demo
stance when they weren't saved), the look's chosen item rehearsed first (then one more drawn), and its items keep the
eyes' own `pose_std`. The first pass over the looks is each look exactly as seen; every later pass jitters it (items
+-2 cm and boxes +-0.3 rad, fitted sizes +-3 %, table top +-3 mm and tilt +-0.23 deg). Scene ids are
`look:<stamp>:<pass>`, so a check can hold out by day. Everything else is §8's dream (tries, 6 contact draws,
runner-up).

**The pipeline** (`scripts/learn/dream_nightly.sh` on the Mac, `scripts/learn/dream_nightly_spark.sh` on the Spark):
1. **Pull** (Mac <- Thor): if the Thor answers and no session looks active (read-only check: console heartbeat or
   motion within 15 min, gate open, `eyes/looking.json`, a pick / home / gesture / teleop / nav / ping-pong / one-shot
   eyes process, load > 2), `rsync` of the look files above, niced, `ionice -c3`, `--bwlimit 4000`, into
   `~/roplay_data/dream_nightly/looks/thor/eyes/`. The Thor can't reach the Spark (robot LAN vs Tailscale), so the
   Mac relays. Unreachable or busy: skipped, the looks already on the Mac are used.
2. **Push + start** (Mac -> Spark): a git bundle of `REF` (default `dream-nightly`; set `REF=g2-runtime` in
   `config.env` once merged), the looks, and the Spark script, into `~/roplay-cb/grip/nightly/`; the dream starts
   detached: looks newer than the last night's newest (`state/last_look`), 8 workers, 2.5 h cap (+0.5 h hard stop),
   appended to the roplay-cb library `~/roplay-cb/grip/data_out/grip_library/library.jsonl`. No new looks: nothing
   runs. The claim file `~/claims/roplay-cb.txt` gets a `dream-nightly:` line while it runs and after. A job cut
   short by a reboot is resumed at the next start.
3. **Fetch** (Spark -> Mac): when the night is done, the library and its index into
   `~/roplay_data/grip_library/library.jsonl` (the Mac's default library path), the night's numbers into
   `~/roplay_data/dream_nightly/nights/<stamp>.json`.

**Schedule:** launchd agent `~/Library/LaunchAgents/com.roplay.dream-nightly.plist` runs
`~/roplay_data/dream_nightly/bin/dream_nightly.sh auto` at 01:30, 04:30, 06:45 and 09:30. Each run fetches a finished
night; a new night starts only between 00:00 and 07:00 and once per robot day. A missed time (the Mac asleep) runs
once when it wakes; a Spark that doesn't answer is skipped and retried at the next time. Logs:
`~/roplay_data/dream_nightly/logs/<date>.log`. **Off:** `touch ~/roplay_data/dream_nightly/OFF`, or
`launchctl bootout gui/$(id -u)/com.roplay.dream-nightly` (`dream_nightly.sh uninstall` removes the plist).
`dream_nightly.sh status` shows the last nights. Re-run `scripts/learn/dream_nightly.sh install` after changing the
scripts (launchd runs the copy in `bin/`).

**Spark per night:** 8 of the roplay-cb share's cores for at most 2.5-3 h, 0 GB GPU, about 1-2 MB of looks and
3-8 MB of library added per night.

**Not done (the user's call): syncing the library to the Thor.** It would be
`rsync ~/roplay_data/grip_library/library.jsonl{,.index.json} agi@10.42.1.101:/data/roplay/grip_library/` (the
Thor's default path), and it only matters in a session started with `ROPLAY_GRIP_LIBRARY=1`.

**Test run (12-21, 16:11-16:27, the whole pipeline once).** Pull: the Thor didn't answer (skipped, as designed); the
44 looks of the 12-05 snapshot stood in for "the day's looks". Start -> the Spark (bundle `e5bc0cd7`, 8 workers,
15 min cap) -> fetch. **624 look tables in 15 min (all 44 looks, 14 passes), 1898 tries, 1255 grips added (568 held,
463 refused, 216 slipped, 7 missed, 1 no-reach), 0 errors; library 7163 -> 8418 records**, now
`~/roplay_data/grip_library/library.jsonl` on the Mac (M1's `library_1221.jsonl` left as it was). The look tables
brought **58 shape classes the generator never drew**: the eyes' fitted 70-80 mm boxes (`box:70x75x75:m7` 213 held,
`box:70x75x70:m7` 72, ...) and fitted rounds (`round:60x85`, `round:60x125`). About 41 tasks/min (11.7 s a task).
A second start right after found no newer looks and ran nothing (`no_looks`, the incremental bundle `e73258a3`);
`launchctl kickstart` of the agent ran clean (outside the window: a fetch check only).

**Scorecard (quick, l2 + agree, operator; Mac, 3 workers):** base = a fresh export of g2-runtime `bfe70bf0`, head =
this branch with `ROPLAY_GRIP_LIBRARY=1` and the 8418-record library (`--fresh`).
`results/scorecard/diff_gln_base_bfe70bf0_op_vs_head_flagon_looks.md`. **Worse beyond noise: none. Better: none.**
L2 rehearse 33/69 both (coke can 1 won, 1 lost); grid can 2/6 -> 1/6 (one flip, p 1.0); agree unchanged. Tries per
pick 1.36 -> 1.44, first try passed 30 -> 27 (7 first grips changed, 4 more tries, 0 fewer): **the same flips and
numbers as §8's flag-on run**, so the 12-05 look grips didn't reach the scorecard's picks at all. Expected: the
12-05 looks are another day, another table and other items (a ~75 mm white cube vs the mat's 57 mm cube; no coke can
on the 12-05 table), and the kernel (12 % size sigma) keeps them apart. **Too few and the wrong looks for a signal.
The real test is the night after the next robot session**: that day's looks, dreamt, then scored on the following
session's looks (held out by day), not the 12-11 scorecard alone.
