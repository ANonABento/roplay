# Demo 1 ready / start pose: does it reach everywhere, and where does the shoulder swing come from? (12-07)

**Twin only, analysis only.** No code, pose, profile or config changed; nothing touched the robot. Cap 0.3 rad/s
(plans run at 0.95 of it), the gates, margins and `motion_timing.yaml` as on g2-runtime a2c621f.
Scripts and raw results: `/private/tmp/claude-501/-Users-bentomac-roplay/c6a890ac-e875-4061-81b1-72c89273ccdb/scratchpad/readypose/`
(`sweep.py`, `chain.py`, `search.py`, `cmp.py`, `split.py`, `render.py`, `*.jsonl`, `renders/`).

**Short answer: keep the current start pose.** From it, each arm reaches every table cell the grip planner can
reach at all. No other start pose reaches even one more cell: with the most favourable start possible, 1 cell
out of 65 changed. The big shoulder swings are not caused by the start pose. They come from switching between
two arm-shape families: top-down grips (cubes, and the bin drop) and side grips (cans, bottles). Two further
causes add to that: the IK's "flipped" mirror solution (most costly on the left arm), and the between-items
ready pose, which keeps the shape the arm had at the bin. Changing the start pose only affects the first reach of
an order and the final return home. The candidate that helps there (B, right arm) saves about 6 s on the first
reach, but it puts the hand close to the table, and in 3 of 4 cases the between-items rest spot it led to was
refused by the 20 mm gate. That is not worth testing before robot day. Two things are worth testing instead (see
the verdict below): a ready pose placed between the two shape families, and keeping the IK on the main solution
(no flip).

## The poses

The **start pose** is `data/robot/a1/cube_right_1641/start_joints.json`, the robot's own "default" crouch that
both benches use (`three_twin.TABLES`). Its arm joints 1-4:

- right: -1.38, -1.55, 1.56, -1.56. Hand at (0.78, -0.24, 0.96) m in the robot frame, just in front of and to
  the right of the bin.
- left: 1.29, -1.60, -1.57, -1.57.

Both forearms point forward at table height with the elbows bent about 90 degrees. The arms hide 0 px of the
items or the bin from the head camera (`ready.hidden_px`).

The **ready pose** (`roplay/motion/ready.py`) is where the hand waits between the items of an order. It is
solved after each drop around the start pose's hand spot, starting from the arm's shape after the drop. The
start pose itself is used only before the first item and after the last.

The **grid** is the realistic bench's placement box (`realistic_twin.PLACE`): x 0.57 to 0.82 (6 rows), y -0.30
to +0.22 (10 columns). Cells under the bin (from the cube_right scene: x 1.00, y -0.05) are left out. Two items
cover the grip families:

- the cube (5.5 cm) gets the top-down families `topa` and `topb`;
- the can gets the side families `side10` and `side25` at 0, +-35 and +-65 degrees, plus `topa`.

**"Reachable"** means the demo's own grip planner (`GrabPlanner.plan` as `SimSkills.pick` calls it) returns a
grip. That covers the clear-approach check, the finger fit, IK at every waypoint and the clearances, with the
grip prior off and the torso held. For each cell, up to 3 grip families were found by excluding each found family
and planning again.

Timing and swing come from **full gated rehearsals** (`rehearse(..., record=True, ready=True)`). Each arm runs a
chain of 8 picks, cube and can alternating, with every pick starting where the previous pick's hand waited. That
is how an order runs. The rehearsal is deterministic: the same chain run twice gave identical numbers.

## 1. Reach from the current start pose

Number of grip families found per cell. `.` = none, `B` = under the bin.

```
right cube   y: -0.30 -0.24 -0.18 -0.13 -0.07 -0.01 +0.05 +0.10 +0.16 +0.22
x 0.57            2     2     2     2     2     2     2     .     .     .
x 0.62            2     2     2     2     2     2     1     .     .     .
x 0.67            2     2     2     2     2     2     1     .     .     .
x 0.72            1     .     1     1     1     .     .     .     .     .
x 0.77            .     B     B     B     B     B     B     B     B     .
x 0.82            .     B     B     B     B     B     B     B     B     .
left cube    y: -0.30 -0.24 -0.18 -0.13 -0.07 -0.01 +0.05 +0.10 +0.16 +0.22
x 0.57            .     .     .     1     2     2     2     2     2     2
x 0.62            .     .     .     .     2     2     2     2     2     2
x 0.67            .     .     .     .     1     2     2     2     2     2
x 0.72            .     .     .     .     .     .     1     1     1     1
x 0.77 / 0.82     .     B ... B     (0.77, +0.22 and 0.82, +0.22: .)
right can: every cell with y <= +0.10 has 3 families; also (0.72, +0.16) 2, (0.77 / 0.82, -0.30) 3; y >= +0.16 otherwise none
left can:  every cell with y >= -0.13 has 1-3 families, also next to the bin at (0.77 / 0.82, +0.16 / +0.22); y <= -0.18 none
```

| item | cells | right arm | left arm | either arm | no arm |
|---|---|---|---|---|---|
| cube (top grips only) | 44 | 25 | 23 | 38 | (0.72, -0.24), (0.72, -0.01), the 4 far corners (0.77 / 0.82, -0.30 / +0.22) |
| can (side grips) | 46 | 35 | 32 | **46** | none |

**Does the start pose cause any of the misses?** No:

- **Most favourable start.** All 65 cells that failed from the current start were planned again with the arm
  already at the median working pre-grasp shape (the hand over the middle of the table, start "M"). Only **1 of
  65** became reachable: a can at (0.67, +0.22), right arm, side grip. The other 64 still fail: 62 because "IK
  misses the waypoint by N mm" (out of reach for that hand orientation) and 2 on clearance.
- **The three candidate starts below.** Every cell is reachable from exactly the same set of starts as from the
  current one: +0 / -0 cells for each arm and each item.

The holes are a property of the arm and the grip family: top-down grips do not reach far, or across the
centreline. The start pose has nothing to do with them. The arm already "can go anywhere" the grips allow. What
limits the cube is that it has only top grips. That is the grasp-coverage question (Track D / grip prior), which
`demo1_reach_anywhere.md` already reached.

## 2. Where the shoulder (joint 1) swing comes from

Joint 1 at the pre-grasp, for every grip the planner found from the current start (both items, all families):

| arm-shape family | right j1 (median, p10 to p90) | n | left j1 | n |
|---|---|---|---|---|
| top-down grip, main solution | **+0.31** (0.11 to 0.55) | 35 | **-0.26** (-0.40 to -0.08) | 25 |
| side grip, main solution | **-1.56** (-1.81 to -0.79) | 89 | **+1.50** (1.05 to 1.86) | 81 |
| top-down, flipped mirror solution | -2.54 | 10 | +2.39 | 15 |
| side, flipped mirror solution | -2.13 | 14 | +2.14 | 12 |
| bin drop (end of the carry, top-down) | +0.25 | | -0.13 (+2.91 after a flipped pick) | |
| **start pose** | **-1.38** | | **+1.29** | |

The start pose belongs to the **side-grip family**. The bin drop belongs to the **top-grip family**. The two
families are about 1.8 rad apart in joint 1, and at 0.285 rad/s, crossing that gap takes at least 6.3 s for
joint 1 alone. In the rehearsals, joint 3 (about 2.2 to 2.7 rad) usually sets the move's length, with joint 1
moving alongside it.

Joint 1 through a recorded order, right arm, current start (`chain_cur2_right`, same cells as the candidates):

```
start -1.38 -> cube (top)  +0.39 -> bin +0.26 -> ready +0.29 -> can (side) -1.66 -> bin -0.60 -> ready -1.27
            -> cube (top)  +0.27 -> bin +0.26 -> ready +0.29 -> ... -> back to start -1.38
```

- **Carry and drop:** 0.2-0.4 rad. **Retreat to the ready pose:** under 0.05 rad. `ready.py` already keeps the
  arm in the shape it had at the bin.
- **The swing is in the reach:** 1.75-1.93 rad of joint 1 whenever the next grip is in the other family than the
  arm's current shape.
- **Left arm:** in the same order it took the **flipped** solution for two cubes (joint 1 at +2.36 and +2.63).
  It then carried and waited at joint 1 = **3.04 rad, 30 mrad from its 3.07 safe limit**, and swung 1.3 to
  1.8 rad back for the next can.

So, for each part of the swing:

| source | share of the swing | start-pose related? |
|---|---|---|
| top grip <-> side grip in consecutive picks (bin drop is top-down) | most reaches between items: 1.7-1.9 rad | no, inherent to the two grip families |
| first pick of an order, if it is a top grip (cube) | 1.5-1.8 rad (start j1 -1.38 -> +0.3) | **yes**: the start is in the side family |
| last return, bin -> start | 1.63 rad of j1 (2.33 rad of j5): **10.9 s** measured | **yes** |
| IK flipped mirror solution | first choice in 14 of the 60 reachable right cells and 12 of the 55 left, mostly top grips. Right: a working-family alternative existed in 11 of 14. Left: the reach goes up to 13.1 s (estimated) vs 6.3 s, and the arm ends near its j1 limit | no: it depends on the reach map's seed and `same_arm_twin`. The start is roughly equidistant from both solutions, so it does not pull toward the main one |

**Time per pick at the cap** (rehearsed motion, matched cells, median):

| | reach from start | reach from the ready pose | retreat | all motion per pick | reach + retreat (the swing moves) |
|---|---|---|---|---|---|
| right, current | 12.8 s (j1 1.75) | 14.1 s (j1 1.93) | 4.9 s | 33-35 s | **17.7 s** |
| left, current | 7.2 s (j1 1.46) | 13.5 s (j1 1.44) | 4.5-6.9 s | 28-35 s | ~19 s |

About half of every pick's arm motion is the reach plus the retreat. Of that, roughly 6 s per family switch is
the minimum joint 1 needs at the cap, and joints 3 and 5 stretch the reach to 12-14 s. The 1.2-1.3 rad median and
~2.1 rad max per pick that `demo1_reach_anywhere.md` saw is this family switch (plus the flips), not the
start pose.

## 3. Candidate ready / start poses (computed, not tuned per item)

Each candidate moves only the arm being tested; the other arm stays at the current start.

- **A, halfway:** each arm joint halfway between the current start and the median working (non-flipped)
  pre-grasp shape from the sweep. Right j1 is -0.57, left j1 is +0.53.
- **B, best view-safe spot:** a search over 360 hand spots per arm around the start hand (dx -0.15 to +0.05 m, dy
  -0.10 to +0.15 m, dz -0.10 to +0.05 m), with the hand orientation either free or kept, and IK started from the
  start or from the working shape. A spot is kept only if:
  - the IK finds a natural solution (elbow low);
  - the arm stays at least 30 mm from everything;
  - every joint, and the j6+j7 rule, stays at least 0.2 rad from its limit;
  - the arm hides no more than `ready.py`'s 150 px of the items and bin from the head camera.

  The search score is the median largest joint change to every pre-grasp the sweep found, plus the largest joint
  change to the bin-drop pose. The lowest score wins.
  - **Right B:** hand 5 cm forward, 5 cm outward, 10 cm lower. Joints -0.40, -1.34, 1.18, -0.54, -1.06, -0.21,
    1.29.
  - **Left B:** hand 10 cm back, 5 cm outward, 5 cm higher. Joints 1.54, -1.54, -1.36, -2.04, ... This is still
    the side family: no view-safe pose exists for the left arm between the two families.
- **C, tighter fold (right only):** the search's best spot within the start's own family. Hand 10 cm back, 5 cm
  inward, 5 cm up; joints -1.69, -1.65, 1.47, -2.05.

| | reach coverage (planner) | head-camera hidden px (items + bin) | reach from start | reach from the ready pose | motion per pick | j1 per pick (median / max) | order failures in the 8-pick chain | looks |
|---|---|---|---|---|---|---|---|---|
| **current** right | 60/90 | 0 | 12.8 s (n 3) | 14.1 s (n 2) | 33-35 s | 1.97 / 2.24 | 3 of 8 (1 IK, 2 touches) | forearms forward at table height, elbows about 90 degrees: a person standing at a counter, hands ready |
| A right | **same cells** | **3967** | 4.3 s (n 1) | **8.3 s** (n 7) | 29.8 s | 1.58 / 2.42 | 0 of 8 | hand raised to face height in front of the head camera: unnatural, hides the table |
| B right | **same cells** | 0 | **6.4 s** (n 4) | 13.8 s (n 1) | 27.0 s from start | 0.90 / 1.26 from start | **3 of 8**: all 3 reaches from the B-derived ready pose (hand 6 cm lower still) refused at "gripper 20 mm from table_work" | arm stretched low toward the front of the bin, elbow nearly straight: a reach, not a rest |
| C right | same cells | 36 | 13.2 s | 12.4 s | 33.1 s | 2.15 / 2.59 | 1 of 8 | like the current pose, forearm tucked in |
| **current** left | 55/90 | 0 | 7.2 s (n 2) | 13.5 s (n 5) | 28-35 s | 1.85 / 2.50 | 1 of 8 (safety check, j6+j7 = 1.920) | as above |
| A left | same cells | **5992** | 4.0 s | **7.8 s** | 31.5 s | 1.24 / 1.95 | 0 of 8 | arm across the camera |
| B left | same cells | 0 | 10.4 s | 11.5 s | 33.6 s | 1.46 / 1.61 | 2 of 8 (0.25 m/s link speed refusals) | like the current pose |

The chain failures are from single rehearsals, with no grip retries, so they are noisy; the bench's
`rehearse_grips` would retry other grips. The current start's chain also has 1-3 failures out of 8.

Stills of the current pose and A, B and C:
`.../scratchpad/readypose/renders/ready_right.png` and `ready_left.png`. Each image has one row per pose, top to
bottom: current, A, B, C. Each row shows three views: three-quarter view, side view, head camera.

Notes on the table:

- **A** is the only candidate that removes the swing structurally. Every reach is about 5-6 s shorter, joint 1
  per pick goes down about 0.4 rad, and all 16 chained picks passed. It does this by sitting between the two
  families, but that puts the hand in front of the head camera (4,000-6,000 px of items and bin hidden). Every
  fresh look before a pick, and the drop check, would then need the arm moved out of the way first, which costs
  back about the same time. It also looks wrong.
- **B (right)** saves about 6 s on the first reach of an order and about 1.4 s on the final return (largest joint
  change from the bin 2.17 -> 1.79 rad). Between items, the ready pose is solved from the bin shape anyway, so
  nothing changes there. Its lower hand pushed the ready spots (`ready.SPOTS` go another 6 cm lower) into the
  table's 20 mm gate. For a 3-item order that is about 7 s of 100+ s of motion, against new refusals. Not a win
  as it stands.
- **C** and **B-left** change nothing measurable.

## 4. Verdict

**Keep the current start pose for demo 1.**

- It reaches everything any start pose reaches: 0 cells gained or lost for any candidate, 1 of 65 from even the
  ideal start.
- It is view-safe (hides 0 px) and looks natural (forearms forward at the counter).
- It is in the side-grip family, so it costs about one family switch (about 6-8 s) on an order's first item when
  that item is top-gripped, and on the final return (10.9 s measured).

The swing comes from **alternating grip families** (top-down vs side, with the bin drop top-down) and from **IK
flips**, not from where the arm waits. The changes worth testing, in order of expected gain:

1. **Keep the IK on the main solution.** Prefer the main (non-flipped) solution when one exists among the
   planned grips. It existed for 11 of 14 right and 7 of 12 left first-choice flips. That is the same rule as
   `same_arm_twin`, applied across grip families. Expected gain: on the left arm, flipped top grips take an
   estimated 13.1 s to reach vs 6.3 s on the main solution (**about 7 s per affected pick**). It also stops the
   left arm carrying and waiting at j1 = 3.04 rad, 30 mrad from its limit, which matters on its own for robot day.
   This is a planner preference (rank, not filter); a twin bench measures it.
2. **A ready pose between the two families, where the view allows.** If `ready.py` scored its spots by the
   expected next reach rather than only "nearer than the start", it could pick its spot with that in mind. The
   decider has the order, so the next item's kind, and therefore its likely grip family, is known before the
   ready pose is chosen. A ready pose in the next grip's family would turn the 12-14 s between-item reaches into
   the ~4-8 s that A shows. It must still pass `hidden_px` and the 20 mm gate (B shows that low hand spots near
   the start fail it). Expected gain: about 5 s per between-items pick when the family changes (2 of 3 items in
   a mixed order), so about 10 s per 3-item order.
3. **The start pose itself:** only as a later fine-tuning. A right-arm start slightly more toward the top family
   (like B, but no lower than the current hand height) is worth about 6 s on the first item only. It should wait
   until 1 and 2 are measured.

None of this changes reach coverage, which is set by the grip families: cube 38/44 cells by either arm, can
46/46.

## Reproduce

```
cd <scratch>/readypose; export ROPLAY_REHEARSAL_PAR=0
python sweep.py --start start_current.json --arm right --out cur_right.jsonl     # planner reach map (and --arm left)
python sweep.py --start start_M.json --arm right --out swM_right.jsonl --only-fail cur_right.jsonl --nfam 1
python search.py                                                                # candidate B / C search
python chain.py --start start_current.json --arm right --out chain_cur2_right.jsonl   # gated 8-pick chain
python analyze.py cur start_current.json; python cmp.py; python split.py chain_*.jsonl
python render.py                                                                # stills
```
