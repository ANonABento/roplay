# Two-stage grasp search (12-08)

**Twin only.** Nothing touched the robot. Physics, the clearance gate (20 mm world gap, 8 mm self gap, unseen space),
the profile's safe ranges and |a|+|b| rules, the speed caps and `motion_timing.yaml` are unchanged. Branch
`grasp-search` (from g2-runtime 64782a8). Switch: `$ROPLAY_GRASP_SEARCH` (default **on**; `0` = the hand-made grip
families exactly as before). Waist turn as a candidate: `$ROPLAY_GRASP_LEAN=1` (default **off**).

## The problem (robot day 12-08, 15:55-16:00)

A red can at 69 cm and at 79 cm from the robot, the bin at 101 cm. The rehearsals said no after 79 s and 213 s:
"Can't reach obj_8 cleanly (l:side25: waypoint 0: misses by 23.6 mm)", "(r:topb~: waypoint 0: misses by 63.5 mm)".
Both reproduce offline exactly (`data/robot/a1/can_1208_155643`, `can_1208_155505`: the eyes' scene files, copied
read-only from the Thor; the same refusal text, ~48-56 s on the Mac).

What the planner was doing: `stance.pick_options` offers fixed families (side pinches at tilts 0 / 25 / 50 deg from
5 turns off the shoulder bearing, top grips at 4 turns), one exact hand pose each; the stance chooser shortlists 6
by the reach maps; the arm IK must hit that pose. On these looks:

1. **Level side grips sat in the table.** A 12 cm can held at mid-height puts the gripper's camera link in the table
   (`gripper 78-85 mm too close to table_work (gripper_r_camera_link)`), and only items under 9 cm get raised grips.
   So only tilted grips were left ...
2. **... and the tilted ones slipped** in the rehearsal (`Missed obj_8 at lift: it slipped out`), every try, both arms.
   Root cause (found here): the eyes' position spread for the can was 17.9 mm, so the finger fit opens the fingers
   2 sigma = 36 mm wider a side and backs the grasp 22-40 mm out of the hand to fit (`fit_back_m` 0.038): the can
   sits at the fingertips and squeezes out. At sigma <= 8 mm the same grips hold it deep (back-out 0-5 mm).
3. The left arm's grips missed the pre-grasp by 12-24 mm (out of reach), which is the text the robot showed last.
4. 'torso: no lean': the waist is locked (ROPLAY_TORSO off), see "Waist lean" below.

## What was built

`roplay/motion/grasp_search.py` (new), behind small hooks:

**Stage 1 -- a cheap geometric filter, numpy only, one core.**
- Sampler: around the item's fitted shape (round: any turn; box: square to the faces that face the arm, the near end
  held), approach tilt 0-60 deg (8 values), turn -80..+80 deg off the shoulder bearing (13), the 180-deg roll, grasp
  height on the item (4 levels from the middle to 25 mm under the top, plus the old raised heights on short items),
  depth into the hand (0 / 15 mm for shallow grips), top-down at 16 turns and 2 depths, both arms; optionally waist
  turns. ~2,100 grips for a round item (both arms), ~200-400 for a box. The old families are an exact subset (same
  names, same waypoints: tested), so names, the grip log and the grip prior keep working.
- Filter, best first and lazily (chunks): the open gripper at pre-grasp / grasp / lift against a 2 cm distance field
  of the scene (table, bin, other items, the eyes' obstacles; the item by its own shape) -> a score before any IK
  (gripper clearance, a level grip on a round item, height on the item, the grip prior) -> batched damped-least-squares
  IK at the grasp (warm-started: grouped by hand rotation, elbow-bent and neighbour starts, 4 deterministic random
  restarts like ArmIK.solve; the safe ranges and |a|+|b| rules as hard limits with an active set; the arm IK's own
  elbow-low null-space pull so the shapes match what stage 2 settles on) -> pre-grasp and lift by continuation along
  their straight lines (one arm shape, no joint swinging > 1.2 rad) -> the arm's links against the field and out of
  unseen space (the gate's rule, start-relative per body) -> the drop over the bin with the item as held (any of the
  drop's turns / tips, the item's hang included; kinematic only) -> the reach margin of the best (how much further
  out all three waypoints still reach, 2-6 cm) into the score.
- Score: clearance, reach margin, natural motion (`ik.shape_change` from the arm now), a level grip on a round item,
  height on the item, the grip prior from data (`RealGripPrior` x the item memory's `ItemGripPrior`, through the old
  families' names), the finger fit's back-out (the planner's own `FIT_BACK_PREFER` rule).
- The best ones get the finger fit (`GrabPlanner.fit_fingers`), are re-solved, and get the planner's exact checks:
  the ghost gripper sweep (`clear_options`), `ArmIK.min_gap` (the IK's 23 mm) at all three poses, the unseen-space
  rule (`GrabPlanner._unseen`); the reach out of the parked arm is checked too (an order, not a refusal).

**Stage 2 -- unchanged.** The top 12 go, in order, through the planner's own `_verify` (the arm IK with collisions
seeded from stage 1, the dry-run reach, the straight lines; first pass wins), then the full MuJoCo rehearsal with
unchanged physics, gates and tries (`rehearse_grips`, 3 tries; a failed grip's neighbours -- same family, tilt within
7 deg, height within 12 mm -- are left out of the next try). If every candidate fails stage 2's checks, the old
families get their usual turn (so the search is never worse than before at planning).

**'Move closer'.** When no grip reaches, stage 1 says how far, in ~1 s instead of a rehearsal: grips are sampled afresh
around the item moved toward the robot (6 cm steps, halved to 1 cm) until one reaches; when the item reaches but the
drop doesn't, the bin spots are moved the same way. The pick's 'why' becomes e.g. "too far: out of reach for every
grip; move the robot ~28 cm closer (or it ~28 cm toward the robot)" / "too far: the bin is out of reach with the item
held; move the robot ~4 cm closer (or the bin ~4 cm toward the robot)".

**Reach out of the parked arm.** The grab's first choice is a straight line to the staging point. On the 12-08 looks
that line took `arm_r_link5` 8 mm through unseen space for every grip (the planner's dry run refused it) while the
joint move to the same pre-grasp was clear. With the search on, the grab and its dry run take the joint move when the
line would cross unseen space (`grab.grab` glide_ok, `GrabPlanner._reach_miss`); the unseen rule still checks that
path and the gate still checks the rehearsal.

### Hook points (for the merge with audit-b3-motion)

| file | where | what |
|---|---|---|
| `roplay/motion/stance.py` | end of `GrabPlanner.__init__` | `self.search = attach(self)` (None when off) |
| `roplay/motion/stance.py` | `GrabPlanner._plan`, after `lift = self.lift_clear(...)` | shape-only picks (`skill is None`) -> `self.search.plan(...)`; falls through to the old families if it fails and `fall_back()` says so |
| `roplay/motion/stance.py` | `GrabPlanner._reach_miss`, the line branch | `ik.reach_unseen` (set by the search) -> the joint branch instead |
| `roplay/motion/grab.py` | `grab()`, after `glide_ok = ...` | the same `ik.reach_unseen` -> `glide_ok = False` |
| `roplay/sim/rehearse.py` | `rehearse()`, after `sk.gp.keepout = gate.keepout` | `sk.gp.search.bin_spots = bin_spots_of(r)` |
| `tests/test_rehearsal_speed.py`, `tests/test_split_rehearsal.py` | autouse fixture / one line | `ROPLAY_GRASP_SEARCH=0`: those goldens pin the old families bit for bit |

No constants in `roplay/motion/*` changed; nothing else in grab / stance / ik / clearance / gate was touched.

## Results

All on the Mac, rehearsal workers off (as on the Thor), `scripts/analysis/grasp_search_bench.py` unless said.
"Session" = as the voice session rehearses (the session's arm, then the other arm on the same look, pick and drop
separate); "golden" = as `tests/test_rehearsal_speed.py` does (one arm, merged lift, no prior).

### Recorded looks (the 12-08 cans, the 12-05 golden looks), search off -> on

| look | mode | before: verdict, wall s (plan / rehearse), tries | after: verdict, wall s (plan / rehearse), tries |
|---|---|---|---|
| can 69 cm (12-08 16:00) | session | FAIL 47.8 (32.0 / 15.7) 6 -- "l:side25: waypoint 0: misses by 23.6 mm" | FAIL 15.7 (9.0 / 6.7) 4 -- right arm: slips at lift; left: "the bin is out of reach with the item held; move ~2 cm closer" |
| can 69 cm | golden | FAIL 27.4 (16.7 / 10.6) 3 -- slips | FAIL 13.0 (6.5 / 6.4) 3 -- slips |
| can 79 cm (12-08 15:55) | session | FAIL 55.5 (32.5 / 23.0) 6 -- "l:side50: misses by 17.4 mm" | FAIL 18.2 (9.9 / 8.3) 4 -- slips; left: "bin ~4 cm" |
| can 79 cm | golden | FAIL 45.7 (25.0 / 20.7) 3 -- "r:topa: misses by 33.3 mm" | FAIL 16.8 (9.1 / 7.7) 3 -- slips (the can is reached and closed on) |
| cube_1205 | session / golden | PASS 14.3 / 15.1 (2 tries) | PASS 7.2 / 7.3 (1 try) |
| cube_right_1641 | session | PASS 43.8 (4 tries, left arm) | PASS 6.9 (1 try, right arm) |
| cube_right_1641 | golden | **FAIL** 32.2 (the held cube touched the table in the carry, then missed the bin) | **PASS** 6.9 |
| cube_left_1446 | session / golden | PASS 21.0 / 19.6 | PASS 10.7 / 10.9 (`l:side50@f0^12~` before, `l:side60@f0^4` after) |
| cube_1205_snap (+ probe) | session / golden | PASS 10.9-14.7 | PASS 6.7-6.9 |

- **Every verdict that passed still passes; one improves (cube_right_1641 golden FAIL -> PASS).** Grips change (the
  search ranks differently), so the bit-for-bit golden (`tests/fixtures/rehearsal_1205_golden.json`) is now pinned to
  the old families (`ROPLAY_GRASP_SEARCH=0` in `test_rehearsal_speed.py` / `test_split_rehearsal.py`): what it
  guards (the rehearsal speed-ups change nothing) is about that path.
- **Time: 2-4x faster per pick rehearsal** (wall 7-18 s vs 11-56 s), planning 2-10 s vs 3-33 s, mostly one try.
- **The 12-08 cans are now reachable cleanly from where the robot stood**: 80-160 grips of each pass stage 1 for the
  right arm (and the left arm reaches the can too), the planner's own checks pass them, and the rehearsal reaches,
  closes on and lifts the can. What fails is the hold (twin physics) -- see the next table.
- The bin at 101 cm: the right arm reaches it with the can held; the left arm misses it by ~2 cm (69 cm look) / ~4 cm
  (79 cm look), which the search now says in ~2 s instead of rehearsing.

### The same looks with a closer look (the item's spread 8 mm instead of the eyes' 15-18 mm), session

| look | before (old families) | after (search) |
|---|---|---|
| can 69 cm | PASS (`r:side25@+35~`) 14.5 s | PASS (`r:side20@+35~`) 12.7-17.4 s |
| can 79 cm | FAIL 45.9 s (right: slips, top out of reach; left: "l:side50: misses by 12.7 mm") | **PASS** (`l:side30@-35^36`, left arm, into the bin) |

So on these looks the last blocker was the eyes' position spread: 2 sigma = 36 mm a side of extra opening pushes the
can out to the fingertips (the finger fit backs the grasp 22-40 mm out of the hand) and it slips. A closer look
(the wrist camera; `SimSkills.pick` already returns "need a closer look" when no fit is possible at all, nothing acts
on it yet) is the next lever, not reach.

### Twin benches (`three_twin` optimistic, `realistic_twin --scene-only`), off vs on

Mode `after`, `--fetches 1`, rehearsal workers off, the kept 12-06 optimistic scenes and the realistic generator's
seeds; "off" = this branch with `ROPLAY_GRASP_SEARCH=0` (the old path, unchanged), "on" = commits 71e01f4..8ccec4a
(the optimistic demo_table runs re-run after the real-run `only=` fixes, which they had exposed). Paired by scene.

| bench | off: 3 in a row | off: items in the bin | on: 3 in a row | on: items in the bin |
|---|---|---|---|---|
| optimistic (`three_twin`, 10 scenes; must not drop below 8/10, 28/30) | 8/10 | 28/30 | **8/10** | **28/30** |
| realistic, scene only (`realistic_twin --scene-only`, demo_table 0-8; stopped there, see below) | 0/9 | 11/27 (41 %) | 0/9 | **13/27 (48 %)** |

- Optimistic, per scene: cube_right 0 gains its third item (off: the can's rehearsals failed; on: in); demo_table 4
  loses its cube: the rehearsal passed with `r:topb`, then the real run's re-plan of that grip from where the arm
  stood missed the pre-grasp by 53 mm (old families: `r:topa`, which re-planned fine). The rest the same. Safety:
  no violations either way, tube max 7-9 mrad.
- Realistic, per scene: 3 scenes gain an item (demo_table 1, 3, 4), 1 loses one (demo_table 8: a grip slipped
  where the old one's plan was refused, then the retry ran out), 5 the same. 'reach/planning' losses 9 -> 7 (of the
  asked items). The cube_right half was stopped (the Mac was at load 35-41 from other sessions; the bench's lanes
  ran 10x slower than normal) -- worth a full 20-scene re-run on a quiet machine before merging.
- Earlier rounds of these benches (kept under out/, not committed) found two bugs the looks bench hadn't: stage 2
  rejecting every search grip where the old families had a pass (-> the fall-back), and a real run not finding the
  rehearsed grip by name / seeding its pre-grasp badly (-> `only_match`, the seed as in stage 1). Before the fall-back,
  the optimistic bench was 1/6 three in a row.

### Reach envelope (`scripts/analysis/grasp_search_envelope.py`, the 12-08 69 cm look, the can moved along x beside the bin, planner only)

| line | old families: clean plan at x (m) | search: clean plan at x (m) | beyond the edge (search) |
|---|---|---|---|
| y -0.35 (right of the bin) | 0.75-0.90 (0.70: refused, the reach through unseen space) | **0.70-0.90** | 0.95: "move ~1 cm closer", 1.00: "~6 cm" |
| y +0.25 (left of the bin) | 0.70-0.95 | 0.70-0.95 | 1.00: "~6 cm" |

**Reach envelope gained: 0 cm outward** at 5 cm steps (out there the arm's reach is the limit, not the grip
families), **+5 cm inward** on the right line (a spot the old planner refused); the grips chosen are shallower
(side10-30 vs side25-50: fewer slips on round items) and the plans ~2x faster (5-33 s vs 16-123 s on a heavily
loaded Mac). The 12-08 failure was never the arm's reach: the can at 69-79 cm is well inside it.

## Waist lean

**Why the earlier torso rehearsals failed (0 of 25, 12-07, `docs/research/demo1_reach_anywhere.md`):** with the
chassis ~6 cm from the table edge in the crouch, a forward lean (the body pitch joints) brings the chest within
15 mm of the table edge (the planner wants 20-30 mm, the gate 20 mm), it puts `body_link4` into space the head can't
see (the planner's unseen check covered the arm only, so the gate refused it late), and the rest slipped like the
no-lean picks. So pitch leans are the wrong dimension at this stance.

**What the search offers instead (flag, off):** a waist *turn* (body_joint5, +-0.15 / +-0.3 rad), which brings one
shoulder forward without moving the chest toward the table. Each turn is checked before any grip uses it: the centre
of mass stays `COM_MARGIN` inside the wheels with the payload in the hand, the trunk keeps the gate's 20 mm + the
sag (`LEAN_SAG`) from the world along the turn, and the trunk and head stay out of unseen space (the check that was
missing). Turned grips are ranked after every unturned one (the planner's "lean only when the crouch can't" rule);
stage 2 checks the riding arms and the turned torso as before (`verify_in_scene`), the gate in the rehearsal.

**Measured (twin, `grasp_search_bench.py --torso`: the torso free in the rehearsal + waist-turn candidates, the item
spread 8 mm, session; 4 looks):** every waist turn passed the pre-checks above (stage 1 then offers 5x the grips:
~10,700 for the can, ~9 s), but no turned grip passed a rehearsal:

| look | with the torso free + turns | torso held (no turns) |
|---|---|---|
| can 79 cm | FAIL: all 6 tries (3 unturned, 2 turned `w-9`, right and left) "body_link4 20 mm into unseen space at discard:carry" | PASS `l:side30@-35^36` |
| can 69 cm | PASS `r:side20@+35~` (unturned, 1st try) | PASS, same grip |
| cube_1205 | PASS on the 3rd try (unturned; 1st slipped, 2nd: `arm_r_link4` into unseen space at the carry) | PASS 1st try |
| cube_left_1446 | left arm FAIL (`l:topbw-9` slipped, `l:side50@f0^12w+17` 1 mm short of the gap at the bin, `l:side40@f0^12w+9` body_link4 into unseen space at the carry); right arm PASS | PASS (left arm) |

What fails is the **torso moving during the carry** -- the drop planner's own leaning pass once the torso is free
(`GrabPlanner.plan_with`), turned or not: `body_link4` swings into space the head didn't see, the 12-07 failure
class, now at the carry. The waist turns at the grasp add nothing that passed here. **So: not shown safe; it stays
off** (and `ROPLAY_TORSO` too). Before trying again: the drop's lean needs the trunk's unseen-space check (as
`_lean_ok` does for the grasp) or a look that covers that space, then runbook step 6 on the robot.

## Time budget

The ask: the whole pick planning (stage 1 + stage 2) under today's typical (look ~10 s + rehearsal 20-80 s).

| | Mac (shared, load 3-9 when measured) | Thor (estimate) |
|---|---|---|
| stage 1, a box (~200-400 grips, one arm) | 0.25-0.4 s (~20 k IK row-iterations) | 0.4-0.8 s |
| stage 1, a round item, both arms (~2,100 grips) | 1-2.6 s (100-150 k row-iterations; the hard 12-08 look: its level grips all fail the unseen rule, the lazy loop goes deep) | 2-5 s |
| 'move closer' (nothing reaches) | ~1 s for the item, ~1-2 s for the bin | 2-4 s |
| pick rehearsal (stage 1 + stage 2 + physics), recorded looks | 7-18 s (was 11-56 s) | 12-35 s (was 79-213 s on 12-08) |

- Not met: the ~0.1 s target for thousands of candidates. Pure numpy on one core (no numba / JAX / Warp on the Mac or
  the Thor) does ~100 k IK row-iterations per 1-1.5 s; the lazy order keeps most looks to one chunk, but the
  exact checks (finger fit + a ghost-gripper model per distinct opening, `min_gap`, unseen) cost ~20-50 ms each and
  run on 12-40 candidates. The design note's learned prior is the way to ~0.2-0.5 s.
- Met: the whole pick planning is well under today's typical; a refusal comes back in seconds.
- Thor estimate: the 12-08 rehearsals took 79-213 s there and the same ones 48-56 s on the Mac with the old planner
  (1.5-4x; the Thor runs other jobs on its 3 cores and `rehearse_par` is off). I used 1.5-2x for stage 1 (numpy,
  single core) and the measured ratio for the rehearsal; measure on robot day (`timing` in every rehearsal record:
  `plan_s`, `rehearse_s`; `GraspSearch.last['ms']` per stage).
- The twin benches below ran with 3 lanes on a Mac other sessions pushed to load 35-41: their per-item rehearsal
  times are not comparable across lanes; the recorded-look rows above are.

## Open / next

1. **A closer look before a round item** (the biggest lever on the 12-08 cans): the finger fit's back-out at the
   eyes' 15-18 mm spread puts the can at the fingertips; at 8 mm both cans pass. Act on "need a closer look" (wrist
   camera) or tighten the eyes' spread for cans; the search could also say "need a closer look" when every grip it
   keeps is backed out more than ~25 mm (not done: that changes verdicts, it needs the robot's grip data first).
2. Stage 1's drop check is kinematic: the drop planner can still refuse with the held item near the bin's rim (79 cm
   look, right arm: the drop's waypoint 0 missed by 64-97 mm under the collision IK, though the free IK reaches it).
   Add the held item and the bin walls to the drop check.
3. The reach out of the parked arm is checked only as an order (joint move vs unseen space); stage 2 decides. The
   fall-back to the old families covers the rest; a cheap line-reach proxy in stage 1 would save stage-2 time.
4. Real-run re-planning of a box's top grip (`only=r:topb`) can miss where the rehearsal's plan reached (optimistic
   demo_table 4): the box's face / top letters follow the eyes' yaw reading, so the "same" name can be another hand
   rotation on the real run's look; the old names share this. Pass the rehearsed grip's geometry (its base-frame
   TCP and approach are already in the pick record) instead of its name.
5. Speed: the learned prior (`docs/research/grasp_proposer_warp_design.md`) and caching the ghost gripper per
   opening band would bring stage 1 to ~0.2-0.5 s.
6. Robot day: nothing new moves differently except (a) grips from the search (shallower on round items, raised on
   tall ones), (b) the joint move instead of the staging line when the line crosses unseen space -- both rehearsed,
   gated and replayed as before. Stage 1's report (counts per filter, times, kept grips) is on `GrabPlan.search` /
   `GraspSearch.last`; not yet copied into the pick record (a one-line hook in `SimSkills.pick`'s `data`, left for
   the merge); the rehearsal's `timing` (plan_s / rehearse_s) is logged as before.

## Files

- `roplay/motion/grasp_search.py` -- the search; `tests/test_grasp_search.py` -- FK vs MuJoCo, batched IK, sampler
  (old families an exact subset), neighbour avoidance, distance field, kept grips seeded and clear, the stage-1 time
  budget, the switch, 'move closer' (item and bin, through the planner).
- `scripts/analysis/grasp_search_bench.py` -- recorded looks, search off / on, session (right then left) and golden
  modes, `--sigma` (a closer look), `--torso` (waist turns).
- `scripts/analysis/grasp_search_envelope.py` -- reach envelope (planner only) along lines of the 12-08 table.
- `data/robot/a1/can_1208_155505/`, `can_1208_155643/` -- the 12-08 looks (scene files from the Thor's eyes dirs).
- `docs/research/grasp_proposer_warp_design.md` -- design for the offline Warp grasp proposer (5090-trained prior).
