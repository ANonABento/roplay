# Two-stage grasp search (12-08)

**Twin only.** Nothing touched the robot. Physics, the clearance gate (20 mm world gap, 8 mm self gap, unseen space),
the profile's safe ranges and |a|+|b| rules, the speed caps and `motion_timing.yaml` are unchanged. Branch
`grasp-search` (from g2-runtime 64782a8). Switch: `$ROPLAY_GRASP_SEARCH` (default **on**; `0` = the hand-made grip
families exactly as before). Waist turn as a candidate: on by default since 12-10 (`$ROPLAY_GRASP_LEAN=0`: off; was default **off**); it acts only where the torso is free.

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

## Follow-up 12-08 (branch `grasp-followup`): the closer look, rehearsed grip geometry, the pick record, the bench

Twin only, nothing on the robot. Safety code (safety / motion_gate / real_g2 / speed_* / profile / gate) untouched;
`RealG2.check_scene` as it was.

### 1. A closer look before the pick (`roplay/runtime/g2/closer_look.py`)

**When.** After a look chooses the item and before the session adopts it (`TableLive._look_for` -> `_closer_look`,
real arm only: the twin arm plans on the twin's own items). The trigger is the grip's own tolerance, not a new
number: the largest position spread at which a level side grip across the item's middle (the most forgiving side
grip) still fits at the full `sigma_k` (2) x spread clearance with the grasp backed out no more than the planner's
`FIT_BACK_PREFER` (10 mm) past where it sits with no spread (`spread_tolerance`, bisection on `fingers.fit_grip`).
The 12-08 cans: 12.4 / 11.9 mm against the eyes' 17.9 / 15.4 -> a closer look. Skipped where it can't help: a
tolerance under the eyes' own floor (`physics.pose_std` of a clean fit, 8 mm: a 74 mm cube's is ~6 mm) or no level
grip at all. `need()` costs 0.01 s (0.7 s the first time: the finger profile).

**What.** The eyes' own look again (no new pipeline): `eyes.look(phrase, aim=, frames=9, timeout_s=)` --
`eyes_scene.py --aim=<turn>,<pitch> --frames 9` (the warm worker takes them as the request's `more`, checked against
`REQUEST_FLAGS`) -> `capture_view.py --frames 9` (9 depth frames, their per-pixel median saved as the depth image;
read-only) and with `--aim` the head turned / pitched at the item (`closer_look.head_aim`: Gauss-Newton on the image
offset through the eyes' camera FK, clamped into the profile's safe ranges; the gate checked before each head move,
the head back after, as `head_sweep`). The item's refit replaces the first look's position, size and spread when it
reads the **same shape** and is surer (`merge`; table, bin, obstacles and views stay the first look's); the merged
scene is written beside the first look (`scene_closer.yaml`), so its capture time stays the first look's (the older:
freshlook judges it as before) and `RealG2.check_scene` checks it on adoption as any look.
**Real robot defaults:** on, without the head move (the same pose, 9 frames: moves nothing); the head aim only with
`ROPLAY_CLOSER_AIM=1` (nothing in a session moved the head by itself before: a robot-day check first).
`ROPLAY_CLOSER_LOOK=0` turns it off. Why not the wrist camera: ours send no depth (the profile's note) and the eyes
fit from depth.

**Bound and time.** Bounded by `SLOW_LOOK_X` (2) x this session's p95 look time (the first look's own until 3 are
measured) + the head's travel there and back at 0.3 rad/s + settling; past it the look is cut and the first look
stands. Says "Taking a closer look." once it runs past a look's usual time. Timed and logged (`[voice] eyes closer
look at obj_8 in 3.5 s (budget 20 s, aim ...): spread 17.9 -> 9.2 mm, merged`), kept in the look record (`closer`)
and the session's `closer_looks`. Twin, on the Mac: 2.3-4.8 s per closer look (render + the eyes' geometry). Robot
(estimate, not measured): a warm eyes look (~7-10 s on the Thor) + 0.3 s of frames, + ~3 s of head travel with
the aim.

**The 12-08 can fixtures through the real code path** (`scripts/analysis/closer_look_bench.py`: the first look is the
robot's scene file; `closer_look.take` with `TwinEyes` rendering the twin of that look from the robot's joints at
it, the eyes' own geometry and fit; then the session's rehearsal, right arm then left, search on; 3 sensor-noise
draws each):

| look | first look (robot) | closer look (twin) | rehearsal before -> after |
|---|---|---|---|
| can 79 cm (15:55), head aimed | 15.4 mm, FAIL (slips) | 9.0 mm cylinder, merged (3/3) | FAIL -> **PASS 3/3** (`l:side25@-20^36`) |
| can 79 cm, same head pose | | 9.1-9.2 mm cylinder, merged (3/3) | FAIL -> **PASS 3/3** |
| can 79 cm, twin depth noise 5 / 8 mm at 1 m, same pose | | 9.7 / 10.4-10.5 mm, merged | FAIL -> PASS 2/2 / 2/2 |
| can 69 cm (16:00), aimed or not | 17.9 mm, FAIL (slips) | **read as a box** (13.1-13.9 mm), not merged (6/6) | FAIL -> FAIL |
| can 69 cm, WHAT-IF (bench flag) the wrist-camera pad off | | 9.1-9.2 mm cylinder, merged (6/6) | FAIL -> PASS 6/6 (`r:side20@+50~`) |

- **The 69 cm can is a perception finding, not the spread:** at this look's arm pose the parked right gripper's
  camera link sits near the can, and the eyes' self-filter pad around it (`self_filter.BODY_PADS`, 6 cm: the real
  wrist camera module, cable and bracket) cuts the near part of the can's top; the top's outline then reads square
  (`_top_outline` score ~0 vs -0.17 without the pad), the cylinder test is skipped and the eyes fit a box. Shown:
  `robot_cut="none"` or the pad off -> a round top, a cylinder at 9.1-9.2 mm, and the pick passes. The merge's
  same-shape rule keeps the first look then (a closer look that reads another thing is not used). Not changed
  here (the eyes' self-filter is the eyes' call): the real look did read a cylinder, so on the robot it may or may
  not happen; the log says which.
- **What the twin can and can't say:** the twin's head depth is cleaner than the robot's: a twin look of these
  cans gives ~9.2-9.6 mm where the robot's gave 15-18 (the eyes' own fit residual: 0.6-0.8 mm in the twin vs ~4-5 mm
  on the robot). In the twin, 9 frames take the fit term from 1.6 to 1.2 mm (2 mm/1 m noise), 3.4 -> 1.7 (5 mm),
  5.6 -> 2.5 (8 mm), and the head aim adds ~0.3 mm. On the robot the closer look's spread has to be measured: if
  its residual (~3.7-5 mm on these looks) is mostly per-frame noise the 9 frames roughly halve it (-> ~12-13 mm,
  still well over the ~9 mm these cans pass at), if it is systematic (edges, the self-filter, the mask) nothing here
  moves it. So on the robot this closer look is the plumbing and the measurement; whether it gets these cans to ~9 mm
  is open (robot day: one `capture_view.py --frames 9` look of a can, the log's two spreads). The rehearsal's pass
  threshold on the 79 cm can is ~9.0-9.2 mm (9.3 failed, `grasp_search_bench.py --sigma`).

### 2. A real run replays the rehearsed grip's geometry (open item 4)

`grasp_search.RehearsedGrip`: the pick receipt's `grip_geom` (the three waypoints as fitted, relative to the item's
centre in base_link, approach, finger axis, opening / stall / back-out / side / width spread). `RehearsedSkills.pick`
and `pick_place` hand it to the real pick as `only_grip` (by name when absent), and `GraspSearch._only` replays it
(the IK seeded as stage 1 seeds) instead of re-deriving the grip from the real run's look. The hand-made families
(search off, the fall-back) still filter by its name. Test: a box's `r:topa` re-planned by name on a look that reads
the yaw 90 deg on comes out the hand turned ~90 deg; by geometry it is the rehearsed waypoints and finger exactly
(`tests/test_rehearsed_grip.py`).

### 3. Stage 1's report in the pick record (open item 5)

`SimSkills.pick` puts `report_brief(plan.search)` in the receipt's data (`search`: counts per filter, times, kept
grips cut to 12, the one that passed); `RehearsedSkills.rehearse_pick` keeps it (and `grip_geom`) in its record, so the
session record's `rehearsals` and the a4/picks record (the console's plan view) show it.

### 4. The realistic bench, search off vs on (open item from "Twin benches")

`python -m roplay.orchestrator.realistic_twin --scene-only --fetches 1`, both tables x seeds 0-9 = 20 scenes, each run
with `ROPLAY_GRASP_SEARCH=0` and `=1` on this branch (so both arms have the closer look and the pick-record changes;
"on" also has the geometry replay), rehearsal workers off, 3 lanes on a quiet Mac (load 2-4), ~0.5-2 min a scene.

| | off: 3 in a row | off: asked items in the bin | on: 3 in a row | on: asked items in the bin |
|---|---|---|---|---|
| demo_table 0-9 | 0/10 | 7/30 | 0/10 | **10/30** |
| cube_right 0-9 | 0/10 | 10/30 | 0/10 | **12/30** |
| all 20 | 0/20 | 17/60 (28 %) | 0/20 | **22/60 (37 %)** |

- Paired by scene: on gains an item in 7 (demo_table 1, 3, 4, 8; cube_right 3, 4, 6), loses one in 2 (demo_table 7,
  cube_right 9), the same in 11. demo_table 4 (the scene that showed the top-grip re-plan miss) gains its item.
- Losses by reason, off -> on: reach/planning 21 -> 15, grip (slips) 7 -> 4, perception 13 -> 16 (the eyes on the
  twin render: items not found / not usable; the same looks, more fetches got that far), other 2 -> 3.
- Safety: 0 violations either way. False "in the bin": 0 either way.
- Closer looks: 13 (off) / 15 (on), on 7 scenes, 2.5-4 s each; 5 merged, the rest "no surer" (twin spreads ~9.6 mm
  against tolerances of 8.4-9.2 mm for those items) or a shape disagreement (first look stood).
- Still 0/20 three in a row: one fetch per item, and every scene lost at least one item. Raw results:
  not committed (scratch), regenerate with the command above.

## Open / next

1. **A closer look before a round item** (done in the twin, see the follow-up; the robot's own spread after it is
   the open question): the finger fit's back-out at the
   eyes' 15-18 mm spread puts the can at the fingertips; at 8 mm both cans pass. Act on "need a closer look" (wrist
   camera) or tighten the eyes' spread for cans; the search could also say "need a closer look" when every grip it
   keeps is backed out more than ~25 mm (not done: that changes verdicts, it needs the robot's grip data first).
2. Stage 1's drop check is kinematic: the drop planner can still refuse with the held item near the bin's rim (79 cm
   look, right arm: the drop's waypoint 0 missed by 64-97 mm under the collision IK, though the free IK reaches it).
   Add the held item and the bin walls to the drop check.
3. The reach out of the parked arm is checked only as an order (joint move vs unseen space); stage 2 decides. The
   fall-back to the old families covers the rest; a cheap line-reach proxy in stage 1 would save stage-2 time.
4. (Done: `RehearsedGrip`, see the follow-up.) Real-run re-planning of a box's top grip (`only=r:topb`) can miss where the rehearsal's plan reached (optimistic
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
