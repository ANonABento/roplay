# Demo 2 in the twin (B0/B1): research, failure review, props list

Owner: the demo-2 twin session (`docs/handoffs/demo2_twin.md`). Date: 2026-12-01.

## 1. How the best do long-horizon mobile pick-and-place (2024-2026)

| Work | What it does | What we'd reuse |
|---|---|---|
| **HomeRobot OVMM** (Meta, [arXiv 2306.11565](https://arxiv.org/abs/2306.11565)) + 2023 challenge reports ([Team KuzHum, 2401.12048](https://arxiv.org/pdf/2401.12048)) | Navigate, pick a novel object, place it on a receptacle; sim + real Stretch. Baselines ~20 % real. | Their failure breakdown: of episodes that reached *place*, 25 % were **unstable places** and 22 % **missed receptacle**. Placing is where long chains die. We grade the same way (from sim truth, per stage). |
| **ManiSkill3 MS-HAB** ([arXiv 2412.13211](https://arxiv.org/abs/2412.13211)) | GPU Home Assistant Benchmark with real grasping (no magic grasp) on Fetch. | **Event-log failure taxonomy**: mutually exclusive, collectively exhaustive modes per skill (contact / grasped / dropped / excessive collision). We adopt this for `grade_twin.py --causes`. |
| **BEHAVIOR-1K challenge** (Stanford, NeurIPS 2025, [site](https://behavior.stanford.edu/challenge), [winner report 2512.10071](https://arxiv.org/abs/2512.10071)) | 50 long household tasks, R1 Pro wheeled humanoid, 10k teleop demos. Winner ~26 % q-score. | Confirms learned whole-task policies are still far from a demo bar; for a scripted-skill demo the planner + grader route is right. Partial-credit q-score idea: we keep a per-stage score. |
| **cuTAMP** (MIT/NVIDIA, RSS 2025, [arXiv 2411.11833](https://arxiv.org/abs/2411.11833)) | GPU-parallel TAMP: samples many placement / grasp seeds per plan skeleton, optimises them in a batch with differentiable costs (collision, stability, reach). | The core idea for us: **sample many placement poses and score them all against reach + collision before committing**, rather than a fixed 6-spot grid. Placements are 3-DoF + yaw, like ours. |
| **SPaSM** ([arXiv 2510.07674](https://arxiv.org/abs/2510.07674)) | Optimises placement and trajectory jointly (cuTAMP's split misses coupled constraints). | Our tray failure "spot is free but 3.5 cm out of reach with the burger" is exactly that coupling: pick the spot *by* its reach check. |
| **ORLA\*** ([arXiv 2309.13707](https://arxiv.org/abs/2309.13707)) | Mobile rearrangement with lazy A*; a learned StabilNet scores whether a placement will stay put. | A **stability check before release** (in our twin: a short physics rollout of the item at the spot). |
| **SMMP / scene-kinematics** ([arXiv 2508.18627](https://arxiv.org/abs/2508.18627)) | Tri-level planner (task, optimisation motion, refinement) for 14-step mobile tasks. | Base placement chosen jointly with the arm (we already shift the base per stance). |
| **Non-prehensile tray transport** ([TUM, 2408.16420](https://arxiv.org/abs/2408.16420); [Heins & Schoellig 2606.10039](https://arxiv.org/abs/2606.10039)) | Plan tray motion so riders don't slide (friction cone constraints, acceleration limits). | Our hand-over *slides* the tray on the counter; the same rule applies: bound the push acceleration by μ·g of the riders. |
| **cuRobo** (NVIDIA, [curobo.org](https://curobo.org)) | GPU collision-free motion generation. | Not now: our planner already rehearses joint paths in MuJoCo; cuRobo is the upgrade path for free-space moves in clutter on the Thor. |
| **AgiBot G2 convenience-store trial** ([Robot Report](https://www.therobotreport.com/six-agibot-g2-robots-complete-1730-tasks-in-24-hour-shanghai-convenience-store-trial/)) | 6 G2s, 24 h, restock / coffee / hot food, 1,730 tasks (vendor-reported). | Shows the G2 does counter work with vendor skills; no detail on placement. |

**Recommendation.** No maintained open-source project drops into our MuJoCo + mink stack for
placement. Keep our planner; borrow three ideas, all in a new module the skills call (so
`roplay/motion` and `skills.py` stay with the arm session):
1. **Many placement candidates, ranked by the reach + collision check** (cuTAMP/SPaSM), not a
   fixed grid sorted by distance.
2. **A stability check before letting go** (ORLA*): in the twin, a quick physics rollout of the
   item released at the spot (does it stay upright and on the tray?).
3. **A cause taxonomy for every failed run** (MS-HAB), so each fix is aimed at the biggest bucket.

## 2. The current twin sweep, failures by cause

`scripts/grade_twin.py --seeds 0-9` (scripted decisions, 10 seeds x 3 personas, demo booth). Each
failed run now gets a cause (`--jobs N` runs in parallel; the label is the first problem that
wasn't recovered from: a pick that failed but whose fetch went on with another item doesn't count).

**Run sweeps from a frozen copy of the tree.** Other sessions edit `sim/robot.py`,
`runtime/navigation/*` and the robot profile while a 30 min sweep runs; the same seed then gives
different results run to run. From a snapshot (rsync the repo + `data/twin`, `PYTHONPATH=<snap>`)
two runs of a seed come out identical.

### Baseline, 2026-12-01 (HEAD 4b0ebb6 + others' work in progress): 6/30 = 20 %

| Cause | Runs | What happens |
|---|---|---|
| Burger box too wide for any grip | 6 (+ recovered in 12 more) | Short side >= ~9.5 cm: no pinch has a clear approach. Seeds 2, 9 have only wide boxes. |
| No free spot on the tray | 7 | 6 fixed spots, circle-around-corners spacing; a burger set in the middle of a 32 x 24 cm tray left "no room" for the cup though 11 cm was free. |
| Hand-over: tray didn't move | 4 | The planned push stance has a base shift; the planner's reach dry-run (A3) skips stances with a shift; the fast reach slid onto another arm shape, ended 289 mm off, the fingers never closed. |
| Drive to the trash blocked | 4 | The last leg arrives at -49 deg; the turned footprint (needs 52 cm) sweeps the side wall 47 cm from the stand: obstacle stop, 5 s, give up. |
| Tray out of reach / soda tipped | 2 | |

### Progress (30 runs each; one sweep is good to about +-10 points: a few mm of docking flips a pick)

| Sweep | Tree | Burger box | Pass | Biggest causes |
|---|---|---|---|---|
| baseline | HEAD + WIP | guess 10 cm +-10 % | 6/30 = 20 % | tray full 7, no grip 6, drive blocked 4, hand-over 4 |
| fix1 (live tree, not frozen) | + packing, venue, hand-over retry | guess | 12/30 = 40 % | no grip 9, soda dragged off its feet 4, tray reach 3 |
| fix2 | snapshot | guess | 8/30 = 27 % | no grip 16 (the wider scene margin re-drew boxes: same lottery, other seeds) |
| fix2 mini | snapshot | 7 x 7 x **5** cm | 0/30 | too low to grip (+ a planner divide-by-zero, fixed) |
| fix3 | snapshot | **8.5 x 8.5 x 7** | 18/30 = 60 % | tray reach 5 |
| fix5 | snapshot after navigation's commit 9389d66 | 8.5 | **0/30** | every carry refused: "an arm sticks out 0.13-0.28 m past the base" |
| fix6 | fix5 with the pre-9389d66 `sim/robot.py` | 8.5 | 11/30 = 37 % | tray reach 8 (incl. the first item: the tray's far half ~0.94 m away) |
| fix7 | + tray set down long side along the counter | 8.5 | **16/30 = 53 %** | hand-over 3, burger pick reach 3, drive blocked 2, box landed on the tray's edge 2 |

The 0/30 after 9389d66 isn't the counter job's: navigation now refuses to drive while a held item
sticks out past the base, and the arm session's `SimSkills._carry` leaves it out there (navigation's
own fries flow saw the same: "carry step leaving the item out", handed to the arm session). Until
`_carry` brings the item inside the footprint (or the carry pose takes it), nothing can be carried.

### Overnight sweep, 2026-12-02 (seeds 0-29 x 3 personas = 90 runs each, burger box 8.5 x 8.5 x 7 listing)

| Tree | Pass | rookie | hothead | burnout |
|---|---|---|---|---|
| A: HEAD c766c3d (navigation's carry fix in) + my changes | **51/90 = 57 %** | 15/30 | 17/30 | 19/30 |
| B: same, with the pre-9389d66 `sim/robot.py` | 49/90 = 54 % | 17/30 | 19/30 | 13/30 |

c766c3d brought carrying back (0 % -> 57 %), and A is now level with the old robot. The bar is still 80 % per persona.
Causes in A (39 failures), biggest first:

| Cause | Runs | What happens | Owner |
|---|---|---|---|
| Driving refused with a held item | 12 | "no room to bring the arms in here" (6, 4 of them at drinks); "an arm sticks out 0.31-0.35 m past the base and there's no route that wide" (6, to the counter / trash) | navigation + arm (`_carry`) |
| Hand-over | 8 | the tray push stops early: "the tray only moved 0-14 cm" (4); a rim 236-254 mm out of reach (2); the soda re-pick misses by 4-400 mm (2) | arm (`_reach_miss` at the shifted base) + mine (push) |
| Pick reach | 7 | "couldn't reach the grasp point" 29-102 mm off (6: burger 5, at seeds 5 and 17 for every persona, so it's the scene, not luck); "no grip has a clear approach" (1) | arm |
| Tray reach on place | 4 | waypoint misses 4-20 mm (2); no clear approach for the soda (2) | mine (spots) + arm |
| Place tipped / tipped after | 4 | a soda falls over on the tray or on the floor | mine (spots) / arm (release) |
| Rest | 4 | a soda slips out at lift; a bin miss; the order not served (2) | arm |

B's biggest cause is the old robot's "drive blocked" (10 of 41). The two trees score about the same, so going back to the old navigation wouldn't help.
Nothing here was tuned for single seeds.

### Second round, 2026-12-02 (same 90 runs, frozen snapshots)

| Tree | Pass | rookie | hothead | burnout |
|---|---|---|---|---|
| HEAD 7684683 (navigation's "room behind" fix) + my first round | 56/90 = 62 % | 17/30 | 20/30 | 19/30 |
| + the three changes below | **62/90 = 69 %** | 23/30 | 20/30 | 19/30 |

It gained 6 runs and lost none. Tray reach on place went 6 -> 1.

- **Wrist turn on the tray**: when no straight put-down reaches, the same tray spots are tried with the
  wrist turned about the vertical (as the bin and table already do); the planner checks the turned
  fingers against what's on the tray.
- **A second push for a short one** (`hand_over`): if the tray slid less than the 15 cm it needs, the push
  is planned again from where the tray now is, only as long as what's left. It helps when the first
  push slipped. It doesn't help when the arm runs out of reach: then the second push stops short too
  (see the arm request in section 5).
- **"It slipped out on the way"**: `place` / `discard` first check that the held item is still at the
  hand. Seed 11's burger fell to the floor on the drive from the burgers stand; it used to come back as
  "tipped over" at the tray. It's now its own cause (`carry_drop`), and the brain hears the truth.
- The sweep JSON keeps every failed step's numbers (`detail`): reach misses, how far the tray slid, the
  follow-up push's reason. A failure explains itself without a re-run.

Left (28 failures): driving with an arm out 0.3 m (6, arm `_carry`); hand-over 6 (pushes stop 9-14 cm
short of their end: 3; a rim 160-254 mm off after the retry: 3); pick reach 6 (arm); carry drop 2;
soda tipped on the tray or after 3; other 5.

### Arm session, 2026-12-02 (same 90 runs, 8.5 cm box, frozen copies on the 5090)

| Tree | Pass | hothead | rookie | burnout |
|---|---|---|---|---|
| carry fix only | 62/90 = 69 % | 19/30 | 22/30 | 21/30 |
| + line checks, strict grasp line, shifted reach dry-run, pick retry | 69/90 = 77 % | | | |
| a75b57d (+ joint-space reach / RRT, retreat path, finer sweep checks) | **74/90 = 82 %** | 24/30 | 26/30 | 24/30 |

Left in a75b57d (16): soda knocked over 5 (seed 18 for every persona: the free hand at the ready pose
grazes soda_cup_1 while docking at drinks, navigation's item in section 5); burger pick 5 (seeds 11, 21:
the strict grasp line wouldn't rehearse at run time, and the retry's success was reported as a miss when
the customer stopped it mid-lift, fixed in 3af9cc0); tray reach 3; place tipped 1; hand-over 1; no room
to fold 1.

## 3. Props to buy or make (B0)

The twin's props now come from `configs/venues/props.yaml` (each prop says where its numbers came
from: `guess` +-10 %, `listing` +-4 %, `measured` +-2 %). Today they're all guesses. When the props
arrive, measure them and fill the file in; the sweep re-runs on the real sizes.

**Which boxes the G2 can pick** (`scripts/box_size_bench.py`, burgers station, 4 seeds per size,
picks held, 2026-12-01):

| width \ height | 5 cm | 6 cm | 7 cm | 8 cm | 9 cm |
|---|---|---|---|---|---|
| 6-8.5 cm | 0/4 | 4/4 | 4/4 | 4/4 | 4/4 |
| 9 cm | 4/4 | 4/4 | 4/4 | 4/4 | 3/4 |
| 9.5 cm | 1/4 | 3/4 | 4/4 | 4/4 | 4/4 |
| 10 cm | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 |

**Buy spec: short side 6-9 cm, height 6-9 cm.** At 5 cm tall only a top grip is left, and it can't
reach down that far over the 0.76 m table (A3 reach work may change that). At 10 cm nothing fits.

**The burger box is a decision, not a measurement.** The OmniPicker opens 120 mm, and its inner finger
links leave ~100 mm usable, so the twin finds no pinch for a box whose short side is over ~9.5 cm.
Standard burger clamshells are 4 x 4 in (10.2 cm) or 4.5 x 4.5 in (11.4 cm): too wide. Options:

| Option | Size | Grip | Note |
|---|---|---|---|
| **A. A small square box, 8-9 cm wide, 6-8 cm tall** (recommended) | e.g. 3.5 x 3.5 x 3 in; no burger clamshell I found is that size, so a small kraft/cupcake-style box, or fold one from card with a printed burger label | side pinch, any side | In the window above with margin; the twin sweep in section 4 uses 8.5 x 8.5 x 7 cm. |
| A2. Mini burger / slider box | 2.75 x 2.75 x 2 in (7 x 7 x 5 cm), e.g. [Restaurantware kraft mini burger box](https://www.restaurantware.ae/products/kraft-paper-mini-burger-box-2-3-4-x-2-3-4-x-2-100-count-box); 2.5 in [slider box](https://restaurantware.com/products/kraft-paper-slider-box-2-1-2-x-2-1-2-x-2-100-count-box) | none today | Too low (5 cm): 0/30 in the twin sweep. Would work stacked on a 2 cm base. |
| B. Standard clamshell | 4 x 4 x 3-3.75 in, e.g. [Southern Champion 4x4x3](https://www.webstaurantstore.com/microwavable-hinged-white-paper-take-out-container-4-x-4-x-3-pack/999CLAM443.html), [Restaurantware 4x4x3.75](https://www.restaurantware.com/products/kraft-paper-burger-box-ripple-wall-4-x-4-x-3-3-4-100-count-box) | none today | Needs a new way to hold it (corner pinch, lid-hinge pinch, or two hands): a grasp-data question (A3), weeks not days. |
| C. Burger in a paper wrap | soft, ~9 x 9 x 5 cm | squeeze | Soft items aren't in the twin yet. |

Everything else (listing sizes; measure on arrival):

| Prop | Buy | Measure for the twin |
|---|---|---|
| Tray | 10 x 14 in fast-food tray, e.g. [Choice 10x14 (35.6 x 25.4 x 1.9 cm)](https://www.webstaurantstore.com/choice-10-x-14-gray-plastic-fast-food-tray-pack/999FT1014GYBX.html) | outer x / y, rim height + wall thickness, mass, base friction on the counter top (tilt test: angle where it starts sliding) |
| Soda cup | 16 oz paper cold cup + lid, filled (~350-450 g) | top / bottom diameter, height, filled mass |
| Fry carton | medium fry scoop carton | x / y / z, mass with fries (or a stand-in fill) |
| Burger box | option A above, with a slider or a weighted stand-in inside | x / y / z, mass |
| Bin | the real bin | opening x / y, height |
| Booth | tape measure or a LiDAR scan: every table's centre, size, height; bin spot | goes into `configs/venues/demo_booth.yaml` (B0 test) |

The real booth also needs the room the twin now checks: a stand with no table in front (the trash
spot) needs 52 cm clear all round so the robot can turn on it (`venue.TURN_RADIUS`).

## 4. What I built (Phase 2, first round)

All in files this session owns, plus two thin hooks in `sim/skills.py` (shared with the arm
session; marked in the code):

1. **Tray packing** (`roplay/sim/placement.py`, called from `SimSkills._surface_spots` for the
   tray): candidates on a 1 cm grid; real footprints (boxes as rectangles at their yaw, cups as
   circles); the held item plus its two open fingers along the actual finger axis (a 9 cm cup is let
   go with the fingers 12 cm apart: the approach check needs room for them); a 3.5 cm strip along the
   near rim kept free for the hand-over's pinch; corners first (the first item leaves one big free
   area), far side before near, the holding arm's side first; 6 spread-out spots go to the planner.
2. **Hand-over retry** (`SimSkills.hand_over`): if the grab aborts at reach (fingers never closed),
   bring the hand in, plan again without that grip from where the base now is, try once more; the
   receipt says "couldn't reach the tray's rim" instead of "the tray only moved 0 cm".
3. **Room to turn at a table-less stand** (`venue.check`, `TURN_RADIUS = 0.52`), random booths place
   their trash stand with it, and the demo booth passes it under +-3 cm furniture jitter (300/300):
   counter 1.0 m long (was 1.2), bin 32 cm in the corner, trash stand at (0.57, -0.96).
4. **Props catalogue** (`configs/venues/props.yaml`, `scene.load_props`, `$ROPLAY_PROPS`,
   `grade_twin.py --props`): every prop says where its size came from; size spread follows that.
5. **The tray is set down long side along the counter** (`props.yaml` tray dims are x = toward the
   customer): with the 36 cm side pointing away, its far half was ~0.94 m from the base and two
   items had to go one behind the other. The push skill's rim keypoints scale to the tray's size.
6. **Packing also keeps the gripper body clear** (soft: spots where the hand behind the item would
   sit over the burger rank last; the planner's own gripper check decides), 10 spots to the planner.
7. **Two crash guards**: `hand_over` when stopped between stations (KeyError ''), and the planner's
   base nudge on a pure height miss (`motion/stance.py _nudged`, divide by zero).
8. **Scene: items keep out of the free hand's backing strip by docking error too**
   (`scene.HAND_CLEARANCE` 3 -> 7 cm).
9. **`grade_twin.py`**: `--jobs`, `--props`, a cause per failed run, every failed receipt's text kept,
   per-persona counts. **`scripts/box_size_bench.py`**: pick-only bench over box sizes.

Tests: `tests/test_demo2_twin.py` (packing x5, venue x3, props x1); `tests/test_venue.py`,
`tests/test_scene.py` still pass.

## 5. Requests to other sessions (not edited by me)

- **Navigation (`runtime/navigation/trip.py`)**: when leaving a table, the free arm stays at the
  ready pose while the base backs off, and its gripper hangs to ~0.90 m: it drags any cup taller
  than ~14 cm in its strip (twin seed 1: docked 4 cm sideways, the left gripper's inner link pulled
  a soda off its feet, nobody noticed until the grader). Ask: lift (or fold) the free hand above the
  tallest item on the table before backing, or check the backing sweep against the items.
  Also seen once while `posture.py` was being written: "Stopped on the way to drinks: no room to bring
  the arms in here" (seed 9 Rookie).
- **Arm (`motion/stance.py` `_reach_miss`)**: the reach dry-run is skipped for any stance with a
  base shift; dry-run it at the shifted base pose instead (`planning_state`-style qpos with the base
  joints moved). Then the hand-over retry above becomes a rare path.
  **Done (arm session, 812d170):** dry-run at the shifted base. It also checks that the arms stay clear
  along the whole reach. The grab now reaches straight to the planned joints, or around obstacles by
  a planned joint path.
- **Arm (`sim/skills.py` `_carry`)**, blocking demo 2 since 9389d66: bring the held item inside
  the base footprint before driving (navigation now refuses otherwise; carry errors up to 0.3 m).
  **Done (812d170):** one rehearsed rise-then-swing-in to a carry spot. The wrist may turn about the
  vertical (the item stays upright), and the spot is checked with navigation's own measure for the
  holding arm. The "an arm sticks out 0.3 m" refusals went from 6 (cur1) to 0 (cur2, cur3).
- **Arm (pick reach)**: the most common remaining pick failure is the fast reach sliding onto another
  arm shape ("couldn't reach the grasp point, 79-272 mm off"). The pick then backs off cleanly, but
  `fetch` gives up instead of trying the next item or a re-plan without that grip.
  **Done (812d170):** the reach is a joint move onto the planned arm shape. A pick whose hand
  doesn't get there re-plans once without that grip. Only a rehearsed line goes in among the items.
- **Arm (hand-over push reach)**: the push's end isn't checked against the arm's reach. In 5 runs
  the hand stopped 9-14 cm short of it (`tcp_err_m.lift`) and the tray slid only 11-14 cm of the 15
  needed. A second push from the new spot stops short too. Ask: dry-run the push to its end when
  ranking rim grips, and prefer stances (or a small base step in) where the whole push reaches.
  **Done (812d170):** every straight line of a grab (the push included) is rehearsed at plan time.
  `handover_reach` went from 5 (cur1) to 0 (cur2).
- **Arm / navigation (carry drop)**: seed 11: the burger box slipped out of the hand on the drive from
  the burgers stand to the counter (found on the floor near the burgers stand). `place` now reports it,
  but the grip shouldn't let go while driving.

## 6. Parked (2026-12-02, until B1 passes 80 % per persona)

- **Two-handed tray carry**: lift the loaded tray by both rims and carry or hand it to the customer, as
  staff do. It replaces the one-hand push (6 of the 28 failures in round 2) and looks natural. Needs a
  two-arm grab and both hands moving together in `roplay/motion/` (arm agent's). Later: bagging (one
  hand holds the bag), handing over a lidded drink.
- **Long jobs**: burger assembly waits for grasping learned from data (soft, floppy parts; no
  hand-tuned grasps). One that fits the current skills: a **multi-order rush** (2-3 customers, a queue,
  changes of mind across orders) as a grade_twin scenario.

## 7. Shelf drink (2026-12-02, demo 2's first new action)

"A ginger ale, please": the robot drives to a 5-level chrome wire shelf, finds the named can among
look-alikes, picks it, carries it to the counter tray and hands the tray over. The customer may
change their mind mid-reach ("actually, sparkling water").

### What's built
- **Venue** `configs/venues/demo_booth_shelf.yaml`: the demo booth plus a `shelf` station (the
  default `demo_booth.yaml` is unchanged until every demo-2 sweep re-baselines together). Making room
  meant shortening the drinks table to 0.7 m at x 0.35. The layout passes `venue.check()` under 500
  furniture jitters. `venue.Table.levels` holds the deck heights. A shelf is a table with levels:
  `surfaces()`, `surface_under(z)`, `headroom()`, `holds(p)`. Plain tables are unchanged, and a
  table given only `levels` also loads.
- **Shelf** (`scene._wire_shelf`), **measured by the user (2026-12-02): deck 59 x 34 cm, decks at
  ~150 / 115 / 79 / 44 / 8 cm, 2 cm posts, deck wires 2.1 cm apart (2.8 cm at the sides), a 2 cm band
  under each deck.** 4 posts. Per deck: the wires, a front and back band (top rod, bottom rod,
  zigzag), side rods and two supports, in chrome. Only 25 geoms collide (posts;
  per deck a thin plate at the wires' tops plus the front and back truss's top and bottom rods). The
  arm planner's collision limits cost one `mj_geomDistance` per geom pair, so the first version, with
  every wire colliding, took over 10 min to plan one can. Fingers can still catch in the gap
  between the band's rods and on the rod under the deck above.
- **Cans** (`scene.stock_shelf`): the standard 355 ml can (66 x 122 mm, 54 mm lid) as one convex mesh
  (`configs/items/soda_can_355`: no vendor can model exists; YCB's cans are food tins). Each can
  has a printed label band and lid (visual only). 7 look-alike brands (coke, diet coke, ginger ale,
  sprite, sparkling water, tonic water, root beer) share the same can; only the colours differ.
  Placement: rows along the front of each stocked deck, random spacing, a random offset from the
  front edge, sometimes a back row, every brand at least once. Shelves draw from their own random
  stream, so the rest of a seed is unchanged (tested).
- **Answer keys**: `props.yaml` (`drink_can`: `listing`; `wire_shelf`: `measured`) and the venue
  file hold the measurements. Robot code never reads them. The robot finds the
  decks and cans by depth and the labels with its eyes. The twin reads them to build and grade.
- **Flow** (`roplay/sim/shelf_drink.py`, `grade_twin.py --scenario shelf`): the same brain,
  toolbox, reflex lane and personas as the burger order. The shelf's labels go on the menu
  (word = label) and are stocked at the shelf station. The change of mind comes at `pick:reach`
  (hand empty) on even seeds and at `pick:lift` (can in hand) on odd seeds. With the can in hand,
  the Rookie and the Slacker put it back on its deck (`shelf_spots`: where it came from first) and
  the Hothead puts it on the tray anyway. The grader adds a `shelf` check: nothing knocked over on
  the shelf, and a put-back can is on a deck, upright.
- **Find by name**: `look` returns labels, and `fetch` / `pick` resolve the spoken name to a label
  through `WorldState.resolve` (any noun phrase, any station). In the twin the labels are the twin's
  truth (`source = "sim_truth"`); on the robot the eyes fill the same field (open-vocabulary
  segmenter given the phrase, or the vision decider reading the cans). The first scenario run served
  a **tonic water for "sparkling water"**: resolve took any label sharing a word. Fixed in
  51f6803: exact label, then the share of the name's words, then the fewest extra words; equally good
  but different labels come back ambiguous ("water": sparkling or tonic?), so the brain asks
  instead of guessing.
- **LiDAR dock at a wire shelf** (`runtime/navigation/dock.py`, now this session's): behind a wire
  shelf the wall is the densest straight line in the 5-60 cm band (the shelf gives ~1500 points in
  3 sweeps from its posts and truss bands; the wall gives ~8000). The dock fitted the wall and asked
  for a 0.68 m "re-dock" (fault). Now the face must lie within 10 cm of where navigation expects it
  (the stand spot, then each fit minus the move just made). 15 cm let the drinks table beside the
  shelf, 14 cm nearer, pull the fit 7 cm sideways.
  **At the measured size (2 cm posts, 59 cm deck) the dock ended up to 6.6 cm sideways.** Three causes,
  all general (b06fd3d):
  1. The sideways fit never got its turn. A wire shelf's face (two thin posts, a few rods) gives a
     line whose angle scatters ~1-2 deg from one sweep to the next. The dock squares up before it
     rolls sideways, and it kept "squaring up" to that noise until it ran out of steps (seeds 2, 4:
     four turns, 37 mm off). The fit now reports its angle uncertainty (from the scatter of each
     4 cm piece of the face), and a turn smaller than twice that is skipped.
  2. The angle itself: a post gives hundreds of points at one end, and they tilted the
     least-squares line. The face's line is now fitted on the median of each 4 cm piece, so every
     piece counts once.
  3. The ends: LiDAR range noise (2 cm) lies along the ray, and at the face's ends the rays are
     slanted (~30 deg), so the noise smeared the post's points past the end (the face measured
     0.57-0.61 m for 0.59). Each point is now slid back along its own ray onto the fitted line
     before the ends are read (`measure` passes the sensors' positions).
  Twin, seeds 0-10 at the real size: normal <= 1.1 cm, side <= 1.9 cm, yaw <= 1.1 deg (before: up to
  4.7 cm side, 2.5 deg). The test now checks 3 seeds at 2.5 cm. All navigation tests (real tables)
  still pass.

### Reach study (`scripts/shelf_reach.py`)
One trial = one can: home -> shelf (LiDAR / stand dock) -> pick the seed's random front-row can
(GrabPlanner, torso free, base shift allowed) -> carry -> counter -> tray. Contacts with the shelf's
bars are recorded every physics step, plus neighbours moved > 2 cm or tipped. A trial passes only
if the can is on the tray, nothing was knocked and no bar was hit > 2 mm.

**At the measured size (59 x 34 cm deck; commit b06fd3d, frozen `~/roplay_shelf3` on the 5090 and
the same tree on the Mac; LiDAR dock; arms tucked to dock; 3-4 cans 5-8 cm apart):**

| Deck | Picked (held) | Pass end to end | Left |
|---|---|---|---|
| 150 cm | 18/20 | 9/20 | the free left arm touches the shelf as the robot leaves 6 (2-3 mm); place IK failed 2 (NoSolutionFound); a neighbour moved 1 |
| 115 cm | 12/20 | 6/20 | no reachable grip 5; a neighbour knocked 3; tray place with the shelf grip 3; grasp point not reached 1 |
| **79 cm** | **15/20** | **13/20** | no reachable grip 3; the can slipped out on the drive 1; free arm touched the shelf 1 |
| 44 cm | 0/20 | 0/20 | no reachable grip on every can (the crouch hits the shelf); 9 runs crashed the dock (empty fit with cans on the 44 cm deck, fixed after the sweep, test added) |

(Each deck lost 2 seeds to the drive in: "something stayed in the way" next to the burgers table in
this made-up corner.)

**Gap sweep at the measured size** (79 cm, seeds 0-9, fixed gap, Mac, same tree):

| Gap between cans | Picked (held) | Pass end to end |
|---|---|---|
| 2 cm | 0/9 | 0/9 (no reachable grip: the open fingers don't fit) |
| 5 cm | 5/9 | 4/9 |
| 8 cm | 8/9 | 6/9 |

**How many cans fit**: the front row has 51 cm (59 cm minus the posts and 3 cm finger room by each
post), so **4 cans per deck at 5-8 cm apart** (at 8 cm only just: 4 x 6.6 + 3 x 8 = 50.4 cm), 5 if
squeezed to <= 3.5 cm (which doesn't pick). `roles.yaml` now stocks 3-4 cans 7-8 cm apart.

**Recommendation (measured shelf): the 79 cm deck first (13/20 end to end, the best), 115 cm second,
150 cm as a third (it picks best, 18/20, but the free arm touches the shelf leaving it: arm agent).
Never 44 / 8 cm. 3-4 cans per deck, ~8 cm apart.**

Earlier runs at the guessed size (91 x 36 cm deck, 3-6 cans 3-6 cm apart), kept for the record:

20 seeds per deck, cans 3-6 per row, gap 3-6 cm, guessed 91 cm deck. Frozen copy `~/roplay_shelf` on the 5090 (HEAD
f566d82 + these files; shelf docked on the stand spot, arms tucked, carry stand-in, see below):

| Deck | Picked (held) | Pass end to end | Main failures |
|---|---|---|---|
| 150 cm | 11/20 | 7/20 | no reachable grip 7; the free arm brushes the shelf leaving 2; can tipped on release at the tray 2 |
| 115 cm | 9/20 | 1/20 | no reachable grip 10; a neighbour knocked 4; no clear approach at the tray with the shelf grip 4 |
| 79 cm | 8/20 | 8/20 | no reachable grip 10 (every can that was held reached the tray) |
| 44 cm | 0/20 | 0/20 | every grip: "torso/base -50..-116 mm from something": the crouch drives the body into the shelf |

(Each deck also lost 1-2 seeds to "something stayed in the way" on the drive in. The robot passes
within 0.4-0.45 m of the burgers table in this made-up corner. The real booth gets measured.)

- **44 cm is out.** To reach under the 79 cm deck the torso has to fold so far forward that the
  body itself hits the shelf. No grip works, at any can position. 8 cm is lower still.
- **Picking fails about half the cans at every reachable deck, and it's the planner, not the
  height.** The same seeds fail at 79, 115 and 150 cm (the target can is the same per seed). The
  notes: the ghost gripper's wrist camera 0-60 mm too close to the shelf (the deck below or the
  rod above), or the arm misses the pre-grasp / grasp waypoint by 10-80 mm. Only side grips held
  (side0 / side25, mostly yawed +-35 deg). The torso hardly leaned (0/8 picks at 79 cm, 3/9 at 115).
  Cans in front of the chest failed most at 79 cm (1/6 within 12 cm of the middle vs 4/5 beyond
  25 cm): the arms come from the shoulders, so a can at the robot's middle needs the wrist turned
  in across the body.
- **Pulling out** never hit the deck above: no held can touched a bar. The carry's rise-then-swing
  clears 79 cm (the can goes up to ~1.05 m, under the 115 cm deck's lower truss rod, and back
  out). At 115 cm the yawed side grips knock a neighbour in 4 of 9 held picks.
- **Motion** (rendered): from the tucked carry pose the reach to a 79 cm can arcs the arm up over
  the 115 cm deck before coming down to the can. It works but doesn't look natural (request to the
  arm agent: a reach from the carry pose that stays below the deck above).
- Planning time: 40-600 s per can on the 5090 (90k mink IK iterations on failing candidates).

**Recommendation at the guessed size: use the 79 cm and 115 cm decks** (chest and hip height: the most natural reach,
the labels face the head camera, the carry from 79 cm is proven), with **150 cm as the third** if
more stock is wanted (it picks as well, but it's an over-the-shoulder reach and two cans tipped on
release). Leave 44 cm and 8 cm empty. **Can spacing: at least 5 cm side to side, 5-8 cm best** (gap sweep
below; `roles.yaml` now stocks 5-8 cm). On 79 cm, keep the asked-for cans off the robot's centre line.

**Gap sweep** (79 cm deck, seeds 0-9, fixed gap, LiDAR dock; frozen `~/roplay_shelf2` = f566d82 +
these files + the dock fix + 51f6803; seed 5 lost to the drive each time):

| Gap between cans | Picked (held) | Pass end to end | Left |
|---|---|---|---|
| 2 cm | 1/9 | 1/9 | no reachable grip 8 (the open fingers don't fit between neighbours) |
| 5 cm | 7/9 | 5/9 | no reachable grip 2, tray place with the shelf grip 2 |
| 10 cm | 8/9 | 4/9 | tray place 2 (no clear approach / tipped), free arm brushes the shelf 1, neighbour knocked on the carry 1 |

The OmniPicker opens 120 mm round a 66 mm can: a side grip needs ~3 cm of free space each side for
the fingers plus the planner's 1 cm gap. At 2 cm the fingers have no room; from 5 cm up the pick
works and what's left is the tray side (the arm agent's). The 115 cm half of the sweep was stopped
(the 5090 was shared; 79 cm answers the question).

### Robot day: what the shelf can test tomorrow (no shelf pick on the robot yet)
The robot can't pick from the shelf yet. `pick_place` takes a table-only scene (`sim/tabletop`), so
its rehearsal wouldn't know the deck above. `go_station --real` docks on odometry (RealG2 has no
LiDAR dock yet), and the stand-ins above aren't in the shared skills. What is worth an hour:
1. **Set up**: shelf against a wall, cans on the 79 and 115 cm decks only, 3-4 per deck, ~8 cm apart,
   2-5 cm back from the front edge, one ginger ale and one sparkling water among look-alikes.
   Robot facing the shelf, centred on it, base_link 46 cm from the deck's front edge (its front
   bumper ~6 cm from the shelf).
2. **Snapshot** (nothing moves): `python3 twin_snapshot.py /data/roplay/snap_shelf_<n>` on the Thor,
   at 46 cm, then 2 more with the robot 3 cm to the side / turned ~2 deg. Copy to the Mac.
   **Pass**: (a) the head camera sees all front-row labels on 79 and 115 cm (the 79 cm row is
   partly hidden behind the 115 cm deck in the twin's head camera); (b) the LiDAR sweeps fed to
   `dock.fit_edge(..., expect_distance=0.46)` on the Mac find the shelf face at 0.46 +- 0.01 m,
   0.59 +- 0.03 m long, centred within 2 cm of the tape, not the wall behind it.
3. **Measure the answer keys**, still open in `props.yaml` `wire_shelf`: the wire diameter, and
   whether the front band's top rod stands above the wires (a lip a can is pulled over).
Shelf picks on the robot wait for the A3 agent's commits (dock with the arms tucked, carry check,
`look` at every deck) and a shelf-aware rehearsal scene.

### Stand-ins in `shelf_drink.py` (until the owners' commits land; then delete)
- `dock_tucked`: navigation unfolds the arms to the ready pose on the roll-in, which pushes both
  hands between the 79 and 115 cm decks (cans knocked over, 5/5). The stand-in docks with the arms
  at the carry pose (A3 agent; same root cause as its seed-18 soda graze).
- `ShelfSkills.go_to`: trip.py and `SimSkills._carry_path` count every arm part below "the tallest
  table + 20 cm" as able to hit something. A 1.5 m shelf makes that 1.7 m, and every carry was
  refused ("an arm sticks out 0.09-0.28 m", 12/12). While driving, the stand-in counts the shelf as
  table height (A3 agent).
- `ShelfSkills._on_table` / `_surface_spots`: `look` sees every deck (`Table.holds`), and a can is
  put back on its own deck (A3 agent).
- `stand_dock`: kept only for comparison (`shelf_reach.py --stand-dock`); the LiDAR dock works now.

### Scenario (`grade_twin.py --scenario shelf`, first runs, Mac, frozen worktree; cans 3-6 cm apart then)
The full order with the change of mind runs end to end. Hothead seed 0 (changed mid-reach) and
Slacker seed 0 pass. The rookie put the ginger ale back on the shelf. Failures are motion, not the flow:
the place on the tray with a shelf grip ("no grip has a clear approach"), a sparkling water tipped
after, and one PathBlocked that escaped as a crash (hothead seed 1).
