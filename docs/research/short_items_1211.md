# Short items on the 12-11 mat: why they never planned, what's fixed, what needs a decision

Offline, Mac only; nothing contacted the robot. Inputs: the 12-11 readiness sweep (`9fccb16`,
`docs/research/demo1_readiness_1211.md` there): 60 real head looks of `data/robot/capture_1211` with their side shots,
copied to `out/short_1211/` (untracked). Every short item failed to plan there: balls 0/24, sock 0/18, screw 0/12,
flashlight lying 0/6.

## Short version

**After the fixes (same 60 looks, side shots on, the full rehearsal with the gate, 3 tries):**

| item (height as fitted) | before (9fccb16) | **after** | what's left (count, cause) |
|---|---|---|---|
| yellow ball (36-37 mm) | 0/18 | **11/18** | 4 slip at the lift (all superquadric fits: a round item pinched above its equator, see P5), 3 no grip (2 superquadric, 1 box fit; the last try's IK) |
| white ball (38 mm) | 0/6 | **6/6** | - |
| black sock (46-47 mm) | 0/18 | **3/18** | 6 bin out of reach for the left arm (L08 D5: real, see P4), 4 slip (tilted pinch backed out 26-34 mm on a rigid 0.6-friction box: the twin's default physics for a sock), 4 no grip at L10 B3 (camera link vs the bin / the eyes' obstacles; the long-side grips: IK "straight move not in one arm shape"), 1 eyes (L04_03 fitted 74 x 130 mm) |
| long screw (10 mm) | 0/10 (+2 not offered) | 0/10 | the table gap: needs P1/P2. Now said as it is ("none of the 32 grips fits the fingers around it", each grip "backed out 32 mm to keep 23 mm from what it stands on"), not "too far" |
| flashlight lying (25 mm) | 0/6 | 0/6 | at D2 only the left arm takes it and that arm doesn't reach the bin (P4); and anywhere, 25 mm is under the planner's 31 mm minimum (P1) |
| **all short items** | **0/58** | **20/58** | |

Balls by the eyes' fitted shape: cylinder fits 13/13, box fits 2/3, superquadric fits 2/8. Passing grips are top
pinches (back 18-22 mm: fingertips 24 mm over the table) and 50-60 deg side pinches (back 24-26 mm).
Rehearsal wall time on the shared Mac: passes median 7.7 s (max 11.5), plan refusals median 2.4 s.

File:line at the base (`g2-runtime` 317584f) unless marked "now".

| failure (12-11 sweep) | cause | file:line | status |
|---|---|---|---|
| **40 mm balls, 47 mm sock: "no clear approach"** | The finger fit (`fingers.fit_grip`) picks the *deepest* hold the fingers allow and knows nothing of the table; the ghost check then keeps every gripper part 20 mm (the IK 23 mm) from it. On a 36-47 mm item every top grip was fitted with the fingertips ~6 mm over the table and refused ("gripper 14 mm too close to table_work (gripper_r_outer_link4)"). Backed out 16-18 mm, 8 of 16 ball top grips and 18 of 96 sock grips fit **and** pass the ghost. A geometry bug between two checks, not a gripper limit. | `roplay/motion/fingers.py:466` (back loop from 0), `roplay/motion/stance.py:1296` (the fit called without the table) vs `roplay/motion/clearance.py:207` (the ghost's gap for the table) | **fixed**: the fit starts at the back-out that keeps the planner's gap (`floor_gap()`: max of the ghost's 20 and the IK's 23 mm) + 1 mm from what the item stands on (its lowest point); `stance.GrabPlanner._floor_back`, `clearance.ghost_lowest`, `fit_grip(back_min=)` |
| sock (82 x 43 mm box): long-side grips refused | `PART_PINCH`: a shape-only grip's `width` is the item's narrow side, so any grip closing across a box's *long* side was taken for a tray-rim pinch: no finger fit, the ghost opened at 43 + 30 = 73 mm onto the 82 mm box ("gripper 12 mm too close to obj_4 (gripper_r_inner_link4)"). | `roplay/motion/stance.py:1293` (now `:1338`) | **fixed**: a shape-only grip whose item fits whole between the open fingers (span + 2 x side_min <= the opening) is fitted as it is; skill grips (their width is the skill's contact width) and items wider than the opening stay part pinches |
| screw (65 x 14 x 10 mm): "too far: out of reach for every grip; move ~1 cm closer", even at 0.68 m | Stage 1's clearance filter dropped all 96 grips (`gripper_clear 0`: the fingers in the table), so no grasp IK ran; `propose` read "no IK solved" as "nothing reaches" and asked how far to move. The move-closer scan never tests distance 0 (it assumes it fails), so it answered "1 cm". And a move-closer answer turns the hand-made fallback off (`fall_back`). | `roplay/motion/grasp_search.py:1136` (the `elif not grasp_ok.any()`), `:1634` (`lo = 0.0` assumed), `:1765` | **fixed** (wording + flow): move-closer only when some grip cleared the scene; `_move_closer_item` returns None when a grip reaches the item where it is; a plain "no grip's open gripper clears what's around it" line; the fallback then runs and says why per grip. The screw itself still can't be picked: see the proposal |
| screw, flashlight lying (25 mm): no grip | A real limit of **the table gap**: the pads are 15 mm long and must overlap the item by `pad_min_engage` 8 mm while the gripper keeps 23 mm (IK; gate 20 mm) from the table. Shortest item that plans in the open test scene: **31 mm** (28 mm doesn't), box or cylinder. | `roplay/motion/ik.py:49` (`COLLISION_GAP`), `roplay/sim/gate.py:31` (`REHEARSE_GAP`), `configs/robots/agibot_g2_omnipicker_gripper_calib.json` (`pad_min_engage_m`) | **proposal** (safety value, not changed): numbers below |
| sock D5 / flashlight lying D2 / cube A3, A5: "bin out of reach with the item held" | Not the item and not the carry height: at these spots on the left half **only the left arm takes the item** (the right arm's grasp IK misses at every height and tilt: 4-9 mm top-down at D5 (0.61, +0.16); at A3 (0.90, +0.09) by 7 mm to 11 cm at every height up to 13 cm and every tilt), and **the left arm's empty hand misses the bin's drop spots too** (top-down, 16 turns, full warm-started solve with restarts: 106 / 145 / 173 mm short of the three spots). The real drop planner agrees: with stage 1's bin check off, the sock is picked (`l:topb`) and the drop fails ("l:spot0t9: waypoint 0: misses by 547 mm"). The readiness doc's "right-arm items on the far-left row" is the left arm. | `roplay/motion/grasp_search.py:1496` (`_bin_reach`, correct), `:834` (the wording) | **wording fixed** ("the bin is out of reach for the left arm, the only one that takes it"); the reach is the bin's place: **proposal** (move the bin / allow the waist turn) |
| "no grip of N sampled reaches cleanly (... IK None, arm clear None ...)" | the line read report keys that were never written (`ik_reach`, `arm_clear`) | `roplay/motion/grasp_search.py:1794` | **fixed** (`ik_grasp`, `lazy.arm_clear`) |

Commits on `worktree-agent-af429e2e0b7d3ae53` (based on `g2-runtime` 317584f; not merged, not pushed): `1645b1d` (the readiness scripts from 9fccb16, to measure), `53fdb3e` (the fixes + `tests/test_short_items.py`), `19bfd8d` (the floor keeps the planner's 23 mm, not the ghost's 20), and this doc.

## Repros (each fails before the fix, passes after: `tests/test_short_items.py`)

All in the tests' open scene (table 0.76 m, bin at (0.66, -0.55)), planning only, < 5 s for the file:

- `test_a_short_items_top_grips_keep_the_table_gap`: a 45 x 37 mm round item, the top grips through `fit_fingers`:
  every fitted grip is backed out, its gripper's lowest point keeps `floor_gap()` from the table, and the ghost sweep
  passes it. Before: "r:topb~: gripper 15 mm too close to table_work (gripper_r_outer_link4)" on every one.
- `test_ghost_lowest_is_the_ghosts_own_lowest_point`: the new `clearance.ghost_lowest` against the ghost's own
  vertices / spheres at three hand turns.
- `test_a_box_closed_across_its_long_side_is_fitted_whole`: 82 x 43 x 46 mm box: the long-side top grips get a fit
  (open >= 82 mm; before: `open_m` None, a "pinch"); a 130 mm side stays a pinch.
- `test_a_flat_item_within_reach_is_not_called_far`: a 65 x 14 x 10 mm screw at 0.68 m: no "out of reach" / "closer"
  in the plan's notes, no move-closer. Before: "too far: out of reach for every grip; move the robot ~4 cm closer".
- `test_a_40mm_ball_plans`: the ball plans. Before: "no grip has a clear approach".

On the real looks (scratch probes, `out/short_1211/` copies; not committed): L04_00 `obj_6` (yellow ball,
superquadric 47 x 40 x 36 mm): before, all 16 top grips fitted at back 0 and refused by the ghost (fingertips 14-15 mm
inside the table gap, or the camera link at the bin); scanning the back-out 0..40 mm, 8 of 16 fit and clear the ghost
at back 16-18 mm. L10_00 `obj_4` (sock, 82 x 43 x 46 box): 18 of 96 grips fit and clear at back 18 (top) / 26 mm
(side 40-60 deg); the fit had picked back 0 for all of them.

## Before / after on the 12-11 looks

Short items: the table above (`out/short_1211/after_short.json`, 58 rehearsals in 123 s, 3 workers; the 2 screw
looks without a mask aren't offered, as before).

Tall items, as a regression check: the 10 sweep looks (`L01..L10_sweep/look` with their own side shots,
`out/short_1211/after_tall_side.json`, 24 rehearsals in 89 s):

| item | before (9fccb16, same looks) | after |
|---|---|---|
| coke can | 4/7 | 4/7 (same passes, same grips; same 3 failures: L06 one mask with the cube, L08 carry vs the bottle, L10 drop) |
| Rubik's cube | 4/6 | 4/6 (same grips; L02, L10 at A5 / A3: "bin out of reach for the left arm, the only one that takes it") |
| clear bottle | 2/4 | 2/4 (same) |
| paper cup | 1/6 | 2/6 (L03 now passes `l:side60@f0^30`; L05 and L09b go from "no clear approach" to a slip at the lift: "points" fits, the eyes' P5 of capture_1211) |
| flashlight standing | 1/1 | 1/1 |

Every can / cube / bottle pass kept its grip name: the floor rule only moves grips whose gripper would come within
24 mm of the table, and the long-side fit only adds grips on boxes whose long side fits the opening.

## Proposals that need the user's decision (safety values, not changed here)

None of these were changed. Each is a number the user owns.

**P1: the gripper's gap from the surface under the item (table 20 mm gate / 23 mm planner).** With the pads 15 mm
long and `pad_min_engage` 8 mm, the shortest item a grip can hold is about *gap + 1 + 8 mm*: **31 mm** today (open
scene scan, box and cylinder: 28 mm plans nothing, 31 mm plans). Measured with the table's gap alone lowered for the
fit and the ghost (everything else at 20 mm; the IK and the gate would need the same exception, not patched):

| item | table gap that plans | the gripper's lowest point over the table then |
|---|---|---|
| flashlight lying, 124 x 33 x 25 mm | 20 mm: 2 grips (side50, backed out 38 mm); **12 mm: + top grips** | 21 mm (side50) / 15 mm (top, back 18) |
| screw, 65 x 14 x 10 mm | **4 mm** (side50, back 28); 1 mm: + top grips | 6 mm / 3 mm |
| 40 mm ball, pinched at its equator (P5) | ~15 mm | ~16 mm |

The real arm's tracking error the gate's gap covers (S9): 5 mrad at 0.3 rad/s x 0.8 m = 4 mm; 16 mrad at 1.5 rad/s =
13 mm. So a support-only gap of ~12 mm during the grasp and the lift, at the near speed cap, keeps ~3x the measured
deviation; it would take the gate (`gate.py:31`, a support exemption like the pads' item exemption), the IK
(`ik.py:49` pairs) and the ghost (`clearance.py:231`) to agree. A screw needs the tips at the table: not a gap value but
a different grasp (a slow, force-limited fingertip pinch at the table, or slide it to the edge) -- a skill from data
(teleop episodes), not a planner rule.

**P2: `pad_min_engage_m` 8 mm** (a design value, `configs/robots/agibot_g2_omnipicker_gripper_calib.json`): each
mm less lowers the shortest item by a mm. Not recommended without the robot's own hold data on short items.

**P4: the bin's place (and/or the waist turn).** Items on the left half at D5 (0.61, +0.16), D2 (0.69, +0.155),
A3 (0.90, +0.09), A5 (0.83, +0.16) are taken by the left arm only: the right arm's grasp IK (full warm-started solve,
random restarts) misses D5 top-down by 4-9 mm at every height (tilted 20-60 deg it reaches 4-5 of 16 headings, none of
them a sock face) and A3 by 7 mm to 11 cm at every height up to 13 cm and every tilt. The left arm's empty hand misses the bin's three drop
spots (bin at (0.757, -0.436)) by 106 / 145 / 173 mm top-down. With stage 1's drop check off, the twin picks the sock at
D5 (`l:topb`) and the drop planner refuses it too ("l:spot0t9: waypoint 0: misses by 547 mm"). So "bin out of reach"
is right; only its wording was wrong (now: "the bin is out of reach for the left arm, the only one that takes it").
Options: the bin nearer the centre (where both arms reach it), or the waist turn for the drop once the torso test
clears it (`allow_torso`; off on the robot today) -- planning probe with the waist turn allowed (`allow_torso`, stage 1's `LEAN_YAWS`; no gate, no rehearsal): the D5 sock
plans and is picked by the **right** arm at +9 deg of waist (`r:side60@f3w+9`), but its drop then let go outside the
bin; the A3 cube is picked (`l:side50@-35~`) and dropped in the bin. Not rehearsed with the gate; the torso stays held
on the robot until its test.

**P5: round short items pinched above their equator.** With the planner's 23 mm + 1 the pads start 24 mm over the
table; a 40 mm ball's equator is at 20 mm. The twin holds the cylinder-fitted balls (13/13) and drops 4 of 6 of the
superquadric-fitted ones at the lift. On the real ball (round) the superquadric is the truer model, so expect slips
there unless the pads reach the equator (P1 at ~15 mm) or the eyes' hold-line work (the unmerged
`worktree-agent-adc329b557307290d`) prefers the equator.

## What is not short-item specific (seen on the way)

- `grasp_search._bin_reach` (`grasp_search.py:1518`, `below = height / 2 + C.height`) uses the grip's height in the hand
  before the finger fit; the floor rule now backs short-item grips out 18-30 mm, so the held item hangs that much
  further below the hand than stage 1 assumes at the drop (optimistic by 2-3 cm). The drop planner checks the real hold
  (no wrong pass), but a stage-1 "reaches the bin" can still end in a drop refusal. Not changed: passing the fitted
  back-out into the drop check is the fix if it shows up.
- The paper cup's "points" fits had the same false "too far: out of reach for every grip; move ~1-3 cm closer" (L06,
  L10 sweep looks): the same wording fix applies.
- `tests/test_stance.py`: `test_far_item_on_the_demo_table_needs_a_lean_and_gets_a_small_one`,
  `test_two_looks_of_the_left_cube_rank_the_same_grips`, `test_real_grip_outcomes_rank_the_family_that_held_first` fail on
  the base (317584f) too, unchanged by this branch. `tests/test_fingers.py`, `test_clearance.py`, `test_grasp_search.py`,
  `test_motion_shared.py`, `test_grab_gates.py`, `test_grasp_labels.py`, `test_factory_planner.py` pass.

## How to rerun

```
P=/Users/bentomac/roplay/.venv/bin/python   # cwd = this worktree; third_party linked; out/short_1211 = copies of the sweep's looks
$P -m pytest -q tests/test_short_items.py
# the copied looks (cp -R <readiness worktree>/out/demo1_1211/sweep_side{,5} out/short_1211/), rehearsed afresh
# (every key item; the numbers above ran stage_sweep's own _rehearse_one on the short / tall kinds only):
$P scripts/stage_sweep.py rehearse --out out/short_1211/sweep_side5 --workers 3 --redo     # under the sweep lock
```
