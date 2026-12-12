# Pick fixes after the 12-12 can slip (twin and Mac only)

**What happened (robot 12-12 11:36).** A full coke can (0.37 kg, 66 mm; the eyes read 72 mm, position spread 7 mm),
grip `l:side20@-35^34` (left arm, 36 mm above the can's centre). The hand landed within 2 mm. The stepped close
stopped at its first stall: steps (commanded, settled) [70.2, 70.5], [68.2, 70.5] mm, so the command sat only 2.3 mm
inside the stall. The stall was 10.7 mm narrower than planned. The can slipped out at the lift and stayed on the
table, and the run carried an empty hand to the bin. It said "Holding" and "let go over the bin (not checked)". The
rehearsal had said "held", with the fingers 3.8 mm inside the stall.

Four fixes, plus the hold line ported from `worktree-agent-adc329b557307290d`. Branch
`worktree-agent-a67f4dbce7c684710`, on g2-runtime 43becaa. The replay is
`scripts/analysis/replay_pick_1212.py`, run on the real pick's own log in `data/robot/grip_tries/can_1212_1136/pick.json`.

## 0. The twin reproduces the miss (before the fixes)

The setup:
- The real look's scene and the real start joints.
- The grip pinned by name: the robot's geometry, `grasp_rel_item` (-4, 4, +36) mm.
- The plan made on the eyes' 72 mm cylinder.
- The physics on a chosen truth.

| truth (0.37-0.385 kg, mu 0.4) | close (cmd, settled), last steps | lag | squeeze / finger | twin outcome |
|---|---|---|---|---|
| the eyes' 72 mm cylinder (= the rehearsal) | 70.2 / 74.0 | 3.8 mm | 19.1 N | held, in the bin |
| the eyes' cylinder, the real 2.3 mm lag | 71.7 / 74.2 | 2.5 mm | 12.3 N | **slipped at the lift** |
| a 66 mm cylinder (the real size) | 66.2 / 67.8 | 1.6 mm | 8.0 N | **slipped at the lift** (rose 0 of 70 mm) |
| 66 mm cylinder, the real 2.3 mm lag | 65.5 / 67.7 | 2.2 mm | 10.8 N | **slipped at the lift** |
| the 355 ml can mesh (66 mm, tapered shoulder) | 64.2 / 66.7 | 2.5 mm | 11.9 N | held (marginal) |
| mesh, 7 mm off the eyes' centre (-y) | 62.2 / 64.4 | 2.2 mm | 10.1 N | **slipped at the lift** |
| mesh, 7 mm off (+x) | 62.2 / 64.5 | 2.3 mm | 10.7 N | slid in the fingers, missed the bin |
| mesh, mu 0.6 | 64.2 / 66.7 | 2.5 mm | 11.7 N | held |

The width check read -8.7 to -12.1 mm on the real-size cans (the robot: -10.7 mm).

**Why the twin said "held".** The cause is physics plus a missing input; the contact model is not at fault.
- The stepped close stops at whatever lag its last step leaves. Any stall with more than 1.5 mm of lag counts, so
  the lag is 1.5-3.8 mm, and the squeeze is about 5 N per mm of lag in the twin (8-19 N).
- In the rehearsal the can was the eyes' 72 mm, so the first command (70.2) landed 3.8 mm inside the stall: 19 N.
  The real can was 66 mm, so the fingers walked in two more steps and stopped at a 2.3 mm lag.
- At that squeeze (10-12 N on a 0.37 kg can at mu 0.4, ~2.5x its weight on paper), the twin loses the can too:
  - the 66 mm cylinder slips;
  - the mesh can held only at 11.9 N and slipped 7 mm off centre.
- The can's taper hardly matters here: the mesh and the plain cylinder both sit on the edge at ~10-12 N.
- Pad friction is not the cause either: mu 0.6 changes nothing at 11.7 N.

What each part rests on:
- **Physics:** below ~12 N a finger the twin can't carry this can on this grip; at 19 N or more it can.
- **Missing model:** the real gripper's squeeze per mm of lag. The twin's drive (kp 100, 3.75 N*m) is a placeholder,
  and the robot has never measured it (runbook L, force gauge).
- **Missing input:** the rehearsal knew only the eyes' width, which was 6 mm wide. The eyes read cylinders +4 mm
  wide on average.

## 1. Squeeze by item (`roplay/motion/squeeze.py`, `embodiment/end_effector.py`, `motion/grab.py`, `sim/skills.py`)

After the first stall, the fingers keep closing to the stall reading minus a depth sized from the item. The squeeze
then no longer depends on where the last step landed.

- **Needed squeeze:** `N = SAFETY x m (g + LIFT_ACCEL) / (2 mu)`.
  - m: the heavy end of the eyes' mass band (mass + 1 sd).
  - mu: `grip_mu`.
- **Depth:** N divided by the drive's squeeze per mm (from the twin's drive model). It is capped by:
  - the drive's saturation;
  - the item's rigidity: 6 mm rigid / 2.5 mm deformable / 1 mm soft;
  - 25 % of the reading, so the fingers never shut on a thin item.
- **Rigidity:** the object library's category tag, matched on the item's kind and the eyes' names. It is carried
  into the scene as `Item.rigidity`, with `Item.mass_std` and `aka` (`sim/scene.py`, `sim/tabletop.py`). An unknown
  item counts as deformable.

What different items get:
- A full can (0.44 kg heavy end): the drive's full ~25 N.
- A 0.08 kg cube: about 1.2 mm.
- An empty can (0.015 kg): nothing past the stall it already has (the 11-28 dent came from a fixed 6 mm squeeze).

The receipt carries `squeeze` and the robot log's `grasp_steps` carries `squeeze_m`. The switch is
`ROPLAY_GRIP_SQUEEZE=0`.

**Twin guesses** (see `PROVENANCE` in the module) for the robot to replace:

| guess | value | basis / what replaces it |
|---|---|---|
| SAFETY | 4 | the 12-12 replay needed 2.5-4x |
| LIFT_ACCEL | 2 m/s^2 | guess |
| rigidity caps | 6 / 2.5 / 1 mm | guess |
| squeeze per mm | ~4.4 N/mm | twin model; force gauge at 2 / 5 / 12 mm (runbook L) |

The can depth sweep (`can_slip_1211.md` section 6) and a full-can hold at this squeeze check SAFETY on the robot.

After the fix, the pinned real grip (`HOLD=0`, the robot's geometry), with the narrow-stall miss off so the squeeze
shows alone:
- **mesh can:** held and binned at 22 N;
- **66 mm cylinder:** held and binned at 22 N;
- **7 mm off-centre (both ways):** held and binned at 21-22 N;
- **mu 0.3:** held and binned at 24 N.
- **Control:** the same cylinder forced back to the real 2.3 mm lag (12 N) is lost.

## 2. Grip near the centre of mass (`roplay/motion/grasp_search.py` `hold_cost`; `motion/fingers.py` hold line)

The grasp search's score now has a holding term:
`W_HOLD x [m x HOLD_ACCEL x d] / [2 x pad torsion x the drive's most squeeze] / [1 - m (g + a) / (2 mu N)]`.
- The first factor is the twist the item's weight puts on the line between the pads, with d the centre of mass's
  distance from that line.
- The second is the pads' twisting friction.
- The third is the share of sliding friction the weight leaves.
- So a heavy item pays for being held off its centre and a light one barely does.
- Mass and friction are the twin model's.
- It only reorders grips: table clearance, the finger fit and the ghost checks still filter them.

`W_HOLD` is 0.25 (`HOLD_ACCEL` 5.4 m/s^2 is a guess). In the twin, high grips hold once the squeeze is firm:
- the can at ^34 with the squeeze;
- the 0.55 kg bottle at ^50.

At W_HOLD 0.5-1.0 the bottle's lower grips came first and its rehearsal ran out of tries on other checks (the close
tipping the tall box, a finger root on it). So the term is kept small. With today's real start joints and W_HOLD 1,
the planner took `l:side20@-20` through the can's centre instead of ^34. From the tucked start, only ^34 grips passed
the exact checks (fit 21, ghost 25 dropped). The robot's grip log should decide whether the twist deserves more weight.

**The hold line** (ported, not merged, from `worktree-agent-adc329b557307290d`: `hold_depth_m` 0.025 in the finger
fit, plus held firm raising the pads' mu; see `docs/research/can_slip_1211.md`):
- It is merged with 43becaa's `back_min` (the floor gap). The push deeper only happens when `back_min` is 0.
- Side effect seen here: the deeper hold moved today's `l:side20@-35^34` grasp 8 mm into the hand. Its drop then
  went out of the left arm's reach, and the rehearsal took the next grip, which passed.
- The re-run look's can (`rerun/20261211_200001`, obj_2) now plans no grip that passes. Before the port it passed on
  try 3 (`l:side40@-20^34`), and with `hold_depth_m` 0 it still passes. This is the hold line's known cost
  (can_slip_1211 section 7); `hold_depth_m: 0` in the gripper calib turns it off.

## 3. Release low in the bin (`roplay/sim/skills.py` `discard`, `_release_at`; `sim/rehearse.py`)

The discard now tries three levels in order:
1. The same spots with the item's bottom 10 mm above the bin floor (released at +15 mm), named `l:low<i>`.
2. Halfway up, named `l:mid<i>`.
3. The opening as before, named `l:spot<i>` (unchanged names).

How it plans them:
- The low and middle levels are only offered where the open hand fits. Each spot must sit
  `max(the item's margin, half the release opening + 30 mm of finger) + 20 mm gap + 10 mm` in from the floor's edges
  on both axes (the fingers may open either way); if no spot does, the bin's middle is used.
- For the low and middle levels the hand comes over the rim at the usual carry height and goes straight down.
- These levels are planned with the bin as an obstacle, keeping the usual 20 mm gap. The opening release may
  still brush the bin as before.
- Tipping the wrist is only offered at the opening.
- When the rehearsal gate stops a low or middle drop (the hand or the held item near the walls), `rehearse_grips`
  rehearses the same grip once more with drops at the opening only (`bin_low=False`).

The real run pins the rehearsed drop by name (`only_drop`). The names stay distinct per level, so a `spot` drop
pins the same spot as before. The switch is `ROPLAY_BIN_LOW=0`. `grasp_search.bin_spots_of` (the reach check)
stays at the opening, which every drop can fall back to.

## 4. Catch a miss (`motion/grab.py`, `sim/skills.py`, `sim/rehearse.py`)

- **A stall much narrower than planned** is now a miss, not a warning. The threshold is
  `STALL_MISS_K (1) x sigma + STALL_MISS_TOL_M (3 mm)`, where sigma is the width spread with the reading offset's sd:
  5.1 mm on the robot, so the threshold is 8.1 mm. Today's -10.7 mm counts as a miss.
  - The check reads where the fingers stalled, before the squeeze.
  - On a miss: open, back off along the rehearsed line, and report "Missed obj: the fingers stalled N mm
    narrower...". The grip log records "missed", and `run_pick_place` homes.
  - **Risk:** the eyes read cylinders +4 mm wide (sd ~5), so some good can picks will read as misses. The
    `stall_check` / `stall_miss` records give the rate; widen K or fix the eyes' bias.
- **Empty hand after the lift.** At the top of the lift (the twin's merged lift, and now the real run's replayed
  carry at its "carry" mark), the reading is compared with where the fingers settled on the item and the close's
  last command.
  - If it closed more than half way to the command (`LIFT_EMPTY_SHARE`), the hand is empty. The run stops there,
    opens, reports "Missed X at lift", logs the grip as slipped, and `run_pick_place` homes (an empty hand now
    homes after a failed drop).
  - The squeeze makes the signal larger: an empty hand closes onto a command 5 mm inside the stall, not 2.3 mm.
  - Today's numbers (settled 70.5, command 68.2) would have tripped below 69.35 mm.

## 5. Before / after (rehearse_grips, 3 tries, both arms, views on; twin, tucked start)

"Before" is g2-runtime 43becaa and "after" is this branch. Both use the same harness: `rh.py --views`, 3 tries,
the tucked start pose. Today's scene is `look1212/20261212_112934`. In the re-run look, the merged eyes read the
bottle as a 62-66 mm cylinder.

| case | before | after |
|---|---|---|
| today: can (obj_3, 0.015 kg as seen) | PASS try 2 (`l:side30@-35^34`) | PASS try 2 (`r:side50@+35^34~`); `l:side20@-35^34` held deeper by the hold line, drop out of reach |
| today: bottle, can removed | PASS try 1 (`l:side60@f3^50~`) | PASS try 2 (`r:side60@f3^50~`); try 1 `side50^33` (holding term) tipped the box at the close |
| today: cube, can + bottle removed | PASS | PASS |
| full-can look (the pick log's, 0.385 kg) | PASS try 2 | PASS try 2 |
| re-run look 200001: can | PASS try 3 | **FAIL**: no side grip plans (the hold line; passes with `hold_depth_m` 0) |
| re-run look: bottle | FAIL (3 tries, unseen space at the drop) | **PASS** try 1 (a mid-level drop) |
| re-run look: cube | FAIL (unseen space at the drop) | FAIL (same) |
| 24-spot grid, can (1 try each) | 10 / 24 | 8 / 24 |
| 24-spot grid, cube (1 try each) | 11 / 24 | 13 / 24 |

Grid changes:
- **Cube B2, C2: fixed.** They slipped at the lift before; the squeeze now carries them to the bin.
- **Can C3: fixed.** The drop now reaches.
- **Can B6, C6: lost to the hold line.** Both pass again with `hold_depth_m` 0.
- **Can C1: lost to the hold line and the holding term together.** Each moves the grip (`^35` to `^23`), and that
  grip's drop is out of reach at 1 try. With 3 tries the rehearsal moves on.

The rest are the same as before: mostly out-of-reach drops and far items.

Where the drop let go (rehearse_grips, after):

| case | drop | height above the bin floor |
|---|---|---|
| today's can | `r:low1` | 10 mm (was 105 mm) |
| today's bottle | `r:low1` | 10 mm |
| re-run bottle | `r:mid1t3` | 57 mm |
| cubes (top grips, tipped over the bin) | at the opening | 105-107 mm, as before |

Twin reproduction of the real pick, after the fixes:
- With the robot's grip geometry (`HOLD=0`), the real-size cans (mesh and 66 mm cylinder) stall 9-10 mm narrow.
  That is a **miss**: let go, back off, report it.
- With the miss check off, all five real-size variants hold and reach the bin at 21-24 N. Before the fixes they
  slipped or were marginal at 8-12 N.

## 6. Tests

New tests, `tests/test_pick_fixes_1212.py` (5):
- the squeeze plan: full can, empty can, soft, thin, unknown;
- the gripper squeezing on from the stall;
- a pick that squeezes by item and drops low in a demo-size bin;
- an empty hand after the lift is a miss and goes home;
- the holding term.

Changed tests:
- `test_grab_gates`: a narrow stall is now a miss (it was a warning).
- `test_a1` / `test_lift_probe` (RealG2 driving the twin as its hardware): no real reading offset. The twin reads
  as the twin; with +4.7 mm applied, every stall reads ~5 mm narrow and is called a miss.

Results (run under the sweep lock, 3 processes):

| test files | result |
|---|---|
| grab_gates, fingers, stance, grasp_search, embodiment, lift_probe, grip_log, pick_fixes | all pass but test_stance's two IndexErrors (pre-existing) |
| sim_skills, drop_check, tub_bin, slip_risk, closer_look, payload | 56 passed, 1 xfailed |
| rehearsal_gate, rehearsed_grip, real_g2, split_rehearsal, b4_runtime_audit, a1 | 105 passed |

On base 43becaa, test_stance fails 3: the far-item lean plus the same two IndexErrors.

## 7. What the robot must still measure

1. **Squeeze per mm of command lag, and where it saturates.** Force gauge between the pads, commanded 2 / 5 / 12 mm
   inside contact (runbook L). This replaces the twin's ~4.4 N/mm and 25 N.
2. **A full-can hold at the new squeeze.** The can depth sweep (`can_slip_1211.md` section 6): centre 15-30 mm
   behind the tips, full can, lift. This sets SAFETY and `hold_depth_m`.
3. **The narrow-stall rate.** The `stall_check` got - want over a session's cans and cubes. If good grips trip
   `stall_miss`, widen `STALL_MISS_K`, or correct the eyes' +4 mm cylinder bias at the source.
4. **The lift reading of held items.** It should stay near the settled reading (`lift_empty` records); this checks
   `LIFT_EMPTY_SHARE`.
5. **Rigidity caps on a paper cup and a sock roll.** No dent and no crush at 2.5 mm / 1 mm.
6. **A low drop.** Check that the real hand clears the bin's walls going down (the tube and the gate's 20 mm hold in
   the twin).

## 8. Scorecard follow-up (12-12): what cost the ball and the bottle, and the fix

`results/scorecard/diff_base_43becaa_vs_pickfix_9915daa.md` flagged the yellow ball (L2 11/18 -> 5/18, worse beyond
noise) and the clear bottle (22 -> 18, all L07). The 10 flipped cases were rehearsed alone (the scorecard's own eyes
output, `stage_sweep._rehearse_one`'s call, under the sweep lock) on the pick-fix code with one piece off at a time:

| variant | ball (6 lost) | bottle L07 (4 lost) |
|---|---|---|
| all fixes | 0/6 | 0/4 |
| hold line off (`hold_depth_m` 0) | **6/6** | **4/4** |
| holding term off (`W_HOLD` 0) | 0/6 | 0/4 |

**Both losses come from the hold line** (d48cb2d, the 12-11 port), not the squeeze, the holding term, the low drop
or the miss check.
- **Ball.** For a 40-46 mm item on the table the gripper's gap to the table (`stance._floor_back`, 23 mm) backs
  every grasp 18-34 mm out of the hand. No depth can then put its widest 25 mm behind the tips. The hold line only
  pushes deeper when nothing holds it back (`back_min` 0), so it refused every side and top grip ("none of the 32
  grips fits", or only `topd`, out of reach by 70 mm).
- **Bottle.** The hold line takes `l:side20@-50^17` 17 mm deeper; at its (tipped) drop at the bin's opening a finger
  link touches the bottle as it leaves the hand, and the gate stops the run. Not the low drop: it was at the
  opening either way. That stop came out of `rehearse` as a bare "stopped" with no grip, so `rehearse_grips` took
  it for "no grip planned" and tried neither the opening drop nor a third grip.

**Fix (d6e2c1d), general, no item or layout rules:**
1. `fingers.fit_grip`: a grasp the floor holds back is no longer refused for missing the hold line. It is kept at
   the deepest the floor allows, with its shortfall (`Fit.out_front_m`, on `GripOption.out_front_m`), and
   `grasp_search` ranks the shortfall like backing out (`W_BACK` per `BACK_REF`), so grips that meet the line come
   first. With no floor in the way the hold line is unchanged (push deeper, else refuse). The rehearsal judges the
   hold.
2. `rehearse.rehearse`: a gate stop outside a skill's handling keeps the grip it ran with (`sk.planned_grip`), as the
   safety-check path already did, so `rehearse_grips` goes on to the opening drop / the next grip.

Tried and dropped: releasing at least as wide as the approach opening (the bottle was already at the full 117.5 mm).

Rehearsing the 10 cases: ball 6/6, bottle 1/4 (L07_sweep passes on its third grip; L07_01-03's third grip misses the
bin's reach).

**Full scorecard** `pickfix2_d6e2c1d` (25.7 min, `results/scorecard/diff_base_43becaa_vs_pickfix2_d6e2c1d.md`), vs
`base_43becaa`:

| kind | base | pick fixes (9915daa) | + fix (d6e2c1d) | flips won / lost | flag |
|---|---|---|---|---|---|
| yellow ball | 11/18 | 5/18 (WORSE) | **15/18** | 4 / 0 | within noise (better, p 0.125) |
| clear bottle | 22/24 | 18/24 | 19/24 | 0 / 3 (L07_01-03) | within noise (p 0.25) |
| coke can | 19/40 | 19/40 | 20/40 | 4 / 3 | |
| rubiks cube | 18/38 | 16/38 | 18/38 | 0 / 0 | |
| paper cup | 4/32 | 6/32 | 6/32 | 3 / 1 | |
| black sock | 4/18 | 6/18 | 6/18 | 2 / 0 | |
| grid can / cube | 10 / 11 | 8 / 13 | 8 / 13 | can 1 / 3, cube 2 / 0 | |

L1 identical (94/94 rows); agree as before (`as_run` 4/14, `current` can 1/8 -> 3/8). **Merge rule: passes** (no
kind worse beyond noise). Left to watch: the bottle's 3 L07 losses (the hold line's deeper grasp, a finger link at
the opening drop) and the grid can's B6 / C1 / C6 (the hold line, unchanged from section 5). Both are the hold
line's known cost; `hold_depth_m` 0 removes them and the 12-11 can fix with them.

Tests: `test_fingers.py::test_a_grasp_the_floor_holds_back_keeps_its_hold_line_shortfall`,
`test_pick_fixes_1212.py::test_a_stop_during_the_drop_still_names_the_grip_so_the_next_try_runs`. Run: fingers,
grasp_search, pick_fixes, rehearsed_grip, slip_risk, grab_gates, closer_look 63 passed; sim_skills,
rehearsal_gate, drop_check, tub_bin, stance 51 passed, 1 xfailed, test_stance's two IndexErrors (as before).

## 9. Can the grip force be set per grasp through the GDK? (12-12, Mac only)

**Not answerable from what is on the Mac; nothing found says yes.**
- Every call site (`runtime/g2/real_g2.py`, `gripper.py`, `home.py`, `gripper_steps.py`, the fakes in the tests) uses
  `move_end_effector_joint(positions, velocities, group)`: position and velocity, no force or effort argument. No GDK
  stubs or headers are vendored (`third_party/` holds only the robot model).
- The HAL copies in `~/roplay_data/gestures/vendor_src/hal/`: `uniform_{left,right}_config.yaml` has
  `default_force: false`, `default_force_data: [0.5]` (and `default_speed_data: [1.0]`). That is a startup default
  for the CAN command frame (0x201), switched off. `ending_range.yaml` gives `force_full_scale: 30.0` with the comment
  "corresponds to feedback frame D4=0xFF", so the 30 N is the *reported* force's scale. Whether the command frame's
  force byte uses the same scale is not stated.
- The Thor's skill agents list `control_end_effector` (vendor_assets_thor_1212.md section 6), which may take more than a
  position.

**Read-only check on the Thor** (no robot call; imports and help text only):

    python3 -c "import agibot_gdk as g; R=g.Robot; print([n for n in dir(R) if any(k in n.lower() for k in ('effector','grip','force','tool'))]); help(R.move_end_effector_joint)"
    grep -rn -i "force" ~/app/gdk/examples/python | grep -i -E "effector|gripper|tool"; ls ~/app/conf/skill_agents/; grep -n -i -A5 "control_end_effector" ~/app/conf/skill_agents/skill_agents.json

**Sketch in code, off by default and not wired to the robot.** `ROPLAY_GRIP_FORCE=1` turns the squeeze into a force
(`squeeze.plan_force`): `SAFETY x m (g + a) / (2 mu)` with mu the fitted 0.40 (or the item's, if lower), at least 3 N,
capped at 30 N; `depth_m` 0 (the lag squeeze is dropped); `force_cmd` = force / 30 as the HAL's 0..1 share. The linear
scale is an assumption. Full can (0.443 kg heavy end) 26 N = 0.87, cube 0.08 kg 4.7 N, 0.55 kg bottle capped at 30 N.
Test: `test_pick_fixes_1212.py::test_force_mode_is_off_by_default_and_sizes_a_force_from_the_weight`. If the GDK has
a force argument, the wiring goes in `RealG2.command_end_effector` and `ParallelGripper.grasp`. The force gauge
(runbook L) checks the scale.
