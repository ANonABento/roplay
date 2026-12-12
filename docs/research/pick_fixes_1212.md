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

BENCH_TABLE

## 6. Tests

TESTS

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
