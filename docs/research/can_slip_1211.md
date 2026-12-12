# Why the twin dropped every can (12-11), and the fix

**Short version.** The twin's physics wasn't what dropped the cans. The grip planner was. The eyes gave each can a
±18 mm position spread, which asks for 2 x 18 mm of side clearance. To find that much room in the V-shaped open
fingers, the finger fit backed the grasp point **30 mm out of the hand**. The fingers then closed on the can's
near half, with its centre **23 mm in front of the fingertips**. No gripper holds that, real or twin. "Held firm"
couldn't rescue it either, because held firm never reached the fingers: the grip's friction is
min(pad mu, item mu), so the item's 1.5 was capped at the pads' 0.425.

**Fix (general: no per-item rule, no hand-tuned grasp).**

1. A **hold line** in the finger fit (`roplay/motion/fingers.py`). The item must already be at its widest
   `hold_depth_m` behind the closed fingertips, read on the grasp's centre line. If anything wider sits in front
   of that line, a squeeze pushes the item out. When that happens, the fit never backs the item out further.
   Instead it moves the item *deeper* into the hand (a negative `back_m`, at most `PUSH_MAX` 30 mm). The side
   clearance gives way first, through the planner's existing relaxation (`stance._fit_at`, MOT-05). Flat faces are
   as wide on the line as in front of it, so boxes are untouched: identical fits on 100/100 random boxes.
2. **Held firm** now raises the pads' friction too (`rehearse.held_firm_grip`), so the "path-only" re-rehearsal of
   a slip-risk grip really can't slip.

`hold_depth_m` = 0.025 is a design value, logged in `configs/robots/agibot_g2_omnipicker_gripper_calib.json` with
its provenance. The preflight's calib status lists it as a warning ("unmeasured on the robot"). One robot
measurement settles it: the gripper bench's can depth sweep (section 6 below).

## 1. Reproducing it

Scene: today's table from the cube look (`look_cube/20261211_112110_935_look`, `eyes_scene.py ... --vlm none`):
- obj_4, a cylinder at (0.820, +0.434) seen as 71 x 119 mm
- obj_5, a cylinder at (0.908, -0.449) seen as 78 x 125 mm
- obj_6, a box at (0.596, +0.241)

The eyes' physics: obj_4 0.141 kg, mu 0.6, pose_std 18.3 mm. The rehearsal used the best guess (fail-safe off
since 12-10), so the grip mu was min(0.425, 0.6) = 0.425. Start pose: the look's own tucked joints (`pose_tf.json`).
The unseen-space check was off for the physics question. With it on, the Mac look's sparser unseen grid refuses
obj_4 for a different reason ("arm_l_link6 -0 mm into space the eyes didn't see").

`rehearse_grips(obj_4)` before the fix (the 12-11 Thor result, reproduced on the Mac):

```
try 1: FAIL grip l:side10@-20^34 (Missed obj_4 at lift: it slipped out)
try 2: FAIL grip l:side20@-35^34 (... slipped out)
try 3: FAIL grip l:side10@-35   (... slipped out)
slip risk: l:side10@-20^34 slipped in the twin; held firm: FAIL (... slipped out)
  -> "held firm it failed too: not the physics (the grip or the path)"
```

## 2. One failing rehearsal, instrumented

The instrumentation patched `roplay.sim.robot`'s `mj_step`. Every 2-4 steps it recorded:
- pad x item contacts: normal and friction force, mu, contact point, normal direction
- the gripper drive: command, torque, joint
- the fingertip sites and the TCP frame
- the item's pose, tilt and velocity

Scripts are in the scratchpad (`instr.py`, `ana2.py`, `fitchk.py`).

The planned grip `l:side10@-20^34` had a fit of side clearance 28.7 mm, **back 30 mm**, open 117.5 mm (fully open)
and predicted stall 59.9 mm on a 71 mm can. Every one of the 12 grips the grasp search kept had been backed out
30-38 mm.

| | value |
|---|---|
| item centre in the TCP frame (z = along the approach) | **+36 mm**; the closed fingertip end is at +13..15 mm, so the centre is **21-23 mm in front of the tips** |
| where the pads touch the can | at the very fingertip end (0-1 mm from the tip) |
| contact normal vs the closing axis | **28-35 deg**, against a friction cone of atan(0.425) = **23 deg** |
| friction use (ft / mu fn) | 0.8-1.0 throughout: sliding |
| pad normal force | **0.2-0.6 N** (the drive never stalls on it: torque 0.03-0.3 of 3.75 N*m) |
| what happens | each ramp step pushes the can further out; it tilts 0 -> 4.8 deg on its bottom edge and rises 2.6 mm; the fingers close to 54 mm (tip gap) past it; at the lift nothing is between them (reading 48 mm on a 71 mm can) |

The same twin, same can, same pick with the side clearance at its 5 mm floor: back 0, centre 9 mm behind the tips.
Both pads squeeze at 23-24 N, friction use 0.3, and the can is carried to the bin (PASS). **The contact model holds
a can the fingers actually close around.** The squeeze, the pad friction and the solver are not the cause.

Why the fit allowed the 30 mm back-out: its squeeze-out guard (`narrow`, `WIDE_TOL` 5 mm) compares the item's
width where the fingers first touch with its widest band. Those bands take the widest point across the whole
finger width (TCP x ±31 mm). On a can gripped 34 mm above its centre with a 10 deg tilt, the can's top rim reaches
~10 mm closer to the palm than its centre line does. So the contact band read 66.3 mm against 71.0 (4.7 mm < 5),
while on the grasp's centre line the contact chord is ~52-60 mm. A width tolerance is also the wrong measure for
round items: 5 mm of width on a 71 mm circle is 13 mm of depth offset, which is right at the friction cone's edge.

## 3. Candidates checked

| candidate | measured | verdict |
|---|---|---|
| fingertip contact model (hull vs CAD) | the hull holds the can at 24 N / 0.3 friction use when the fingers close around it (deep fit); the failure is fingertip-only contact on a slope steeper than the cone | not the cause (the Track C caveat stands: the twin holds round items ~10 mm shallower than the robot, sim_realism section 5) |
| solver (condim 4, solref, noslip, impratio) | as built; the failing contact is geometrically outside the friction cone (28-35 deg vs 23), and no solver setting legitimately holds that | not the cause |
| grip force / GRIP_TORQUE_NM | 3.75 N*m reaches 24-32 N per pad on a deep fit; in the failing grip the drive never stalls (the item keeps yielding) | not the cause |
| finger opening vs a 66-78 mm can | fully open (117.5 mm) at the tips; the V leaves ~14 mm a side at back 0, so 2 x 18 mm didn't fit, and the fit backed the can out to find it | **the cause (with the fit's squeeze guard)** |
| where the pads land on the can | the very fingertips, centre 23 mm beyond | **the cause** |
| lift acceleration | the can had left the fingers before the lift (at the close) | not the cause |
| held firm applies its friction to pads x item? | **no**: pair mu = grip_mu(1.5) = min(0.425, 1.5) = 0.425; only the mass x0.5 and the table friction changed | **bug, fixed** |

With held firm's friction really applied (pads 1.5), the old doomed grip *does* hold in the twin (PASS, stall
55.7 mm, a fingertip pinch). That is what held firm is for: the path is checked, the hold is left to the real
try. So the planner fix is what keeps such a grip from being planned at all.

## 4. The fix

`fingers.fit_grip`:
- After a depth passes the clearance, the pad and the edge checks, `_out_front` reads the item's width on the
  grasp's centre line (|TCP x| <= 4 mm) along the approach. If the item is more than `HOLD_WIDE_TOL` (1 mm) wider
  anywhere in front of the hold line (`hold_depth_m` behind the closed tips, or where the item starts if that is
  deeper; bands past the profile count), the depth is refused: "its widest part sits in front of where the
  fingers hold".
- Backing out only moves the widest further out, so the scan stops backing out and pushes in: back -2, -4, ...
  down to -30 mm. The first depth that clears by `side` and passes every check wins. Deeper only narrows the room,
  so the first clearance failure ends the push.
- The planner's side-clearance relaxation (`stance._fit_at`) then lands on the largest clearance that still holds:
  for obj_4, 8.9 mm a side, back -10 mm, the can's centre ~18-21 mm behind the tips.
- Boxes face-on: no change (`test_the_hold_line_leaves_flat_faces_alone`, 40 random boxes x top / side; 100/100 in
  a wider offline check). Random cylinders: 38/100 fits change, all side grips.

`rehearse._slip_risk_rehearsal` runs held firm under `held_firm_grip()` (pads' mu raised to `HOLD_FRICTION`).

Tests: `tests/test_fingers.py::test_a_round_item_is_never_held_in_front_of_the_fingertips` (the 12-11 grip
geometry: the old fit put the widest >15 mm in front of the tips; the new one refuses it at 28.7 mm, pushes in
with less clearance, and ends >= hold - 7 mm behind the tips), `::test_the_hold_line_leaves_flat_faces_alone`,
`tests/test_slip_risk.py` (the firm call runs with pads >= 1.5, the others at the best guess).

## 5. Before / after

`rehearse_grips` (3 tries, then the slip-risk held-firm rehearsal), today's scene, the look's tucked start pose, both
arms, best-guess physics, no unseen-space check. Worktree code throughout: "before" = hold line off
(`hold_depth_m` 0; the held-firm fix is already in), "after" = both fixes.

| case | before (hold line off) | after |
|---|---|---|
| obj_4 (0.82, +0.43), eyes 71 mm | 3 side grips slipped (`side10@-20^34`, `side20@-35^34`, `side10@-35`); held firm PASS (the fingertip pinch: the robot would have run it as "slip risk") | **PASS** try 1, `l:side10@-20^23`, back -10 mm, 8.9 mm a side, ~32 N a pad |
| obj_5 (0.91, -0.45), eyes 78 mm | PASS try 1 `r:side10@+20^38~` (back 10: centre ~5 mm in front of the tips at mid-height, 6-15 N squeeze; on the Thor's look it slipped) | **PASS** try 1 `r:side10@+10^25~` |
| obj_4 as a 66 mm can | 3 side grips slipped; held firm PASS | **PASS** try 1 `l:side10@-20^23` |
| obj_5 as a 66 mm can | 3 side grips slipped; held firm PASS | **PASS** try 1 `r:side20@+20^12~` |
| 66 mm can at (0.64, +0.37) | PASS `l:side10@-50d15` | **PASS** `l:side10@-65^23` |
| 66 mm can 35 cm right (0.75, -0.35) | 3 side grips slipped; held firm PASS | **PASS** try 1 `r:side20@+50^23~` |
| obj_5 with the unseen-space check (Mac look) | no grip plans (`side50@+35` misses by 19.7 mm) | no grip plans (only `topa`, out of reach): unseen-space / reach on the Mac's look, not the grip; the Thor's look planned side grips |
| cube obj_6 | PASS `l:topa~` | PASS `l:topa~` |

The original 12-11 run (g2-runtime, before both fixes) on obj_4 gave 3 slips, then held firm FAIL, which matches
the Thor's report.

**The cases that must still fail** (`roplay.sim.calib.grip_grid.nominal_segment`: the real 12-04/05 grips pinned,
replayed under the default contact). Same verdicts before and after:

| real try | robot | twin before | twin after |
|---|---|---|---|
| 12-05 16:43 cube `side25` (81.4 -> 67.9 mm) | lost | lost at the lift | **lost at the lift** |
| 12-05 17:13 cube `side50` | held | held | held |
| 12-05 12:50 / 09:05 cube `topa` | held | held | held |
| 12-04 09:53 full can `side10@+35~` (TCP 12.8 mm past the centre) | lost | held | held (known false success, unchanged: a deep grip the robot still lost; section 6) |
| 12-04 12:59 cube `topa` | held | lost at the lift | lost at the lift (pre-existing: slips below mu 0.55, grip_grid doc) |

`tests/test_grip_draws.py` (side25 lost, side50 held), `tests/test_slip_risk.py`, `tests/test_item_physics.py` and
`tests/test_sim_calib.py` (Track C bench, solver, pads) all pass.

**Tests.** Run: test_fingers, test_slip_risk, test_item_physics, test_sim_calib, test_grip_draws, test_closer_look,
test_grasp_search, test_grab_gates, test_motion_shared, test_pose_std_plumbing, test_rehearsed_grip, test_stance,
test_search_grip_lands, test_grip_log, test_split_rehearsal, test_twin_cap, test_rehearsal_speed,
test_twin_coverage, test_curobo_legs, test_factory_planner_stand, test_three_in_a_row, test_sim_skills, test_a1,
test_table_job. Result: 278 passed.

Failures that also fail on clean g2-runtime (same tests, `git archive HEAD`):
- the cube rehearsal goldens in test_rehearsal_speed (5 + 5 with workers): "too close ... at discard:carry" vs
  "slipped out", step counts
- test_stance's two ranking tests

Changed by this work:
- `test_closer_look::test_the_tolerance_comes_from_the_finger_fit`. A can held deep takes ~8.7 mm of spread, where
  it took ~12 mm when backed out. Still above the eyes' 8 mm floor. The test was updated.
- `test_sim_skills::test_demo_scene_burger_then_soda[hothead]`: see below.

**Regression: demo 2's soda cup.** The 88 mm paper cup can't be held deep in a 117.5 mm V. Its side grips
(`r:side25@181~`, back 18 mm) are now refused, the same grips the firm-contact fixture's docstring says slip under
the fitted contact. The planner falls to a left-arm top grip (`l:top@1~`, fully open). On the reach to its
pre-grasp, the open fingers and the gripper camera clip `soda_cup_2`, which knocks `soda_cup_3` off the counter
(contacts logged at t 188.85-189.13 s). The grader's "nothing dropped" fails, deterministically (3/3). The baseline
fails the same test's `burnout` variant on a 0.250 m/s link-speed trip, a different, pre-existing edge.

The knock itself is a reach-clearance miss in the mobile pick (no rehearsal gate in that flow). It belongs to the
reach / grasp-search owners. The voice path rehearses every pick, and its gate would refuse a touch.

## 6. What the robot has to measure (and the twin's best guess until then)

`hold_depth_m` = 0.025 puts a can's centre ~19-21 mm behind the closed tips on the grasp's centre line. The
evidence brackets it but doesn't pin it:
- **twin**: holds a can from ~9 mm behind (this pick); twin bench edge 14-19 mm (sim_realism section 5)
- **robot bench 12-02** (hand-held, ±5 mm): empty can squeezed out at 15 and 25 mm, held at the palm (~33 mm,
  stall 71.6 mm); cube held from ~20 mm of face overlap, out at 10
- **robot 12-04**: a full can (0.37 kg) on a side grip stalled 71 mm (fingers around it) and still squeezed out at
  the lift. The twin holds that one (grip_grid: "the can holds at every point"), a known false success that this
  change doesn't touch.
- 30 mm left no side grip at all on today's cans (the eyes' 71-78 mm cans can't be cleared that deep in a
  117.5 mm V)

So a twin PASS on a can now means "fingers around the can, centre ~20 mm in". The real gripper has held an empty can
at the palm, and lost a full one at the lift with the fingers around it. That is not yet "known to hold".

**The measurement** (runbook section L / sim_realism section 6 test 1, ~20 min, gripper only): the can depth sweep.
Full and empty can, centre 15 / 20 / 25 / 30 / palm behind the tips, ramp close, then lift by hand or hang 0.37 kg
from it. Note held / out.
- The real squeeze-out depth for the full can -> `hold_depth_m` (that depth + ~6 mm, the hold line's offset on a
  33 mm radius).
- If the full can falls out even at the palm, then side grips on full cans can't be held by this gripper at all,
  and the twin's can holds are false successes until the pad contact is refit (the pull test: pad mu).

## 7. Twin bench (demo 1, NEAR, the kept 12-06 scenes, 10 x 3 items)

`scripts/analysis/dynamic_speed_twin.py --speed near --tables cube_right demo_table --seeds 0 1 2 3 4`
(`results/can_slip_1211/near`, untracked; run under the sweep lock):

| | three in a row | in the bin | misses |
|---|---|---|---|
| baseline `results/dynamic_speed_1210b` | 8/10 | 28/30 | demo_table 3, 4 |
| with the hold line | **6/10** | **26/30** | demo_table 3, 4 (as before) + **cube_right 4, demo_table 2: the sock roll** |

The can still went in every run. The two new misses are both the **sock roll**, which the twin models as a rigid
cylinder 60 mm wide. The hold line takes it deeper (`d15` grips, pushed in):
- **cube_right 4.** The deeper grip brings the left fingertip 17 mm from the bin wall at the close (the gate needs
  20). The retries then found no clear approach.
- **demo_table 2.** The rehearsal passed `r:side10@+10^10d15~`, but the real-arm re-plan didn't offer that grip
  ("grip ... isn't available"), so the pick was refused with nothing moved. Not traced further. A guess: the
  re-plan's fit refuses the pushed-in grip that the rehearsal's fit accepted (the hold line can refuse a fit
  outright where backing out used to always find one). That needs a look in the pinned-grip path
  (`grasp_search.only_match` / `stance` fit), which is other agents' code.

"Taking a closer look" is now said in most runs: a can held deep takes ~9 mm of spread (closer_look tolerance),
where it took ~12 mm before.

**Read this before merging.** The cans go from "refused every time" to "pass", and the real-grip verdicts are
unchanged. But the bench loses two sock-roll runs and demo 2's soda-cup flow test fails (section 5). Setting
`hold_depth_m` to 0 in the gripper calib switches the hold line off completely (the fit is then exactly the old
one; `test_the_hold_line_leaves_flat_faces_alone` checks the same code path). The held-firm fix stands on its own,
but alone it would send the 12-11 fingertip pinch to the robot as "slip risk" (held firm PASS on the doomed grip:
the before column of section 5).
