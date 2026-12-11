# Demo 1 with items anywhere on the table (12-07)

**Twin only.** Nothing touched the robot. Profile cap 0.3 rad/s, the link cap 0.25 m/s, the gates and their
margins, the 100 mrad tube, the drop check and `motion_timing.yaml` are unchanged; no profile `control:` edits.

Question: the realistic bench (`docs/research/demo1_realistic_bench.md`) put items anywhere in both arms' box and
got 0/20 three in a row, ~15/60 asked items in the bin; most losses were rehearsal refusals ("can't find a way to
reach", "too close to the bin"). What general method raises it, on what the G2 has?

## What the G2 has, and what each candidate is worth here

| candidate | what the robot / twin / gates have | finding | built? |
|---|---|---|---|
| **other arm, same look** | both arms in the profile and twin; the recovery policy already tried the left arm, but only after a refusal, a fresh look and the one retry | most picks the right arm can't do, the left can, and it reaches the bin too (left "can't reach the bin" was 1-2 of ~180 refusals). The detour through a re-look cost time and, at the measured 9.3 % per look, sometimes the item | **yes** (`RehearsedSkills.arm_fallback`, on) |
| **fingers opening by the bin** | the grab opened the fingers fully (up to 117 mm) where the hand rests, then reached | the right hand rests by the near corner of a bin placed where the robot days put it: opened there, the fingers came 6-14 mm from its wall; the plan's reach checks accept a start that close, the 20 mm gate doesn't. **24-30 right-arm refusals per 20 scenes** were this, not reach | **yes** (`grab.open_here`, on) |
| left pick -> middle-zone put-down -> right re-pick | `place` exists but RehearsedSkills only allows a put-back where the item came from | not needed on these tables: the left arm reaches the bin itself in all but 1-2 cases (bins at x 0.92-1.02, y -0.32..0) | no (data says no) |
| hand-to-hand handover | no API; the gate keeps the arms 8 mm apart (self gap) and the grippers would have to touch | unsafe under today's gates, and not needed (above) | no |
| **torso lean / waist turn** | 5 body joints (3 pitch for the crouch, roll +-0.44, waist yaw +-3.05), stance chooser with torso costs and a centre-of-mass margin, `reach_while_leaning`, whole-body IK refits, the clearance gate checks every body part, RealG2 streams the torso only with `torso=True` | **off on the robot by design**: the lean never ran on the robot (runbook step 6 is its first test). In the twin, at this stance (chassis ~6 cm from the table edge, crouched) **0 of 25 torso rehearsals passed** on 4 scenes: the lean brings the chest within 15 mm of the table edge (the planner wants 20-30 mm), puts `body_link4` into space the head can't see, or ends in the same slips. With the torso free from the start, passing no-lean picks turned into failing leans; so it is now a fallback after every arm with the torso held, and a switch (`ROPLAY_TORSO=1`, bench `--torso`), off | switch only, off |
| stance / ready pose | the start pose is the robot's crouch; the ready pose (`motion/ready.py`) is only where the hand waits between items | the reach limit is the IK at the grasp, not where the hand starts; a different start crouch is torso motion (above) | no |
| bin place hint | the bin is the scene's | see "Bin hint" below | measured only |

The general rule all three changes follow: every move is still rehearsed in the twin and gated, the real arm
runs only what passed, and nothing was tuned per scene or per item.

## Changes (branch commits)

1. **Other arm on the same look** (`roplay/runtime/g2/rehearsed.py`, `arm_fallback`, `$ROPLAY_ARM_FALLBACK=0` off).
   A pick the session's arm can't rehearse is rehearsed at once with the other arm(s) of `retry_arms`, on the same
   fresh look: no re-look, no retry used up. The widened retry (a re-look) then has the untried grip families.
2. **Fingers open as far as is clear where the hand rests** (`roplay/motion/grab.py`, `open_here`). If the
   fingers opened all the way where the hand is would come within REACH_GAP (the gate's 20 mm) of the world, they
   open as wide as keeps that gap, and the rest of the way at the pre-grasp (which the planner checks with the
   fingers open), out of the arm's stream: the reach is streamed on its own then, and the lines in follow as their
   own moves. A replayed reach (the real run) gets the grab's stage hook, so it opens at the same point.
3. **Natural motion** (`roplay/motion/ik.py`, `roplay/sim/skills.py`): `ArmIK.solve`'s random restarts (used only
   when the normal starts miss) now keep the restart whose arm shape is nearest the start (`shape_change`: summed
   joint change, the shoulder joint x3) instead of the first that reaches; the carry fallback (`_carry_path`)
   seeds its end poses from the arm as it is first and plans the nearest shape first.
4. **Torso as a fallback, off** (`rehearsed.py`, `three_twin.py`/`realistic_twin.py --torso`, `table_live.TORSO`
   via `ROPLAY_TORSO=1`): each pick is rehearsed with every arm the torso held first, then with it free; the real
   pick and drop plan as the passing rehearsal did.
5. **Bench honesty fix** (`three_twin.run`): a kept realistic scene re-draws its scene so its error draws come from
   its own seed. Before, every kept scene drew from `default_rng(0)`: the same item word was misheard in all 20
   runs (a first rerun here gave 20 decider losses instead of ~10). Fresh scenes (the report's runs) were right.
6. Logging: each passed rehearsal's joint-1 range per stage and torso change (`joint_swing`, the bench's
   `rehearsals[].swing`).

## Results

20 realistic scenes (cube_right 0-9, demo_table 0-9: the report's seeds, the same scene files), mode `after`,
`--fetches 1`, cap 0.3 rad/s, the fitted grip contact. "Before" = g2-runtime 2a39cbe (plus the bench fix 5, so its
error draws are the right ones; a frozen copy of that tree ran them). "After" = this branch, default settings
(other-arm fallback on, fingers fix on, torso off). Optimistic bench: the 10 kept scenes of `demo1_refusals.md`.

| bench | 3 in a row | asked items in the bin | false "in the bin" | wrong items in | safety stops (tube) | tube max (mrad) |
|---|---|---|---|---|---|---|
| realistic, scene only (no perception / decider errors), before | 1/20 | 23/60 (38 %) | 0 | 0 | 0 | 74.3 |
| realistic, scene only, **after** | **2/20** | **30/60 (50 %)** | 0 | 0 | 0 | 42.4 |
| (scene only, after, an earlier run of the same changes, `so_a2`) | 3/20 | 31/60 | 0 | 0 | 0 | 42.4 |
| realistic with measured errors, before | 0/20 | 17/60 (28 %) | 0 | 1 | 0 | 39.7 |
| realistic with measured errors, **after** | 0/20 | **18/60 (30 %)** | 0 | 1 | **1** (102 mrad, see below) | 102.2 |
| optimistic (`three_twin`), after (must not drop below 8/10, 28/30) | **8/10** | **28/30** | 0 | 0 | 0 | 9.5 |
| scene only, **torso free as a fallback** (`--torso`), 4 scenes only (stopped: no torso pass) | 1/4 | 4/12 (after without torso: 5/12) | 0 | 0 | 0 | 44.4 |

The earlier report's own realistic run (473dffd, fresh scenes) was 0/20, 15/60; the scene-only ablation 1/20, 23/60
(this "before" reproduces it exactly).

### Why asked items didn't go in (last failed fetch of each)

| reason | scene only before | scene only after | realistic before | realistic after |
|---|---|---|---|---|
| no IK reach for any grip of any arm ("can't find a way to reach") | 25 | 19 | 16 | 12 (+2 "couldn't reach from where the arm waited") |
| too close to the bin | 5 | 3 | 6 | 1 |
| slipped in every rehearsal that reached (grip) | 5 | 6 | 2 | 8 |
| fingers stopped on an edge in the real pick (stall check) | 2 | 1 | 1 | 4 |
| drop missed / couldn't reach the bin | 0 | 1 | 0 | 0 |
| decider: the word misheard (12.5 % per word) | - | - | 10 | 10 |
| perception: the look found no target | - | - | 6 | 2 |
| tube stop, then the arm out of service (rest of the order not tried) | 0 | 0 | 0 | 1 + 2 not tried |
| other | 0 | 0 | 2 | 0 |

Rehearsal refusals (every arm tried; scene only): right arm "too close to the bin" 24 -> 14, right no IK reach
59 -> 48, left no IK reach 15 -> 19 (the left arm is now tried on every item the right refuses, not only after a
re-look), slips about the same (32 -> 31). Left "can't reach the bin": 1 -> 1.

Per kind, scene only before -> after: bottle 9/13 -> 12/13, sock roll 7/9 -> 8/9, cube (5.5 cm) 4/16 -> 6/16, can
2/9 -> 3/9, paper cup (8 cm) 1/13 -> 1/13. Realistic: bottle 8 -> 7, sock roll 5 -> 6, cube 3 -> 3, can 0 -> 1, paper
cup 1 -> 1 (of 13 / 9 / 16 / 9 / 13).

### Moves, by kind (real pick-and-drops = passed rehearsals)

| | scene only before | scene only after | realistic before | realistic after |
|---|---|---|---|---|
| right-arm pick -> bin | 8 | 29 | 5 | 21 |
| left-arm pick -> bin | 17 | 14 | 15 | 9 |
| hand-to-hand handovers / middle-zone relays | 0 | 0 | 0 | 0 |
| torso moves | 0 | 0 | 0 | 0 (torso off; with `--torso`: 0 of 25 torso rehearsals passed) |
| fingers opened in two steps (`open_on_the_way`) | - | most picks (the resting hands are within 20 mm of the table edge or the bin when fully open) | - | same |

The right arm does most picks again: it was refused near the bin because of where its fingers opened, not because
it couldn't reach.

### Time per item (s, items that went in; look + rehearse + arm + drop check)

| | median, all items in | median, the same items in both runs (look / rehearse / arm / check) |
|---|---|---|
| scene only before | 50 | 50 (2.8 / 13.9 / 26.2 / 9.3), 20 items |
| scene only after | 53 | 50 (2.7 / 12.2 / 27.0 / 10.9) |
| realistic before | 58 | 49 (3.2 / 10.7 / 26.5 / 10.0), 11 items |
| realistic after | 54 | 51 (2.5 / 13.0 / 25.4 / 11.0) |
| optimistic after | 42 | |

No slower on the same items. (An intermediate version that streamed the reach alone whenever the fingers opened on
the way cost 49 -> 68 s per item: rehearsal 13 -> 26 s, and a stop at the staging point on nearly every pick; it
was replaced, see "the tube stop" below.)

### The tube stop (realistic after, cube_right 6)

On one run the real arm left the rehearsed tube by 102 mrad (right joint 2) on the first pick of the order (the
bottle), and the tube refused the command: a safety stop, the arm out of service, the order's other two items not
tried. The gates did their job; the rehearsal had passed. It did not happen again in 3 reruns of the same scene, nor
in 3 of cube_right 7 (tube max 7-30 mrad; the realistic bench is not bit-reproducible run to run: the error draws
follow the number of looks). The intermediate
version's stop (cube_right 7, left joint 7, 100 mrad) had a found cause -- the real run glided onto the real plan's
pre-grasp shape after replaying the reach, another wrist roll -- and is fixed (the rehearsal's own lines in are
replayed when they were moves of their own, no glide then). The cube_right 6 one is **not explained yet**: the
before runs had 74 mrad (scene only) and 40 mrad maxima, so excursions near the tube existed before; this one went
over. Open question 1.

### Bin hint (a robot-day setup note; nothing relies on it)

Each asked item's pick -> bin rehearsed (right arm, then left; torso held; first-pick table) with the bin where the
scene put it, and moved to two hint spots (`binhint.py`, 60 items):

| bin | items comparable | pick -> bin passes with the scene's bin | with the hint bin |
|---|---|---|---|
| far right (x 0.97, y -0.30) | 54 (+6 where the bin would stand on an item) | 29 | **18** |
| centre front (x 0.97, y -0.05) | 21 (+39 where the bin would stand on an item) | 10 | 11 |

By the scenes' own bin y: y > -0.10: 17/33 pass, -0.20 .. -0.10: 13/21, y < -0.20: 1/6. **Setup note: put the bin
in front of the robot, a little right of its centre line (y about -0.05 to -0.20 in the robot frame, x ~0.95), not
out to the right.** Far right costs about a third of the picks (the left arm can't reach it, and the right arm's
drop from the left half doesn't either); a centre bin gains nothing measurable and takes table room the items need.
The bin's place matters much less than the items' kinds (below).

### Natural motion: joint-1 swing

Joint-1 (shoulder) range of the arm that moved, over passed rehearsals (scene only; `rehearsals[].swing`):

| | passes | whole run median / p90 / max (rad) | runs over 1.5 rad | pick stage median / max | drop stage median / max |
|---|---|---|---|---|---|
| before (2a39cbe + logging) | 28 | 1.29 / 1.86 / 1.96 | 10 | 0.50 / 1.90 | 0.71 / 1.53 |
| after | 43 | 1.19 / 1.90 / 2.10 | 14 | 0.53 / 2.03 | 0.71 / 1.85 |
| the same 18 picks in both | 18 | 1.22 -> 1.27 (max 1.96 -> 2.10) | 6 -> 7 | 0.50 -> 0.50 | 0.70 -> 0.76 |

Demo-2 carries (`SimSkills._carry_path`, 3 personas' flows, firm contact; 15 carries): joint-1 range unchanged
(the largest, the planned fallback after the burger stop: 1.84 -> 1.90 rad, net 1.65 -> 1.56); that carry also
turns joint 3 by 2.4 rad and joint 5 by 1.3-1.5 rad net (3.1 / 3.0 rad range on the way).

**No measurable improvement.** The joint-1 swings here are not IK flips: going from the folded start pose
(joint 1 at -1.38 rad) to the table and to the bin needs 1-2 rad of shoulder. The restart choice (nearest shape)
rarely applies (restarts run only when the normal starts miss), and the demo-2 fallback carry needs a fresh arm
shape because its end (a spot inside the footprint for driving) is far from the arm's shape at the table. The
changes are kept (they never pick a farther shape than before), but they are not what makes the motion look
human; open question 3.

## New on the real robot (robot-day checks)

1. **The fingers open in two steps on most picks**: part-way as the reach starts (as wide as stays 20 mm from the
   bin / table where the hand rests), the rest when the hand reaches the pre-grasp, **as a gripper command between
   two servo ticks of the reach's stream** (the stage marks already run there; a gripper command there is new).
   Check: tick lateness around that command (`servo_gaps`, `ticks_near_watchdog`), the fingers fully open before
   the grasp (the stall check), on a pick next to the bin.
2. The left arm runs a pick on the first look when the right arm's rehearsal fails (it ran only after a re-look
   before): not a new move, but expect more left-arm picks without the "let me look again".
3. The real pick replays the rehearsal's own lines in (pre-grasp, grasp) when they were moves of their own
   (`pre_replay` / `grasp_replay` in the log), instead of planning them again.
4. Torso (only with `ROPLAY_TORSO=1`, off): first torso motion in the voice demo; runbook step 6 must pass first.
   The twin says it won't help at this stance (above), so there is no reason to turn it on for demo 1 now.

## Open questions

1. The 102 mrad tube stop on the realistic cube_right 6 (right joint 2, the first pick): not reproduced in 3
   reruns, cause unknown. The before runs reached 74 mrad. Worth a loop of the realistic bench with every tube
   excursion logged with its stage and the replays before it (RealG2._check_tube and _record wrapped, as the
   reruns here did) before robot day.
2. What's left is mostly **grips, not reach or the bin**: "no IK reach" items are not the far ones (a paper cup at
   x 0.60 and cubes at 0.56-0.61 fail, cubes at 0.81 pass); they are the kinds with few grip families (the 8 cm paper
   cup is near the gripper's opening: 1/13; the 5.5 cm cube 6/16), plus slips in rehearsal. That is the grasp
   coverage from data (Track D / grip prior), not something to tune here.
3. Natural motion: the shoulder swing comes from the start pose and from the demo-2 carry spot inside the
   footprint, not from reconfigurations. A start/ready pose nearer the table's working shape, or a carry spot in
   the arm's own shape family, would do more than a penalty; both change robot-day poses.
4. The decider loses 10 of 60 items to mishearing in every realistic run (a misheard word ends that run's three in
   a row): the order read-back ("bottle, sock roll and cube?") from the realistic-bench report is still the biggest
   lever on three-in-a-row with errors (0/20 here, before and after).
5. Torso: the planner's unseen-space check covers the arm only (`stance._unseen`), so leaning plans are refused late
   by the gate (body_link4 in unseen space); and the chest-to-table clearance at this stance leaves no room to lean.
   If the torso is wanted later, the stance (chassis farther from the table) and that check come first.

## Reproduce

```
python -m roplay.orchestrator.realistic_twin --table both --seeds 0 1 2 3 4 5 6 7 8 9 --out <dir>            # realistic
python -m roplay.orchestrator.realistic_twin --table both --seeds 0 1 2 3 4 5 6 7 8 9 --scene-only --out <dir>  # scene only
... --torso                        # the torso fallback (RealG2 torso on)
python -m roplay.orchestrator.three_twin --mode after --table cube_right --seeds 0 1 2 3 4 --out <dir>      # optimistic
python -m roplay.orchestrator.three_twin --mode after --table demo_table --seeds 0 1 2 3 4 --out <dir>
ROPLAY_ARM_FALLBACK=0              # the session's arm only on the first look (as before)
```
