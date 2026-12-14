# Demo 1 in the twin: why three in a row failed, and the fixes (12-06)

**Twin only.** Nothing here touched the robot. The robot profile keeps `control.max_joint_vel_rad_s: 0.3`, and
the gates, their margins, the 100 mrad tube, the accel limits and the drop check are unchanged.

Setup: `roplay/orchestrator/three_twin.py`, mode `after`, the same 10 kept scenes as the cap sweep
(`docs/research/demo1_cap_sweep.md`: cube_right 0-4, demo_table 0-4), the default (fitted) grip contact,
the corrected sim clock.

## Result

| run | 3 in a row | in the bin | false "in the bin" | safety stops | tube max (mrad) |
|---|---|---|---|---|---|
| before (g2-runtime b83aa89), 0.3 | 4/10 | 22/30 | 0 | 1 (tube, 101 mrad) | 100.6 |
| **after (3ebdc9b), 0.3** | **8/10** | **28/30** | 0 | 0 | 9.5 |
| after, `--twin-cap 0.5` | 8/10 | 28/30 | 0 | 0 | 14.1 |

Two runs of the same code gave bit-identical rehearsal inputs (38 of 38 rehearsals: start joints and the look,
see "Determinism" below), so these numbers are not a lucky run.

### Failure reasons, per item that didn't go in

| reason (the last refusal for that item) | before | after (0.3) | after (0.5) |
|---|---|---|---|
| not tried: the scripted decider stopped after a failed fetch | 2 | 0 | 0 |
| "no reach found" (IK misses, `waypoint 0: misses by 47-74 mm`) | 2 | 1 | 1 |
| rehearsal crash, `\|arm_r j6\|+\|j7\| = 1.920 > 1.92` | 1 | 0 | 0 |
| too close to a neighbour | 1 | 0 | 0 |
| too close to the bin | 1 | 0 | 0 |
| safety stop on the real arm (tube, sock roll discard) | 1 | 0 | 0 |
| slipped in the rehearsal (grip, not reach) | 0 | 1 | 1 |
| **total not in the bin** | **8** | **2** | **2** |

The two left after:
- cube_right 0, the can (2.5 cm from the bin wall, 15 cm from the sock roll): every side grip slips in the
  rehearsal (right arm, and the left arm on the retry), and the top grip is 47 mm out of reach (IK restarts
  don't find it either). A grip-realism question, not reach.
- demo_table 3, the sock roll: every side grip slips in the rehearsal; the left arm's grips hold but can't
  reach the bin (it's on the right, 293 mm short). Grip realism again.

### Per-item times (s, items that went in; look / rehearse / check are Mac wall time, motion is servo ticks)

| item | run | n | look | rehearse | motion | check | total |
|---|---|---|---|---|---|---|---|
| cube | before 0.3 | 10 | 5.0 | 8.4 | 29.3 | 11.0 | 53.6 |
| cube | after 0.3 | 10 | 3.6 | 7.6 | 28.8 | 8.8 | 48.9 |
| cube | after 0.5 | 10 | 3.7 | 7.7 | 23.7 | 9.1 | 44.2 |
| can | before 0.3 | 8 | 2.7 | 6.9 | 27.3 | 0.2 | 37.1 |
| can | after 0.3 | 9 | 1.8 | 5.8 | 26.8 | 0.2 | 34.6 |
| can | after 0.5 | 9 | 1.9 | 5.9 | 22.9 | 0.2 | 30.9 |
| sock roll | before 0.3 | 4 | 2.0 | 6.2 | 28.9 | 0.2 | 37.2 |
| sock roll | after 0.3 | 9 | 1.6 | 8.7 | 28.0 | 0.2 | 38.4 |
| sock roll | after 0.5 | 9 | 1.8 | 9.1 | 23.9 | 0.2 | 34.9 |

(The cube's check includes loading the drop check's model at the first drop. The sock roll's rehearse is
longer after: it is often the third item, and its first rehearsal from the ready pose is refused, so the arm
goes back to the start pose and rehearses again; that path existed before, but before the sock roll rarely
got that far.) Per three-item run, look + rehearse + motion + check: 121 s before (with fewer items done),
128 s after at 0.3, 117 s at 0.5. Time spent on items that didn't go in: 228 s over the 10 runs before, 131 s
after.

## What was wrong, and the fixes

All of them general: nothing per item, per scene or per grip.

### 1. The eyes saw what was already in the bin as items on the table (the biggest one)

The bin stands on the table, so its floor is at table height, and an item lying in it passed the eyes'
"standing on the table" test (`perception/eyes/objects.to_tabletop`, |surface_z - table| < 3 cm). After the
first drop, every look had a "thing" standing inside the bin. The rehearsal then also added the session's own
memory of that drop (`RehearsedSkills._with_binned`), so the twin had two items overlapping in the bin, sunk
into its floor. They were thrown about by the physics, and the gate saw a chassis link touching a "binned"
item, or the gripper too close to a neighbour that was really in the bin. All four of "too close to a
neighbour", "too close to the bin", and two of the "can't reach the bin" refusals were this. A "clear the
table" order would also have gone on to pick the bin's contents.

Fix: `to_tabletop` leaves an object whose centre is inside the bin's rim out of the items
(`in_bin_rim`); its points are explained (not an obstacle) unless it rises more than `BIN_RIM_SLACK`
(2 cm) over the rim, which stays an obstacle. The receipt's obstacle note lists them (`in_bin`). This is the
robot's eyes path, not only the twin's.

### 2. The rehearsal crash at `|j6|+|j7| = 1.920 > 1.92`

Reproduced from the dumped rehearsal input (cube_right 1, the can): the arm waited with its wrist 4 mrad
under the coupled rule, and the reach went through `jointplan.plan_joint_path` (RRT). Its samples were drawn
from the per-joint box only, so a waypoint came out at 1.9223; the twin's servo check refused it, and the
exception ended the rehearsal ("something went wrong when I practised it first").

Fixes:
- `jointplan`: every planned pose keeps `COUPLED_MARGIN` (0.02 rad) under each coupled rule (or no closer than
  an end that already is; never over max - 1 mrad); samples are scaled into the rule, and `free()` checks it.
  The IK already kept 1 mrad (`ik._SafetyLimit`), and the timing streams straight joint segments between
  checked waypoints (a convex set), so with waypoints inside, every tick is inside.
- `rehearse`: if the twin's safety check still refuses a command a plan would send, that is a refusal of that
  grip (`safety_refused`, the grip it planned: `SimSkills.planned_grip`), and `rehearse_grips` plans again
  without it. It is never a crash.

The isolated 2-3 rad/s² acceleration spikes on joints 6/7 that the cap sweep noticed were not touched.

### 3. The tube stop on the sock roll's discard (101 mrad, joint 2)

Reproduced on the old code with a stack and the robot's log: the rehearsal's carry and lower were one
motion, so the real carry's replay ran all of it, down to the release point. But the release point the real
run planned again (from the real hold, a few mm different) was more than 4 mm from there, so the code tried
the lower's own replay. That segment starts where the carry started (566 mrad away), so it was refused, and a
fresh straight `move_tcp` line took another arm shape out of the tube.

Fix (`SimSkills._release_at`): a carry replay that ran through the rehearsed lower *is* the lower (the hand is
where the rehearsal let go; the drop check says where it lands). Also `SimSkills._replay` may now start a
segment from the rehearsed sample the arm is at (within `REPLAY_START_TOL`), instead of refusing it, so it
always replays rehearsed commands and never plans again. On the old code with this fix the same seed had no
stop and a tube maximum of 9 mrad. (With fix 1 the stop no longer came up anyway.)

### 4. IK local minima ("misses by N mm")

`ArmIK.solve`: when every try only *misses* the target (nothing in the way, no rule broken), it tries
`IK_RESTARTS` (6) more starts across the safe ranges, the same ones every time (`RESTART_SEED`), with the
elbow and wrist still pulled toward the natural posture. On the dumped inputs this turned a 35 mm bin-drop miss
(demo_table 1, the sock roll) into a pass. A rehearsal that took 5.4 s before takes 5.3-5.4 s after (restarts
run only on failure, mostly in the collision-free pre-check).

### 5. Recovery after a failed pick is robot policy (the review's addition)

Before, only a persona with `double_checks` looked again and retried, and the voice queue stopped at the
first item that failed.
- `tools._pick_again` (every persona): a failed pick gets a fresh look and one more try. A refusal before
  anything moved ("plan") is retried only when the skills can offer something new (`skills.widen`);
  repeating the same choices on the same table would be refused again (the 12-05 re-look loop). Taking the
  waiting arm back to its start pose doesn't use up the retry. Never with something in the hand, after a
  stop, or past `PICK_CAP`.
- `RehearsedSkills.widen`: the retry rehearses the other arm first (every grip family; `retry_arms`, by default
  both), then this arm without the grip families already refused. The refused item is known by where it
  stands (5 cm), since the eyes' ids and kinds change between looks. If the other arm passes, its pick and
  drop plan with it (`_use_arm_of`) until the item is dropped or put back. Every plan is in the rehearsal record
  (`plans`).
- `TableLive` queue: an item that still fails is skipped. It says "I couldn't get the can; going on with the
  next one.", and goes on. The final receipt lists what went in, what was skipped and why, and is not "done"
  unless everything went in. It still stops for something in the hand, the arm out of service, the person
  speaking, or PAUSE / STOP.
- `double_checks` now only words the retry (persona field text updated).

In the final 0.3 run the left arm was rehearsed on 2 retries (the two items left) and passed on neither: its grips slip, or the bin (on the
right) is out of its reach. All 28 items went in with the right arm.

### 6. The harness

The scripted decider said "Done." after the first failed fetch, so the third item was never tried (2 items
before). Now it fetches each item of the order. An item counts as tried once any fetch of it ran (its own,
or the queue's), and gets `--fetches` (1) fetches. `--fetches 0` is the old decider. Results carry
`fetch_order`, and rehearsals carry `grip`, `arms` and `plans`.

## Determinism ("demo_table 4's sock roll flips")

- One rehearsal, the same input, two processes with different `PYTHONHASHSEED`: identical output.
- Two full 10-scene runs of the same code (b38a4f3; rehearsal inputs dumped with a wrapper): all 38 rehearsals had
  identical start joints (0.000 mrad) and identical looks (0.000 mm). The pipeline is deterministic for a
  given code and config.
- So the flips in the cap sweep were between configs (legacy clock vs. sim clock, cap 0.3 vs. 1.0). These
  change the hardware twin's trajectory, and with it the next look and start pose by mm. On a borderline
  plan that is enough. In the old runs, most borderline plans were made borderline by fix 1's phantom items.
  After the fixes, 0.3 and 0.5 give the same 28/30, item for item.

## Tests

- New `tests/test_pick_recovery.py` (11): the retry for every persona; only once; a refusal retried only with
  something new; going back to the start pose doesn't use it up; the widened plans (other arm, then the grips
  not tried; the same item by its spot); none left; the queue skips a refused item, says so and goes on, with an
  honest final receipt; the coupled-rule margin's bounds; the bin's contents are not table items.
- Passing (quick): test_tools, test_personas_skills, test_explain, test_eyes_objects, test_twin_cap,
  test_table_live, test_ik, test_rehearsal_speed, test_stance, test_grab_gates, test_reach, test_rehearsal_gate,
  test_real_g2, test_sim_skills, test_table_live_safety, test_three_in_a_row; and the slow
  test_voice_real_on_twin.

## Open

- The two remaining items are grip slips in the rehearsal (the can near the bin wall, the sock roll at
  demo_table 3). That's grip realism, which this work didn't touch.
- The left arm as a fallback is rehearsed and gated like everything else, but it has never run on the real
  robot in demo 1. `RehearsedSkills.retry_arms = ["right"]` keeps a session to one arm.
- On the robot, the in-bin rule relies on the eyes' bin fit: an item whose centre is inside a bin fitted too
  large would be left out. `resolve_overlaps` handles items overlapping the bin's edge.
- The 2-3 rad/s² single-tick acceleration spikes on joints 6/7 along the coupled rule (cap sweep) are still
  there.

## Reproduce

```
python -m roplay.orchestrator.three_twin --mode after --table cube_right --seeds 0 1 2 3 4 --out <dir>
python -m roplay.orchestrator.three_twin --mode after --table demo_table --seeds 0 1 2 3 4 --out <dir>
# (+ --twin-cap 0.5; <dir>/scenes/: the kept 12-06 scenes; --fetches 0: the old decider)
```
