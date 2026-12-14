# Handoff: navigation review + plan (B2)

Read `docs/handoffs/_common.md` first.

## Why
Demo 2 (mobile fast food) needs the G2 to drive between stations and stop close enough to grasp
(>= 90 % of arrivals, then an A3 pick succeeds), and to stop for a box in the path. A lot already
exists but it's never been reviewed as a whole or run as a system on the robot.

## What exists (review all of it)
- `roplay/runtime/navigation/` (LiDAR docking: `dock.py`; obstacle stop: `watch.py`), both on
  `roplay/perception/lidar.py` (`obstacles_2d`, `scan_to_base`); `tests/test_navigation.py`;
- `roplay/runtime/g2/drive.py`, `base_move.py` (driving the base through the GDK), the console's
  driving stage (`docs/console_plan.md`, Stages 5-6). **Read the "Stage 6 tried on the robot
  (2026-11-30)" table first**: moves overshoot 4-6 cm, turns ~2 deg off, the vendor's own collision
  check blocks moves near the table and flickers mid-move, the GDK has no docking call, moves only
  ran after a new map was made on the iPad, ~3.5 s from hold to wheels;
- where `go_to` really runs: `roplay/sim/skills.py` `go_to` (the receipt), `roplay/sim/robot.py`
  `go_to_station` / `dock_at` / `shift_base` / `move_base_to` (twin base, A* route, error model),
  `roplay/sim/sensors.py` (sim LiDARs); on the robot `real_g2.py` `go_to_station` / `move_base_to` /
  `shift_base` / `lidar_scan` all still refuse, and `rehearsed.py` `go_to` refuses ("I don't drive yet");
- `docs/plan.md` (search: nav, LiDAR, dock, go_to), `docs/g2_robot.md` (GDK `move_chassis`,
  navigation, SLAM, map; the two Livox LiDARs; why ROS 2 topics aren't visible from our login);
- the sim side: mobile base + sim LiDARs in `roplay/sim/`, the `go_to` tool in the brain.

## Phase 1: research + review (write `docs/research/navigation.md`)
- Frontier survey: how mobile manipulators navigate and dock for manipulation in 2024-2026 (Nav2
  and its docking server, vendor stacks, Mobile ALOHA / TidyBot / OK-Robot / HomeRobot-style
  systems, learned vs classical last-cm docking, LiDAR scan matching, AprilTag / fiducial docking);
  what AgiBot's GDK navigation / SLAM offers and how good it is.
- Code review of everything above: what works, what's untested, what's unsafe, gaps against B2's test.
- A plan for B2: what to use from the vendor, what's ours, the order, each step's pass/fail test,
  and exactly what goes on the Robot-day queue.

## Phase 2: build (after the user OKs the plan)
Everything testable without the robot: the twin's mobile base + LiDAR, docking accuracy over many
random stations / starts, obstacle stop, the `go_to` receipt honesty. Robot steps go on the queue.
**Test (twin):** >= 90 % of arrivals are graspable: after `go_to`, the A3 planner finds a reachable
grip for the station's item (the roadmap's B2 test; for reference, A1's twin reach at `roadmap.md`
"Twin reach, right arm": chassis front ~6 cm from the table, reach 10-30 cm past the edge, centre
line to 20 cm right), over random stations / starts, with the drive's measured error model (4-6 cm
overshoot, ~2 deg turns). Obstacle: a 30 cm box dropped in the path at full drive speed, every time
the base stops with >= STOP_MARGIN to spare and `go_to` returns `stopped`, never `done`.

## Safety
Any driving on the robot only with the user present and the e-stop in reach; speeds stay within
the existing caps in `drive.py` / the console; never change a safety cap without the user.
`drive.py` caps a trip at 2 m (MAX_TRIP, "odometry drifts; there is no map"). Station-to-station
driving on the vendor map will likely need more: put that to the user in the Phase 1 plan.

## You own
`roplay/runtime/navigation/`, `roplay/runtime/g2/drive.py`, `roplay/runtime/g2/base_move.py`,
`roplay/perception/lidar.py`, `tests/test_navigation.py`, new nav tests/scripts,
`docs/research/navigation.md`. Not yours: `sim/skills.py`, `real_g2.py`, `rehearsed.py` (arm
session), the `go_to` signature in `roplay/orchestrator/tools.py` (shared), the console's driving
page (console session). `sim/robot.py`'s base methods and `sim/sensors.py` have no owner: agree
with the arm session before editing them, or put the logic in `runtime/navigation/` and have them
call it (as `dock_at` already calls `scan_dock`).

## Already built (2026-12-01, twin): arm posture follows the route
The old `go_to_station` always did: back 0.42 m, stop, fold to TRAVEL (a searched pose: wrists
twisted, the left hand crossed to the middle), drive, stop, unfold, dock. Replaced by
`roplay/runtime/navigation/trip.py` (one sequence for any robot; `SimRobot.go_to_station` calls it)
and `posture.py`:
- **Why the arms come in at all:** at the ready pose the hands are 0.84 m from the base centre
  (base 0.40 m), so a turn on the spot sweeps twice the circle; arms out across a room also
  look wrong and are a hazard to people. Kept out only for a short (<= 1 m) trip whose route is
  clear for the arms' full sweep.
- **Carry pose:** solved by the arm IK from rules (hands low in front of the hips, leaning a
  little forward, roll joints near neutral, every part inside the base circle, clear of the
  body), then made symmetric by mirroring the better arm (sign pattern found from the model).
  Reach 0.37 m. Cached in `data/reach/`. Rendered and checked by eye: arms relaxed by the sides.
- **Overlap, provably safe:** an arm move only runs while the base is somewhere the whole move
  was checked clear standing still (planning copy, 3 cm gap). Leaving: back away at normal speed,
  start folding once past the point where the fold is clear (back-off = what the fold needs,
  0.34-0.40 m here, not a fixed 0.42). Arriving: roll in to the unfold spot unfolding on the way,
  never past it; re-planned from where navigation really stopped.
- **Arrive straight on:** stations without a table are approached 0.30 m short on their heading,
  then rolled straight in (the base is a rectangle; arriving at an angle swung a corner into the
  bin on one seed and the obstacle stop gave up).
- **Refusals:** no room to fold / unfold -> PathBlocked with the reason, arms untouched.
- **Width guard:** before driving, the real reach of every arm (the holding arm too) is measured;
  if something sticks out past the base, the route is planned for that width or the trip is
  refused with the reason (seed 9 of the fries flow: the skill's carry step left the carton
  0.44 m out front; the old code drove like that).
- **Twin yaw wrapped** to (-pi, pi] after each drive (it counted whole turns).
- **Leaving checks the backing sweep too** (roplay-06: a hand at the ready pose dragged a 14.5 cm
  soda as the base backed away). Ways out, in order: fold directly; lift the hands 12 cm straight
  up first (IK every 1.5 cm, so the fingers don't dip into what's under them); go through the
  ready pose. A hand that starts within 3 cm of something may pass up to 5 mm closer, never under
  5 mm. The holding hand's item is left out of the checks; the width guard counts only arm parts
  below the tallest table + 20 cm, and lets an arm reach 5 cm past the base circle.
- **SimRobot.hold** keeps a joint parked on its safety margin on the margin (it read a hair past it
  and every later command was refused; from the ping pong session).
- **Open, arm session:** the fries pick swings on ~3 mm / 0.3 deg of docking difference (one
  extra random draw flips seed 0 on the old code too); `test_sim_skills` and
  `test_stance::test_sim_robot_picks_up_a_far_item` pin seed 0 and fail with the new trip.
  Fries flow over seeds 0-11: 10/12 before the trip, 7/12 after (fails: pick slip, a place tip,
  an IK QP exception thrown out of `grab.reach_while_leaning`, the carry step leaving the item out).
- Tests in `tests/test_navigation.py` (carry pose, trips on 2 seeds, refusal, arms kept out).
- **Open for B2:** the real robot can't move arms and base together yet (`RealG2` refuses);
  the trip then folds after backing / unfolds standing (`moves_arms_while_driving = False`).
  `RealG2` also needs `planning_state` (the twin's copy at the robot's pose) and `creep`. The
  route planner's 0.40 m circle undercuts the 0.80 x 0.66 m chassis corners (0.52 m): fine with
  the straight approach, but worth a proper footprint in the profile.

## Overnight sweep (2026-12-02, twin only): demo scene, seeds 0-29 x 3 personas
`scripts/grade_twin.py --seeds 0-29 --personas hothead,rookie,burnout`, run from frozen
snapshots of the tree (other sessions' uncommitted edits included) with and without the
navigation changes (`robot.py` from 57fda45, no trip/posture):

| | pass | hothead | rookie | burnout | runs stopped by navigation |
|---|---|---|---|---|---|
| before nav (old tuck) | 30/90 | 9 | 11 | 10 | 4 `drive_blocked` (obstacle stop gave up) |
| nav, as committed (c766c3d) | 28/90 | 6 | 10 | 12 | 8: 6 "no room to bring the arms in", 2 "an arm sticks out" |
| nav + `_room_back` fix | **30/90** | 8 | 10 | 12 | 5, all "an arm sticks out" (seeds 13, 16, 23) |

The bar is 80 %; the gap is picking, not navigation. Failure causes (nav + fix): 43 `no_grip`
(no grasp with a clear approach, nothing moved), 4 more pick failures, 3 `handover_reach`, 2
`tipped_after`, 1 each `grasp_miss` / `tray_full` / `tray_reach`, and the 5 navigation stops.
Seeds 24-29 fail the first burger pick on every persona. 18 runs pass both before and after;
which ones flip is mostly pick sensitivity (the fries pick swings on ~3 mm of docking).

- **Fixed (navigation's bug):** `venue.room_behind` returns 0 when the start pose is already
  closer to a table than the base radius -- normal after a pick's stance steps the base in
  (seed 23: 5 cm past the stand spot). Every way out then looked blocked. `trip._room_back`
  counts a backing step while it fits or at least doesn't get closer to anything. Test:
  `test_room_to_back_away_counts_from_a_docked_pose`.
- **Open, arm session (`skills._carry`):** after a far pick (hand 0.57 m in front of the base)
  the carry step lifts and pulls in along straight lines with the grasp rotation held fixed;
  neither line is reachable (IK errors 8 cm, then 30 cm), the arm stays 0.34-0.37 m out, and
  navigation refuses a route that wide. Before navigation the twin drove like that anyway. Fix
  belongs in `_carry`: keep the item upright but let the hand's yaw go free and move to a solved
  carry configuration (joint space, checked), not a fixed-rotation line.
- **Open, navigation:** the width guard models anything sticking out as a wider circle (turns on
  the spot). In this 3 x 3 m booth the most clearance anywhere is 0.93 m, at the centre, so no
  route of 0.75 m+ exists between stations: a forward-sticking arm is always refused. A
  directional footprint (full circle only where it turns, forward extent while driving straight)
  would let it through; not built -- the `_carry` fix removes the case.
- **Not reproduced:** seeds 7, 9, 24 still hit "no room to bring the arms in" after a failed
  grasp (the arm backs off somewhere odd); those runs had already failed the pick, and the rerun
  of seed 24 took a different path (the twin isn't deterministic across processes there).

## RealG2 drives (2026-12-02, twin-tested; not yet run on the robot)
- `runtime/g2/g2base.py`: the drive loop, out of `drive.py` (legs: translation then turn, gate
  PAUSE cancels and RESUME drives only what's left, STOP / robot error / the base's own collision
  refusal end it, 2 m per drive). `drive.py` is now a thin CLI over it, same commands and RESULT line
  (the console's drive buttons are unchanged).
- `runtime/navigation/real_base.py`: venue-frame driving for RealG2 on odometry (anchored where the
  robot is put down: the scene's start station), routes from the twin's planner (turn to face,
  drive straight, turn at the end; the route is capped at 2 m too), creep / shift, `planning_state`
  and `bumps` on the mirror, odometry dock DOCK_SHORT (6 cm) short of the stand spot.
- `real_g2.py`: drives only when handed a `g2base.Base` (`base=`); then `go_to_station` runs the
  same trip as the twin, arms and wheels taking turns (`moves_arms_while_driving = False`, the
  servo stream closed before every drive). Without it, every base call still refuses (demo 1).
- `runtime/navigation/twin_hw.py`: the GDK's base + arm calls answered by the twin (odometry with
  its own origin) -- RealG2's whole code path against physics.
- `runtime/g2/go_station.py`: `--twin` rehearses anywhere, `--real` drives the robot (checks: health,
  charger out, odometry, no task running, gate open). Twin: counter -> drinks -> fries -> trash ->
  counter touches nothing, safety receipt clean; with every move overshooting 5 cm too.
- Tests: `tests/test_real_drive.py` (drive loop, pause/resume, stop, blocked, drive.py CLI, RealG2 on
  the twin between stations, with overshoot, refusal without a base).
- **Robot day (user present, e-stop in reach):** (1) `drive.py check` + one console drive button
  (the refactor); (2) a measured venue file (tables + stand spots), robot put down at the start
  station; (3) `go_station --real --start <s> <next>` one station at a time. Watch: the vendor's
  collision check near tables (blocked leaving / docking), the overshoot vs DOCK_SHORT, the carry
  pose on the real arms (folds after backing, unfolds standing), odometry drift over a few trips.
- **Not done:** LiDAR on RealG2 (dock to the table face + re-anchor odometry; `scan_dock` exists);
  the live voice loop builds RealG2 without a base and with the A4 table scene (`voice/table_live.py`,
  voice session) -- demo 2 needs `base=` and a venue scene there; `rehearsed.py` `go_to` still
  refuses (arm session); the 2 m cap per route stays until the user decides (vendor map).
