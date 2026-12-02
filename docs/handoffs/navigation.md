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
