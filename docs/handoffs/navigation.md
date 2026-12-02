# Handoff: navigation review + plan (B2)

Read `docs/handoffs/_common.md` first.

## Why
Demo 2 (mobile fast food) needs the G2 to drive between stations and stop close enough to grasp
(>= 90 % of arrivals, then an A3 pick succeeds), and to stop for a box in the path. A lot already
exists but it's never been reviewed as a whole or run as a system on the robot.

## What exists (review all of it)
- `roplay/runtime/navigation/` (LiDAR docking: `dock.py`; obstacle stop) + `tests/test_navigation.py`;
- `roplay/runtime/g2/drive.py`, `base_move.py` (driving the base through the GDK), the console's
  driving stage (`docs/console_plan.md`, Stages 5-6, tried on the robot 2026-11-30);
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
**Test (twin):** >= 90 % of arrivals within the arm's grasp window (the A1 reach numbers are in the
roadmap); stops before a box in the path every time.

## Safety
Any driving on the robot only with the user present and the e-stop in reach; speeds stay within
the existing caps in `drive.py` / the console; never change a safety cap without the user.

## You own
`roplay/runtime/navigation/`, `roplay/runtime/g2/drive.py`, `roplay/runtime/g2/base_move.py`,
`tests/test_navigation.py`, new nav tests/scripts, `docs/research/navigation.md`. The brain's
`go_to` tool lives in `roplay/orchestrator/tools.py` (shared): propose changes, don't edit. The
console's driving page belongs to the console session.
