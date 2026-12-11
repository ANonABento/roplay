# Inventory: every rule that can refuse, stop, slow or veto a motion or pick (12-10)

Read-only survey of g2-runtime on 12-10 (decisions in `safety_review_1210.md`). "yaml" =
`configs/robots/agibot_g2_omnipicker.yaml`. Effect: **refuse** (nothing sent), **stop** (mid-motion), **slow**,
**veto** (the twin rehearsal fails, so the real arm never tries), **skip** (item never offered), **warn**.
Line numbers are as of 12-10; "~" approximate.

Applies to many rows: a `SafetyViolation`, `MotionStopped`, `HalRefused` or `OutOfRange` in a voice session puts
it out of service until staff reset it (`roplay/voice/table_live.py:101-103, 489-493, 562-571`).

## A. Gate and dead-man
| # | rule | numbers | where | source | protects | effect |
|---|---|---|---|---|---|---|
| A1 | Gate checked every servo tick; PAUSE freezes, STOP freezes then ends | 100 Hz | motion_gate.py:304-332, g2common.py:347-412 | "a convenience stop, not a safety system" (the e-stop is) | people, hardware | stop |
| A2 | Dead-man: heartbeat older than the timeout latches STOP | 0.5 s; page beats every 100 ms | motion_gate.py:88, 314-332; console_app/src/lib/link.ts:11 | assumed | people | stop |
| A3 | Heartbeat stamped in the future is stale | 0.05 s | motion_gate.py:89, 301 | assumed | people | stop |
| A4 | Fresh dead-man before any stream / RealG2 / gripper command (bench opt-out ROPLAY_NO_DEADMAN=1) | | motion_gate.py:356-359; g2common.py:168; real_g2.py:163, 1041 | assumed | people | refuse |
| A5 | Missing gate dir counts as STOP | | motion_gate.py:144-148, 310-313, 341-342 | design | all | refuse/stop |
| A6 | One mover at a time (flock) | | motion_gate.py:411-424; g2common.py:170 | design | hardware | refuse |
| A7 | START only from "start" and at the start pose | 0.03 rad | console/server.py:1841-1857; home.py:27 | assumed | people | refuse |
| A8 | Releases (START, GO, RESUME, RESET, END) need a 1 s hold | 1000 ms | console_app/src/lib/rules.ts:30, 45; safety.ts:1-15 | design | people | refuse |
| A9 | RESUME only from pause; RESET never while running | | server.py:1832-1863 | design | people | refuse |
| A10 | Ease-in after RESUME | 0.3 s; 5 % | g2common.py:145-146, 370-371 | assumed | hardware, people | slow |
| A11 | Arm pushed while paused: re-anchor > 0.02 rad, STOP > 0.10 | 0.02 / 0.10 rad | g2common.py:145, 311-316 | assumed | people | stop |
| A12 | Vendor HAL watchdog on a command gap | 15 ms | yaml:19; real_g2.py:128-132 | vendor, measured | hardware | stop |
| A13 | Health: any *_error / *_estop / joint error_code | | g2common.py:73-97; real_g2.py:266-268; capture_view.py:134, 156 | vendor | hardware | refuse |
| A14 | Joint states frozen while commanded to move (StaleJoints) | 0.1 s and >= 0.01 rad | yaml:258-262; g2common.py:157-158, 324-345 | code default, no fit | hardware | stop |
| A15 | HAL rejects a servo command | | g2common.py:389-392 | vendor | hardware | stop |
| A16 | Voice barge-in holds the arm (stop word, "no", correction, item name) | 0.5 s staleness | voice/barge.py:32-38; table_live.py:100, 176-216; real_g2.py:635-639 | user 12-08 | people | stop |
| A17 | Bench "Play on robot": exact-spec rehearsal <= 900 s, NEAR caps, strict dead-man, gate at START | 900 s | console/bench.py:66, 340-376 | assumed | all | refuse |
| A18 | DRIVE only from START, one step | 0.5 m / 90 deg | server.py:1185-1206 | assumed | people, hardware | refuse |
| A19 | Above 0.3 rad/s only stop_test.py with a typed phrase | <= 2.0 rad/s | g2common.py:232-248, 361-366 | design | people | refuse/stop |

## B. Speed and acceleration caps
| # | rule | numbers | where | source | protects | effect |
|---|---|---|---|---|---|---|
| B1 | Hard ceiling | 2.0 rad/s | embodiment/profile.py:20; g2math.py:27; g2common.py:160, 205-214 | 12-08 stop tests (stopped < 160 ms to 2.0) | hardware, people | clamp/refuse |
| B2 | NEAR joint cap, every run today | 0.3 rad/s (+1 %) | yaml:24; g2math.py:26; g2common.py:369-377; real_g2.py:77, 613-615 | origin undocumented | people ("near") | slow/stop |
| B3 | NEAR link-point speed (planned at 98 %) | 0.25 m/s | yaml:78; robot/speed_cap.py:477-494; real_g2.py:618-625; motion/timing.py:51 | ISO 10218 reduced speed; user 12-06 | people ("near") | slow/stop |
| B4 | NEAR acceleration | 0.5 rad/s² | yaml:40; robot/speed_policy.py:41, 101 | assumed | people ("near") | slow |
| B5 | Speed classes (CLEAR / operator-only) | transit 1.5/2.0, approach 0.4/1.0, contact 0.2/1.0 | yaml:36-39 | user 12-08 + stop test | | slow |
| B6 | Last 10 cm of a transit timed as approach | 0.10 m | yaml:41 | assumed | pick | slow |
| B7 | Operator-only flag: class speeds, links <= 1.0 m/s | 1.0 m/s | yaml:85; speed_policy.py:48-69 | user 12-08 | people ("near") | slow |
| B8 | CLEAR from a person watch (only the ping-pong rig has one) | v_h 1.6, C 0.20, Z_d 0.10, Z_r 0.05, reach 1.10, hold 2.0 s | yaml:46-73; speed_cap.py:84-160 | ISO/TS 15066 + ISO 13855; terms ASSUMED | people | slow |
| B9 | Envelope decel on CLEAR -> NEAR | 5.0 rad/s² | yaml:52 | measured braking 3.6-4.8 | hardware | slow |
| B10 | Stop model for separation | brake 3.6, even 1.0 rad/s², lag 78 ms, lever 2.14 m/rad | yaml:57-64 | measured (lever from twin FK) | people | |
| B11 | Plan margins | vel 0.95; jerk 0.25 s; class tol 2 % | configs/motion_timing.yaml:7-11; timing.py:51, 57, 122 | assumed | hardware | slow |
| B12 | Hand speed: straight lines 0.10 m/s + 0.6 rad/s, grasp 0.08, carry 0.12, lift probe 0.08 | as listed | motion/cartesian.py:17-19, 30; motion/shared.py:46; sim/skills.py:41; motion/grab.py:67 | assumed, "until tracking is measured" | pick | slow |
| B13 | Torso lean speed; arm in a lean <= 0.6 of cap | 0.15 avg (~0.23 peak); 0.6 | grab.py:24, 81 | assumed | hardware | slow |
| B14 | RESET drive home: straight min-jerk; no link-speed check; clearance checked in the twin first since 12-10 (home_line.py) | 0.3 rad/s; >= 1.5 s | home.py:32-33, 107 | assumed | people | slow |
| B15 | move_joints min duration | >= 0.5 s | real_g2.py:123-125, 1010-1025 | assumed | hardware | slow |
| B16 | New stream's first target > 1 tick away: glide at half cap; too far refused | 0.05 rad; 50 % | real_g2.py:78-83, 589-608 | 12-05 incident | hardware | slow/stop |

## C. Joint and limit rules
| # | rule | numbers | where | source | protects | effect |
|---|---|---|---|---|---|---|
| C1 | Reported joint limits | per joint | yaml:113-135 | vendor | hardware | refuse |
| C2 | Margin inside limits | 0.035 rad | yaml:25; g2math.py:22; profile.py:278-285; robot/safety.py:18-34 | vendor behaviour | hardware | refuse |
| C3 | Elbow never straightens | j4 <= -0.1 | yaml:106-107; g2math.py:29 | docs/g2_robot.md:55 (vendor or ours: unsure) | hardware | refuse |
| C4 | Wrist rule | \|j6\|+\|j7\| <= 1.92 | yaml:108-110; safety.py:59-79 | docs/g2_robot.md:55 | hardware | refuse |
| C5 | Joint out of safe range at stream start | 1 mrad | g2common.py:179-181 | design | hardware | refuse |
| C6 | Torso held unless on; <= 2 mrad off the reading | 0.002 rad | real_g2.py:76, 545-560 | runbook step 6 | hardware, people | refuse/stop |
| C7 | Only arm (+torso when on) joints streamed | | real_g2.py:551-552 | design | hardware | refuse |
| C8 | enable_low_latency never used | | g2common.py:109 | vendor | hardware | |
| C9 | Twin-only speed override refused on the robot | | real_g2.py:182-183 | design | hardware | refuse |
| C10 | Stance: base shift/turn, centre of mass in the footprint with an assumed payload | 0.25 m; 0.35 rad; 6 cm; 0.5 kg | motion/stance.py:42-46, 1785 | placeholder | hardware | veto |
| C11 | Soft: score penalty near limits; coupled-rule margin | 0.08; 0.02 rad | grasp_search.py:126-127; jointplan.py:46 | assumed | hardware | rank |

## D. Rehearsal and planning vetoes
| # | rule | numbers | where | source | protects | effect |
|---|---|---|---|---|---|---|
| D1 | Nothing real moves unless the twin pick -> bin -> home passes | | runtime/g2/rehearsed.py:1-7, 376-389; sim/rehearse.py:537-539 | policy | all | veto |
| D2 | Robot keeps a gap from the world | 20 mm | sim/gate.py:31, 316-325 | assumed, sized for 0.3 rad/s | hardware, obstacles | veto |
| D3 | Self gap | 8 mm | gate.py:32 | assumed | hardware | veto |
| D4 | Already-close pair: 3 mm closer, never under 5 mm | | gate.py:39-40, 335-338 | assumed | hardware | veto |
| D5 | Held item touches nothing but the hand | 0 mm | gate.py:329-357 | assumed | pick, other items | veto |
| D6 | Non-pad gripper parts don't push into the item | 0 mm | gate.py:320-324 | assumed | pick | veto |
| D7 | Gap grows with speed from measured tracking; session cap above the fastest measured is refused | 5/7/16 mrad at 0.3/1.0/1.5 | gate.py:60-62, 402-457; rehearse.py:105-109, 336-372 | measured 12-08 | hardware | veto |
| D8 | Unseen space is no entry (1.3 m radius, floor to 1.6 m, <= 0.45 m over table; shoulders 0.45 m and robot 6 cm assumed free) | 2 cm grid | sim/keepout.py:26-39; gate.py:33-38, 227-271 | assumed | obstacles, people | veto |
| D9 | Planner margin from unseen space | +10 mm; 5 mm | stance.py:926; grasp_search.py:88 | assumed | same | veto |
| D10 | Planner gaps: arm-world 23, IK self 12, non-pad touch 4/5, ghost gripper 20 | mm | motion/ik.py:48-69; shared.py:29-30; clearance.py:26-29 | assumed | hardware, pick | veto |
| D11 | Joint-space reach >= 23 mm; trunk >= 30 mm while the torso moves | | grab.py:250-298 | assumed | hardware | veto |
| D12 | Stance torso/base >= 20 mm + 10 mm lean sag | | stance.py:470, 545-562 | assumed | hardware | veto |
| D13 | Other arm riding a base shift keeps 10 mm or is tucked | | stance.py:476-478, 754-775 | twin incidents | other items | veto |
| D14 | Fingers opening on the reach: gap | 3 mm | stance.py:935 | assumed | pick | veto |
| D15 | Joint move home keeps 15 mm; recovery home tolerance | 15 mm; 0.02 rad | rehearse.py:128-131, 258-266 | assumed | hardware | veto |
| D16 | Fail-safe physics: mass +1σ, friction −1σ (floor 0.2); default tier ≈ ×2.2 mass, μ 0.35 | | sim/tabletop.py:262, 281-299, 452; configs/library/objects/estimation.yaml:24-31 | assumed | pick (missing model) | veto via D17 |
| D17 | Twin slip fails the pick (LiftSlip < half the rise after 2 cm; closed on nothing; lost on the way) | 0.5; 2 cm; 0.6 | sim/skills.py:26-28, 684-690, 1112-1127, 1550-1583 | demo1_refusals.md | pick | veto |
| D18 | Pessimistic contact draws | μ×0.94, 20 N, ×1.25 mass | rehearse.py:579-611 | OFF (false refusals 12-05) | pick | off |
| D19 | Twin's own speed/limit checks drop a grip | as B2, B3, C1-C4 | sim/robot.py:82-84, 288-296 | design | hardware | veto |
| D20 | No real bin seen: refuse | rim < 0.05 m | rehearse.py:318-333; real_g2.py:374-379 | design | pick | refuse |
| D21 | Real run stays within the rehearsed path's tube | 0.10 rad | real_g2.py:84-107, 858-905 | assumed | all | stop, out of service |
| D22 | Arm moved during the rehearsal: no real try | 0.01 rad | rehearsed.py:41, 393-399 | assumed | all | refuse |
| D23 | After a real miss, re-find the item near its old spot | 0.15 m | rehearsed.py:42, 369-373 | assumed | pick | refuse |
| D24 | Put-back only to where it came from | | rehearsed.py:18-20 | policy | other items | refuse |
| D25 | Grip-family memory; >= 3 tries with no hold skips; <= 12 families refused per item | 3; 12 | motion/grip_log.py:9, 23; skills.py:180-181 | data rule | pick | veto |
| D26 | Item wider than the opening − margin | 0.1178 m − 10 mm | skills.py:49-52, 543; shared.py:51-61 | hardware + margin | pick | refuse |
| D27 | Carry: held tilt and dip | 0.5 rad; 1 cm | skills.py:36-40, 374-397 | assumed | pick | veto |
| D28 | Reach rejections: arm-shape jump, IK miss, nudge/lean limits | 1.2 rad; 0.01; 0.10; 0.20 m | grasp_search.py:89; stance.py:734, 933, 937 | assumed | pick | veto |

## E. Perception gates
| # | rule | numbers | where | source | protects | effect |
|---|---|---|---|---|---|---|
| E1 | Fresh look for a real pick: younger than the limit, after the last motion | 300 s; 2 s | runtime/g2/freshlook.py:33-34, 100-127 | assumed | pick | refuse |
| E2 | Last check before moving: gate open and look still fresh | | table_live.py:297-306, 1526-1550 | policy | all | refuse |
| E3 | Scene check: table height, near edge, size, item off table, look age | 0.40-1.20; 0.10-1.00; 0.20; 0.03 m; 120 s | yaml:267-275; real_g2.py:326-409 | "code-reviewed guesses" | pick | refuse |
| E4 | Beyond reach + margin: warning only (user 12-09) | 0.10 m | real_g2.py:385-394 | user | | warn |
| E5 | Table moved since last look | 3 cm | yaml:275 | assumed | | warn |
| E6 | Tidy: not on the surface, past the table, out of reach, speck, sliver, too big, the robot | 0.03 m, k=4; 0.10 m | perception/eyes/tidy.py:68-73, 129-137, 165-184 | mixed | pick | skip |
| E7 | Eyes self-checks S1-S3, CAL | coverage 0.5, yaw 5°, noise 6 mm | perception/eyes/checks.py:42-53 | assumed | | warn |
| E8 | Early look counts only if recent | 6 s | table_live.py:109 | assumed | pick | re-look |
| E9 | Wait for the last motion record before a look | <= 5 s | table_live.py:130-133 | assumed | | wait |
| E10 | Read back the order and get a yes first | | table_live.py:67-71, 494-498 | user design | people (intent) | refuse |
| E11 | Closer-look head aim OFF; side sweep OFF in sessions | | closer_look.py:45-46; eyes_look.py:70-71 | off until a robot check | | off |

## F. One-shot vendor commands
| # | rule | numbers | where | source | protects | effect |
|---|---|---|---|---|---|---|
| F1 | Head commanded <= 0.3 rad/s, but peaks 0.75 (0.15 -> 0.39), measured 12-10 | | capture_view.py:43-46; closer_look.py:54 | measured | people, hardware | not controlled |
| F2 | Head: gate checked before sending only; can't be stopped; no dead-man needed | | capture_view.py:113-160; motion_gate.py:472-476 | design gap | people | refuse before only |
| F3 | Nod: amplitude and speed (0.5 commanded may peak ~1.25: extrapolated) | <= 0.2 rad; <= 0.5 rad/s | runtime/g2/character.py:59-71 | assumed | people | assert |
| F4 | Gripper: range, gate + dead-man before sending, vendor speed, ~22 effort squeeze, no force limit in our code | [-0.785, 0] | real_g2.py:120, 1029-1049; yaml:178 | vendor | hardware | refuse before only |
| F5 | Standalone gripper scripts: gate + health only, no dead-man | | runtime/g2/gripper.py:54-55; gripper_steps.py:35-36 | design | | refuse before |
| F6 | Gripper err_code -> SafetyViolation | | real_g2.py:1056-1065 | vendor | hardware | refuse |

## G. Anything else
| # | rule | numbers | where | source | protects | effect |
|---|---|---|---|---|---|---|
| G1 | Hand ends the reach too far from staging | > 3 cm | grab.py:26-28, 1153-1164 | assumed | pick | abort |
| G2 | Grasp line error: retry at half speed, then abort | > 4 mm | grab.py:27, 1262-1271 | assumed | pick | abort |
| G3 | Pre-close check: short / off, one retry | 4 / 6 mm | grab.py:33-42, 683-707 | 12-04 incident | pick | abort |
| G4 | Fingers stalled wider than predicted + 3σ: abort (the +4.7 mm reading offset and the width spread are applied since 12-08: MOT-01 is fixed; the survey misread this) | 3σ | grab.py:48, 1203-1227 | assumed | pick | abort |
| G5 | Fingers stalled narrower than expected | 8 mm | grab.py:47 | 12-05 incident | | warn |
| G6 | Lift probe (OFF) | 0.5 mm | grab.py:54-67; motion_timing.yaml:12-18 | off | pick | off |
| G7 | Other arm can't be tucked: abort | | grab.py:1019-1020 | design | hardware | abort |
| G8 | Contact watch: logging only | 0.03 rad; 8 N·m; 3 ticks | yaml:277-284; real_g2.py:236-244 | unvalidated | | warn |
| G9 | No base motion in demo 1 | | real_g2.py:1071-1076 | policy | | refuse |
| G10 | Rejoin after PAUSE moves on after 20 s | 20 s | real_g2.py:119, 700-721 | assumed | | log |
| G11 | Ping-pong: no motion with a person within reach; ball speed; paddle clearances | 1.10 m; 6.5 m/s | yaml:289-303 | ASSUMED, person-specific | people | refuse |
| G12 | Items per request | 12 | table_live.py:113 | assumed | | stop queue |
| G13 | Preflight / twin-geometry note | | motion/preflight.py:12 | | | warn |
| G14 | No payload limit; mass only via D16, the eyes' clamp (0.02-0.6 kg default, <= 3.0 VLM), and the stance's 0.5 kg | | motion/payload.py; perception/eyes/physics.py:256-268 | assumed | | |
