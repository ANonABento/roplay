# Ping pong -- robot-day test plan (draft for the final review)

Goal: play ping pong with the G2. This is the staged path from the twin (docs/research/ping_pong.md,
sections 7-10) to a real rally. **Nothing here has run on the robot.** Robot day comes after the final
review and wire-up round, with the user present. Every stage needs the user's go, and every stage above
0.3 rad/s needs the user to pick the cap.

## Ground rules (every stage)

- The user is at the e-stop; one other person (or the user) feeds balls; nobody else inside 1.5 m of
  the robot's right arm.
- The profile's `control:` (0.3 rad/s) is never edited. A faster arm for ping pong only (stage 5+)
  would be a separate, opt-in profile variant (e.g. `agibot_g2_omnipicker_pingpong.yaml`) that the user
  creates or approves, used only by the rally, with its own `max_joint_vel_rad_s`. RealG2's Servo caps
  at that profile's value; the rally refuses to start if a swing needs more (`can_swing`).
- All rally safety layers on: the gate (paddle >= 12 cm over the table, >= 15 cm from the net, plus
  5 cm at swing speed), the live clearance watch on the *measured* arm, smooth stops on a stop word or
  a person within 1.1 m of the shoulder, the motion gate (pause / stop), RealG2's position rules and
  watchdog.
- Torso, head and left arm stay put (`RealG2` refuses torso motion while it's off).
- Each stage has a pass line; a fail ends that stage for the day.

## Before robot day (desk / twin; wire-up round)

| Needed | State | Notes |
|---|---|---|
| Stereo ball tracker (head stereo pair -> colour ratios -> triangulate) | **built (twin-rendered frames)** | `StereoTracker` + `GdkStereoSource` (records pairs; `replay()` offline); 76% returns on rendered frames, 2.7 ms a pair. Needs on stage 1: the stereo lens (`read_intrinsics`), the stamp clock, colour thresholds on real frames, head pitch for the far end (ping_pong.md section 13) |
| Person points (3D, for the 1.1 m stop) | **built (twin-rendered)** | `PersonWatch` (= `rally.persons`): head depth in front + both chassis LiDARs beside / behind (the head can't see there); fails closed if a source goes quiet 0.2 s. Stage 1: real self-filter on the moving arm, false stops per minute |
| Table pose (calibration) | **built (twin-rendered)** | `table_from_depth` on one head depth look (full resolution): near corners 7-27 mm, yaw <= 1.2 deg at stands >= 0.55 m; the drift check reuses it between points. ArUco markers only if that's not repeatable on the real table |
| Paddle mount in the OmniPicker | **spec written, not built** | docs/research/ping_pong_paddle_mount.md: keyed grip block + handle clamp, blade centre 12 cm past the TCP, face = tool x; measure it on stage 2 and set the profile's `rally:` boxes / offset to it. The twin doesn't model the paddle's mass (< 1 N*m at the wrist): stage 4 identifies with it on |
| Ping pong in the session / console | **wired (twin)** | Scenario `ping_pong_live`; `voice/run.py` -> `RallyLive` (stop words reach the arm; operator stop = out of service). `arm: real` refuses until stages 1-3 pass; then: RealG2 + StereoTracker/GdkStereoSource + PersonWatch (head depth + LiDARs) + table_from_depth behind the same `RallyLive` |
| Real-time swing planning | **built (twin)** | Swing library as warm start: ~15-20 ms median on the Mac (was ~2 s), 50 ms budget, over-budget plans dropped (`plan_wall_guard`); Thor timing unmeasured (stage 0). Needed only from stage 6 |
| Feedforward for the real controller | **twin only** | Needs stage-4 identification |

## Stages

**0. Rehearse in the twin, same code path.** The full rally stack with `SimRobot` (twin) and the
real-robot wiring (session, toolbox, trackers behind their interfaces), the morning of. Pass: the
rung-0 and rally test suites green; planner timing on the Thor (median under the 50 ms budget); a dry rung-0 point through the console in the twin.

**1. Sensors only, arm still** (no motion). Read the stereo lens (`stereo_robot.read_intrinsics`); record
2-3 min of tossed / gently hit orange balls on the head stereo at 30 fps (`GdkStereoSource(record_dir=...)`;
check the stamp clock and left/right sync), then replay them through `StereoTracker` offline; the table, and people walking up. Measure: ball found in >= 90% of frames inside
2.5 m; triangulation noise vs range (twin assumes 4 mm + 3 mm per m^2); capture-to-result latency on the
Thor (twin assumes 50 ms); the real bounce (Kz, Kxy; twin 0.90 / 0.94); person points stable inside
1.5 m. Pass: numbers for the twin + a working first tracker.

**2. Paddle on, arm at 0.3 rad/s, no ball.** Mount the paddle; check its real offset against the
model with a ruler (FK vs tape, < 1 cm). Table pose from stage 1. Glide to the three zones and the
rally ready pose at 0.3. Trigger each stop: say "stop" mid-glide, step within 1.1 m, ask the gate to
refuse a pose 5 cm too low. Pass: every stop is smooth and holds; the measured paddle never under
12 cm over the table; 0 faults.

**3. Rung 0 with balls, 0.3 rad/s** (the zone game: the robot calls a zone, sets the paddle, holds
it; the user hits at it). 20 points. Pass: the robot's call (stopped / got past) agrees with what
happened in >= 18; 0 faults; twin comparison: 77% blocked, 94% calls right (section 7).

**4. Arm identification at 0.3 rad/s.** Small sines / steps on the right arm, logging command and
measured joints at 1 kHz (the 11-28 recordings did the same): fit the controller (kp, kv, friction,
lag) the feedforward needs. Pass: the twin's arm replays the run within its 11-28 accuracy.

**5. Speed step-up, no ball (user picks each cap).** With the ping-pong profile variant: 0.6 -> 1.0
-> 1.5 -> 2.5 rad/s, each only after the last passed. At each: shadow swings in the air (paddle well
clear of the table), tracking error vs the twin (feedforward on), the wrist (joint 5, 18 N*m) at
speed (the twin says it follows 2.5 rad/s once the controller's damping is modelled as a controller
term -- unmeasured), smooth stop from top speed (stop distance vs the twin's), servo latency / watchdog.
Pass per step: tracking within 2x the twin's, stop distance within the gate's 5 cm extra, 0 faults.

**6. Swings at balls, fed gently, at the passed cap.** The rally with the swing library. Start with
balls fed to the middle (twin: 66% returned at 2.5 rad/s, 55% against mixed spin). Pass: returns
over the net; 0 faults; every stop smooth.

**7. Rallies.** Placed anywhere, then the person's normal game.

## What the twin can't tell us yet

The real controller at speed; the real bounce and spin; stereo noise at the far end (the twin says
per-frame noise there dominates and a faster camera doesn't help -- a second camera beside the table
would); planning compute on the Thor; how people actually hit at a robot.
