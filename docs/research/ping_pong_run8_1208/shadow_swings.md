# Run 8: the real shadow-swing test, planned in the twin (data, not robot code)

- **What this is.** The stroke shapes below are real twin strokes: the low-cap planner's swings that met a ball,
  replayed from the twin's servo commands. They are made with the chosen grip, B + the V-matched sleeve (`part.md`),
  in run 6/7's natural stance.
- **Data:** `shadow/shadow_c{1.0,1.5,2.0}.json`, made by `scripts/analysis/shadow_swings.py`. Each has:
  - `joints`: the right arm's joints 1-7;
  - `picked[k].q`: the command, 100 Hz, from the ready pose through the swing and back to rest;
  - `ready_q`, `stance_body` and `start_pose_arm`;
  - `approach`: the route from the start pose to the ready pose;
  - every number in the tables below.
- **Nothing here talks to the robot.** Replaying it needs the user's own stage script, the profile's caps and the
  dead-man, as in the stop tests.

## Before the swings

1. **Body into the twin's stance.** The strokes were planned with the torso leaned, at the robot's setup speed (0.3 rad/s):
   - body joints 1 / 2 / 3 = -0.36 / 0.72 / 0.00 and head joint 3 = -0.36;
   - the left arm = -2.018 / 1.423 / 2.017 / -1.384 / -0.664 / 0.045 / 0.035.

   The robot's start posture (12-08 reading: body -0.694 / 1.567 / -0.868) is a different torso pose. The strokes'
   clearances hold only in the stance.
2. **Right arm from its start pose (hanging, 12-08 reading) to the ready pose.**
   - Start pose: -1.385 / -1.547 / 1.566 / -1.565 / 0.001 / 0.001 / 0.05.
   - The ready pose differs per cap (`ready_q`); at cap 1.5 it is 2.059 / 0.166 / -2.210 / -1.597 / -1.767 / -0.948 / -0.971.
   - One straight joint-space leg passes the rally gate, the table's 17 cm rule and the body gap at the robot's
     placement. The largest joint moves 3.5-3.9 rad, ~4-5 s at 1.0 rad/s.
   - Move it at 1.0 rad/s at most. With a friction-only grip the twin lost the paddle on exactly this kind of
     walk-up (section 2 of the report). The sleeve holds it.
   - At the twin's own placement the same straight leg is refused: it passes 10 cm over the table, under the
     12 cm rule. Do it with the table where the user said it is, or route via the tuck.
3. **Joint 6 sits 0.06-0.07 rad from its limit at the ready pose** (-0.948 against +-1.012). That is inside the
   profile's margin check, but watch it.
4. **Where the table is.** "The front edge ~1.14 m from the head camera" puts the robot's base 1.15 m (straight-line
   reading) or 1.59 m (horizontal reading) behind the end line. The twin stood at 0.764 m.
   - "Real" clearances below use the straight-line reading. It is the closer one, so it is conservative.
   - The strokes were planned against the twin's closer table, so the real table only adds clearance.

## The short list (B + sleeve; caps are labelled twin parameters, the robot's ceiling is 2.0)

Joint speed and acceleration are the twin arm's measured response to the command. The command itself steps each
joint at the cap: `peak_qd_rad_s` = 0.98 / 1.47 / 1.96 rad/s.

**Clearance columns** (table distance = the paddle's closest corner to the table's body):
- twin: at the twin's placement;
- robot: with the table where the user said it is (straight-line reading).

**Clearance holds for all nine strokes:**
- every one passes the rally gate at every 20 ms;
- body / head gap >= 0.10 m (the self-body check's own reading saturates there).

| cap | # | contact (table frame, m: x, y, z over the top) | duration s (contact at) | peak joint speed rad/s (joint) | peak accel rad/s^2 | table: twin / robot (m) | twin tracking max (mrad) | grip load peak, in-plane / flap (N*m) | paddle turn in the sleeve (deg) |
|---|---|---|---|---|---|---|---|---|---|
| 1.0 | 1 | -1.487, +0.111, 0.24 | 2.61 (0.61) | 0.99 (j2) | 20.1 | 0.11 / 0.46 | 64 | 0.27 / 0.29 | 1.5 |
| 1.0 | 2 | -1.452, +0.160, 0.31 | 2.64 (0.65) | 0.97 (j2) | 19.2 | 0.09 / 0.41 | 72 | 0.32 / 0.33 | 1.6 |
| 1.5 | 1 | -1.438, -0.204, 0.32 | 2.93 (0.79) | 1.54 (j2) | 19.6 | 0.13 / 0.44 | 98 | 0.32 / 0.31 | 1.5 |
| 1.5 | 2 | -1.490, +0.070, 0.40 | 2.77 (0.76) | 1.44 (j6) | 29.2 | 0.13 / 0.47 | 98 | 0.33 / 0.45 | 1.5 |
| 1.5 | 3 | -1.493, +0.137, 0.33 | 2.89 (0.75) | 1.39 (j6) | 21.8 | 0.14 / 0.46 | 90 | 0.38 / 0.32 | 1.6 |
| 2.0 | 1 | -1.439, -0.100, 0.34 | 2.11 (0.74) | 1.86 (j6) | 16.1 | 0.11 / 0.45 | 124 | 0.26 / 0.28 | 1.3 |
| 2.0 | 2 | -1.599, +0.105, 0.18 | 2.76 (0.62) | 1.86 (j6) | 22.9 | 0.11 / 0.46 | 112 | 0.34 / 0.46 | 1.5 |
| 2.0 | 3 | -1.616, +0.212, 0.23 | 2.64 (0.71) | 1.86 (j6) | 25.9 | 0.14 / 0.46 | 112 | 0.62 / 0.55 | 1.6 |
| 2.0 | 4 | -1.334, -0.093, 0.45 | 2.66 (0.72) | 1.89 (j2) | 22.5 | 0.10 / 0.42 | 132 | 0.25 / 0.36 | 1.5 |

- y > 0 is the robot's left: the backhand side for a right arm. The list spans the contact's sideways range and
  ends with the fastest stroke.
- "In-plane" is the load about the pads' normal (the blade spinning in its own plane), "flap" the load about the
  third axis.
- **The loads are above what bare grip B holds** (0.11 N*m in-plane, assumed) **on every stroke.** The sleeve's
  pocket (in-plane) and its V-matched faces (flap) take them. The twin's paddle moves within the model's
  clearances: 0.5 deg in the pocket, 1.5 deg pad compliance.

## What to measure

1. **Order and repeats.** Cap 1.0 first, then 1.5, then 2.0. Each stroke 3 times, the stop test's dead-man armed,
   back at rest between strokes.
2. **Tracking.** Log the command and the measured joints, every joint.
   - Pass: max error within 2x the twin's (the column above: 64-132 mrad), and rms like the 14:04 stop tests
     (plan rms 6-19 mrad).
   - A stop from the fastest point within 5 cm. 0 faults.
3. **Paddle slip.** Take a right-wrist-camera frame at the ready pose before the first swing and after each swing.
   The camera looks along the fingers (`grip1_right_wrist_color.jpg`).
   - **In-plane turn:** the handle's angle in the image (the blade spinning about the pads' normal).
   - **Flap:** the handle shifting toward one finger.
   - **Sliding:** a chalk line across the sleeve and the fingertip.
   - Twin: no lasting turn (< 0.5 deg after the swing). Anything that grows swing to swing is slip.
4. **Gripper.** The gripper angle and effort at the stall, before and after (12-08 bare: -0.120 rad, effort 22.5).
   A change of more than ~0.005 rad means the paddle moved in the fingers.
5. **Bare grip B once, at cap 1.0 only, stroke 1, after the sleeve runs**, if the user wants the friction number.
   Tether the paddle to the wrist first: it may turn out of the fingers.
   - Wrist-camera frames as above.
   - The twin predicts the bare paddle turns in its plane on every stroke (loads 0.27-0.33 N*m against ~0.11).
   - How far it turns per swing gives the real torsional friction (`grip_threshold.py`'s model, run backwards).
