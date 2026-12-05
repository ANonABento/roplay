# Ping pong -- paddle mount for the OmniPicker (design spec, for robot day stage 2)

What the twin and the safety gate assume, so the real mount must match it (or the profile's `rally:`
block is changed to match the mount, measured -- never guessed). Nothing here has been built.

## What the code assumes (configs/robots/agibot_g2_omnipicker.yaml `rally:`, roplay/rally/paddle.py)

| Item | Value | Where it's used |
|---|---|---|
| Arm | right (`rally.arm`) | everything |
| Blade centre | 12 cm past the right tool TCP, along its approach axis (`paddle_out_m` 0.12) | IK, FK, the gate's clearances, the swing library's cache key |
| Face normal | the tool's x axis (`paddle_mount_deg` (0, 0): the mount study kept it) | IK (face aim), returns |
| Handle | on the blade's -y side, toward the gripper | the gate's 16 box corners |
| Blade box | 15.5 x 15.5 x 1.2 cm (`paddle_blade_box_m`) | table / net clearance (12 / 15 cm, +5 cm at swing speed), person watch mask |
| Handle box | 3.0 x 10.0 x 2.4 cm (`paddle_handle_box_m`) | same |
| Mass | **not modelled** (the twin's arm carries no paddle) | -- see loads |

## The mount

A rigid adapter the OmniPicker pinches, with the paddle's handle clamped in it:

1. **Grip block** (3D-printed PETG/nylon or aluminium): two flat, parallel faces for the fingers, width
   inside the gripper's range (0-120 mm; aim ~40 mm so the fingers close well short of their stop),
   faces textured or rubber-lined. **Keyed** to the finger pads (a shallow pocket or ridge matching
   each pad) so it can't rotate or slide out of the pinch: friction alone isn't trusted.
2. **Handle clamp**: the paddle handle (cut short if needed: the code's handle box is 10 cm) in a
   two-part clamp with two M4 bolts, or bonded; no play. The blade's face must be square to the
   gripper's x axis (face normal = tool x) and its centre on the approach axis.
3. **Offset**: blade centre 12 cm past the TCP. If the built mount differs, measure it (stage 2: FK vs
   tape, < 1 cm) and set `paddle_out_m` / `paddle_mount_deg` / the box sizes to the measured values
   before any motion with a ball -- the gate's clearances come from them. Changing them invalidates
   the swing library cache (rebuilt automatically: its key includes them).
4. **Release**: a quick-release pin or the gripper itself (open command) to take the paddle off; the
   arm's `rest` pose with the paddle on must clear the body (check in the twin with the measured boxes).
5. **Nothing sharp, nothing loose**: rounded edges on the block; no cable or strap that can catch; a
   tether only if it can't wrap the wrist.

## Loads (why a keyed grip is enough)

- Paddle ~170-190 g (blade ~85 g + two rubbers ~45 g each + handle), centre ~15-20 cm from the flange.
- Swing at the twin's limits (2.5 rad/s, 25 rad/s^2; ~15 m/s^2 at the blade): inertial force ~3 N,
  torque about the grip ~0.5 N*m; gravity ~0.35 N*m. Ball impulse ~0.03 N*s (2.7 g, ~10 m/s change):
  negligible.
- Wrist (joint 5, 18 N*m rated): the paddle adds < 1 N*m. The twin doesn't model it: stage 4's
  identification is done **with the paddle on**, and the twin gets the paddle's mass then.
- At the robot's own cap (0.3 rad/s, stages 1-4) the loads are a tenth of that.

## Stage 2 checks (docs/research/ping_pong_robot_day.md)

- FK blade centre vs tape measure, < 1 cm; face normal vs a square, < 3 deg.
- Shake test by hand with the arm held (motion gate PAUSE): no play at the grip or the handle.
- Glide to the three zones and the rally ready pose at 0.3 rad/s: the measured paddle never under
  12 cm over the table; every stop holds.
- Head depth: the person watch reports no clump at the paddle during the glides (its boxes cover it).
