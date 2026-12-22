# Run 7: the recommended paddle holder, a clamp-on grip sleeve with fingertip cradles (printable spec)

Twin-only study. Nothing has been printed, weighed or put on the robot.
- The dimensions are the twin's boxes (`roplay/rally/mount.py`, `paddle_grip="sleeve"`, mount -45 / -30 / 0).
  The same boxes, masses and inertia went through the rally gate, the IK's self-body check and the twin's arm
  loads.
- Where a dimension depends on the real fingertip, it says so, with the bench step that fixes it.

Sketches:
- `sketch_sleeve_-45_-30_0.png`: **recommended**, the clamp-on sleeve at the in-hand angle;
- `sketch_sleeve_-45_-30_0.05.png`: the alternative, the same faces and cradles on run 6's bent adapter;
- `sketch_sleeve_0_0_0.png`: the sleeve on today's straight handle;
- `sketch_in_hand_-45_-30_0.png`: the bare in-hand grip, not holdable.

## 1. What it is and why

A two-piece printed sleeve that clamps round the paddle's own handle (no cutting) where the fingers hold it.
- Its bore holds the handle at run 6's angle: the handle leans 45 deg in the fingers' plane (tilt about the pads'
  normal), and the face is turned 30 deg about the handle (twist). That puts the face normal 52 deg from the
  approach axis, against 90 deg today. Run 6 got this angle from a bent adapter with a 50 mm offset; here there is
  no bend.
- Its outside gives the fingers what a friction grip lacks:
  1. **flat pad faces at the pads' angle**, whatever the twist inside (TPU 95A, high friction);
  2. **a fingertip cradle on each face**: a channel with a closed end. Turning the paddle about the pads' normal,
     or pushing it along the fingers, has to push a wall into a fingertip. That is bearing, not friction.

Why (twin, `rally_eval --grip-slip`; section 3 of `docs/reports/PINGPONG_REPORT_RUN7.md`):

- **Turning about the pads' normal (tool y) is the only grip axis held by friction alone.** Turning about it does
  not change the width between the pads. Twisting about the approach axis (z) or tipping (x) on a flat face would
  force the fingers apart, so geometry holds those.
- **That friction is too weak, at the assumed 25 N squeeze and 3 mm pad torsion.** The hold is 0.15 N*m. The
  paddle's own gravity torque is about 0.17 N*m, and the swing's torque about y is p99 0.2-0.45, max 0.3-1.0 N*m.
- **In the twin, every friction grip loses the paddle:**

  | grip | lost (paddle turned > 30 deg) | returns, mean |
  |---|---|---|
  | today's grip, natural stance | before the first hit | 0.5 % |
  | today's grip, run 4's upright stance | after 2-11 hits (11 of 12 seed-runs) | 15.0 % |
  | run 6's adapter, plain faces | before the first hit | 3.6 % |
  | bare in-hand -45 / -30 | before the first hit | 6.4 % |

- **The cradles turn y into a geometric hold.** The paddle stays within the 0.5 deg clearance and re-seats. Its
  turn at the end of every seed is 0.0-1.5 deg, and returns match the twin with no slip.
- **Why the clamp-on sleeve over the bent adapter** (both with cradles, natural stance, 3 x 30 balls,
  gentle / DM at caps 1.0 and 2.0):

  | | clamp-on sleeve (in-hand angle) | bent adapter + cradles (run 6 geometry) |
  |---|---|---|
  | returns, gentle 1.0 / DM 1.0 / gentle 2.0 / DM 2.0 | 13.3 / 14.4 / 65.6 / 51.1 % | 17.8 / 25.6 / 53.3 / 47.8 % |
  | mean | 36.1 % | 36.1 % |
  | ready U / contact U (0 = inside every human band) | 0.35-0.36 / 0.37-0.65 | 0.41-0.75 / 0.53-0.84 |
  | margin to the person rule (1.10 m) | **+0.20-0.24 m** | +0.06 m (needs `--reach-margin`) |
  | joint 3 torque / URDF at twin cap 2.0 | 0.91-0.99, no saturated tick | 0.97-1.02, 2 saturated ticks |
  | on the gripper; I_yy about the TCP | 234 g; 0.0026 kg m^2 | 245 g; 0.0044 kg m^2 |
  | the paddle | intact, clamped | handle cut, epoxied and bolted |

  The clamp-on sleeve is the better part except at twin cap 1.0: there the bent adapter returns 4 / 11 points more
  (gentle / DM). The robot's own profile is 0.3 rad/s, below both caps, so neither cap is the robot's speed.

## 2. Geometry

Frames: tool = the gripper's TCP frame, z = approach (out of the fingers), y = the axis the fingers close along.
Sleeve frame: along the handle (L), across the pads (W = tool y), and the third axis (T).

| item | dimension | notes |
|---|---|---|
| outside | **W 45.0 x T 39.8 x L 60.0 mm** | W includes the two 1.5 mm TPU faces (PETG body 42.0 mm across) |
| position on the handle | centred 42.5 mm from the blade's edge (spans 12.5-72.5 mm along the handle) | puts the handle's axis through the TCP with the blade centre 120 mm out, as the twin's `paddle_out_m` |
| bore | the handle's section + 0.2 mm (twin: **30.2 x 24.2 mm**; measure the real handle, they vary, and many flare) | along L, centred |
| bore turn (the twist) | the bore's 30 mm side is turned **30 deg** about L from the W axis | sets the face's turn about the handle. The sign is as the sketch: with the sleeve in the fingers, the face normal comes out at tool (0.61, -0.50, 0.61). Make the bore a separate keyed insert if the twist should be tried at 20 / 30 / 40 deg |
| fingers' angle (the tilt) | the cradles run at **45 deg to L** across each pad face | the fingers close on the faces with the handle leaning 45 deg in the fingers' plane |
| clamp | split along the handle's mid-plane (two halves); 2x M3 x 50 screws with nyloc nuts through the T direction, outside the bore | a 0.5 mm crush gap between the halves, so the screws clamp the handle |
| TPU 95A pad faces | 1.5 mm, covering both W faces (39.8 x 60 mm) | bonded (CA or contact cement), or a dual-material print |
| fingertip cradle (each W face) | channel width = the real fingertip's width + 0.2 mm. The twin's inner fingertip hull is 26 mm wide, so **26.2 mm** as the starting value. Walls 2.5 mm tall, 2.0 mm thick, 5 deg draft, running along the fingers' direction (45 deg to L) | the outer finger's twin hull is 60 mm wide because it includes the finger's side structure: measure both real pads |
| cradle end stop | a closed end 2 mm past the fingertip's end (twin: fingertip ends 15 mm past the TCP, so the stop is at 17 mm along the approach axis) | stops the paddle sliding out along the fingers, and keys where the fingers sit (a repeatable TCP-to-blade transform) |
| fingers' opening | the sleeve is 45 mm across the pads, against 30 mm for today's handle | the OmniPicker opened past 80 mm in the 12-05 cube grips; re-check the stall-width gate's expected value for 45 mm |
| retainer, tether | a hook-and-loop strap round both fingers behind the cradles; a cord from the sleeve to the wrist | as run 6 |

**Measure first.** The twin's finger hulls set the cradle's width and its end stop. Before printing the full part:

1. Close the real gripper on today's handle, with chalk or paint on the handle (`grip_realism.md`, bench rows 0-8).
2. Measure the fingertip marks.
3. Print a 20 mm cradle coupon to check the fit.

The real fingertips splay into a V and touch near their tips (12-05). The cradle floor can be angled to match the
V measured at the stall. The twin has flat pads, so this is untested.

## 3. Material, print, mass

- **Material.** PETG body: 4 perimeters, 40 % gyroid. The twin assumes 1.27 g/cm^3 at 60 % effective fill. Pad
  faces: TPU 95A at 100 %. (PLA creeps under clamp load and is brittle at the hits.)
- **Print.** Each half lies on its split face, so the bore is a half-channel and needs no supports. The cradle walls
  stand up from the top face.
- **Mass (twin estimate):**

  | | today | **clamp-on sleeve** | bent adapter + cradles |
  |---|---|---|---|
  | blade head + 2 rubbers (assumed) | 150 g | 150 g | 150 g |
  | handle (wood 0.45 g/cm^3) | 32 g | 32 g | in the socket |
  | printed part | - | 52 g | 95 g |
  | **on the gripper** | **182 g** | **234 g** | **245 g** |
  | centre of mass (tool, mm) | (0, 0, 97) | (-54, 0, 54) | (-53, 0, 90) |
  | I_yy about the TCP (kg m^2) | 0.0025 | 0.0026 | 0.0044 |

  The screws, nuts and cradle walls add about 10 g that the twin's boxes leave out.
- **Strength.** The part carries no bending lever: the handle runs through it, and the paddle's own wood takes
  the hit bending as it does today. The handle cannot turn in the rectangular bore without breaking the sleeve,
  and the screws' crush stops it sliding. The load on the bore was not computed; the bench strike test (section
  4) covers it.

## 4. How well the cradle has to hold (estimates, not modelled)

- **Loads.** About y, the twin's hit peaks reach 4-6 N*m over an assumed 1 ms contact, and the swing torque
  0.4-1.0 N*m. A cradle wall bears at about half the fingertip's length (~25 mm), so a hit is ~160-240 N on a wall
  for ~1 ms.
- **Cam-out.** With a 5 deg draft, a fingertip can only climb the wall by pushing the fingers apart.
  - The wall's slope gives a self-locking ratio: tan(85 deg) > 1/mu for any mu above ~0.1.
  - So the limit is the gripper's resistance to being opened (its drive's back-drive torque) plus the strap. Both
    are unknown.
  - The twin assumes the stops hold (`grip_slip.py`: 0.5 deg clearance, re-seated by the squeeze).
- **Bench tests before any robot use:**
  1. Clamp a lever to the blade, hang 0.2 / 0.5 / 1.0 N*m, and watch the width reading and a mark on the sleeve.
  2. Drop a ball from fixed heights onto the blade; mark the paddle against the fingers after 50 hits.
  3. Check the strap keeps the fingers closed at the largest drop.
  4. Check the face angle: with the sleeve in the fingers, the blade's face normal should be 52 deg from the
     approach axis.

## 5. Alternatives (not recommended)

- **The same faces and cradles on run 6's bent adapter** (`paddle_grip=sleeve`, mount -45 / -30 / 0.05):
  - Run 6's grip block (117.5 x 30 x 24 mm; PETG 27 mm across + 1.5 mm TPU faces).
  - Cradles running along the block (z -40 to the stop at +17 mm).
  - Run 6's 36 x 30 mm socket at -45 deg, keyed for the -30 deg twist, with the paddle's handle cut to a stub,
    epoxied and bolted (M4).
  - 245 g. Better at twin cap 1.0 (above), worse on reach margin, joint 3 and naturalness.
  - A simpler bar to print, but the paddle must be cut.
- **The cradle sleeve on today's straight handle** (`paddle_grip=sleeve`, mount 0 / 0 / 0):
  - A 77.5 mm sleeve: 2 mm PETG shell, TPU faces, the same cradles. 20.5 g extra (203 g).
  - It holds the paddle just as well (turn 0.0 deg). But it leaves the face to the wrist: natural stance U 0.78-0.91,
    returns 27.5 % mean (25.3 % without it).
- **The bare in-hand grip** (`paddle_grip=in_hand`, no part):
  - The best poses of all (U 0.35-0.36), but it cannot be held.
  - About y it has today's friction-only weakness: the twin loses it before the first hit.
  - The -30 deg twist is held on two of the handle's corners (38 mm across instead of 30 mm), and the squeeze
    itself pushes it back toward flat (~0.15 N*m at 25 N).
