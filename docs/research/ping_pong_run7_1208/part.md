# Run 7: the recommended paddle holder, a printed grip sleeve with fingertip cradles (printable spec)

Twin-only study. Nothing has been printed, weighed or put on the robot. Dimensions are the twin's boxes
(`roplay/rally/mount.py`, `paddle_grip="sleeve"`), where the same boxes, masses and inertia went through the rally
gate, the IK's self-body check and the twin's arm loads. Where a dimension depends on the real fingertip it says
so, and the bench step that fixes it.

Sketches: `sketch_sleeve_-45_-30_0.05.png` (recommended), `sketch_sleeve_0_0_0.png` (the same sleeve on today's
straight handle), `sketch_in_hand_-45_-30_0.png` (option b, not recommended).

## 1. What it is and why

Run 6's adapter (a 45 deg bend between the fingers and the blade), with its grip block changed in two ways:

1. **Fingertip cradles.** Each finger pad sits in a shallow channel with a closed end. Turning the paddle about
   the pads' normal (tool y) or pushing it along the fingers then has to push a channel wall into a fingertip. That
   is bearing, not friction.
2. **High-friction pad faces.** TPU 95A on the channel floors instead of bare PETG, for the turn the cradle's small
   clearance still allows.

Why (twin, `--grip-slip`, section 3 of `PINGPONG_REPORT_RUN7.md`):

- **Turning about the pads' normal (y) is the only grip axis held by friction alone.** Turning about it does not
  change the width between the pads, so nothing else resists it. Twisting about the approach axis (z) or tipping
  (x) on a flat face would force the fingers apart.
- **That friction is too weak.** The friction hold about y (2 x mu_t x N = 0.15 N*m at a 25 N squeeze, 3 mm pad
  torsion) is below the paddle's own gravity torque, and below the swing's torque (p99 0.2-0.45, max 0.3-1.0 N*m).
- **So both friction grips lose the paddle in the twin before the first hit:**
  - today's paddle in today's grip (`natural_chain_body+slip`);
  - run 6's adapter with plain faces (`n_-45_-30_0.05+noprior_reach_slip`).
- **The cradles turn y into a geometric hold.** With them, the paddle stays within the 0.5 deg clearance and
  re-seats: total turn at the end of every seed 0.0-1.5 deg. Returns are unchanged from the no-slip twin.

## 2. Geometry (tool frame: TCP origin, z = approach, y = the axis the fingers close along)

The mount is run 6's chosen one: **tilt -45 deg** about tool y, **twist -30 deg** about the tilted handle, **bend 50
mm** past the TCP along z. Face normal (tool) (0.61, -0.50, 0.61), 52 deg from the approach axis; blade centre (tool)
(-85, 0, 135) mm.

| item | dimension | notes |
|---|---|---|
| grip block | 117.5 mm along z (from 57.5 mm behind the TCP to 10 mm past the bend) x 30.0 mm across the pads (y) x 24.0 mm (x) | 30.0 mm outside across the pads, so the fingers close where they do on today's handle |
| PETG core under the pads | 27.0 mm across y | the 1.5 mm TPU faces bring it back to 30.0 mm |
| TPU 95A pad faces | 1.5 mm thick, 24 mm wide, 77.5 mm long (z from -57.5 to +20 mm) | printed separately and bonded with CA / contact cement, or as a dual-material print |
| fingertip cradle (each pad face) | channel width = the real fingertip's width + 0.2 mm. The twin's inner fingertip hull is 26 mm wide (x +-13 mm), so **26.2 mm** as the starting value (the outer finger's hull is 60 mm wide because it includes the finger's side structure: measure both real pads); walls 2.5 mm tall, 2.0 mm thick, 5 deg draft; floor = the TPU face | the cradle is wider than the 24 mm block, so the walls overhang the block by 1.1 mm each side: the block is 28.2 mm in x along the cradle |
| cradle end stop | a closed end at z = +17 mm (2 mm past the twin fingertip's end at +15 mm), same 2.5 mm wall | stops the paddle sliding out along the fingers and keys where the fingers sit (a repeatable TCP-to-blade transform) |
| cradle length | from the end stop back to z = -40 mm (the fingertip pad region in the twin: z -38 to +15 mm) | open at the back |
| neck / socket | as run 6: hollow 36 x 30 mm outside, 3 mm walls, 52.5 mm along the tilted handle from the bend to the blade's edge | the paddle's handle is cut to a stub, epoxied in, and pinned with one M4 bolt across the 30 mm side; the socket's flats set the -30 deg twist |
| retainer | hook-and-loop strap round both fingers and the block, behind the cradles | keeps the fingers from being pushed open by a hit |
| tether | a short cord from the block to the wrist | if the paddle does come out, it cannot fly |

**Measure first.** The twin's finger hulls set the cradle's width (26.2 mm) and where it sits (z -40 to +17 mm).
The real fingertips' width, length and closing position decide the final numbers:

1. Close the real gripper on today's handle with chalk or paint on the handle (`grip_realism.md`, bench rows 0-8).
2. Measure the marks.
3. Print a 20 mm cradle test coupon before the full part.

The fingertips splay into a V and touch near their tips. The cradle floor can be angled to match the V
measured at the stall. The twin has flat pads, so this is untested.

## 3. Material, print, mass

- **Material.**
  - Core and neck: PETG, 4 perimeters, 40 % gyroid. The twin assumes 1.27 g/cm^3 at 60 % effective fill.
  - Pad faces: TPU 95A, 100 % infill.
  - (PLA is stiffer, but it creeps and is brittle at the hit loads. ASA works if the room is warm.)
- **Print orientation.**
  - Grip block lying on its 24 mm face, so the layers run along the bar and the hit's bending is carried along
    the layers. The cradle walls then stand up from the bed, so print them without supports.
  - Neck socket printed at its -45 deg tilt as part of the block. Support the socket's overhang.
- **Mass (twin estimate):**

  | | today | run 6 adapter | **this part** |
  |---|---|---|---|
  | blade head + 2 rubbers (assumed) | 150 g | 150 g | 150 g |
  | handle / stub (wood 0.45 g/cm^3) | 32 g | in the socket | in the socket |
  | neck / socket | - | 28 g | 28 g |
  | grip block (+ TPU faces) | - | 64 g | 67 g |
  | **on the gripper** | **182 g** | **243 g** | **245 g** |
  | centre of mass (tool, mm) | (0, 0, 97) | (-54, 0, 91) | (-53, 0, 90) |
  | I_yy about the TCP (kg m^2) | 0.0025 | 0.0044 | 0.0044 |

  The cradle walls add a few grams that the twin's boxes leave out.
- **Strength (hand calculation, as run 6).** About 2.6 N*m at the neck in the hardest hit gives about 0.85 MPa
  in the 36 x 30 x 3 mm section, against ~20-30 MPa PETG layer adhesion. The bolted / bonded stub is the weaker
  joint; the bolt is the backup.

## 4. How well the cradle has to hold (estimates, not modelled)

- **Loads.**
  - About y, the twin's hit peaks reach 4-6 N*m over an assumed 1 ms contact, and the swing torque 0.4-1.0 N*m.
  - A cradle wall bears at about half the fingertip's length (~25 mm), so the hit is ~160-240 N on the wall for
    ~1 ms.
- **Cam-out.** With a 5 deg draft, a fingertip can only climb the wall by pushing the fingers apart.
  - The wall's slope gives a self-locking ratio: tan(85 deg) > 1/mu for any mu above ~0.1.
  - So the limit is the gripper's resistance to being opened (its drive's back-drive torque) plus the strap. Both
    are unknown.
  - The twin assumes the stops hold (`grip_slip.py`: backlash 0.5 deg, re-seated by the squeeze).
- **Bench tests before any robot use:**
  1. Hang a known torque on a lever clamped to the blade (0.2, 0.5, 1.0 N*m) and watch the width reading and a
     mark on the block.
  2. Drop a ball from fixed heights onto the blade and mark the paddle against the fingers after 50 hits.
  3. Check the strap holds the fingers closed at the largest drop.

## 5. The two other options (not recommended)

- **The same sleeve on today's straight handle** (`paddle_grip=sleeve`, mount 0/0/0):
  - Mechanically simpler: a 77.5 mm sleeve, 2 mm PETG shell, TPU faces, the same cradles. It slides onto the
    handle; no cutting. It weighs 20.5 g: 203 g total.
  - It fixes the grip, but not the wrist. The face still has to come from the wrist, so the natural stance keeps
    run 5's 70-80 deg wrist deviation.
  - It is the fallback if the bend cannot be printed strongly enough.
- **The paddle held tilted / twisted in the fingers, no part** (`paddle_grip=in_hand`):
  - The -45 deg tilt alone is holdable: the pads still sit on the handle's flats, but about y it has the same
    friction-only weakness as today.
  - The -30 deg twist is not holdable. The pads ride on two corners of the handle (38 mm across instead of 30
    mm), and the squeeze itself pushes the handle back toward flat (~0.15 N*m at 25 N).
  - In the twin, any hit toward the flats ratchets the twist away, and it never comes back.
