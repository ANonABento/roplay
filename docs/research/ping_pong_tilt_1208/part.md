# Run 6: the paddle adapter (a printed part between the OmniPicker's fingers and the paddle)

Twin-only study. Nothing here has been printed, weighed or put on the robot. The numbers are the twin's model
(`roplay/rally/mount.py`): the same boxes, masses and inertia the rally gate, the IK's self-body check and the
twin's arm loads used. Sketches: `mount_sketch_-45_-30_0.05.png` (the chosen mount) and
`mount_sketch_-60_-45_0.05.png` (the runner-up). Their JSON (`mount_*.json`) has the full mass properties.

## 1. What the part does

Today the fingers close on the paddle's own handle. The handle lies along the gripper's approach axis (tool z), and
the blade's face normal is perpendicular to it (tool x). Every face the stroke needs has to come from the wrist,
which is where the run-5 posture's 70-80 deg wrist deviation comes from. The adapter puts a fixed bend between the
grip and the blade. It is three numbers:

| | chosen | runner-up | meaning |
|---|---|---|---|
| tilt | **-45 deg** | -60 deg | about the pads' normal (tool y, the axis the fingers close along). Negative: the handle leans back and the face normal leans out along the approach axis |
| twist | **-30 deg** | -45 deg | about the (tilted) handle: the face turns about the handle |
| bend offset | **50 mm** | 50 mm | the bend sits this far past the TCP along the approach axis, about 30 mm past the fingertips |
| face normal vs approach axis | 52 deg | 52 deg | today: 90 deg |
| face normal (tool frame) | (0.61, -0.50, 0.61) | (0.35, -0.71, 0.61) | today: (1, 0, 0) |
| blade centre (tool frame, mm) | (-85, 0, 135) | (-104, 0, 110) | today: (0, 0, 120) |

## 2. The part (dimensions are the twin's boxes)

1. **Grip block.** A rectangular bar with today's handle cross-section: **30 mm across the fingers (tool y) x 24
   mm (tool x)**, **117.5 mm long** along the approach axis. It runs from 57.5 mm behind the TCP, as deep as
   today's handle sits in the fingers, to 10 mm past the bend.
2. **Neck / socket.** Hollow, **36 x 30 mm outside, 3 mm walls**, 52.5 mm long along the tilted handle direction,
   from the bend to the blade's edge.
   - The paddle's own handle is cut to a stub that fits the socket. The stub is bonded (epoxy) and bolted (one
     M4 through-bolt across the 30 mm side).
   - The socket's axis is printed at the tilt (-45 deg) to the grip block's axis.
   - The twist is set by the socket's flats. The stub's flats key the face's rotation about the handle (-30
     deg), so the twist cannot creep.
3. **Fingertip notches (not in the twin; see section 4).** On the two faces the pads close on (the 117.5 x 24 mm
   faces whose normal is tool y), add a pocket the shape of the OmniPicker fingertip.
   - Depth: 2-3 mm.
   - Position: where the tips land (tool z about -10 to +20 mm). Find it with a chalk test of the real fingers
     (`grip_realism.md`, bench protocol rows 0-8).
   - The block stays 30 mm wide outside the pockets, so the fingers stall where they do on today's handle.
4. **Retainer.** A hook-and-loop strap, or a printed clip, around both fingers and the block. It keeps the
   fingers from being pushed open, and it is off the paddle's swept path.
5. **Tether.** A short cord from the adapter to the wrist, so that a paddle that does come out cannot fly.

Material: PETG (assumed 1.27 g/cm^3 at 60 % effective fill, 4 perimeters). Print the grip block lying on its 30
mm face, so the layers run along the bar and hit bending is carried along the layers, not across them.

### Mass (the twin's estimate, assumed)

| | today | with adapter |
|---|---|---|
| blade head + 2 rubbers | 150 g | 150 g |
| handle (wood, 0.45 g/cm^3) | 32 g | (stub inside the socket) |
| neck / socket | - | 28 g |
| grip block | - | 64 g |
| **total on the gripper** | **182 g** | **243 g** (+61 g) |
| centre of mass (tool frame, mm) | (0, 0, 97) | (-54, 0, 91) |
| I_yy about the TCP (kg m^2) | 0.0025 | 0.0044 |

The mass and inertia are on the twin's gripper body in every mount run, so gravity, the controller's load and
the reported motor torques include them. At twin cap 1.0 the worst joint (joint 3) used 0.78 of its URDF torque.
At twin cap 2.0 every tilted mount took joint 3 to **1.03-1.07** of it (4 saturated ticks in one run). Today's
paddle in the same stance reached 0.98, and run 4 reached 0.67. The robot's 0.3 rad/s profile is far below either
cap, but a faster cap with this part needs joint 3's torque checked.

## 3. Clearance to the hand (twin, verified in the model)

- **Finger gap.** The smallest gap from any part to the twin's finger hulls, other than where the fingers close on
  the grip block, is **16 mm** for -45/-30 and 10 mm for -60/-45 (`screen.md`, "finger gap").
  - A tilt with no bend offset is not buildable: the blade would cut through the fingers (negative gap).
  - That rules out every 0-offset tilt in the screen.
- **Collision checks.** The blade, neck and grip block are collision geoms on the gripper in the IK's model. They
  are inside every check:
  - the rally gate (table and net);
  - the self-body check (torso, head, other arm, and the playing arm's own links 1-6 via `paddle_arm_gap`);
  - the glide legs;
  - `swing.check_plan`;
  - the arm-dynamics reach used for the person rule's margin.

## 4. Failure mode: the paddle turning in the grip

The twin measured the loads on the grip, per tool axis (`grip.md`, from `rally_eval --grip-load`):

- **Swing.** Inertial and gravity torque at the TCP comes from the twin's TCP acceleration and the payload's
  inertia.
- **Ball hits.** These are impulses. The twin's contact model gives the impulse; the **peak torque assumes a 1 ms
  contact** (a half-sine). The 1 ms is assumed, not measured; a longer real contact lowers the peak in proportion.

The fingers' holding torque by friction alone uses the numbers in `docs/research/landscape/grip_realism.md`:

| | squeeze 25 N | 30 N (vendor max) | why |
|---|---|---|---|
| about y (pivot between the pads) | 0.15 N·m | 0.18 N·m | 2 x mu_t x N, mu_t = 3 mm: the pads' torsional friction |
| about x (tipping in the fingers' plane) | ~0.21 N·m | ~0.25 N·m | N x L_pad / 3, L_pad ~ 25 mm |
| about z (twist about the approach) | >= 0.32 N·m | >= 0.38 N·m | 2 mu N x 15 mm, plus the flat faces' wedge |
| along z (pull-out) | 21 N | 26 N | 2 mu N |

Loads, from the twin: every valid cap 1.0 / 2.0 run of each paddle, both stances, split-step runs excluded (`grip.md`). Torques are in N·m; the friction hold about y is 0.15-0.18.

| | today's paddle (rigid model) | runner-up -60/-45 | chosen -45/-30 |
|---|---|---|---|
| swing torque about y, max | 0.28-0.70 | 0.40-0.89 | 0.37-1.02 |
| swing torque about y, p99 | 0.13-0.36 | 0.18-0.42 | 0.16-0.45 |
| hit peak about y, median (1 ms) | 2.1-3.6 | 1.1-2.3 | 2.4-3.4 |
| hit peak about y, max (1 ms) | 3.8-6.8 | 3.5-4.4 | 3.8-6.3 |
| hit peak about z, max (1 ms) | 1.7-2.6 | 3.2-5.3 | 2.3-5.1 |
| slip per hit about y, median / max hit (deg) | 0.14-0.41 / 0.44-1.42 | 0.02-0.10 / 0.23-0.37 | **0.10-0.20 / 0.25-0.70** |
| largest linear inertial force (N) | ~4-5 | ~5.4 | ~5.4 |

What this means:

- **Friction alone holds no paddle, today's included.**
  - Swing torques about the pads' normal reach 2-7x the friction hold (p99 1-3x).
  - Hit peaks reach 10-40x. During a ~1 ms impulse friction does little, so the paddle leaves the hit with a
    small spin about the pad line, and friction then stops it.
  - That gives **0.1-1.4 deg of slip per hit**, accumulating, plus creep on every hard swing.
  - The run-1..5 twin never showed this: its paddle is a site welded to the gripper.
- **Both tilted mounts slip less per hit than today's paddle.**
  - The chosen -45/-30: about 0.1-0.2 / 0.25-0.7 deg (median / largest hit).
  - The runner-up -60/-45: 0.1 / 0.2-0.4 deg.
  - Today's paddle (rigid model): 0.14-0.41 / 0.44-1.42 deg.
  - The adapter's mass raises the inertia about y.
  - The twist moves part of the hit onto the twist axis (z), which is the strongest axis.
- **Pull-out is not the problem:** about 5 N of inertial force against about 21 N of friction.
- **Hence the notches and the retainer.**
  - With the fingertips seated in pockets, turning about y or x has to push a pocket wall against a fingertip.
    That is bearing, not friction.
  - A 4-6 N·m peak over a ~20 mm pocket is about 200-300 N at the wall, for about 1 ms.
  - The open questions are whether the fingers' structure and servo hold that without being pushed open (the
    strap is there for that), and whether the pad rubber tears.
  - **These are not modelled. Bench-test them before any robot use:**
    1. hang a known torque at a lever and watch the width reading (`grip_realism.md`, torsion test);
    2. then strike the blade with a ball launcher, or drop a ball from a fixed height, and mark the paddle
       against the fingers.
- **Adapter strength (hand calculation, assumed numbers).**
  - Load: a hit impulse up to 0.022 N·s over 1 ms is about 22 N at the blade centre, 120 mm from the bend: about
    2.6 N·m at the neck.
  - Stress: the hollow 36 x 30 x 3 mm section has a section modulus of about 3,100 mm^3, so about 0.85 MPa.
  - PETG yields at roughly 50 MPa, and layer adhesion is roughly 20-30 MPa.
  - Margin over 20x even printed across the layers. The bonded / bolted stub joint is the weaker link; the bolt
    is the backup.
- **Grip contact geometry.** The real fingers make a line contact near their V-shaped tips (12-05 cube grips).
  The pockets turn that into a seated contact; they also fix where on the block the fingers sit, which makes
  the TCP-to-blade transform repeatable.

## 5. Verified vs assumed

- **Verified in the twin:**
  - the part's boxes in every check (`tests/test_rally_mount.py`);
  - the added mass on the twin's gripper body;
  - the twin's grip loads and per-hit slip;
  - the finger gap to the twin's finger hulls;
  - 0 faults in every mount run.
- **Assumed:**
  - the masses: blade 150 g, wood 0.45 g/cm^3, PETG at 60 % fill;
  - the 1 ms ball contact;
  - the friction numbers: 25-30 N squeeze, mu 0.425, mu_t 3 mm (from the grip study, not measured on this part);
  - the pockets' and the strap's holding (not modelled);
  - the PETG strength figures;
  - that the real fingertips land where the twin's hulls are.
- **Not done:** printing, weighing, a bench torque test, a strike test, the real TCP-to-blade calibration of a
  mounted paddle.
