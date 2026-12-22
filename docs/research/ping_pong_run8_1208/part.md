# Run 8: the grip-B sleeve, a V-matched TPU sleeve with fingertip pockets (printable spec)

Twin-only study. Nothing below has been printed, weighed or tried on the robot. It replaces run 7's clamp-on sleeve
(`docs/research/ping_pong_run7_1208/part.md`), which held the handle at -45 / -30 for today's grip. Grip B holds the
handle straight, so this sleeve needs no bore angle.

- **What the twin modelled:** `paddle_grip="sleeve"` at mount 0 / 90 / 0. That means TPU faces in full pad
  contact, a fingertip pocket about the pads' normal (0.5 deg clearance) and the measured handle. Results:
  `docs/reports/PINGPONG_REPORT_RUN8.md` section 2.
- **What the twin did not model:** the wedge (V-match) itself. Its effect on contact is what "full pad contact"
  stands for in the model.

## 1. What it is and why

- **The problem it solves.** Grip B is pads on the handle's flat faces, handle straight out of the fingers.
  - Its only friction-held axis is the blade's in-plane spin, about the pads' normal.
  - With the real V-tips, each finger touches along one short line, so that axis holds ~0.11 N*m (assumed).
  - The paddle's weight alone is 0.15-0.18 N*m when the handle is level and the face vertical.
  - The twin's swings need 0.18-0.36 N*m (p99), up to 0.56.
  - The face's flap axis also has a free play inside the V: +-5 deg, estimated.
- **What the sleeve gives the fingers** (TPU 95A, one part):
  1. **Two outer faces tapered to the fingers' V** (wedge, 5 deg a side). Each pad then bears over its full length
     instead of at its tip line. This takes out the flap play and spreads the squeeze.
  2. **A fingertip pocket on each face**: a channel the finger's width with a closed end just past the fingertip.
     Turning the blade in its plane, or pulling the paddle out along the fingers, then pushes a wall into a finger
     (bearing, not friction).
  3. **A TPU bore that grips the handle by interference** (no screws), sized by the user's fit rings (section 3).

## 2. Geometry

Axes: L along the handle (0 at the blade's edge, + toward the handle's end), W across the pads (the handle's 25 mm
thickness: the blade's face normal), T the third axis (the handle's 26 mm width, in the blade's plane).

| item | dimension | notes |
|---|---|---|
| length | **50 mm**, from L = 20 to L = 70 mm | the fingertips sit at L ~32 mm with the handle pushed in fully (its end against the palm, 57.5 mm behind the TCP). The pads run ~25 mm back from there |
| bore | **24.4 x 23.4 mm** (T x W), the user's middle fit ring; see section 3 | rectangular, 0.8 mm corner radius. The 24.4 side lies along T (the handle's 26 mm width) |
| T faces (not gripped) | 2.0 mm wall | outside T = 28.4 mm |
| W faces (gripped) | **wedge**: 2.0 mm thick at L = 32 (the fingertip line), growing 5 deg a side toward the palm: 4.2 mm at L = 57 (the pads' back end), 5.4 mm at L = 70. From L = 20 to 32, a constant 2.0 mm | outside W: 27.4 mm at the tips, 31.8 mm at the pads' back end |
| fingertip pocket (each W face) | channel **22.2 mm wide** (the twin's finger is ~22 mm wide at the tip: measure), walls 2.5 mm tall x 2.5 mm thick, running along L from L = 30 to the sleeve's palm end, open toward the palm | the closed end at L = 30 sits 2 mm past the fingertip line. It and the wedge locate the sleeve both ways along the fingers |
| mass | ~20 g of TPU 95A (1.21 g/cm^3, 100 % infill) | the twin's sleeve box at grip B is 16.6 g; the pocket walls add ~3 g |

The V angle (5 deg a side) is an estimate (`vtip.md`, plausible 3-8 deg).
- **Print a 25 mm coupon at 3, 5 and 7 deg first.**
- Keep the angle whose faces show a full-length contact mark (chalk on the faces, close at the robot's grip
  command).
- If none does, the V is outside 3-7 deg; measure it with a feeler gauge at the pad's back end.

## 3. Material and the bore size (the user's fit rings)

- **TPU, not PLA.** The part has three jobs:
  - grip the handle by interference;
  - give the pads a high-friction face;
  - give the pocket walls a bearing face.
- **PLA fails the first two:**
  - A PLA bore can't take interference on a wooden handle. It cracks, or it needs run 7's split and screws.
  - PLA on the pads' rubber is about half TPU's friction (~0.4 against ~0.85, both assumed).
- **The TPU pocket wall is stiff enough.** A 2.5 x 2.5 mm TPU 95A wall, 22 mm long, carrying 30 N (0.3 N*m at
  a 10 mm lever) bends ~0.2 mm (E ~26 MPa, cantilever estimate). That is well inside the twin's 0.5 deg pocket
  clearance at the fingertip.
- **Print:** TPU 95A, 100 % infill (or 5+ walls), slow (20-25 mm/s). Print it standing on its palm end, so the
  wedge faces are vertical walls and come out flat.
- **Bore size, from the user's rings:**
  - The 25.6 x 24.6 sleeve (0.4 mm under the measured 26 x 25) is loose. So the handle is effectively smaller
    than 26 x 25 where the sleeve sits: its edges are rounded, and wood handles taper. TPU bores also print a
    little large.
  - Pick the **tightest ring that slides on with a firm push and does not turn when twisted hard by hand**:
    - **expected: 24.4 x 23.4 mm**;
    - 25.0 x 24.0 if 24.4 won't seat fully;
    - 23.8 x 22.8 only if 24.4 still turns.
  - Then print the sleeve's bore at that ring's size. The ring and the sleeve use the same wall and print
    settings, so the fit carries over.
  - A twist test on the ring (hand torque, no tool) is enough. The pocket, not the bore, carries the grip's
    load: the bore only has to keep the sleeve on the handle.

## 4. Fit and checks (before any swing)

1. Slide the sleeve on with its pocket ends toward the blade, at L = 20-70 mm. The handle's end should still
   reach the palm.
2. Close the gripper at its usual command. Note the stall angle and effort.
   - The sleeve is 27.4 mm across at the tips against the bare handle's 25 mm. Expect a stall ~0.015 rad wider
     than -0.120.
3. Chalk test: the pads' marks should run the full pad length (the V matched), and the fingertips should sit at
   the pocket's closed end.
4. Hand twist on the blade, in its plane, to ~0.3 N*m (e.g. 3 N at the blade's tip): the paddle must not turn.
   Then flap it face to face: it should not rattle.
5. Then the shadow swings (`shadow_swings.md`).
