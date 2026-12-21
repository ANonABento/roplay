# Ping pong grip parts: print note (pp6, 12-16)

These parts are not printed yet. Each `.scad` is parametric; the `.stl` files are written by
`scripts/cad/pp_grip_cad.py` (same geometry and parameter names). To re-render after changing a measurement:
`PYTHONPATH=. python scripts/cad/pp_grip_cad.py --finger-w 22.5 --channel-w 26.0`.

**12-21: the two fingertips are different sizes** (vendor model, `gripper_r_{inner,outer}_link4` at a 25 mm opening):
one pad is **22.1 mm** wide, the other **59.1 mm**; pads 26-29 mm long, faces 1.1-1.4 deg off parallel. The fingertip
caps assumed two equal 22 mm fingertips and are withdrawn. Both end stops follow their fingertip's end contour from the model (`TIP_DROP_*`), 0.2 mm off at the sides. No printed pins any more: cut **four 5 mm pieces of 1.75 mm filament** and push them into the hole pairs to key the halves. The sleeve is now two different halves. (The `.scad` files
are the old single-width version; the STLs come from `scripts/cad/pp_grip_cad.py`.)

| part | what it is for | material | infill / walls | orientation | time (est.) |
|---|---|---|---|---|---|
| `clamshell_narrow.stl` (1) | the half the **narrow finger** presses: a 26.4 mm slot (the tip is 26.1 mm wide behind its 21 mm raised pad) with a closed end; the walls stop 40 mm down so they clear the finger's lower link | PETG | 100 % (or 6 walls) | the bore face down (split plane on the bed, slot walls up), supports off | ~45 min |
| `clamshell_wide.stl` (1) | the half the **wide (60 mm) finger** presses: a flat face; the end stop spans the whole fingertip and curves down with its end (60 mm wide wings, grounded on the bed) | PETG | 100 % (or 6 walls) | same | ~40 min |
| `fit_gauge.stl` (optional) | row 2 (25.6-26.8 mm) checks both the narrow fingertip's body and the handle; row 1 is now unused | PETG | 20 %, 3 walls | flat | ~15 min |

**Why PETG, not TPU 95A, for all three.** The 12-15 TPU sleeve crept under the constant squeeze. After about an hour
the fingers had closed to their -0.07 target, and at the target the squeeze drops to effort ~7 of ~22. Rigid PETG
doesn't creep that way, and the lips and slot walls need to be stiff: a TPU wall bends ~0.6 mm under the load, a PETG
wall ~0.01 mm. If the caps' faces turn out too slippery on the lacquer, put a strip of 1 mm rubber or TPU on each face.
Keep it thin, so it can't creep far.

## Measure with calipers first (5 min)

1. **Fingertip width.** Measure across the fingertip at its pad, where the handle touches (the twin assumes 22.0 mm).
   Then drop each fingertip into the fit gauge's row 1. Pick the narrowest slot it enters with no side play. That
   width is `finger_w`.
2. **Fingertip thickness** at the pad, from the pad face to the back (`finger_t`, assumed 10.0 mm). Also measure how
   far the flat pad runs back from the tip (`boot_depth` 22 mm must not reach the tip segment's hinge; shorten it if
   it does).
3. **Handle width and thickness** at 30-60 mm from the blade's edge (measured 12-08 as 26 x 25 mm; wood handles
   taper). Slide the bare handle through row 2. Pick the narrowest channel it passes with a light push. That width
   is `channel_w`.
4. **The existing TPU sleeve's bore** (it should be 24.4 x 23.4 mm). Squeeze marks or a smaller bore than printed
   confirm the creep.
5. **The V.** Close the bare fingers on a 25 mm block and look for daylight at the pad's back end. Then
   `v_deg = atan(gap per side / pad length)`, assumed 5 deg. The face wedge matches it.

## Fit

- **Caps:**
  - Push one onto each fingertip, lips toward the other finger.
  - Pull a 3-4 mm cable tie round the groove and the finger, then trim it.
  - Close the empty gripper slowly. The lips must not touch each other (11 mm apart at a 25 mm handle; with nothing
    in the hand they meet first, which is harmless at low force).
  - Open, slide the paddle in until its butt meets the palm, then close.
- **Clamshell:**
  - The narrow half goes on the narrow finger's side. Put the two halves round the handle with the butt cap on the butt, and slip two rubber bands into the grooves.
  - Push the paddle into the hand until the fingertips meet the slots' closed ends, then close.
  - To take it off, roll the bands off and the halves come apart.
