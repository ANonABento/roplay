# Ping pong grip parts: print note (pp6, 12-16)

These parts are not printed yet. Each `.scad` is parametric; the `.stl` files are written by
`scripts/cad/pp_grip_cad.py` (same geometry and parameter names). To re-render after changing a measurement:
`PYTHONPATH=. python scripts/cad/pp_grip_cad.py --finger-w 22.5 --channel-w 26.0`.

| part | what it is for | material | infill / walls | orientation | time (est.) |
|---|---|---|---|---|---|
| `fit_gauge.stl` (1) | **Print first.** Picks the fingertip width and the handle channel | PETG | 20 %, 3 walls | flat, as modelled | ~15 min |
| `fingertip_cap.stl` (2, identical) | **Route A+ (recommended):** caps stay on the fingers; the paddle goes in bare | PETG | 100 % (or 6 walls) | on its side (an x face down): the lips then print as vertical walls, with layers along their bending | ~25 min each |
| `clamshell_half.stl` (2, identical) | Route B (backup): a quick-release sleeve on the paddle | PETG | 100 % (or 6 walls) | the bore face down (the split plane on the bed, slot walls up), supports off | ~45 min each |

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
  - Put the two halves round the handle with the butt cap on the butt, and slip two rubber bands into the grooves.
  - Push the paddle into the hand until the fingertips meet the slots' closed ends, then close.
  - To take it off, roll the bands off and the halves come apart.
