# Run 8 V sleeve (grip B): print notes

Spec: `../part.md`. Generator: `scripts/pingpong_v_sleeve_stl.py` (numpy + trimesh as for the fit rings, plus
manifold3d for the booleans; `uv pip install --python .venv/bin/python manifold3d`). Nothing here has been printed yet.

## Files

| file | what |
|---|---|
| `sleeve_v_24.4x23.4.stl` | **recommended**: bore of the user's middle fit ring |
| `sleeve_v_25.0x24.0.stl` | if the 24.4 ring would not seat fully |
| `sleeve_v_23.8x22.8.stl` | only if the 24.4 ring still turns |
| `coupon_v_{3,5,7}deg_24.4x23.4_L25.stl` | wedge coupons for the chalk test (part.md section 2): print these first |
| `sleeve_v_24.4x23.4_preview.png` | two-view render of the recommended sleeve |

Bore names are T x W: the first number lies along the handle's 26 mm width (blade plane), the second along its 25 mm
thickness (the axis the pads squeeze). Bore corner radius 0.8 mm (part.md). Note: the fit rings had a 4 mm bore
corner radius, so the sleeve's corners are tighter than the ring's.

## Key dimensions (5 deg sleeve, 24.4 x 23.4 bore)

- 50 mm long, L = 20-70 mm from the blade's edge.
- T faces (not gripped): 2.0 mm wall, outside T = 28.4 mm.
- W faces (gripped): 2.0 mm wall from L = 20 to 32, then a 5 deg-a-side wedge: outside W 27.4 mm at L = 32,
  31.77 mm at L = 57, 34.05 mm at the palm end (wall 5.32 mm; part.md rounds to 5.4).
- Fingertip pocket on each W face: channel 22.2 mm wide, side walls 2.5 mm tall x 2.5 mm thick following the
  wedge from L = 30 to the palm end (open there); closed end wall L = 27.5-30 across the channel.
- ~15.3 cm^3, ~18.5 g in TPU 95A.
- Coupons: the pads' span only, L = 32-57 (25 mm), no pocket walls, 24.4 x 23.4 bore. Outside W at the thick end:
  3 deg 30.02, 5 deg 31.77, 7 deg 33.54 mm. Calipers tell them apart.

## Orientation

The STLs are already oriented for printing: **stand it on its palm end (the thick end, z = 0 in the file)**. The
wedge faces then print as walls leaning slightly inward and come out flat, with no supports. The pocket channel's
closed end (L = 30) is a 22 mm bridge, 2.5 mm deep, near the top: leave bridging on; no supports needed. Coupons
the same way, thick end down.

## Which end goes toward the blade

The **thin end with the pocket's closed end** (the top of the print, L = 20) goes toward the blade. The open pocket
ends and the thick wedge end face the palm. The fingertips sit against the closed ends.

## Slicer (TPU 95A)

- 100 % infill (or 5+ walls); 0.2 mm layers; 0.4 mm nozzle.
- Slow: 20-25 mm/s for everything, first layer ~15 mm/s; travel modest.
- Retraction: short or off (direct drive ~0.5-1 mm at 20-25 mm/s; Bowden: off). Enable "avoid crossing
  perimeters"/combing to cut stringing instead of retracting harder.
- Nozzle 220-235 C, bed 40-60 C, part fan 30-50 %. Dry the filament first if it has been out.
- Print the fit ring's settings unchanged: the bore size choice depends on ring and sleeve sharing walls and settings.
