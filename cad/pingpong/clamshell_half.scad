// pp6 (12-16) Route B: half of a quick-release clamshell sleeve for grip B (print 2: the second half is the same part
// turned 180 deg about the handle; a pin and a hole key them). The gripper's squeeze clamps the halves on the handle
// (the split is across the pinch axis, with a 1 mm gap so the squeeze goes into the handle); a rubber band in each
// groove holds them while handling. Deep fingertip slots with a closed end: the stop at handle L = 30 mm from the
// blade (the 12-15 sleeve's pocket end -> the blade stays 11.6 cm past the TCP); the butt cap locates the sleeve on
// the handle. PETG (no creep under the squeeze; the 12-15 TPU sleeve crept until the fingers reached their target).
// Same geometry as scripts/cad/pp_grip_cad.py clamshell_half (which wrote clamshell_half.stl). mm.
// Frame: z = along the handle from the sleeve's blade end (handle L = sl_start) to the butt; y = the pinch axis
// (the half sits at y > 0); x = the handle's 26 mm width.

// --- measure first (PRINT.md) ---
handle_w  = 26.0;   // handle width (in the blade's plane), calipers at the grip
handle_t  = 25.0;   // handle thickness (across the pads)
handle_l  = 97.5;   // blade edge to the butt
finger_w  = 22.0;   // fingertip width (fit gauge row 1)
v_deg     = 5.0;    // the fingers' V half-angle (run 8 estimate)
// --- design ---
sl_start  = 20.0;   // the sleeve starts this far from the blade's edge (as the 12-15 sleeve)
tip_l     = 32.0;   // the fingertip line, from the blade's edge
sl_bore_c = 0.15;   // bore clearance per side on the width
sl_gap    = 1.0;    // gap between the halves (the squeeze clamps through it)
sl_wall   = 3.0;    // side walls (they bear on the handle's edges)
sl_face_t0= 2.0;    // gripped face at the fingertip line
sl_pad_l  = 25.0;   // pad length: the wedge grows over it
slot_c    = 0.15;   // fingertip slot clearance per side
slot_wall = 2.5;
slot_h    = 6.0;
butt_t    = 1.5;    // butt cap (trim it if the blade check reads < 11.4 cm: the butt then meets the palm first)
band_w    = 4.0;
band_d    = 1.2;
pin_d     = 2.0;
pin_hole_d= 2.4;
pin_l     = 2.5;

tv = tan(v_deg);
Ls = handle_l - sl_start;
zt = tip_l - sl_start;
zp = zt + sl_pad_l;
hh = handle_t / 2;
bx = handle_w / 2 + sl_bore_c;
xo = bx + sl_wall;
t0 = sl_face_t0;
tp = sl_face_t0 + sl_pad_l * tv;
g  = sl_gap / 2;
sx0 = finger_w / 2 + slot_c;
sx1 = sx0 + slot_wall;
ze = zt - 2;

module slab(x0, x1, z, y0, y1) { translate([x0, y0, z]) cube([x1 - x0, y1 - y0, 0.001]); }
// a solid over x0..x1 whose y range is linear between the listed z stations: [[z, y0, y1], ...]
module prism(x0, x1, st) { for (i = [0 : len(st) - 2]) hull() { slab(x0, x1, st[i][0], st[i][1], st[i][2]); slab(x0, x1, st[i + 1][0], st[i + 1][1], st[i + 1][2]); } }
module slot_wall(x0, x1) {
  prism(x0, x1, [[ze - slot_wall, hh + t0 - 0.01, hh + t0 + slot_h], [zt, hh + t0 - 0.01, hh + t0 + slot_h],
                 [zp, hh + tp - 0.01, hh + tp + slot_h], [Ls, hh + tp - 0.01, hh + tp + slot_h]]);
}

difference() {
  union() {
    difference() {
      prism(-xo, xo, [[0, g, hh + t0], [zt, g, hh + t0], [zp, g, hh + tp], [Ls + butt_t, g, hh + tp]]);
      translate([-bx, g - 1, -1]) cube([2 * bx, hh - g + 1, Ls + 1]);               // the bore
    }
    slot_wall(sx0, sx1);
    slot_wall(-sx1, -sx0);
    translate([-sx1, hh + t0 - 0.01, ze - slot_wall]) cube([2 * sx1, slot_h + 0.01, slot_wall]);  // the stop
    for (zc = [zt + 6, Ls - 12]) translate([bx + sl_wall / 2, g + 0.01, zc]) rotate([90, 0, 0]) cylinder(h = pin_l + 0.01, d = pin_d, $fn = 24);
  }
  for (za = [2, Ls - 2 - band_w]) {                                                 // rubber-band grooves
    yt = hh + (za < zt ? t0 : tp);
    difference() {
      translate([-xo - 1, g, za]) cube([2 * xo + 2, yt + slot_h + 1 - g, band_w]);
      translate([-xo + band_d, g - 1, za - 1]) cube([2 * (xo - band_d), yt - band_d - g + 1, band_w + 2]);
    }
  }
  for (zc = [zt + 6, Ls - 12]) translate([-bx - sl_wall / 2, g - 0.01, zc]) rotate([-90, 0, 0]) cylinder(h = pin_l + 0.5, d = pin_hole_d, $fn = 24);
}
