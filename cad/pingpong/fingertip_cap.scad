// pp6 (12-16) Route A+: a fingertip cap that stays on each OmniPicker finger (print 2). The bare paddle handle
// (grip B: the fingers on its flat faces) slides in and out along the fingers between two lips; turning it about the
// pinch axis presses a handle edge into a lip (bearing, not friction). Same geometry as
// scripts/cad/pp_grip_cad.py fingertip_cap (which wrote fingertip_cap.stl). mm.
// Frame: x = across the finger (the handle's 26 mm width), y = toward the finger (y < 0: the handle side),
// z = along the finger from the tip end (z = 0) toward the palm.

// --- measure first (PRINT.md) ---
finger_w   = 22.0;  // fingertip width (fit gauge row 1)
finger_t   = 10.0;  // fingertip thickness at the pad (calipers)
channel_w  = 26.4;  // lip spacing: the handle's width + 0.4 (fit gauge row 2)
v_deg      = 5.0;   // the fingers' V half-angle (run 8 estimate, 3-8): the face is wedged to sit flat on the handle
// --- design ---
lip_t      = 2.5;   // lip thickness
lip_h      = 7.0;   // lip height past the face (two caps' lips leave 25 - 2 x 7 = 11 mm between them)
cap_l      = 26.0;  // along the finger
face_t0    = 1.6;   // face thickness at the tip end (grows by tan(v) toward the palm)
boot_wall  = 1.6;
boot_depth = 22.0;  // how far the fingertip goes in
tie_w      = 4.0;   // cable-tie groove
tie_d      = 1.0;

tv = tan(v_deg);
function t(z) = face_t0 + z * tv;
wo = channel_w / 2 + lip_t;

module slab_y(x0, x1, z, y0, y1) { translate([x0, y0, z]) cube([x1 - x0, y1 - y0, 0.001]); }
module wedge(x0, x1, ya0, ya1, yb0, yb1) { hull() { slab_y(x0, x1, 0, ya0, ya1); slab_y(x0, x1, cap_l, yb0, yb1); } }

bw = finger_w / 2 + boot_wall;
by = finger_t + boot_wall;
z0 = cap_l - boot_depth - boot_wall;
zt = cap_l - 3 - tie_w;

difference() {
  union() {
    wedge(-wo, wo, -t(0), 0, -t(cap_l), 0);                                         // the face
    wedge(channel_w / 2, wo, -t(0) - lip_h, 0, -t(cap_l) - lip_h, 0);               // lip +x
    wedge(-wo, -channel_w / 2, -t(0) - lip_h, 0, -t(cap_l) - lip_h, 0);             // lip -x
    difference() {                                                                  // the boot
      translate([-bw, 0, z0]) cube([2 * bw, by, cap_l - z0]);
      translate([-finger_w / 2, -0.01, z0 + boot_wall]) cube([finger_w, finger_t + 0.01, cap_l]);
    }
  }
  difference() {                                                                    // cable-tie groove
    translate([-bw - 1, 0.01, zt]) cube([2 * bw + 2, by + 1, tie_w]);
    translate([-bw + tie_d, -1, zt - 1]) cube([2 * (bw - tie_d), by - tie_d + 1, tie_w + 2]);
  }
}
