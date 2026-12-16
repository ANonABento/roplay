// pp6 (12-16): a print-and-test fit gauge (PETG, ~15 min). Row 1: fingertip slots 21.0-23.5 mm (the caps' boot and
// the clamshell's fingertip slot: pick the narrowest the fingertip drops into with no side play). Row 2: handle
// channels 25.6-26.8 mm (the caps' lip spacing: pick the narrowest the bare handle slides through with a light push).
// Notches on each slot's back wall count its index (1 = the first width). Same geometry as
// scripts/cad/pp_grip_cad.py fit_gauge. mm.
fingers  = [21.0, 21.5, 22.0, 22.5, 23.0, 23.5];
channels = [25.6, 26.0, 26.4, 26.8];
wall = 3.0; depth = 10.0; h = 8.0;

function xoff(v, i) = i == 0 ? 0 : xoff(v, i - 1) + v[i - 1] + wall;

module row(v, y0) {
  for (i = [0 : len(v) - 1]) translate([xoff(v, i), y0, 0]) difference() {
    cube([v[i] + 2 * wall, depth + 3, h]);
    translate([wall, 3, 2]) cube([v[i], depth + 1, h]);
    for (k = [0 : i]) translate([wall + 1 + 2 * k, -0.01, h - 2]) cube([1, 1.01, 3]);
  }
}
row(fingers, 0);
row(channels, depth + 5);
translate([0, depth + 2.9, 0]) cube([xoff(channels, len(channels)) + wall, 2.2, 2]);
