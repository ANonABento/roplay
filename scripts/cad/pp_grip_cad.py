"""pp6 (12-16): the ping pong grip parts as STL, the same geometry and parameter names as the OpenSCAD files in
cad/pingpong/ (no OpenSCAD on the Mac or the desktop: this mirrors them with manifold3d; open the .scad files to edit
and re-render in OpenSCAD).

    PYTHONPATH=. python scripts/cad/pp_grip_cad.py [--out cad/pingpong] [--finger-w 22.0] [--channel-w 26.4] ...

Parts (mm; print notes: cad/pingpong/PRINT.md):
    fingertip_cap      Route A+: a cap that stays on each OmniPicker fingertip. A flat face (wedged for the fingers' V)
                       with two lips along the handle's edges: the bare handle slides in and out along the fingers,
                       but turning it about the pinch axis presses an edge into a lip (bearing, not friction).
    clamshell_half     Route B: half of a quick-release sleeve (print two; the second is the same part turned 180 deg
                       about the handle). The gripper's squeeze clamps the halves; a rubber band in each groove holds
                       them while handling. Deep fingertip slots with a closed end (the stop: handle L = 30 mm, the
                       12-15 sleeve's pocket end, so the blade stays 11.6 cm past the TCP); a butt cap locates it on
                       the handle. PETG, not TPU (no creep under the squeeze).
    fit_gauge          two rows of slots: the fingertip's width (21.0-23.5) and the handle channel (25.6-26.8).

12-21: the two OmniPicker fingertips are NOT the same (vendor model, data/twin/g2/g2.xml, gripper_r_{inner,outer}_link4
posed at a 25 mm opening): the inner pad is 22.1 mm wide, the outer 59.1 mm (tip 26.1 vs 60.4 mm), pads 26-29 mm long,
faces 1.1-1.4 deg off parallel. So the sleeve is now two different halves: clamshell_narrow (the 22 mm finger's slot,
finger_w) and clamshell_wide (a flat face with only the closed-end stop: the 59 mm finger overhangs the 32 mm sleeve).
The fingertip cap assumed two equal 22 x 10 mm fingertips and is no longer written (fingertip_cap() kept for reference).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import manifold3d as m3
import numpy as np
import trimesh

P = dict(
    # the fingertip and the handle (measure first: PRINT.md)
    finger_w=22.0, finger_t=10.0, handle_w=26.0, handle_t=25.0,
    v_deg=1.25,  # the fingers' V half-angle: vendor model 1.1-1.4 deg at a 25 mm opening (12-21; run 8 guessed 3-8)
    # fingertip cap
    channel_w=26.4, lip_t=2.5, lip_h=7.0, cap_l=26.0, face_t0=1.6, boot_wall=1.6, boot_depth=22.0,
    tie_w=4.0, tie_d=1.0,
    # clamshell sleeve
    sl_start=20.0, sl_bore_c=0.15, sl_gap=1.0, sl_wall=3.0, sl_face_t0=2.0, sl_pad_l=25.0, tip_l=32.0,
    slot_c=0.15, slot_wall=2.5, slot_h=6.0, butt_t=1.5, band_w=4.0, band_d=1.2, pin_d=2.0, pin_hole_d=2.4, pin_l=2.5, dowel_d=2.0,
    handle_l=97.5,
    # 12-21, vendor model: the narrow fingertip's raised pad is 21 mm wide but only ~1.5 mm proud; behind it the tip is
    # 26.1 mm wide, so the slot fits that body. The slot walls run 40 mm from the closed end: further down they would
    # hit the finger's lower link (inner_link2, 3 mm off the sleeve face at 50-55 mm from the tip).
    narrow_slot_w=26.1, slot_len=40.0,
)


# 12-21: each fingertip's end contour across its width (vendor model, gripper_r_{inner,outer}_link4 at the sleeve's
# opening, within slot_h of the pad face): (x mm, how far the tip end drops toward the palm from its peak, mm). The
# closed-end stops follow it (user 12-21: "curve down so it snugs to the gripper"). Averaged left/right.
TIP_DROP_WIDE = [(0, 0.0), (2, 0.13), (4, 0.78), (6, 1.63), (8, 2.37), (10, 3.11), (12, 4.13), (14, 4.9), (16, 5.71),
                 (18, 6.41), (20, 7.16), (22, 8.1), (24, 9.2), (26, 10.7), (28, 12.7), (30, 15.97)]
TIP_DROP_NARROW = [(0, 0.0), (2, 0.12), (4, 0.74), (6, 1.55), (8, 2.55), (10, 4.48)]  # the 21 mm raised pad; past
#                                                                                       it the tip is 44 mm lower


def box(x0, x1, y0, y1, z0, z1):
    return m3.Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def hull(pts):
    return m3.Manifold.hull_points([list(map(float, p)) for p in pts])


def prism_y(x0, x1, z_y):
    """Solid over x in [x0, x1] whose (y0, y1) range varies piecewise-linearly with z: z_y = [(z, y0, y1), ...]."""
    parts = []
    for (za, a0, a1), (zb, b0, b1) in zip(z_y[:-1], z_y[1:]):
        parts.append(hull([(x, y, z) for x in (x0, x1) for z, y in ((za, a0), (za, a1), (zb, b0), (zb, b1))]))
    out = parts[0]
    for p in parts[1:]:
        out = out + p
    return out


def curved_stop(prof, x_out, y0, y1, ze, wall, clear=0.2):
    """A closed-end stop whose underside (palm side, +z) follows the fingertip's end: prof = [(x >= 0, drop)], mirrored;
    flat at the last drop out to x_out. The peak touches at z = ze; the sides sit `clear` off the contour."""
    pr = sorted(prof)
    if x_out > pr[-1][0]:
        pr = pr + [(x_out, pr[-1][1])]
    pr = [(x, d) for x, d in pr if x <= x_out + 1e-9]
    full = [(-x, d) for x, d in reversed(pr) if x > 0] + pr
    parts = []
    for (xa, da), (xb, db) in zip(full[:-1], full[1:]):
        pts = []
        for x, dd in ((xa, da), (xb, db)):
            zu = ze + max(0.0, dd - clear)
            pts += [(x, y, z) for y in (y0, y1) for z in (zu - wall, zu)]
        parts.append(hull(pts))
    out = parts[0]
    for q in parts[1:]:
        out = out + q
    return out


def fingertip_cap(p):
    tv = math.tan(math.radians(p["v_deg"]))
    L = p["cap_l"]
    t = lambda z: p["face_t0"] + z * tv  # noqa: E731  face thickness: the V opens toward the palm
    wo = p["channel_w"] / 2 + p["lip_t"]
    face = prism_y(-wo, wo, [(0, -t(0), 0), (L, -t(L), 0)])
    lips = [prism_y(s0, s1, [(0, -t(0) - p["lip_h"], 0), (L, -t(L) - p["lip_h"], 0)])
            for s0, s1 in ((p["channel_w"] / 2, wo), (-wo, -p["channel_w"] / 2))]
    bw = p["finger_w"] / 2 + p["boot_wall"]
    by = p["finger_t"] + p["boot_wall"]
    z0 = L - p["boot_depth"] - p["boot_wall"]  # the boot's closed end: the fingertip sits boot_depth deep
    boot = box(-bw, bw, 0, by, z0, L) - box(-p["finger_w"] / 2, p["finger_w"] / 2, -0.01, p["finger_t"], z0 + p["boot_wall"], L + 1)
    zt = L - 3 - p["tie_w"]  # a cable-tie groove round the boot, 3 mm from its open end
    ring = box(-bw - 1, bw + 1, 0.01, by + 1, zt, zt + p["tie_w"]) - box(-bw + p["tie_d"], bw - p["tie_d"], -1, by - p["tie_d"], zt - 1, zt + p["tie_w"] + 1)
    return face + lips[0] + lips[1] + boot - ring


def clamshell_half(p, wide=False):
    """wide=False: the half for the narrow (22 mm) fingertip, a slot with side walls and a closed end.
    wide=True: the half for the wide (59 mm) fingertip: no side walls (the finger is wider than the sleeve), only the
    closed-end stop across the face, so both fingertips stop at the same handle line."""
    tv = math.tan(math.radians(p["v_deg"]))
    Ls = p["handle_l"] - p["sl_start"]  # from the sleeve's blade end to the handle's butt
    zt = p["tip_l"] - p["sl_start"]  # the fingertip line
    zp = zt + p["sl_pad_l"]  # the pads' back end: the wedge stops growing there
    hh, bx = p["handle_t"] / 2, p["handle_w"] / 2 + p["sl_bore_c"]
    xo = bx + p["sl_wall"]
    t0, tp = p["sl_face_t0"], p["sl_face_t0"] + p["sl_pad_l"] * tv
    g = p["sl_gap"] / 2
    prof = [(0, g, hh + t0), (zt, g, hh + t0), (zp, g, hh + tp), (Ls + p["butt_t"], g, hh + tp)]
    body = prism_y(-xo, xo, prof)
    body = body - box(-bx, bx, g - 1, hh, -1, Ls)  # the bore (the handle's half); the butt cap stays closed
    sx0 = p["narrow_slot_w"] / 2 + p["slot_c"]
    sx1 = sx0 + p["slot_wall"]
    ze = zt - 2  # the slot's closed end (handle L = 30 mm: the 12-15 sleeve's pocket end)
    wall = lambda x0, x1, za: prism_y(x0, x1, [(za, hh + t0 - 0.01, hh + t0 + p["slot_h"]), (zt, hh + t0 - 0.01, hh + t0 + p["slot_h"]),  # noqa: E731
                                               (zp, hh + tp - 0.01, hh + tp + p["slot_h"]), (Ls, hh + tp - 0.01, hh + tp + p["slot_h"])])
    if wide:  # the stop curves down with the wide fingertip's end, within the sleeve's width (user 12-21: no wings)
        body = body + curved_stop(TIP_DROP_WIDE, xo, hh + 0.01, hh + t0 + p["slot_h"], ze, p["slot_wall"] + 0.5)
    else:
        keep = box(-xo - 1, xo + 1, -1, hh + tp + p["slot_h"] + 1, ze - p["slot_wall"] - 1, ze + p["slot_len"])
        body = body + ((wall(sx0, sx1, ze - p["slot_wall"]) + wall(-sx1, -sx0, ze - p["slot_wall"])) ^ keep)
        body = body + curved_stop(TIP_DROP_NARROW, sx1, hh + 0.01, hh + t0 + p["slot_h"], ze, p["slot_wall"])
    for za in (2.0, Ls - 2.0 - p["band_w"]):  # rubber-band grooves round both halves
        yt = hh + (t0 if za < zt else tp)
        body = body - (box(-xo - 1, xo + 1, g, yt + p["slot_h"] + 1, za, za + p["band_w"])
                       - box(-xo + p["band_d"], xo - p["band_d"], g - 1, yt - p["band_d"], za - 1, za + p["band_w"] + 1))
    xp = bx + p["sl_wall"] / 2
    # 12-21: holes at both sides of both halves (no printed pins: they stuck out of the face that goes on the bed);
    # a 5 mm piece of 1.75 mm filament in each hole pair keys the halves. 2.0 mm prints ~1.8-1.9: a push fit.
    for zc in (zt + 6.0, Ls - 12.0):
        for x in (xp, -xp):
            body = body - m3.Manifold.cylinder(p["pin_l"] + 0.5, p["dowel_d"] / 2, p["dowel_d"] / 2, 24).rotate([-90, 0, 0]).translate([x, g - 0.01, zc])
    return body


def fit_gauge(p):
    fingers = [21.0, 21.5, 22.0, 22.5, 23.0, 23.5]
    channels = [25.6, 26.0, 26.4, 26.8]
    wall, depth, h = 3.0, 10.0, 8.0
    parts = []
    x = 0.0
    for i, w in enumerate(fingers):  # row 1: the fingertip's width (y 0..depth+3)
        blk = box(x, x + w + 2 * wall, 0, depth + 3, 0, h) - box(x + wall, x + wall + w, 3, depth + 4, 2, h + 1)
        for k in range(i + 1):  # i+1 notches on the back = the slot's index (PRINT.md lists the widths)
            blk = blk - box(x + wall + 1 + 2.0 * k, x + wall + 2 + 2.0 * k, -0.01, 1.0, h - 2, h + 1)
        parts.append(blk)
        x += w + wall
    x = 0.0
    y0 = depth + 3 + 2
    for i, w in enumerate(channels):  # row 2: the handle channel (the caps' lip spacing)
        blk = box(x, x + w + 2 * wall, y0, y0 + depth + 3, 0, h) - box(x + wall, x + wall + w, y0 + 3, y0 + depth + 4, 2, h + 1)
        for k in range(i + 1):
            blk = blk - box(x + wall + 1 + 2.0 * k, x + wall + 2 + 2.0 * k, y0 - 0.01, y0 + 1.0, h - 2, h + 1)
        parts.append(blk)
        x += w + wall
    parts.append(box(0, x + wall, depth + 2.9, y0 + 0.1, 0, 2))  # the bridge between the rows
    out = parts[0]
    for q in parts[1:]:
        out = out + q
    return out


def write_stl(man, path):
    mesh = man.to_mesh()
    tm = trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=True)
    assert tm.is_watertight, path
    tm.export(path)
    return tm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="cad/pingpong")
    for k, v in P.items():
        ap.add_argument("--" + k.replace("_", "-"), type=float, default=v)
    a = vars(ap.parse_args())
    p = {k: a[k] for k in P}
    out = Path(a["out"])
    out.mkdir(parents=True, exist_ok=True)
    for name, fn, dens in (("clamshell_narrow", clamshell_half, 1.27), ("clamshell_wide", lambda q: clamshell_half(q, wide=True), 1.27),
                           ("fit_gauge", fit_gauge, 1.27)):
        tm = write_stl(fn(p), out / f"{name}.stl")
        ext = tm.bounds[1] - tm.bounds[0]
        print(f"{name}: {ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} mm, {tm.volume / 1000:.1f} cm^3 = {tm.volume / 1000 * dens:.1f} g PETG solid")


if __name__ == "__main__":
    main()
