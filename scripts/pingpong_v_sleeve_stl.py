"""Run 8 grip-B sleeve STLs: V-matched TPU sleeve with fingertip pockets + wedge-angle coupons.

Spec: docs/research/ping_pong_run8_1208/part.md (section 2). Output: docs/research/ping_pong_run8_1208/print/.

Same approach as the earlier fit rings / sleeves in that folder (numpy rounded-rect profiles -> trimesh STL),
plus manifold3d for the booleans (wedge hull + pocket walls - bore), so every part comes out manifold.
manifold3d (Apache-2.0) is not in pyproject; install with:  uv pip install --python .venv/bin/python manifold3d

Frame (spec): L along the handle, 0 at the blade's edge, + toward the palm. T = handle's 26 mm width (blade plane),
W = handle's 25 mm thickness (pads squeeze along W; the W faces get the wedge and the pockets).
STL frame (print-ready): x = T, y = W, z = 70 - L, so the palm end (L = 70, the thick end) sits on the bed at z = 0
and the blade end (L = 20) is the top at z = 50.

Run:  .venv/bin/python scripts/pingpong_v_sleeve_stl.py [--preview]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import manifold3d as m3
import numpy as np
import trimesh

OUT = Path(__file__).resolve().parents[1] / "docs/research/ping_pong_run8_1208/print"

# --- part.md section 2 -------------------------------------------------------------------------------------------
L0, L1 = 20.0, 70.0  # sleeve span along the handle (mm from blade edge)
L_TIP = 32.0  # fingertip line: wedge starts here, constant 2.0 mm wall from L0 to here
L_PAD_BACK = 57.0  # pads' back end
L_POCKET = 30.0  # pocket's closed end (inner face), 2 mm past the fingertip line
WALL = 2.0  # T-face wall, and W-face wall at L <= L_TIP
BORE_R = 4.0  # match the 12-08 fit rings (4.0 mm corners), so the ring fit the user found carries over; part.md said 0.8
OUT_R = 0.6  # outer corner radius: keeps the W faces flat across the pocket walls' full 27.2 mm span
POCKET_W = 22.2  # channel width (between the walls)
RIB = 2.5  # pocket wall: 2.5 mm tall (out of the W face) x 2.5 mm thick (along T); end wall 2.5 mm along L
BORES = ((24.4, 23.4), (25.0, 24.0), (23.8, 22.8))  # (T, W); first = recommended (user's middle fit ring)
COUPON_DEG = (3.0, 5.0, 7.0)
EPS = 0.05  # overlap so unions fuse


def w_wall(L: float, deg: float) -> float:
    """W-face wall thickness at L: 2.0 mm to the fingertip line, then growing `deg` a side toward the palm."""
    return WALL + max(0.0, L - L_TIP) * math.tan(math.radians(deg))


def rrect(w: float, h: float, r: float, n: int = 8) -> np.ndarray:
    pts = []
    for cx, cy, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180),
                       (w / 2 - r, -h / 2 + r, 270)):
        for t in np.linspace(math.radians(a0), math.radians(a0 + 90), n):
            pts.append((cx + r * math.cos(t), cy + r * math.sin(t)))
    return np.array(pts)


def z_of(L: float) -> float:
    return L1 - L


def slab(profile: np.ndarray, La: float, Lb: float) -> m3.Manifold:
    """Prism of a 2-D (x=T, y=W) profile between L = La and Lb (La < Lb)."""
    return m3.Manifold.extrude(m3.CrossSection([profile.tolist()]), Lb - La).translate((0, 0, z_of(Lb)))


def hull_between(pa: np.ndarray, La: float, pb: np.ndarray, Lb: float) -> m3.Manifold:
    pts = [(x, y, z_of(La)) for x, y in pa] + [(x, y, z_of(Lb)) for x, y in pb]
    return m3.Manifold.hull_points(pts)


def box_pts(x0, x1, y0, y1) -> np.ndarray:
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


def body(bore_t: float, bore_w: float, deg: float, La: float, Lb: float, pockets: bool) -> m3.Manifold:
    out_t = bore_t + 2 * WALL

    def outer(L):
        return rrect(out_t, bore_w + 2 * w_wall(L, deg), OUT_R)

    parts = []
    if La < L_TIP:
        parts.append(slab(outer(La), La, min(Lb, L_TIP)))
    if Lb > L_TIP:
        a = max(La, L_TIP)
        parts.append(hull_between(outer(a), a, outer(Lb), Lb))
    if pockets:
        xo, xi = POCKET_W / 2 + RIB, POCKET_W / 2
        for s in (1, -1):  # both W faces

            def face(L):
                return bore_w / 2 + w_wall(L, deg)

            def ry(L, top):  # y-extent of a rib, sign-aware, sunk EPS*4 into the body
                y0, y1 = face(L) - 4 * EPS, face(L) + (RIB if top else 0)
                return (s * y0, s * y1) if s > 0 else (s * y1, s * y0)

            # end wall across the channel: L = 27.5..30 (inner face at L_POCKET), flat face region (L < L_TIP)
            y0, y1 = ry(L_POCKET, True)
            parts.append(slab(box_pts(-xo, xo, y0, y1), L_POCKET - RIB, L_POCKET + EPS))
            for xs in ((xi, xo), (-xo, -xi)):  # the two side walls, following the wedge from L_TIP on
                y0, y1 = ry(L_TIP, True)
                parts.append(slab(box_pts(xs[0], xs[1], y0, y1), L_POCKET, L_TIP + EPS))
                ya0, ya1 = ry(L_TIP, True)
                yb0, yb1 = ry(Lb, True)
                parts.append(hull_between(box_pts(xs[0], xs[1], ya0, ya1), L_TIP,
                                          box_pts(xs[0], xs[1], yb0, yb1), Lb))
    solid = m3.Manifold.batch_boolean(parts, m3.OpType.Add)
    bore = slab(rrect(bore_t, bore_w, BORE_R), La - 1, Lb + 1)
    return solid - bore


def to_trimesh(man: m3.Manifold) -> trimesh.Trimesh:
    mesh = man.to_mesh()
    tm = trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=False)
    return tm


def section_at(tm: trimesh.Trimesh, L: float) -> tuple[float, float]:
    """(outer T at W = 0, outer W at T = 0, i.e. the W face inside the pocket channel) at L, by ray casts."""
    z = z_of(L)
    o = np.array([[100, 0, z], [-100, 0, z], [0, 100, z], [0, -100, z]], float)
    d = -np.sign(o) * (np.abs(o) > 50)
    d = d.astype(float)
    hits = []
    for k in range(4):
        loc, _, _ = tm.ray.intersects_location(o[k:k + 1], d[k:k + 1])
        hits.append(np.abs(loc[:, k // 2]).max())
    return hits[0] + hits[1], hits[2] + hits[3]


def check_pocket(tm: trimesh.Trimesh, bore_w: float, deg: float) -> None:
    """Pocket walls: 22.2 mm channel, 2.5 x 2.5 mm walls from L = 30 to the palm end, end wall at L = 27.5-30."""

    def top(x, L):  # outermost +W surface at (x, L), by a ray from +W
        loc, _, _ = tm.ray.intersects_location([[x, 100, z_of(L)]], [[0, -1, 0]])
        return loc[:, 1].max()

    for L in (31.0, 45.0, 69.5):
        face = bore_w / 2 + w_wall(L, deg)
        assert abs(top(0, L) - face) < 0.02 and abs(top(POCKET_W / 2 - 0.05, L) - face) < 0.02, ("channel", L)
        assert abs(top(POCKET_W / 2 + 0.05, L) - face - RIB) < 0.02, ("wall in", L)
        assert abs(top(POCKET_W / 2 + RIB - 0.05, L) - face - RIB) < 0.02, ("wall out", L)
        assert top(POCKET_W / 2 + RIB + 0.02, L) < face + 0.02, ("wall thickness", L)  # no wall past 2.5 mm
    face = bore_w / 2 + WALL
    assert abs(top(0, L_POCKET - 0.05) - face - RIB) < 0.02 and abs(top(0, L_POCKET - RIB + 0.05) - face - RIB) < 0.02
    assert abs(top(0, L_POCKET + 0.05) - face) < 0.02 and abs(top(POCKET_W / 2 + 1, L_POCKET - RIB - 0.05) - face) < 0.02


def check(tm: trimesh.Trimesh, name: str, bore: tuple[float, float], deg: float, La: float, Lb: float) -> dict:
    assert tm.is_watertight and tm.is_winding_consistent and tm.is_volume, name
    assert len(tm.split(only_watertight=False)) == 1 and tm.euler_number == 0, name  # one body, one through-hole
    ext = tm.bounds[1] - tm.bounds[0]
    assert abs(ext[2] - (Lb - La)) < 1e-3, (name, ext)
    rep = {"name": name, "len": round(float(ext[2]), 3), "vol_cm3": round(tm.volume / 1e3, 2),
           "mass_g_tpu": round(tm.volume / 1e3 * 1.21, 1)}
    for L in sorted({La + 1, min(L_TIP, Lb - 1), L_PAD_BACK if La < L_PAD_BACK < Lb else Lb - 0.01, Lb - 0.01}):
        t, w = section_at(tm, L)
        exp_w = bore[1] + 2 * w_wall(L, deg)
        assert abs(t - (bore[0] + 2 * WALL)) < 0.02, (name, L, t)
        assert abs(w - exp_w) < 0.02, (name, L, w, exp_w)
        rep[f"W_out@L{L:g}"] = round(w, 2)
    # bore: section at mid-length, inner loop extents
    sec = tm.section(plane_origin=(0, 0, z_of((La + Lb) / 2)), plane_normal=(0, 0, 1))
    inner = [p for p in sec.discrete if np.abs(p[:, 0]).max() < bore[0] / 2 + 0.01]
    assert inner, name
    p = inner[0]
    bt, bw = p[:, 0].max() - p[:, 0].min(), p[:, 1].max() - p[:, 1].min()
    assert abs(bt - bore[0]) < 0.01 and abs(bw - bore[1]) < 0.01, (name, bt, bw)
    rep["bore"] = f"{bt:.2f}x{bw:.2f}"
    return rep


def preview(tm: trimesh.Trimesh, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    v, f = trimesh.remesh.subdivide_to_size(tm.vertices, tm.faces, max_edge=1.0)
    tm = trimesh.Trimesh(v, f, process=False)  # small facets so matplotlib's painter sort looks right
    fig = plt.figure(figsize=(11, 6))
    light = np.array([0.4, -0.5, 0.75]) / np.linalg.norm([0.4, -0.5, 0.75])
    shade = 0.35 + 0.6 * np.clip(tm.face_normals @ light, 0, 1)
    colors = np.c_[0.25 + 0.0 * shade, 0.55 * shade + 0.1, 0.85 * shade, np.ones_like(shade)]
    views = ((25, -60, "palm end (bed side) down, blade end up"), (4, 0, "side view along T: W faces' 5 deg wedge, pocket walls"))
    for i, (elev, azim, title) in enumerate(views):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        ax.add_collection3d(Poly3DCollection(tm.triangles, facecolors=colors, edgecolor="none"))
        c, r = tm.bounds.mean(0), (tm.bounds[1] - tm.bounds[0]).max() / 2
        for set_lim, k in ((ax.set_xlim, 0), (ax.set_ylim, 1), (ax.set_zlim, 2)):
            set_lim(c[k] - r, c[k] + r)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev, azim)
        ax.set_xlabel("T (mm)")
        ax.set_ylabel("W (mm)")
        ax.set_zlabel("z = 70 - L (mm)")
        ax.set_title(title, fontsize=9)
    fig.suptitle(f"{path.stem}: V sleeve 5 deg, bore 24.4 x 23.4, L = 20-70 (z=0 is the palm end)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true", help="also write the PNG preview of the 5 deg sleeve")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for bt, bw in BORES:
        name = f"sleeve_v_{bt}x{bw}"
        tm = to_trimesh(body(bt, bw, 5.0, L0, L1, pockets=True))
        print(check(tm, name, (bt, bw), 5.0, L0, L1))
        check_pocket(tm, bw, 5.0)
        tm.export(OUT / f"{name}.stl")
        if args.preview and (bt, bw) == BORES[0]:
            preview(tm, OUT / f"{name}_preview.png")
    # wedge coupons: the pads' span only (fingertip line L = 32 to the pads' back end L = 57, 25 mm), no pocket walls,
    # recommended bore; thin end toward the blade. Thick-end W: 3 deg 30.02, 5 deg 31.77, 7 deg 33.54 mm.
    bt, bw = BORES[0]
    for deg in COUPON_DEG:
        name = f"coupon_v_{deg:g}deg_{bt}x{bw}_L25"
        man = body(bt, bw, deg, L_TIP, L_PAD_BACK, pockets=False).translate((0, 0, -(L1 - L_PAD_BACK)))
        tm = to_trimesh(man)
        rep = check(trimesh.Trimesh(tm.vertices + [0, 0, L1 - L_PAD_BACK], tm.faces), name, (bt, bw), deg, L_TIP,
                    L_PAD_BACK)
        print(rep)
        tm.export(OUT / f"{name}.stl")


if __name__ == "__main__":
    main()
