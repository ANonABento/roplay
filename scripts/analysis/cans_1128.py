"""Offline check of the 2026-11-28 can shots: head depth -> base_link with our FK + factory mounts,
then table plane (height above the floor) and can clusters (height, diameter, spacing).
Known truth: standard 355 ml can = 66 mm x 122 mm. Tape numbers are rough, used only as a sanity ref.

    .venv/bin/python scripts/analysis/cans_1128.py  -> prints + writes data/robot/props_1128/analysis.json
"""

import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from roplay.embodiment import load_profile
from roplay.perception.camera import CameraGeometry, depth_points
from roplay.perception.lidar import base_link_height
from roplay.robot.interface import CameraFrame

ROOT = Path(__file__).resolve().parents[2]
PROPS = ROOT / "data" / "robot" / "props_1128"
P = load_profile("agibot_g2_omnipicker")
geo = CameraGeometry(P)
FLOOR = -base_link_height(geo.m, P)  # floor z in base_link
CAN_D, CAN_H = 0.066, 0.122


def ransac_plane(p, iters=400, tol=0.006, rng=np.random.default_rng(0)):
    best = None
    for _ in range(iters):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        if abs(n[2]) < 0.97:  # want a near-horizontal plane
            continue
        inl = np.abs((p - a) @ n) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    q = p[best]  # refit by least squares z = ax + by + c
    A = np.c_[q[:, 0], q[:, 1], np.ones(len(q))]
    coef, *_ = np.linalg.lstsq(A, q[:, 2], rcond=None)
    return coef, best


def analyse(label):
    meta = json.load(open(PROPS / f"{label}.json"))
    d = np.load(PROPS / f"{label}_head_depth.npy")
    cam = P.cameras["head_depth"]
    fr = CameraFrame("head_depth", 0.0, d, tuple(cam.intrinsics), depth_scale_m=0.001, joints=meta["joints"])
    T = geo.pose("head_depth", meta["joints"])
    pts = depth_points(fr, T, max_range=2.5)
    # table candidates: well above the floor, in front of the robot
    cand = pts[(pts[:, 2] > FLOOR + 0.55) & (pts[:, 2] < FLOOR + 1.0) & (pts[:, 0] > 0.2)]
    coef, inl = ransac_plane(cand)
    tbl = cand[inl]
    resid = tbl[:, 2] - (coef[0] * tbl[:, 0] + coef[1] * tbl[:, 1] + coef[2])
    z_tbl = float(np.median(tbl[:, 2]))
    tilt = float(np.degrees(np.arctan(np.hypot(coef[0], coef[1]))))
    # things standing on the table: 1.5-16 cm above the plane, inside the table's xy extent
    hgt = pts[:, 2] - (coef[0] * pts[:, 0] + coef[1] * pts[:, 1] + coef[2])
    xlo, xhi = np.percentile(tbl[:, 0], [1, 99])
    ylo, yhi = np.percentile(tbl[:, 1], [1, 99])
    on = pts[(hgt > 0.015) & (hgt < 0.16) & (pts[:, 0] > xlo - 0.05) & (pts[:, 0] < xhi + 0.05)
             & (pts[:, 1] > ylo - 0.05) & (pts[:, 1] < yhi + 0.05)]
    hon = hgt[(hgt > 0.015) & (hgt < 0.16) & (pts[:, 0] > xlo - 0.05) & (pts[:, 0] < xhi + 0.05)
              & (pts[:, 1] > ylo - 0.05) & (pts[:, 1] < yhi + 0.05)]
    # 1 cm xy grid clustering
    cans = []
    if len(on):
        g0 = np.floor(on[:, :2].min(0) / 0.01)
        ij = (np.floor(on[:, :2] / 0.01) - g0).astype(int)
        grid = np.zeros(ij.max(0) + 1, int)
        np.add.at(grid, (ij[:, 0], ij[:, 1]), 1)
        lab, n = ndimage.label(grid > 0, structure=np.ones((3, 3)))
        pl = lab[ij[:, 0], ij[:, 1]]
        for k in range(1, n + 1):
            m = pl == k
            if m.sum() < 150:
                continue
            c = on[m]
            h = hon[m]
            # visible face of a cylinder: centre = front-most points pushed back by r along view ray
            cam_xy = T[:2, 3]
            mid = np.median(c[:, :2], 0)
            ray = (mid - cam_xy) / np.linalg.norm(mid - cam_xy)
            perp = np.array([-ray[1], ray[0]])
            s = c[:, :2] @ perp
            width = float(np.percentile(s, 98) - np.percentile(s, 2))
            front = float(np.percentile(c[:, :2] @ ray, 5))
            centre = (mid - (mid @ ray) * ray) + (front + CAN_D / 2) * ray
            cans.append(dict(n=int(m.sum()), height=float(np.percentile(h, 99)), width=width,
                             centre=[float(centre[0]), float(centre[1])],
                             range_from_cam=float(np.linalg.norm(centre - cam_xy))))
    cans.sort(key=lambda c: c["centre"][1])
    gaps = [float(np.linalg.norm(np.subtract(a["centre"], b["centre"]))) for a, b in zip(cans, cans[1:])]
    return dict(label=label, note=meta["note"], valid_frac=float((d > 0).mean()),
                table_height=z_tbl - FLOOR, table_tilt_deg=tilt, table_rms_mm=float(resid.std() * 1e3),
                table_pts=int(len(tbl)), cans=cans, gaps=gaps,
                cam_height=float(T[2, 3] - FLOOR))


if __name__ == "__main__":
    out = []
    for i in range(1, 7):
        r = analyse(f"can_{i:02d}")
        out.append(r)
        print(f"{r['label']}: table {r['table_height']*100:.1f} cm (tilt {r['table_tilt_deg']:.2f} deg, "
              f"rms {r['table_rms_mm']:.1f} mm, valid {r['valid_frac']:.0%}) | cans: "
              + "; ".join(f"h {c['height']*1e3:.0f} w {c['width']*1e3:.0f} mm @ ({c['centre'][0]:.3f},"
                          f"{c['centre'][1]:.3f}) n={c['n']}" for c in r["cans"])
              + (f" | gaps {[round(g*100,1) for g in r['gaps']]} cm" if r["gaps"] else "") + f" | {r['note']}")
    json.dump(out, open(PROPS / "analysis.json", "w"), indent=1)
