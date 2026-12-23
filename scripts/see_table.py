"""What's on the table, from one head depth frame (A2 prototype; class-agnostic, no item list).

    python scripts/see_table.py data/robot/a1/live1          # writes <dir>/seen.png + prints objects

1. Points from depth, put in base_link with our FK + the profile's camera mount (the head depth
   arrives registered to colour: read with the colour camera's pose, intrinsics and lens).
2. The robot's own body is removed: the twin is rendered from the same camera at the same joints,
   and every pixel where the robot is at (or in front of) the measured depth is dropped.
3. Table: the dominant horizontal plane 0.4-1.2 m above the floor; its near edge along x.
4. Things: points 1-45 cm above the table, gridded at 1 cm, joined into clusters. Each cluster's
   footprint, height and centre are reported. Unknown things are still things.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's roplay, not the venv's install

from roplay.embodiment import load_profile
from roplay.perception.camera import CameraGeometry, depth_reading, project
from roplay.perception.lidar import base_link_height
from roplay.sim.g2_model import load_model
from roplay.sim.sensors import SimCameras

S = Path(sys.argv[1])
P = load_profile("agibot_g2_omnipicker")
pre = S / S.name
D = np.load(f"{pre}_depth.npy")
J = json.loads((S / f"{S.name}_alljoints.json").read_text())

# --- robot mask from the twin --------------------------------------------------------------
import mujoco  # noqa: E402

m = load_model().compile()
d = mujoco.MjData(m)
for n, v in J.items():
    try:
        d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
    except KeyError:
        pass
mujoco.mj_kinematics(m, d)
twin = SimCameras(m, d, P, None, np.random.default_rng(0)).render("head_depth").astype(float)
real = D.astype(float)
robot = (twin > 0) & ((real == 0) | (twin <= real + 80))  # robot at or in front of what's seen (mm)
robot = ndimage.binary_dilation(robot, iterations=8)
D2 = D.copy()
D2[robot] = 0
print(f"robot pixels masked: {robot.mean() * 100:.1f} %")

geo = CameraGeometry(P, m)
pts = depth_reading(P, geo, "head_depth", J).points(D2, max_range=2.5)[0]
hb = base_link_height(m, P)

# --- table plane ------------------------------------------------------------------------------
zf = pts[:, 2] + hb
cand = pts[(zf > 0.4) & (zf < 1.2)]
h = np.histogram(cand[:, 2] + hb, bins=np.arange(0.4, 1.2, 0.005))
zt = h[1][h[0].argmax()] + 0.0025
tab = cand[np.abs(cand[:, 2] + hb - zt) < 0.012]
ttop = float(np.median(tab[:, 2]))
centre = tab[np.abs(tab[:, 1]) < 0.3]
near_x = float(np.percentile(centre[:, 0], 1))
print(f"table: top {(ttop + hb) * 100:.1f} cm above floor, near edge x={near_x:.3f} m "
      f"(chassis front -> edge {(near_x - 0.382) * 100:.1f} cm), seen y {np.percentile(tab[:, 1], 1):.2f}..{np.percentile(tab[:, 1], 99):.2f}")

# --- things on it -----------------------------------------------------------------------------
above = pts[(pts[:, 2] > ttop + 0.01) & (pts[:, 2] < ttop + 0.45) & (pts[:, 0] > near_x - 0.02)]
res = 0.01
x0, y0 = above[:, 0].min(), above[:, 1].min()
ij = np.floor((above[:, :2] - [x0, y0]) / res).astype(int)
grid = np.zeros(ij.max(0) + 1, int)
np.add.at(grid, (ij[:, 0], ij[:, 1]), 1)
occ = ndimage.binary_closing(grid >= 2, iterations=1)
lab, n = ndimage.label(occ)
objs = []
for k in range(1, n + 1):
    sel = lab[ij[:, 0], ij[:, 1]] == k
    p = above[sel]
    if len(p) < 40:
        continue
    lo, hi = np.percentile(p[:, :2], 3, axis=0), np.percentile(p[:, :2], 97, axis=0)
    objs.append(dict(n=len(p), x=float((lo[0] + hi[0]) / 2), y=float((lo[1] + hi[1]) / 2), size_x=float(hi[0] - lo[0]),
                     size_y=float(hi[1] - lo[1]), height=float(np.percentile(p[:, 2], 98) - ttop),
                     x_near=float(lo[0]), pts=p))
objs.sort(key=lambda o: -o["n"])


def fit_circle(xy):
    """Least-squares circle (Kasa) through points on a round item's visible side: centre, radius, rms."""
    A = np.c_[2 * xy, np.ones(len(xy))]
    b = (xy ** 2).sum(1)
    (cx, cy, k), *_ = np.linalg.lstsq(A, b, rcond=None)
    r = float(np.sqrt(k + cx * cx + cy * cy))
    rms = float(np.sqrt(np.mean((np.hypot(xy[:, 0] - cx, xy[:, 1] - cy) - r) ** 2)))
    return float(cx), float(cy), r, rms


for o in objs:
    # an upright round-ish item: the silhouette's width is its diameter and its middle is the
    # sideways centre; the centre sits one radius behind the nearest visible surface. Depth sees
    # only the front half, so the middle of the points would put the centre ~1 cm too close.
    p = o["pts"]
    band = p[(p[:, 2] > ttop + 0.2 * o["height"]) & (p[:, 2] < ttop + 0.8 * o["height"])]
    if len(band) > 30 and o["size_x"] < 0.15 and o["size_y"] < 0.15:
        y_lo, y_hi = np.percentile(band[:, 1], [2, 98])
        r = (y_hi - y_lo) / 2 + 0.003  # edge pixels drop out (~3 mm each side at 1 m)
        mid = band[np.abs(band[:, 1] - (y_lo + y_hi) / 2) < r / 2]
        front = float(np.percentile(mid[:, 0], 5)) if len(mid) > 5 else float(np.percentile(band[:, 0], 5))
        o["round"] = (front + r, float((y_lo + y_hi) / 2), float(r), front)


def min_area_rect(xy):
    """Smallest rectangle around 2-D points (rotating calipers on the hull): centre, sizes, yaw.
    yaw is folded into (-45, 45] deg, since a box looks the same turned by 90 deg."""
    from scipy.spatial import ConvexHull

    h = xy[ConvexHull(xy).vertices]
    best = None
    for k in range(len(h)):
        e = h[(k + 1) % len(h)] - h[k]
        a = np.arctan2(e[1], e[0])
        R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        q = h @ R.T
        lo, hi = q.min(0), q.max(0)
        area = np.prod(hi - lo)
        if best is None or area < best[0]:
            best = (area, a, (lo + hi) / 2 @ R, hi - lo)
    _, a0, c, sz = best
    a = (a0 + np.pi / 4) % (np.pi / 2) - np.pi / 4
    if round((a0 - a) / (np.pi / 2)) % 2:  # folded by an odd number of 90 deg turns: sides swap
        sz = sz[::-1]
    return float(c[0]), float(c[1]), float(sz[0]), float(sz[1]), float(a)


for o in objs:
    # a box: its top face, seen from above, gives the footprint and the turn. Edge pixels drop out
    # (~3 mm each side at 1 m), so each side gets 6 mm back.
    p = o["pts"]
    top = p[p[:, 2] > ttop + o["height"] - 0.012]
    if len(top) > 30 and o["size_x"] < 0.25 and o["size_y"] < 0.25:
        cx, cy, sx, sy, yaw = min_area_rect(top[:, :2])
        o["box"] = (cx, cy, sx + 0.006, sy + 0.006, yaw)


for i, o in enumerate(objs):
    print(f"#{i}: {o['n']:5d} pts  centre x={o['x']:.3f} y={o['y']:+.3f}  footprint {o['size_x'] * 100:.1f} x "
          f"{o['size_y'] * 100:.1f} cm  height {o['height'] * 100:.1f} cm  ({(o['x'] - near_x) * 100:.0f} cm past the edge)")
    if "round" in o:
        cx, cy, r, front = o["round"]
        print(f"     if round: centre x={cx:.3f} y={cy:+.3f}  radius {r * 100:.1f} cm (front surface x={front:.3f})")
    if "box" in o:
        cx, cy, sx, sy, yaw = o["box"]
        print(f"     if box:   centre x={cx:.3f} y={cy:+.3f}  top {sx * 100:.1f} x {sy * 100:.1f} cm  "
              f"turned {np.degrees(yaw):+.0f} deg")

# --- picture ---------------------------------------------------------------------------------
from PIL import Image, ImageDraw  # noqa: E402

img = Image.open(f"{pre}_color.jpg").convert("RGB")
cc = P.cameras["head_color"]
Tc = geo.pose("head_color", J)
dr = ImageDraw.Draw(img)
cols = [(255, 0, 0), (0, 200, 255), (255, 200, 0), (0, 255, 0), (255, 0, 255), (255, 255, 255)]
for i, o in enumerate(objs[:6]):
    uv = project(o["pts"][::3], Tc, cc.intrinsics, cc.distortion)[0]
    uv = uv[np.isfinite(uv).all(1)]
    for u, v in uv:
        dr.point((u, v), fill=cols[i])
    if len(uv):
        dr.text(tuple(uv.min(0)), f"#{i}", fill=cols[i])
edge = np.array([[near_x, y, ttop] for y in np.linspace(-0.6, 0.6, 200)])
for u, v in project(edge, Tc, cc.intrinsics, cc.distortion)[0]:
    if np.isfinite(u):
        dr.point((u, v), fill=(0, 255, 0))
img.save(S / "seen.png")
print("wrote", S / "seen.png")
