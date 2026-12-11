"""Item sizes from phone photos over the printed mat: one item per photo, top-down, the mat's ArUco sheets around it.

    E=~/.venvs/roplay-eyes/bin/python
    $E scripts/item_photo_sizes.py data/robot/capture_1211/item_photos --out out/capture_1211/sizes   # photos.json

1. The mat: markers in every photo (full resolution); the sheets' layout relative to each other from all photos
   (median of per-sheet homographies); per photo one homography mat plane -> image from every marker.
2. The camera: the photos carry no EXIF and are all near top-down (< 1 deg apart), so the focal length can't be
   calibrated from the planar mat (it trades with the height). It is fitted instead on the items whose size is known
   (the 355 ml can lying: 66 mm x 122 mm; the Rubik's cube: 56 mm): the f that makes them their size. Given f, each
   photo's pose follows from its homography; the principal point is taken at the image centre, the lens as ideal
   (the phone undistorts its JPEGs).
3. The item: SAM 3 (MLX), text prompt then a box prompt on a full-resolution crop around it (the mask's grid is then
   ~0.5 mm, not ~2 mm on the whole photo).
4. The size: a convex 3-D model of the item (sphere, standing cylinder / frustum, lying cylinder / frustum, box)
   projected with the photo's camera, its outline fitted to the mask's outline (least squares on the mask contour's
   signed distance to the model's outline, soft-l1). A model's top is at its own height, so perspective is in the fit,
   not corrected after. Long items with a varying diameter (bottle, flashlight, screw lying) are measured on the mat
   plane image instead: length and widest width along the principal axis, each corrected to its height (a horizontal
   extent at height z appears H / (H - z) larger on the plane, H the camera's height).
Uncertainty per size: the spread over the f range the known items allow + the fit's own (mask edge) term from the
known items' residual error; two photos of one item give a repeat.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

# photo (last 4 digits of the name) -> (item, model, SAM prompt). The user's list (12-11).
PHOTOS = {
    "1910": ("yellow ball", "sphere", "ball"),
    "1911": ("paper cup", "frustum_up", "paper cup"),
    "1912": ("paper cup", "frustum_lying", "paper cup"),
    "1913": ("long screw", "profile", "screw"),
    "1914": ("black sock", "box", "sock"),
    "1915": ("black sock", "box", "sock"),
    "1916": ("cardboard box", "box", "cardboard box"),
    "1917": ("cardboard box", "box", "cardboard box"),
    "1918": ("clear bottle", "cyl_up", "bottle"),
    "1919": ("clear bottle", "profile", "plastic bottle"),
    "1920": ("flashlight lying", "profile", "flashlight"),
    "1921": ("flashlight standing", "cyl_up", "flashlight"),
    "4012": ("coke can", "cyl_up", "can"),
    "6659": ("coke can", "cyl_lying", "can"),
    "4736": ("rubiks cube", "box", "rubik's cube"),
}
# the sock bundle (1914): the text prompt finds only its paper band; this box (u0, v0, u1, v1, full-res px) is the bundle
BOX_HINT = {"1914": (1390, 1830, 1760, 2400)}
KNOWN = {"6659": dict(r=0.0331, L=0.122), "4736": dict(a=0.056, b=0.056, c=0.056)}


# --- the mat --------------------------------------------------------------------------------------------------------
def detect_all(files: List[str]) -> Dict[str, Dict[int, np.ndarray]]:
    import cv2

    from roplay.perception import fiducial_mat as M

    out = {}
    for f in files:
        g = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2GRAY)
        c, ids = M.detect(g, upscale=1)
        out[f] = {int(i): cc.reshape(4, 2).astype(float) for i, cc in zip(ids.ravel(), c)}
    return out


def layout(det: Dict[str, Dict[int, np.ndarray]]) -> Dict[str, np.ndarray]:
    """Sheet -> 3x3 (sheet plane -> sheet A's plane, metres), median over photos of the per-sheet homographies."""
    import cv2

    from roplay.perception import fiducial_mat as M

    def H_of(d, s):
        O, I = [], []
        for mid, (cx, cy) in zip(M.marker_ids(s), M.marker_centres()):
            if mid in d:
                O.append(M.marker_corners(cx, cy)[:, :2])
                I.append(d[mid])
        if len(O) < 3:
            return None
        return cv2.findHomography(np.concatenate(O), np.concatenate(I), cv2.RANSAC, 3.0)[0]

    rel = {}
    for s in M.SHEETS:
        Ts = []
        for d in det.values():
            Ha, Hs = H_of(d, "A"), H_of(d, s)
            if Ha is not None and Hs is not None:
                T = np.linalg.inv(Ha) @ Hs
                Ts.append(T / T[2, 2])
        rel[s] = np.median(np.array(Ts), axis=0)
    return rel


def mat_homography(d: Dict[int, np.ndarray], rel: Dict[str, np.ndarray]) -> Tuple[np.ndarray, float]:
    """Mat plane (sheet A's frame, metres) -> image, from every marker; (H, rms px of the inliers)."""
    import cv2

    from roplay.perception import fiducial_mat as M

    O, I = [], []
    for s in M.SHEETS:
        for mid, (cx, cy) in zip(M.marker_ids(s), M.marker_centres()):
            if mid in d:
                q = (rel[s] @ np.c_[M.marker_corners(cx, cy)[:, :2], np.ones(4)].T).T
                O.append(q[:, :2] / q[:, 2:])
                I.append(d[mid])
    O, I = np.concatenate(O), np.concatenate(I)
    H, inl = cv2.findHomography(O, I, cv2.RANSAC, 4.0)
    p = (H @ np.c_[O, np.ones(len(O))].T).T
    p = p[:, :2] / p[:, 2:]
    e = np.linalg.norm(p - I, axis=1)[inl.ravel() > 0]
    return H, float(np.sqrt(np.mean(e ** 2)))


def pose_from_h(H: np.ndarray, K: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(R, t) camera <- plane (z = 0) from a plane homography and the intrinsics."""
    A = np.linalg.inv(K) @ H
    lam = 1.0 / np.linalg.norm(A[:, 0])
    r1, r2, t = A[:, 0] * lam, A[:, 1] * lam, A[:, 2] * lam
    if t[2] < 0:
        r1, r2, t = -r1, -r2, -t
    R = np.c_[r1, r2, np.cross(r1, r2)]
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    return R, t


# --- masks ----------------------------------------------------------------------------------------------------------
def masks(files: List[str], out: Path) -> Dict[str, np.ndarray]:
    """Full-resolution masks: SAM 3 text prompt on the half-size photo (the instance nearest the centre), then a box
    prompt on a full-resolution crop (1.6 x the item's box) for a finer outline. Cached in out/masks.npz."""
    import cv2

    cache = out / "masks.npz"
    if cache.exists():
        z = np.load(cache)
        return {k: np.unpackbits(z[k])[: int(np.prod(z["_shape"]))].reshape(z["_shape"]).astype(bool) for k in z.files if k != "_shape"}
    from roplay.perception.eyes.segment import make_segmenter

    seg = make_segmenter("mlx")
    res = {}
    for f in files:
        key = Path(f).stem[-4:]
        if key not in PHOTOS:
            continue
        bgr = cv2.imread(f)
        Hh, Wh = bgr.shape[:2]
        half = cv2.resize(bgr, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        enc = seg.encode(cv2.cvtColor(half, cv2.COLOR_BGR2RGB))
        best = None
        if key in BOX_HINT:  # the text prompt takes part of it: a box drawn by hand (full-resolution pixels)
            mb = seg.boxes(enc, [tuple(int(x / 2) for x in BOX_HINT[key])])[0]
            best = (0.0, mb)
        for prompt in (PHOTOS[key][2], "object") if best is None else ():
            for m in seg.text(enc, prompt, threshold=0.15):
                vv, uu = np.nonzero(m.mask)
                if len(uu) < 300:
                    continue
                dd = math.hypot(uu.mean() - half.shape[1] / 2, vv.mean() - half.shape[0] / 2)
                if dd < 500 and (best is None or dd < best[0]):
                    best = (dd, m)
            if best is not None:
                break
        if best is None:
            print(f"{key}: no mask")
            continue
        u0, v0, u1, v1 = [2 * x for x in best[1].box]
        cx, cy, side = (u0 + u1) / 2, (v0 + v1) / 2, 1.6 * max(u1 - u0, v1 - v0)
        x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        x1, y1 = int(min(Wh, cx + side / 2)), int(min(Hh, cy + side / 2))
        crop = bgr[y0:y1, x0:x1]
        enc2 = seg.encode(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        coarse = cv2.resize(best[1].mask.astype(np.uint8), (Wh, Hh), interpolation=cv2.INTER_NEAREST) > 0
        pad = 0.06 * side
        cands = [m.mask for m in seg.text(enc2, PHOTOS[key][2], threshold=0.15)]
        cands += [m.mask for m in seg.boxes(enc2, [(int(u0 - x0 - pad), int(v0 - y0 - pad), int(u1 - x0 + pad), int(v1 - y0 + pad))])]
        full, iou = coarse, 0.0
        for cm in cands:  # the crop's mask that agrees best with the whole photo's (a box prompt can take one facelet)
            fm = np.zeros((Hh, Wh), bool)
            fm[y0:y1, x0:x1] = cm
            i = float((fm & coarse).sum() / max(1, (fm | coarse).sum()))
            if i > iou:
                full, iou = fm, i
        if iou < 0.75:
            print(f"{key}: no crop mask agrees with the coarse one (best IoU {iou:.2f}): coarse kept")
            full = coarse
        full = clean_mask(full)
        res[key] = full
        print(f"{key} {PHOTOS[key][0]:20s} mask {int(full.sum())} px (crop IoU with coarse {iou:.2f})")
    np.savez_compressed(cache, _shape=np.array(next(iter(res.values())).shape), **{k: np.packbits(v) for k, v in res.items()})
    return res


def clean_mask(m: np.ndarray) -> np.ndarray:
    """The largest connected piece, holes filled (specks of shadow or a marker corner dropped)."""
    import cv2
    from scipy import ndimage

    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    if n > 2:
        m = lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return ndimage.binary_fill_holes(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0)


# --- models ---------------------------------------------------------------------------------------------------------
def _circle(c, r, normal_axis, n=72):
    """Points of a circle of radius r around c in the plane perpendicular to `normal_axis`."""
    a = np.asarray(normal_axis, float)
    a /= np.linalg.norm(a)
    u = np.cross(a, [0, 0, 1.0]) if abs(a[2]) < 0.9 else np.cross(a, [1.0, 0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(a, u)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.asarray(c) + r * (np.outer(np.cos(t), u) + np.outer(np.sin(t), v))


def model_points(kind: str, p: np.ndarray) -> np.ndarray:
    """3-D points (mat frame, z up) whose convex hull is the item. p by kind:
    sphere (x, y, r); cyl_up (x, y, r, h); frustum_up (x, y, r_top, r_bot, h); cyl_lying (x, y, yaw, r, L);
    frustum_lying (x, y, yaw, r1, r2, L) lying on its side (the generator under it on the table); box (x, y, yaw, a, b, c)."""
    if kind == "sphere":
        x, y, r = p
        g = np.random.default_rng(0).normal(size=(600, 3))
        return np.array([x, y, r]) + r * g / np.linalg.norm(g, axis=1, keepdims=True)
    if kind == "cyl_up":
        x, y, r, h = p
        return np.r_[_circle([x, y, 0], r, [0, 0, 1]), _circle([x, y, h], r, [0, 0, 1])]
    if kind == "frustum_up":
        x, y, rt, rb, h = p
        return np.r_[_circle([x, y, 0], rb, [0, 0, 1]), _circle([x, y, h], rt, [0, 0, 1])]
    if kind in ("cyl_lying", "frustum_lying"):
        if kind == "cyl_lying":
            x, y, yaw, r1, L = p
            r2 = r1
        else:
            x, y, yaw, r1, r2, L = p
        d = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        # the axis rises from r2 to r1 along its length (both end circles touch the table)
        dz = (r1 - r2)
        hor = math.sqrt(max(L ** 2 - dz ** 2, 1e-6))
        c1 = np.array([x, y, 0]) + d * hor / 2 + [0, 0, r1]
        c2 = np.array([x, y, 0]) - d * hor / 2 + [0, 0, r2]
        ax = c1 - c2
        return np.r_[_circle(c1, r1, ax), _circle(c2, r2, ax)]
    if kind == "box":
        x, y, yaw, a, b, c = p
        R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        xy = (R @ np.array([[sa * a / 2, sb * b / 2] for sa in (-1, 1) for sb in (-1, 1)]).T).T + [x, y]
        return np.array([[u, v, z] for u, v in xy for z in (0.0, c)])
    raise ValueError(kind)


def project(P: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    c = P @ R.T + t
    return (c[:, :2] / c[:, 2:]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]


def fit_model(kind: str, contour: np.ndarray, K, R, t, p0: np.ndarray, fixed: Optional[Dict[int, float]] = None
              ) -> Tuple[np.ndarray, float]:
    """Least squares: the mask contour's signed distance (px) to the projected model's hull. fixed: param index ->
    value held. (params, rms px)."""
    import cv2
    from scipy.optimize import least_squares

    fixed = fixed or {}
    free = [i for i in range(len(p0)) if i not in fixed]

    def full(z):
        p = np.array(p0, float)
        p[free] = z
        for i, v in fixed.items():
            p[i] = v
        return p

    def res(z):
        uv = project(model_points(kind, full(z)), K, R, t)
        hull = cv2.convexHull(uv.astype(np.float32))
        return np.array([cv2.pointPolygonTest(hull, (float(a), float(b)), True) for a, b in contour])

    sol = least_squares(res, np.asarray(p0, float)[free], loss="soft_l1", f_scale=2.0, diff_step=1e-3)
    return full(sol.x), float(np.sqrt(np.mean(sol.fun ** 2)))


def contour_of(mask: np.ndarray, step: int = 3) -> np.ndarray:
    import cv2

    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(float)
    return c[::step]


def init_params(kind: str, mask: np.ndarray, Hm: np.ndarray) -> np.ndarray:
    """A start from the mask's outline on the mat plane."""
    import cv2

    c = contour_of(mask, 1)
    q = (np.linalg.inv(Hm) @ np.c_[c, np.ones(len(c))].T).T
    q = q[:, :2] / q[:, 2:]
    (x, y), (w, h), ang = cv2.minAreaRect(q.astype(np.float32))
    L, W = max(w, h), min(w, h)
    yaw = math.radians(ang) if w >= h else math.radians(ang + 90)
    return {"sphere": [x, y, W / 2], "cyl_up": [x, y, W / 2, 0.08], "frustum_up": [x, y, W / 2, W / 2.6, 0.09],
            "cyl_lying": [x, y, yaw, W / 2, L], "frustum_lying": [x, y, yaw, W / 2, W / 2.6, L],
            "box": [x, y, yaw, L, W, 0.05]}[kind]


def m_of(Hc: float, z: float) -> float:
    """How much larger a horizontal extent at height z appears on the mat plane (central projection from Hc)."""
    return Hc / (Hc - z)


def profile(mask: np.ndarray, Hm: np.ndarray, Hc: float) -> Dict:
    """A long lying item on the mat plane: its principal axis, the width profile along it (1 mm slices), then
    corrected to height: the widest part's half-width is its radius r, at height r (w = 2 r m(r)); the length's
    extremes are the tops of the end faces (z = 2 r at each end: L_plane = L m(z)). Also where the widest part (>= 90 %
    of the widest) ends, from the wider end: a bottle's shoulder."""
    import cv2

    res = 0.0002  # m per px of the plane image
    c = contour_of(mask, 1)
    q = (np.linalg.inv(Hm) @ np.c_[c, np.ones(len(c))].T).T
    q = q[:, :2] / q[:, 2:]
    lo, hi = q.min(0) - 0.01, q.max(0) + 0.01
    W, H = int((hi[0] - lo[0]) / res), int((hi[1] - lo[1]) / res)
    P = np.array([[1 / res, 0, -lo[0] / res], [0, 1 / res, -lo[1] / res], [0, 0, 1]])
    rect = cv2.warpPerspective(mask.astype(np.uint8), P @ np.linalg.inv(Hm), (W, H), flags=cv2.INTER_NEAREST)
    v, u = np.nonzero(rect)
    X = np.c_[u, v].astype(float) * res
    m = X.mean(0)
    e = np.linalg.svd(X - m, full_matrices=False)[2]
    a = (X - m) @ e[0]
    b = (X - m) @ e[1]
    L0 = float(a.max() - a.min())
    edges = np.arange(a.min(), a.max() + 0.001, 0.001)
    idx = np.digitize(a, edges)
    wid = np.array([b[idx == i].max() - b[idx == i].min() if (idx == i).sum() > 3 else 0.0 for i in range(1, len(edges))])
    good = wid[wid > 0]
    w0 = float(np.percentile(good, 95))
    r = w0 * Hc / (2 * Hc + w0)
    n10 = max(3, len(wid) // 10)
    ends = [float(np.median(wid[:n10][wid[:n10] > 0])), float(np.median(wid[-n10:][wid[-n10:] > 0]))]
    r_ends = [w * Hc / (2 * Hc + w) for w in ends]
    L = L0 / m_of(Hc, sum(r_ends))  # mean of the two ends' tops (2 r each)
    wide = wid >= 0.9 * w0
    order = wid if ends[0] >= ends[1] else wid[::-1]
    body = int(np.nonzero(order >= 0.9 * w0)[0].max()) + 1  # the last wide slice from the wider end (mm on the plane)
    emax = [float(wid[:5].max()), float(wid[-5:].max())]  # a rim's lip: the widest within 5 mm of each end
    return dict(length_mm=round(L * 1e3, 1), diameter_mm=round(2 * r * 1e3, 1),
                end_max_diameters_mm=[round(w * Hc / (2 * Hc + w) * 2e3, 1) for w in emax],
                end_diameters_mm=[round(2 * x * 1e3, 1) for x in r_ends], wide_from_wider_end_mm=round(body / m_of(Hc, r), 1),
                length_plane_mm=round(L0 * 1e3, 1), width_plane_mm=round(w0 * 1e3, 1), wide_frac=round(float(wide.mean()), 2),
                profile_mm=np.round(wid[:: max(1, len(wid) // 30)] * 1e3, 1).tolist())


# --- the run --------------------------------------------------------------------------------------------------------
def run(root: Path, out: Path) -> Dict:
    files = sorted(glob.glob(str(root / "*.jpg")))
    det = detect_all(files)
    rel = layout(det)
    mk = masks(files, out)
    Wd, Hd = 3072, 4080
    homs = {Path(f).stem[-4:]: mat_homography(det[f], rel) for f in files}

    def cam(key, f):
        K = np.array([[f, 0, Wd / 2], [0, f, Hd / 2], [0, 0, 1.0]])
        R, t = pose_from_h(homs[key][0], K)
        return K, R, t, float((-R.T @ t)[2])

    def fit(key, f, kind=None, fixed=None):
        kind = kind or PHOTOS[key][1]
        K, R, t, Hc = cam(key, f)
        if kind == "profile":
            return dict(Hc=Hc, **profile(mk[key], homs[key][0], Hc))
        p0 = np.array(init_params(kind, mk[key], homs[key][0]), float)
        for i, v in (fixed or {}).items():
            p0[i] = v
        p, rms = fit_model(kind, contour_of(mk[key]), K, R, t, p0, fixed)
        return dict(Hc=Hc, p=[float(x) for x in p], rms_px=round(rms, 2))

    def can_lying(f):
        p = fit("6659", f)["p"]
        return dict(r=p[3], L=p[4])

    def cube(f):
        p = fit("4736", f, fixed={5: 0.056})["p"]
        return dict(a=max(p[3], p[4]), b=min(p[3], p[4]))

    # 1. the focal length: the f at which the known items come out their size
    grid = list(np.arange(2300, 4101, 100))
    cal = {"6659": [], "4736": []}
    for f in grid:
        for key, fn, want in (("6659", can_lying, dict(r=0.0331, L=0.122)), ("4736", cube, dict(a=0.056, b=0.056))):
            got = fn(f)
            cal[key].append(dict(f=float(f), err_mm={k: round((got[k] - want[k]) * 1e3, 2) for k in want},
                                 got_mm={k: round(got[k] * 1e3, 2) for k in want}))
    best = {}
    for key, rows in cal.items():
        sse = np.array([sum(v ** 2 for v in r["err_mm"].values()) for r in rows])
        i = int(np.argmin(sse))
        j0, j1 = max(0, i - 3), min(len(rows), i + 4)
        cf = np.polyfit([rows[j]["f"] for j in range(j0, j1)], sse[j0:j1], 2)
        best[key] = float(np.clip(-cf[1] / (2 * cf[0]), grid[0], grid[-1])) if cf[0] > 0 else float(rows[i]["f"])
    f0 = float(np.mean(list(best.values())))
    f_lo, f_hi = min(best.values()), max(best.values())
    half = max(150.0, (f_hi - f_lo) / 2)
    fs = dict(f=f0, f_lo=f0 - half, f_hi=f0 + half)
    print(f"focal from the known items: {best} -> {f0:.0f} px; sizes also at {f0 - half:.0f} and {f0 + half:.0f}")

    # 2. every item, at the three focal lengths
    def measure(f):
        o = {}
        o["coke can lying"] = can_lying(f)
        o["rubiks cube"] = cube(f)
        o["coke can standing"] = dict(r=fit("4012", f, fixed={3: 0.113})["p"][2])  # the body's top edge ~113 mm up
        o["yellow ball"] = dict(r=fit("1910", f)["p"][2])
        cupl = fit("1912", f, kind="profile")  # lying: the lip is 1-2 mm of the length, a frustum fit takes the body
        r1 = max(cupl["end_max_diameters_mm"]) / 2e3
        r2, L = min(cupl["end_diameters_mm"]) / 2e3, cupl["length_mm"] / 1e3
        cupu = fit("1911", f, fixed={3: r2, 4: L})["p"]
        o["paper cup"] = dict(r_top=r1, r_below_lip=max(cupl["end_diameters_mm"]) / 2e3, r_bot=r2, h=L, r_top_standing=cupu[2])
        bl = fit("1919", f)
        bs = fit("1918", f, fixed={3: bl["wide_from_wider_end_mm"] / 1e3})["p"]
        o["clear bottle"] = dict(r=bl["diameter_mm"] / 2e3, h=bl["length_mm"] / 1e3, shoulder=bl["wide_from_wider_end_mm"] / 1e3,
                                 r_standing=bs[2])
        fl = fit("1920", f)
        fu = fit("1921", f, fixed={3: fl["length_mm"] / 1e3})["p"]
        o["flashlight"] = dict(r_head=fl["diameter_mm"] / 2e3, r_body=min(fl["end_diameters_mm"]) / 2e3, L=fl["length_mm"] / 1e3,
                               r_head_standing=fu[2])
        sc = fit("1913", f)
        o["long screw"] = dict(L=sc["length_mm"] / 1e3, r=sc["diameter_mm"] / 2e3, r_ends=[x / 2e3 for x in sc["end_diameters_mm"]])
        # the sock bundle: a roll lying (1914: its length and diameter) and on its end (1915: its cross-section,
        # whose outline is at the roll's length up)
        sl = fit("1914", f, kind="profile")
        se = fit("1915", f, kind="box", fixed={5: sl["length_mm"] / 1e3})["p"]
        o["black sock"] = dict(L=sl["length_mm"] / 1e3, D_lying=sl["diameter_mm"] / 1e3, end=[max(se[3], se[4]), min(se[3], se[4])])
        # the cardboard box: two faces; iterate the hidden side
        z1, z2 = 0.05, 0.05
        for _ in range(3):
            b1 = fit("1916", f, fixed={5: z1})["p"]
            b2 = fit("1917", f, fixed={5: z2})["p"]
            d1, d2 = sorted(b1[3:5]), sorted(b2[3:5])
            # the side both faces share is the closest pair; the other side of each face is the other's height
            pairs = [(abs(x - y), i, j) for i, x in enumerate(d1) for j, y in enumerate(d2)]
            _, i, j = min(pairs)
            z2, z1 = d1[1 - i], d2[1 - j]
        o["cardboard box"] = dict(sides=sorted([0.5 * (d1[i] + d2[j]), d1[1 - i], d2[1 - j]]), shared_pair=[d1[i], d2[j]])
        return o

    meas = {k: measure(f) for k, f in fs.items()}
    lay = {s: dict(x_cm=round(float(T[0, 2]) * 100, 2), y_cm=round(float(T[1, 2]) * 100, 2),
                   rot_deg=round(math.degrees(math.atan2(T[1, 0], T[0, 0])), 2)) for s, T in rel.items()}

    def mm(v):
        return [round(x * 1e3, 1) for x in v] if isinstance(v, list) else round(v * 1e3, 1)

    table = {item: {q: dict(mm=mm(meas["f"][item][q]), lo=mm(meas["f_lo"][item][q]), hi=mm(meas["f_hi"][item][q]))
                    for q in meas["f"][item]} for item in meas["f"]}
    for item, qs in table.items():
        print(f"{item:20s} " + "  ".join(f"{q} {v['mm']} [{v['lo']}..{v['hi']}]" for q, v in qs.items()))
    return dict(f_px=round(f0, 1), f_by_item={k: round(v, 1) for k, v in best.items()}, f_used=fs, focal_grid=cal,
                sizes_mm=table, homography_rms_px={k: round(v[1], 2) for k, v in homs.items()}, layout_in_A=lay,
                camera_height_m={k: round(cam(k, f0)[3], 3) for k in homs})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = run(Path(a.root), out)
    (out / "photos.json").write_text(json.dumps(res, indent=1, default=float))
    print(out / "photos.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
