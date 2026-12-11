"""The head camera against the printed mat: is the depth's scale right, are the colour intrinsics right, and does the
table really tilt? Colour alone (the markers, PnP) against the registered depth, on every frame of a mat capture.

    P=.venv/bin/python
    $P scripts/mat_depth_check.py data/robot/capture_1211 --mat out/capture_1211/key/mat.json --out out/capture_1211/depth

Needs mat.json from scripts/mat_answer_key.py (the views, the mat model). Writes depth.json (+ prints a summary).

depth  Each sheet's plane in the depth (RANSAC on the depth points inside its markers' outline, the colour camera's
       frame, the profile's colour intrinsics and lens: the eyes' reading) against its plane from PnP:
       - range ratio: depth / PnP along each marker centre's ray (> 1: depth reads further)
       - spacing: the marker centres put on the depth plane (their colour pixel's ray), distances between them against
         the print. A depth scale error (1 + s) stretches every direction; a focal error (true f = k x the profile's)
         stretches only across the image. Fit (k, s) on the spacings; PnP with a wrong focal reads range / k, so the
         range ratio should come out (1 + s) k.
       - colour-only focal: cv2.calibrateCamera on the sheets (each sheet in each view a planar target; principal
         point and lens fixed to the profile's), straight ahead and the two side looks.
tilt   The mat's plane in the robot frame from colour (PnP + the head chain) per head yaw, against the depth's (the
       eyes' reading, with the head calibration) and the floor; the part of the tilt that turns with the head yaw is
       the camera chain's, not the table's.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

PLANE_TOL = 0.003  # m: RANSAC inlier distance for the paper's plane in depth
SHRINK = 0.85  # the depth region: the sheet's marker-centre outline shrunk about its centre (keeps off its edges)


def _cam(profile: str = "agibot_g2_omnipicker"):
    from roplay.perception.eyes.scene import _Robot

    R = _Robot.get(profile)
    cc = R.P.cameras["head_color"]
    fx, fy, cx, cy = cc.intrinsics
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    return R, cc, K, np.asarray(cc.distortion, float)


def rays(uv: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """(N, 3) z = 1 rays of pixels, lens undone (OpenCV's model, as the profile's)."""
    from roplay.perception.camera import undistort  # the eyes' own (iterative) inverse of the lens

    uv = np.asarray(uv, float).reshape(-1, 2)
    xy = np.c_[(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1]]
    xy = undistort(xy, tuple(dist))
    return np.c_[xy, np.ones(len(xy))]


def ransac_plane(P: np.ndarray, tol: float = PLANE_TOL, iters: int = 300, seed: int = 0) -> Optional[Tuple[np.ndarray, float, np.ndarray]]:
    """(n, d, inliers) with n . p = d, n towards the camera's -z side flipped to z < 0 (camera frame) -- least squares
    on the inliers after RANSAC."""
    if len(P) < 50:
        return None
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs(P @ n - n @ a) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    Q = P[best]
    c = Q.mean(0)
    n = np.linalg.svd(Q - c)[2][2]
    if n[2] > 0:
        n = -n
    inl = np.abs((P - c) @ n) < tol
    Q = P[inl]
    c = Q.mean(0)
    n = np.linalg.svd(Q - c)[2][2]
    if n[2] > 0:
        n = -n
    return n, float(n @ c), inl


def diag_centre(c4: np.ndarray) -> np.ndarray:
    """A marker's centre in the image: where its diagonals cross (perspective-correct, unlike the corners' mean)."""
    p1, p2, p3, p4 = c4
    A = np.array([p3 - p1, -(p4 - p2)]).T
    t = np.linalg.solve(A, p2 - p1)[0]
    return p1 + t * (p3 - p1)


def sheet_measure(found: Dict[int, np.ndarray], depth_m: np.ndarray, K, dist, sheet: str) -> Optional[Dict]:
    """One sheet in one frame: PnP pose, depth plane, marker centres (pixels, PnP points, rays)."""
    import cv2

    from mat_answer_key import fit_sheet, sheet_obs

    from roplay.perception import fiducial_mat as M

    obs = sheet_obs(found, sheet)
    if len(obs) < 4:
        return None
    fit = fit_sheet(obs, K, dist, min_markers=4)
    if fit is None:
        return None
    rv = cv2.Rodrigues(fit["R"])[0]
    kept = []
    for o, i in obs:
        pr = cv2.projectPoints(o, rv, fit["t"], K, dist)[0].reshape(-1, 2)
        if np.sqrt(np.mean(np.sum((pr - i) ** 2, 1))) < 2.0:
            kept.append((o, i))
    mids = [mid for mid in M.marker_ids(sheet) if mid in found]
    centres_sheet = {mid: c for mid, c in zip(M.marker_ids(sheet), M.marker_centres())}
    # keep the markers the fit kept: reproject and drop the far ones
    uv_c, P_pnp, xy_s = [], [], []
    for mid in mids:
        cx, cy = centres_sheet[mid]
        p = fit["R"] @ np.array([cx, cy, 0.0]) + fit["t"]
        pr = cv2.projectPoints(p[None], np.zeros(3), np.zeros(3), K, dist)[0].reshape(2)
        c = diag_centre(found[mid])
        if np.linalg.norm(pr - c) > 2.0:
            continue
        uv_c.append(c)
        P_pnp.append(p)
        xy_s.append((cx, cy))
    if len(uv_c) < 4:
        return None
    uv_c, P_pnp, xy_s = np.array(uv_c), np.array(P_pnp), np.array(xy_s)
    # the depth region: the outline of all 8 marker centres (from the pose), shrunk
    allc = np.array([fit["R"] @ np.array([x, y, 0.0]) + fit["t"] for x, y in M.marker_centres()])
    poly = cv2.projectPoints(allc, np.zeros(3), np.zeros(3), K, dist)[0].reshape(-1, 2)
    hull = cv2.convexHull(poly.astype(np.float32)).reshape(-1, 2)
    hull = hull.mean(0) + SHRINK * (hull - hull.mean(0))
    mask = np.zeros(depth_m.shape, np.uint8)
    cv2.fillPoly(mask, [np.round(hull).astype(np.int32)], 1)
    v, u = np.nonzero(mask & (depth_m > 0))
    if len(u) < 200:
        return None
    r = rays(np.c_[u, v], K, dist)
    P = r * depth_m[v, u][:, None]
    pl = ransac_plane(P)
    if pl is None:
        return None
    n, d, inl = pl
    # the PnP plane (camera frame)
    n_p = fit["R"][:, 2] * (-1 if fit["R"][2, 2] > 0 else 1)
    d_p = float(n_p @ fit["t"])
    rc = rays(uv_c, K, dist)
    lam_d = d / (rc @ n)  # depth plane hit, per marker ray (z of the hit, rays have z = 1)
    P_d = rc * lam_d[:, None]
    return dict(sheet=sheet, obs_kept=kept, n_markers=len(uv_c), rms_px=fit["rms_px"], uv=uv_c, xy_sheet=xy_s, P_pnp=P_pnp, P_depth=P_d,
                rays=rc, plane_depth=(n, d), plane_pnp=(n_p, d_p), inlier_frac=float(inl.mean()),
                plane_rms_mm=float(np.sqrt(np.mean(((P[inl] @ n) - d) ** 2)) * 1e3), n_depth=int(inl.sum()),
                angle_deg=float(np.degrees(np.arccos(min(1.0, abs(n @ n_p))))),
                range_m=float(np.linalg.norm(P_pnp.mean(0))))


def spacing_fit(meas: List[Dict]) -> Dict:
    """Fit (k, s) to the marker spacings on the depth planes: the true point is the depth-plane hit of the ray
    (x/k, y/k, 1), shrunk by 1/(1+s). Also k alone (s = 0) and s alone (k = 1)."""
    from scipy.optimize import least_squares

    pairs = []
    for m in meas:
        n, d = m["plane_depth"]
        for i in range(len(m["uv"])):
            for j in range(i + 1, len(m["uv"])):
                L = float(np.linalg.norm(m["xy_sheet"][i] - m["xy_sheet"][j]))
                pairs.append((m["rays"][i], m["rays"][j], n, d, L))
    ri = np.array([p[0] for p in pairs])
    rj = np.array([p[1] for p in pairs])
    N = np.array([p[2] for p in pairs])
    D = np.array([p[3] for p in pairs])
    L = np.array([p[4] for p in pairs])

    def model(k, s):
        def hit(r):
            q = np.c_[r[:, :2] / k, np.ones(len(r))]
            return q * (D / np.sum(q * N, 1))[:, None]
        return np.linalg.norm(hit(ri) - hit(rj), axis=1) / (1 + s)

    out = {}
    for name, free in (("k_and_s", (True, True)), ("k_only", (True, False)), ("s_only", (False, True))):
        x0 = [1.0, 0.0]

        def res(x):
            k = x[0] if free[0] else 1.0
            s = x[-1] if free[1] else 0.0
            return (model(k, s) - L) * 1e3

        n_free = sum(free)
        sol = least_squares(lambda z: res([z[0], z[-1]] if n_free == 2 else ([z[0], 0.0] if free[0] else [1.0, z[0]])),
                            x0[:n_free] if n_free == 2 else ([1.0] if free[0] else [0.0]))
        z = sol.x
        k = z[0] if free[0] else 1.0
        s = z[-1] if free[1] else 0.0
        J = sol.jac
        dof = max(1, len(L) - n_free)
        sig2 = float(np.sum(sol.fun ** 2) / dof)
        cov = np.linalg.inv(J.T @ J) * sig2
        se = np.sqrt(np.diag(cov))
        out[name] = dict(k=round(float(k), 5), s=round(float(s), 5), rms_mm=round(float(np.sqrt(np.mean(sol.fun ** 2))), 3),
                         se=[round(float(x), 5) for x in se], n_pairs=len(L))
    rel = model(1.0, 0.0) / L - 1
    out["raw_spacing_ratio_median"] = round(float(np.median(rel)), 5)
    return out


def calib_focal(obs_views: List[Tuple[np.ndarray, np.ndarray]], K: np.ndarray, dist: np.ndarray, size=(640, 400),
                same_f: bool = False) -> Dict:
    """cv2.calibrateCamera over planar targets (one sheet in one view each): fx, fy free (or one f), principal point
    and lens fixed to the profile's."""
    import cv2

    flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | \
        cv2.CALIB_FIX_K3 | cv2.CALIB_FIX_TANGENT_DIST
    if same_f:
        flags |= cv2.CALIB_FIX_ASPECT_RATIO
    O = [o.astype(np.float32) for o, _ in obs_views]
    Im = [i.astype(np.float32) for _, i in obs_views]
    rms, K2, d2, _, _, std_in, _, _ = cv2.calibrateCameraExtended(O, Im, size, K.copy(), dist.copy(), flags=flags)
    return dict(rms_px=round(float(rms), 3), fx=round(float(K2[0, 0]), 2), fy=round(float(K2[1, 1]), 2),
                fx_se=round(float(std_in[0, 0]), 2), fy_se=round(float(std_in[1, 0]), 2),
                kx=round(float(K2[0, 0] / K[0, 0]), 5), ky=round(float(K2[1, 1] / K[1, 1]), 5), n_targets=len(O))


def gap_model_fit(rows: List[Dict]) -> Dict:
    """The depth / PnP range ratio at every marker centre, explained as a small depth-to-colour rotation (omega, camera
    frame, rad) plus a scale (1 + s) and/or a constant depth offset o (m, along the optical axis): the marker's true
    point P (PnP) on its plane (n, d); the depth surface is that plane turned by omega and read (1 + s) Z + o; the
    colour ray through P meets it at range |P| (n . P) / ((R n) . P) (1 + s + o / Z). Three fits: scale, offset, both."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    P = np.concatenate([m["P_pnp"] for m in rows])
    Nn = np.concatenate([np.repeat(m["plane_pnp"][0][None], len(m["P_pnp"]), 0) for m in rows])
    ratio = np.concatenate([np.linalg.norm(m["P_depth"], axis=1) / np.linalg.norm(m["P_pnp"], axis=1) for m in rows])
    Z = P[:, 2]

    def pred(w, s, o):
        Rn = Rotation.from_rotvec(w).apply(Nn)
        return np.sum(Nn * P, 1) / np.sum(Rn * P, 1) * (1 + s + o / Z)

    out = {}
    for name, (fs, fo) in (("rot_scale", (1, 0)), ("rot_offset", (0, 1)), ("rot_scale_offset", (1, 1)), ("rot_only", (0, 0))):
        def res(x):
            w = x[:3]
            s = x[3] if fs else 0.0
            o = x[3 + fs] if fo else 0.0
            return (pred(w, s, o) - ratio) * 1e3

        sol = least_squares(res, np.zeros(3 + fs + fo))
        J = sol.jac
        cov = np.linalg.pinv(J.T @ J) * float(np.sum(sol.fun ** 2) / max(1, len(ratio) - len(sol.x)))
        se = np.sqrt(np.diag(cov))
        x = sol.x
        out[name] = dict(rot_deg=np.round(np.degrees(x[:3]), 3).tolist(), rot_se_deg=np.round(np.degrees(se[:3]), 3).tolist(),
                         s=round(float(x[3]), 5) if fs else 0.0, s_se=round(float(se[3]), 5) if fs else None,
                         o_mm=round(float(x[3 + fs]) * 1e3, 2) if fo else 0.0, o_se_mm=round(float(se[3 + fs]) * 1e3, 2) if fo else None,
                         rms_permille=round(float(np.sqrt(np.mean(sol.fun ** 2))), 3), n=len(ratio))
    return out


def mat_plane_check(root: Path, matj: Dict) -> Dict:
    """The whole mat's plane per view, colour camera frame: from PnP (the joint mat fit) and from the depth (RANSAC on
    the depth inside the four sheets' outlines, the view's frames' median). A rotation about the camera's centre leaves
    a plane's distance alone, so the distance ratio is the depth's scale whatever the depth-to-colour rotation; the
    angle between the normals is that rotation (its component about the normal itself can't be seen on a plane)."""
    import cv2

    from roplay.perception import fiducial_mat as M
    from roplay.perception.eyes.scene import HeadFrames
    from roplay.perception.eyes.selfcal import HeadCalib

    R, cc, K, dist = _cam()
    cal, _ = HeadCalib.for_robot("agibot_g2_omnipicker")
    from roplay.perception.eyes.selfcal import correction

    Cd = correction(cal.depth_t_mm, cal.depth_r_deg)[:3, :3] if cal else np.eye(3)
    model = {s: np.array(T) for s, T in matj["model_T"].items()}
    rows = {}
    for view, v in matj["views"].items():
        T_c, T_rm = np.array(v["T_color"]), np.array(v["T_robot_mat"])
        T_cm = np.linalg.inv(T_c) @ T_rm
        n_p = -T_cm[:3, 2]
        d_p = float(n_p @ T_cm[:3, 3])
        if d_p < 0:
            n_p, d_p = -n_p, -d_p
        deps = [np.load(root / f"{n}_head_depth.npy") for n in v["frames"]]
        dep = HeadFrames(np.zeros((400, 640, 3), np.uint8), deps, {}).depth_median().astype(float) * 1e-3
        mask = np.zeros(dep.shape, np.uint8)
        for s, Tm in model.items():
            allc = np.array([(T_cm @ Tm @ np.array([x, y, 0, 1.0]))[:3] for x, y in M.marker_centres()])
            poly = cv2.projectPoints(allc, np.zeros(3), np.zeros(3), K, dist)[0].reshape(-1, 2)
            if not ((poly[:, 0] > 0) & (poly[:, 0] < 640) & (poly[:, 1] > 0) & (poly[:, 1] < 400)).all():
                continue  # a sheet partly out of the view: skipped
            hull = cv2.convexHull(poly.astype(np.float32)).reshape(-1, 2)
            hull = hull.mean(0) + SHRINK * (hull - hull.mean(0))
            cv2.fillPoly(mask, [np.round(hull).astype(np.int32)], 1)
        vv, uu = np.nonzero(mask & (dep > 0))
        if len(uu) < 500:
            continue
        P = rays(np.c_[uu, vv], K, dist) * dep[vv, uu][:, None]
        pl = ransac_plane(P, iters=500)
        n_d, d_d, inl = pl
        if n_d @ n_p < 0:
            n_d, d_d = -n_d, -d_d
        w = np.degrees(np.cross(n_p, n_d))  # small rotation taking the colour plane's normal to the depth's
        n_dc = Cd @ n_d  # the depth's normal after the head calibration's rotation (what the eyes read)
        w_c = np.degrees(np.cross(n_p, n_dc))
        # the gap along the rays at the sheets' centres, from the planes
        r_mid = rays(np.array([[320.0, 200.0]]), K, dist)[0]
        rows[view] = dict(d_pnp_m=round(d_p, 4), d_depth_m=round(float(d_d), 4), d_ratio=round(float(d_d / d_p), 5),
                          gap_mm=round(float(d_d - d_p) * 1e3, 2), rot_deg_cam=np.round(w, 3).tolist(),
                          angle_deg=round(float(np.degrees(np.arccos(min(1.0, n_d @ n_p)))), 3),
                          rot_deg_cam_after_calib=np.round(w_c, 3).tolist(),
                          angle_after_calib_deg=round(float(np.degrees(np.arccos(min(1.0, n_dc @ n_p)))), 3),
                          n_points=int(inl.sum()), inlier_frac=round(float(inl.mean()), 3),
                          rms_mm=round(float(np.sqrt(np.mean((P[inl] @ n_d - d_d) ** 2)) * 1e3), 2),
                          centre_range_pnp=round(float(d_p / (r_mid @ n_p) * np.linalg.norm(r_mid)), 4))
    ah = [r for k, r in rows.items() if "/" not in k]
    sd = [r for k, r in rows.items() if "/" in k]

    def agg(rs):
        return dict(n=len(rs), d_ratio_mean=round(float(np.mean([r["d_ratio"] for r in rs])), 5),
                    d_ratio_sd=round(float(np.std([r["d_ratio"] for r in rs])), 5),
                    gap_mm_mean=round(float(np.mean([r["gap_mm"] for r in rs])), 2),
                    rot_deg_cam_mean=np.round(np.mean([r["rot_deg_cam"] for r in rs], 0), 3).tolist(),
                    angle_after_calib_mean=round(float(np.mean([r["angle_after_calib_deg"] for r in rs])), 3)) if rs else {}

    return dict(views=rows, ahead=agg(ah), side=agg(sd), calib_depth_r_deg=list(cal.depth_r_deg) if cal else None)


def depth_check(root: Path, matj: Dict) -> Dict:
    import cv2

    from mat_answer_key import _detect

    from roplay.perception import fiducial_mat as M

    R, cc, K, dist = _cam()
    rows, by_view, calib_obs = [], {}, {"ahead": [], "side": []}
    for view, v in matj["views"].items():
        side = "/" in view
        for name in v["frames"]:
            bgr = cv2.imread(str(root / f"{name}_head_color.jpg"))
            depth_m = np.load(root / f"{name}_head_depth.npy").astype(float) * 1e-3
            found = _detect(bgr)
            for s in M.SHEETS:
                m = sheet_measure(found, depth_m, K, dist, s)
                if m is None:
                    continue
                m.update(view=view, frame=name, side=side)
                rows.append(m)
                obs = m["obs_kept"]
                if len(obs) >= 4:
                    calib_obs["side" if side else "ahead"].append(
                        (np.concatenate([o[0] for o in obs]), np.concatenate([o[1] for o in obs])))
    # range ratios
    for m in rows:
        rd = np.linalg.norm(m["P_depth"], axis=1)
        rp = np.linalg.norm(m["P_pnp"], axis=1)
        m["ratio"] = rd / rp
        m["gap_mm"] = (rd - rp) * 1e3

    def summ(sel):
        r = np.concatenate([m["ratio"] for m in sel]) if sel else np.array([])
        g = np.concatenate([m["gap_mm"] for m in sel]) if sel else np.array([])
        rg = np.concatenate([np.linalg.norm(m["P_pnp"], axis=1) for m in sel]) if sel else np.array([])
        if not len(r):
            return {}
        A = np.c_[np.ones(len(rg)), rg]
        off, slope = np.linalg.lstsq(A, g, rcond=None)[0]  # gap = off + slope * range: a scale is all slope
        return dict(n=len(r), ratio_median=round(float(np.median(r)), 5), gap_mm_median=round(float(np.median(g)), 2),
                    range_m=[round(float(rg.min()), 3), round(float(rg.max()), 3)],
                    gap_line=dict(offset_mm=round(float(off), 2), per_m_mm=round(float(slope), 2)),
                    plane_angle_deg_median=round(float(np.median([m["angle_deg"] for m in sel])), 3),
                    depth_plane_rms_mm=round(float(np.median([m["plane_rms_mm"] for m in sel])), 2))

    out = dict(all=summ(rows), ahead=summ([m for m in rows if not m["side"]]), side=summ([m for m in rows if m["side"]]),
               by_sheet={s: summ([m for m in rows if m["sheet"] == s and not m["side"]]) for s in M.SHEETS},
               by_side_view={k: summ([m for m in rows if m["view"].endswith(k)]) for k in ("yaw+0.60", "yaw-0.60")})
    out["spacing"] = dict(ahead=spacing_fit([m for m in rows if not m["side"]]), all=spacing_fit(rows))
    out["gap_model"] = dict(ahead=gap_model_fit([m for m in rows if not m["side"]]), all=gap_model_fit(rows))
    out["mat_plane"] = mat_plane_check(root, matj)
    # one sheet per frame is not independent of the next frame's: bootstrap over views (layouts) for the spread
    views = sorted({m["view"] for m in rows})
    rng = np.random.default_rng(1)
    ks, ss = [], []
    for _ in range(30):
        pick = rng.choice(views, len(views))
        sel = [m for vv in pick for m in rows if m["view"] == vv]
        f = spacing_fit(sel)["k_and_s"]
        ks.append(f["k"])
        ss.append(f["s"])
    out["spacing"]["bootstrap_views"] = dict(k_p5_p95=[round(float(np.percentile(ks, 5)), 5), round(float(np.percentile(ks, 95)), 5)],
                                             s_p5_p95=[round(float(np.percentile(ss, 5)), 5), round(float(np.percentile(ss, 95)), 5)])
    out["colour_focal"] = dict(ahead=calib_focal(calib_obs["ahead"], K, dist),
                               all=calib_focal(calib_obs["ahead"] + calib_obs["side"], K, dist),
                               all_same_f=calib_focal(calib_obs["ahead"] + calib_obs["side"], K, dist, same_f=True))
    # one shared-f bootstrap over targets for its spread
    allo = calib_obs["ahead"] + calib_obs["side"]
    fs = []
    for _ in range(20):
        idx = rng.choice(len(allo), len(allo))
        fs.append(calib_focal([allo[i] for i in idx], K, dist, same_f=True)["kx"])
    out["colour_focal"]["all_same_f"]["k_p5_p95"] = [round(float(np.percentile(fs, 5)), 5), round(float(np.percentile(fs, 95)), 5)]
    return out


def tilt_check(root: Path, matj: Dict) -> Dict:
    """The mat's plane in the robot frame: colour (PnP through the chain) per view, the depth's (the eyes' reading,
    head calibration on, and the profile's), the floor, and a fit of the colour normals over head yaw:
    n(yaw) = t + Rz(yaw) e (small angles): t the part fixed in the robot frame (the table, plus any chain error
    before the head's yaw joint), e the part that turns with the head (a camera mount / head pitch-roll error)."""
    import cv2

    from roplay.perception.eyes.scene import build_scene, load_head_frames
    from roplay.perception.eyes.selfcal import HeadCalib

    out = dict(views={})
    yaws, ns = [], []
    for view, v in matj["views"].items():
        n = np.array(v["normal"])
        name = v["frames"][0]
        fr = load_head_frames(root / name)
        yaw = float(fr.joints.get("idx11_head_joint1", 0.0))
        yaws.append(yaw)
        ns.append(n[:2])
        row = dict(head_yaw=round(yaw, 3), colour_tilt_deg=v["tilt_deg"], colour_downhill_deg=v["downhill_deg"],
                   colour_n_xy=np.round(n[:2], 5).tolist())
        if view in ("L03", "L08", "L03/yaw+0.60", "L03/yaw-0.60", "L08/yaw+0.60", "L08/yaw-0.60", "L01", "L10"):
            for tag, cal in (("calib", None), ("profile", HeadCalib())):
                sv = build_scene(fr, calib=cal, geometry_only=False)
                h = sv.health
                w = sv.work_surface
                fl = [s for s in sv.surfaces if s.label == "floor"]
                row[f"depth_{tag}"] = dict(
                    table_tilt_deg=h.get("table_tilt_deg"), table_n_xy=np.round(w.normal[:2], 5).tolist() if w is not None else None,
                    floor_tilt_deg=h.get("floor_tilt_deg"), floor_height_mm=h.get("floor_height_mm"),
                    floor_n_xy=np.round(max(fl, key=lambda x: x.n_points).normal[:2], 5).tolist() if fl else None,
                    table_height=round(float(w.height), 4) if w is not None else None)
        out["views"][view] = row
    # n(yaw) = t + Rz(yaw) e
    A, b = [], []
    for yaw, nxy in zip(yaws, ns):
        c, s = math.cos(yaw), math.sin(yaw)
        A += [[1, 0, c, -s], [0, 1, s, c]]
        b += list(nxy)
    x, res, *_ = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)
    t, e = x[:2], x[2:]
    pred = np.array(A) @ x
    out["yaw_fit"] = dict(fixed_tilt_deg=round(math.degrees(math.asin(min(1, np.linalg.norm(t)))), 3),
                          fixed_downhill_deg=round(math.degrees(math.atan2(t[1], t[0])), 1),
                          turning_tilt_deg=round(math.degrees(math.asin(min(1, np.linalg.norm(e)))), 3),
                          turning_downhill_deg_at_yaw0=round(math.degrees(math.atan2(e[1], e[0])), 1),
                          t=np.round(t, 5).tolist(), e=np.round(e, 5).tolist(),
                          rms_deg=round(math.degrees(float(np.sqrt(np.mean((pred - np.array(b)) ** 2)))), 3), n_views=len(yaws))
    out["mount_fit"] = mount_fit(matj)
    return out


def mount_fit(matj: Dict) -> Dict:
    """One fixed correction C of the head colour camera's mount (T_color' = T_color C: a rotation, then rotation +
    translation) that makes the mat land in the same place from every head yaw (it doesn't move): the mat's corners
    (its four sheets' outer marker centres) in the robot frame, per view, against their mean over views. Shows how much
    of the side looks' disagreement a mount error explains (the head calibration was fitted at one head pose only)."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    from roplay.perception import fiducial_mat as M

    model = {s: np.array(T) for s, T in matj["model_T"].items()}
    pts_mat = np.array([(Tm @ np.array([x, y, 0, 1.0]))[:3] for Tm in model.values() for x, y in M.marker_centres()[:4]])
    views = [(np.array(v["T_color"]), np.linalg.inv(np.array(v["T_color"])) @ np.array(v["T_robot_mat"]), k)
             for k, v in matj["views"].items()]

    def place(x):
        C = np.eye(4)
        C[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix()
        if len(x) > 3:
            C[:3, 3] = x[3:]
        return np.array([(Tc @ C @ Tcm @ np.c_[pts_mat, np.ones(len(pts_mat))].T).T[:, :3] for Tc, Tcm, _ in views])

    def spread(P):
        return P - P.mean(0, keepdims=True)

    def side_off(P):  # the mean offset of the side views' mat from the straight-ahead views'
        ah = np.array([i for i, (_, _, k) in enumerate(views) if "/" not in k])
        out = {}
        for tag in ("yaw+0.60", "yaw-0.60"):
            sd = np.array([i for i, (_, _, k) in enumerate(views) if k.endswith(tag)])
            out[tag] = np.round((P[sd].mean(0) - P[ah].mean(0)).mean(0) * 1e3, 1).tolist()
        return out

    P0 = place(np.zeros(3))
    res = dict(before=dict(rms_mm=round(float(np.sqrt(np.mean(spread(P0) ** 2)) * 1e3 * math.sqrt(3)), 2),
                           side_minus_ahead_mm=side_off(P0)))
    for name, n in (("rotation", 3), ("rotation_translation", 6)):
        # a turn about the head's yaw axis moves the mat the same from every view (can't be seen): a small ridge
        # (1 mm per 1 deg / 10 mm) picks the smallest correction that fits
        sol = least_squares(lambda x: np.r_[spread(place(x)).ravel() * 1e3, np.degrees(x[:3]), x[3:] * 1e2], np.zeros(n))
        P = place(sol.x)
        res[name] = dict(rot_deg=np.round(np.degrees(sol.x[:3]), 3).tolist(),
                         t_mm=np.round(sol.x[3:] * 1e3, 1).tolist() if n > 3 else None,
                         rms_mm=round(float(np.sqrt(np.mean(spread(P) ** 2)) * 1e3 * math.sqrt(3)), 2),
                         side_minus_ahead_mm=side_off(P))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--mat", required=True, help="mat.json from scripts/mat_answer_key.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="depth,tilt")
    a = ap.parse_args(argv)
    root, matj = Path(a.root), json.loads(Path(a.mat).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    if "depth" in a.only:
        res["depth"] = depth_check(root, matj)
        print(json.dumps(res["depth"], indent=1))
    if "tilt" in a.only:
        res["tilt"] = tilt_check(root, matj)
        print(json.dumps(res["tilt"], indent=1))
    old = json.loads((out / "depth.json").read_text()) if (out / "depth.json").exists() else {}
    old.update(res)
    (out / "depth.json").write_text(json.dumps(old, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
