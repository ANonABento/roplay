"""The head stereo's left / right registration, measured on the still scene (12-17, pp8).

The GDK gives each camera's lens (8-term rational model) and the TF gives the two mounts. On robot 1 the static
scene's left / right rays, with those, still missed each other by ~6 px (median; 2.7 px at the image centre, 10.7 px at
the edges) -- a few mrad of mount rotation, which is what the ball's ray-gap gate (2 px + a share of the blob) sees.

`registration(pairs, calib)`: ORB matches of the still scene in a few stereo pairs (fundamental-matrix RANSAC), the rays'
gap in px (at the point's depth, fx-scaled); `refine_right_mount` fits the right camera's mount rotation about its own x
and z axes (rows and roll: what moves the epipolar lines) and leaves the rotation about its y axis alone (it trades with
depth: disparity -- the still scene can't tell it from the range, so the TF's value stays). 12-17 recording: 5.9 ->
1.3 px median, depths unchanged (1.74 -> 1.67 m median). Run by `play_rally_robot.py check` (setup time, ~1 s; nothing
in the ball path), which saves the refined mounts in stereo_calib.json and the TF's as `extrinsics_tf`."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.rally.stereo import StereoRig, _rays, pose, quat_xyzw_to_R

RIGHT_KEY = "kHeadRightStereoToHeadLink3"
LEFT_KEY = "kHeadLeftStereoToHeadLink3"
BASELINE_FILE = Path(__file__).resolve().parents[2] / "configs" / "robots" / "agibot_g2_omnipicker_stereo_baseline.yaml"
ORB_FEATURES = 3000
RANSAC_PX = 3.0
GAP_CLIP_PX = 30.0  # a match this far off is a wrong one: its pull is capped in the fit
MIN_MATCHES = 200
SCALE_AGREE_M = 0.01  # free vs held baseline within 1 cm ...
SCALE_YAW_MAX = 0.010  # ... and the free yaw within 10 mrad; else the depths must spread SCALE_DEPTH_SPREAD-fold
SCALE_DEPTH_SPREAD = 2.0  # p90 / p10 of the known depths (12-17 table top: 0.8-2.8 m)
MIN_DEPTH_POINTS = 30  # matches with a metric depth for the baseline (a median ratio: 30 already pins it to ~1 %)


def _grey(img) -> np.ndarray:
    import cv2

    if isinstance(img, (bytes, bytearray)):
        return cv2.imdecode(np.frombuffer(img, np.uint8), cv2.IMREAD_GRAYSCALE)
    a = np.asarray(img)
    return cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) if a.ndim == 3 else a


def matches(pairs: Sequence[Tuple[object, object]]) -> Tuple[np.ndarray, np.ndarray]:
    """Still-scene correspondences (full-res px) from (left, right) images (JPEG bytes or arrays)."""
    import cv2

    orb = cv2.ORB_create(ORB_FEATURES)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    UL, UR = [], []
    for lb, rb in pairs:
        L, R = _grey(lb), _grey(rb)
        kl, dl = orb.detectAndCompute(L, None)
        kr, dr = orb.detectAndCompute(R, None)
        if dl is None or dr is None:
            continue
        ms = bf.match(dl, dr)
        if len(ms) < 16:
            continue
        pl = np.float32([kl[m.queryIdx].pt for m in ms])
        pr = np.float32([kr[m.trainIdx].pt for m in ms])
        _, inl = cv2.findFundamentalMat(pl, pr, cv2.FM_RANSAC, RANSAC_PX, 0.999)
        if inl is None:
            continue
        k = inl.ravel() == 1
        UL.append(pl[k])
        UR.append(pr[k])
    if not UL:
        return np.zeros((0, 2)), np.zeros((0, 2))
    return np.vstack(UL).astype(float), np.vstack(UR).astype(float)


def _gaps(rig: StereoRig, ul: np.ndarray, ur: np.ndarray, rot: np.ndarray = np.zeros(3)) -> Tuple[np.ndarray, np.ndarray]:
    """Ray gaps (px at the point's depth) and depths (m), with the right camera turned by `rot` (rotvec, its frame)."""
    from scipy.spatial.transform import Rotation

    T = rig.T_lr
    Rlr = T[:3, :3] @ Rotation.from_rotvec(rot).as_matrix()
    o = T[:3, 3]
    a, b = _rays(rig.left, ul), _rays(rig.right, ur) @ Rlr.T
    n = np.cross(a, b)
    nn = np.maximum(np.linalg.norm(n, axis=1), 1e-12)
    g = np.abs(n @ o) / nn
    z = np.linalg.norm(np.cross(o, b), axis=1) / nn * a[:, 2]
    return g / np.maximum(z, 0.2) * rig.left.fx, z


def registration(calib: Dict, ul: np.ndarray, ur: np.ndarray) -> Dict:
    rig = StereoRig.from_robot(calib["intrinsics"], calib["extrinsics"])
    g, z = _gaps(rig, ul, ur)
    return {"matches": int(len(ul)), "gap_px_p50": round(float(np.median(g)), 2) if len(g) else None,
            "gap_px_p90": round(float(np.percentile(g, 90)), 2) if len(g) else None,
            "depth_m_p50": round(float(np.median(z)), 2) if len(z) else None}


def refine_right_mount(calib: Dict, ul: np.ndarray, ur: np.ndarray) -> Tuple[Dict, Dict]:
    """(calib with the right mount turned about its x / z axes to close the still scene's ray gaps, report). Fewer
    than MIN_MATCHES matches: the calib unchanged (report says why)."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    before = registration(calib, ul, ur)
    if len(ul) < MIN_MATCHES:
        return calib, {"before": before, "refined": False, "why": f"{len(ul)} still-scene matches < {MIN_MATCHES}"}
    rig = StereoRig.from_robot(calib["intrinsics"], calib["extrinsics"])
    sub = np.random.default_rng(0).choice(len(ul), min(len(ul), 3000), replace=False)
    fit = least_squares(lambda x: np.minimum(_gaps(rig, ul[sub], ur[sub], np.array([x[0], 0.0, x[1]]))[0], GAP_CLIP_PX),
                        np.zeros(2), x_scale=1e-3)
    rot = np.array([fit.x[0], 0.0, fit.x[1]])
    out = copy.deepcopy(calib)
    m = calib["extrinsics"][RIGHT_KEY]
    Tr = pose(quat_xyzw_to_R(m["q_xyzw"]), m["t"])
    Rn = Tr[:3, :3] @ Rotation.from_rotvec(rot).as_matrix()
    out["extrinsics"] = dict(calib["extrinsics"], **{RIGHT_KEY: {"t": list(m["t"]), "q_xyzw": Rotation.from_matrix(Rn).as_quat().tolist()}})
    out["extrinsics_tf"] = calib["extrinsics"]
    after = registration(out, ul, ur)
    rep = {"before": before, "after": after, "refined": True, "right_rot_mrad": [round(float(v) * 1e3, 2) for v in rot]}
    out["registration"] = rep
    return out, rep


def metric_depths(calib: Dict, ul: np.ndarray, T_left_base: np.ndarray, pts_base: np.ndarray,
                  max_px: float = 2.0) -> np.ndarray:
    """Each left pixel's depth (left camera z, m) from an independent metric sensor's points (base frame, e.g. the head
    depth camera): the nearest of the points projected into the left image within max_px; NaN where none."""
    from scipy.spatial import cKDTree

    rig = StereoRig.from_robot(calib["intrinsics"], calib["extrinsics"])
    q = (np.linalg.inv(T_left_base) @ np.c_[pts_base, np.ones(len(pts_base))].T).T[:, :3]
    q = q[q[:, 2] > 0.2]
    if len(q) == 0 or len(ul) == 0:
        return np.full(len(ul), np.nan)
    uv = rig.left.project(q)
    d, i = cKDTree(uv).query(ul, distance_upper_bound=max_px)
    out = np.full(len(ul), np.nan)
    k = np.isfinite(d)
    out[k] = q[i[k], 2]
    return out


def fit_baseline(calib: Dict, ul: np.ndarray, ur: np.ndarray, z_true: np.ndarray) -> Tuple[Dict, Dict]:
    """The stereo's metric scale from points of known depth: measured disparity = f b / z + f theta, b the effective
    baseline, theta the right camera's yaw (a disparity offset). Applied: b alone (median of disparity x depth / f; the
    free b + theta fit is reported, it needs depths spread widely), the right mount moved along the left-right line.
    12-17 table top (head depth fit, depths 0.8-2.8 m): the disparity excess over the TF's 6.04 cm is 46 px at 0.9 m
    and 15 px at 2.7 m -- a baseline (10.27 cm, yaw 0, predicts 46 / 15 px), not a yaw (a constant); free fit 10.74 cm
    (10.45-11.05), yaw -5.1 mrad (-8.3..-2.2).
    Refused (calib unchanged) when the two fits disagree -- free baseline more than SCALE_AGREE_M from the held one, or
    the free yaw beyond SCALE_YAW_MAX -- and the depths don't spread SCALE_DEPTH_SPREAD-fold (p90 / p10): over a narrow
    depth band a baseline and a yaw make the same disparities (12-17 check room, depths ~1.8-2.1 m: held 10.42 cm,
    free 5.59 cm + 23.8 mrad)."""
    rig = StereoRig.from_robot(calib["intrinsics"], calib["extrinsics"])
    k = np.isfinite(z_true) & (z_true > 0.3)
    if k.sum() < MIN_DEPTH_POINTS:
        return calib, {"scaled": False, "why": f"{int(k.sum())} points of known depth < {MIN_DEPTH_POINTS}"}
    ul, ur, z = ul[k], ur[k], z_true[k]
    dl, dr = _rays(rig.left, ul), _rays(rig.right, ur)
    # disparity along the baseline, in the left camera's normalised x (rays turned into the left frame)
    drl = dr @ rig.T_lr[:3, :3].T
    meas = rig.left.fx * (dl[:, 0] / dl[:, 2] - drl[:, 0] / drl[:, 2])
    A = np.c_[rig.left.fx / z, np.full(len(z), rig.left.fx)]
    free = np.linalg.lstsq(A, meas, rcond=None)[0]  # with the yaw: ill-conditioned unless the depths spread widely
    rng = np.random.default_rng(0)
    draws = [rng.choice(len(z), len(z)) for _ in range(200)]
    # applied: the baseline alone (the yaw stays the TF's / the registration's): a robust ratio fit
    sol = np.array([float(np.median(meas * z / rig.left.fx)), 0.0])
    bs = np.array([[float(np.median(meas[i] * z[i] / rig.left.fx)), 0.0] for i in draws])
    b0 = rig.baseline
    spread = float(np.percentile(z, 90) / max(np.percentile(z, 10), 1e-6))
    agree = abs(free[0] - sol[0]) <= SCALE_AGREE_M and abs(free[1]) <= SCALE_YAW_MAX
    diag = {"baseline_tf_cm": round(b0 * 100, 2), "held_baseline_cm": round(float(sol[0]) * 100, 2),
            "free_fit": {"baseline_cm": round(float(free[0]) * 100, 2), "yaw_mrad": round(float(free[1]) * 1e3, 2)},
            "depth_spread": round(spread, 2)}
    if not agree and spread < SCALE_DEPTH_SPREAD:
        return calib, {"scaled": False, "points": int(len(z)), **diag,
                       "why": f"baseline vs yaw ambiguous: the fits disagree and the depths spread only {spread:.2f}x "
                              f"(< {SCALE_DEPTH_SPREAD}): look at a scene with near and far things"}
    if not agree:  # wide depths: the free fit decides (its yaw reported, not applied)
        sol = np.array([float(free[0]), 0.0])
        bs = np.array([np.linalg.lstsq(A[i], meas[i], rcond=None)[0] for i in draws])
    out = copy.deepcopy(calib)
    mL = calib["extrinsics"]["kHeadLeftStereoToHeadLink3"]
    mR = calib["extrinsics"][RIGHT_KEY]
    tl, tr = np.array(mL["t"], float), np.array(mR["t"], float)
    out["extrinsics"] = dict(calib["extrinsics"], **{RIGHT_KEY: {"t": (tl + (tr - tl) * sol[0] / b0).tolist(), "q_xyzw": mR["q_xyzw"]}})
    out.setdefault("extrinsics_tf", calib.get("extrinsics_tf", calib["extrinsics"]))
    rep = {"scaled": True, "points": int(len(z)), "baseline_tf_cm": round(b0 * 100, 2), "baseline_cm": round(float(sol[0]) * 100, 2),
           "baseline_cm_95": [round(float(np.percentile(bs[:, 0], 2.5)) * 100, 2), round(float(np.percentile(bs[:, 0], 97.5)) * 100, 2)],
           "resid_px_p50": round(float(np.median(np.abs(meas - A @ sol))), 2), **diag,
           "decided_by": "held (fits agree)" if agree else "free fit (wide depths)"}
    out["scale"] = rep
    return out, rep


def stored_baseline(robot: Optional[str] = None) -> Optional[Dict]:
    """The robot's measured head-stereo calibration (BASELINE_FILE, robot = ROPLAY_ROBOT or robot1): {baseline_m,
    yaw_rad (the right camera's yaw, None if not stored), ci95_m, verify_tol_m, verify_tol_yaw_rad, robot} or None."""
    import yaml

    if not BASELINE_FILE.exists():
        return None
    d = yaml.safe_load(BASELINE_FILE.read_text()) or {}
    robot = robot or os.environ.get("ROPLAY_ROBOT", "robot1")
    r = (d.get("robots") or {}).get(robot)
    if not r:
        return None
    return {"robot": robot, "baseline_m": float(r["baseline_m"]), "ci95_m": r.get("ci95_m"),
            "verify_tol_m": float(d.get("verify_tol_m", 0.005)),
            "yaw_rad": float(r["right_yaw_mrad"]) * 1e-3 if r.get("right_yaw_mrad") is not None else None,
            "verify_tol_yaw_rad": float(d.get("verify_tol_yaw_mrad", 8.0)) * 1e-3}


def apply_stored(calib: Dict, stored: Dict) -> Dict:
    """The robot's stored calibration into a calib: its baseline (apply_baseline) and, if stored, the right camera's
    yaw on top of the mount the calib has (apply_yaw; a calib already carrying right_yaw_rad is re-based on it)."""
    out = apply_baseline(calib, stored["baseline_m"])
    if stored.get("yaw_rad") is not None:
        out = apply_yaw(out, stored["yaw_rad"] - float(calib.get("right_yaw_rad", 0.0)))
    return out


def yaw_residual(calib: Dict, ul: np.ndarray, ur: np.ndarray, z_true: np.ndarray) -> Optional[float]:
    """The disparity offset (rad: px / fx) the calib leaves against points of known depth (median of measured
    disparity / fx - baseline / depth): 0 when its baseline and yaw are right; None with < MIN_DEPTH_POINTS points."""
    rig = StereoRig.from_robot(calib["intrinsics"], calib["extrinsics"])
    k = np.isfinite(z_true) & (z_true > 0.3)
    if k.sum() < MIN_DEPTH_POINTS:
        return None
    dl, dr = _rays(rig.left, ul[k]), _rays(rig.right, ur[k])
    drl = dr @ rig.T_lr[:3, :3].T
    meas = dl[:, 0] / dl[:, 2] - drl[:, 0] / drl[:, 2]
    return float(np.median(meas - rig.baseline / z_true[k]))


def apply_baseline(calib: Dict, baseline_m: float) -> Dict:
    """The calib with the right mount moved along the left-right line to `baseline_m` (the TF's mounts kept as
    extrinsics_tf) and metric_baseline_m set (StereoRig.from_calib: true metres)."""
    out = copy.deepcopy(calib)
    ex = calib["extrinsics"]
    tl, tr = np.array(ex[LEFT_KEY]["t"], float), np.array(ex[RIGHT_KEY]["t"], float)
    b0 = StereoRig.from_robot(calib["intrinsics"], ex).baseline
    out["extrinsics"] = dict(ex, **{RIGHT_KEY: {"t": (tl + (tr - tl) * baseline_m / b0).tolist(), "q_xyzw": ex[RIGHT_KEY]["q_xyzw"]}})
    out.setdefault("extrinsics_tf", calib.get("extrinsics_tf", ex))
    out["metric_baseline_m"] = float(baseline_m)
    return out


def apply_yaw(calib: Dict, yaw_rad: float) -> Dict:
    """The calib with the right mount turned by `yaw_rad` about its own y axis (the image's vertical: what moves the
    disparity, fit_baseline's theta): every disparity drops by fx * yaw_rad. The mount it starts from is kept as
    extrinsics_tf if there is none yet; right_yaw_rad records what was applied."""
    from scipy.spatial.transform import Rotation

    out = copy.deepcopy(calib)
    m = calib["extrinsics"][RIGHT_KEY]
    Rn = quat_xyzw_to_R(m["q_xyzw"]) @ Rotation.from_rotvec([0.0, float(yaw_rad), 0.0]).as_matrix()
    out["extrinsics"] = dict(calib["extrinsics"], **{RIGHT_KEY: {"t": list(m["t"]), "q_xyzw": Rotation.from_matrix(Rn).as_quat().tolist()}})
    out.setdefault("extrinsics_tf", calib.get("extrinsics_tf", calib["extrinsics"]))
    out["right_yaw_rad"] = float(calib.get("right_yaw_rad", 0.0)) + float(yaw_rad)
    return out


def grab_pairs(cam, g, n: int = 6, gap_s: float = 0.3) -> List[Tuple[bytes, bytes]]:
    """n stereo pairs from the GDK (left newest, right nearest it), gap_s apart."""
    import time

    L, R = g.CameraType.kHeadStereoLeft, g.CameraType.kHeadStereoRight
    out = []
    for _ in range(n * 10):
        try:
            left = cam.get_latest_image(L, 0.0)
            right = cam.get_nearest_image(R, left.timestamp_ns, 20) if left is not None else None
        except RuntimeError:
            left = right = None
        if left is not None and right is not None and abs(right.timestamp_ns - left.timestamp_ns) < 5e6:
            out.append((bytes(left.data), bytes(right.data)))
            if len(out) >= n:
                break
        time.sleep(gap_s)
    return out
