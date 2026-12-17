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
from typing import Dict, List, Sequence, Tuple

import numpy as np

from roplay.rally.stereo import StereoRig, _rays, pose, quat_xyzw_to_R

RIGHT_KEY = "kHeadRightStereoToHeadLink3"
ORB_FEATURES = 3000
RANSAC_PX = 3.0
GAP_CLIP_PX = 30.0  # a match this far off is a wrong one: its pull is capped in the fit
MIN_MATCHES = 200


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
