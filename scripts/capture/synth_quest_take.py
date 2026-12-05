"""A small synthetic Quest recording, in exactly the files and conventions capture/quest_recorder
writes, with its ground truth: a can on a table, seen from a head 0.6 m away; the right hand comes
in, pinches it and lifts it 10 cm. Used by tests/test_capture.py to run quest_to_v2s end to end,
and handy as a format reference.

    python scripts/capture/synth_quest_take.py /tmp/synth_session

What it exercises: Unity (left-handed, y up) and OpenXR (z back) conventions, an app space offset
from Unity's world (hands are logged in the app space), three clocks (XrTime, CLOCK_REALTIME,
OVR seconds), unextrapolated capture times 30 ms behind display time, an asymmetric Depth API
frustum stored as NDC depth, H.264 video with top row first, viewport rays for the intrinsics.
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quest_to_v2s import C_CU, F_XU, P_UW, ffmpeg  # noqa: E402

XR0 = 3_000_000_000_000  # XrTime at t = 0 (ns)
REALTIME_OFF = 1_765_000_000_000_000_000  # CLOCK_REALTIME - CLOCK_MONOTONIC (ns)
ITEM_C = np.array([0.50, 0.00])  # can centre on the table (our world, m)
ITEM_R, ITEM_H = 0.035, 0.10
GRASP_Z = 0.06
W = H = 320
K = np.array([[220.0, 0, 162.0], [0, 220.0, 158.0], [0, 0, 1]])
DEPTH_WH = 256  # about the real Depth API size (320 per eye is quoted, unverified)
DEPTH_TAN = (1.00, 0.90, 0.95, 1.05)  # left, right, top, down
NEAR = 0.1
# app space -> Unity world (Unity convention): what OVRCameraRig / the tracking origin adds
A_R = Rotation.from_euler("y", 12, degrees=True).as_matrix()
A_T = np.array([0.10, -1.20, 0.05])
DUR = 3.0


def lift(t):
    """Item / hand height above rest at time t (s)."""
    return float(np.clip((t - 1.5) / 1.0, 0.0, 1.0)) * 0.10


def item_base(t):
    return np.array([ITEM_C[0], ITEM_C[1], lift(t)])


def camera_pose(t):
    """OpenCV camera -> world (4x4) of the left PCA camera; the head sways a little."""
    c = np.array([0.08 + 0.01 * math.sin(2.1 * t), 0.03 + 0.008 * math.sin(1.3 * t), 0.48 + 0.005 * math.sin(3.0 * t)])
    f = np.array([0.50, 0.0, 0.05]) - c
    f /= np.linalg.norm(f)
    x = np.cross(f, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(f, x)
    T = np.eye(4)
    T[:3, :3] = np.c_[x, y, f]
    T[:3, 3] = c
    return T


def head_pose(t):
    """Head (centre between the eyes) = left camera moved 3.2 cm right, 2 cm back; same axes."""
    T = camera_pose(t).copy()
    T[:3, 3] = T[:3, 3] + T[:3, :3] @ np.array([0.032, 0.0, -0.02])
    return T


def depth_eye_pose(t):
    T = camera_pose(t).copy()
    T[:3, 3] = T[:3, 3] + T[:3, :3] @ np.array([0.032, 0.005, 0.0])
    return T


def hand_joints(t):
    """26 OpenXR joints of the right hand (our world). Thumb and index pinch the can across y."""
    s_app = float(np.clip((t - 0.6) / 0.6, 0.0, 1.0))  # 0 far, 1 at the grasp
    back = (1 - s_app) * np.array([-0.15, 0.0, 0.10])
    open_ = (1 - s_app) * 0.02
    b = np.array([ITEM_C[0], ITEM_C[1], GRASP_Z + lift(t)]) + back
    thumb_tip = b + [-0.010, -(ITEM_R + 0.008 + open_), 0.0]
    index_tip = b + [-0.010, ITEM_R + 0.008 + open_, 0.0]
    wrist = b + [-0.14, 0.0, 0.08]
    j = np.zeros((26, 3))
    j[1] = wrist

    def chain(start, end, idx):
        for k, i in enumerate(idx):
            j[i] = start + (end - start) * (k / (len(idx) - 1))

    chain(wrist + [0.02, -0.03, -0.01], thumb_tip, [2, 3, 4, 5])
    chain(wrist + [0.03, 0.01, -0.005], wrist + [0.075, 0.02, -0.02], [6, 7])
    chain(j[7], index_tip, [7, 8, 9, 10])
    for base, (dy, curl) in zip((11, 16, 21), ((0.0, 0.05), (-0.015, 0.045), (-0.03, 0.04))):
        mcp = wrist + [0.075, dy, -0.02]
        tip = mcp + [-0.015, dy * 0.3, -curl]  # curled back under the palm, off the can
        j[base] = wrist + [0.03, dy, -0.005]
        chain(mcp, tip, [base + 1, base + 2, base + 3, base + 4])
    j[0] = wrist + 0.45 * (j[12] - wrist)  # palm centre
    return j


# --- conventions (the inverse of what the converter does) ---------------------------------------

def to_unity_camera(T):
    """OpenCV camera / head pose in our world -> Unity position, quaternion (xyzw)."""
    R = P_UW @ T[:3, :3] @ C_CU
    return P_UW @ T[:3, 3], Rotation.from_matrix(R).as_quat()


def to_xr_app(p_u, R_u):
    """Unity world pose -> OpenXR app space pose."""
    p_app = A_R.T @ (p_u - A_T)
    R_app = A_R.T @ R_u
    return F_XU @ p_app, Rotation.from_matrix(F_XU @ R_app @ F_XU).as_quat()


# --- rendering ----------------------------------------------------------------------------------

def raycast(o, d, t):
    """Distance along each ray to the scene at time t, and what it hit (0 none, 1 table, 2 can)."""
    n = len(d)
    best = np.full(n, np.inf)
    kind = np.zeros(n, int)
    with np.errstate(divide="ignore", invalid="ignore"):
        tt = -o[2] / d[:, 2]  # table z = 0
        p = o + tt[:, None] * d
        ok = (tt > 0) & (p[:, 0] > 0.15) & (p[:, 0] < 0.95) & (np.abs(p[:, 1]) < 0.45)
        best[ok], kind[ok] = tt[ok], 1
        cb = item_base(t)
        oc = o[:2] - cb[:2]
        a = (d[:, :2] ** 2).sum(1)
        bq = 2 * d[:, :2] @ oc
        cq = oc @ oc - ITEM_R ** 2
        disc = bq ** 2 - 4 * a * cq
        ts = (-bq - np.sqrt(np.maximum(disc, 0))) / (2 * a)
        z = o[2] + ts * d[:, 2]
        side = (disc > 0) & (ts > 0) & (z >= cb[2]) & (z <= cb[2] + ITEM_H) & (ts < best)
        best[side], kind[side] = ts[side], 2
        tt = (cb[2] + ITEM_H - o[2]) / d[:, 2]
        p = o + tt[:, None] * d
        top = (tt > 0) & (np.hypot(p[:, 0] - cb[0], p[:, 1] - cb[1]) <= ITEM_R) & (tt < best)
        best[top], kind[top] = tt[top], 2
    return best, kind


def pixel_rays(Kc, w, h, T):
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    dc = np.c_[(u.ravel() - Kc[0, 2]) / Kc[0, 0], (v.ravel() - Kc[1, 2]) / Kc[1, 1], np.ones(u.size)]
    return T[:3, 3], dc @ T[:3, :3].T, dc


def render_rgb(t):
    o, d, _ = pixel_rays(K, W, H, camera_pose(t))
    _, kind = raycast(o, d, t)
    col = np.array([[25, 25, 30], [150, 150, 145], [200, 35, 30]], np.uint8)
    return col[kind].reshape(H, W, 3)


def depth_K():
    l, r, tp, b = DEPTH_TAN
    fx, fy = DEPTH_WH / (l + r), DEPTH_WH / (tp + b)
    return np.array([[fx, 0, fx * l], [0, fy, fy * tp], [0, 0, 1.0]])


def render_depth_ndc(t):
    """Depth API style buffer: (1 - near / z) with an infinite far plane, row 0 = top."""
    o, d, dc = pixel_rays(depth_K(), DEPTH_WH, DEPTH_WH, depth_eye_pose(t))
    dist, kind = raycast(o, d, t)
    z = dist * dc[:, 2]  # along the view axis
    ndc = np.where(kind > 0, 1.0 - NEAR / np.maximum(z, NEAR), 1.0)
    return ndc.reshape(DEPTH_WH, DEPTH_WH).astype("<f4")


# --- writing ------------------------------------------------------------------------------------

def _w(path, header, rows):
    with open(path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(header)
        wr.writerows(rows)


def make_session(out: Path, fps: float = 30.0, hand_hz: float = 72.0, hmd_hz: float = 50.0,
                 depth_hz: float = 10.0, cap_lag_s: float = 0.030) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    xr = lambda t: XR0 + int(round(t * 1e9))  # noqa: E731
    real = lambda t: xr(t) + REALTIME_OFF  # noqa: E731
    (out / "session_info.json").write_text(json.dumps({"sessionFormatVersion": 2, "captureBackend": "MRUK"}))
    (out / "roplay_session.json").write_text(json.dumps({
        "format": "roplay-quest-session/1", "recorder": {"app": "synthetic", "version": "0"},
        "take": {"item": "soup can", "task": "pick and place", "take_id": "synth_001"}}))
    _w(out / "clock_sync.csv", ["mono_ns", "boot_ns", "realtime_ns", "xr_time_ns", "ovr_time_s", "unity_utc_us"],
       [[xr(t), xr(t) + 1_000_000_000, real(t), xr(t), xr(t) / 1e9, real(t) // 1000]
        for t in np.arange(-0.5, DUR + 0.6, 0.5)])
    # head: hmd_poses.csv (upstream, Unity world) and head_xr.csv (ours, OpenXR app space)
    rows = []
    for t in np.arange(-0.2, DUR + 0.2, 1 / hmd_hz):
        p, q = to_unity_camera(head_pose(t))
        rows.append([real(t) // 1_000_000, xr(t) / 1e9, *p, *q])
    _w(out / "hmd_poses.csv", ["unix_time", "ovr_timestamp", "pos_x", "pos_y", "pos_z", "rot_x", "rot_y", "rot_z", "rot_w"], rows)
    hrows, head = [], []
    hcols = ["xr_time_ns", "capture_time_ns", "unextrapolated", "hand", "is_active", "confidence"]
    for j in range(26):
        hcols += [f"j{j}_{c}" for c in ("px", "py", "pz", "qx", "qy", "qz", "qw", "r", "flags")]
    truth_hand = []
    for t in np.arange(0.0, DUR + 0.1, 1 / hand_hz):
        tc = t - cap_lag_s
        p, q = to_unity_camera(head_pose(t))
        pa, qa = to_xr_app(p, Rotation.from_quat(q).as_matrix())
        head.append([xr(t), 0xF, *pa, *qa])
        jw = hand_joints(tc)
        truth_hand.append((xr(tc), jw))
        row = [xr(t), xr(tc), 1, 1, 1, 1]
        for k in range(26):
            pa, qa = to_xr_app(P_UW @ jw[k], np.eye(3))
            row += [*pa, *qa, 0.008, 0xF]
        hrows.append(row)
        hrows.append([xr(t), xr(tc), 1, 0, 0, 0] + [0.0] * (26 * 9))  # left hand: not tracked
    _w(out / "hands.csv", hcols, hrows)
    _w(out / "head_xr.csv", ["xr_time_ns", "flags", "px", "py", "pz", "qx", "qy", "qz", "qw"], head)
    # left camera: video, per-frame csv, intrinsics with viewport rays
    n = int(DUR * fps)
    frames, fr_rows, cams = [], [], []
    for i in range(n):
        t = i / fps + 0.004
        frames.append(render_rgb(t))
        p, q = to_unity_camera(camera_pose(t))
        cams.append(camera_pose(t))
        fr_rows.append([i, int(i * 1e6 / fps), real(t) // 1000, xr(t) + 40_000_000, *p, *q, "true", 8000, 400, W, H])
    _w(out / "left_camera_frames.csv",
       ["frame_index", "pts_us", "timestamp_us_realtime", "sample_xr_time_ns", "pose_px", "pose_py", "pose_pz",
        "pose_qx", "pose_qy", "pose_qz", "pose_qw", "pose_ok", "exposure_us", "iso", "width", "height"], fr_rows)
    rays = []
    for vx in (0.1, 0.5, 0.9):
        for vy in (0.1, 0.5, 0.9):
            u, v = vx * W, (1 - vy) * H
            dcv = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
            du = C_CU @ dcv
            rays.append({"viewport": [vx, vy], "dir": (du / np.linalg.norm(du)).tolist()})
    (out / "left_camera_intrinsics.json").write_text(json.dumps({
        "camera": "left", "focal_length": [K[0, 0], K[1, 1]], "principal_point": [K[0, 2], K[1, 2]],
        "sensor_resolution": [W, H], "current_resolution": [W, H], "viewport_rays": rays}))
    enc = subprocess.run([ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p",
                          str(out / "left_camera.mp4")], input=np.stack(frames).tobytes(), capture_output=True)
    if enc.returncode:
        raise RuntimeError(enc.stderr.decode())
    # depth (upstream layout)
    (out / "left_depth").mkdir(exist_ok=True)
    drows = []
    for t in np.arange(0.02, DUR, 1 / depth_hz):
        ms = real(t) // 1_000_000
        render_depth_ndc(t).tofile(out / "left_depth" / f"{ms}.raw")
        p, q = to_unity_camera(depth_eye_pose(t))
        drows.append([ms, xr(t) / 1e9, *p, *q, *DEPTH_TAN, NEAR, "inf", DEPTH_WH, DEPTH_WH])
    _w(out / "left_depth_descriptors.csv",
       ["timestamp_ms", "ovr_timestamp", "create_pose_location_x", "create_pose_location_y", "create_pose_location_z",
        "create_pose_rotation_x", "create_pose_rotation_y", "create_pose_rotation_z", "create_pose_rotation_w",
        "fov_left_angle_tangent", "fov_right_angle_tangent", "fov_top_angle_tangent", "fov_down_angle_tangent",
        "near_z", "far_z", "width", "height"], drows)
    return {"K": K, "T_world_cam": np.stack(cams), "frame_t_s": np.arange(n) / fps + 0.004, "hand_truth": truth_hand,
            "item_c": ITEM_C, "item_r": ITEM_R, "item_h": ITEM_H, "grasp_z": GRASP_Z}


if __name__ == "__main__":
    make_session(Path(sys.argv[1]))
    print("wrote", sys.argv[1])
