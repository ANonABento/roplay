"""Quest 3 recording (capture/quest_recorder) -> a Vid2Sim take: frames, per-frame camera pose and
intrinsics, hand joints in the camera and world frames, and depth aligned to the frames.

    python scripts/capture/quest_to_v2s.py /path/to/session_dir --out out/takes/mug_001
    python scripts/capture/quest_to_v2s.py SESSION --out OUT --camera right --no-frames

The session directory is what `adb pull` brings back from the headset (see capture/README.md):
upstream QuestRealityCapture files (hmd_poses.csv, left_depth/, *_depth_descriptors.csv,
session_info.json) plus the RoPlay additions (hands.csv, head_xr.csv, clock_sync.csv,
{left,right}_camera.mp4, {left,right}_camera_frames.csv, {left,right}_camera_intrinsics.json,
roplay_session.json).

The take it writes (read it back with `load_take`, or build an extract.Clip with `make_clip`):

    take.json      what, where from, conventions, QA numbers
    frames/        000000.jpg ... (the chosen camera, top row first; skipped with --no-frames)
    cameras.npz    t_ns (T,) XrTime of each frame, K (T,3,3), T_world_cam (T,4,4) OpenCV camera,
                   width, height
    hands.npz      joints26_world / joints26_cam (T,2,26,3) [hand 0 left, 1 right], quat26_world
                   (T,2,26,4) xyzw, radius26 (T,2,26), flags26 (T,2,26) XrSpaceLocationFlags,
                   active (T,2), confidence (T,2) 1 high / 0 low / -1 unknown, dt_ms (T,2) to the
                   nearest hand sample, joints21_world / joints21_cam (T,2,21,3) in MediaPipe order
    depth.npz      depth_mm (T,h,w) uint16 0 = none: Depth API reprojected into the frame (OpenCV
                   camera of that frame), K_depth (3,3) for that grid, dt_ms (T,) to the depth
                   sample used; raw_* = the Depth API frames themselves (linear metres, their own
                   K and pose)

Frames: world = right-handed, z up (gravity), metres, the headset's tracking origin. Camera =
OpenCV (x right, y down, z forward). Hands: NaN where not tracked. Time: XrTime ns (the headset's
CLOCK_MONOTONIC), the clock the hand capture times are in; camera frames are mapped onto it with
clock_sync.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

FORMAT = "roplay-v2s-take/1"

# --- frames ------------------------------------------------------------------------------------
# Unity world (x right, y up, z forward, left-handed) -> our world (x, y horizontal, z up, right-handed)
P_UW = np.array([[1.0, 0, 0], [0, 0, 1], [0, 1, 0]])
# OpenXR (x right, y up, -z forward, right-handed) -> Unity (z flipped)
F_XU = np.diag([1.0, 1.0, -1.0])
# OpenCV camera (y down) -> Unity camera (y up)
C_CU = np.diag([1.0, -1.0, 1.0])

# OpenXR XR_EXT_hand_tracking joint index -> MediaPipe's 21 (0 wrist, 1-4 thumb CMC..tip,
# 5-8 index MCP..tip, 9-12 middle, 13-16 ring, 17-20 little). OpenXR: 0 palm, 1 wrist, 2-5 thumb
# metacarpal/proximal/distal/tip, then per finger metacarpal, proximal, intermediate, distal, tip.
XR_TO_MP = [1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25]
XR_POSITION_VALID = 0x2
XR_POSITION_TRACKED = 0x8


def quat_to_R(q: np.ndarray) -> np.ndarray:
    return Rotation.from_quat(np.asarray(q, float)).as_matrix()


def R_to_quat(R: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(R).as_quat()


def unity_point_to_world(p: np.ndarray) -> np.ndarray:
    return np.asarray(p, float) @ P_UW.T


def unity_body_to_world(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """A Unity pose of a body (hand joint, head) -> 4x4 in our world, body axes conjugated."""
    T = np.eye(4)
    T[:3, :3] = P_UW @ quat_to_R(q) @ P_UW
    T[:3, 3] = P_UW @ np.asarray(p, float)
    return T


def unity_camera_to_world(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """A Unity camera pose (camera -> Unity world, camera looks along +z, y up) -> 4x4 OpenCV camera
    -> our world."""
    T = np.eye(4)
    T[:3, :3] = P_UW @ quat_to_R(q) @ C_CU
    T[:3, 3] = P_UW @ np.asarray(p, float)
    return T


def xr_to_unity(p: np.ndarray, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """An OpenXR pose in the app space -> the same pose in Unity's convention (same origin)."""
    R = F_XU @ quat_to_R(q) @ F_XU
    return np.asarray(p, float) @ F_XU.T, R


def mean_rotation(Rs: Sequence[np.ndarray]) -> np.ndarray:
    """Chordal L2 mean of rotation matrices."""
    U, _, Vt = np.linalg.svd(np.sum(Rs, axis=0))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


# --- reading ------------------------------------------------------------------------------------

def read_csv(path: Path) -> Dict[str, np.ndarray]:
    """A header CSV -> {column: array}; numeric where every value parses, else str."""
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return {}
    head, body = rows[0], [r for r in rows[1:] if r]
    out = {}
    for i, h in enumerate(head):
        col = [r[i] if i < len(r) else "" for r in body]
        try:
            out[h] = np.array([float(v) if v not in ("", "nan") else np.nan for v in col])
        except ValueError:
            out[h] = np.array(col, dtype=object)
    return out


def boolcol(a: np.ndarray) -> np.ndarray:
    if a.dtype == object:
        return np.array([str(v).strip().lower() in ("true", "1") for v in a])
    return np.nan_to_num(a) != 0


@dataclass
class ClockMap:
    """Linear maps from the other clocks onto XrTime (ns), fitted on clock_sync.csv."""
    unix_to_xr: Tuple[float, float]  # xr = a * unix_ns + b
    ovr_to_xr: Tuple[float, float]  # xr = a * ovr_s * 1e9 + b
    residual_ns: float

    def unix_ns(self, t):
        a, b = self.unix_to_xr
        return a * np.asarray(t, float) + b

    def ovr_s(self, t):
        a, b = self.ovr_to_xr
        return a * np.asarray(t, float) * 1e9 + b


def fit_clock(path: Path) -> ClockMap:
    c = read_csv(path)
    xr = c["xr_time_ns"]
    ok = np.isfinite(xr) & (xr > 0)

    def lin(x):
        k = ok & np.isfinite(x)
        if k.sum() >= 2 and np.ptp(x[k]) > 0:
            a, b = np.polyfit(x[k] - x[k][0], xr[k], 1)
            b = b - a * x[k][0]
        else:  # one sample: a pure offset
            a, b = 1.0, float(np.median(xr[k] - x[k]))
        res = float(np.max(np.abs(a * x[k] + b - xr[k]))) if k.any() else float("nan")
        return (float(a), float(b)), res

    u, ru = lin(c["realtime_ns"])
    o, ro = lin(c["ovr_time_s"] * 1e9)
    return ClockMap(u, o, max(ru, ro))


def load_intrinsics(path: Path, width: int, height: int) -> Tuple[np.ndarray, str]:
    """K for frames of width x height (top row first). From the viewport rays the recorder logged
    when present (they fix the pixel convention); else the reported intrinsics, crop-and-scaled from
    the sensor resolution like Meta's PassthroughCameraUtils (principal point assumed top-left
    origin: unverified)."""
    j = json.loads(path.read_text())
    rays = j.get("viewport_rays") or []
    if len(rays) >= 4:
        A, b = [], []
        for r in rays:
            vx, vy = r["viewport"]
            x, y, z = r["dir"]
            u, v = vx * width, (1.0 - vy) * height  # viewport (0,0) = bottom-left, our row 0 = top
            # u = fx * x/z + cx ; v = -fy * y/z + cy
            A.append([x / z, 0, 1, 0])
            b.append(u)
            A.append([0, -y / z, 0, 1])
            b.append(v)
        fx, fy, cx, cy = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), "viewport_rays"
    fx, fy = j["focal_length"]
    cx, cy = j["principal_point"]
    sw, sh = j.get("sensor_resolution") or [width, height]
    sx, sy = width / sw, height / sh
    m = max(sx, sy)
    sx, sy = sx / m, sy / m  # crop fraction kept of the sensor
    x0, y0 = sw * (1 - sx) / 2, sh * (1 - sy) / 2
    k = width / (sw * sx)  # crop -> output scale
    return np.array([[fx * k, 0, (cx - x0) * k], [0, fy * k, (cy - y0) * k], [0, 0, 1.0]]), "sensor_scaled"


# --- hands ---------------------------------------------------------------------------------------

@dataclass
class HandTrack:
    t_ns: np.ndarray  # (N,)
    pos: np.ndarray  # (N, 26, 3) our world
    rot: np.ndarray  # (N, 26, 3, 3) our world
    radius: np.ndarray  # (N, 26)
    flags: np.ndarray  # (N, 26) int
    active: np.ndarray  # (N,) bool
    confidence: np.ndarray  # (N,)


def read_hands(path: Path, align: np.ndarray) -> Dict[int, HandTrack]:
    """hands.csv (OpenXR app space) -> per hand, our world. align = 4x4 Unity app space -> Unity
    world (fitted from the head poses)."""
    c = read_csv(path)
    if not c:
        return {}
    unex = c.get("unextrapolated", np.zeros(len(c["hand"])))
    cap = c.get("capture_time_ns")
    t = np.where((np.nan_to_num(unex) > 0) & np.isfinite(cap) & (np.nan_to_num(cap) > 0), cap, c["xr_time_ns"])
    out = {}
    Ra, ta = align[:3, :3], align[:3, 3]
    for h in (0, 1):
        k = np.flatnonzero(c["hand"] == h)
        if not len(k):
            continue
        order = k[np.argsort(t[k], kind="stable")]
        tt = t[order]
        keep = np.r_[True, np.diff(tt) > 0]  # the same capture seen on two display frames
        order, tt = order[keep], tt[keep]
        n = len(order)
        pos = np.full((n, 26, 3), np.nan)
        rot = np.full((n, 26, 3, 3), np.nan)
        rad = np.full((n, 26), np.nan)
        flg = np.zeros((n, 26), int)
        for j in range(26):
            p = np.c_[c[f"j{j}_px"], c[f"j{j}_py"], c[f"j{j}_pz"]][order]
            q = np.c_[c[f"j{j}_qx"], c[f"j{j}_qy"], c[f"j{j}_qz"], c[f"j{j}_qw"]][order]
            flg[:, j] = np.nan_to_num(c[f"j{j}_flags"][order]).astype(int)
            rad[:, j] = c[f"j{j}_r"][order]
            qn = np.linalg.norm(q, axis=1)
            q = np.where(qn[:, None] > 0.5, q, [0, 0, 0, 1.0])
            pu, Ru = xr_to_unity(p, q)  # (n,3), (n,3,3)
            pw = (pu @ Ra.T + ta) @ P_UW.T
            Rw = P_UW @ Ra @ Ru @ P_UW
            valid = (flg[:, j] & XR_POSITION_VALID) > 0
            pos[valid, j] = pw[valid]
            rot[valid, j] = Rw[valid]
        act = np.nan_to_num(c["is_active"][order]) > 0
        pos[~act] = np.nan
        conf = c.get("confidence", np.full(len(c["hand"]), -1.0))[order]
        out[h] = HandTrack(tt, pos, rot, rad, flg, act, np.nan_to_num(conf, nan=-1.0))
    return out


def hands_at(track: HandTrack, t_ns: np.ndarray, max_gap_ms: float = 50.0, near_ms: float = 20.0):
    """The hand at each time: linear between the samples around it (both tracked, gap <= max_gap),
    else the nearest sample within near_ms, else NaN. Orientations, radius, flags: nearest."""
    T = len(t_ns)
    pos = np.full((T, 26, 3), np.nan)
    quat = np.full((T, 26, 4), np.nan)
    rad = np.full((T, 26), np.nan)
    flg = np.zeros((T, 26), int)
    act = np.zeros(T, bool)
    conf = np.full(T, -1.0)
    dt = np.full(T, np.nan)
    ts = track.t_ns
    if len(ts) == 0:
        return pos, quat, rad, flg, act, conf, dt
    i1 = np.searchsorted(ts, t_ns)
    for f, t in enumerate(t_ns):
        lo, hi = i1[f] - 1, i1[f]
        cand = [i for i in (lo, hi) if 0 <= i < len(ts)]
        near = min(cand, key=lambda i: abs(ts[i] - t))
        dt[f] = abs(ts[near] - t) / 1e6
        if 0 <= lo and hi < len(ts) and (ts[hi] - ts[lo]) / 1e6 <= max_gap_ms \
                and track.active[lo] and track.active[hi]:
            w = (t - ts[lo]) / (ts[hi] - ts[lo])
            pos[f] = (1 - w) * track.pos[lo] + w * track.pos[hi]
        elif dt[f] <= near_ms and track.active[near]:
            pos[f] = track.pos[near]
        else:
            continue
        act[f] = True
        conf[f] = track.confidence[near]
        rad[f] = track.radius[near]
        flg[f] = track.flags[near]
        Rn = track.rot[near]
        okr = np.isfinite(Rn).all(axis=(1, 2))
        if okr.any():
            quat[f, okr] = R_to_quat(Rn[okr])
    return pos, quat, rad, flg, act, conf, dt


def fit_app_to_world(head_xr: Dict[str, np.ndarray], hmd: Dict[str, np.ndarray], clock: ClockMap):
    """4x4 Unity app space (where hands.csv / head_xr.csv are) -> Unity world (where hmd_poses.csv
    and the camera poses are), from the same head seen in both. Residuals in mm / deg."""
    if not head_xr or not hmd or len(hmd.get("ovr_timestamp", [])) < 2:
        return np.eye(4), {"align": "identity (no head poses to fit)"}
    th = clock.ovr_s(hmd["ovr_timestamp"])
    o = np.argsort(th)
    th = th[o]
    ph = np.c_[hmd["pos_x"], hmd["pos_y"], hmd["pos_z"]][o]
    qh = np.c_[hmd["rot_x"], hmd["rot_y"], hmd["rot_z"], hmd["rot_w"]][o]
    keep = np.r_[True, np.diff(th) > 0]
    th, ph, qh = th[keep], ph[keep], qh[keep]
    tx = head_xr["xr_time_ns"]
    ok = (np.nan_to_num(head_xr["flags"]).astype(int) & 0x3 == 0x3) & (tx >= th[0]) & (tx <= th[-1])
    if ok.sum() < 3:
        return np.eye(4), {"align": "identity (head poses don't overlap in time)"}
    tx = tx[ok]
    px = np.c_[head_xr["px"], head_xr["py"], head_xr["pz"]][ok]
    qx = np.c_[head_xr["qx"], head_xr["qy"], head_xr["qz"], head_xr["qw"]][ok]
    pu, Ru = xr_to_unity(px, qx)
    Rw_t = Slerp(th, Rotation.from_quat(qh))(tx).as_matrix()
    pw_t = np.c_[[np.interp(tx, th, ph[:, i]) for i in range(3)]].T
    Ra = mean_rotation([a @ b.T for a, b in zip(Rw_t, Ru)])
    ta = np.mean(pw_t - pu @ Ra.T, axis=0)
    res_p = np.linalg.norm(pu @ Ra.T + ta - pw_t, axis=1)
    res_r = [math.degrees(Rotation.from_matrix(Ra @ b @ a.T).magnitude()) for a, b in zip(Rw_t, Ru)]
    A = np.eye(4)
    A[:3, :3], A[:3, 3] = Ra, ta
    return A, {"align": "head_fit", "align_n": int(ok.sum()),
               "align_res_mm_median": round(float(np.median(res_p)) * 1e3, 2),
               "align_res_mm_p95": round(float(np.percentile(res_p, 95)) * 1e3, 2),
               "align_res_deg_median": round(float(np.median(res_r)), 3),
               "app_to_world_offset_m": [round(float(v), 4) for v in ta],
               "app_to_world_yaw_deg": round(math.degrees(math.atan2(Ra[0, 2], Ra[2, 2])), 2)}


# --- depth ---------------------------------------------------------------------------------------

def ndc_to_linear(d: np.ndarray, near: float, far: float) -> np.ndarray:
    """Depth API buffer value (0..1) -> metres along the view axis (as mq3drecon does)."""
    if not np.isfinite(far) or far < near:
        x, y = -2.0 * near, -1.0
    else:
        x, y = -2.0 * far * near / (far - near), -(far + near) / (far - near)
    den = d * 2.0 - 1.0 + y
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(den != 0, x / den, 0.0)
    return np.where((z > 0) & np.isfinite(z), z, 0.0).astype(np.float32)


def depth_K(l, r, t, b, w, h) -> np.ndarray:
    """K of a Depth API image (row 0 = top) from the absolute FOV tangents. Column 0 = the left
    edge at -tan(left); mq3drecon puts cx at w*r/(l+r) instead (differs for the asymmetric eye
    frustum: check on the first real session)."""
    fx, fy = w / (l + r), h / (t + b)
    return np.array([[fx, 0, fx * l], [0, fy, fy * t], [0, 0, 1.0]])


def read_depth(session: Path, side: str, clock: ClockMap):
    desc = session / f"{side}_depth_descriptors.csv"
    if not desc.exists():
        return None
    c = read_csv(desc)
    frames = []
    for i in range(len(c.get("timestamp_ms", []))):
        w, h = int(c["width"][i]), int(c["height"][i])
        f = session / f"{side}_depth" / f"{int(c['timestamp_ms'][i])}.raw"
        if not f.exists() or f.stat().st_size != 4 * w * h:
            continue
        raw = np.fromfile(f, dtype="<f4").reshape(h, w)
        z = ndc_to_linear(raw, float(c["near_z"][i]), float(c["far_z"][i]))
        K = depth_K(c["fov_left_angle_tangent"][i], c["fov_right_angle_tangent"][i],
                    c["fov_top_angle_tangent"][i], c["fov_down_angle_tangent"][i], w, h)
        p = [c[f"create_pose_location_{a}"][i] for a in "xyz"]
        q = [c[f"create_pose_rotation_{a}"][i] for a in "xyzw"]
        frames.append({"t_ns": float(clock.ovr_s(c["ovr_timestamp"][i])), "z": z, "K": K,
                       "T": unity_camera_to_world(p, q)})
    frames.sort(key=lambda d: d["t_ns"])
    return frames


def depth_points(fr) -> np.ndarray:
    """A Depth API frame -> its points in our world."""
    z = fr["z"]
    v, u = np.nonzero(z > 0.05)
    zz = z[v, u]
    K = fr["K"]
    pc = np.c_[(u + 0.5 - K[0, 2]) / K[0, 0] * zz, (v + 0.5 - K[1, 2]) / K[1, 1] * zz, zz]
    return pc @ fr["T"][:3, :3].T + fr["T"][:3, 3]


def splat(pts_w: np.ndarray, T_wc: np.ndarray, K: np.ndarray, w: int, h: int, fill: bool = True) -> np.ndarray:
    """World points -> a z-buffered depth image (metres, 0 = none) of an OpenCV camera."""
    Tcw = np.linalg.inv(T_wc)
    pc = pts_w @ Tcw[:3, :3].T + Tcw[:3, 3]
    pc = pc[pc[:, 2] > 0.05]
    u = np.floor(K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]).astype(int)
    v = np.floor(K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]).astype(int)
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    img = np.full(h * w, np.inf)
    np.minimum.at(img, v[ok] * w + u[ok], pc[ok, 2])
    img = img.reshape(h, w)
    img[~np.isfinite(img)] = 0.0
    if fill:  # one pass: a hole takes the nearest (smallest) valid neighbour in its 3x3
        pad = np.pad(img, 1)
        nb = np.stack([pad[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
        nb = np.where(nb > 0, nb, np.inf).min(0)
        img = np.where((img == 0) & np.isfinite(nb), nb, img)
    return img


# --- video ---------------------------------------------------------------------------------------

def ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg is needed to read the recorded videos (brew install ffmpeg)")
    return exe


def video_size(path: Path) -> Tuple[int, int]:
    """(width, height) of the first video stream, from ffmpeg's banner (no ffprobe needed)."""
    r = subprocess.run([ffmpeg(), "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    import re

    m = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", r.stderr)
    if not m:
        raise RuntimeError(f"no video stream in {path}")
    return int(m.group(1)), int(m.group(2))


def read_video(path: Path, max_frames: Optional[int] = None) -> np.ndarray:
    """All frames (T, H, W, 3) uint8 RGB, in decode order (for short clips and tests)."""
    w, h = video_size(path)
    cmd = [ffmpeg(), "-v", "error", "-i", str(path)]
    if max_frames:
        cmd += ["-frames:v", str(max_frames)]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-fps_mode", "passthrough", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def write_frames(video: Path, out_dir: Path, quality: int = 2, vflip: bool = False) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run([ffmpeg(), "-v", "error", "-y", "-i", str(video), "-fps_mode", "passthrough"]
                   + (["-vf", "vflip"] if vflip else [])
                   + ["-q:v", str(quality), "-start_number", "0", str(out_dir / "%06d.jpg")], check=True)
    return len(list(out_dir.glob("*.jpg")))


# --- the conversion -----------------------------------------------------------------------------

def convert(session: Path, out: Path, camera: str = "left", frames: bool = True, depth_div: int = 4,
            depth_side: str = "left", label: Optional[Dict[str, str]] = None, max_hand_gap_ms: float = 50.0,
            max_depth_dt_ms: float = 100.0, vflip: bool = False) -> Dict:
    """vflip: the recorded video is upside down (the recorder's flipVertical was wrong for this
    headset / graphics API): flip the frames written out; poses and K stay as they are."""
    session, out = Path(session), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((session / "roplay_session.json").read_text()) if (session / "roplay_session.json").exists() else {}
    clock = fit_clock(session / "clock_sync.csv")
    qa: Dict = {"clock_fit_max_residual_us": round(clock.residual_ns / 1e3, 2)}

    # camera frames: time, pose, K
    fcsv = read_csv(session / f"{camera}_camera_frames.csv")
    video = session / f"{camera}_camera.mp4"
    W, H = video_size(video)
    K, k_src = load_intrinsics(session / f"{camera}_camera_intrinsics.json", W, H)
    ok = boolcol(fcsv["pose_ok"]) if "pose_ok" in fcsv else np.ones(len(fcsv["frame_index"]), bool)
    t_ns = clock.unix_ns(fcsv["timestamp_us_realtime"] * 1e3)
    T_wc = np.stack([unity_camera_to_world([fcsv[f"pose_p{a}"][i] for a in "xyz"],
                                           [fcsv[f"pose_q{a}"][i] for a in "xyzw"]) for i in range(len(t_ns))])
    T_wc[~ok] = np.nan
    n = len(t_ns)
    qa.update(frames=n, fps=round(float((n - 1) / ((t_ns[-1] - t_ns[0]) / 1e9)), 2) if n > 1 else None,
              intrinsics_from=k_src, pose_ok_frac=round(float(ok.mean()), 3))
    if "sample_xr_time_ns" in fcsv:  # how old a frame was when the app picked it up
        lat = (fcsv["sample_xr_time_ns"] - t_ns) / 1e6
        qa["frame_latency_ms_median"] = round(float(np.nanmedian(lat)), 1)

    # hands, aligned into the camera's world through the head
    head = read_csv(session / "head_xr.csv") if (session / "head_xr.csv").exists() else {}
    hmd = read_csv(session / "hmd_poses.csv") if (session / "hmd_poses.csv").exists() else {}
    align, aqa = fit_app_to_world(head, hmd, clock)
    qa.update(aqa)
    if hmd and np.isfinite(T_wc).all():  # the camera on the head should be rigid
        th = clock.ovr_s(hmd["ovr_timestamp"])
        o = np.argsort(th)
        ph = np.c_[hmd["pos_x"], hmd["pos_y"], hmd["pos_z"]][o]
        inside = (t_ns >= th[o][0]) & (t_ns <= th[o][-1])
        if inside.sum() > 2:
            hp = unity_point_to_world(np.c_[[np.interp(t_ns[inside], th[o], ph[:, i]) for i in range(3)]].T)
            d = np.linalg.norm(T_wc[inside, :3, 3] - hp, axis=1)
            qa["cam_head_dist_mm_std"] = round(float(np.std(d)) * 1e3, 2)
    hands = read_hands(session / "hands.csv", align) if (session / "hands.csv").exists() else {}
    j26 = np.full((n, 2, 26, 3), np.nan)
    q26 = np.full((n, 2, 26, 4), np.nan)
    r26 = np.full((n, 2, 26), np.nan)
    f26 = np.zeros((n, 2, 26), np.int32)
    act = np.zeros((n, 2), bool)
    conf = np.full((n, 2), -1.0)
    hdt = np.full((n, 2), np.nan)
    for h, tr in hands.items():
        j26[:, h], q26[:, h], r26[:, h], f26[:, h], act[:, h], conf[:, h], hdt[:, h] = \
            hands_at(tr, t_ns, max_gap_ms=max_hand_gap_ms)
        qa[f"hand{h}_seen_frac"] = round(float(act[:, h].mean()), 3)
        if len(tr.t_ns) > 1:
            qa[f"hand{h}_rate_hz"] = round(float(1e9 / np.median(np.diff(tr.t_ns))), 1)
    Tcw = np.linalg.inv(np.where(np.isfinite(T_wc), T_wc, np.eye(4)))
    j26c = np.einsum("tij,thkj->thki", Tcw[:, :3, :3], j26) + Tcw[:, None, None, :3, 3]
    j26c[~np.isfinite(T_wc[:, 0, 0])] = np.nan

    # depth into each frame
    dk = None
    depth_out = {}
    dframes = read_depth(session, depth_side, clock)
    if dframes:
        dw, dh = W // depth_div, H // depth_div
        dk = K.copy()
        dk[:2] /= depth_div
        dt_ns = np.array([d["t_ns"] for d in dframes])
        cache: Dict[int, np.ndarray] = {}
        dimg = np.zeros((n, dh, dw), np.uint16)
        ddt = np.full(n, np.nan)
        for f in range(n):
            i = int(np.argmin(np.abs(dt_ns - t_ns[f])))
            ddt[f] = abs(dt_ns[i] - t_ns[f]) / 1e6
            if ddt[f] > max_depth_dt_ms or not np.isfinite(T_wc[f]).all():
                continue
            if i not in cache:
                cache = {i: depth_points(dframes[i])}
            z = splat(cache[i], T_wc[f], dk, dw, dh)
            dimg[f] = np.clip(np.round(z * 1000), 0, 65535).astype(np.uint16)
        zs = np.stack([d["z"] for d in dframes]) if len({d["z"].shape for d in dframes}) == 1 else None
        depth_out = dict(depth_mm=dimg, K_depth=dk, dt_ms=ddt, raw_t_ns=dt_ns,
                         raw_K=np.stack([d["K"] for d in dframes]),
                         raw_T_world_cam=np.stack([d["T"] for d in dframes]))
        if zs is not None:
            depth_out["raw_z_m"] = zs.astype(np.float16)
        qa["depth_frames"] = len(dframes)
        qa["depth_dt_ms_median"] = round(float(np.nanmedian(ddt)), 1)
        qa["depth_cover_frac"] = round(float((dimg > 0).mean()), 3)
        np.savez_compressed(out / "depth.npz", **depth_out)

    np.savez_compressed(out / "cameras.npz", t_ns=t_ns, K=np.repeat(K[None], n, 0), T_world_cam=T_wc,
                        width=W, height=H, frame_index=fcsv["frame_index"].astype(int))
    np.savez_compressed(out / "hands.npz", joints26_world=j26, joints26_cam=j26c, quat26_world=q26,
                        radius26=r26, flags26=f26, active=act, confidence=conf, dt_ms=hdt,
                        joints21_world=j26[:, :, XR_TO_MP], joints21_cam=j26c[:, :, XR_TO_MP])
    nfr = 0
    if frames:
        nfr = write_frames(video, out / "frames", vflip=vflip)
        if nfr != n:
            qa["frames_vs_csv"] = f"video has {nfr} frames, csv {n}: frame i of the video is row i of the csv"
    take = {
        "format": FORMAT, "source": "quest3", "session": session.name,
        "label": {**(meta.get("take") or {}), **(label or {})},
        "camera": camera, "width": W, "height": H, "n_frames": n,
        "fps": qa.get("fps"), "has": {"frames": bool(nfr), "hands": bool(hands), "depth": bool(dframes)},
        "depth_mode": "rgbd" if dframes else "none",
        "video_uri": f"quest://{session.name}/{camera}_camera.mp4",
        "conventions": {"world": "right-handed, z up, metres, headset tracking origin",
                        "camera": "OpenCV: x right, y down, z forward; T_world_cam maps camera -> world",
                        "time": "XrTime ns (headset CLOCK_MONOTONIC)",
                        "hands": "index 0 left, 1 right; 26 = XR_EXT_hand_tracking order; 21 = MediaPipe order"},
        "recorder": meta.get("recorder"), "frames_vflipped": vflip, "qa": qa,
    }
    (out / "take.json").write_text(json.dumps(take, indent=1, default=float))
    return take


# --- reading a take back, and handing it to the draft maker --------------------------------------

def load_take(take_dir: Path) -> Dict:
    take_dir = Path(take_dir)
    t = json.loads((take_dir / "take.json").read_text())
    for name in ("cameras", "hands", "depth"):
        p = take_dir / f"{name}.npz"
        t[name] = dict(np.load(p)) if p.exists() else None
    return t


def _erode(m: np.ndarray, it: int = 1) -> np.ndarray:
    for _ in range(it):
        p = np.pad(m, 1)
        m = m & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return m


def masked_points(take: Dict, t: int, mask: np.ndarray, erode: int = 1) -> np.ndarray:
    """An item mask (H x W at the frame's size) + the take's depth -> the item's points, our world."""
    d = take["depth"]
    z = d["depth_mm"][t].astype(float) / 1000.0
    dh, dw = z.shape
    H, W = mask.shape
    sy, sx = H / dh, W / dw
    vv = (np.arange(dh) * sy + sy / 2).astype(int)
    uu = (np.arange(dw) * sx + sx / 2).astype(int)
    m = _erode(mask[np.ix_(vv, uu)].astype(bool), erode) & (z > 0.05)
    v, u = np.nonzero(m)
    K = d["K_depth"]
    zz = z[v, u]
    pc = np.c_[(u + 0.5 - K[0, 2]) / K[0, 0] * zz, (v + 0.5 - K[1, 2]) / K[1, 1] * zz, zz]
    T = take["cameras"]["T_world_cam"][t]
    return pc @ T[:3, :3].T + T[:3, 3]


def make_clip(take_dir: Path, masks: Sequence[np.ndarray], label: Optional[str] = None, hand: str = "auto",
              table_radius_m: float = 0.40):
    """A take + per-frame item masks (e.g. SAM 3, H x W bool) -> roplay.vid2sim.extract.Clip in the
    take's world frame (static, like the HOT3D path), using the Quest's own hand joints."""
    from roplay.vid2sim.extract import Clip

    take = load_take(take_dir)
    if take["depth"] is None:
        raise ValueError("this take has no depth: a Quest take needs it for the item's points")
    T = take["n_frames"]
    obj = [masked_points(take, t, masks[t]) for t in range(T)]
    if len(obj[0]) < 30:
        raise ValueError("the item isn't seen in frame 0")
    j21 = take["hands"]["joints21_world"]  # (T, 2, 21, 3)
    if hand == "auto":  # the hand that comes nearest the item
        c0 = obj[0].mean(0)
        d = [np.nanmin(np.linalg.norm(j21[:, h, 8] - c0, axis=-1)) if np.isfinite(j21[:, h, 8]).any() else np.inf
             for h in (0, 1)]
        h = int(np.argmin(d))
    else:
        h = {"left": 0, "right": 1}[hand]
    # table: frame 0 depth outside the item, near it
    z0 = take["depth"]["depth_mm"][0] > 0
    allp = masked_points(take, 0, np.ones_like(masks[0], bool) & ~masks[0], erode=0)
    near = allp[np.linalg.norm(allp - obj[0].mean(0), axis=1) < table_radius_m]
    if not z0.any() or len(near) < 50:
        raise ValueError("no table around the item in frame 0")
    lab = label or take["label"].get("item") or "item"
    cam0 = take["cameras"]["T_world_cam"][0][:3, 3]
    return Clip(label=lab, fps=float(take["fps"] or 30.0), hand=j21[:, h].copy(), obj_pts=obj, table_pts=near,
                video_uri=take["video_uri"], depth_mode="rgbd", cam_pos=tuple(float(v) for v in cam0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", help="a session directory pulled off the headset")
    ap.add_argument("--out", required=True)
    ap.add_argument("--camera", default="left", choices=("left", "right"))
    ap.add_argument("--no-frames", action="store_true", help="don't write frames/*.jpg")
    ap.add_argument("--depth-div", type=int, default=4, help="depth grid = frame size / this")
    ap.add_argument("--item", default=None, help="override the item label")
    ap.add_argument("--task", default=None, help="override the task label")
    ap.add_argument("--vflip", action="store_true", help="the video came out upside down: flip the frames")
    a = ap.parse_args()
    lab = {k: v for k, v in (("item", a.item), ("task", a.task)) if v}
    take = convert(Path(a.session), Path(a.out), camera=a.camera, frames=not a.no_frames,
                   depth_div=a.depth_div, label=lab, vflip=a.vflip)
    print(json.dumps({k: take[k] for k in ("label", "n_frames", "fps", "has", "qa")}, indent=1, default=float))


if __name__ == "__main__":
    main()
