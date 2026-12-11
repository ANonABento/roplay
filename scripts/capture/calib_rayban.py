"""Ray-Ban Meta Gen 2 camera calibration, on the DAT stream the recorder app actually records
(HEVC 720x1280 portrait, 30 fps), not the glasses' native 12 MP / 3K camera: the stream may be a
crop / scale / undistortion of the sensor, so spec numbers (the ~100 deg FOV) don't carry over.

    # 1. a printable ChArUco board (PDF at exact size + PNG); print at 100 % / "actual size"
    python scripts/capture/calib_rayban.py board --paper a4          # or letter / a3

    # 2. intrinsics from a ~30 s take of that board (record it with the app, item "calibration")
    python scripts/capture/calib_rayban.py intrinsics data/rayban_raw/takes/<take> --name kj01

    # 3. camera -> head (optional; a geometry prior is written by step 2): two short takes looking
    #    at the board's centre on a wall, from 0.4 m and 0.7 m (wall to the front of the lenses)
    python scripts/capture/calib_rayban.py head capture/calib/rayban_gen2_kj01.json \
        --at data/rayban_raw/takes/<take_40cm>:0.40 --at data/rayban_raw/takes/<take_70cm>:0.70
    #    or a ruler measurement of the camera in the head frame (mm: x right, y down, z forward)
    python scripts/capture/calib_rayban.py head capture/calib/rayban_gen2_kj01.json --measured=-64,-18,15

    python scripts/capture/calib_rayban.py show capture/calib/rayban_gen2_kj01.json

Writes capture/calib/rayban_gen2_<name>.json (format roplay-cam-calib/1): K, distortion model +
coefficients, image size, stream settings, RMS, FOV, consistency checks, the board, and T_head_cam.
scripts/capture/rayban_to_v2s.py reads it (K into cameras.npz, frames undistorted to a pinhole).

Models: "pinhole" (OpenCV k1 k2 p1 p2 k3) and "fisheye" (OpenCV equidistant k1..k4); "auto" fits
both and keeps the fisheye only if it is clearly better (RMS < 0.85x), since the pinhole model is
the one every downstream tool takes.

Frames: OpenCV camera (x right, y down, z forward, pixel centres at integers). Head frame: origin
midway between the pupils, x to the wearer's right, y down, z straight ahead (the gaze when the
wearer looks straight ahead). T_head_cam maps camera coordinates to head coordinates.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = Path(__file__).resolve().parents[2]
CALIB_DIR = REPO / "capture" / "calib"
FORMAT = "roplay-cam-calib/1"
DIST_NAMES = {"pinhole": ["k1", "k2", "p1", "p2", "k3"], "fisheye": ["k1", "k2", "k3", "k4"]}
# DAT 1.1 stream sizes (portrait)
STREAM = {"source": "Meta Wearables Device Access Toolkit 1.1.0 camera stream (compressVideo, HEVC)",
          "quality": "HIGH", "width": 720, "height": 1280, "fps": 30, "codec": "hevc"}

# Geometry prior for the camera in the head frame (not measured on our glasses): the camera sits at
# the top outer corner of the left lens (Meta: "top-left corner of the frame"). Wayfarer-like front,
# 50 mm lenses + 22 mm bridge: ~64 mm left of the nose centre (~33 mm outboard of the left pupil),
# ~18 mm above the pupils, ~15 mm in front of the eyes; optical axis assumed parallel to the gaze.
# Good to ~+-15 mm and ~+-10 deg; replace with `head --at` or `head --measured`.
PRIOR_CAM_IN_HEAD_M = (-0.064, -0.018, 0.015)


def cv():
    try:
        import cv2
    except ImportError as e:  # pragma: no cover
        raise SystemExit("OpenCV is needed: .venv/bin/pip install opencv-python-headless (>= 4.8, has aruco)") from e
    return cv2


# --- the board ----------------------------------------------------------------------------------

@dataclass
class BoardSpec:
    cols: int = 7            # squares across (the short side, portrait print)
    rows: int = 9            # squares down
    square_mm: float = 26.0  # as printed: measure one and pass --square-mm if the printer scaled it
    marker_mm: float = 19.0
    dictionary: str = "DICT_5X5_100"

    def board(self):
        c = cv()
        d = c.aruco.getPredefinedDictionary(getattr(c.aruco, self.dictionary))
        return c.aruco.CharucoBoard((self.cols, self.rows), self.square_mm / 1e3, self.marker_mm / 1e3, d)

    def corners_m(self) -> np.ndarray:
        """Interior chessboard corners (id order) in the board frame: x right, y down, z into the board."""
        return np.asarray(self.board().getChessboardCorners(), np.float64).reshape(-1, 3)

    def centre_m(self) -> np.ndarray:
        return np.array([self.cols * self.square_mm / 2e3, self.rows * self.square_mm / 2e3, 0.0])

    def label(self) -> str:
        return f"charuco_{self.cols}x{self.rows}_{self.square_mm:g}mm"


PAPER_MM = {"a4": (210.0, 297.0), "letter": (215.9, 279.4), "a3": (297.0, 420.0)}


def board_page(spec: BoardSpec, paper: str = "a4", px_per_mm: float = 24.0):
    """The whole printable page as a 1-bit PIL image at px_per_mm (24 px/mm = 609.6 dpi; 26 mm = 624 px exactly)."""
    from PIL import Image, ImageDraw, ImageFont

    pw, ph = PAPER_MM[paper]
    W, H = round(pw * px_per_mm), round(ph * px_per_mm)
    sq = spec.square_mm * px_per_mm
    bw, bh = round(spec.cols * sq), round(spec.rows * sq)
    if bw > W - 10 * px_per_mm or bh > H - 30 * px_per_mm:
        raise SystemExit(f"a {spec.cols}x{spec.rows} board of {spec.square_mm} mm squares doesn't fit on {paper}")
    img = spec.board().generateImage((bw, bh), marginSize=0, borderBits=1)
    page = Image.new("L", (W, H), 255)
    x0, y0 = (W - bw) // 2, (H - bh) // 2
    page.paste(Image.fromarray(img), (x0, y0))
    d = ImageDraw.Draw(page)
    mm = px_per_mm
    try:
        font = ImageFont.load_default(size=int(2.4 * mm))
    except TypeError:  # old Pillow
        font = ImageFont.load_default()
    lines = [f"RoPlay Ray-Ban calibration board  {spec.label()}  {spec.dictionary}  marker {spec.marker_mm:g} mm",
             "PRINT AT 100% / ACTUAL SIZE (no fit-to-page). Check: the bar below is 100 mm and one square is "
             f"{spec.square_mm:g} mm.",
             "If not, measure a square and pass --square-mm (and --marker-mm). Keep the sheet flat (tape it to card / a wall)."]
    ty = max(int(4 * mm), y0 - int(len(lines) * 3.2 * mm) - int(8 * mm))  # clear of the top fixation mark
    for i, s in enumerate(lines):
        d.text((x0, ty + i * int(3.2 * mm)), s, fill=0, font=font)
    # 100 mm scale bar with cm ticks, under the board
    ry = y0 + bh + int(4 * mm)
    d.rectangle([x0, ry, x0 + round(100 * mm), ry + int(1.2 * mm)], fill=0)
    for k in range(11):
        xk = x0 + round(k * 10 * mm)
        d.rectangle([xk - 2, ry, xk + 2, ry + int(3 * mm)], fill=0)
    d.text((x0 + round(102 * mm), ry), "100 mm", fill=0, font=font)
    # fixation marks: small triangles in the margins pointing at the board's centre (for `head`)
    cx, cy, t = x0 + bw // 2, y0 + bh // 2, int(2.5 * mm)
    g = int(2 * mm)
    d.polygon([(cx - t, y0 - g - t), (cx + t, y0 - g - t), (cx, y0 - g)], fill=0)
    d.polygon([(cx - t, y0 + bh + g + t + int(7 * mm)), (cx + t, y0 + bh + g + t + int(7 * mm)), (cx, y0 + bh + g + int(7 * mm))], fill=0)
    d.polygon([(x0 - g - t, cy - t), (x0 - g - t, cy + t), (x0 - g, cy)], fill=0)
    d.polygon([(x0 + bw + g + t, cy - t), (x0 + bw + g + t, cy + t), (x0 + bw + g, cy)], fill=0)
    return page.convert("1"), px_per_mm


def write_board(out_stem: Path, spec: BoardSpec, paper: str) -> Tuple[Path, Path]:
    page, ppm = board_page(spec, paper)
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    pdf, png = out_stem.with_suffix(".pdf"), out_stem.with_suffix(".png")
    page.save(pdf, resolution=ppm * 25.4)
    page.save(png, dpi=(ppm * 25.4, ppm * 25.4), optimize=True)
    return pdf, png


# --- frames + detection -------------------------------------------------------------------------

def video_source(path: Path) -> Path:
    """A take directory (video.hevc / video.h264 / video.mp4) or a video file."""
    path = Path(path)
    if path.is_dir():
        for n in ("video.hevc", "video.h264", "video.mp4"):
            if (path / n).exists():
                return path / n
        raise SystemExit(f"no video in {path}")
    return path


def iter_gray_frames(video: Path, step: int = 1) -> Iterator[Tuple[int, np.ndarray]]:
    """(frame index, HxW uint8) for every step-th frame, decoded with ffmpeg, display order."""
    from quest_to_v2s import ffmpeg, video_size

    W, H = video_size(video)
    fmt = {".hevc": ["-f", "hevc"], ".h265": ["-f", "hevc"], ".h264": ["-f", "h264"]}.get(video.suffix, [])
    p = subprocess.Popen([ffmpeg(), "-v", "error"] + fmt + ["-i", str(video), "-fps_mode", "passthrough",
                          "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
    n = W * H
    i = 0
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            if i % step == 0:
                yield i, np.frombuffer(buf, np.uint8).reshape(H, W)
            i += 1
    finally:
        if p.poll() is None:
            p.kill()  # stopped early: don't let ffmpeg write into a closed pipe
        p.stdout.close()
        p.wait()


def make_detector(spec: BoardSpec):
    c = cv()
    cp = c.aruco.CharucoParameters()
    cp.tryRefineMarkers = True
    dp = c.aruco.DetectorParameters()
    dp.cornerRefinementMethod = c.aruco.CORNER_REFINE_NONE  # ChArUco refines the chessboard corners itself
    return c.aruco.CharucoDetector(spec.board(), cp, dp)


def detect(gray: np.ndarray, det, min_corners: int = 8) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """(corners Nx2 float64 px, ids N) of the interior corners seen, or None."""
    corners, ids, _, _ = det.detectBoard(gray)
    if ids is None or len(ids) < min_corners:
        return None
    return corners.reshape(-1, 2).astype(np.float64), ids.reshape(-1).astype(int)


# --- view selection -----------------------------------------------------------------------------

def _pose_bin(obj_xy: np.ndarray, uv: np.ndarray) -> int:
    """A coarse bin of how the board is tilted in the image: frontal, or tilted (2 strengths) about
    one of 4 axis directions. Tilted views are what pin down the focal length with a flat target."""
    c = cv()
    Hm, _ = c.findHomography(obj_xy, uv, 0)
    if Hm is None:
        return 0
    p = obj_xy.mean(0)
    w = Hm[2] @ np.array([p[0], p[1], 1.0])
    J = (Hm[:2, :2] - np.outer((Hm[:2] @ np.array([p[0], p[1], 1.0])) / w, Hm[2, :2])) / w
    U, s, _ = np.linalg.svd(J)
    a = s[1] / s[0]
    if a > 0.92:
        return 0
    ang = np.arctan2(U[1, 1], U[0, 1]) % np.pi  # direction of the foreshortened axis
    return 1 + (0 if a > 0.8 else 4) + int(ang / (np.pi / 4)) % 4


def select_views(dets: Dict[int, Tuple[np.ndarray, np.ndarray]], spec: BoardSpec, size: Tuple[int, int],
                 max_views: int = 60, grid: Tuple[int, int] = (6, 10), min_gap: int = 4) -> List[int]:
    """Greedy pick of frames that cover the image (grid cells hit by corners) and a spread of board
    tilts, skipping near-duplicate neighbours in time."""
    W, H = size
    obj = spec.corners_m()
    cand = []
    for f, (uv, ids) in dets.items():
        cells = set(np.unique(np.clip((uv[:, 0] / W * grid[0]).astype(int), 0, grid[0] - 1) * grid[1]
                              + np.clip((uv[:, 1] / H * grid[1]).astype(int), 0, grid[1] - 1)).tolist())
        cand.append((f, cells, _pose_bin(obj[ids, :2], uv), len(ids)))
    hits = np.zeros(grid[0] * grid[1])
    bins = np.zeros(9)
    chosen: List[int] = []
    left = {c[0]: c for c in cand}
    while left and len(chosen) < max_views:
        best, best_s = None, 1e-6
        for f, cells, b, n in left.values():
            if any(abs(f - g) < min_gap for g in chosen):
                continue
            s = sum(1.0 / (1.0 + hits[c]) ** 2 for c in cells) + 3.0 / (1.0 + bins[b]) + 0.01 * n
            if s > best_s:
                best, best_s = f, s
        if best is None:
            break
        f, cells, b, _ = left.pop(best)
        chosen.append(f)
        for c_ in cells:
            hits[c_] += 1
        bins[b] += 1
    return sorted(chosen)


# --- calibration --------------------------------------------------------------------------------

def _crit(n=200, eps=1e-10):
    c = cv()
    return (c.TERM_CRITERIA_COUNT + c.TERM_CRITERIA_EPS, n, eps)


def project(model: str, K, dist, obj: np.ndarray, rvec, tvec) -> np.ndarray:
    c = cv()
    if model == "fisheye":
        uv, _ = c.fisheye.projectPoints(obj.reshape(-1, 1, 3), rvec, tvec, np.asarray(K, float), np.asarray(dist, float))
    else:
        uv, _ = c.projectPoints(obj, rvec, tvec, np.asarray(K, float), np.asarray(dist, float))
    return uv.reshape(-1, 2)


def _calibrate_once(model: str, obj: List[np.ndarray], img: List[np.ndarray], size, K0=None):
    c = cv()
    if model == "pinhole":
        rms, K, D, rv, tv = c.calibrateCamera([o.astype(np.float32) for o in obj], [u.astype(np.float32) for u in img],
                                              size, None, None, flags=0, criteria=_crit(100, 1e-9))
        D = D.reshape(-1)[:5]
    elif model == "fisheye":
        flags = c.fisheye.CALIB_RECOMPUTE_EXTRINSIC | c.fisheye.CALIB_FIX_SKEW
        K = np.array(K0, float) if K0 is not None else np.array([[size[0], 0, size[0] / 2], [0, size[0], size[1] / 2], [0, 0, 1.0]])
        flags |= c.fisheye.CALIB_USE_INTRINSIC_GUESS
        rms, K, D, rv, tv = c.fisheye.calibrate([o.reshape(-1, 1, 3) for o in obj], [u.reshape(-1, 1, 2) for u in img],
                                                size, K, np.zeros((4, 1)), flags=flags, criteria=_crit())
        D = D.reshape(-1)
    else:
        raise ValueError(model)
    per = np.array([np.sqrt(np.mean(np.sum((project(model, K, D, o, r, t) - u) ** 2, 1)))
                    for o, u, r, t in zip(obj, img, rv, tv)])
    rms = float(np.sqrt(np.sum([p ** 2 * len(o) for p, o in zip(per, obj)]) / sum(len(o) for o in obj)))
    return rms, np.asarray(K, float), np.asarray(D, float), per


def calibrate(model: str, views: Dict[int, Tuple[np.ndarray, np.ndarray]], spec: BoardSpec, size: Tuple[int, int],
              K0=None, reject: bool = True) -> Dict:
    """Calibrate on the given views; drop views whose RMS is > max(3x median, 1 px) and refit (twice at most)."""
    obj_all = spec.corners_m()
    frames = sorted(views)
    dropped: List[int] = []
    for _ in range(3):
        obj = [obj_all[views[f][1]] for f in frames]
        img = [views[f][0] for f in frames]
        rms, K, D, per = _calibrate_once(model, obj, img, size, K0)
        bad = per > max(3 * np.median(per), 1.0)
        if not reject or not bad.any() or len(frames) - bad.sum() < 8:
            break
        dropped += [f for f, b in zip(frames, bad) if b]
        frames = [f for f, b in zip(frames, bad) if not b]
        K0 = K
    return {"model": model, "K": K, "dist": D, "rms_px": rms, "frames": frames, "dropped": dropped,
            "per_view_rms_px": per, "n_corners": int(sum(len(views[f][1]) for f in frames))}


def pixel_rays(model: str, K, dist, uv: np.ndarray) -> np.ndarray:
    """Unit rays (camera frame) through pixels uv (N,2). Fisheye rays stay valid near/above 90 deg."""
    c = cv()
    uv = np.asarray(uv, np.float64).reshape(-1, 1, 2)
    K = np.asarray(K, float)
    dist = np.asarray(dist, float)
    if model == "fisheye":
        # invert theta_d = theta (1 + k1 t^2 + k2 t^4 + k3 t^6 + k4 t^8) ourselves (Newton): OpenCV's
        # undistortPoints returns tan(theta), which breaks near 90 deg
        xd = (uv[:, 0, 0] - K[0, 2]) / K[0, 0]
        yd = (uv[:, 0, 1] - K[1, 2]) / K[1, 1]
        xd = xd - K[0, 1] / K[0, 0] * yd  # skew (0 here)
        td = np.hypot(xd, yd)
        th = td.copy()
        k = np.r_[dist.reshape(-1)[:4], np.zeros(4)][:4]
        for _ in range(30):
            t2 = th * th
            f = th * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3])))) - td
            df = 1 + t2 * (3 * k[0] + t2 * (5 * k[1] + t2 * (7 * k[2] + 9 * t2 * k[3])))
            th = th - f / np.where(np.abs(df) < 1e-9, 1e-9, df)
        phi = np.arctan2(yd, xd)
        return np.stack([np.sin(th) * np.cos(phi), np.sin(th) * np.sin(phi), np.cos(th)], 1)
    xy = c.undistortPoints(uv, K, dist, None, np.eye(3), np.eye(3), _crit(100, 1e-12)).reshape(-1, 2)
    r = np.c_[xy, np.ones(len(xy))]
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def fov_deg(model: str, K, dist, size: Tuple[int, int]) -> Dict[str, float]:
    W, H = size
    e = 0.5  # the outer edges of the edge pixels
    def ang(a, b):
        r = pixel_rays(model, K, dist, np.array([a, b]))
        return float(np.degrees(np.arccos(np.clip(r[0] @ r[1], -1, 1))))
    return {"h": round(ang((-e, (H - 1) / 2), (W - 1 + e, (H - 1) / 2)), 2),
            "v": round(ang(((W - 1) / 2, -e), ((W - 1) / 2, H - 1 + e)), 2),
            "d": round(ang((-e, -e), (W - 1 + e, H - 1 + e)), 2)}


def max_distortion_px(model: str, K, dist, size: Tuple[int, int]) -> float:
    """Largest shift, over the image border and a grid, between a pixel and where a distortion-free
    camera with the same K would put that ray (rays beyond 75 deg off-axis skipped)."""
    W, H = size
    g = np.stack(np.meshgrid(np.linspace(0, W - 1, 25), np.linspace(0, H - 1, 41)), -1).reshape(-1, 2)
    r = pixel_rays(model, K, dist, g)
    ok = r[:, 2] > np.cos(np.radians(75))
    K = np.asarray(K, float)
    p = (K @ (r[ok] / r[ok, 2:3]).T).T[:, :2]
    return float(np.max(np.linalg.norm(p - g[ok], axis=1))) if ok.any() else float("nan")


def undistort_maps(calib: Dict, size: Optional[Tuple[int, int]] = None):
    """(map_x, map_y, K_new) to remap a frame of this calibration's size to a distortion-free pinhole
    with the same focal lengths and a centred principal point (wide fisheye corners get cropped)."""
    c = cv()
    W, H = size or tuple(calib["image_size"])
    K = np.asarray(calib["K"], float)
    D = np.asarray(calib["dist"], float)
    Kn = np.array([[K[0, 0], 0, (W - 1) / 2], [0, K[1, 1], (H - 1) / 2], [0, 0, 1.0]])
    if calib["model"] == "fisheye":
        mx, my = c.fisheye.initUndistortRectifyMap(K, D.reshape(4, 1), np.eye(3), Kn, (W, H), c.CV_32FC1)
    else:
        mx, my = c.initUndistortRectifyMap(K, D, None, Kn, (W, H), c.CV_32FC1)
    return mx, my, Kn


# --- the calibration file -----------------------------------------------------------------------

def calib_path(name: str) -> Path:
    return CALIB_DIR / f"rayban_gen2_{slug(name)}.json"


def slug(s: str) -> str:
    import re

    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_") or "glasses"


def load_calib(path: Path) -> Dict:
    d = json.loads(Path(path).read_text())
    if d.get("format") != FORMAT:
        raise ValueError(f"{path}: not a {FORMAT} file")
    return d


def scale_calib(calib: Dict, size: Tuple[int, int], tol: float = 0.005) -> Optional[Dict]:
    """The calibration for a stream of another size with the same aspect (e.g. MEDIUM 504x896 from a
    HIGH 720x1280 calibration). Assumes the smaller stream is the same crop, scaled: unverified for
    DAT, so flagged in the converter. None when the aspect differs."""
    W0, H0 = calib["image_size"]
    W, H = size
    if (W, H) == (W0, H0):
        return calib
    sx, sy = W / W0, H / H0
    if abs(sx / sy - 1) > tol:
        return None
    K = np.asarray(calib["K"], float).copy()
    # pixel centres at integers: u' = (u + 0.5) * s - 0.5
    K[0, 0] *= sx
    K[1, 1] *= sy
    K[0, 1] *= sx
    K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
    K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    return {**calib, "K": K.tolist(), "image_size": [W, H], "scaled_from": [W0, H0]}


def prior_head() -> Dict:
    T = np.eye(4)
    T[:3, 3] = PRIOR_CAM_IN_HEAD_M
    return {"source": "prior", "T_head_cam": T.tolist(),
            "note": "geometry prior (left-temple camera, Wayfarer-like front), not measured: ~+-15 mm, ~+-10 deg",
            **head_summary(T)}


def head_summary(T) -> Dict:
    T = np.asarray(T, float)
    z = T[:3, 2]  # the camera's optical axis in the head frame
    x = T[:3, 0]
    return {"cam_in_head_mm": [round(float(v) * 1e3, 1) for v in T[:3, 3]],
            "cam_pitch_down_deg": round(float(np.degrees(np.arctan2(z[1], z[2]))), 2),
            "cam_yaw_right_deg": round(float(np.degrees(np.arctan2(z[0], z[2]))), 2),
            "cam_roll_deg": round(float(np.degrees(np.arctan2(x[1], x[0]))), 2)}


def run_intrinsics(src: Path, spec: BoardSpec, model: str = "auto", step: int = 1, max_views: int = 60,
                   name: str = "glasses", min_gap: int = 4) -> Dict:
    video = video_source(src)
    det = make_detector(spec)
    dets: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    size = None
    n = 0
    for i, g in iter_gray_frames(video, step):
        size = (g.shape[1], g.shape[0])
        n += 1
        d = detect(g, det)
        if d is not None:
            dets[i] = d
    if size is None:
        raise SystemExit(f"no frames decoded from {video}")
    res = calibrate_views(dets, spec, size, model=model, max_views=max_views, min_gap=max(1, min_gap // step))
    take_meta = {}
    if (Path(src) / "take.json").exists():
        take_meta = json.loads((Path(src) / "take.json").read_text())
    stream = {**STREAM, "width": size[0], "height": size[1]}
    if take_meta:
        stream.update({k: take_meta[k] for k in ("fps", "codec") if k in take_meta})
        stream["quality"] = take_meta.get("video_quality", stream["quality"])
    res.update({"glasses": name, "stream": stream,
                "input": {"video": str(video), "take_id": take_meta.get("take_id"), "frames_decoded": n,
                          "frames_with_board": len(dets), "step": step}})
    return res


def calibrate_views(dets: Dict[int, Tuple[np.ndarray, np.ndarray]], spec: BoardSpec, size: Tuple[int, int],
                    model: str = "auto", max_views: int = 60, min_gap: int = 4) -> Dict:
    """Pick views, fit the model(s), check consistency; a dict ready for the calibration file."""
    if len(dets) < 8:
        raise SystemExit(f"the board was found in only {len(dets)} frames (need >= 8; aim for 30+): closer, better light, "
                         "slower moves, check --squares / --dictionary match the printed board")
    chosen = select_views(dets, spec, size, max_views=max_views, min_gap=min_gap)
    views = {f: dets[f] for f in chosen}
    fits: Dict[str, Dict] = {}
    if model in ("auto", "pinhole"):
        fits["pinhole"] = calibrate("pinhole", views, spec, size)
    if model in ("auto", "fisheye"):
        K0 = fits["pinhole"]["K"] if "pinhole" in fits else None
        try:
            fits["fisheye"] = calibrate("fisheye", views, spec, size, K0=K0)
        except Exception as e:  # OpenCV's fisheye fit fails on ill-conditioned view sets
            if model == "fisheye":
                raise
            fits["fisheye_error"] = {"error": str(e)[-300:]}
    pick = model
    if model == "auto":
        fe = fits.get("fisheye")
        pick = "fisheye" if fe is not None and fe["rms_px"] < 0.85 * fits["pinhole"]["rms_px"] else "pinhole"
    best = fits[pick]
    # consistency: fit even and odd views separately
    fr = best["frames"]
    halves = []
    for part in (fr[0::2], fr[1::2]):
        try:
            h = calibrate(pick, {f: views[f] for f in part}, spec, size, K0=best["K"], reject=False)
            halves.append(h["K"])
        except Exception:
            pass
    K = best["K"]
    split = None
    if len(halves) == 2:
        a, b = halves
        split = {"focal_diff_pct": round(float(max(abs(a[0, 0] - b[0, 0]) / K[0, 0], abs(a[1, 1] - b[1, 1]) / K[1, 1]) * 100), 2),
                 "centre_diff_px": round(float(np.hypot(a[0, 2] - b[0, 2], a[1, 2] - b[1, 2])), 1)}
    # image coverage of the corners used
    allpts = np.concatenate([views[f][0] for f in fr])
    W, H = size
    gx, gy = 6, 10
    cells = np.unique(np.clip((allpts[:, 0] / W * gx).astype(int), 0, gx - 1) * gy + np.clip((allpts[:, 1] / H * gy).astype(int), 0, gy - 1))
    md = max_distortion_px(pick, K, best["dist"], size)
    checks = {"fx_over_fy": round(float(K[0, 0] / K[1, 1]), 4), "coverage_frac": round(len(cells) / (gx * gy), 2),
              "split_half": split, "max_distortion_px": round(md, 1),
              "stream_looks_undistorted": bool(md < 1.0),
              "principal_point_offset_px": [round(float(K[0, 2] - (W - 1) / 2), 1), round(float(K[1, 2] - (H - 1) / 2), 1)]}
    warn = []
    if best["rms_px"] > 1.0:
        warn.append(f"RMS {best['rms_px']:.2f} px > 1 px: blur / compression / a board that isn't flat? Re-record slower, better light")
    if checks["coverage_frac"] < 0.6:
        warn.append(f"board corners covered only {checks['coverage_frac']:.0%} of the image: move the board into the corners and edges")
    if split and (split["focal_diff_pct"] > 2 or split["centre_diff_px"] > 15):
        warn.append(f"halves disagree ({split}): more varied tilts, or the stream crop / stabilisation moves")
    if abs(checks["fx_over_fy"] - 1) > 0.02:
        warn.append(f"fx/fy = {checks['fx_over_fy']}: non-square pixels, i.e. the stream is scaled anamorphically")
    def pack(f):
        return {"K": np.round(f["K"], 4).tolist(), "dist": np.round(f["dist"], 8).tolist(), "rms_px": round(f["rms_px"], 4),
                "n_views": len(f["frames"]), "fov_deg": fov_deg(f["model"], f["K"], f["dist"], size)}
    return {
        "format": FORMAT, "device": "rayban_meta_gen2", "camera": "left temple (DAT stream)",
        "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "tool": "scripts/capture/calib_rayban.py",
        "image_size": [W, H], "model": pick, "K": np.round(K, 4).tolist(),
        "dist": np.round(best["dist"], 8).tolist(), "dist_names": DIST_NAMES[pick],
        "rms_px": round(best["rms_px"], 4), "n_views": len(fr), "n_corners": best["n_corners"],
        "views": fr, "views_dropped": best["dropped"],
        "per_view_rms_px": np.round(best["per_view_rms_px"], 3).tolist(),
        "fov_deg": fov_deg(pick, K, best["dist"], size), "checks": checks, "warnings": warn,
        "fits": {m: pack(f) for m, f in fits.items() if m in DIST_NAMES},
        **({"fisheye_error": fits["fisheye_error"]["error"]} if "fisheye_error" in fits else {}),
        "board": asdict(spec), "head": prior_head(),
        "conventions": {"pixels": "OpenCV: pixel centres at integers, origin top-left of the decoded portrait frame",
                        "camera": "OpenCV: x right, y down, z forward",
                        "head": "origin midway between the pupils; x wearer's right, y down, z straight-ahead gaze",
                        "T_head_cam": "p_head = T_head_cam @ p_cam"},
    }


# --- camera -> head -----------------------------------------------------------------------------

def board_pose(calib: Dict, spec: BoardSpec, uv: np.ndarray, ids: np.ndarray):
    """(R, t) of the board in the camera frame (p_cam = R p_board + t), from one detection."""
    c = cv()
    rays = pixel_rays(calib["model"], calib["K"], calib["dist"], uv)
    xy = (rays[:, :2] / rays[:, 2:3]).reshape(-1, 1, 2)
    obj = spec.corners_m()[ids]
    ok, rv, tv = c.solvePnP(obj, xy, np.eye(3), None, flags=c.SOLVEPNP_IPPE)
    if not ok:
        return None
    ok, rv, tv = c.solvePnP(obj, xy, np.eye(3), None, rv, tv, True, c.SOLVEPNP_ITERATIVE)
    R, _ = c.Rodrigues(rv)
    return R, tv.reshape(3)


def target_observation(calib: Dict, spec: BoardSpec, frames: Iterator[Tuple[int, np.ndarray]]) -> Dict:
    """Median board centre and board x axis in the camera frame over a take (the wearer fixates the centre)."""
    det = make_detector(spec)
    P, X = [], []
    for _, g in frames:
        d = detect(g, det, min_corners=12)
        if d is None:
            continue
        pose = board_pose(calib, spec, *d)
        if pose is None:
            continue
        R, t = pose
        P.append(R @ spec.centre_m() + t)
        X.append(R[:, 0])
    if len(P) < 3:
        raise SystemExit("the board was found in < 3 frames of a head take: closer / bigger board / better light")
    P, X = np.array(P), np.array(X)
    x = np.median(X, 0)
    return {"P_cam": np.median(P, 0), "x_cam": x / np.linalg.norm(x), "n": len(P),
            "spread_mm": float(np.median(np.linalg.norm(P - np.median(P, 0), axis=1)) * 1e3)}


def head_from_targets(obs: Sequence[Tuple[np.ndarray, np.ndarray, float]], vertex_m: float = 0.012) -> Dict:
    """T_head_cam from fixation targets: obs = [(board centre in camera frame, board x axis in camera
    frame, wall-to-lens-front distance m)]. Two or more distances: the gaze line is fitted through the
    centres and the eyes sit (distance + vertex) back along it. One distance: the eyes come from the
    geometry prior and only the gaze direction is measured. Roll from the board's x axis (hang it level)."""
    P = np.array([o[0] for o in obs], float)
    Xb = np.array([o[1] for o in obs], float)
    d = np.array([o[2] for o in obs], float) + vertex_m
    if np.ptp(d) >= 0.1:
        A = np.c_[np.ones(len(d)), d]
        coef, *_ = np.linalg.lstsq(A, P, rcond=None)  # P_i = e + d_i g  (least squares in e, g)
        e, g = coef[0], coef[1]
        g = g / np.linalg.norm(g)
        e = np.mean(P - d[:, None] * g, 0)
        res = np.linalg.norm(P - (e + d[:, None] * g), axis=1)
        how = f"gaze line through {len(d)} fixation targets at {np.round(d - vertex_m, 3).tolist()} m"
        resid = float(res.max() * 1e3)
    else:
        T0 = np.asarray(prior_head()["T_head_cam"])
        e = -T0[:3, :3].T @ T0[:3, 3]  # the eye midpoint in the camera frame, from the prior
        g = np.mean(P, 0) - e
        g = g / np.linalg.norm(g)
        how = "one distance: eye position from the geometry prior, gaze direction measured"
        resid = None
    if g[2] < 0:
        g = -g
    x = np.mean(Xb, 0)
    x = x - (x @ g) * g
    x /= np.linalg.norm(x)
    y = np.cross(g, x)
    R_cam_head = np.stack([x, y, g], 1)  # head axes in camera coordinates
    R = R_cam_head.T
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = -R @ e
    return {"source": "fixation", "method": how, "vertex_mm": vertex_m * 1e3, "T_head_cam": np.round(T, 6).tolist(),
            "eye_in_cam_mm": np.round(e * 1e3, 1).tolist(), "line_fit_resid_mm": resid, **head_summary(T)}


def head_measured(cam_in_head_mm: Sequence[float], pitch_down_deg: float = 0.0, yaw_right_deg: float = 0.0) -> Dict:
    p, y = np.radians(pitch_down_deg), np.radians(yaw_right_deg)
    Rx = np.array([[1, 0, 0], [0, np.cos(p), np.sin(p)], [0, -np.sin(p), np.cos(p)]])  # +p: axis tips down (+y)
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])  # +y: axis turns right (+x)
    T = np.eye(4)
    T[:3, :3] = Ry @ Rx
    T[:3, 3] = np.asarray(cam_in_head_mm, float) / 1e3
    return {"source": "measured", "T_head_cam": np.round(T, 6).tolist(),
            "note": "ruler measurement of the camera lens in the head frame", **head_summary(T)}


# --- CLI ----------------------------------------------------------------------------------------

def _spec(a) -> BoardSpec:
    c, r = (int(v) for v in a.squares.lower().split("x"))
    return BoardSpec(c, r, a.square_mm, a.marker_mm, a.dictionary)


def _board_args(p, from_file: bool = False):
    p.add_argument("--squares", default=None if from_file else "7x9", help="squares across x down (default 7x9)")
    p.add_argument("--square-mm", type=float, default=None if from_file else 26.0, help="measured printed square size")
    p.add_argument("--marker-mm", type=float, default=None if from_file else 19.0)
    p.add_argument("--dictionary", default=None if from_file else "DICT_5X5_100")


def summary(c: Dict) -> Dict:
    out = {k: c.get(k) for k in ("glasses", "model", "image_size", "rms_px", "n_views", "fov_deg", "warnings")}
    K = c["K"]
    out["fx_fy_cx_cy"] = [K[0][0], K[1][1], K[0][2], K[1][2]]
    out["dist"] = dict(zip(c["dist_names"], c["dist"]))
    out["checks"] = c.get("checks")
    out["fits_rms_px"] = {m: f["rms_px"] for m, f in c.get("fits", {}).items()}
    out["head"] = {k: v for k, v in c.get("head", {}).items() if k != "T_head_cam"}
    return out


def write_preview(calib: Dict, src: Path, out: Path) -> None:
    """One calibration frame, raw | undistorted, side by side, for eyeballing straight edges."""
    c = cv()
    f = calib["views"][len(calib["views"]) // 2]
    for i, g in iter_gray_frames(video_source(src)):
        if i == f:
            mx, my, _ = undistort_maps(calib, (g.shape[1], g.shape[0]))
            u = c.remap(g, mx, my, c.INTER_LINEAR)
            c.imwrite(str(out), np.hstack([g, np.full((g.shape[0], 8), 255, np.uint8), u]), [c.IMWRITE_JPEG_QUALITY, 85])
            return


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("board", help="write a printable ChArUco board (PDF at exact size + PNG)")
    _board_args(b)
    b.add_argument("--paper", choices=sorted(PAPER_MM), default="a4")
    b.add_argument("--out", default=None, help="output stem (default capture/calib/<board>_<paper>)")
    i = sub.add_parser("intrinsics", help="calibrate K + distortion from a take (or video) of the board")
    i.add_argument("take", help="take directory pulled off the phone (video.hevc), or a video file")
    i.add_argument("--name", required=True, help="which glasses: serial or a sticker name (-> rayban_gen2_<name>.json)")
    i.add_argument("--model", choices=["auto", "pinhole", "fisheye"], default="auto")
    i.add_argument("--step", type=int, default=1, help="use every n-th frame")
    i.add_argument("--max-views", type=int, default=60)
    i.add_argument("--min-gap", type=int, default=4, help="frames between two picked views (near-duplicates)")
    i.add_argument("--out", default=None)
    i.add_argument("--no-preview", action="store_true")
    _board_args(i)
    h = sub.add_parser("head", help="camera -> head extrinsic into an existing calibration file")
    h.add_argument("calib")
    h.add_argument("--at", action="append", default=[], metavar="TAKE:DIST_M",
                   help="a take looking at the board centre, and the wall-to-lens-front distance (m)")
    h.add_argument("--measured", default=None, metavar="X,Y,Z", help="camera lens in the head frame, mm (x right, y down, z fwd)")
    h.add_argument("--pitch-deg", type=float, default=0.0, help="with --measured: camera axis pitched down by")
    h.add_argument("--vertex-mm", type=float, default=12.0, help="lens front to eyes")
    h.add_argument("--prior", action="store_true", help="reset to the geometry prior")
    _board_args(h, from_file=True)
    s = sub.add_parser("show")
    s.add_argument("calib")
    a = ap.parse_args(argv)

    if a.cmd == "board":
        spec = _spec(a)
        stem = Path(a.out) if a.out else CALIB_DIR / f"{spec.label()}_{a.paper}"
        pdf, png = write_board(stem, spec, a.paper)
        print(f"wrote {pdf} and {png}\nPrint the PDF at 100% / Actual size on {a.paper.upper()}; check the 100 mm bar; "
              f"glue or tape it flat on stiff card. If a square isn't {spec.square_mm:g} mm, pass --square-mm <measured>.")
        return
    if a.cmd == "intrinsics":
        spec = _spec(a)
        res = run_intrinsics(Path(a.take), spec, a.model, a.step, a.max_views, a.name, a.min_gap)
        out = Path(a.out) if a.out else calib_path(a.name)
        if out.exists():
            old = json.loads(out.read_text())
            if old.get("head", {}).get("source") in ("fixation", "measured"):
                res["head"] = old["head"]  # keep a measured extrinsic across re-calibrations
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1))
        if not a.no_preview:
            write_preview(res, Path(a.take), out.with_suffix(".preview.jpg"))
        print(json.dumps(summary(res), indent=1))
        print(f"wrote {out}")
        return
    if a.cmd == "head":
        path = Path(a.calib)
        calib = load_calib(path)
        bd = calib["board"]
        spec = BoardSpec(**{**bd, **{k: v for k, v in (("square_mm", a.square_mm), ("marker_mm", a.marker_mm),
                                                         ("dictionary", a.dictionary)) if v is not None}})
        if a.squares:
            spec.cols, spec.rows = (int(v) for v in a.squares.lower().split("x"))
        if a.prior:
            head = prior_head()
        elif a.measured:
            head = head_measured([float(v) for v in a.measured.split(",")], a.pitch_deg)
        elif a.at:
            obs, info = [], []
            for item in a.at:
                take, dist = item.rsplit(":", 1)
                v = video_source(Path(take))
                W, H = calib["image_size"]
                from quest_to_v2s import video_size

                size = video_size(v)
                cal = scale_calib(calib, size)
                if cal is None:
                    raise SystemExit(f"{take}: frame size {size} doesn't match the calibration {W}x{H}")
                o = target_observation(cal, spec, iter_gray_frames(v))
                obs.append((o["P_cam"], o["x_cam"], float(dist)))
                info.append({"take": str(take), "dist_m": float(dist), "frames": o["n"], "head_steady_mm": round(o["spread_mm"], 1)})
            head = head_from_targets(obs, a.vertex_mm / 1e3)
            head["takes"] = info
        else:
            raise SystemExit("head: pass --at TAKE:DIST (twice or more), --measured X,Y,Z or --prior")
        calib["head"] = head
        path.write_text(json.dumps(calib, indent=1))
        print(json.dumps({k: v for k, v in head.items() if k != "T_head_cam"}, indent=1))
        print(f"updated {path}")
        return
    if a.cmd == "show":
        print(json.dumps(summary(load_calib(Path(a.calib))), indent=1))


if __name__ == "__main__":
    main()
