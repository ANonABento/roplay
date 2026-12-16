"""The robot's ball tracker: the G2's head stereo pair -> the ball in the table frame.

Behind the same interface as the twin's `SimBallTracker` (`poll(now)` -> `BallObservation`s), so the
rally runs on it unchanged. Per frame pair (the head stereo publishes 1920x1536 JPEG at 30 Hz):

1. decode each JPEG at reduced scale (JPEG's own DCT scaling: 1/2 by default, ~4x less work);
2. find orange blobs -- colour *ratios*, so shading doesn't matter: red high, blue far below red,
   green in between (skin is too unsaturated, the red paddle too little green, the table blue) --
   inside a window around where the ball is predicted, or the whole frame when there's no track;
3. pair left and right blobs by triangulation: the pair whose rays pass closest (epipolar check) at a
   plausible range and blob size wins (nearest to the prediction when there are several);
4. triangulate (closest point between the rays) -> head -> table frame, with stereo covariance:
   depth sigma = z^2 / (f B) * disparity sigma (B = 6 cm: depth is the weak axis far away).

Latency: an observation is handed out `transport_s` + the measured processing time after capture.
The camera models (intrinsics) must be read from the robot on robot day stage 1 (the GDK only gave the
head colour / depth / wrist ones so far); the mounts are the factory calibration
(data/robot/g2_2026-11-28/sensor_extrinsics.json). Twin test harness: roplay.rally.stereo_sim.
"""

from __future__ import annotations

import io
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import ndimage

from roplay.rally.schemas import BallObservation

BALL_R = 0.020
G_TABLE = np.array([0.0, 0.0, -9.81])  # gravity in the table frame (z up)
PRED_GATE_M = 0.6  # with a track: a fix this far from the prediction isn't the ball (a paddle
# reversal moves it ~2 v dt ~ 0.35 m off a straight-on prediction at 5 m/s, 30 Hz)
Image = Union[np.ndarray, bytes]  # RGB uint8 (H, W, 3) or JPEG bytes


def quat_xyzw_to_R(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


@dataclass
class PinholeCam:
    """OpenCV convention: x right, y down, z forward. dist = k1 k2 p1 p2 k3 (as the GDK reports)."""
    fx: float
    fy: float
    cx: float
    cy: float
    size: Tuple[int, int]  # (w, h)
    T_head: np.ndarray  # camera pose in head_link3 (p_head = T_head @ p_cam)
    dist: np.ndarray = field(default_factory=lambda: np.zeros(5))

    def project(self, p_cam: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(p_cam)
        x, y = p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]
        k1, k2, p1, p2, k3 = self.dist
        r2 = x * x + y * y
        rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
        xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        return np.column_stack([self.fx * xd + self.cx, self.fy * yd + self.cy])

    def ray(self, uv) -> np.ndarray:
        """Unit ray (camera frame) through pixel uv, undistorted (fixed-point inverse)."""
        xd, yd = (uv[0] - self.cx) / self.fx, (uv[1] - self.cy) / self.fy
        x, y = xd, yd
        k1, k2, p1, p2, k3 = self.dist
        if np.any(self.dist):
            for _ in range(8):
                r2 = x * x + y * y
                rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
                x = (xd - 2 * p1 * x * y - p2 * (r2 + 2 * x * x)) / rad
                y = (yd - p1 * (r2 + 2 * y * y) - 2 * p2 * x * y) / rad
        d = np.array([x, y, 1.0])
        return d / np.linalg.norm(d)


@dataclass
class StereoRig:
    left: PinholeCam
    right: PinholeCam

    @property
    def T_lr(self) -> np.ndarray:
        """The right camera's pose in the left camera's frame."""
        return np.linalg.inv(self.left.T_head) @ self.right.T_head

    @property
    def baseline(self) -> float:
        return float(np.linalg.norm(self.T_lr[:3, 3]))

    @classmethod
    def from_robot(cls, intrinsics: dict, extrinsics: Union[str, Path, dict]) -> "StereoRig":
        """intrinsics: {"left": {"intrinsic": [fx, fy, cx, cy], "distortion": [...], "size": [w, h]},
        "right": {...}} (GDK Camera.get_camera_intrinsic for the head stereo, robot day stage 1);
        extrinsics: the factory TF dump (kHeadLeftStereoToHeadLink3 / kHeadRightStereoToHeadLink3)."""
        ex = extrinsics if isinstance(extrinsics, dict) else json.loads(Path(extrinsics).read_text())
        cams = []
        for side, key in (("left", "kHeadLeftStereoToHeadLink3"), ("right", "kHeadRightStereoToHeadLink3")):
            k = intrinsics[side]
            m = ex[key]
            cams.append(PinholeCam(*k["intrinsic"], size=tuple(k["size"]),
                                   T_head=pose(quat_xyzw_to_R(m["q_xyzw"]), m["t"]),
                                   dist=np.array((list(k.get("distortion", [])) + [0.0] * 5)[:5], float)))
        return cls(*cams)


@dataclass
class Blob:
    u: float  # full-resolution pixel
    v: float
    r_px: float  # equivalent radius (full resolution)
    elong: float  # bbox long / short side (motion blur stretches the ball)


def decode(img: Image, scale: int) -> np.ndarray:
    """RGB at 1/scale. JPEG bytes decode at reduced size directly (DCT scaling: cheap)."""
    if isinstance(img, np.ndarray):
        return img[::scale, ::scale] if scale > 1 else img
    try:
        import cv2  # the Thor's python has OpenCV

        flag = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4}[scale]
        bgr = cv2.imdecode(np.frombuffer(img, np.uint8), flag)
        return bgr[:, :, ::-1]
    except ImportError:
        from PIL import Image as PILImage

        im = PILImage.open(io.BytesIO(img))
        im.draft("RGB", (im.size[0] // scale, im.size[1] // scale))
        a = np.asarray(im.convert("RGB"))
        return a


def orange_mask(rgb: np.ndarray) -> np.ndarray:
    k = _mask_jit()
    if k is not None and rgb.dtype == np.uint8 and rgb.ndim == 3:
        return k(rgb)
    return orange_mask_np(rgb)


def orange_mask_np(rgb: np.ndarray) -> np.ndarray:
    """The reference (numpy). int16 holds every term: 255 * 100 = 25500."""
    r, g, b = (rgb[..., i].astype(np.int16) for i in range(3))
    return (r > 90) & ((r - b) * 100 > 60 * r) & (g * 100 > 40 * r) & (g * 100 < 80 * r)


USE_MASK_JIT = True  # 12-16: one compiled pass, the same mask bit for bit (960x768: 1.9 -> 0.6 ms on the Mac)
_MASK_JIT = None


def _mask_jit():
    global _MASK_JIT
    if not USE_MASK_JIT:
        return None
    if _MASK_JIT is None:
        try:
            import os

            if os.environ.get("ROPLAY_NO_JIT"):
                raise ImportError
            import numba

            @numba.njit(cache=True, nogil=True)
            def k(rgb):
                h, w = rgb.shape[0], rgb.shape[1]
                m = np.zeros((h, w), np.bool_)
                for i in range(h):
                    for j in range(w):
                        r, g, b = np.int32(rgb[i, j, 0]), np.int32(rgb[i, j, 1]), np.int32(rgb[i, j, 2])
                        if r > 90 and (r - b) * 100 > 60 * r and g * 100 > 40 * r and g * 100 < 80 * r:
                            m[i, j] = True
                return m

            _MASK_JIT = k
        except Exception:  # noqa: BLE001 -- numba missing: the numpy reference
            _MASK_JIT = False
    return _MASK_JIT or None


def find_blobs(rgb: np.ndarray, scale: int, roi: Optional[Tuple[int, int, int, int]] = None,
               min_area: int = 3, max_blobs: int = 6) -> List[Blob]:
    """Orange blobs in an image at 1/scale; roi = (u0, v0, u1, v1) in that image's pixels."""
    u0, v0 = 0, 0
    if roi is not None:
        u0, v0, u1, v1 = roi
        rgb = rgb[v0:v1, u0:u1]
    mask = orange_mask(rgb)
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    if len(rows) == 0:
        return []
    # label only the box around the orange pixels (the mask is nearly empty: ~20x faster)
    mask = mask[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    u0, v0 = u0 + int(cols[0]), v0 + int(rows[0])
    lab, n = ndimage.label(mask)
    if n == 0:
        return []
    vv, uu = np.nonzero(lab)  # only the orange pixels (sums over the whole crop were most of the time)
    ll = lab[vv, uu]
    area = np.bincount(ll, minlength=n + 1)[1:]
    su = np.bincount(ll, uu, minlength=n + 1)[1:]
    sv = np.bincount(ll, vv, minlength=n + 1)[1:]
    keep = np.flatnonzero(area >= min_area)
    if len(keep) == 0:
        return []
    keep = keep[np.argsort(-area[keep])][:max_blobs]
    objs = ndimage.find_objects(lab)
    out = []
    for k in keep:
        sl = objs[k]
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        a = float(area[k])
        cu, cv = su[k] / a, sv[k] / a
        out.append(Blob(u=(cu + u0 + 0.5) * scale - 0.5, v=(cv + v0 + 0.5) * scale - 0.5,
                        r_px=float(np.sqrt(a / np.pi)) * scale, elong=max(h, w) / max(1, min(h, w))))
    return out


def triangulate(rig: StereoRig, bl: Blob, br: Blob) -> Tuple[np.ndarray, float]:
    """Closest point between the two rays (left camera frame) and the rays' gap (m)."""
    T = rig.T_lr
    dl = rig.left.ray((bl.u, bl.v))
    dr = T[:3, :3] @ rig.right.ray((br.u, br.v))
    o = T[:3, 3]
    # minimise |s dl - (o + t dr)|
    a, b, c = dl @ dl, dl @ dr, dr @ dr
    d, e = dl @ o, dr @ o
    den = a * c - b * b
    if abs(den) < 1e-12:
        return np.full(3, np.nan), np.inf
    s = (d * c - b * e) / den
    t = (b * d - a * e) / den
    pl, pr = s * dl, o + t * dr
    return 0.5 * (pl + pr), float(np.linalg.norm(pl - pr))


def refine_right(L: np.ndarray, R: np.ndarray, bl: Blob, br: Blob, scale: int, search: int = 3,
                 min_ncc: float = 0.6) -> Optional[Blob]:
    """The right blob re-placed by matching the left blob's patch in the right image (images at 1/scale):
    weighted NCC (a Gaussian on the ball, so the background -- different behind the ball in each view --
    counts less) over +-search px, parabola sub-pixel peak. Both views then share one sub-pixel offset:
    the disparity comes from the correlation, not from two independent centroids (a blurred streak's
    centroid wobbles; its shape is the same in both views). None: no clear match (keep the blob)."""
    ul, vl = (bl.u + 0.5) / scale - 0.5, (bl.v + 0.5) / scale - 0.5
    ur, vr = (br.u + 0.5) / scale - 0.5, (br.v + 0.5) / scale - 0.5
    r = max(1.0, bl.r_px / scale)
    hw = int(np.clip(np.ceil(1.6 * r) + 2, 4, 24))
    il, jl, ir, jr = int(round(vl)), int(round(ul)), int(round(vr)), int(round(ur))
    H, W = L.shape[:2]
    if not (hw <= il < H - hw and hw <= jl < W - hw and hw + search <= ir < H - hw - search and hw + search <= jr < W - hw - search):
        return None
    g = lambda im, i, j, h: im[i - h:i + h + 1, j - h:j + h + 1].astype(np.float32).sum(2)
    T = g(L, il, jl, hw)
    S = g(R, ir, jr, hw + search)
    yy, xx = np.mgrid[-hw:hw + 1, -hw:hw + 1]
    sg = max(1.2, 0.9 * r)
    wgt = np.exp(-((xx - (ul - jl)) ** 2 + (yy - (vl - il)) ** 2) / (2 * sg * sg)).astype(np.float32)
    wgt /= wgt.sum()
    Tm = T - (wgt * T).sum()
    tn = np.sqrt((wgt * Tm * Tm).sum())
    if tn < 1e-3:
        return None
    n = 2 * search + 1
    C = np.full((n, n), -1.0)
    for dy in range(n):
        for dx in range(n):
            P = S[dy:dy + 2 * hw + 1, dx:dx + 2 * hw + 1]
            Pm = P - (wgt * P).sum()
            pn = np.sqrt((wgt * Pm * Pm).sum())
            if pn > 1e-3:
                C[dy, dx] = (wgt * Tm * Pm).sum() / (tn * pn)
    i, j = np.unravel_index(int(np.argmax(C)), C.shape)
    if C[i, j] < min_ncc or i in (0, n - 1) or j in (0, n - 1):
        return None
    par = lambda a, b, c: 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) < 0 else 0.0
    sx, sy = par(C[i, j - 1], C[i, j], C[i, j + 1]), par(C[i - 1, j], C[i, j], C[i + 1, j])
    u = jr + (j - search) + sx + (ul - jl)
    v = ir + (i - search) + sy + (vl - il)
    return Blob(u=(u + 0.5) * scale - 0.5, v=(v + 0.5) * scale - 0.5, r_px=br.r_px, elong=br.elong)


class StereoTracker:
    """The ball from the head stereo pair, as `BallObservation`s in the table frame.

    submit(stamp, left, right): one frame pair (JPEG bytes or RGB arrays), as it arrives;
    poll(now): the observations ready by now (capture + transport + measured processing)."""

    def __init__(self, rig: StereoRig, T_head_table: np.ndarray, scale: int = 2, transport_s: float = 0.02,
                 px_sigma: float = 0.15, max_range: float = 4.5, win_px: int = 160, detector=None,
                 refine: bool = False, net_win: int = 256, head_at: Optional[Callable[[float], np.ndarray]] = None,
                 decode_threads: int = 1):
        """detector: None = the colour blobs below; else an object with find(L, R, L_prev, R_prev, scale)
        -> (left Blobs, right Blobs) in full-resolution pixels (roplay.rally.ball_net.NetBallDetector:
        the learned eye, whole frame each pair; pairing, gating and covariance are the same).
        head_at (12-13, a moving head): head_at(stamp) -> the head's pose in the table frame at that frame's time (the
        head joints' record interpolated at the camera stamp); None: the pose set by set_head (a still head)."""
        self.head_at = head_at
        # 12-16, decode_threads=2: the right JPEG decodes on a second thread while the left decodes (each ~8 ms on the
        # Mac, the larger part of a pair's time): the pair's latency drops by about one decode; the CPU is the same
        self.decode_threads, self._dec_pool = int(decode_threads), None
        self.rig, self.scale, self.transport = rig, scale, transport_s
        self.detector = detector
        self.net_win = net_win  # with a track: the detector looks at this window around the prediction (0: whole frame)
        self.refine = refine  # re-place the right blob by patch correlation with the left (refine_right)
        self._prev: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self.px_sigma, self.max_range, self.win = px_sigma, max_range, win_px
        self.set_head(T_head_table)
        self.pending: List[Tuple[float, BallObservation]] = []
        self._lock = threading.Lock()  # submit: the camera thread; poll: the rally's
        self.last: Optional[Tuple[float, np.ndarray, Optional[np.ndarray]]] = None  # stamp, p_table, v_table (12-13:
        # in the table frame, so a frame taken after the head turned still predicts where the ball is)
        self.proc_ms: List[float] = []
        self.frames = self.found = 0
        self.seen: List[Tuple[float, Optional[BallObservation]]] = []  # every pair: (stamp, observation or None)

    def set_head(self, T_head_table: np.ndarray) -> None:
        """The head's pose in the table frame (head joints held still during a rally)."""
        self.T_cam_table = np.asarray(T_head_table, float) @ self.rig.left.T_head

    @staticmethod
    def in_play_volume(p_table: np.ndarray) -> bool:
        """Over the floor (table top 0.76 m above it), under 2.5 m over the table, within the room
        around the table (a ball anywhere else is a mismatched pair)."""
        if not (-0.78 < p_table[2] < 2.5 and abs(p_table[0]) < 4.5 and abs(p_table[1]) < 3.0):
            return False
        # the head can't see under the table top
        return not (abs(p_table[0]) < 1.35 and abs(p_table[1]) < 0.74 and p_table[2] < -0.03)

    # --- per frame ---------------------------------------------------------------------------
    def _predict(self, stamp: float) -> Optional[np.ndarray]:
        if self.last is None or stamp - self.last[0] > 0.12:
            return None
        t0, p, v = self.last
        dt = stamp - t0
        pt = p + (v * dt + 0.5 * G_TABLE * dt * dt if v is not None else 0.0)
        R, t = self.T_cam_table[:3, :3], self.T_cam_table[:3, 3]
        return R.T @ (pt - t)  # in this frame's camera

    def _roi(self, cam: PinholeCam, T_cam: np.ndarray, p_left: np.ndarray, img_shape):
        p = np.linalg.inv(T_cam) @ np.append(p_left, 1.0)
        if p[2] < 0.1:
            return None
        uv = cam.project(p[:3])[0] / self.scale
        h, w = img_shape[:2]
        half = self.win // self.scale
        u0, v0 = int(max(0, uv[0] - half)), int(max(0, uv[1] - half))
        u1, v1 = int(min(w, uv[0] + half)), int(min(h, uv[1] + half))
        return (u0, v0, u1, v1) if u1 - u0 > 4 and v1 - v0 > 4 else None

    def _win_origin(self, cam: PinholeCam, T_cam: np.ndarray, p_left: np.ndarray, img_shape):
        """Top-left corner of the net's window around the predicted ball (decoded pixels), or None."""
        p = np.linalg.inv(T_cam) @ np.append(p_left, 1.0)
        h, w = img_shape[:2]
        n = self.net_win
        if p[2] < 0.1 or n > min(h, w):
            return None
        uv = cam.project(p[:3])[0] / self.scale
        if not (-n / 2 < uv[0] < w + n / 2 and -n / 2 < uv[1] < h + n / 2):
            return None
        return int(np.clip(uv[0] - n / 2, 0, w - n)), int(np.clip(uv[1] - n / 2, 0, h - n))

    def _pair(self, bls, brs, pred):
        """The best left / right blob pair that passes the gates: (cost, p_cam, bl, br) or None."""
        best = None
        for bl in bls:
            for br in brs:
                p, gap = triangulate(self.rig, bl, br)
                z = p[2]
                if not (0.2 < z < self.max_range):
                    continue
                # rays must (nearly) meet: ~2 px at that range, plus the blob's own size
                if gap > (2.0 * self.scale + 0.3 * max(bl.r_px, br.r_px)) * z / self.rig.left.fx:
                    continue
                pt = self.T_cam_table[:3, :3] @ p + self.T_cam_table[:3, 3]
                if not self.in_play_volume(pt):  # e.g. two stray pixels paired into a point under the floor
                    continue
                if pred is not None and float(np.linalg.norm(p - pred)) > PRED_GATE_M:
                    continue  # the ball is hidden (behind the paddle): don't take a stray blob for it
                r_exp = self.rig.left.fx * BALL_R / z
                if not (0.35 * r_exp <= max(bl.r_px, br.r_px) <= 3.0 * r_exp + 2 * self.scale):
                    continue
                cost = gap * self.rig.left.fx / z + (float(np.linalg.norm(p - pred)) * 50 if pred is not None else 0.0)
                if best is None or cost < best[0]:
                    best = (cost, p, bl, br)
        return best

    def locate(self, stamp: float, left: Image, right: Image) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """(position, covariance) in the table frame, or None."""
        if self.decode_threads > 1 and not isinstance(right, np.ndarray):
            if self._dec_pool is None:
                from concurrent.futures import ThreadPoolExecutor

                self._dec_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stereo-decode")
            fut = self._dec_pool.submit(decode, right, self.scale)  # cv2.imdecode drops the GIL: both at once
            L = decode(left, self.scale)
            R = fut.result()
        else:
            L, R = decode(left, self.scale), decode(right, self.scale)
        if self.head_at is not None:
            self.set_head(self.head_at(stamp))
        pred = self._predict(stamp)
        I4 = np.eye(4)
        net = None
        if self.detector is not None:
            Lp, Rp = self._prev if self._prev is not None and self._prev[0].shape == L.shape else (None, None)
            if hasattr(self.detector, "find_ex"):  # e.g. roplay.rally.ball_eye.RobustBallDetector: the raw frames
                net = self.detector.find_ex(L, R, Lp, Rp, self.scale, (left, right), pred, self)  # too (full-res crops)
            elif pred is not None and self.net_win and hasattr(self.detector, "find_roi"):
                wl = self._win_origin(self.rig.left, I4, pred, L.shape)
                wr = self._win_origin(self.rig.right, self.rig.T_lr, pred, R.shape)
                if wl is not None and wr is not None:
                    net = self.detector.find_roi(L, R, Lp, Rp, self.scale, wl, wr, self.net_win)
                    if not net[0] or not net[1]:
                        net = None  # nothing near the prediction: look at the whole frame
            if net is None:
                net = self.detector.find(L, R, Lp, Rp, self.scale)
            self._prev = (L, R)
        for attempt in ((pred is not None), False):
            if net is not None:
                if attempt:
                    continue  # the net looked at the whole frame: one pass
                bls, brs = net
            elif attempt:
                rl, rr = self._roi(self.rig.left, I4, pred, L.shape), self._roi(self.rig.right, self.rig.T_lr, pred, R.shape)
                if rl is None or rr is None:
                    continue
                bls, brs = find_blobs(L, self.scale, rl), find_blobs(R, self.scale, rr)
            else:
                bls, brs = find_blobs(L, self.scale), find_blobs(R, self.scale)
            best = self._pair(bls, brs, pred)
            while best is None and net is not None and hasattr(self.detector, "fallback"):
                # no stereo-consistent pair from the detector: its extra candidates (e.g. the colour blobs for a
                # still ball, then full-res far crops), stage by stage, through the same gates
                ex = self.detector.fallback(L, R, self.scale, net)
                if ex is None:
                    break
                net = ex
                best = self._pair(ex[0], ex[1], pred)
            if best is not None:
                _, p, bl, br = best
                if self.refine:
                    br2 = refine_right(L, R, bl, br, self.scale)
                    if br2 is not None:
                        p2, gap2 = triangulate(self.rig, bl, br2)
                        if 0.2 < p2[2] < self.max_range and np.linalg.norm(p2 - p) < 0.25:
                            p, br = p2, br2
                v = None
                p_t = self.T_cam_table[:3, :3] @ p + self.T_cam_table[:3, 3]
                if self.last is not None and 0 < stamp - self.last[0] < 0.12:
                    v = (p_t - self.last[1]) / (stamp - self.last[0])
                self.last = (stamp, p_t, v)
                f, B, z = self.rig.left.fx, self.rig.baseline, p[2]
                sp = self.px_sigma * self.scale * max(1.0, bl.elong / 2)  # smeared blobs: less certain
                s_lat = z / f * sp
                s_z = z * z / (f * B) * sp * np.sqrt(2)
                C_cam = np.diag([s_lat ** 2, s_lat ** 2, s_z ** 2])
                Rt = self.T_cam_table[:3, :3]
                return (self.T_cam_table @ np.append(p, 1.0))[:3], Rt @ C_cam @ Rt.T
        self.last = None if self.last is None or stamp - self.last[0] > 0.12 else self.last
        return None

    def submit(self, stamp: float, left: Image, right: Image) -> Optional[BallObservation]:
        t0 = time.perf_counter()
        r = self.locate(stamp, left, right)
        dt = time.perf_counter() - t0
        self.proc_ms.append(dt * 1e3)
        self.frames += 1
        if r is None:
            self.seen.append((stamp, None))
            return None
        self.found += 1
        obs = BallObservation(stamp_s=stamp, pos_table_m=r[0], cov_m2=r[1], confidence=0.9, source="stereo")
        with self._lock:
            self.pending.append((stamp + self.transport + dt, obs))
        self.seen.append((stamp, obs))
        return obs

    def poll(self, now: float) -> List[BallObservation]:
        with self._lock:
            ready = [o for t, o in self.pending if t <= now]
            self.pending = [(t, o) for t, o in self.pending if t > now]
        return ready
