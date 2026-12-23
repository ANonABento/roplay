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
import math
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import ndimage

from roplay.rally.ballistics import KXY, KZ, TABLE_X, TABLE_Y
from roplay.rally.schemas import BallObservation

BALL_R = 0.020
G_TABLE = np.array([0.0, 0.0, -9.81])  # gravity in the table frame (z up)
PRED_GATE_M = 1.0  # with a track: a fix this far from the prediction isn't the ball (a paddle
# reversal moves it ~2 v dt ~ 0.35 m off a straight-on prediction at 5 m/s, 30 Hz). 12-17 (pp8): 0.6 until the stereo's
# metric scale was measured -- robot 1's depths had read 0.6x (TF baseline 6.04 cm, measured ~10.3): the gate the robot
# was tuned with was ~1.0 true metres. Re-tuned on true metres (replay, true flights): 0.6 -> 1.0 m 12-17 0.614 -> 0.743
Image = Union[np.ndarray, bytes]  # RGB uint8 (H, W, 3) or JPEG bytes
# the ball's colour (orange_mask; 12-16, the real head stereo, pp_1215 sensors runs: see there)
BALL_HUE = (45, 75)  # (g-b)/(r-b) in percent: hue ~27-45 deg (real skin ~0.35 at saturation <= 0.30; the twin's skin 0.43)
BALL_SAT_MIN = 33  # (r-b)/r in percent
BALL_VAL_MIN = 70  # r (0-255): the ball's darkest pixels in that dim room were ~88
TRACK_HUE = (38, 85)  # the looser rule in a tracked ball's windows (orange_mask_near)
TRACK_SAT_MIN = 22
TRACK_VAL_MIN = 55
# still ball-coloured things are learned from the whole-frame searches and skipped there (StaticMap). 12-15 robot
# frames: a wooden counter's edge and an orange sign at the side of the room were paired into 'balls' in 70 % of the
# frames once the paddle was no longer taken for one. A ball in flight moves >= ~11 full-res px a frame even at 1 m/s
# and 3 m (fx ~1014, 30 Hz), so it lifts a block for 1-2 frames; a server's toss is still for ~3 frames.
STATIC_BLOCK = 8  # decoded px (16 full-res px at scale 2)
STATIC_RATE = 0.1  # running share per search frame: ~7 frames (0.23 s) of presence reach STATIC_SHARE
STATIC_SHARE = 0.5
STILL_DROP = 10  # a track that moved slower than STILL_V_MS over its last this many sightings is scenery or a held
# ball, not play: dropped, and its spot seeded into the StaticMap
STILL_V_MS = 0.67  # m/s (a served ball never drops under ~1 m/s between toss and the robot); 12-17 (pp8): 0.4 in
# the 0.6x metres, 0.67 true
# a new track starts only here (table frame, m): over the table (ITTF 2.74 x 1.525, top at z 0) and the server's
# end -- the toss rises behind the far end line. 12-15 robot replays: the false tracks that remained were paired
# edges of a counter 0.8-2 m beside the table. Once tracked, the ball is followed anywhere in in_play_volume.
ACQUIRE_X = 1.37 + 1.2
ACQUIRE_Y = 0.76 + 0.5
ACQUIRE_Z = (-0.03, 1.6)
SIZE_GATE = (0.45, 3.0)  # a pair's larger blob radius within these x the ball's radius at its depth (+ 2 decoded px).
# 12-17 (pp8), true metres: the ball's blob / its radius p50 0.95-1.19 (it was 0.35 x a radius 1.66x too big)
STREAK_MIN_PX = 2.0  # decoded px: a shorter smear than this is a round blob (pixel noise in the second moments)
STREAK_SAMPLES = 9
STREAK_COS = 0.87  # a streak within 30 deg of the predicted image motion is the ball's own blur  # points along a streak tried by the pair match (StereoTracker._pair)
MOVING_SHARE = 0.5  # share of a blob's pixels new since the last search frame: it moved (StereoTracker._search_order)
MAX_SEARCH_BLOBS = 6  # the largest moving candidates kept per view
# 12-17 (pp9): the head stereo's two cameras run free: the pair the GDK hands over (one stamp for both) was exposed
# up to half a frame apart, and the gap depends on the session (12-16 replay ~0 ms; 12-17 ~15 ms, right first, steady
# over the run). A fast ball's right blob is then where the ball was then: off the left blob's epipolar line by its
# image speed x the gap (12-17: 30-90 px near the robot, against a ~10-20 px gate) -- that session's near-end losses.
# Each right candidate is moved back along its own image motion (StereoTracker._pair): with a track, since the last
# sighting's right blob (or, after a failed frame, the right blob that came closest); without one, since the nearest
# like-sized right candidate of the previous frame (only once the learned gap is clearly not 0). The gap is learned
# from the tracked sightings (StereoTracker._learn_sync).
SYNC_U0 = 0.5  # the gap's starting uncertainty (frame intervals): anything up to half a frame (the GDK pairs nearest)
SYNC_N0 = 5.0  # sightings' worth of weight behind that starting uncertainty
SYNC_U_MIN = 0.05  # frame intervals: the uncertainty never drops under this (the gap may drift)
SYNC_MIN_MOVE_PX = 8.0  # full-res px across the epipolar line between two right sightings: enough motion to read the gap
SYNC_DECAY = 0.995  # per learning sighting (~200 sightings' memory)
SYNC_LINK_PX = 200.0  # full-res px: the farthest a right candidate is linked to the previous frame's (no track)
SYNC_MAX_DT = 0.12  # s: the last sighting's right blob, older than this, says nothing about this frame's motion
LEGACY_1215 = dict(colour="1215", static_sites=False, lazy_right=False, parallel_decode=False)  # StereoTracker as the
# robot ran it on 12-15 (scripts/ball_replay_eval.py --legacy)
# 12-18 (pp-detect2): opt-in changes measured against the pp_1215 truth (scripts/pp_detect_score.py, held-out runs;
# docs/research/pp_detect_truth.md). StereoTracker(detect2=...) or ROPLAY_BALL_DETECT2 ("1": DETECT2_ON, the set that
# passed the scorecard gate; or a comma list of keys, "key=value" to set one). Off by default: the robot runs the 12-17
# rules until the user reviews these. CPU colour path only (the verifier needs the decoded frame): with a verifier the
# GPU pass is not used.
DETECT2_ON = {
    # the learned candidate check (roplay.rally.ball_verify, models/ball_eye/verify_v3.npz) on every whole-frame
    # search's candidates ...
    "verifier": "default",
    # ... which may then come from the looser TRACK rule too, where its pixels moved since the frame before (a far ball
    # is too desaturated for the strict rule: hue ~0.3, saturation ~0.25 at 3-4 m) ...
    "loose_search": True,
    # ... and on a tracked ball's window candidates (once a track had started, its window took orange chairs, the paddle
    # and arms near the predicted spot)
    "verify_window": True,
    # 12-18 (pp-detect3): all of it on the GPU pass where CUDA is there (stereo_gpu.GpuColour(d2=True): the looser-and-
    # moving pixels in the colour kernel, the verifier in torch on windows of the frames already on the GPU); the CPU
    # path otherwise (the Mac, ROPLAY_TRACK_GPU=0, a GPU error). "gpu=0": the CPU path even with CUDA (12-18 pp-detect2)
    "gpu": True,
}
DETECT2_DEFAULTS = {  # each option's value when named without one (ROPLAY_BALL_DETECT2="size_lo,sight_line")
    **DETECT2_ON,
    # tried 12-18, did not pass the gate (held-out rows got worse, or nothing changed): kept opt-in for the record
    "search_cap": 96,  # whole-frame candidates kept before the moving-first order (12-17: the 24 largest)
    "size_lo": 0.25,  # a pair's blob may be this small x the ball's expected radius (12-17: 0.45)
    "sight_line": True,  # under the table top only where the left camera's sight line crosses it first
    "max_range": 6.0,  # camera range, m (12-17: 4.5)
    "loose_far": 2.3,  # the looser rule in a tracked window when the ball is predicted beyond this (m)
    "fuse_depth": True,  # sightings fused with the track's ballistic prediction (StereoTracker._fuse_step)
    # 12-18 (pp-detect4): several ball hypotheses, the one in play followed (StereoTracker._multi_*; MULTI_*)
    "multi": True,
    "still_span": True,  # the still drop also needs the left blob to have stayed put in the image (STILL_SPAN_S)
    "bounce_slack": 0.12,  # m: a tracked fix this close to the prediction may lie this far under the table top
}
# multi (pp-detect4; the 12-18 in-play misses on all six runs: 4 of 20 while the tracker held a resting ball, 6 after
# one wrong fix sent the track's velocity to 18-29 m/s and its 1 m gate away from the ball): the tracker keeps up to
# MULTI_ALTS earlier tracks (their state as they were left, for SYNC_MAX_DT) beside the one it follows. When the
# followed track finds nothing near its prediction, an earlier track that does is followed again, else a new one starts
# from a candidate that shows it is a ball in play (_multi_new): its own speed >= MULTI_FAST_V (its image step from the
# previous search's nearest candidate, at its paired range), or within MULTI_NEAR_PX of the followed ball's last left
# blob (the same ball, the prediction thrown off by one bad fix). While the followed track is slow (MULTI_SLOW_V, in
# 3D net and in its median image step, over >= MULTI_SLOW_N sightings: a ball at rest, held, rolling), the whole frame
# is searched too and such a candidate > MULTI_AWAY_PX away takes over. A track started with no track at all prefers
# moving candidates (+MULTI_STILL_COST tolerances on a still one's pair cost: the ray gap, ~0-1 tolerances).
MULTI_ALTS, MULTI_SLOW_V, MULTI_SLOW_N, MULTI_AWAY_PX, MULTI_STILL_COST = 2, 1.0, 3, 40.0, 3.0
MULTI_FAST_V = 1.5  # m/s: a new track's own speed (its image step from the previous search, at its range; in play)
MULTI_LINK_S = 0.075  # s: that search at most this old (a dropped frame: 67 ms)
MULTI_NEAR_PX = 80.0  # full-res px: a new candidate this close to the followed ball's last left blob is that ball
# still_span: a toss turns over at its top (the net 3D move over STILL_DROP sightings ~0, and far depth noise hides it):
# the track is still only if its left blob also stayed within the ball's STILL_V_MS x the history's span in pixels
STILL_SPAN_S = 1.0  # x that span (a margin)
# fuse_depth: the real stereo noise the fusion weighs fixes by (12-18 truth scorecard: disparity sigma 1.6 px, lateral
# ~1 px), the ball's unmodelled acceleration (drag ~2-3 m/s^2 at 5 m/s, spin), the innovation gate (sigma) beyond which
# a fix restarts the filter (a hit), a new track's velocity sigma (uninformative)
FUSE_DISP_PX, FUSE_LAT_PX, FUSE_ACC, FUSE_GATE, FUSE_V0 = 1.6, 1.0, 3.0, 6.0, 15.0
# loose_search: extra candidates (the largest moving ones), green levels of change, moving loose pixels above which a
# frame gives no motion cue (5 % of the 1/2-scale frame: the head moved, the light flickered)
LOOSE_EXTRA, LOOSE_DIFF, LOOSE_MAX_PX = 6, 10, 40000
_flag = lambda s: s not in ("0", "false")  # noqa: E731
_DETECT2_PARSE = {"search_cap": int, "size_lo": float, "max_range": float, "sight_line": _flag, "fuse_depth": _flag,
                  "verifier": str, "verify_min": float, "loose_search": _flag, "loose_far": float, "verify_window": _flag,
                  "gpu": _flag, "multi": _flag, "still_span": _flag, "bounce_slack": float}
D2_GPU_OK = {"verifier", "loose_search", "verify_window", "gpu", "search_cap", "size_lo", "sight_line", "max_range",
             "fuse_depth", "verify_min", "multi", "still_span", "bounce_slack"}
# (detect2 keys the GPU pass does as the CPU path does; loose_far: CPU only)


def detect2_options(spec=None) -> dict:
    """The opt-in pp-detect2 options: a dict as given, else from ROPLAY_BALL_DETECT2 ("" / unset: none, "1": DETECT2_ON,
    "a,b=3": those keys, DETECT2_ON's value unless one is given)."""
    if isinstance(spec, dict):
        return dict(spec)
    import os

    s = os.environ.get("ROPLAY_BALL_DETECT2", "") if spec is None else str(spec)
    if not s or s == "0":
        return {}
    if s == "1":
        return dict(DETECT2_ON)
    out = {}
    for part in s.split(","):
        k, _, v = part.strip().partition("=")
        if k == "1":  # "1,fuse_depth": DETECT2_ON and more
            out.update(DETECT2_ON)
            continue
        if not k:
            continue
        if k not in _DETECT2_PARSE:
            raise ValueError(f"ROPLAY_BALL_DETECT2: unknown option {k!r} (known: {sorted(_DETECT2_PARSE)})")
        out[k] = _DETECT2_PARSE[k](v) if v else DETECT2_DEFAULTS.get(k, True)
    return out


HONEST_DISP_PX, HONEST_LAT_PX = 3.0, 1.5  # (pp-detect4) see honest_cov_cam


def honest_cov_on() -> bool:
    """ROPLAY_BALL_HONEST_COV=1: the tracker hands out honest_cov_cam's covariance (and the spin fit weighs it in full,
    roplay.rally.spin_fit). Off by default: the 12-17 formula (px_sigma 0.15 x scale, ~0.3 px)."""
    import os

    return os.environ.get("ROPLAY_BALL_HONEST_COV", "") not in ("", "0", "false")


def honest_cov_cam(p_cam: np.ndarray, f: float, B: float, disp_px: float = HONEST_DISP_PX,
                   lat_px: float = HONEST_LAT_PX) -> np.ndarray:
    """A stereo sighting's covariance in its left camera's frame from the measured pixel noise (12-18 truth scorecard,
    pp_1215 runs, matched sightings: disparity error rms ~2.5-3.7 px at every range from 0.6 to 4 m -- the truth's own
    error included -- and ~1.5-2.5 px across): sigma z^2 / (f B) x disp_px along the camera ray (0.15 m at 2 m, 0.6 m
    at 4 m), range / f x lat_px across it."""
    p = np.asarray(p_cam, float)
    r = max(float(np.linalg.norm(p)), 1e-6)
    z = max(float(p[2]), 0.2)
    d = p / r
    s_lat, s_ray = r / f * lat_px, z * z / (f * B) * disp_px
    return s_lat ** 2 * np.eye(3) + (s_ray ** 2 - s_lat ** 2) * np.outer(d, d)


def quat_xyzw_to_R(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


RAY_ITERS = 20  # fixed-point steps of the undistortion (PinholeCam.ray)


def _dist8(d) -> np.ndarray:
    """Distortion as 8 OpenCV terms (k1 k2 p1 p2 k3 k4 k5 k6), zero-padded (a 5-term lens: k4-k6 = 0)."""
    d = list(np.asarray(d, float).ravel())[:8]
    return np.array(d + [0.0] * (8 - len(d)), float)


@dataclass
class PinholeCam:
    """OpenCV convention: x right, y down, z forward. dist = k1 k2 p1 p2 k3 [k4 k5 k6] (OpenCV order; the rational
    model's k4-k6 divide: radial = (1 + k1 r2 + k2 r4 + k3 r6) / (1 + k4 r2 + k5 r4 + k6 r6)). 12-17 (pp8): the GDK
    reports the head stereo's 8-term rational lens; read as its first 5 terms it put the static scene's left / right
    rays 33 px apart (median) and halved depths."""
    fx: float
    fy: float
    cx: float
    cy: float
    size: Tuple[int, int]  # (w, h)
    T_head: np.ndarray  # camera pose in head_link3 (p_head = T_head @ p_cam)
    dist: np.ndarray = field(default_factory=lambda: np.zeros(8))

    def project(self, p_cam: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(p_cam)
        x, y = p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]
        k1, k2, p1, p2, k3, k4, k5, k6 = _dist8(self.dist)
        r2 = x * x + y * y
        rad = (1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3) / (1 + k4 * r2 + k5 * r2 * r2 + k6 * r2 ** 3)
        xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        return np.column_stack([self.fx * xd + self.cx, self.fy * yd + self.cy])

    def ray(self, uv) -> np.ndarray:
        """Unit ray (camera frame) through pixel uv, undistorted (fixed-point inverse)."""
        xd, yd = (uv[0] - self.cx) / self.fx, (uv[1] - self.cy) / self.fy
        x, y = xd, yd
        k1, k2, p1, p2, k3, k4, k5, k6 = _dist8(self.dist)
        if np.any(self.dist):
            for _ in range(RAY_ITERS):
                r2 = x * x + y * y
                rad = (1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3) / (1 + k4 * r2 + k5 * r2 * r2 + k6 * r2 ** 3)
                x1, y1 = (xd - 2 * p1 * x * y - p2 * (r2 + 2 * x * x)) / rad, (yd - p1 * (r2 + 2 * y * y) - 2 * p2 * x * y) / rad
                done = abs(x1 - x) + abs(y1 - y) < 1e-9
                x, y = x1, y1
                if done:
                    break
        d = np.array([x, y, 1.0])
        return d / np.linalg.norm(d)


@dataclass
class StereoRig:
    left: PinholeCam
    right: PinholeCam
    # 12-17 (pp8): this rig's metres / true metres (its baseline / the robot's measured one). 1.0: true metres (the twin,
    # or a robot calib carrying its measured baseline); < 1: a TF-baseline lens, whose depths read short -- the
    # tracker's metre gates shrink with it, so they keep their physical size (StereoTracker)
    metre_scale: float = 1.0

    @property
    def T_lr(self) -> np.ndarray:
        """The right camera's pose in the left camera's frame."""
        return np.linalg.inv(self.left.T_head) @ self.right.T_head

    @property
    def baseline(self) -> float:
        return float(np.linalg.norm(self.T_lr[:3, 3]))

    @classmethod
    def from_calib(cls, calib: dict) -> "StereoRig":
        """from_robot on a stereo_calib.json dict, with metre_scale: 1.0 if the calib carries the robot's measured
        baseline (`check` writes metric_baseline_m) or is the twin's; else this rig's baseline / the stored one for
        ROPLAY_ROBOT (configs/robots/..._stereo_baseline.yaml; none stored: 1.0).
        12-18 (pp9-bounce): a robot whose stored calibration has a right-camera yaw (robot 1: TF baseline 6.04 cm + 15.2
        mrad) gets both applied to any calib that doesn't carry exactly them (an older check's 10.27 cm calib, a TF
        dump): true metres, metre_scale 1.0, the tracker's gates at their true-metre sizes."""
        rig = cls.from_robot(calib["intrinsics"], calib["extrinsics"])
        if calib.get("source") == "twin":
            return rig
        from roplay.rally.stereo_refine import apply_stored, stored_baseline

        st = stored_baseline()
        if st is not None and st.get("yaw_rad") is not None:
            same = (abs(float(calib.get("metric_baseline_m") or 0.0) - st["baseline_m"]) < 1e-6
                    and abs(float(calib.get("right_yaw_rad", float("nan"))) - st["yaw_rad"]) < 1e-9)
            if same:
                return rig
            c = apply_stored(calib, st)
            return cls.from_robot(c["intrinsics"], c["extrinsics"])
        if calib.get("metric_baseline_m"):
            return rig
        if st is not None:
            rig.metre_scale = rig.baseline / st["baseline_m"]
        return rig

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
                                   dist=_dist8(k.get("distortion", []))))
        return cls(*cams)


@dataclass
class Blob:
    u: float  # full-resolution pixel
    v: float
    r_px: float  # equivalent radius (full resolution)
    elong: float  # bbox long / short side (motion blur stretches the ball)
    # 12-17 (pp8): the motion-blur streak, from the blob's second moments: unit direction (full-res px axes) and half its
    # length beyond the ball's own disc (full-res px; 0: round). The ball was somewhere on this segment while the shutter
    # was open: the left and right exposures needn't cover the same part of it (12-17 replay: the epipolar miss of
    # fast balls grew with their image speed), so a pair is matched along the streaks (StereoTracker._pair)
    ax: Tuple[float, float] = (1.0, 0.0)
    half_len: float = 0.0


def _streak(a: float, su: float, sv: float, suu: float, svv: float, suv: float, scale: int) -> Tuple[Tuple[float, float], float]:
    """(direction, half length) of a blob's streak from its pixel sums: a disc of radius r smeared over L has variance
    r^2/4 + L^2/12 along the smear and r^2/4 across it, so L = sqrt(12 (l1 - l2)) (the covariance's eigenvalues)."""
    cu, cv = su / a, sv / a
    cuu, cvv, cuv = suu / a - cu * cu, svv / a - cv * cv, suv / a - cu * cv
    tr, det = cuu + cvv, cuu * cvv - cuv * cuv
    disc = math.sqrt(max(tr * tr / 4.0 - det, 0.0))
    l1, l2 = tr / 2.0 + disc, tr / 2.0 - disc
    L = math.sqrt(max(12.0 * (l1 - l2), 0.0))
    if L < STREAK_MIN_PX:
        return (1.0, 0.0), 0.0
    ang = 0.5 * math.atan2(2.0 * cuv, cuu - cvv)
    return (math.cos(ang), math.sin(ang)), 0.5 * L * scale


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
    """The ball's colour, as hue / saturation / value ratios (integer maths, no HSV conversion).

    12-16 (pp6), measured on the real head stereo (data/robot/pp_1215/*_sensors, a dim room, the orange ball at grey
    levels ~90-150): the ball's pixels sit at hue ~28-38 deg ((g-b)/(r-b) ~0.47-0.63), saturation (r-b)/r
    ~0.38-0.80. Distractors in the same frames: the red paddle at hue ~0-2 deg (g/r ~0.43: it passed the 12-15 rule,
    `orange_mask_1215`, and the tracker sat on it for 83-88 % of every run), an orange wall ~22 deg, skin ~22 deg
    at saturation ~0.27. The twin's rendered ball (rgba 1 .55 .1) is at ~30 deg, saturation ~0.9."""
    return _hue_mask(rgb, BALL_VAL_MIN, BALL_SAT_MIN, BALL_HUE)


def _hue_mask_np(rgb: np.ndarray, val_min: int, sat_min: int, hue) -> np.ndarray:
    """The reference (numpy). int16 holds every term: 255 * 100 = 25500."""
    r, g, b = (rgb[..., i].astype(np.int16) for i in range(3))
    rb, gb = r - b, g - b
    return (r > val_min) & (g <= r) & (gb >= 0) & (rb * 100 > sat_min * r) & \
        (gb * 100 >= hue[0] * rb) & (gb * 100 <= hue[1] * rb)


def _hue_mask(rgb: np.ndarray, val_min: int, sat_min: int, hue) -> np.ndarray:
    """The hue / saturation / value rule: one compiled pass when numba is there (pp6-compute: 960x768 1.9 -> 0.6 ms
    on the Mac), the same mask bit for bit as _hue_mask_np (tests/test_rally_sense_procs.py)."""
    k = _mask_jit()
    if k is not None and rgb.dtype == np.uint8 and rgb.ndim == 3:
        return k(np.ascontiguousarray(rgb), val_min, sat_min, hue[0], hue[1])
    return _hue_mask_np(rgb, val_min, sat_min, hue)


def orange_mask_near(rgb: np.ndarray) -> np.ndarray:
    """The ball's colour, looser (TRACK_*), for the right view's window around a tracked ball, once the left view (strict
    rule) has it: stereo pairing and the prediction gate rule out strays there, and a far or bouncing ball's few pixels
    are mixed with the table (12-16 serve replay: the misses were near the far bounce, where the strict rule kept the
    left view's ball and lost the right's; loose in both windows tracked 38 vs 30 crossings but 13 % false sightings)."""
    return _hue_mask(rgb, TRACK_VAL_MIN, TRACK_SAT_MIN, TRACK_HUE)


def orange_mask_1215(rgb: np.ndarray) -> np.ndarray:
    """The 12-15 colour rule (replays of that day: `LEGACY_1215`)."""
    r, g, b = (rgb[..., i].astype(np.int16) for i in range(3))
    return (r > 90) & ((r - b) * 100 > 60 * r) & (g * 100 > 40 * r) & (g * 100 < 80 * r)


USE_MASK_JIT = True  # pp6-compute: the colour rule in one compiled pass (ROPLAY_NO_JIT=1: numpy)
_MASK_JIT = None


_MASK2_JIT = None


def masks_strict_loose(rgb: np.ndarray, prev: Optional[np.ndarray] = None, diff: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """(orange_mask, orange_mask_near) in one pass over the frame (detect2 loose_search needs both: the strict one feeds
    the StaticMap as before, the loose one finds). Same masks, bit for bit, as the two calls. With prev (the frame
    before, same size): the second mask keeps only loose pixels whose green level changed by >= diff (the colour-and-
    motion rule of StereoTracker._loose_moving)."""
    global _MASK2_JIT
    if _MASK2_JIT is None:
        try:
            import os

            if os.environ.get("ROPLAY_NO_JIT") or not USE_MASK_JIT:
                raise ImportError
            import numba

            @numba.njit(cache=True, nogil=True)
            def k2(rgb, prev, use_prev, diff, v0, s0, h00, h01, v1, s1, h10, h11):
                h, w = rgb.shape[0], rgb.shape[1]
                a = np.zeros((h, w), np.bool_)
                b = np.zeros((h, w), np.bool_)
                for i in range(h):
                    for j in range(w):
                        r, g, bb = np.int32(rgb[i, j, 0]), np.int32(rgb[i, j, 1]), np.int32(rgb[i, j, 2])
                        rb, gb = r - bb, g - bb
                        if g <= r and gb >= 0:
                            if r > v0 and rb * 100 > s0 * r and gb * 100 >= h00 * rb and gb * 100 <= h01 * rb:
                                a[i, j] = True
                            if r > v1 and rb * 100 > s1 * r and gb * 100 >= h10 * rb and gb * 100 <= h11 * rb:
                                if not use_prev or abs(g - np.int32(prev[i, j, 1])) >= diff:
                                    b[i, j] = True
                return a, b

            _MASK2_JIT = k2
        except Exception:  # noqa: BLE001 -- numba missing: two numpy passes
            _MASK2_JIT = False
    use = prev is not None and prev.shape == rgb.shape
    if _MASK2_JIT and rgb.dtype == np.uint8 and rgb.ndim == 3:
        return _MASK2_JIT(np.ascontiguousarray(rgb), np.ascontiguousarray(prev) if use else rgb[:1, :1], use, int(diff),
                          BALL_VAL_MIN, BALL_SAT_MIN, BALL_HUE[0], BALL_HUE[1],
                          TRACK_VAL_MIN, TRACK_SAT_MIN, TRACK_HUE[0], TRACK_HUE[1])
    a, b = orange_mask(rgb), orange_mask_near(rgb)
    if use:
        b &= np.abs(rgb[..., 1].astype(np.int16) - prev[..., 1].astype(np.int16)) >= diff
    return a, b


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
            def k(rgb, val_min, sat_min, hue0, hue1):
                h, w = rgb.shape[0], rgb.shape[1]
                m = np.zeros((h, w), np.bool_)
                for i in range(h):
                    for j in range(w):
                        r, g, b = np.int32(rgb[i, j, 0]), np.int32(rgb[i, j, 1]), np.int32(rgb[i, j, 2])
                        rb, gb = r - b, g - b
                        if (r > val_min and g <= r and gb >= 0 and rb * 100 > sat_min * r
                                and gb * 100 >= hue0 * rb and gb * 100 <= hue1 * rb):
                            m[i, j] = True
                return m

            _MASK_JIT = k
        except Exception:  # noqa: BLE001 -- numba missing: the numpy reference
            _MASK_JIT = False
    return _MASK_JIT or None


MASKS = {"ball": orange_mask, "1215": orange_mask_1215}
NEAR_MASKS = {"ball": orange_mask_near, "1215": orange_mask_1215}


def find_blobs(rgb: np.ndarray, scale: int, roi: Optional[Tuple[int, int, int, int]] = None,
               min_area: int = 3, max_blobs: int = 6, mask_fn: Callable[[np.ndarray], np.ndarray] = None) -> List[Blob]:
    """Ball-coloured blobs in an image at 1/scale; roi = (u0, v0, u1, v1) in that image's pixels."""
    u0, v0 = 0, 0
    if roi is not None:
        u0, v0, u1, v1 = roi
        rgb = rgb[v0:v1, u0:u1]
    return blobs_in_mask((mask_fn or orange_mask)(rgb), scale, u0, v0, min_area, max_blobs)


def blobs_in_mask(mask: np.ndarray, scale: int, u0: int = 0, v0: int = 0, min_area: int = 3,
                  max_blobs: int = 6) -> List[Blob]:
    """find_blobs on a ready mask whose top-left pixel is (u0, v0) of the image at 1/scale."""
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
    fu, fv = uu.astype(np.float64), vv.astype(np.float64)
    suu = np.bincount(ll, fu * fu, minlength=n + 1)[1:]
    svv = np.bincount(ll, fv * fv, minlength=n + 1)[1:]
    suv = np.bincount(ll, fu * fv, minlength=n + 1)[1:]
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
        ax, hl = _streak(a, su[k], sv[k], suu[k], svv[k], suv[k], scale)
        out.append(Blob(u=(cu + u0 + 0.5) * scale - 0.5, v=(cv + v0 + 0.5) * scale - 0.5,
                        r_px=float(np.sqrt(a / np.pi)) * scale, elong=max(h, w) / max(1, min(h, w)), ax=ax, half_len=hl))
    return out


def blobs_in_points(flat: np.ndarray, width: int, scale: int, roi: Optional[Tuple[int, int, int, int]] = None,
                    min_area: int = 3, max_blobs: int = 6) -> List[Blob]:
    """find_blobs from a mask's set pixels instead of the mask (pp7: what the GPU colour pass copies back): flat =
    sorted raster indices (v * width + u) of the set pixels of an image at 1/scale; roi = (u0, v0, u1, v1) as in
    find_blobs. The same Blobs, bit for bit, as blobs_in_mask on the cropped mask (ndimage.label's 4-connected
    components, numbered by their first pixel in raster order; same sums in the same order: tests/test_rally_stereo_gpu.py),
    at a cost in the number of set pixels (~10^3), not the frame (~7 * 10^5)."""
    vv, uu = np.divmod(np.asarray(flat, np.int64), width)
    if roi is not None:
        u0, v0, u1, v1 = roi
        k = (uu >= u0) & (uu < u1) & (vv >= v0) & (vv < v1)
        flat, vv, uu = flat[k], vv[k], uu[k]
    n = len(flat)
    if n == 0:
        return []
    flat = np.asarray(flat, np.int64)
    # 4-neighbour edges: the right neighbour (same row) and the one below, looked up in the sorted set
    edges = []
    for step, same_row in ((1, True), (width, False)):
        j = np.searchsorted(flat, flat + step)
        hit = (j < n) & (flat[np.minimum(j, n - 1)] == flat + step)
        if same_row:
            hit &= uu < width - 1
        edges.append((np.flatnonzero(hit), j[hit]))
    a = np.concatenate([e[0] for e in edges])
    b = np.concatenate([e[1] for e in edges])
    lab = _components(n, a, b)
    m = int(lab.max()) + 1
    uc, vc = int(uu.min()), int(vv.min())  # the crop blobs_in_mask labels in: its sums are in crop coordinates
    area = np.bincount(lab, minlength=m)
    su = np.bincount(lab, uu - uc, minlength=m)
    sv = np.bincount(lab, vv - vc, minlength=m)
    fu, fv = (uu - uc).astype(np.float64), (vv - vc).astype(np.float64)
    suu = np.bincount(lab, fu * fu, minlength=m)
    svv = np.bincount(lab, fv * fv, minlength=m)
    suv = np.bincount(lab, fu * fv, minlength=m)
    keep = np.flatnonzero(area >= min_area)
    if len(keep) == 0:
        return []
    keep = keep[np.argsort(-area[keep])][:max_blobs]
    order = np.argsort(lab, kind="stable")  # each component's pixels together: bounding boxes in four reductions
    starts = np.concatenate([[0], np.cumsum(area)[:-1]])
    us, vs = uu[order], vv[order]
    bw = np.maximum.reduceat(us, starts) - np.minimum.reduceat(us, starts) + 1
    bh = np.maximum.reduceat(vs, starts) - np.minimum.reduceat(vs, starts) + 1
    out = []
    for k in keep:
        h, w = int(bh[k]), int(bw[k])
        a_ = float(area[k])
        cu, cv = su[k] / a_, sv[k] / a_
        ax, hl = _streak(a_, su[k], sv[k], suu[k], svv[k], suv[k], scale)
        out.append(Blob(u=(cu + uc + 0.5) * scale - 0.5, v=(cv + vc + 0.5) * scale - 0.5,
                        r_px=float(np.sqrt(a_ / np.pi)) * scale, elong=max(h, w) / max(1, min(h, w)), ax=ax, half_len=hl))
    return out


def _components(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Connected components of n nodes with edges (a, b), numbered 0.. by each component's smallest node: union-find
    in whole-array steps (hook every edge's larger root to its smaller one, then compress paths fully; O(log n)
    rounds). Smallest node = first pixel in raster order for blobs_in_points: ndimage.label's numbering. (scipy's
    csgraph gave the same components at ~4x the cost: its sparse-matrix set-up dominated at ~10^3 nodes.)"""
    parent = np.arange(n)
    while len(a):
        pa, pb = parent[a], parent[b]
        lo, hi = np.minimum(pa, pb), np.maximum(pa, pb)
        diff = lo != hi
        if not diff.any():
            break
        np.minimum.at(parent, hi[diff], lo[diff])
        while True:
            pp = parent[parent]
            if np.array_equal(pp, parent):
                break
            parent = pp
    return np.unique(parent, return_inverse=True)[1].reshape(-1)


class StaticMap:
    """Ball-coloured scenery for the whole-frame search, learned from the searches themselves (no scene-specific
    mask): each search's colour mask, reduced to STATIC_BLOCK-px blocks, feeds a per-block running share
    (STATIC_RATE a frame); a blob whose centre block is over STATIC_SHARE is scenery (a wooden counter edge, a sign, a
    chair, a ball held before the toss). A ball crossing a block for 1-2 frames lifts it to ~0.2 at most. A tracked
    ball is searched in its own window, not here; a track that stops moving is handed here by `seed` (StereoTracker:
    STILL_DROP)."""

    def __init__(self, block: int = STATIC_BLOCK, rate: float = STATIC_RATE, share: float = STATIC_SHARE):
        self.block, self.rate, self.share = block, rate, share
        self.m: Optional[np.ndarray] = None

    def update(self, mask: np.ndarray) -> None:
        b = self.block
        h, w = (mask.shape[0] // b) * b, (mask.shape[1] // b) * b
        self._update_occ(mask[:h, :w].reshape(h // b, b, w // b, b).any(axis=(1, 3)))

    def update_points(self, flat: np.ndarray, shape: Tuple[int, int]) -> None:
        """update() from the mask's set pixels (raster indices in an image of this (h, w)): the same map."""
        b = self.block
        h, w = (shape[0] // b) * b, (shape[1] // b) * b
        vv, uu = np.divmod(np.asarray(flat, np.int64), shape[1])
        k = (vv < h) & (uu < w)
        occ = np.zeros((h // b, w // b), bool)
        occ[vv[k] // b, uu[k] // b] = True
        self._update_occ(occ)

    def _update_occ(self, occ: np.ndarray) -> None:
        occ = ndimage.binary_dilation(occ, np.ones((3, 3), bool)).astype(np.float32)  # flickering thin edges
        if self.m is None or self.m.shape != occ.shape:
            self.m = np.zeros_like(occ)
        self.m += self.rate * (occ - self.m)

    def _cell(self, u: float, v: float, scale: int):
        i, j = int((v + 0.5) / scale // self.block), int((u + 0.5) / scale // self.block)
        if self.m is None or not (0 <= i < self.m.shape[0] and 0 <= j < self.m.shape[1]):
            return None
        return i, j

    def still(self, b: Blob, scale: int) -> bool:
        c = self._cell(b.u, b.v, scale)
        return c is not None and self.m[c] >= self.share

    def seed(self, b: Blob, scale: int) -> None:
        """A blob known to be still (a track that stopped): its block and neighbours count as scenery now."""
        c = self._cell(b.u, b.v, scale)
        if c is not None:
            i, j = c
            self.m[max(0, i - 1):i + 2, max(0, j - 1):j + 2] = 1.0


_POOL = None


def _decoder():
    """One worker thread for the second JPEG (cv2.imdecode releases the GIL: both views decode at once)."""
    global _POOL
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor

        _POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="jpeg")
    return _POOL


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


def _rays(cam: PinholeCam, uv: np.ndarray) -> np.ndarray:
    """PinholeCam.ray for (N, 2) pixels at once -> (N, 3) unit rays."""
    xd, yd = (uv[:, 0] - cam.cx) / cam.fx, (uv[:, 1] - cam.cy) / cam.fy
    x, y = xd.copy(), yd.copy()
    k1, k2, p1, p2, k3, k4, k5, k6 = _dist8(cam.dist)
    if np.any(cam.dist):
        for _ in range(RAY_ITERS):
            r2 = x * x + y * y
            rad = (1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3) / (1 + k4 * r2 + k5 * r2 * r2 + k6 * r2 ** 3)
            x, y = (xd - 2 * p1 * x * y - p2 * (r2 + 2 * x * x)) / rad, (yd - p1 * (r2 + 2 * y * y) - 2 * p2 * x * y) / rad
    d = np.stack([x, y, np.ones_like(x)], 1)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def _round(b: Blob) -> Blob:
    return Blob(b.u, b.v, b.r_px, b.elong)


def triangulate_streaks(rig: StereoRig, bl: Blob, br: Blob, n: int = STREAK_SAMPLES) -> Tuple[np.ndarray, float]:
    """triangulate() for motion-blurred blobs: the ball was somewhere on each streak while that camera's shutter was
    open, and the two exposures needn't cover the same stretch of it. Each blob's centre against points along the
    other's streak; the pair of rays that meet best (closest point, gap (m)). Round blobs: triangulate()."""
    if bl.half_len <= 0 and br.half_len <= 0:
        return triangulate(rig, bl, br)
    t = np.linspace(-1.0, 1.0, n)[:, None]
    ul = np.vstack([np.full((n, 2), (bl.u, bl.v)), np.array([bl.u, bl.v]) + t * bl.half_len * np.array(bl.ax)])
    ur = np.vstack([np.array([br.u, br.v]) + t * br.half_len * np.array(br.ax), np.full((n, 2), (br.u, br.v))])
    T = rig.T_lr
    dl = _rays(rig.left, ul)
    dr = _rays(rig.right, ur) @ T[:3, :3].T
    o = T[:3, 3]
    b = np.einsum("ij,ij->i", dl, dr)
    d, e = dl @ o, dr @ o
    den = 1.0 - b * b  # unit rays: a = c = 1
    ok = np.abs(den) > 1e-12
    den = np.where(ok, den, 1.0)
    s_, t_ = (d - b * e) / den, (b * d - e) / den
    pl, pr = s_[:, None] * dl, o + t_[:, None] * dr
    gap = np.where(ok, np.linalg.norm(pl - pr, axis=1), np.inf)
    k = int(np.argmin(gap))
    return 0.5 * (pl[k] + pr[k]), float(gap[k])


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
                 colour: str = "ball", static_sites: bool = True, lazy_right: bool = True, parallel_decode: bool = True,
                 gpu=None, sync_s: Optional[float] = None, detect2=None):
        """detector: None = the colour blobs below; else an object with find(L, R, L_prev, R_prev, scale)
        -> (left Blobs, right Blobs) in full-resolution pixels (roplay.rally.ball_net.NetBallDetector:
        the learned eye, whole frame each pair; pairing, gating and covariance are the same).
        head_at (12-13, a moving head): head_at(stamp) -> the head's pose in the table frame at that frame's time (the
        head joints' record interpolated at the camera stamp); None: the pose set by set_head (a still head).
        12-16 (pp6, from the 12-15 robot recordings; colour blobs only): colour "ball" (orange_mask) or "1215" (that
        day's rule); static_sites: skip still ball-coloured scenery in whole-frame searches (StaticMap) and drop
        tracks that stand still (STILL_DROP);
        lazy_right: with no track, search the right view only when the left one has a candidate, and then only along
        each candidate's epipolar band (decoded only then too, unless parallel_decode); parallel_decode: decode both
        views at once (a second thread; cv2 releases the GIL). LEGACY_1215 turns all four off.
        gpu (pp7): the colour path's decode and colour rule on the GPU (roplay.rally.stereo_gpu; the same pairing and
        track rules): None = when CUDA is there and ROPLAY_TRACK_GPU isn't 0; only for the colour "ball" rule with
        lazy_right, no detector, no refine (else the CPU path); JPEG pairs only (RGB arrays: the CPU path); False: the
        CPU path; an object with GpuColour.frame (stereo_gpu.CpuPoints: the reference) is used as it is.
        sync_s (pp9): None (the robot's free-running head stereo): the right view's exposure minus the left's, learned
        from the sightings, 0 and uncertain to start, and each right candidate moved back by it (SYNC_*); a number: the
        views are exposed this far apart, known -- 0.0 (the twin, roplay.rally.stereo_sim, renders both views from one
        simulation state) turns all of it off: no compensation, no slack, no learning, the pre-pp9 pairing."""
        self.head_at = head_at
        self.rig, self.scale, self.transport = rig, scale, transport_s
        self.detector = detector
        self.net_win = net_win  # with a track: the detector looks at this window around the prediction (0: whole frame)
        self.mask_fn, self.near_fn = MASKS[colour], NEAR_MASKS[colour]
        self.static = StaticMap() if static_sites else None
        self._hist: List[Tuple[float, np.ndarray]] = []  # this track's recent sightings (the still check)
        self._hist_uv: List[Tuple[float, float]] = []  # ... their left blobs (detect2 still_span)
        self._alts: list = []  # (pp-detect4 multi) earlier tracks' states (_multi_state), newest first
        self._moving_ids: set = set()  # the last whole-frame search's moving candidates (id of the Blob)
        self._search_seen: list = [None, None]  # the searches' candidates before / now: (stamp, [(u, v)])
        self.lazy_right, self.parallel_decode = lazy_right, parallel_decode
        self.refine = refine  # re-place the right blob by patch correlation with the left (refine_right)
        self._prev: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._last_stamp: Optional[float] = None
        self._prev_flat: Optional[Tuple[np.ndarray, int]] = None  # the last whole-frame search's left mask (_search_order)
        self._frame_dt = 1.0 / 30.0  # the camera's frame interval, measured from the stamps (_streak_ok)
        self.px_sigma, self.max_range, self.win = px_sigma, max_range, win_px
        # 12-18 (pp-detect2): opt-in (detect2_options / DETECT2_ON); {} = the 12-17 rules exactly
        self.d2 = detect2_options(detect2)
        self.honest_cov = honest_cov_on()  # (pp-detect4) the covariance handed out (_accept)
        if "max_range" in self.d2:
            self.max_range = float(self.d2["max_range"])
        # (with loose_search the strict list keeps more of its blobs before the moving-first order, as scored 12-18)
        self._search_cap = int(self.d2.get("search_cap", DETECT2_DEFAULTS["search_cap"] if self.d2.get("loose_search")
                                           else 4 * MAX_SEARCH_BLOBS))
        self._size_lo = float(self.d2.get("size_lo", SIZE_GATE[0]))
        self.verifier = None
        if self.d2.get("verifier"):
            from roplay.rally.ball_verify import BallVerifier

            v = self.d2["verifier"]
            self.verifier = v if hasattr(v, "scores") else BallVerifier(None if v in (True, "1", "default") else v)
            self._verify_min = float(self.d2.get("verify_min", self.verifier.thresh))
        self._fuse = None  # fuse_depth's state: (stamp, x (6,), P (6, 6)) in the table frame
        self.sync_s = 0.0 if sync_s is None else float(sync_s)
        self._sync_on = sync_s is None or float(sync_s) != 0.0
        # the gap's least squares (decayed): sum x y, sum x^2, sightings (x: right blob's speed across the epipolar line,
        # px/s; y: its offset from the line, px); a given sync_s counts as SYNC_N0 x 10 sightings at 1000 px/s
        n0 = 0.0 if sync_s is None else 10 * SYNC_N0
        self._sync = [self.sync_s * 1e6 * n0, 1e6 * n0, n0]
        self._prev_r: Optional[Tuple[float, float, float]] = None  # the last sighting's right blob: stamp, u, v
        self._stamp = 0.0
        self._soft_r: Optional[Tuple[float, float, float]] = None  # a failed tracked frame's closest right blob
        self._brs_hist: list = []  # [(stamp, right candidates)]: this frame's and the previous one's
        self.set_head(T_head_table)
        self.pending: List[Tuple[float, BallObservation]] = []
        self._lock = threading.Lock()  # submit: the camera thread; poll: the rally's
        self.last: Optional[Tuple[float, np.ndarray, Optional[np.ndarray]]] = None  # stamp, p_table, v_table (12-13:
        # in the table frame, so a frame taken after the head turned still predicts where the ball is)
        self.proc_ms: List[float] = []
        self.last_uv: Optional[Tuple[float, float]] = None  # the last sighting's left blob (full-resolution px)
        self.last_uvr: Optional[Tuple[float, float]] = None  # ... and its right blob (as found)
        self.frames = self.found = 0
        self.seen: List[Tuple[float, Optional[BallObservation]]] = []  # every pair: (stamp, observation or None)
        self.gpu = None
        # detect2 with its verifier: the GPU pass only with its detect2 half (pp-detect3: "gpu", in DETECT2_ON) and keys
        # it does like the CPU path
        d2_gpu = self.verifier is not None and bool(self.d2.get("gpu")) and set(self.d2) <= D2_GPU_OK
        if gpu is not False and detector is None and lazy_right and not refine and colour == "ball" and \
                (self.verifier is None or d2_gpu):
            from roplay.rally import stereo_gpu

            self.gpu = stereo_gpu.make(scale, gpu, warm_size=rig.left.size, d2=d2_gpu,
                                       verifier=self.verifier if d2_gpu else None)
            if self.gpu is not None and d2_gpu and not getattr(self.gpu, "d2", False):
                self.gpu = None  # (a given points object without the detect2 half: the CPU path does it all)
        self._gpu_errors = 0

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

    def _in_view_volume(self, p_table: np.ndarray) -> bool:
        """in_play_volume with the under-the-top rule by sight line (detect2 sight_line): a point under the top is out
        only if the left camera's ray to it crosses the top's rectangle (z = 0) first."""
        if not (-0.78 < p_table[2] < 2.5 and abs(p_table[0]) < 4.5 and abs(p_table[1]) < 3.0):
            return False
        if p_table[2] >= -0.03:
            return True
        o = self.T_cam_table[:3, 3]
        if o[2] <= 0:
            return True
        s = o[2] / (o[2] - p_table[2])  # the ray o + s (p - o) at z = 0
        q = o + s * (np.asarray(p_table) - o)
        return not (abs(q[0]) < TABLE_X and abs(q[1]) < TABLE_Y)

    def prewarm_static(self, lefts: Sequence[Image], share: float = 0.8) -> int:
        """Pre-load the StaticMap from frames of the empty scene (setup's capture: nothing moving): the colour pixels
        present in at least `share` of them are scenery from the first search on (12-16 replay: the counter edge was
        taken for a ball in each run's first ~13 frames, before the map had learned it). -> blocks marked."""
        if self.static is None or not lefts:
            return 0
        occ = None
        for im in lefts:
            m = self.mask_fn(decode(im, self.scale))
            b = self.static.block
            h, w = (m.shape[0] // b) * b, (m.shape[1] // b) * b
            o = ndimage.binary_dilation(m[:h, :w].reshape(h // b, b, w // b, b).any(axis=(1, 3)), np.ones((3, 3), bool))
            occ = o.astype(np.float32) if occ is None else occ + o
        keep = occ / len(lefts) >= share
        if self.static.m is None or self.static.m.shape != keep.shape:
            self.static.m = np.zeros(keep.shape, np.float32)
        self.static.m[keep] = 1.0
        return int(keep.sum())

    @staticmethod
    def acquirable(p_table: np.ndarray) -> bool:
        """Where a new track may start (ACQUIRE_*): over the table or the server's end, above the top."""
        return abs(p_table[0]) < ACQUIRE_X and abs(p_table[1]) < ACQUIRE_Y and ACQUIRE_Z[0] < p_table[2] < ACQUIRE_Z[1]

    # --- per frame ---------------------------------------------------------------------------
    def _predict(self, stamp: float, last=None) -> Optional[np.ndarray]:
        """The track carried to `stamp`, in this frame's camera; None without a recent track. 12-17 (pp9): through the
        table bounce (ballistics' KZ / KXY) -- many near-end misses came right after the bounce on the robot's half,
        with the prediction still falling through the table. last: another track's (stamp, p, v) (detect2 multi)."""
        last = self.last if last is None else last
        if last is None or stamp - last[0] > 0.12:
            return None
        t0, p, v = last
        dt = stamp - t0
        pt = p + (v * dt + 0.5 * G_TABLE * dt * dt if v is not None else 0.0)
        if v is not None and pt[2] < BALL_R <= p[2] and v[2] < 0:
            g = -G_TABLE[2]
            tb = (v[2] + math.sqrt(v[2] * v[2] + 2 * g * (p[2] - BALL_R))) / g  # p_z + v_z t - g t^2 / 2 = BALL_R
            pb = p + v * tb + 0.5 * G_TABLE * tb * tb
            if tb <= dt and abs(pb[0]) <= TABLE_X and abs(pb[1]) <= TABLE_Y:
                vb = np.array([v[0] * KXY, v[1] * KXY, -(v[2] - g * tb) * KZ])
                r = dt - tb
                pt = np.array([pb[0], pb[1], BALL_R]) + vb * r + 0.5 * G_TABLE * r * r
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

    def sync_unc_s(self) -> float:
        """The exposure gap's uncertainty (s)."""
        n = self._sync[2]
        return self._frame_dt * max(SYNC_U_MIN, SYNC_U0 * math.sqrt(SYNC_N0 / (SYNC_N0 + n)))

    def _right_motion(self, pred) -> Optional[Tuple[float, float, float, float]]:
        """With a track and its last right blob recent (the last sighting's, or a later failed frame's closest one):
        (its u, v, k, uk): a right candidate b is moved by -k (b - prev) to the left view's exposure time, with
        +- uk |b - prev| slack in the ray gap. None: no motion known."""
        if not self._sync_on:
            return None
        prev = self._prev_r
        if self._soft_r is not None and (prev is None or self._soft_r[0] > prev[0]) and self._soft_r[0] < self._stamp:
            prev = self._soft_r
        if pred is None or prev is None:
            return None
        dt = self._stamp - prev[0]
        if not 0.0 < dt <= SYNC_MAX_DT:
            return None
        return prev[1], prev[2], self.sync_s / dt, self.sync_unc_s() / dt

    def _prev_brs(self, brs):
        """Remember this frame's right candidates; the previous frame's (within 1.5 frame intervals), or None."""
        h = self._brs_hist
        if h and h[-1][0] == self._stamp:
            h[-1][1].extend(brs)
        else:
            h.append((self._stamp, list(brs)))
            del h[:-2]
        if len(h) < 2 or not 0.0 < self._stamp - h[0][0] <= 1.5 * self._frame_dt:
            return None
        return h[0]

    def _link_right(self, b, prev):
        """No track: a right candidate's own motion from the nearest like-sized right candidate of the previous frame, as
        _right_motion's tuple; None if there's none or the gap isn't known to differ from 0 (12-16: ~0 ms -- linking
        only added false pairs)."""
        if not self._sync_on or abs(self.sync_s) < self.sync_unc_s():
            return None
        t0, bs = prev
        best, bd = None, SYNC_LINK_PX
        for c in bs:
            d = math.hypot(b.u - c.u, b.v - c.v)
            if d < bd and 0.5 <= b.r_px / max(c.r_px, 1e-6) <= 2.0:
                best, bd = c, d
        if best is None:
            return None
        dt = self._stamp - t0
        return best.u, best.v, self.sync_s / dt, self.sync_unc_s() / dt

    def _epi_offset(self, bl: Blob, br: Blob, p: np.ndarray) -> Tuple[float, np.ndarray]:
        """The right blob's signed offset (px) from the left blob's epipolar curve near depth p[2], and the curve's unit
        normal there (right-image px axes, pointing down)."""
        T = np.linalg.inv(self.rig.T_lr)
        d = self.rig.left.ray((bl.u, bl.v))
        q = self.rig.right.project(np.array([T[:3, :3] @ (d * z / d[2]) + T[:3, 3] for z in (p[2], 1.05 * p[2])]))
        t = q[1] - q[0]
        nt = float(np.hypot(*t))
        if nt < 1e-9:
            return 0.0, np.array([0.0, 1.0])
        n = np.array([-t[1], t[0]]) / nt
        if n[1] < 0:
            n = -n
        return float((np.array([br.u, br.v]) - q[0]) @ n), n

    def _learn_sync(self, bl: Blob, br: Blob, p: np.ndarray, stamp: float) -> None:
        """A tracked sighting's raw right blob against the left blob's epipolar curve: offset = speed across x gap."""
        prev = self._prev_r
        if not self._sync_on or prev is None or not 0.0 < stamp - prev[0] <= SYNC_MAX_DT or not p[2] > 0.2:
            return
        o, n = self._epi_offset(bl, br, p)
        x = float((br.u - prev[1]) * n[0] + (br.v - prev[2]) * n[1])
        if abs(x) < SYNC_MIN_MOVE_PX:
            return
        x /= stamp - prev[0]
        s = self._sync
        s[0], s[1], s[2] = s[0] * SYNC_DECAY + x * o, s[1] * SYNC_DECAY + x * x, s[2] * SYNC_DECAY + 1.0
        lim = 0.5 * self._frame_dt
        self.sync_s = float(np.clip(s[0] / s[1], -lim, lim))

    def _pair(self, bls, brs, pred):
        """The best left / right blob pair that passes the gates: (cost, p_cam, bl, br) or None (br: as found)."""
        best = None
        vimg = self._image_velocity(pred)
        mot = self._right_motion(pred)
        soft = None  # no pair passes: the right blob that came closest (gap only) to a left blob near the prediction
        prev_brs = self._prev_brs(brs)
        cmot = {}
        for bl in bls:
            for br0 in brs:
                if mot is None and prev_brs:
                    if id(br0) not in cmot:
                        cmot[id(br0)] = self._link_right(br0, prev_brs)
                    m = cmot[id(br0)]
                else:
                    m = mot
                br, slack = br0, 0.0
                if m is not None:  # the candidate back at the left view's exposure (SYNC_*)
                    mu, mv = br0.u - m[0], br0.v - m[1]
                    br, slack = replace(br0, u=br0.u - m[2] * mu, v=br0.v - m[2] * mv), m[3] * math.hypot(mu, mv)
                p, gap = triangulate(self.rig, bl, br)
                z = p[2]
                tol = 2.0 * self.scale + 0.3 * max(bl.r_px, br.r_px) + slack
                if vimg is not None and 0.2 < z and gap > tol * z / self.rig.left.fx and \
                        (self._streak_ok(bl, vimg) or self._streak_ok(br, vimg)):
                    # 12-17 (pp8): a tracked ball smeared by its own motion: the two exposures may cover different
                    # stretches of the streak; matched along the streaks, the same gap rule
                    p2, gap2 = triangulate_streaks(self.rig, bl if self._streak_ok(bl, vimg) else _round(bl),
                                                   br if self._streak_ok(br, vimg) else _round(br))
                    if gap2 < gap:
                        p, gap, z = p2, gap2, p2[2]
                if not (0.2 < z < self.max_range):
                    continue
                # rays must (nearly) meet: ~2 px at that range, plus the blob's own size
                if gap > tol * z / self.rig.left.fx:
                    if pred is not None and float(np.linalg.norm(p - pred)) <= PRED_GATE_M * self.rig.metre_scale \
                            and 0.5 <= br0.r_px / max(bl.r_px, 1e-6) <= 2.0:
                        ex = gap * self.rig.left.fx / z / tol
                        if soft is None or ex < soft[0]:
                            soft = (ex, br0)
                    continue
                pt = self.T_cam_table[:3, :3] @ p + self.T_cam_table[:3, 3]
                if not (self._in_view_volume(pt) if self.d2.get("sight_line") else self.in_play_volume(pt)):
                    # e.g. two stray pixels paired into a point under the floor. (pp-detect4 bounce_slack: a tracked
                    # ball bouncing on the top, its depth a few cm off, reads just under it: 12-18, 2 in-play misses)
                    sl = self.d2.get("bounce_slack")
                    if not (sl and pred is not None and pt[2] >= -float(sl) and abs(pt[0]) < 4.5 and abs(pt[1]) < 3.0
                            and float(np.linalg.norm(p - pred)) <= 0.3 * self.rig.metre_scale):
                        continue
                if pred is None and self.static is not None and not self.acquirable(pt):
                    continue  # a new track: only where a served ball can first be seen
                if pred is not None and float(np.linalg.norm(p - pred)) > PRED_GATE_M * self.rig.metre_scale:
                    continue  # the ball is hidden (behind the paddle): don't take a stray blob for it
                r_exp = self.rig.left.fx * BALL_R * self.rig.metre_scale / z
                if not (self._size_lo * r_exp <= max(bl.r_px, br.r_px) <= SIZE_GATE[1] * r_exp + 2 * self.scale):
                    continue
                cost = gap * self.rig.left.fx / z + (float(np.linalg.norm(p - pred)) * 50 if pred is not None else 0.0)
                if pred is None and self.d2.get("multi") and id(bl) not in self._moving_ids:
                    cost += MULTI_STILL_COST * tol  # (pp-detect4 multi: a new track prefers a moving ball)
                if best is None or cost < best[0]:
                    best = (cost, p, bl, br0)
        if best is None and soft is not None:
            self._soft_r = (self._stamp, float(soft[1].u), float(soft[1].v))
        return best

    def _image_velocity(self, pred) -> Optional[np.ndarray]:
        """With a track: the ball's left-image velocity at the predicted position (full-res px/s), or None."""
        if pred is None or self.last is None or self.last[2] is None or pred[2] < 0.2:
            return None
        v = self.T_cam_table[:3, :3].T @ self.last[2]  # table -> left camera
        x, y, z = pred
        f = self.rig.left
        return np.array([f.fx * (v[0] * z - x * v[2]) / (z * z), f.fy * (v[1] * z - y * v[2]) / (z * z)])

    def _streak_ok(self, b: Blob, vimg: np.ndarray) -> bool:
        """A blob's streak is the tracked ball's own motion blur: along the predicted image motion (within STREAK_COS)
        and no longer than that motion over one frame interval (no exposure is longer than the frame)."""
        if b.half_len <= 0:
            return False
        sp = float(np.hypot(*vimg))
        if sp <= 0 or abs(b.ax[0] * vimg[0] + b.ax[1] * vimg[1]) < STREAK_COS * sp:
            return False
        return 2.0 * b.half_len <= sp * self._frame_dt + 2.0 * self.scale

    def _search_order(self, bls: List[Blob], flat: np.ndarray, width: int, keep: int = MAX_SEARCH_BLOBS) -> List[Blob]:
        """The whole-frame search's candidates (largest first): scenery (StaticMap) dropped, then the moving ones first,
        MAX_SEARCH_BLOBS kept. Moved (12-17, pp8): at least MOVING_SHARE of the blob's pixels
        weren't ball-coloured in the previous search frame (`flat`: this frame's set pixels of the left colour mask, sorted
        raster indices in an image `width` wide). 12-17 replay: chairs, a counter edge and still hands outranked a small
        far ball for the 6 places. (Letting moving blobs over scenery blocks back in: flicker read as motion, false
        sightings x6 in the replay.)"""
        prev, self._prev_flat = self._prev_flat, (np.asarray(flat), width)
        moving = [False] * len(bls)
        if prev is not None and prev[1] == width and len(bls):
            flat = np.asarray(flat)
            new = flat[~np.isin(flat, prev[0], assume_unique=True)]
            nv, nu = np.divmod(new, width)
            fast = bool(self.d2)  # detect2: the same count on the rows near the blob only (raster order: nv sorted)
            for i, b in enumerate(bls):
                r = b.r_px / self.scale + 1.0
                cu, cv = (b.u + 0.5) / self.scale - 0.5, (b.v + 0.5) / self.scale - 0.5
                if fast:
                    lo, hi = np.searchsorted(nv, cv - r, "left"), np.searchsorted(nv, cv + r, "right")
                    su, sv = nu[lo:hi], nv[lo:hi]
                    inside = int(np.count_nonzero((su - cu) ** 2 + (sv - cv) ** 2 <= r * r))
                else:
                    inside = int(np.count_nonzero((nu - cu) ** 2 + (nv - cv) ** 2 <= r * r))
                moving[i] = inside >= MOVING_SHARE * np.pi * (b.r_px / self.scale) ** 2
        # (pp-detect4 multi) the moving ones, and whether "moving" means since the frame before (not an older search)
        self._moving_ids = {id(b) for b, m in zip(bls, moving) if m}
        t_prev, self._flat_t = getattr(self, "_flat_t", None), self._stamp
        self._moving_fresh = t_prev is not None and 0.0 < self._stamp - t_prev <= MULTI_LINK_S
        n_keep = keep
        keep = [(not m, i) for i, (b, m) in enumerate(zip(bls, moving))
                if self.static is None or not self.static.still(b, self.scale)]
        return [bls[i] for _, i in sorted(keep)][:n_keep]

    def _band(self, bl: Blob, shape) -> Optional[Tuple[int, int, int, int]]:
        """The right view's window (decoded px) where a left blob's ball can be: its ray from 0.2 m to max_range."""
        T = np.linalg.inv(self.rig.T_lr)
        d = self.rig.left.ray((bl.u, bl.v))
        ends = [T[:3, :3] @ (d * z / d[2]) + T[:3, 3] for z in (0.2, self.max_range)]
        if min(e[2] for e in ends) < 0.05:
            return None
        uv = self.rig.right.project(np.array(ends)) / self.scale
        m = (bl.r_px * 2.0 + 8.0) / self.scale  # the blob's size (a smear) + calibration slack
        h, w = shape[:2]
        u0, v0 = int(max(0, uv[:, 0].min() - m)), int(max(0, uv[:, 1].min() - m))
        u1, v1 = int(min(w, uv[:, 0].max() + m + 1)), int(min(h, uv[:, 1].max() + m + 1))
        return (u0, v0, u1, v1) if u1 - u0 > 2 and v1 - v0 > 2 else None

    def _loose_moving(self, mov: Optional[np.ndarray], strict: List[Blob]) -> List[Blob]:
        """detect2 loose_search: the looser rule's extra candidates -- its pixels whose green level changed by >=
        LOOSE_DIFF since the frame before (`mov`, masks_strict_loose with the frame before: the truth labeler's
        colour-and-motion rule, one neighbour), not on a strict blob, not scenery; the LOOSE_EXTRA largest. The looser
        rule alone marks ~100 blobs a frame in a lit room (wood, skin, flicker): a far, dim ball (2-6 decoded px) is
        not among the largest of them, but it is among the ones that moved."""
        if mov is None:
            return []
        flat = np.flatnonzero(mov)  # (scattered pixels: labelling the set pixels beats labelling their bounding box)
        return self._loose_points(flat, len(flat), mov.shape[1], strict)

    def _loose_points(self, flat: Optional[np.ndarray], n: int, width: int, strict: List[Blob]) -> List[Blob]:
        """_loose_moving from the moved loose pixels' sorted raster indices (the GPU pass's ColourPoints.loose; n: how
        many there were)."""
        if flat is None or n > LOOSE_MAX_PX:
            return []  # the whole view changed (the head moved, the light flickered): no motion cue this frame
        bl = blobs_in_points(flat, width, self.scale, min_area=2, max_blobs=4 * LOOSE_EXTRA)
        bl = [b for b in bl if all(abs(b.u - c.u) > 2 * self.scale or abs(b.v - c.v) > 2 * self.scale for c in strict)
              and (self.static is None or not self.static.still(b, self.scale))]
        self._moving_ids.update(id(b) for b in bl[:LOOSE_EXTRA])  # (their pixels moved: moving by construction)
        return bl[:LOOSE_EXTRA]

    def _search_colour(self, left: Image, right: Image, R_fut, L=None, R=None, challenge: bool = False):
        """Whole-frame search, colour blobs: the left view, scenery skipped; the right only along each candidate's
        epipolar band (decoded only if there is a candidate, when lazy). -> (bls, brs, L, R). challenge (detect2 multi,
        the followed ball slow): only the moving candidates away from it are checked and paired (_multi_keep)."""
        L = decode(left, self.scale) if L is None else L
        if self.d2:
            L = np.ascontiguousarray(L)  # (one copy here, not one per colour pass: the decode is a BGR->RGB view)
        self._L_now = L
        loose = self.verifier is not None and self.d2.get("loose_search")
        Lp = self._L_prev if loose and self._L_prev is not None and self._L_prev.shape == L.shape else None
        mov = None
        if Lp is not None and self.mask_fn is orange_mask:  # (detect2: the looser rule finds, the verifier decides)
            mask, mov = masks_strict_loose(L, Lp, LOOSE_DIFF)
        else:
            mask = self.mask_fn(L)
        bls = blobs_in_mask(mask, self.scale, max_blobs=self._search_cap)
        if self.static is not None:
            self.static.update(mask)
        bls = self._search_order(bls, np.flatnonzero(mask), mask.shape[1])
        if challenge:
            bls = self._multi_keep(bls)
            if bls is None:  # (nothing to compare "moving" against yet: next frame; its candidates kept for the link)
                return [], [], L, R
        if self.verifier is not None:
            if loose:
                bls = bls + self._loose_moving(mov, bls)
            if bls:
                sc = self.verifier.scores(L, self._L_prev, bls, self.scale)
                bls = [b for b, s in zip(bls, sc) if s >= self._verify_min][:MAX_SEARCH_BLOBS]
        self._search_seen = [self._search_seen[1], (self._stamp, [(b.u, b.v) for b in bls])]  # (multi)
        if not bls:
            return [], [], L, R
        if R is None:
            R = R_fut.result() if R_fut is not None else decode(right, self.scale)
        if not self.lazy_right:
            return bls, find_blobs(R, self.scale, mask_fn=self.mask_fn), L, R
        brs: List[Blob] = []
        for bl in bls:
            roi = self._band(bl, R.shape)
            if roi is None:
                continue
            for b in find_blobs(R, self.scale, roi, mask_fn=self.near_fn if loose else self.mask_fn):
                if all(abs(b.u - c.u) > 1 or abs(b.v - c.v) > 1 for c in brs):
                    brs.append(b)
        return bls, brs, L, R

    def locate(self, stamp: float, left: Image, right: Image) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """(position, covariance) in the table frame, or None."""
        if self._last_stamp is not None and 0 < stamp - self._last_stamp < 0.2:
            self._frame_dt = stamp - self._last_stamp
        self._last_stamp = stamp
        self._stamp = stamp
        if self.head_at is not None:
            self.set_head(self.head_at(stamp))
        pred = self._predict(stamp)
        if self.gpu is not None and not isinstance(left, np.ndarray) and not isinstance(right, np.ndarray):
            try:
                pts = self.gpu.frame(left, right, None if pred is None else
                                     (lambda shape: self._roi(self.rig.right, self.rig.T_lr, pred, shape)))
                self._gpu_errors = 0
            except Exception:  # noqa: BLE001 -- a bad JPEG / a GPU error: this pair on the CPU
                from roplay.rally.stereo_gpu import GPU_MAX_ERRORS

                self.gpu.errors += 1
                self._gpu_errors += 1
                if self._gpu_errors >= GPU_MAX_ERRORS:
                    self.gpu = None  # it keeps failing: the CPU path from now on
                pts = None
            if pts is not None:
                return self._locate_points(stamp, pts, pred)
        if self.detector is None and self.lazy_right:
            return self._locate_colour(stamp, left, right, pred)
        L, R = decode(left, self.scale), decode(right, self.scale)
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
                bls, brs = find_blobs(L, self.scale, rl, mask_fn=self.mask_fn), find_blobs(R, self.scale, rr, mask_fn=self.mask_fn)
            else:
                bls, brs = find_blobs(L, self.scale, mask_fn=self.mask_fn), find_blobs(R, self.scale, mask_fn=self.mask_fn)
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
                return self._accept(stamp, best, L, R)
        self.last = None if self.last is None or stamp - self.last[0] > 0.12 else self.last
        return None

    def _locate_colour(self, stamp: float, left: Image, right: Image, pred) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """The colour-blob path with lazy / parallel decoding (12-16): with a track, both views in their windows
        (decoded at once when parallel_decode); without one, or if the windows are empty, _search_colour."""
        R_fut = None
        L = R = None
        self._L_prev, self._L_now = getattr(self, "_L_now", None), None  # (detect2 verifier: the frame before)
        if self.parallel_decode and not isinstance(right, np.ndarray):
            # the right view decodes beside the left (cv2 releases the GIL). 12-15 serve replay: the left view had a
            # candidate in 79 % of frames, so decoding the right only on demand saved little CPU and cost latency
            R_fut = _decoder().submit(decode, right, self.scale)
        if pred is not None:
            L = decode(left, self.scale)
            self._L_now = L
            rl = self._roi(self.rig.left, np.eye(4), pred, L.shape)
            if rl is not None:
                # strict: the left view leads (detect2 loose_far: the looser rule for a ball predicted this far -- a
                # far ball's few pixels are mixed with the room: 12-16 hue ~0.3, saturation ~0.25 at 3-4 m)
                far = self.d2.get("loose_far") and float(np.linalg.norm(pred)) > float(self.d2["loose_far"])
                bls = find_blobs(L, self.scale, rl, mask_fn=self.near_fn if far else self.mask_fn)
                if bls and self.verifier is not None and self.d2.get("verify_window"):
                    # detect2 verify_window: the window's candidates checked too (12-16 held-out: once a track had
                    # started, its window took orange chairs, the paddle and arms near the ball's predicted spot)
                    sc = self.verifier.scores(L, self._L_prev, bls, self.scale)
                    bls = [b for b, s in zip(bls, sc) if s >= self._verify_min]
                if bls:
                    R = R_fut.result() if R_fut is not None else decode(right, self.scale)
                    rr = self._roi(self.rig.right, self.rig.T_lr, pred, R.shape)
                    brs = find_blobs(R, self.scale, rr, min_area=2, mask_fn=self.near_fn) if rr is not None else []
                    best = self._pair(bls, brs, pred)
                    if best is None and self.d2.get("multi"):  # (the followed ball, its prediction off: _multi_new)
                        best = self._multi_new(bls, brs, near_uv=self.last_uv)
                        if best is not None:
                            self._multi_push()
                    if best is not None:
                        if self.d2.get("multi") and self._multi_slow():  # (a ball at rest / held: another in play?)
                            wb, wr, L, R = self._search_colour(left, right, R_fut, L, R, challenge=True)
                            ch = self._multi_challenger(wb, wr) if wb and wr else None
                            if ch is not None:
                                return self._accept(stamp, ch, L, R)
                        return self._accept(stamp, best, L, R)
        bls, brs, L, R = self._search_colour(left, right, R_fut, L, R)
        best = self._pair(bls, brs, pred) if bls and brs else None
        if self.d2.get("multi") and bls and brs:
            best = self._multi_pick(stamp, bls, brs, pred, best)
        if best is not None:
            return self._accept(stamp, best, L, R)
        self.last = None if self.last is None or stamp - self.last[0] > 0.12 else self.last
        return None

    # --- detect2 multi (pp-detect4): several hypotheses, the one in play followed (MULTI_*) -------------------
    def _multi_state(self):
        return (self.last, self._hist, self._hist_uv, self._prev_r, self._fuse, self.last_uv)

    def _multi_push(self) -> None:
        """The followed track joins the earlier ones (newest first, MULTI_ALTS kept); none is followed now."""
        if self.last is not None:
            self._alts = [self._multi_state()] + self._alts[:MULTI_ALTS - 1]
        self.last, self._hist, self._hist_uv, self._fuse = None, [], [], None

    def _multi_slow(self) -> bool:
        """The followed track moved slower than MULTI_SLOW_V over its last >= MULTI_SLOW_N sightings."""
        h, hu = self._hist, self._hist_uv
        if len(h) < MULTI_SLOW_N or len(hu) != len(h) or self.last_uv is None:
            return False
        (t0, p0), (t1, p1) = h[0], h[-1]
        v_max = MULTI_SLOW_V * self.rig.metre_scale
        if not (t1 > t0 and float(np.linalg.norm(p1 - p0)) < v_max * (t1 - t0)):
            return False
        # ... and across the ray, step by step (a toss turning over at its top nets ~0 in 3D, not in the image; the
        # image steps are not hit by the depth noise): the median step in px x range / fx, per second
        o = self.T_cam_table[:3, 3]
        steps = [math.hypot(hu[k][0] - hu[k - 1][0], hu[k][1] - hu[k - 1][1]) * float(np.linalg.norm(h[k][1] - o))
                 / self.rig.left.fx / max(h[k][0] - h[k - 1][0], 1e-3) for k in range(1, len(h))]
        return float(np.median(steps)) < v_max

    def _multi_new(self, bls, brs, away_uv=None, near_uv=None):
        """The best new-track pair among candidates that show they are a ball in play: their own speed >= MULTI_FAST_V
        (the image step from the nearest candidate of the previous search, <= MULTI_LINK_S ago, at the paired range),
        or (near_uv) within MULTI_NEAR_PX of the followed ball's last left blob (the same ball, its 3D prediction off:
        one bad fix's velocity). away_uv: only candidates farther than MULTI_AWAY_PX from it.
        -> _pair's tuple or None."""
        prev = self._search_seen[0]
        fresh = getattr(self, "_moving_fresh", False) and prev is not None and \
            0.0 < self._stamp - prev[0] <= MULTI_LINK_S
        best = None
        for bl in bls:
            if away_uv is not None and math.hypot(bl.u - away_uv[0], bl.v - away_uv[1]) <= MULTI_AWAY_PX:
                continue
            near = near_uv is not None and math.hypot(bl.u - near_uv[0], bl.v - near_uv[1]) <= MULTI_NEAR_PX
            d = None
            if fresh and id(bl) in self._moving_ids:
                d = min((math.hypot(bl.u - u, bl.v - v) for u, v in prev[1]), default=None)
                d = None if d is None or d > SYNC_LINK_PX else d
            if not near and d is None:
                continue
            b = self._pair([bl], brs, None)
            if b is None:
                continue
            if not near:
                sp = d * float(np.linalg.norm(b[1])) / self.rig.left.fx / (self._stamp - prev[0]) / self.rig.metre_scale
                if sp < MULTI_FAST_V:
                    continue
            if best is None or b[0] < best[0]:
                best = b
        return best

    def _multi_keep(self, bls):
        """A challenge search's strict candidates: the moving ones away from the followed ball -- the verifier and the
        right view's bands then run only for them (12-18 Spark: the whole-frame search on every slow frame cost +2.6 ms
        p90 on the GPU pass with all of them). None if "moving" is not since the frame before (the search stops there;
        its candidates are kept for the next frame's speed link)."""
        if not getattr(self, "_moving_fresh", False) or self.last_uv is None:
            self._search_seen = [self._search_seen[1], (self._stamp, [(b.u, b.v) for b in bls])]
            return None
        u0, v0 = self.last_uv
        return [b for b in bls if id(b) in self._moving_ids and math.hypot(b.u - u0, b.v - v0) > MULTI_AWAY_PX]

    def _multi_challenger(self, bls, brs):
        """A ball in play (_multi_new) away from the (slow) followed ball: then followed, the slow one kept as an
        earlier track. -> _pair's tuple or None."""
        b = self._multi_new(bls, brs, away_uv=self.last_uv)
        if b is not None:
            self._multi_push()
        return b

    def _multi_pick(self, stamp: float, bls, brs, pred, best):
        """The whole-frame search's pair: the followed track's (best), else -- the followed track slow -- a challenger;
        with nothing near it, an earlier track's that matches again, else a new track's that shows it is in play."""
        if best is not None:
            if pred is not None and self._multi_slow():
                ch = self._multi_challenger(bls, brs)
                if ch is not None:
                    return ch
            return best
        self._alts = [a for a in self._alts if 0.0 < stamp - a[0][0] <= SYNC_MAX_DT]
        for k, st in enumerate(self._alts):
            pa = self._predict(stamp, st[0])
            if pa is None:
                continue
            b = self._pair(bls, brs, pa)
            if b is not None:
                self._alts.pop(k)
                self._multi_push()
                self.last, self._hist, self._hist_uv, self._prev_r, self._fuse, self.last_uv = st
                return b
        if pred is None:
            return None  # (the first pairing was already a new track's)
        b = self._multi_new(bls, brs, near_uv=self.last_uv)
        if b is not None:
            self._multi_push()
        return b

    def _locate_points(self, stamp: float, pts, pred) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """_locate_colour on the GPU pass's set pixels (stereo_gpu.ColourPoints): the same windows, rules, order."""
        w = pts.shape[1]
        ver = self.verifier is not None and hasattr(self.gpu, "verify")  # (pp-detect3: detect2 on the GPU pass)
        if pred is not None:
            rl = self._roi(self.rig.left, np.eye(4), pred, pts.shape)
            if rl is not None:
                bls = blobs_in_points(pts.left, w, self.scale, rl)
                if bls and ver and self.d2.get("verify_window"):  # (_locate_colour's verify_window)
                    sc = self.gpu.verify(bls, self.scale)
                    bls = [b for b, s in zip(bls, sc) if s >= self._verify_min]
                if bls:
                    rr = pts.near_roi
                    brs = blobs_in_points(pts.near, w, self.scale, rr, min_area=2) if rr is not None else []
                    best = self._pair(bls, brs, pred)
                    if best is None and self.d2.get("multi"):  # (the followed ball, its prediction off: _multi_new)
                        best = self._multi_new(bls, brs, near_uv=self.last_uv)
                        if best is not None:
                            self._multi_push()
                    if best is not None:
                        if self.d2.get("multi") and self._multi_slow():  # (_locate_colour's)
                            wb, wr = self._search_points(pts, ver, challenge=True)
                            ch = self._multi_challenger(wb, wr) if wb and wr else None
                            if ch is not None:
                                return self._accept(stamp, ch, None, None)
                        return self._accept(stamp, best, None, None)
        bls, brs = self._search_points(pts, ver)
        best = self._pair(bls, brs, pred) if bls and brs else None
        if self.d2.get("multi") and bls and brs:
            best = self._multi_pick(stamp, bls, brs, pred, best)
        if best is not None:
            return self._accept(stamp, best, None, None)
        self.last = None if self.last is None or stamp - self.last[0] > 0.12 else self.last
        return None

    def _search_points(self, pts, ver: bool, challenge: bool = False):
        """_locate_points' whole-frame search (_search_colour on the GPU pass's pixels) -> (bls, brs)."""
        w = pts.shape[1]
        bls = blobs_in_points(pts.left, w, self.scale, max_blobs=self._search_cap)
        if self.static is not None:
            self.static.update_points(pts.left, pts.shape)
        bls = self._search_order(bls, pts.left, w)
        if challenge:
            bls = self._multi_keep(bls)
            if bls is None:
                return [], []
        loose = ver and self.d2.get("loose_search")
        if ver:  # (_search_colour's detect2: the looser rule finds, the verifier decides)
            if loose:
                bls = bls + self._loose_points(pts.loose, pts.n_loose, w, bls)
            if bls:
                sc = self.gpu.verify(bls, self.scale)
                bls = [b for b, s in zip(bls, sc) if s >= self._verify_min][:MAX_SEARCH_BLOBS]
        self._search_seen = [self._search_seen[1], (self._stamp, [(b.u, b.v) for b in bls])]  # (multi)
        brs: List[Blob] = []
        for bl in bls:
            roi = self._band(bl, pts.shape)
            if roi is None:
                continue
            for b in blobs_in_points(pts.near if loose else pts.right, w, self.scale, roi):
                if all(abs(b.u - c.u) > 1 or abs(b.v - c.v) > 1 for c in brs):
                    brs.append(b)
        return bls, brs

    def _accept(self, stamp: float, best, L, R) -> Tuple[np.ndarray, np.ndarray]:
        """A sighting: refine (optional), update the track, the table-frame position and its covariance."""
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
            self._learn_sync(bl, br, p, stamp)
        self._prev_r = (stamp, float(br.u), float(br.v))
        self.last = (stamp, p_t, v)
        self.last_uv = (float(bl.u), float(bl.v))
        self.last_uvr = (float(br.u), float(br.v))  # (12-18 pp-detect3: the scorecard's filter rows)
        if self.static is not None:
            self._hist = (self._hist if v is not None else [])[-(STILL_DROP - 1):] + [(stamp, p_t)]
            self._hist_uv = (self._hist_uv if v is not None else [])[-(STILL_DROP - 1):] + [(float(bl.u), float(bl.v))]
            t0, p0 = self._hist[0]
            still = len(self._hist) >= STILL_DROP and \
                np.linalg.norm(p_t - p0) < STILL_V_MS * self.rig.metre_scale * (stamp - t0)
            if still and self.d2.get("still_span"):
                # (pp-detect4) and its left blob stayed within that move's pixels at its depth (a toss's top: the net
                # 3D move ~0, its image path not)
                u0, v0 = self._hist_uv[0]
                span = max(math.hypot(u - u0, w - v0) for u, w in self._hist_uv)
                still = span < STILL_SPAN_S * self.rig.left.fx * STILL_V_MS * self.rig.metre_scale * (stamp - t0) / \
                    max(float(p[2]), 0.2)
            if still:
                self.static.seed(bl, self.scale)  # not a ball in play: forget it, and skip it in the searches
                self.last, self._hist, self._hist_uv = None, [], []
        f, B, z = self.rig.left.fx, self.rig.baseline, p[2]
        sp = self.px_sigma * self.scale * max(1.0, bl.elong / 2)  # smeared blobs: less certain
        s_lat = z / f * sp
        s_z = z * z / (f * B) * sp * np.sqrt(2)
        C_cam = np.diag([s_lat ** 2, s_lat ** 2, s_z ** 2])
        if self.honest_cov:  # (pp-detect4, ROPLAY_BALL_HONEST_COV) the measured noise, along / across the ray
            C_cam = honest_cov_cam(p, f, B)
        Rt = self.T_cam_table[:3, :3]
        if self.d2.get("fuse_depth"):
            return self._fuse_step(stamp, p_t, p, Rt, reset=v is None)
        return (self.T_cam_table @ np.append(p, 1.0))[:3], Rt @ C_cam @ Rt.T

    def _fuse_step(self, stamp: float, p_t: np.ndarray, p_cam: np.ndarray, Rt: np.ndarray, reset: bool):
        """detect2 fuse_depth: the sighting fused with the track's ballistic prediction (a constant-velocity + gravity
        Kalman filter in the table frame), each fix weighted by its real stereo noise -- depth sigma = z^2 / (f B) x
        FUSE_DISP_PX, which at 3-4 m is 0.2-0.4 m, against FUSE_LAT_PX across the ray. Far fixes then move the depth
        little, the lateral much. Reset on a new track, a gap, a bounce over the table, or a fix > FUSE_GATE sigma off
        (a hit). The tracker's own prediction / gating keep using the raw fixes."""
        f, B, z = self.rig.left.fx, self.rig.baseline, max(float(p_cam[2]), 0.2)
        s_lat, s_z = z / f * FUSE_LAT_PX, z * z / (f * B) * FUSE_DISP_PX
        d = Rt @ (np.asarray(p_cam, float) / max(float(np.linalg.norm(p_cam)), 1e-6))  # the ray, table frame: depth
        Rm = s_lat ** 2 * np.eye(3) + (s_z ** 2 - s_lat ** 2) * np.outer(d, d)  # noise lies along it, not the axis
        st = self._fuse
        if st is not None and not reset and 0.0 < stamp - st[0] <= 0.12:
            dt = stamp - st[0]
            x, P = st[1], st[2]
            F = np.eye(6)
            F[:3, 3:] = np.eye(3) * dt
            xp = F @ x
            xp[:3] += 0.5 * G_TABLE * dt * dt
            xp[3:] += G_TABLE * dt
            bounced = xp[2] < BALL_R <= x[2] and abs(xp[0]) <= TABLE_X and abs(xp[1]) <= TABLE_Y
            q = FUSE_ACC ** 2
            Q = np.zeros((6, 6))
            Q[:3, :3], Q[:3, 3:], Q[3:, :3], Q[3:, 3:] = (np.eye(3) * q * dt ** 4 / 4, np.eye(3) * q * dt ** 3 / 2,
                                                         np.eye(3) * q * dt ** 3 / 2, np.eye(3) * q * dt * dt)
            Pp = F @ P @ F.T + Q
            S_ = Pp[:3, :3] + Rm
            inn = p_t - xp[:3]
            if not bounced and float(inn @ np.linalg.solve(S_, inn)) <= FUSE_GATE ** 2:
                K = Pp[:, :3] @ np.linalg.inv(S_)
                x = xp + K @ inn
                P = Pp - K @ Pp[:3, :]
                self._fuse = (stamp, x, P)
                return x[:3].copy(), P[:3, :3].copy()
        v0 = np.zeros(3) if st is None or reset or not 0.0 < stamp - st[0] <= 0.12 else (p_t - st[1][:3]) / (stamp - st[0])
        P = np.zeros((6, 6))
        P[:3, :3] = Rm
        P[3:, 3:] = np.eye(3) * FUSE_V0 ** 2
        self._fuse = (stamp, np.concatenate([p_t, v0]), P)
        return p_t.copy(), Rm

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
