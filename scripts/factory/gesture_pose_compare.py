"""Hands in a gesture video: RTMW-l (COCO-WholeBody, 133 keypoints, 21 per hand; the ping-pong lane's model,
roplay.rally.pose2d) against MediaPipe Pose Landmarker (33 landmarks, 3 points per hand; the gesture lane's model,
roplay.factory.gesture.video), on the same frames. Local only: nothing is uploaded.

What it measures, per hand (numbers to <out>/<clip>.json, overlays to <out>/<clip>_overlay_<frame>.png):
    found       share of frames whose wrist, index MCP and pinky MCP are all found (RTMW: SimCC score >=
                RTMW_MIN_SCORE, the rally lift's own min_score; MediaPipe: visibility >= its MIN_VISIBILITY)
    direction   the 2-D hand direction (wrist -> middle of the index and pinky MCPs) of the two models, angle
                between them (deg)
    jitter      the knuckles relative to the wrist minus their zero-phase low pass at the gesture lane's
                SMOOTH_HZ: RMS (px, and as a share of the hand's size: RTMW wrist -> middle MCP, median)
    palm turn   2-D palm width (index MCP <-> pinky MCP) over hand length (wrist -> middle of the MCPs): it falls
                as the palm turns edge-on to the camera. Its range over the clip, per model, and the turn angle
                it implies, arccos(ratio / the clip's largest ratio), against the angle of MediaPipe's own 3-D
                palm normal (world landmarks) to the camera axis
    time        model time per frame on this machine's CPU (RTMW: cv2.dnn forward only; MediaPipe: the reader's
                wall time over the clip, model load and decoding included, read from the run)

The person box for RTMW is the bounding box of MediaPipe's image landmarks in the same frame (no detector:
single-person clip), padded by rally's PAD inside rally's own crop function. Preprocessing is rally's
(roplay.rally.pose2d: 384x288 crop, mean / std, SimCC SPLIT, argmax), run here through cv2.dnn instead of
TensorRT / onnxruntime (neither is on this Mac).

    .venv/bin/python scripts/factory/gesture_pose_compare.py ~/roplay_data/gestures/clips/commons_hand_wave.webm \
        ~/roplay_data/gestures/pose_eval/mediapipe_hand_wave.npz [--frames 20 60 100 140]

The MediaPipe .npz is scripts/factory/gesture_pose_video.py's output for the same clip. RTMW weights (Apache-2.0,
from download.openmmlab.com: rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip) at RTMW_ONNX.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from roplay.factory.gesture.body import SMOOTH_HZ, SMOOTH_ORDER  # noqa: E402
from roplay.factory.gesture.video import MIN_VISIBILITY  # noqa: E402
from roplay.rally.pose2d import IN_H, IN_W, MEAN, SPLIT, STD, _affine, _box_cs  # noqa: E402

DATA = Path.home() / "roplay_data" / "gestures"
RTMW_ONNX = DATA / "models" / "rtmw_l" / "end2end.onnx"
OUT = DATA / "pose_eval"
CV_THREADS = 2  # the Mac is shared
RTMW_MIN_SCORE = 1.5  # roplay.rally.pose3d.lift_clip's min_score: under it a keypoint has no weight in the lift
N_WB = 133
# COCO-WholeBody: body wrists 9 / 10; hands start at 91 (left) / 112 (right), MCP knuckles at +5 index, +9 middle, +17 pinky
WB = {"l": {"wri": 9, "root": 91, "index": 91 + 5, "middle": 91 + 9, "pinky": 91 + 17, "hand": range(91, 112)},
      "r": {"wri": 10, "root": 112, "index": 112 + 5, "middle": 112 + 9, "pinky": 112 + 17, "hand": range(112, 133)}}
# MediaPipe Pose: wrists 15 / 16, pinky 17 / 18, index 19 / 20, thumb 21 / 22
MP = {"l": {"wri": 15, "pinky": 17, "index": 19, "thumb": 21}, "r": {"wri": 16, "pinky": 18, "index": 20, "thumb": 22}}
HAND_BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
              (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17)]
OVERLAY_CROP_PAD = 1.6  # the overlay shows the hand's box this many times its size
# MediaPipe's reader keeps the largest person per frame, which can switch between people. A frame belongs to the
# clip's subject when its box centre is within this share of the median shoulder width of the clip's median centre
SUBJECT_TOL_SHOULDERS = 0.5


def rtmw_frames(video: Path, boxes: np.ndarray):
    """(frames BGR list, (T, 133, 3) keypoints x, y, score, ms per forward)."""
    import cv2

    cv2.setNumThreads(CV_THREADS)
    net = cv2.dnn.readNetFromONNX(str(RTMW_ONNX))
    names = net.getUnconnectedOutLayersNames()
    cap = cv2.VideoCapture(str(video))
    frames, kps, ms = [], [], []
    k = 0
    while True:
        ok, bgr = cap.read()
        if not ok or k >= len(boxes):
            break
        c, s = _box_cs(boxes[k])
        A = _affine(c, s)
        crop = cv2.warpAffine(bgr[:, :, ::-1], A, (IN_W, IN_H), flags=cv2.INTER_LINEAR)
        x = ((crop.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)[None]
        t0 = time.perf_counter()
        net.setInput(np.ascontiguousarray(x), "input")
        sx, sy = net.forward(names)
        ms.append((time.perf_counter() - t0) * 1e3)
        px, py = sx[0].argmax(-1) / SPLIT, sy[0].argmax(-1) / SPLIT
        score = np.minimum(sx[0].max(-1), sy[0].max(-1))
        pts = np.stack([px, py, np.ones_like(px)], -1) @ cv2.invertAffineTransform(A).T
        kps.append(np.concatenate([pts, score[:, None]], 1))
        frames.append(bgr)
        k += 1
    cap.release()
    return frames, np.array(kps, np.float32), float(np.median(ms))


def lowpass_residual(x: np.ndarray, fps: float) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt

    sos = butter(SMOOTH_ORDER, SMOOTH_HZ, fs=fps, output="sos")
    return x - sosfiltfilt(sos, x, axis=0)


def ang2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle (deg) between 2-D vectors, per row."""
    c = np.sum(a * b, 1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-9)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def stats(x: np.ndarray, nd: int = 2) -> dict:
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "median": round(float(np.median(x)), nd), "p10": round(float(np.percentile(x, 10)), nd),
            "p90": round(float(np.percentile(x, 90)), nd)}


def subject_frames(boxes: np.ndarray, mp_img: np.ndarray) -> np.ndarray:
    """(T,) bool: the frames whose MediaPipe person is the clip's subject (SUBJECT_TOL_SHOULDERS)."""
    c = 0.5 * (boxes[:, :2] + boxes[:, 2:4])
    shoulders = float(np.median(np.linalg.norm(mp_img[:, 11, :2] - mp_img[:, 12, :2], axis=1)))
    return np.linalg.norm(c - np.median(c, 0), axis=1) <= SUBJECT_TOL_SHOULDERS * shoulders


def fill(x: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """(T, ...) with the rows where ok is False interpolated, per value, from the rows where it is True."""
    flat = x.reshape(len(x), -1).astype(float).copy()
    idx = np.arange(len(x))
    for c in range(flat.shape[1]):
        flat[~ok, c] = np.interp(idx[~ok], idx[ok], flat[ok, c])
    return flat.reshape(x.shape)


def hand_numbers(s: str, kp: np.ndarray, mp_img: np.ndarray, mp_vis: np.ndarray, mp_world: np.ndarray, fps: float,
                 subj: np.ndarray) -> dict:
    """The numbers of one hand (module doc). RTMW ran on the subject in every frame; MediaPipe's landmarks count
    only in the subject's frames (`subj`), and are interpolated over the others for the jitter's low pass."""
    w = WB[s]
    m = MP[s]
    mp_img, mp_vis, mp_world = fill(mp_img, subj), np.where(subj[:, None], mp_vis, 0.0), fill(mp_world, subj)
    r_ok = np.all(kp[:, [w["wri"], w["index"], w["pinky"]], 2] >= RTMW_MIN_SCORE, axis=1)
    m_ok = subj & np.all(mp_vis[:, [m["wri"], m["index"], m["pinky"]]] >= MIN_VISIBILITY, axis=1)
    rw, ri, rp, rm = (kp[:, w[k], :2] for k in ("wri", "index", "pinky", "middle"))
    mw, mi, mpk = (mp_img[:, m[k], :2] for k in ("wri", "index", "pinky"))
    r_dir, m_dir = 0.5 * (ri + rp) - rw, 0.5 * (mi + mpk) - mw
    both = r_ok & m_ok
    size = float(np.median(np.linalg.norm(rm - rw, axis=1)[r_ok])) if r_ok.any() else float("nan")
    out = {"found_share": {"rtmw": round(float(r_ok.mean()), 3), "mediapipe": round(float(m_ok[subj].mean()), 3)},
           "score": {"rtmw_simcc_median": {k: round(float(np.median(kp[:, w[k], 2])), 2) for k in ("wri", "index", "pinky", "middle")},
                     "rtmw_hand21_median": round(float(np.median(kp[:, list(w["hand"]), 2])), 2),
                     "mediapipe_visibility_median": {k: round(float(np.median(mp_vis[:, m[k]])), 3) for k in ("wri", "index", "pinky")}},
           "hand_size_px": round(size, 1),
           "direction_angle_between_models_deg": stats(ang2(r_dir[both], m_dir[both]), 1),
           "wrist_offset_between_models_px": stats(np.linalg.norm(rw - mw, axis=1)[both], 1)}
    jit = {}
    # (every frame given, whatever the score: both models give a position in every frame and the low pass needs a
    # whole track; the scores are reported above)
    for name, pts in (("rtmw", (ri - rw, rp - rw)), ("mediapipe", (mi - mw, mpk - mw))):
        res =[np.linalg.norm(lowpass_residual(np.nan_to_num(p), fps), axis=1) for p in pts]
        rms = float(np.sqrt(np.mean(np.concatenate(res) ** 2)))
        jit[name] = {"rms_px": round(rms, 2), "share_of_hand": round(rms / size, 3)}
    out["knuckle_jitter_above_lowpass"] = jit
    # palm turn: 2-D width over length; and MediaPipe's 3-D palm normal against the camera axis
    def ratio(i, p, wr):
        return np.linalg.norm(i - p, axis=1) / np.maximum(np.linalg.norm(0.5 * (i + p) - wr, axis=1), 1e-6)

    rr, mr = ratio(ri, rp, rw), ratio(mi, mpk, mw)
    turn = lambda q, ok: np.degrees(np.arccos(np.clip(q / np.nanpercentile(q[ok], 98), 0, 1)))  # noqa: E731
    W3 = mp_world
    n3 = np.cross(W3[:, m["index"]] - W3[:, m["wri"]], W3[:, m["pinky"]] - W3[:, m["wri"]])
    n3 /= np.maximum(np.linalg.norm(n3, axis=1, keepdims=True), 1e-9)
    mp3_turn = np.degrees(np.arccos(np.clip(np.abs(n3[:, 2]), 0, 1)))  # 0: palm (or back) square to the camera
    rt, mt = turn(rr, r_ok), turn(mr, m_ok)
    out["palm"] = {"width_over_length": {"rtmw": stats(rr[r_ok]), "mediapipe": stats(mr[m_ok])},
                   "turn_from_2d_deg": {"rtmw": stats(rt[r_ok], 1), "mediapipe": stats(mt[m_ok], 1)},
                   "turn_mediapipe_3d_normal_deg": stats(mp3_turn[m_ok], 1),
                   "corr_turn": {"rtmw_2d_vs_mediapipe_3d": round(float(np.corrcoef(rt[both], mp3_turn[both])[0, 1]), 2),
                                 "mediapipe_2d_vs_mediapipe_3d": round(float(np.corrcoef(mt[both], mp3_turn[both])[0, 1]), 2),
                                 "rtmw_2d_vs_mediapipe_2d": round(float(np.corrcoef(rt[both], mt[both])[0, 1]), 2)}}
    # which face is toward the camera (2-D sign of the palm normal, thumb side known from the hand's side):
    # RTMW from the index / pinky MCPs about the wrist; MediaPipe's 3-D normal's sign along the camera axis
    z2 = (ri - rw)[:, 0] * (rp - rw)[:, 1] - (ri - rw)[:, 1] * (rp - rw)[:, 0]
    out["palm"]["rtmw_face_sign_flips"] = int(np.sum(np.diff(np.sign(z2[r_ok])) != 0))
    out["palm"]["mediapipe3d_face_sign_flips"] = int(np.sum(np.diff(np.sign(n3[m_ok, 2])) != 0))
    return out


def overlay(frame, kp: np.ndarray, mp_img: np.ndarray, s: str, path: Path) -> None:
    import cv2

    w, m = WB[s], MP[s]
    img = frame.copy()
    hand = kp[list(w["hand"])]
    for a, b in HAND_BONES:
        if min(hand[a, 2], hand[b, 2]) >= RTMW_MIN_SCORE:
            cv2.line(img, tuple(int(v) for v in hand[a, :2]), tuple(int(v) for v in hand[b, :2]), (0, 200, 255), 2)
    for p in hand:
        cv2.circle(img, (int(p[0]), int(p[1])), 4, (0, 200, 255) if p[2] >= RTMW_MIN_SCORE else (0, 0, 255), -1)
    cv2.circle(img, (int(kp[w["wri"], 0]), int(kp[w["wri"], 1])), 7, (0, 200, 255), 2)
    for k in ("wri", "index", "pinky", "thumb"):
        p = mp_img[m[k], :2]
        cv2.drawMarker(img, (int(p[0]), int(p[1])), (255, 80, 0), cv2.MARKER_CROSS, 16, 3)
    pts = np.vstack([hand[:, :2], mp_img[[m[k] for k in m], :2]])
    c, half = pts.mean(0), OVERLAY_CROP_PAD * max(np.ptp(pts, 0).max(), 40) / 2
    y0, y1 = int(max(0, c[1] - half)), int(min(img.shape[0], c[1] + half))
    x0, x1 = int(max(0, c[0] - half)), int(min(img.shape[1], c[0] + half))
    crop = cv2.resize(img[y0:y1, x0:x1], (480, int(480 * (y1 - y0) / max(1, x1 - x0))))
    cv2.putText(crop, "RTMW-l 21 pts (orange)  MediaPipe Pose 4 pts (blue +)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.imwrite(str(path), crop)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("video", type=Path)
    ap.add_argument("mediapipe", type=Path, help="gesture_pose_video.py's .npz for the same clip")
    ap.add_argument("--frames", type=int, nargs="*", default=[20, 60, 100, 140], help="overlay these frames")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    z = np.load(a.mediapipe.expanduser())
    W, H = (int(v) for v in z["size"])
    img = np.array(z["image"], float)
    img[..., 0] *= W
    img[..., 1] *= H
    vis, fps = np.array(z["visibility"], float), float(z["fps"])
    # the person's box: MediaPipe's landmarks in that frame
    boxes = np.concatenate([np.nanmin(img[..., :2], 1), np.nanmax(img[..., :2], 1)], 1)
    subj = subject_frames(boxes, img)
    boxes = fill(boxes, subj)  # (RTMW is kept on the subject: in the other frames its box comes from its neighbours)
    frames, kp, ms = rtmw_frames(a.video.expanduser(), boxes)
    T = len(kp)
    img, vis, world, subj = img[:T], vis[:T], np.array(z["world"], float)[:T], subj[:T]
    res = {"clip": a.video.name, "frames": T, "fps": fps, "size": [W, H], "box": "MediaPipe image landmarks' bbox, rally PAD",
           "rtmw": {"onnx": str(RTMW_ONNX), "runtime": f"cv2.dnn (OpenCV), {CV_THREADS} threads", "ms_per_frame_median": round(ms, 1),
                    "min_score": RTMW_MIN_SCORE, "body_score_median": round(float(np.median(kp[:, :17, 2])), 2)},
           "mediapipe_subject_frames": int(subj.sum()),
           "hands": {s: hand_numbers(s, kp, img, vis, world, fps, subj) for s in ("l", "r")}}
    a.out.mkdir(parents=True, exist_ok=True)
    stem = a.video.stem
    (a.out / f"{stem}.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(a.out / f"{stem}_rtmw.npz", kp=kp, fps=np.float64(fps), size=np.array([W, H]))
    # the waving hand: the one whose wrist is higher in the image (smaller y) over the subject's frames
    moving = min(("l", "r"), key=lambda s: float(np.median(kp[subj, WB[s]["wri"], 1])))
    for f in a.frames:
        if 0 <= f < T and subj[f]:
            overlay(frames[f], kp[f], img[f], moving, a.out / f"{stem}_overlay_{f:03d}.png")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
