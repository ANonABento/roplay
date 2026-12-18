"""The server's pose on the truth frames (12-18, pp10-detect): YOLOX (HumanArt, person boxes) inside the far-end ROI,
then RTMW-x (133 whole-body keypoints: body, feet, face, both hands) on each person, ONNX Runtime on the CPU. Same pre-
and post-processing as scripts/social/rtm_worker.py (and roplay.rally.pose2d). Runs in ~/.venvs/roplay-pose; imports
nothing from the repo.

Jobs: <PP_TRUTH>/<run>/pose_jobs.json (scripts/pp_truth_label.py posejobs): {"stereo_dir", "roi": {"l": [x0, y0, x1,
y1], "r": [...]}, "frames": [[i, n], ...]} -> <run>/pose.json {"frames": [{"i", "side", "people": [{"box", "score",
"kp": [[u, v, conf] x 133]}]}]} (full-res pixels).

    ~/.venvs/roplay-pose/bin/python scripts/pp_truth_pose.py ~/roplay_data/pp_truth/<run> [...]
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

MODELS = Path(os.environ.get("PP_POSE_MODELS", Path.home() / "roplay_data" / "social" / "models"))
POSE = MODELS / "rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122" / "end2end.onnx"
DET = MODELS / "yolox_nano_8xb8-300e_humanart-40f6f0d0" / "20230928" / "yolox_onnx" / "end2end.onnx"
W, H = 288, 384
MEAN = (123.675, 116.28, 103.53)
STD = (58.395, 57.12, 57.375)
SPLIT = 2.0
PAD = 1.25
DET_SIZE = 416
MIN_DET = 0.25


def main() -> int:
    import cv2
    import numpy as np
    import onnxruntime as ort

    det_path = DET if DET.exists() else next(MODELS.glob("yolox_nano*/**/end2end.onnx"))
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(os.environ.get("PP_POSE_THREADS", "1"))
    pose = ort.InferenceSession(str(POSE), so, providers=["CPUExecutionProvider"])
    det = ort.InferenceSession(str(det_path), so, providers=["CPUExecutionProvider"])
    mean, std = np.array(MEAN, np.float32), np.array(STD, np.float32)

    def detect(bgr):
        h, w = bgr.shape[:2]
        r = min(DET_SIZE / h, DET_SIZE / w)
        img = np.full((DET_SIZE, DET_SIZE, 3), 114, np.uint8)
        img[: int(h * r), : int(w * r)] = cv2.resize(bgr, (int(w * r), int(h * r)))
        dets, labels = det.run(None, {det.get_inputs()[0].name: img.transpose(2, 0, 1)[None].astype(np.float32)})
        dets, labels = dets[0], labels[0]
        keep = (dets[:, 4] >= MIN_DET) & (labels == 0)
        return dets[keep, :4] / r, dets[keep, 4]

    def crop(rgb, box):
        x0, y0, x1, y1 = box
        c = np.array([(x0 + x1) / 2, (y0 + y1) / 2], np.float32)
        bw, bh = x1 - x0, y1 - y0
        if bw > bh * W / H:
            bh = bw * H / W
        else:
            bw = bh * W / H
        s = np.array([bw * PAD, bh * PAD], np.float32)
        M = np.array([[W / s[0], 0, W / 2 - c[0] * W / s[0]], [0, H / s[1], H / 2 - c[1] * H / s[1]]], np.float32)
        img = cv2.warpAffine(rgb, M, (W, H), flags=cv2.INTER_LINEAR)
        return ((img.astype(np.float32) - mean) / std).transpose(2, 0, 1), c, s

    for rd in sys.argv[1:]:
        rd = Path(rd)
        jobs = json.loads((rd / "pose_jobs.json").read_text())
        st = Path(jobs["stereo_dir"])
        out, t0 = [], time.time()
        for i, n, side in jobs["frames"]:
            bgr = cv2.imread(str(st / f"{n:06d}_{side}.jpg"))
            x0, y0, x1, y1 = (int(v) for v in jobs["roi"][side])
            roi = bgr[y0:y1, x0:x1]
            boxes, scores = detect(roi)
            people = []
            if len(boxes):
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                order = np.argsort(-scores)[:2]
                batch, cs, bx = [], [], []
                for k in order:
                    b = boxes[k] + np.array([x0, y0, x0, y0], np.float32)
                    x, c, s = crop(rgb, b)
                    batch.append(x)
                    cs.append((c, s))
                    bx.append((b, float(scores[k])))
                sx, sy = pose.run(None, {pose.get_inputs()[0].name: np.stack(batch)})
                for k, (c, s) in enumerate(cs):
                    ix, iy = sx[k].argmax(-1), sy[k].argmax(-1)
                    conf = np.minimum(sx[k].max(-1), sy[k].max(-1))
                    px = ix / SPLIT / W * s[0] + c[0] - s[0] / 2
                    py = iy / SPLIT / H * s[1] + c[1] - s[1] / 2
                    people.append({"box": [round(float(v), 1) for v in bx[k][0]], "score": round(bx[k][1], 3),
                                   "kp": [[round(float(px[j]), 1), round(float(py[j]), 1), round(float(conf[j]), 3)]
                                          for j in range(len(px))]})
            out.append({"i": i, "side": side, "people": people})
            if len(out) % 200 == 0:
                print(f"{rd.name}: {len(out)}/{len(jobs['frames'])} ({(time.time() - t0) / len(out) * 1e3:.0f} ms/frame)",
                      flush=True)
        (rd / "pose.json").write_text(json.dumps({"frames": out, "ms_per_frame": round((time.time() - t0) / max(1, len(out)) * 1e3, 1)}))
        print(f"{rd.name}: pose done, {len(out)} frames", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
