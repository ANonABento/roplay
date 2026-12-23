"""A long-running top-down pose worker: a person detector (YOLOX-nano, HumanArt; mmdeploy ONNX) then RTMPose /
RTMW (SimCC heads; mmdeploy ONNX) on the person's box, ONNX Runtime on the CPU. Frames in on stdin, COCO-17
keypoints out on stdout, the same protocol as scripts/social/pose_worker.py. Local only.

Run by an environment with onnxruntime + numpy + opencv (the repo's .venv has none: ~/.venvs/roplay-pose). It imports
nothing from the repo. Pre- and post-processing follow roplay.rally.pose2d (the ping-pong reader's RTMW code: the
box to a padded crop, ImageNet mean / std, SimCC argmax / split) and rtmlib's YOLOX (letterbox to 416, pad 114).

    ~/.venvs/roplay-pose/bin/python scripts/social/rtm_worker.py --pose .../end2end.onnx --det .../end2end.onnx --size 192x256
"""

from __future__ import annotations

import argparse
import json
import sys
import time

MEAN = (123.675, 116.28, 103.53)
STD = (58.395, 57.12, 57.375)
SPLIT = 2.0  # SimCC bins per pixel
PAD = 1.25  # the box is grown by this before the crop
DET_SIZE = 416
DET_PAD = 114
N_BODY = 17  # COCO-17 first (RTMW's 133 start with them)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pose", required=True)
    ap.add_argument("--det", required=True)
    ap.add_argument("--size", default="192x256", help="pose input WxH")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--min-det", type=float, default=0.3)
    a = ap.parse_args()
    import cv2
    import numpy as np
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    pose = ort.InferenceSession(a.pose, so, providers=["CPUExecutionProvider"])
    det = ort.InferenceSession(a.det, so, providers=["CPUExecutionProvider"])
    W, H = (int(x) for x in a.size.split("x"))
    mean, std = np.array(MEAN, np.float32), np.array(STD, np.float32)

    def detect(rgb):
        h, w = rgb.shape[:2]
        r = min(DET_SIZE / h, DET_SIZE / w)
        img = np.full((DET_SIZE, DET_SIZE, 3), DET_PAD, np.uint8)
        img[: int(h * r), : int(w * r)] = cv2.resize(rgb[..., ::-1], (int(w * r), int(h * r)))  # BGR, as mmdet
        dets, labels = det.run(None, {det.get_inputs()[0].name: img.transpose(2, 0, 1)[None].astype(np.float32)})
        dets, labels = dets[0], labels[0]
        keep = (dets[:, 4] >= a.min_det) & (labels == 0)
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

    out = sys.stdout
    out.write(json.dumps({"ready": True}) + "\n")
    out.flush()
    inp = sys.stdin.buffer
    while True:
        line = inp.readline()
        if not line:
            return
        head = json.loads(line)
        if head.get("quit"):
            return
        w, h = int(head["w"]), int(head["h"])
        rgb = np.frombuffer(inp.read(w * h * 3), np.uint8).reshape(h, w, 3)
        t0 = time.perf_counter()
        boxes, scores = detect(rgb)
        t_det = time.perf_counter() - t0
        people = []
        if len(boxes):
            batch, cs = [], []
            for b in boxes[:2]:
                x, c, s = crop(rgb, b)
                batch.append(x)
                cs.append((c, s))
            sx, sy = pose.run(None, {pose.get_inputs()[0].name: np.stack(batch)})
            for k, (c, s) in enumerate(cs):
                ix, iy = sx[k, :N_BODY].argmax(-1), sy[k, :N_BODY].argmax(-1)
                conf = np.minimum(sx[k, :N_BODY].max(-1), sy[k, :N_BODY].max(-1))
                px = ix / SPLIT / W * s[0] + c[0] - s[0] / 2
                py = iy / SPLIT / H * s[1] + c[1] - s[1] / 2
                pts = [[float(px[i] / w), float(py[i] / h), 0.0, float(np.clip(conf[i], 0, 1))] for i in range(N_BODY)]
                people.append({"image": pts, "score": float(np.mean([p[3] for p in pts])), "coco17": True})
        took = (time.perf_counter() - t0) * 1000.0
        out.write(json.dumps({"t": head["t"], "found": bool(people), "people": people, "ms": round(took, 2),
                              "det_ms": round(t_det * 1000.0, 2)}) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
