"""Keypoint noise of the 2-D pose model (RTMW-l) at the robot's pixel scale, measured on OpenTTGames frames (eval
use only: CC BY-NC-SA). The players there are ~300 px per metre (focal ~1400 px, ~4.5 m away) -- about the head
stereo at full resolution (assumed fx 1100, hitter 3.6-4.2 m: 260-305 px/m); the head colour camera (fx 305) is
~75 px/m.

1. **Scale**: each frame is downscaled by s (1, 0.5, 0.25), RTMW run on the scaled person box, keypoints mapped
   back; the difference to the full-resolution keypoints, in pixels *at scale s*, is the extra error of seeing the
   person smaller.
2. **Jitter at native scale**: the second difference of each keypoint over three consecutive 120 fps frames
   (8 ms apart, motion nearly linear) / sqrt(6) -- the frame-to-frame noise.
Splits body / hand points (wrists + knuckles), and for the hands by image speed (blur).

    PYTHONPATH=. python scripts/pose/kp_noise.py --out out/ping_pong/simv2/kp_noise.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main():
    import cv2

    from roplay.rally.human import J
    from roplay.rally.pose2d import PersonDetector, PoseModel
    from roplay.rally.pose3d import wholebody_to_joints

    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="out/ping_pong/simv2/ttg/clips")
    ap.add_argument("--videos", nargs="+", default=["test_1", "test_2", "test_3", "test_4"])
    ap.add_argument("--per-video", type=int, default=12)
    ap.add_argument("--out", default="out/ping_pong/simv2/kp_noise.json")
    a = ap.parse_args()
    det, pm = PersonDetector(), PoseModel()
    hand = [J[n] for n in ("l_wri", "r_wri", "l_index", "l_middle", "l_pinky", "r_index", "r_middle", "r_pinky")]
    body = [i for i in range(23) if i not in hand]
    diffs = {s: {"body": [], "hand": []} for s in (0.5, 0.25)}
    jit = {"body": [], "hand_slow": [], "hand_fast": []}
    for video in a.videos:
        rows = json.loads((ROOT / a.clips / f"{video}_rows.json").read_text())
        cap = cv2.VideoCapture(str(ROOT / f"data/pingpong/openttgames/raw/{video}.mp4"))
        for r in [x for x in rows if "lift" in x][: a.per_video]:
            f_c = int(round(r["t_hit_frame"]))
            for f0 in (f_c - 30, f_c - 3):  # backswing and near contact
                cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
                frames = [cap.read()[1] for _ in range(3)]
                if any(f is None for f in frames):
                    continue
                boxes = det(frames[1])
                W = frames[1].shape[1]
                side = r["side"]
                cand = [b for b in boxes if ((b[0] + b[2]) / 2 - W / 2) * side > W * 0.05]
                if not cand:
                    continue
                box = max(cand, key=lambda b: b[3] - b[1])[:4]
                kps = [wholebody_to_joints(pm(f, [box]))[0] for f in frames]
                ref = kps[1]
                ok = ref[:, 2] > 2.5
                # jitter: second difference over 3 frames
                d2 = np.linalg.norm(kps[0][:, :2] - 2 * kps[1][:, :2] + kps[2][:, :2], axis=1) / np.sqrt(6)
                spd = np.linalg.norm(kps[2][:, :2] - kps[0][:, :2], axis=1) / 2  # px per frame (120 fps)
                for i in range(23):
                    if not (ok[i] and kps[0][i, 2] > 2.5 and kps[2][i, 2] > 2.5):
                        continue
                    if i in hand:
                        jit["hand_fast" if spd[i] > 8 else "hand_slow"].append(float(d2[i]))
                    else:
                        jit["body"].append(float(d2[i]))
                for s in diffs:
                    small = cv2.resize(frames[1], None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                    kp = wholebody_to_joints(pm(small, [np.asarray(box) * s]))[0]
                    e = np.linalg.norm(kp[:, :2] - ref[:, :2] * s, axis=1)  # px at scale s
                    for i in range(23):
                        if ok[i]:
                            diffs[s]["hand" if i in hand else "body"].append(float(e[i]))
    rep = {"note": "px; scale s: error at that scale vs the full-res keypoints; jitter: native 120 fps",
           "scale": {str(s): {k: {"n": len(v), "median": float(np.median(v)), "rms_robust": float(1.4826 * np.median(v)), "p90": float(np.percentile(v, 90))}
                               for k, v in d.items() if v} for s, d in diffs.items()},
           "jitter_native": {k: {"n": len(v), "median": float(np.median(v)), "sd_robust": float(1.4826 * np.median(v))} for k, v in jit.items() if v}}
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
