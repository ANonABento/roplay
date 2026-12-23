"""A long-running body-pose worker: frames in on stdin, MediaPipe Pose Landmarker (Apache-2.0) landmarks out on
stdout, one JSON line per frame. Local only: nothing leaves this machine.

Run by the environment that has mediapipe (the repo's own .venv does not: ~/.venvs/roplay-rayban). It imports
nothing from the repo. roplay.social.pose_source.MediaPipeWorker starts it and speaks its protocol:

    in : one JSON header line {"t": seconds, "w": width, "h": height}, then w*h*3 bytes of RGB
    out: one JSON line {"t", "found", "people": [{"image": [[x, y, z, visibility] x 33] (x, y normalised to the
         image), "score": mean visibility}], "ms": time in the model}
    a header {"quit": true} ends it.

    ~/.venvs/roplay-rayban/bin/python scripts/social/pose_worker.py --model ~/roplay_data/gestures/models/pose_landmarker_heavy.task
"""

from __future__ import annotations

import argparse
import json
import sys
import time


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="pose_landmarker_*.task")
    ap.add_argument("--max-people", type=int, default=2)
    ap.add_argument("--min-detect", type=float, default=0.5, help="the detector's own confidence floor")
    a = ap.parse_args()

    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks.python import BaseOptions, vision

    opts = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=a.model),
                                        running_mode=vision.RunningMode.VIDEO, num_poses=a.max_people,
                                        min_pose_detection_confidence=a.min_detect)
    inp, out = sys.stdin.buffer, sys.stdout
    last_ms = -1
    with vision.PoseLandmarker.create_from_options(opts) as pl:
        out.write(json.dumps({"ready": True}) + "\n")
        out.flush()
        while True:
            line = inp.readline()
            if not line:
                return
            head = json.loads(line)
            if head.get("quit"):
                return
            w, h = int(head["w"]), int(head["h"])
            buf = inp.read(w * h * 3)
            rgb = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            ms = max(last_ms + 1, int(round(float(head["t"]) * 1000.0)))  # VIDEO mode: strictly increasing stamps
            last_ms = ms
            t0 = time.perf_counter()
            res = pl.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), ms)
            took = (time.perf_counter() - t0) * 1000.0
            people = []
            for lms in res.pose_landmarks or []:
                pts = [[p.x, p.y, p.z, p.visibility] for p in lms]
                people.append({"image": pts, "score": float(np.mean([p[3] for p in pts]))})
            out.write(json.dumps({"t": head["t"], "found": bool(people), "people": people, "ms": round(took, 2)}) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
