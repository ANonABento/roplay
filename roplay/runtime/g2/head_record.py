"""Record the head camera (colour + the depth of the same moment + the head / body joints) at a fixed rate. Read-only:
nothing moves. Its own GDK Camera in its own process (as console/feed.py and cam_snap.py open theirs), so it can run
beside a live session.

Robot-day uses (docs/runbook_1212_social.md):
- the counter footage that sets the near gate (configs/social/glance_policy.yaml near: R, depth noise, the
  threshold) and the head-still numbers (configs/social/head.yaml): 10 minutes, people walking up and past;
- finger stills for the speech-sight bench (roplay.social.speech_sight_bench): `--label n3` while holding up three
  fingers writes robot_n3_<k>.jpg (the bench reads the count from the name).

    cd ~/roplay_git/roplay/runtime/g2 && source ~/app/env.sh ~/app
    python3 head_record.py /data/roplay/social/counter_$(date +%m%d_%H%M) --seconds 600 --rate 10
    python3 head_record.py /data/roplay/social/fingers --seconds 2 --rate 2 --label n3

Files: color/<k>.jpg, depth/<k>.png (uint16, the camera's own units), frames.jsonl (per frame: k, wall, colour and
depth stamps ns, the joints); with --label: <out>/robot_<label>_<k>.jpg only.
"""

import argparse
import json
import os
import time

import numpy as np
from g2common import BODY, HEAD, gdk, positions


def decode(img, depth: bool):
    import cv2

    b = np.frombuffer(bytes(img.data), np.uint8)
    h, w = int(img.height), int(img.width)
    if depth:
        return b.view("<u2").reshape(h, w) if b.size == h * w * 2 else cv2.imdecode(b, cv2.IMREAD_UNCHANGED)
    if b.size == h * w * 3:
        return cv2.cvtColor(b.reshape(h, w, 3), cv2.COLOR_RGB2BGR)
    return cv2.imdecode(b, cv2.IMREAD_COLOR)


def main() -> None:
    import cv2

    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=600.0)
    ap.add_argument("--rate", type=float, default=10.0, help="frames per second (the near gate looks at 10)")
    ap.add_argument("--label", default="", help="finger stills: robot_<label>_<k>.jpg, colour only")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if not a.label:
        os.makedirs(os.path.join(a.out, "color"), exist_ok=True)
        os.makedirs(os.path.join(a.out, "depth"), exist_ok=True)
    with gdk() as g:
        cam, robot = g.Camera([g.CameraType.kHeadColor, g.CameraType.kHeadDepth]), g.Robot()
        log = open(os.path.join(a.out, "frames.jsonl"), "a")
        t_end, k, last = time.time() + a.seconds, 0, None
        while time.time() < t_end:
            t0 = time.time()
            try:
                col = cam.get_latest_image(g.CameraType.kHeadColor, 500)
            except RuntimeError:
                time.sleep(0.05)
                continue
            if col.timestamp_ns == last:
                time.sleep(0.01)
                continue
            last = col.timestamp_ns
            bgr = decode(col, False)
            if a.label:
                cv2.imwrite(os.path.join(a.out, f"robot_{a.label}_{k:03d}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
                rec = {"k": k, "wall": t0, "color_ns": col.timestamp_ns}
            else:
                dep = cam.get_nearest_image(g.CameraType.kHeadDepth, col.timestamp_ns, 100)
                cv2.imwrite(os.path.join(a.out, "color", f"{k:05d}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
                cv2.imwrite(os.path.join(a.out, "depth", f"{k:05d}.png"), decode(dep, True))
                joints = dict(zip(BODY + HEAD, positions(robot, BODY + HEAD), strict=True))
                rec = {"k": k, "wall": t0, "color_ns": col.timestamp_ns, "depth_ns": dep.timestamp_ns, "joints": joints}
            log.write(json.dumps(rec) + "\n")
            k += 1
            time.sleep(max(0.0, 1.0 / a.rate - (time.time() - t0)))
        log.close()
        print(f"{k} frames in {a.out}", flush=True)


if __name__ == "__main__":
    main()
