"""One labelled shot from every camera (read-only, nothing moves) -- prop photos for perception.

    source ~/app/env.sh ~/app
    python3 capture_view.py /data/roplay/props_<date> can_01 --note "can 70 cm ahead, 15 cm left"

Writes <label>_<camera>.jpg (color) / .npy (depth, uint16 mm) and <label>.json: joint positions
at capture, image sizes / timestamps and the note (tape-measured truth, if any). Same g2common
helper as twin_snapshot.py (copy g2common.py + g2math.py alongside).
"""

import argparse
import json
import os
import time

import cv2
import numpy as np
from g2common import gdk


def _joints(robot):
    return {s["name"]: s.get("position") for s in robot.get_joint_states()["states"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("label")
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    with gdk() as g:
        robot, cam = g.Robot(), g.Camera()
        C = g.CameraType
        cams = {"head_color": C.kHeadColor, "head_depth": C.kHeadDepth,
                "left_wrist_color": C.kHandLeftColor, "right_wrist_color": C.kHandRightColor}
        meta = {"label": args.label, "note": args.note, "t": time.time(), "joints": _joints(robot)}
        for key, t in cams.items():
            im = cam.get_latest_image(t, 2000)
            if im is None:
                meta[key] = "no image"
                continue
            h, w = im.height, im.width
            buf = np.frombuffer(bytes(im.data), np.uint8)
            meta[key] = dict(w=w, h=h, ts=int(im.timestamp_ns), enc=str(getattr(im, "encoding", "")))
            path = os.path.join(args.out, f"{args.label}_{key}")
            if "depth" in key:
                d = np.frombuffer(bytes(im.data), np.uint16)
                d = d.reshape(h, w) if d.size == h * w else cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
                np.save(path + ".npy", d)
            elif buf.size == h * w * 3:
                cv2.imwrite(path + ".jpg", cv2.cvtColor(buf.reshape(h, w, 3), cv2.COLOR_RGB2BGR))
            else:
                open(path + ".jpg", "wb").write(buf.tobytes())
        meta["joints_after"] = _joints(robot)
        json.dump(meta, open(os.path.join(args.out, args.label + ".json"), "w"), indent=1)
    print("saved", args.label, {k: (v if isinstance(v, str) else f"{v['w']}x{v['h']}")
                               for k, v in meta.items() if k.endswith(("color", "depth"))})


if __name__ == "__main__":
    main()
