"""Save one head color + depth frame (and the body/head joints at that moment). Read-only.

    python3 cam_snap.py /data/roplay/snaps/can1
writes <prefix>_color.jpg, <prefix>_depth.npy (uint16 mm), <prefix>_depth.png (preview),
<prefix>_meta.json (timestamps, encodings, intrinsics, joints).
"""

import argparse
import json
import os

import numpy as np
from g2common import BODY, HEAD, gdk, positions

ap = argparse.ArgumentParser()
ap.add_argument("prefix")
args = ap.parse_args()
os.makedirs(os.path.dirname(os.path.abspath(args.prefix)), exist_ok=True)


def fields(img):
    return {k: getattr(img, k) for k in dir(img) if not k.startswith("_") and k != "data"
            and not callable(getattr(img, k))}


with gdk() as g:
    import cv2

    cam, robot = g.Camera(), g.Robot()
    color = cam.get_latest_image(g.CameraType.kHeadColor, 2000)
    depth = cam.get_nearest_image(g.CameraType.kHeadDepth, color.timestamp_ns, 2000)
    joints = dict(zip(BODY + HEAD, positions(robot, BODY + HEAD), strict=True))
    meta = {"color": fields(color), "depth": fields(depth), "joints": joints}
    for k in ("color", "depth"):
        meta[k] = {a: (str(b) if not isinstance(b, (int, float, str)) else b) for a, b in meta[k].items()}
    meta["intrinsic"] = {
        k: [float(x) for x in getattr(cam.get_camera_intrinsic(t), "intrinsic", [])]
        for k, t in (("color", g.CameraType.kHeadColor), ("depth", g.CameraType.kHeadDepth))
    }
    print(json.dumps(meta, indent=1, default=str), flush=True)

    cbuf = np.frombuffer(bytes(color.data), np.uint8)
    h, w = color.height, color.width
    if cbuf.size == h * w * 3:  # raw RGB
        cv2.imwrite(args.prefix + "_color.jpg", cv2.cvtColor(cbuf.reshape(h, w, 3), cv2.COLOR_RGB2BGR))
    else:  # already compressed
        open(args.prefix + "_color.jpg", "wb").write(cbuf.tobytes())
    d = np.frombuffer(bytes(depth.data), np.uint16)
    if d.size == depth.height * depth.width:
        d = d.reshape(depth.height, depth.width)
    else:
        d = cv2.imdecode(np.frombuffer(bytes(depth.data), np.uint8), cv2.IMREAD_UNCHANGED)
    np.save(args.prefix + "_depth.npy", d)
    valid = d[d > 0]
    print(f"depth {d.shape} {d.dtype}: valid {valid.size / d.size:.0%}, "
          f"range {valid.min() if valid.size else 0}..{valid.max() if valid.size else 0} mm, "
          f"centre {d[d.shape[0] // 2, d.shape[1] // 2]} mm", flush=True)
    vis = cv2.applyColorMap(cv2.convertScaleAbs(np.clip(d, 0, 2000), alpha=255 / 2000), cv2.COLORMAP_TURBO)
    vis[d == 0] = 0
    cv2.imwrite(args.prefix + "_depth.png", vis)
    json.dump(meta, open(args.prefix + "_meta.json", "w"), indent=1, default=str)
    print("saved", args.prefix + "_*", "dt color-depth ms:",
          (color.timestamp_ns - depth.timestamp_ns) / 1e6, flush=True)
