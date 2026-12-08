"""What console v3's producers cost the console process (the only new Thor-side work), measured on this Mac and
scaled to the Thor, per stream at the rates v3 asks for.

    .venv/bin/python scripts/console_v3_cost.py [--data ~/roplay_data/thor_1205/roplay] [--thor-factor 3]

Measured here: the live depth's RZ16 encode (feedlink.zdepth: byte planes + zlib level 1, 320x200) over real head
depth frames; a look's depth (640x400) and label image (once per look, then cached); the world watcher's check (one
stat + a few listdirs, at 1 Hz while a v3 page is open) and its rebuild (on a change) over a copy of a robot day's data.
Bytes/s per stream come from the same frames and the message sizes v3 asks for. The Thor's cores (Cortex-A78AE class)
are slower than this Mac's: --thor-factor scales the times (default 3x, an estimate, not a measurement).
"""

import argparse
import glob
import json
import os
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from roplay.runtime.g2.console import v3enc  # noqa: E402
from roplay.runtime.g2.console.v3 import RATES  # noqa: E402


def timeit(fn, n=50):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=os.path.expanduser("~/roplay_data/thor_1205/roplay"), help="a copy of a robot's $ROPLAY_DATA")
    ap.add_argument("--depth", default="data/robot/items_1130/mix_*_head_depth.npy", help="real head depth frames (640x400 npy)")
    ap.add_argument("--thor-factor", type=float, default=3.0)
    a = ap.parse_args()
    k = a.thor_factor
    rows = []

    files = sorted(glob.glob(a.depth)) or sorted(glob.glob(os.path.join(a.data, "eyes", "*", "*_look", "head_depth.npy")))
    frames = [np.load(f).astype("<u2") for f in files[:8]]
    if not frames:
        print("no depth frames found (--depth)")
        return 2
    half = [np.ascontiguousarray(d[::2, ::2]) for d in frames]
    enc = [v3enc.rz16(d) for d in half]
    t = statistics.median(timeit(lambda d=d: v3enc.rz16(d), 30) for d in half)
    raw, z = half[0].nbytes + 22, statistics.mean(len(e) for e in enc) + 22
    hz = RATES["depth_hz"]
    rows.append(("live depth RZ16 (console, while a v3 3D view shows depth)", f"{hz:g} Hz", t * 1e3, t * hz * 100, t * hz * 100 * k,
                 z * hz / 1e3, f"raw {raw * hz / 1e3:.0f} KB/s -> {z * hz / 1e3:.0f} KB/s ({raw / z:.2f}x smaller)"))

    t = statistics.median(timeit(lambda d=d: v3enc.rz16(d), 10) for d in frames)
    zf = statistics.mean(len(v3enc.rz16(d)) for d in frames)
    rows.append(("look depth RZ16 640x400 (once per look, cached)", "per look", t * 1e3, None, None, None, f"{zf / 1e3:.0f} KB once (raw {frames[0].nbytes / 1e3:.0f} KB)"))

    masks = sorted(glob.glob(os.path.join(a.data, "eyes", "*", "*_look", "masks.npz")))[:6]
    if masks:
        def lab(p):
            img, _ = v3enc.label_image(v3enc.masks_from_npz(p))
            return v3enc.rl8(img)
        t = statistics.median(timeit(lambda p=p: lab(p), 5) for p in masks)
        sz = statistics.mean(len(lab(p)) for p in masks)
        rows.append(("look labels RL8 (once per look, cached)", "per look", t * 1e3, None, None, None, f"{sz / 1e3:.1f} KB once"))

    if os.path.isdir(os.path.join(a.data, "eyes")):
        from roplay.runtime.g2.console.replay import Replay
        from roplay.runtime.g2.console.v3 import V3
        v = V3(Replay(a.data))
        t = timeit(v.signature, 50)
        rows.append(("world check (stat + listdirs, while subscribed)", f"{1 / RATES['world_s']:g} Hz", t * 1e3, t / RATES["world_s"] * 100,
                     t / RATES["world_s"] * 100 * k, 0.0, f"over {a.data}"))
        t = timeit(v.build_world, 5)
        w = v.build_world()
        rows.append(("world rebuild + push (on a change only)", "per change", t * 1e3, None, None, len(json.dumps(w)) / 1e3, "KB per change"))
        stamp = (w.get("look") or {}).get("stamp")
        if stamp:
            t = timeit(lambda: v.look_meta(stamp), 5)
            rows.append(("look meta JSON (once per look)", "per look", t * 1e3, None, None, len(json.dumps(v.look_meta(stamp))) / 1e3, "KB once"))

    # pass-through streams: no work on the Thor beyond the copy the feed / console already do; bytes only
    head = [os.path.getsize(p) for p in glob.glob("data/robot/*/head_color.jpg")] or [60000]
    wrist = [os.path.getsize(p) for p in glob.glob("data/robot/*/left_wrist_color.jpg")] or [400000]
    q = 24 * 8 + 40
    passthru = [("joints (JSON, as v2)", RATES["q_hz"], q), ("head colour JPEG (as the GDK makes it)", RATES["head_hz"], statistics.mean(head)),
                ("each wrist JPEG (strip open)", RATES["wrist_hz"], statistics.mean(wrist)),
                ("LiDAR xyz, both, stride %d (layer on)" % RATES["lidar_stride"], RATES["lidar_hz"], 2 * 20000 / RATES["lidar_stride"] * 12)]
    for name, r, b in passthru:
        rows.append((name, f"{r:g} Hz", None, None, None, b * r / 1e3, "pass-through: bytes only"))

    print(f"console v3 producers: Mac times, Thor estimate x{k:g} (A78AE vs this Mac: an estimate)\n")
    print(f"{'producer':58s} {'rate':>9s} {'ms/call':>8s} {'Mac %core':>9s} {'Thor %core':>10s} {'KB/s':>8s}  note")
    for name, rate, ms, mac, thor, kbs, note in rows:
        f = lambda v, p=1: "—" if v is None else f"{v:.{p}f}"  # noqa: E731
        print(f"{name:58s} {rate:>9s} {f(ms, 2):>8s} {f(mac, 2):>9s} {f(thor, 2):>10s} {f(kbs, 0):>8s}  {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
