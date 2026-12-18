"""The head stereo source + ball tracker alone on the Thor (no motion, no gate): pairs/s, unpaired, pairs saved by
waiting for the right image (stereo_robot.RIGHT_WAIT_S), tracker ms -- per window, with the A/B of the old pairing.

    taskset -c 3-7,11-13 /data/roplay/venv/bin/python scripts/stereo_pairing_check.py --secs 30 --windows 3
    ... --old            # the pre-fix pairing (a left whose right isn't in yet is dropped at once)
    ROPLAY_TRACK_GPU=0 ...   # the CPU tracker

The bar (play_rally_robot.py budget): pairs/s >= 25. The tracker's sightings don't matter here (no table fit: the head
pose is a placeholder); the run only reads cameras.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
EXTRINSICS = ROOT / "data" / "robot" / "g2_2026-11-28" / "sensor_extrinsics.json"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--secs", type=float, default=30.0)
    ap.add_argument("--windows", type=int, default=3)
    ap.add_argument("--old", action="store_true", help="the pre-fix pairing (RIGHT_WAIT_S = 0)")
    a = ap.parse_args(argv)
    from roplay.rally import sense_procs, stereo_robot
    from roplay.rally.stereo import StereoRig, StereoTracker

    if a.old:
        stereo_robot.RIGHT_WAIT_S = 0.0
    g = sense_procs._open_gdk()
    cam = g.Camera([g.CameraType.kHeadStereoLeft, g.CameraType.kHeadStereoRight])
    time.sleep(1.0)
    rig = StereoRig.from_robot(stereo_robot.read_intrinsics(g, cam), EXTRINSICS)
    T = np.eye(4)
    T[2, 3] = 0.6  # placeholder head pose: pairing and ms only
    tr = StereoTracker(rig, T, transport_s=0.0)
    print(f"pixel path {'cpu' if tr.gpu is None else 'gpu'}, pairing {'old' if a.old else 'wait for right'} "
          f"(RIGHT_WAIT_S {stereo_robot.RIGHT_WAIT_S * 1e3:.1f} ms)", flush=True)
    src = stereo_robot.GdkStereoSource(tr, now=time.monotonic, gdk=g, cam=cam)
    src.start()
    time.sleep(2.0)
    try:
        for w in range(a.windows):
            p0, u0, w0, n0, t0 = src.pairs, src.unpaired, src.waited, len(tr.proc_ms), time.monotonic()
            time.sleep(a.secs)
            dt = time.monotonic() - t0
            ms = tr.proc_ms[n0:]
            print(json.dumps({"window": w, "pairs_per_s": round((src.pairs - p0) / dt, 1),
                              "unpaired": src.unpaired - u0, "saved_by_wait": src.waited - w0,
                              "track_ms_p90": round(float(np.percentile(ms, 90)), 1) if ms else None,
                              "errors": src.errors[-3:]}), flush=True)
            tr.poll(float("inf"))  # nobody reads the observations here: keep the list empty
            if len(tr.proc_ms) > 20000:
                del tr.proc_ms[:10000], tr.seen[:10000]
    finally:
        src.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
