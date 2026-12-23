"""Fit ball / table parameters (roplay.rally.ball_calib) to ball tracks and save them for the predictor.

Robot day: replay a stage-1 stereo recording through the tracker, then fit:
    .venv/bin/python scripts/rally_calibrate.py --obs out/ping_pong/robot_obs.jsonl --save out/ping_pong/ball_params_robot.json
    (one JSON line per frame: {"stamp": s, "pos": [x, y, z] table frame, "sigma": m}; frames without a ball omitted)

Twin self-test (does the hook recover a table it wasn't told about?):
    .venv/bin/python scripts/rally_calibrate.py --twin soft --n 20 --save out/ping_pong/ball_params_twin_soft.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's roplay, not the venv's install

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs", help="JSONL of frames (robot recording replayed through the tracker)")
    ap.add_argument("--twin", choices=["soft", "published"], help="self-test on twin flights instead")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", type=float, default=0.3, help="twin: scale on the tracker's range noise (close-range capture)")
    ap.add_argument("--fields", nargs="*", default=[], help="also fit these BallParams fields over whole tracks (slow; e.g. cd)")
    ap.add_argument("--save", default=None)
    a = ap.parse_args()

    from roplay.rally import ball_physics as bp
    from roplay.rally.ball_calib import calibrate, calibrate_table, split_tracks
    from roplay.rally.schemas import BallObservation

    t0 = time.time()
    if a.obs:
        rows = [json.loads(line) for line in Path(a.obs).read_text().splitlines() if line.strip()]
        obs = [(r["stamp"], BallObservation(stamp_s=r["stamp"], pos_table_m=np.array(r["pos"]),
                                            cov_m2=np.eye(3) * r.get("sigma", 0.01) ** 2, confidence=1.0, source="rec"))
               for r in rows]
        tracks = split_tracks(obs)
    elif a.twin:
        from roplay.rally.ball_calib import twin_tracks

        tracks = twin_tracks(a.twin, a.n, a.seed, a.noise)
    else:
        ap.error("--obs or --twin")
    prm, rep = calibrate_table(tracks)
    rep = {"table": rep, "defaults": {f: getattr(bp.BallParams(), f) for f in ("table_e0", "table_e_slope", "table_mu")}}
    if a.fields:
        prm, rep["whole_tracks"] = calibrate(tracks, a.fields, start=prm)
    rep["wall_s"] = round(time.time() - t0, 1)
    print(json.dumps(rep, indent=1))
    if a.save:
        prm.save(a.save)
        print("saved", a.save)


if __name__ == "__main__":
    main()
