"""The swing reader (trained on the procedural hitter only) on real strokes: OpenTTGames clips (eval only, CC BY-NC-SA
4.0; never trained on), lifted to 3-D from the side camera (scripts/pose/ttgames_clips.py), turned to "the hitter at
+x" and re-projected into the robot's head stereo at the twin's rally stand, with the same keypoint noise.

Labels: the landing point on the robot's half (the next bounce, image -> table plane) and the flight time (contact ->
that bounce). No spin / speed label. Compared with: the best constant (the real landings' own mean: a cheat no
reader can beat by guessing) and the synthetic training mean.

    PYTHONPATH=. python scripts/swing_read_real.py --clips out/ping_pong/simv2/ttg/clips --view stereo_up
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np


import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's roplay, not the venv's install

def main():
    from roplay.rally import ball_physics as bp
    from roplay.rally.human import load_clips
    from roplay.rally.swing_read import REG, KeypointNoise, SwingReader, default_view, features, landing, observe, pitched

    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="out/ping_pong/simv2/ttg/clips")
    ap.add_argument("--view", default="stereo_up", choices=["stereo", "stereo_up"])
    ap.add_argument("--t-last", type=float, default=0.0, help="the reader's last frame, s relative to contact")
    ap.add_argument("--reps", type=int, default=5, help="noise draws per clip")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    view = pitched(default_view("stereo"), {"stereo": 0.0, "stereo_up": 0.18}[a.view])
    reader = SwingReader.load(Path(f"models/swing_read/reader_{a.view}.pt"))
    prm = bp.BallParams()
    rng = np.random.default_rng(0)
    clips = []
    for f in sorted(glob.glob(str(Path(a.clips) / "*.json"))):
        if f.endswith(("_rows.json", "_cam.json", "report.json")):
            continue
        clips += load_clips(f[:-5])
    rows = []
    ri = {c: i for i, c in enumerate(REG)}
    for c in clips:
        land = c.outcome.get("land")
        if land is None or c.outcome.get("contact_err_px", 1e9) > 150:  # no landing / the hitter or contact time is off
            continue
        if not (land[0] < 0 and abs(land[0]) <= 1.45 and abs(land[1]) <= 0.85):
            continue
        for _ in range(a.reps):
            uv = observe(c, view, a.t_last, KeypointNoise(), rng)
            reg, p = reader.predict(features(uv, view.size))
            r = reg[0]
            pc, pv = r[[ri["cx"], ri["cy"], ri["cz"]]], r[[ri["vx"], ri["vy"], ri["vz"]]]
            fl = None
            ts, ps, vs, ws, b = bp.fly(pc, pv, np.zeros(3), 1.6, prm, dt=0.004, max_bounces=1)
            if b:
                fl = float(ts[b[0]])
            racket = c.racket(c.contact)[0]
            rows.append({"land": land, "pred_land": [float(r[ri["lx"]]), float(r[ri["ly"]])], "flight_s": c.outcome.get("flight_s"),
                         "pred_flight_s": fl, "racket": racket.tolist(), "pred_contact": pc.tolist(), "src": c.source,
                         "pred_speed": float(np.linalg.norm(pv))})
    L = np.array([r["land"] for r in rows])
    P = np.array([r["pred_land"] for r in rows])
    mean_real = L.mean(0)
    mean_syn = reader.ymu[[ri["lx"], ri["ly"]]]

    def err(Q):
        e = np.linalg.norm(Q - L, axis=1)
        return {"land_cm_med": float(np.median(e) * 100), "land_cm_p90": float(np.percentile(e, 90) * 100),
                "x_cm_med": float(np.median(np.abs(Q[:, 0] - L[:, 0])) * 100), "y_cm_med": float(np.median(np.abs(Q[:, 1] - L[:, 1])) * 100)}

    # left / right call: which half of the robot's side (y sign) -- the planner's first decision
    side_acc = float(np.mean(np.sign(P[:, 1]) == np.sign(L[:, 1])))
    side_base = float(max(np.mean(L[:, 1] > 0), np.mean(L[:, 1] <= 0)))
    corr_y = float(np.corrcoef(P[:, 1], L[:, 1])[0, 1])
    corr_x = float(np.corrcoef(P[:, 0], L[:, 0])[0, 1])
    fls = [(r["flight_s"], r["pred_flight_s"]) for r in rows if r["flight_s"] and r["pred_flight_s"]]
    rep = {"view": a.view, "t_last": a.t_last, "strokes": len(rows) // a.reps, "rows": len(rows), "reader": err(P),
           "best_constant (real mean, cheat)": err(np.repeat(mean_real[None], len(L), 0)),
           "synthetic mean": err(np.repeat(mean_syn[None], len(L), 0)),
           "y_corr": corr_y, "x_corr": corr_x, "left_right_acc": side_acc, "left_right_majority": side_base,
           "flight_s_err_med": float(np.median([abs(x - y) for x, y in fls])) if fls else None,
           "flight_s_label_med": float(np.median([x for x, _ in fls])) if fls else None,
           "pred_speed_med": float(np.median([r["pred_speed"] for r in rows])),
           "racket_x_med": float(np.median([r["racket"][0] for r in rows])),
           "pred_contact_x_med": float(np.median([r["pred_contact"][0] for r in rows]))}
    print(json.dumps(rep, indent=1))
    out = a.out or f"out/ping_pong/simv2/read_real_{a.view}_t{a.t_last:+.2f}.json"
    Path(out).write_text(json.dumps({"summary": rep, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
