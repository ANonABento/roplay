"""The ball eye in the loop: R2 "block the drive" (roplay.rally.block) at the robot's own 0.3 rad/s, on
the published physics, with the eyes swapped -- the twin's noise model, the colour blobs on rendered
stereo, the learned net (+ stereo refine) on rendered stereo. Rendered = the twin scene drawn from both
factory stereo mounts at full resolution, JPEG, through the real StereoTracker (stereo_sim.RenderedStereo:
no motion blur, the plain twin room -- the closed-loop check, not the realism test; that is
ball_eye_eval.py).

    MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python scripts/ball_eye_rally.py --points 30 --seeds 0 1
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np


import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's roplay, not the venv's install

def run(args):
    eyes, seed, points, stand, weights = args
    from roplay.rally import ball_physics as bp
    from roplay.rally.block import BlockGame
    from roplay.rally.sim_launcher import ATTACK
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=seed, stand_name=stand, contact="published", shots=ATTACK)  # profile cap 0.3
    r = tw.rally
    r.predictor = "spin"
    prm = tw.scene.air or bp.BallParams()
    r.ball_prm = prm
    ren = None
    if eyes != "model":
        from roplay.rally.stereo_sim import RenderedStereo

        det = None
        if eyes.startswith("net"):
            from roplay.rally.ball_net import NetBallDetector

            det = NetBallDetector(weights)
        ren = RenderedStereo(tw, seed=seed + 1, detector=det, refine=eyes.endswith("refine"))
        tw.tracker = r.tracker = ren
    game = BlockGame(r, prm=prm, seed=seed)
    zones = [z for z in ("middle", "forehand", "backhand") if z in r.zones]
    out = []
    for k in range(points):
        res = game.play(zones[k * len(zones) // points])
        tr = tw.truths[-1] if tw.truths else None
        out.append({"outcome": res.outcome, "kind": tr.shot.kind if tr else None})
    from roplay.rally.metrics import ball_rows

    balls = ball_rows(tw.truths, float(r.zones["middle"][1]))
    found = None
    err = None
    if ren is not None:
        T = ren.truth
        vis = [(t, p, o) for t, p, o in T if -1.9 < p[0] < 1.5 and p[2] > -0.02]  # over / near the table
        found = float(np.mean([o is not None for _, _, o in vis])) if vis else None
        e = [float(np.linalg.norm(o.pos_table_m - p)) for _, p, o in vis if o is not None]
        err = (float(np.median(e) * 1e3), float(np.percentile(e, 90) * 1e3)) if e else None
        ms = ren.tracker.proc_ms
    return {"eyes": eyes, "seed": seed, "balls": balls, "points": out, "faults": tw.robot.health(), "found_over_table": found,
            "err_mm_med_p90": err, "track_ms_med": float(np.median(ms)) if ren is not None else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", type=int, default=30)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--eyes", nargs="+", default=["model", "colour", "net+refine"])
    ap.add_argument("--out", default="out/ball_eye/rally_block.json")
    ap.add_argument("--stand", default="twin_stand", help="venue stand (rally_eval --mode block's default)")
    ap.add_argument("--weights", default=None)
    a = ap.parse_args()
    jobs = [(e, s, a.points, a.stand, a.weights) for e in a.eyes for s in a.seeds]
    with mp.get_context("spawn").Pool(min(6, len(jobs))) as pool:
        res = pool.map(run, jobs)
    summ = {}
    for e in a.eyes:
        R = [r for r in res if r["eyes"] == e]
        balls = [b for r in R for b in r["balls"]]
        ret = [b.get("returned") for b in balls if b.get("returned") is not None]
        summ[e] = {"balls": len(balls), "returned": int(sum(ret)), "rate": float(np.mean(ret)) if ret else None,
                   "found_over_table": [r["found_over_table"] for r in R], "err_mm_med_p90": [r["err_mm_med_p90"] for r in R],
                   "track_ms_med": [r["track_ms_med"] for r in R], "faults": [r["faults"] for r in R]}
        print(e, json.dumps(summ[e]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"summary": summ, "runs": res}, indent=1, default=str))


if __name__ == "__main__":
    main()
