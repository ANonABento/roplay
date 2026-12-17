"""The person watch with the ball rule on a sensors-stage recording made with --record-watch: the stereo pairs
(<run>/stereo) through the ball tracker, offline, and the watch's inputs (<run>/watchrec) through the watch, the
tracker's history fed to it as it would have arrived (head_depth.ball_explains). Prints false_person_frac without and
with the rule, per watch path.

    ROPLAY_TWIN_STALE_OK=1 python scripts/watch_ball_replay.py RUN [--calib stereo_calib.json] [--learn-s 5]
        [--mask-from WATCHREC_RUN] [--paths numpy,gpu]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

NEAR_M = 1.1


def tracker_history(run: Path, calib):
    import ball_replay_eval as E

    from roplay.rally.stereo_robot import recorded_pairs

    tr, _ = E.make_tracker(run, calib, False)
    for s, lb, rb in recorded_pairs(str(run / "stereo")):
        tr.submit(s, lb, rb)
    return list(tr.seen)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--calib", default=None)
    ap.add_argument("--learn-s", type=float, default=5.0)
    ap.add_argument("--mask-from", default=None)
    ap.add_argument("--paths", default="numpy")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    import watch_replay as WR

    from roplay.rally.scene_mask import learn_from_frames
    from roplay.rally.watch_replay import load_recording, replay

    run = Path(a.run)
    calib = json.loads(Path(a.calib).read_text()) if a.calib else None
    seen = tracker_history(run, calib)
    meta, frames = load_recording(str(run / "watchrec"))
    t0 = frames[0].arrival
    if a.mask_from:
        learn = load_recording(a.mask_from, t_max=a.learn_s)[1]
    else:
        learn = [f for f in frames if f.arrival - t0 <= a.learn_s]
        frames = [f for f in frames if f.arrival - t0 > a.learn_s]
    obs = [s for s, o in seen if o is not None]
    out = {"run": run.name, "pairs": len(seen), "ball_sightings": len(obs),
           "stamps": {"stereo": [round(min(obs), 2), round(max(obs), 2)] if obs else None,
                      "watch": [round(frames[0].stamp, 2), round(frames[-1].stamp, 2)]}, "paths": {}}
    for path in a.paths.split(","):
        os.environ["ROPLAY_WATCH_GPU"] = "0" if path == "numpy" else os.environ.get("BALL_GPU_MODE", "1")
        res = {}
        for label, use in (("without", False), ("with", True)):
            watch, paddle = WR.build_watch(meta)
            watch.scene_mask = learn_from_frames(watch, learn, paddle)[0]
            if use:
                hist: list = []
                watch.ball_source = lambda H=hist: H
                orig = watch.points

                def points(now, orig=orig, H=hist):
                    H[:] = [x for x in seen if x[0] <= now]  # what the tracker had published by then
                    return orig(now)

                watch.points = points
            r = replay(watch, frames, paddle=paddle)
            res[label] = {"false_person_frac": round(r.false_person_frac(NEAR_M), 4),
                          "min_nearest_m": round(min((d for _, d, _ in r.checks), default=9.9), 3),
                          "near_check_times_s": sorted({round(t - t0, 1) for t, d, _ in r.checks if d < NEAR_M})[:60]}
        out["paths"][path] = res
    print(json.dumps(out, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
