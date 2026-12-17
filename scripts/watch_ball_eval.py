"""The ball rule (head_depth.ball_explains) on a watch recording without stereo: tracker observations are made from the
recording's own ball flights (each flight's near clumps fitted with a parabola, sampled at the stereo rate with the
tracker's noise and latency), then the recording is replayed with and without them.

    ROPLAY_TWIN_STALE_OK=1 python scripts/watch_ball_eval.py RUN --near-json NEAR.json [--before S] [--noise-m 0.015]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np  # noqa: E402

STEREO_HZ = 60.0  # the G2 stereo pairs (12-16 sensors stage: ~60 pairs/s)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--near-json", required=True, help="watch_near_report.py --json of RUN (numpy)")
    ap.add_argument("--before", type=float, default=None, help="score only checks before this many s (a person after)")
    ap.add_argument("--noise-m", type=float, default=0.015)
    ap.add_argument("--learn-s", type=float, default=5.0)
    a = ap.parse_args(argv)
    import watch_replay as WR

    from roplay.rally.scene_mask import learn_from_frames
    from roplay.rally.schemas import BallObservation
    from roplay.rally.watch_replay import load_recording, replay

    meta, frames = load_recording(a.run)
    t0 = frames[0].arrival
    learn = [f for f in frames if f.arrival - t0 <= a.learn_s]
    frames = [f for f in frames if f.arrival - t0 > a.learn_s]
    by_t = {round(f.arrival - t0, 2): f for f in frames if f.source == "head_depth"}
    rows = [r for r in json.load(open(a.near_json))["paths"]["numpy"]["near_clumps"]
            if r["src"] == "head_depth" and r["nearest_body"] != "" and (a.before is None or r["t"] < a.before)]
    w0, pad0 = WR.build_watch(meta)
    w0.scene_mask = learn_from_frames(w0, learn, pad0)[0]
    pts = []
    for r in rows:  # the clump's centre (the tracker sees the ball's centre, not the clump's point nearest the arm)
        fr = by_t.get(r["t"])
        if fr is None:
            continue
        p, R = pad0(fr.joints)
        cl = w0.find_source_np("head_depth", fr.data, fr.joints, p, R, fr.stamp)
        if cl:
            q = min(cl, key=lambda c: float(np.linalg.norm(c.pos_table_m - np.array(r["pos_table"]))))
            pts.append((fr.stamp, np.asarray(q.centre_table_m)))
    pts.sort(key=lambda x: x[0])
    flights, cur = [], []
    for s, p in pts:  # a gap > 0.15 s starts a new flight
        if cur and s - cur[-1][0] > 0.15:
            flights.append(cur)
            cur = []
        cur.append((s, p))
    if cur:
        flights.append(cur)
    rng = np.random.default_rng(0)
    seen = []
    for fl in flights:
        if len(fl) < 3:
            continue
        ts = np.array([s for s, _ in fl])
        P = np.array([p for _, p in fl])
        coef = [np.polyfit(ts - ts[0], P[:, k], 2) for k in range(3)]
        for t in np.arange(ts[0] - 0.1, ts[-1] + 0.05, 1.0 / STEREO_HZ):
            pos = np.array([np.polyval(c, t - ts[0]) for c in coef]) + rng.normal(0, a.noise_m, 3)
            seen.append((t, BallObservation(t, pos, np.eye(3) * a.noise_m ** 2, 1.0, "stereo")))
    seen.sort(key=lambda x: x[0])
    out = {"flights": len(flights), "observations": len(seen)}
    for label, src in (("without", None), ("with", seen)):
        watch, paddle = WR.build_watch(meta)
        mask, _ = learn_from_frames(watch, learn, paddle)
        watch.scene_mask = mask
        if src is not None:
            watch.ball_source = lambda now=None, S=src: S  # the whole history: _balls keeps the recent ones
        # points(now) reads the history up to `now` only: a replay feeds observations as they would have arrived
        if src is not None:
            hist = []
            watch.ball_source = lambda H=hist: H
            orig = watch.points

            def points(now, orig=orig, H=hist, S=src):
                H[:] = [x for x in S if x[0] <= now]
                return orig(now)
            watch.points = points
        res = replay(watch, frames, paddle=paddle)
        ch = res.checks if a.before is None else [c for c in res.checks if c[0] - t0 < a.before]
        out[label] = {"false_person_frac": round(float(np.mean([d < 1.1 for _, d, _ in ch])), 4),
                      "checks": len(ch), "min_nearest_m": round(min(d for _, d, _ in ch), 3),
                      "near_check_times_s": sorted({round(t - t0, 1) for t, d, _ in ch if d < 1.1})}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
