"""Replay a recorded person-watch session (watch_rec.py on the Thor) through the person watch on the Mac.

    ROPLAY_TWIN_STALE_OK=1 python scripts/watch_replay.py RUN_DIR [--learn-s 5] [--no-mask] [--stride 1] [--json OUT]

Prints per source: frames, the share with a clump < 1.1 m from the shoulder, where those clumps are (table frame),
ms per frame; and the sensors stage's false_person_frac (points(now) checked every 10 ms of arrival time). With
--learn-s the first N s learn the empty-scene mask (roplay.rally.scene_mask) and the rest are replayed with it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402


def build_watch(meta: dict, keep=None):
    """The watch as play_rally_robot.person_watch builds it: shoulder from the rally gate at the recorded joints, all
    three sources; the paddle's boxes from the recorded joints (FK)."""
    import play_rally_robot as P

    from roplay.rally.head_depth import PersonWatch
    from roplay.rally.watch_replay import meta_table

    table = meta_table(meta)
    _, kin, gate = P.geometry(meta["joints"], table)
    kw = {} if keep is None else {"keep_s": keep}
    watch = PersonWatch(gate.shoulder_table, table, sources=("head_depth", "lidar_front", "lidar_rear"), **kw)

    def paddle(joints):
        try:
            p, R = kin.fk({n: joints[n] for n in kin.joints})
        except KeyError:
            return None, None
        return table.to_table(p), table.rot_to_table(R)

    return watch, paddle


def summarize(res, near_m: float = 1.1) -> dict:
    out = {"false_person_frac": round(res.false_person_frac(near_m), 4), "stale": res.stale_frac(),
           "frame_frac_near": {k: round(v, 4) for k, v in res.frame_frac_near(near_m).items()},
           "proc_ms_median_p90": {k: (round(a, 1), round(b, 1)) for k, (a, b) in res.proc_ms().items()},
           "near_clumps": {}}
    for src, pts in res.near_clumps(near_m).items():
        # where the near clumps sit: 10 cm cells, the most visited first
        cells, counts = np.unique(np.round(pts / 0.1).astype(int), axis=0, return_counts=True)
        top = np.argsort(-counts)[:6]
        out["near_clumps"][src] = [{"cell_m": (cells[i] * 0.1).round(2).tolist(), "n": int(counts[i])} for i in top]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--learn-s", type=float, default=0.0, help="learn the empty-scene mask from the first N s")
    ap.add_argument("--t-max", type=float, default=None)
    ap.add_argument("--table-from", default=None, help="another run's meta.json table (a recording without a fit)")
    ap.add_argument("--mask-from", default=None, help="learn the mask from the first --learn-s s of this run instead")
    ap.add_argument("--timeline", action="store_true", help="also print the nearest point every 0.5 s")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    from roplay.rally.watch_replay import load_recording, replay

    meta, frames = load_recording(a.run, stride=a.stride, t_max=a.t_max)
    if a.table_from:
        m2 = json.loads((Path(a.table_from) / "meta.json").read_text())
        meta = {**meta, **{k: m2[k] for k in ("table_R", "table_t", "corners")}}
    watch, paddle = build_watch(meta)
    report = {"run": a.run, "frames": len(frames)}
    if a.learn_s > 0:
        from roplay.rally.scene_mask import learn_from_frames

        if a.mask_from:
            learn = load_recording(a.mask_from, t_max=a.learn_s)[1]
        else:
            t0 = frames[0].arrival
            learn = [f for f in frames if f.arrival - t0 <= a.learn_s]
            frames = [f for f in frames if f.arrival - t0 > a.learn_s]
        mask, why = learn_from_frames(watch, learn, paddle)
        report["mask"] = why
        if mask is not None:
            watch.scene_mask = mask
    res = replay(watch, frames, paddle=paddle)
    report.update(summarize(res))
    if a.timeline:
        rows, t_next = [], -1e9
        for t, d, why in res.checks:
            if t >= t_next:
                win = [c for c in res.checks if t <= c[0] < t + 0.5]
                rows.append((round(t - res.checks[0][0], 1), round(min(c[1] for c in win), 2)))
                t_next = t + 0.5
        report["timeline_nearest_m"] = rows
    print(json.dumps(report, indent=1, default=str))
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
