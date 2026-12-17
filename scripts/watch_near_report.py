"""What the person watch calls near on a watch recording, and what it is: every clump < --near m from the shoulder, per
frame and source, with its size (points, extent), where it is (table frame, distance to the shoulder before the age
pull), its nearest robot body and how far from it (the self filter's model at the frame's joints), and how fast its
cell moves frame to frame (a ball flies, a robot sliver or a person doesn't). Both paths (numpy, GPU) if asked.

    ROPLAY_TWIN_STALE_OK=1 python scripts/watch_near_report.py RUN [--mask-from EMPTY_RUN] [--learn-s 5] [--near 1.1]
        [--paths numpy,gpu] [--t-max S] [--json OUT]

The mask is learned from the first --learn-s s of RUN (or of --mask-from), as the stages learn it at their start.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402


def clump_stats(watch, p, min_points, min_extent):
    """PersonWatch.clumps with each clump's size: [(nearest point, n points, extent m)]."""
    from roplay.rally.head_depth import VOXEL, voxel_components

    if len(p) < min_points:
        return []
    lab, k = voxel_components(p, VOXEL)
    out = []
    for c in range(1, k + 1):
        q = p[lab == c]
        if len(q) < min_points:
            continue
        ext = float(np.linalg.norm(np.ptp(q, axis=0)))
        if ext < min_extent:
            continue
        i = int(np.argmin(np.linalg.norm(q - watch.shoulder, axis=1)))
        out.append((q[i], len(q), ext, q))
    return out


def nearest_body(pt_table, watch, joints):
    from roplay.rally.head_depth import _robot

    R = _robot()
    fl = (watch.table.to_base(pt_table) + [0, 0, R.base_z])[None]
    best = (np.inf, "")
    for b in R.self_filter.bodies:
        d = float(R.self_filter.distance(fl, joints, "^" + b.name + "$")[0])
        if d < best[0]:
            best = (d, b.name)
    return best


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--mask-from", default=None)
    ap.add_argument("--learn-s", type=float, default=5.0)
    ap.add_argument("--near", type=float, default=1.1)
    ap.add_argument("--paths", default="numpy")
    ap.add_argument("--t-max", type=float, default=None)
    ap.add_argument("--table-from", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    import watch_replay as WR

    from roplay.rally import head_depth as hd
    from roplay.rally.scene_mask import learn_from_frames
    from roplay.rally.watch_replay import load_recording, replay

    meta, frames = load_recording(a.run, t_max=a.t_max)
    if a.table_from or meta.get("table_R") is None:
        m2 = json.loads((Path(a.table_from or a.mask_from) / "meta.json").read_text())
        meta = {**meta, **{k: m2[k] for k in ("table_R", "table_t", "corners")}}
    t0 = frames[0].arrival
    if a.mask_from:
        learn = load_recording(a.mask_from, t_max=a.learn_s)[1]
    else:
        learn = [f for f in frames if f.arrival - t0 <= a.learn_s]
        frames = [f for f in frames if f.arrival - t0 > a.learn_s]
    report = {"run": a.run, "frames": len(frames), "paths": {}}
    for path in a.paths.split(","):
        os.environ["ROPLAY_WATCH_GPU"] = "0" if path == "numpy" else os.environ.get("NEAR_GPU_MODE", "1")
        watch, paddle = WR.build_watch(meta)
        mask, why = learn_from_frames(watch, learn, paddle)
        watch.scene_mask = mask
        res = replay(watch, frames, paddle=paddle)
        near_checks = [c for c in res.checks if c[1] < a.near]
        whys = collections.Counter(c[2] or "clump" for c in near_checks)
        rows = []
        if path == "numpy":  # what the near clumps are (numpy's own residual; the GPU's is the same per frame)
            prev = {}
            for fr in frames:
                p, R = paddle(fr.joints)
                lidar = fr.source != "head_depth"
                pt, _ = watch.residual_np(fr.source, watch.frame_points(fr.source, fr.data, fr.joints), fr.joints, p, R)
                cs = clump_stats(watch, pt, 8 if lidar else hd.CLUMP_MIN, hd.LIDAR_CLUMP_MIN_M if lidar else hd.CLUMP_MIN_M)
                for q, n, ext, pts in cs:
                    d = float(np.linalg.norm(q - watch.shoulder))
                    if d >= a.near:
                        continue
                    cen = pts.mean(0)
                    last = prev.get(fr.source)
                    speed = (float(np.linalg.norm(cen - last[1]) / max(1e-3, fr.stamp - last[0]))
                             if last is not None else None)
                    prev[fr.source] = (fr.stamp, cen)
                    bd, bn = nearest_body(q, watch, fr.joints) if len(rows) < 300 else (float('nan'), '?')
                    rows.append({"t": round(fr.arrival - t0, 2), "src": fr.source, "d_shoulder_m": round(d, 3),
                                 "pos_table": np.round(q, 3).tolist(), "points": n, "extent_m": round(ext, 3),
                                 "centre_speed_m_s": None if speed is None else round(speed, 2),
                                 "nearest_body": bn, "body_dist_m": round(bd, 3)})
        report["paths"][path] = {
            "mask": why, "false_person_frac": round(res.false_person_frac(a.near), 4),
            "near_checks_why": dict(whys), "min_nearest_m": round(min((c[1] for c in res.checks), default=9.9), 3),
            "frame_frac_near": {k: round(v, 4) for k, v in res.frame_frac_near(a.near).items()},
            "near_clumps": rows}
        by = collections.Counter((r["src"], r["nearest_body"] if r["body_dist_m"] < 0.1 else "not robot")
                                 for r in rows)
        print(json.dumps({path: {k: v for k, v in report["paths"][path].items() if k != "near_clumps"},
                          "near_clumps_by_source_and_body": {f"{s}|{b}": c for (s, b), c in by.items()},
                          "first_near_clumps": rows[:12]}, default=str, indent=1), flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
