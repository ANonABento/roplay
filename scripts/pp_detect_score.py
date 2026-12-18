"""Scorecard: the robot's live ball detector (roplay.rally.stereo.StereoTracker, the code the robot runs; its GPU path
finds the same pixels) on the real head-stereo recordings, against the offline truth (scripts/pp_truth_label.py).

Per frame (the left camera's view):
  recall     truth `visible` frames (confidence >= --min-conf) with a live sighting on the ball (left blob within
             MATCH_PX + the ball's radius of the truth pixel, or the 3D point within MATCH_M)
  precision  live sightings on a truth ball (visible or occluded flight frame) / all live sightings; the rest split
             into "on a ball not in play" (a whole-frame SAM ball off every flight: a ball at rest / in a hand) and false
  3D error   |live - truth| at the pair's stamp, split along the head's ray (depth) and across it
Per flight (truth segments chained, toward the robot): found share from the truth's first visible frame until the
ball reaches the paddle zone (x <= PADDLE_X) or the flight ends; frames to the first live sighting; longest gap.
Latency: the tracker's time per pair on this machine; the recording's camera stamp -> read; the live observation's
stamp vs the pair's.
Breakdowns: distance from the head, ball speed, background behind the ball (the table top / a person / the room).

    PYTHONPATH=. .venv/bin/python scripts/pp_detect_score.py data/robot/pp_1215/*_sensors --out docs/research/pp_detect_truth.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

MATCH_PX = 10.0
SAM_OK = 0.4  # a SAM ball (scripts/pp_truth_sam.py) this sure within SAM_PX (+ its radius) of a live pixel: a real ball
SAM_PX = 12.0
SAM_SAMPLE = 0.6  # whole-frame SAM samples: balls at least this sure (the all-balls recall)
MATCH_M = 0.15
PADDLE_X = -1.0  # table frame: the ball has reached the robot's paddle zone
DIST_BINS = [(0, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 9)]
SPEED_BINS = [(0, 2), (2, 5), (5, 40)]


def live_run(run: Path) -> dict:
    """The live tracker over every pair: (stamp, left uv, table pos) or None, and its ms per pair."""
    import ball_replay_eval as E
    import pp_truth_label as T
    from roplay.rally.stereo_robot import recorded_pairs

    calib = json.loads(T.CALIB.read_text())
    tr, _ = E.make_tracker(run, calib, False, False)
    out, ms = [], []
    for s, lb, rb in recorded_pairs(str(run / "stereo")):
        t0 = time.perf_counter()
        o = tr.submit(s, lb, rb)
        ms.append((time.perf_counter() - t0) * 1e3)
        out.append(None if o is None else {"stamp": float(o.stamp_s), "uv": list(tr.last_uv),
                                           "P": np.asarray(o.pos_table_m, float).tolist()})
    return {"run": run.name, "live": out, "ms": ms}


def _bin(x, bins):
    for lo, hi in bins:
        if lo <= x < hi:
            return f"{lo:g}-{hi:g}"
    return "?"


def background(cams, P, head, persons) -> str:
    """What is behind the ball in the left image: the table top (the ray past the ball meets it), a person (inside a
    person box from the pose stage), else the room."""
    o, d = cams.T_cam[0][:3, 3], np.asarray(P) - cams.T_cam[0][:3, 3]
    if d[2] < 0:
        s = -o[2] / d[2]
        if s > 1.0:
            q = o + s * d
            if abs(q[0]) <= 1.37 and abs(q[1]) <= 0.7625:
                return "table"
    if persons:
        u, v = cams.project(0, np.asarray(P))[0]
        for x0, y0, x1, y1 in persons:
            if x0 <= u <= x1 and y0 <= v <= y1:
                return "person"
    return "room"


def score_run(run: Path, live: dict, min_conf: float) -> dict:
    import pp_truth_label as T

    truth = json.loads((T.OUT / run.name / "truth.json").read_text())
    pose_f = T.OUT / run.name / "pose.json"
    persons = {}
    if pose_f.exists():
        for fr in json.loads(pose_f.read_text()).get("frames", []):
            persons[fr["i"]] = [p["box"] for p in fr.get("people", [])]
    rig, Th = T.geometry(run)
    cams = T.Cams(rig, Th)
    head = Th[:3, 3]
    sp = T.OUT / run.name / "sam.json"
    sam = json.loads(sp.read_text()) if sp.exists() else {}
    unexpl = {}
    for u in truth.get("unexplained_sam", []):
        unexpl.setdefault(u["i"], []).append(u["uv"])
    rows = []
    for fr, lv in zip(truth["frames"], live["live"]):
        st = fr["state"]
        row = {"i": fr["i"], "state": st, "conf": fr["conf"], "live": lv is not None}
        if st in ("visible", "occluded") and fr.get("P"):
            P = np.array(fr["P"])
            row.update(dist=float(np.linalg.norm(P - head)), speed=fr.get("speed"), seg=fr.get("seg"),
                       bg=background(cams, P, head, persons.get(fr["i"])), x=float(P[0]))
            if lv is not None:
                e_px = float(np.hypot(lv["uv"][0] - fr["uvl"][0], lv["uv"][1] - fr["uvl"][1]))
                d = np.array(lv["P"]) - P
                ray = (P - cams.T_cam[0][:3, 3]) / np.linalg.norm(P - cams.T_cam[0][:3, 3])
                row.update(e_px=e_px, e3=float(np.linalg.norm(d)), e_depth=float(d @ ray),
                           e_lat=float(np.linalg.norm(d - (d @ ray) * ray)),
                           match=bool(e_px <= MATCH_PX + 8 or np.linalg.norm(d) <= MATCH_M))
        if lv is not None and not row.get("match"):
            # SAM on a crop at the live pixel: a ball there (the truth's flights missed it, or it is not in play)?
            sc = [d[0] for d in sam.get("crops", {}).get(f"live_{fr['i']}_l", [])
                  if np.hypot(d[1] - lv["uv"][0], d[2] - lv["uv"][1]) <= SAM_PX + d[3]]
            row["sam_live"] = max(sc) if sc else 0.0
            if sam.get("crops") and f"live_{fr['i']}_l" in sam["crops"]:
                row["fp_kind"] = "real ball (SAM), off the truth flights" if row["sam_live"] >= SAM_OK else "false"
            else:
                near = any(np.hypot(lv["uv"][0] - u, lv["uv"][1] - v) < 30 for u, v in unexpl.get(fr["i"], []))
                row["fp_kind"] = "ball not in play" if near else "false (not SAM-checked)"
        jid = f"{fr['i']}_l"
        if jid in sam.get("frames", {}):  # the whole-frame SAM sample: every ball SAM sees, in play or not
            balls = [d for d in sam["frames"][jid] if d[0] >= SAM_SAMPLE]
            row["sam_sample"] = [[d[1], d[2], bool(lv is not None and np.hypot(d[1] - lv["uv"][0], d[2] - lv["uv"][1]) < 30)]
                                 for d in balls]
        rows.append(row)
    # flights: chains of plausible segments that come toward the robot
    segs = {s["k"]: s for s in truth["segments"] if s["plausible"]}
    flights = []
    by_seg: Dict[int, List[dict]] = {}
    for r in rows:
        if r.get("seg") is not None:
            by_seg.setdefault(r["seg"], []).append(r)
    order = sorted(by_seg, key=lambda k: segs[k]["i0"] if k in segs else 0)
    chain: List[int] = []
    for k in order + [None]:
        if k is not None and chain and segs[k]["i0"] - segs[chain[-1]]["i1"] <= 3:
            chain.append(k)
            continue
        if chain:
            fr_ = sorted([r for c in chain for r in by_seg[c]], key=lambda r: r["i"])
            vis = [r for r in fr_ if r["state"] == "visible" and (r["conf"] or 0) >= min_conf]
            toward = len(fr_) >= 6 and fr_[0]["x"] - min(r["x"] for r in fr_) > 0.8
            if vis and toward:
                zone = [r for r in fr_ if r["i"] >= vis[0]["i"] and (r["x"] >= PADDLE_X or r is fr_[0])]
                found = [r.get("match", False) for r in zone if r["state"] == "visible"]
                hits = [r["i"] for r in zone if r.get("match")]
                gaps, cur = [], 0
                for r in zone:
                    if r.get("match"):
                        cur = 0
                    else:
                        cur += 1
                        gaps.append(cur)
                flights.append({"i0": zone[0]["i"], "i1": zone[-1]["i"], "frames": len(zone),
                                "visible": len(found), "found": round(float(np.mean(found)), 3) if found else 0.0,
                                "first_live_after": (hits[0] - zone[0]["i"]) if hits else None,
                                "longest_gap": max(gaps) if gaps else 0, "reached_paddle_zone":
                                min(r["x"] for r in fr_) <= PADDLE_X, "tracked": len(hits) >= 5})
        chain = [k] if k is not None else []
    return {"run": run.name, "rows": rows, "flights": flights, "ms": live["ms"],
            "read_minus_stamp_ms": None}


def summarise(results: List[dict], min_conf: float) -> dict:
    rows = [r for res in results for r in res["rows"]]
    vis = [r for r in rows if r["state"] == "visible" and (r["conf"] or 0) >= min_conf]
    live = [r for r in rows if r["live"]]
    tp_live = [r for r in live if r.get("match") or (r["state"] in ("visible", "occluded") and r.get("match"))]
    on_truth = [r for r in live if r["state"] in ("visible", "occluded") and r.get("match")]
    off_play = [r for r in live if r.get("fp_kind") in ("ball not in play", "real ball (SAM), off the truth flights")]
    false = [r for r in live if not r.get("match") and r not in off_play]
    checked = [r for r in live if r.get("match") or r.get("fp_kind") in ("real ball (SAM), off the truth flights", "false")]
    samp = [b for r in rows for b in r.get("sam_sample", [])]

    def rec(sub):
        return {"n": len(sub), "recall": round(float(np.mean([bool(r.get("match")) for r in sub])), 3) if sub else None}

    def err(sub):
        e = [r["e3"] for r in sub if r.get("match")]
        if not e:
            return None
        return {"n": len(e), "p50_cm": round(100 * float(np.median(e)), 1), "p90_cm": round(100 * float(np.percentile(e, 90)), 1),
                "depth_p50_cm": round(100 * float(np.median([abs(r["e_depth"]) for r in sub if r.get("match")])), 1),
                "depth_signed_p50_cm": round(100 * float(np.median([r["e_depth"] for r in sub if r.get("match")])), 1),
                "lateral_p50_cm": round(100 * float(np.median([r["e_lat"] for r in sub if r.get("match")])), 1),
                "px_p50": round(float(np.median([r["e_px"] for r in sub if r.get("match")])), 1)}

    out = {"truth_visible_frames": len(vis), "live_sightings": len(live),
           "recall": rec(vis)["recall"],
           "precision": round(len(on_truth) / len(live), 3) if live else None,
           "precision_counting_balls_not_in_play": round((len(on_truth) + len(off_play)) / len(live), 3) if live else None,
           "live_on_ball_not_in_play": len(off_play), "live_false": len(false),
           "precision_sam_verified": round(sum(r.get("match") or r.get("fp_kind", "").startswith("real ball") for r in checked)
                                           / len(checked), 3) if checked else None,
           "sam_checked_sightings": len(checked),
           "recall_all_balls_sam_samples": {"balls": len(samp), "recall": round(float(np.mean([b[2] for b in samp])), 3)
                                            if samp else None},
           "err_3d": err(vis),
           "by_distance": {b: {**rec([r for r in vis if _bin(r["dist"], DIST_BINS) == b]),
                               "err": err([r for r in vis if _bin(r["dist"], DIST_BINS) == b])} for lo, hi in DIST_BINS
                           for b in [f"{lo:g}-{hi:g}"]},
           "by_speed": {b: {**rec([r for r in vis if r.get("speed") is not None and _bin(r["speed"], SPEED_BINS) == b]),
                            "err": err([r for r in vis if r.get("speed") is not None and _bin(r["speed"], SPEED_BINS) == b])}
                        for lo, hi in SPEED_BINS for b in [f"{lo:g}-{hi:g}"]},
           "by_background": {b: {**rec([r for r in vis if r.get("bg") == b]), "err": err([r for r in vis if r.get("bg") == b])}
                             for b in ("table", "person", "room")},
           "occluded_frames": sum(r["state"] == "occluded" for r in rows),
           "live_on_occluded": sum(r["state"] == "occluded" and r["live"] for r in rows)}
    fl = [f for res in results for f in res["flights"]]
    out["flights"] = {"n": len(fl), "tracked": sum(f["tracked"] for f in fl),
                      "found_p50": round(float(np.median([f["found"] for f in fl])), 3) if fl else None,
                      "found_mean": round(float(np.mean([f["found"] for f in fl])), 3) if fl else None,
                      "first_live_after_p50": float(np.median([f["first_live_after"] for f in fl if f["first_live_after"] is not None]))
                      if any(f["first_live_after"] is not None for f in fl) else None,
                      "longest_gap_p50": float(np.median([f["longest_gap"] for f in fl])) if fl else None,
                      "list": [{**f, "run": res["run"]} for res in results for f in res["flights"]]}
    ms = np.concatenate([res["ms"] for res in results])
    out["latency"] = {"tracker_ms_mac_p50": round(float(np.median(ms)), 1), "tracker_ms_mac_p90": round(float(np.percentile(ms, 90)), 1)}
    out["min_conf"] = min_conf
    return out


def sim_run(run: str, real_noise: bool = True, seed: int = 0) -> dict:
    """The same scorecard rows on a twin recording (play_rally_robot.py --twin ... <run>/stereo/, its index carries the
    true ball per pair): the twin's rig (stereo_sim.sim_rig), the live tracker on the rendered pairs, and -- as the
    twin's rally sees it with ROPLAY_TWIN_REAL_NOISE=1 -- the real-noise model added to each sighting. Truth: in play
    (z > -0.1, inside the left image)."""
    import pp_truth_label as T
    from roplay.rally.geometry import TableFrame
    from roplay.rally.robot_rig import head_pose_table
    from roplay.rally.stereo import StereoTracker
    from roplay.rally import stereo_sim as SS
    from roplay.rally.stereo_robot import recorded_pairs

    run = Path(run)
    tb = json.loads((run / "table.json").read_text())
    joints = json.loads((run / "joints.json").read_text())
    Th = head_pose_table(joints, TableFrame(np.array(tb["R"]), np.array(tb["t"])))
    rig = SS.sim_rig()
    tr = StereoTracker(rig, Th, transport_s=0.0, sync_s=0.0)
    cams = T.Cams(rig, Th)
    rng = np.random.default_rng(seed)
    idx = [json.loads(x) for x in (run / "stereo" / "index.jsonl").read_text().splitlines()]
    rows, ms, prev = [], [], None
    T_cam = tr.T_cam_table
    for (s, lb, rb), rec in zip(recorded_pairs(str(run / "stereo")), idx):
        t0 = time.perf_counter()
        o = tr.submit(s, lb, rb)
        ms.append((time.perf_counter() - t0) * 1e3)
        P = np.array(rec["truth"])
        uv = cams.project(0, P)[0]
        inside = bool(P[2] > -0.1 and np.isfinite(uv).all() and 0 <= uv[0] < 1920 and 0 <= uv[1] < 1536)
        speed = None if prev is None else float(np.linalg.norm(P - prev[1]) / max(s - prev[0], 1e-3))
        prev = (s, P)
        row = {"i": rec["n"], "state": "visible" if inside else "none", "conf": 1.0, "live": o is not None}
        if o is not None:
            q = np.asarray(o.pos_table_m, float)
            if real_noise:  # RenderedStereo._noisy, the same draw
                p = T_cam[:3, :3].T @ (q - T_cam[:3, 3])
                r = float(np.linalg.norm(p))
                e = p / r
                n = rng.normal(size=3)
                lat = n - (n @ e) * e
                d = lat * r / SS.REAL_NOISE_F_PX * SS.REAL_NOISE_LAT_PX + e * rng.normal() * p[2] * r / (
                    SS.REAL_NOISE_F_PX * SS.REAL_NOISE_B_M) * SS.REAL_NOISE_D_PX
                q = q + T_cam[:3, :3] @ d
        if inside:
            row.update(dist=float(np.linalg.norm(P - Th[:3, 3])), speed=speed, seg=None, bg="sim", x=float(P[0]))
            if o is not None:
                d = q - P
                ray = (P - cams.T_cam[0][:3, 3]) / np.linalg.norm(P - cams.T_cam[0][:3, 3])
                e_px = float(np.hypot(*(tr.last_uv - uv)))
                row.update(e_px=e_px, e3=float(np.linalg.norm(d)), e_depth=float(d @ ray),
                           e_lat=float(np.linalg.norm(d - (d @ ray) * ray)),
                           match=bool(e_px <= MATCH_PX + 8 or np.linalg.norm(d) <= MATCH_M))
        elif o is not None:
            row["fp_kind"] = "false"
        rows.append(row)
    return {"run": run.name, "rows": rows, "flights": [], "ms": ms}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=str(ROOT / "docs" / "research" / "pp_detect_truth.json"))
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--sim", action="store_true", help="the runs are twin recordings (their own truth): sim_run")
    ap.add_argument("--no-noise", action="store_true", help="--sim: without the real-noise model")
    a = ap.parse_args(argv)
    import pp_truth_label as T

    if a.sim:
        from functools import partial

        with Pool(min(a.workers, 3)) as pool:
            results = list(pool.imap_unordered(partial(sim_run, real_noise=not a.no_noise), a.runs))
        s = summarise(results, 0.0)
        s["runs"] = [r["run"] for r in results]
        s["real_noise"] = not a.no_noise
        Path(a.out).write_text(json.dumps(s, indent=1, default=float))
        print(json.dumps({k: v for k, v in s.items() if k not in ("flights",)}, indent=1, default=float))
        return 0
    runs = [r for r in T.runs_of(a.runs) if (T.OUT / r.name / "truth.json").exists()]
    cache = T.OUT / "live_cache"
    cache.mkdir(parents=True, exist_ok=True)
    todo = [r for r in runs if not (cache / f"{r.name}.json").exists()]
    if todo:
        with Pool(min(a.workers, 3)) as pool:
            for lv in pool.imap_unordered(live_run, todo):
                (cache / f"{lv['run']}.json").write_text(json.dumps(lv))
                print(f"live {lv['run']}: {sum(x is not None for x in lv['live'])} sightings", flush=True)
    results = [score_run(r, json.loads((cache / f"{r.name}.json").read_text()), a.min_conf) for r in runs]
    s = summarise(results, a.min_conf)
    s["runs"] = [r.name for r in runs]
    Path(a.out).write_text(json.dumps(s, indent=1, default=float))
    print(json.dumps({k: v for k, v in s.items() if k not in ("flights",)}, indent=1, default=float))
    print("flights", {k: v for k, v in s["flights"].items() if k != "list"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
