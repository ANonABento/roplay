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
SAM_OK = 0.2  # (12-18 review: balls in a hand / mid-toss score 0.2-0.35) a SAM ball (scripts/pp_truth_sam.py) this sure within SAM_PX (+ its radius) of a live pixel: a real ball
SAM_PX = 12.0
SAM_SAMPLE = 0.6  # whole-frame SAM samples: balls at least this sure (the all-balls recall)
MATCH_M = 0.15
PADDLE_X = -1.0  # table frame: the ball has reached the robot's paddle zone
DIST_BINS = [(0, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 9)]
SPEED_BINS = [(0, 2), (2, 5), (5, 40)]


HOLDOUT = ("20261216_150301_sensors", "20261216_153004_sensors", "20261216_153525_sensors")  # (12-18 pp-detect2)
# whole runs held out of every training / tuning step (the learned verifier is trained on the other three); the
# before -> after table in docs/research/pp_detect_truth.md is on these
VARIANTS = {  # name -> the live tracker's opt-in options (roplay.rally.stereo.detect2_options) + replay extras
    "base": {},
}


def variant_spec(name: str) -> dict:
    """A named variant, or 'd2:<ROPLAY_BALL_DETECT2 string>[;prewarm=N]' (e.g. d2:1;prewarm=30)."""
    if name in VARIANTS:
        return dict(VARIANTS[name])
    if name.startswith("d2:"):
        body, *extra = name[3:].split(";")
        spec = {"detect2": body}
        for e in extra:
            k, _, v = e.partition("=")
            spec[k] = int(v)
        return spec
    raise SystemExit(f"unknown variant {name!r}")


def live_run(run: Path, variant: str = "base") -> dict:
    """The live tracker over every pair: (stamp, left uv, table pos) or None, and its ms per pair. variant: the
    tracker's opt-in options (VARIANTS / variant_spec); prewarm=N: its StaticMap pre-loaded from the run's first N
    left frames (stereo.StereoTracker.prewarm_static: the stand-in for setup's empty-scene capture)."""
    import ball_replay_eval as E
    import pp_truth_label as T
    from roplay.rally.stereo_robot import recorded_pairs

    calib = json.loads(T.CALIB.read_text())
    spec = variant_spec(variant)
    if not spec:
        tr, _ = E.make_tracker(run, calib, False, False)
    else:
        from roplay.rally.stereo import StereoRig, StereoTracker

        _, Th = E.make_tracker(run, calib, False, False)
        tr = StereoTracker(StereoRig.from_calib(calib), Th, transport_s=0.0, gpu=False,
                           detect2=spec.get("detect2", {}))
        if spec.get("prewarm"):
            lefts = []
            for s, lb, rb in recorded_pairs(str(run / "stereo")):
                lefts.append(lb)
                if len(lefts) >= spec["prewarm"]:
                    break
            tr.prewarm_static(lefts)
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
    cover = sam_cover(T.OUT / run.name, sam)
    uncovered = []
    rows = []
    for fr, lv in zip(truth["frames"], live["live"]):
        st = fr["state"]
        row = {"i": fr["i"], "state": st, "conf": fr["conf"], "live": lv is not None}
        if st in ("visible", "occluded") and fr.get("P"):
            P = np.array(fr["P"])
            row.update(z=float(P[2]), y=float(P[1]), live_z=None if lv is None else float(lv["P"][2]),
                       dist=float(np.linalg.norm(P - head)), speed=fr.get("speed"), seg=fr.get("seg"),
                       bg=background(cams, P, head, persons.get(fr["i"])), x=float(P[0]))
            if lv is not None:
                # the truth pixel: SAM's ball centre where SAM is sure (a fast, blurred ball's fit can trail it by a
                # radius: review sheet 12-18), else the fit's projection
                ev = (fr.get("ev") or {}).get("l") or {}
                tuv = ev["sam_uv"] if ev.get("sam_uv") and ev.get("sam") and ev["sam"][0] >= 0.5 else fr["uvl"]
                e_px = float(np.hypot(lv["uv"][0] - tuv[0], lv["uv"][1] - tuv[1]))
                d = np.array(lv["P"]) - P
                ray = (P - cams.T_cam[0][:3, 3]) / np.linalg.norm(P - cams.T_cam[0][:3, 3])
                row.update(e_px=e_px, e3=float(np.linalg.norm(d)), e_depth=float(d @ ray),
                           e_lat=float(np.linalg.norm(d - (d @ ray) * ray)),
                           match=bool(e_px <= MATCH_PX + 8 or np.linalg.norm(d) <= MATCH_M))
        if lv is not None and not row.get("match"):
            # SAM on a crop at the live pixel: a ball there (the truth's flights missed it, or it is not in play)?
            # (12-18 pp-detect2: any SAM crop of this frame that covers the pixel counts -- a tracker variant's new
            # sightings are checked by `--samjobs` crops, older ones by the crops already run)
            win = [w for w in cover.get(fr["i"], []) if w[0] + COVER_PX <= lv["uv"][0] < w[0] + SAM_CROP - COVER_PX
                   and w[1] + COVER_PX <= lv["uv"][1] < w[1] + SAM_CROP - COVER_PX]
            sc = [d[0] for w in win for d in w[2] if np.hypot(d[1] - lv["uv"][0], d[2] - lv["uv"][1]) <= SAM_PX + d[3]]
            row["sam_live"] = max(sc) if sc else 0.0
            if not win:
                uncovered.append((fr["i"], lv["uv"]))
            if win:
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
            zone = [r for r in fr_ if vis and r["i"] >= vis[0]["i"] and r["x"] >= PADDLE_X]
            if vis and toward and zone:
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
            "read_minus_stamp_ms": None, "uncovered": uncovered}


SAM_CROP = 336  # scripts/pp_truth_sam.py CROP
COVER_PX = 24  # a live pixel this far inside a SAM crop's window is checked by it


def sam_cover(d: Path, sam: dict) -> Dict[int, list]:
    """frame -> [(x0, y0, dets)] for every left-view SAM crop run there (window from its job's centre)."""
    jp = d / "sam_jobs.json"
    if not jp.exists():
        return {}
    out: Dict[int, list] = {}
    for j in json.loads(jp.read_text())["crops"]:
        if j["side"] != "l" or j["id"] not in sam.get("crops", {}):
            continue
        x0 = min(max(int(round(j["u"] - SAM_CROP / 2)), 0), 1920 - SAM_CROP)
        y0 = min(max(int(round(j["v"] - SAM_CROP / 2)), 0), 1536 - SAM_CROP)
        i = int(j["id"].split("_")[1]) if j["id"].startswith("live") else int(j["id"].split("_")[0])
        out.setdefault(i, []).append((x0, y0, sam["crops"][j["id"]]))
    return out


def add_samjobs(run: Path, uncovered) -> int:
    """SAM crop jobs (scripts/pp_truth_sam.py) for live sightings no crop covers yet: appended to sam_jobs.json."""
    import pp_truth_label as T

    jp = T.OUT / run.name / "sam_jobs.json"
    jobs = json.loads(jp.read_text())
    idx = T.index(run)
    have = {j["id"] for j in jobs["crops"]}
    new = 0
    for i, uv in uncovered:
        jid = f"live_{i}_l_{int(round(uv[0] / 4))}_{int(round(uv[1] / 4))}"
        if jid not in have:
            jobs["crops"].append({"id": jid, "n": idx[i]["n"], "side": "l", "u": uv[0], "v": uv[1]})
            have.add(jid)
            new += 1
    jp.write_text(json.dumps(jobs))
    return new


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
           # (12-18 pp-detect2) the ball moving >= 0.8 m/s (the truth's own 'flight' speed): balls rolling / at rest /
           # held are dropped by the tracker's still rules by design
           "recall_moving": rec([r for r in vis if (r.get("speed") or 0) >= 0.8]),
           "precision": round(len(on_truth) / len(live), 3) if live else None,
           "precision_counting_balls_not_in_play": round((len(on_truth) + len(off_play)) / len(live), 3) if live else None,
           "live_on_ball_not_in_play": len(off_play), "live_false": len(false),
           "precision_sam_verified": round(sum(r.get("match") or r.get("fp_kind", "").startswith("real ball") for r in checked)
                                           / len(checked), 3) if checked else None,
           "sam_checked_sightings": len(checked),
           "precision_sam_verified_at_0.4": round(sum(bool(r.get("match")) or r.get("sam_live", 0) >= 0.4 for r in checked)
                                                  / len(checked), 3) if checked else None,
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
    # an independent check of the depth scale: a ball touching the table is at z = +2 cm (its radius). Truth / live z at
    # the truth frames within 4 cm of the table top over the table (bounces, rolls)
    low = [r for r in vis if r.get("z") is not None and r["z"] < 0.06 and abs(r.get("x", 9)) <= 1.37 and
           abs(r.get("y", 9)) <= 0.76]
    out["on_table_z_cm"] = {"n": len(low), "truth_p50": round(100 * float(np.median([r["z"] for r in low])), 1) if low else None,
                            "live_p50": round(100 * float(np.median([r["live_z"] for r in low if r.get("match")])), 1)
                            if any(r.get("match") for r in low) else None, "ball_radius": 2.0}
    # the live sightings' noise in the real camera's pixels (the twin's real-noise model's units: stereo_sim.REAL_NOISE_*):
    # depth error -> disparity px (f B / z^2), lateral error -> px (f / z); robust sigma (1.4826 MAD). The truth has its
    # own error, so these are upper bounds on the live tracker's
    m = [r for r in vis if r.get("match")]
    if m:
        f_px, B = 1014.0, 0.0604
        dd = np.array([r["e_depth"] * f_px * B / r["dist"] ** 2 for r in m])
        lat = np.array([r["e_lat"] * f_px / r["dist"] for r in m])

        def mad(x):
            return float(1.4826 * np.median(np.abs(x - np.median(x))))

        out["noise_px"] = {"n": len(m), "disparity_sigma_px": round(mad(dd), 2),
                           "disparity_bias_px": round(float(np.median(dd)), 2),
                           "lateral_px_p50": round(float(np.median(lat)), 2),
                           "lateral_sigma_px_per_axis": round(float(np.sqrt(np.mean(np.minimum(lat, 20) ** 2) / 2)), 2)}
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


def sim_run(run: str, real_noise: bool = True, seed: int = 0, model: int = 1) -> dict:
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
        if o is not None and real_noise and model == 2 and rng.random() < SS.truth_drop(
                float(np.linalg.norm(np.asarray(o.pos_table_m) - T_cam[:3, 3]))):
            o = None  # (the truth-matched model's range drop)
            row["live"] = False
        if o is not None:
            q = np.asarray(o.pos_table_m, float)
            if real_noise:  # RenderedStereo._noisy, the same draw
                p = T_cam[:3, :3].T @ (q - T_cam[:3, 3])
                r = float(np.linalg.norm(p))
                e = p / r
                n = rng.normal(size=3)
                lat = n - (n @ e) * e
                d = lat * r / SS.REAL_NOISE_F_PX * (SS.TRUTH_LAT_PX if model == 2 else SS.REAL_NOISE_LAT_PX) + e * rng.normal() * p[2] * r / (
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
    ap.add_argument("--noise-model", type=int, default=1, choices=[1, 2], help="--sim: 1 = the 12-17 real-noise model, "
                    "2 = the 12-18 truth-matched one (stereo_sim.TRUTH_*)")
    ap.add_argument("--variant", default="base", help="the live tracker's opt-in options: a VARIANTS name or "
                    "'d2:<ROPLAY_BALL_DETECT2 string>[;prewarm=N]' (own replay cache per variant)")
    ap.add_argument("--split", default="all", choices=["all", "heldout", "train"],
                    help="score only the held-out runs (HOLDOUT) / only the others")
    ap.add_argument("--samjobs", action="store_true", help="append SAM crop jobs for live sightings no SAM crop covers "
                    "(then scripts/pp_truth_sam.py <PP_TRUTH>/<run>, and score again)")
    a = ap.parse_args(argv)
    import pp_truth_label as T

    if a.sim:
        from functools import partial

        with Pool(min(a.workers, 3)) as pool:
            results = list(pool.imap_unordered(partial(sim_run, real_noise=not a.no_noise, model=a.noise_model), a.runs))
        s = summarise(results, 0.0)
        s["runs"] = [r["run"] for r in results]
        s["real_noise"] = (a.noise_model if not a.no_noise else 0)
        Path(a.out).write_text(json.dumps(s, indent=1, default=float))
        print(json.dumps({k: v for k, v in s.items() if k not in ("flights",)}, indent=1, default=float))
        return 0
    runs = [r for r in T.runs_of(a.runs) if (T.OUT / r.name / "truth.json").exists()]
    if a.split == "heldout":
        runs = [r for r in runs if r.name in HOLDOUT]
    elif a.split == "train":
        runs = [r for r in runs if r.name not in HOLDOUT]
    cache = T.OUT / "live_cache" if a.variant == "base" else T.OUT / "live_cache" / a.variant.replace("/", "_")
    cache.mkdir(parents=True, exist_ok=True)
    todo = [r for r in runs if not (cache / f"{r.name}.json").exists()]
    if todo:
        from functools import partial

        with Pool(min(a.workers, 3)) as pool:
            for lv in pool.imap_unordered(partial(live_run, variant=a.variant), todo):
                (cache / f"{lv['run']}.json").write_text(json.dumps(lv))
                print(f"live {lv['run']}: {sum(x is not None for x in lv['live'])} sightings", flush=True)
    results = [score_run(r, json.loads((cache / f"{r.name}.json").read_text()), a.min_conf) for r in runs]
    if a.samjobs:
        for r, res in zip(runs, results):
            print(f"{r.name}: {add_samjobs(r, res['uncovered'])} new SAM crop jobs for unchecked live sightings")
    s = summarise(results, a.min_conf)
    s["runs"] = [r.name for r in runs]
    s["variant"], s["split"], s["truth_dir"] = a.variant, a.split, str(T.OUT)
    s["unchecked_live"] = sum(len(res["uncovered"]) for res in results)
    Path(a.out).write_text(json.dumps(s, indent=1, default=float))
    print(json.dumps({k: v for k, v in s.items() if k not in ("flights",)}, indent=1, default=float))
    print("flights", {k: v for k, v in s["flights"].items() if k != "list"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
