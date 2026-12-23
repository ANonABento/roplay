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
        d2, gpu = spec.get("detect2", {}), False
        if spec.get("points"):  # (pp-detect3) the GPU pass's tracker half on the CPU path's own pixels (CpuPoints)
            from roplay.rally.ball_verify import BallVerifier
            from roplay.rally.stereo import detect2_options
            from roplay.rally.stereo_gpu import CpuPoints

            d2 = detect2_options(d2)
            d2["verifier"] = BallVerifier(None if d2.get("verifier") in (None, True, "1", "default") else d2["verifier"])
            gpu = CpuPoints(2, d2=True, verifier=d2["verifier"])
        tr = StereoTracker(StereoRig.from_calib(calib), Th, transport_s=0.0, gpu=gpu, detect2=d2)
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
        # (12-18 pp-detect3: + the covariance the planner's filter gets, the right blob, the raw fix -- the filter rows)
        out.append(None if o is None else {"stamp": float(o.stamp_s), "uv": list(tr.last_uv),
                                           "P": np.asarray(o.pos_table_m, float).tolist(),
                                           "C": np.asarray(o.cov_m2, float).round(8).tolist(),
                                           "uvr": list(getattr(tr, "last_uvr", None) or ())})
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


# (12-18 pp-detect3) the in-play flag. A ball is in play while it is airborne or bouncing on the table between a paddle
# hit and the next hit, the net or the floor. From the truth's fitted flights (fit2 pieces, each one ballistic flight
# between splits at bounces / hits) and the table's geometry, per piece:
PLAY_SPEED = 1.5  # m/s: slower pieces are rolls, dribbles on the table, held balls, a toss's top
PLAY_VX = 1.0  # m/s along the table (median over the piece), and at least half the sideways speed: end to end
PLAY_START_Z = -0.15  # m: a piece that starts lower began on / after the floor (a floor bounce, a roll)
PLAY_FLOOR_Z = -0.4  # m: a frame of an in-play piece this low is past any hit (the floor is at -0.76): 'floor'
PLAY_OVER_Y = 0.7625 + 0.3  # the piece must pass over the table's length (|x| <= 1.37) within this |y|, z >= -0.05
PLAY_MAX_SPEED = 15.0  # m/s: faster 'pieces' are fits gone wrong (a few in the held-out runs: 16-28 m/s, x 8.8 m)
BOUNCE_Z = 0.12  # m: a piece starting this low over the table, rising, is a table bounce of the flight before it
PLAY_KINDS = ("in_play", "server_end", "floor", "slow", "off_table", "junk")


def play_pieces(run: Path) -> Dict[int, dict]:
    """fit2 piece k -> {"kind": one of PLAY_KINDS, "hit": a hit starts it (not a table bounce), "i0", "i1", "t0"}.
    server_end: fast but never over the table's length on the server's side (tosses, juggles on the paddle: before the
    serve's hit, not in play); off_table: elsewhere beside the table; slow: PLAY_SPEED; floor: starts low."""
    import pp_truth_label as T

    d = T.OUT / run.name
    fit = json.loads((d / "fit2.json").read_text())
    stamps = np.load(d / "cands.npz")["stamps"]
    out: Dict[int, dict] = {}
    for k, s in enumerate(fit["segments"]):
        ii = np.arange(s["i0"], s["i1"] + 1)
        info = {"i0": int(s["i0"]), "i1": int(s["i1"]), "t0": float(stamps[s["i0"]]), "hit": False}
        out[k] = info
        if not T.plausible(s) or s["speed"] > PLAY_MAX_SPEED or len(ii) < 2:
            info["kind"] = "junk"
            continue
        P = T.fly_signed(s["p0"], s["v0"], stamps[ii] - s["t_ref"])
        if not np.isfinite(P).all():
            info["kind"] = "junk"
            continue
        V = np.gradient(P, stamps[ii], axis=0)
        vx, vy = float(np.median(np.abs(V[:, 0]))), float(np.median(np.abs(V[:, 1])))
        over = (np.abs(P[:, 0]) <= 1.37) & (np.abs(P[:, 1]) <= PLAY_OVER_Y) & (P[:, 2] >= -0.05)
        if P[0, 2] < PLAY_START_Z:
            kind = "floor"
        elif s["speed"] < PLAY_SPEED or T.slow(s):
            kind = "slow"
        elif vx >= PLAY_VX and vx >= 0.5 * vy and over.any():
            kind = "in_play"
        elif P[:, 0].mean() > 1.0:
            kind = "server_end"
        else:
            kind = "off_table"
        info["kind"] = kind
        info["P0"], info["V0"] = P[0].tolist(), V[0].tolist()
        info["P1"], info["V1"] = P[-1].tolist(), V[-1].tolist()
    # a hit starts an in-play piece unless it is a table bounce: it starts low over the table rising, or it continues
    # the in-play piece just before it (ends within 3 frames, within 0.2 m, the same direction along the table)
    prev = None
    for k in sorted(out, key=lambda k: out[k]["i0"]):
        info = out[k]
        if info["kind"] != "in_play":
            continue
        p0, v0 = np.array(info["P0"]), np.array(info["V0"])
        bounce = p0[2] < BOUNCE_Z and abs(p0[0]) <= 1.37 + 0.05 and abs(p0[1]) <= 0.7625 + 0.05 and v0[2] > 0
        cont = prev is not None and info["i0"] - prev["i1"] <= 3 and \
            np.linalg.norm(np.array(prev["P1"]) - p0) <= 0.2 and prev["V1"][0] * v0[0] > 0
        info["hit"] = not (bounce or cont)
        # one flight = a hit's piece and the bounces after it (a bounce with nothing just before: its hit unseen)
        near = prev is not None and info["i0"] - prev["i1"] <= 3
        info["chain"] = prev["chain"] if not info["hit"] and near else k
        prev = info
    return out


def play_kind(pieces: Dict[int, dict], fr: dict) -> str:
    """The truth frame's in-play kind (PLAY_KINDS); 'none' without a ball on a piece."""
    if fr.get("seg") is None or fr["seg"] not in pieces or not fr.get("P"):
        return "none"
    k = pieces[fr["seg"]]["kind"]
    if k == "in_play" and fr["P"][2] < PLAY_FLOOR_Z:
        return "floor"
    return k


def score_run(run: Path, live: dict, min_conf: float) -> dict:
    import pp_truth_label as T

    truth = json.loads((T.OUT / run.name / "truth.json").read_text())
    pieces = play_pieces(run)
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
        row = {"i": fr["i"], "state": st, "conf": fr["conf"], "live": lv is not None, "stamp": fr["stamp"],
               "play": play_kind(pieces, fr) if st in ("visible", "occluded") else "none"}
        if st in ("visible", "occluded") and fr.get("P"):
            P = np.array(fr["P"])
            row.update(z=float(P[2]), y=float(P[1]), live_z=None if lv is None else float(lv["P"][2]),
                       dist=float(np.linalg.norm(P - head)), speed=fr.get("speed"), seg=fr.get("seg"),
                       bg=background(cams, P, head, persons.get(fr["i"])), x=float(P[0]),
                       toward=bool(pieces.get(fr.get("seg"), {}).get("V0", [0])[0] < 0))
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
    # (pp-detect3) in-play flights from a seen hit: the first live sighting / the first truth-visible frame after it
    play_fl = []
    for k, info in pieces.items():
        if info["kind"] != "in_play" or not info.get("hit"):
            continue
        ks = {j for j, o in pieces.items() if o.get("chain") == k}
        fr_ = sorted([r for r in rows if r.get("seg") in ks and r["play"] == "in_play"], key=lambda r: r["i"])
        vis = [r for r in fr_ if r["state"] == "visible" and (r["conf"] or 0) >= min_conf]
        if not vis:
            continue
        hit = [r for r in fr_ if r.get("match")]
        play_fl.append({"run": run.name, "k": k, "i0": info["i0"], "frames": len(fr_), "visible": len(vis),
                        "toward_robot": bool(info["V0"][0] < 0),
                        "found": round(float(np.mean([bool(r.get("match")) for r in vis])), 3),
                        "first_truth_ms": round(1e3 * (vis[0]["stamp"] - info["t0"]), 1),
                        "first_live_ms": round(1e3 * (hit[0]["stamp"] - info["t0"]), 1) if hit else None})
    return {"run": run.name, "rows": rows, "flights": flights, "ms": live["ms"], "play_flights": play_fl,
            "_P": {fr["i"]: fr["P"] for fr in truth["frames"] if fr.get("P")},
            "read_minus_stamp_ms": None, "uncovered": uncovered}


PADDLE_PLANE_X = -1.30  # (pp-detect3) the robot's paddle plane: rally_play.READY_X (blade just over the end line)
LEAD_BINS = [(0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 2.0)]  # s before the ball reaches the plane
F_PX, B_M = 1014.0, 0.0604  # robot 1's head stereo (pp_detect_truth_calib.json): fx, TF baseline


def obs_cov(cams, P, disp_px: float, lat_px: float) -> np.ndarray:
    """A sighting's covariance in the table frame from the stereo noise in pixels: depth sigma z^2 / (f B) x disp_px
    along the left camera's ray, z / f x lat_px across it (stereo.StereoTracker._fuse_step's Rm)."""
    o = cams.T_cam[0][:3, 3]
    d = np.asarray(P, float) - o
    r = float(np.linalg.norm(d))
    d /= max(r, 1e-6)
    z = max(float((cams.T_inv[0][:3, :3] @ np.asarray(P, float) + cams.T_inv[0][:3, 3])[2]), 0.2)
    s_lat, s_z = z / F_PX * lat_px, z * z / (F_PX * B_M) * disp_px
    return s_lat ** 2 * np.eye(3) + (s_z ** 2 - s_lat ** 2) * np.outer(d, d)


def truth_crossing(run: Path, pieces: Dict[int, dict], chain: int, x_plane: float = PADDLE_PLANE_X):
    """(t, P) where the chain's fitted flight first crosses x = x_plane going toward the robot, or None."""
    import pp_truth_label as T

    fit = json.loads((T.OUT / run.name / "fit2.json").read_text())
    stamps = np.load(T.OUT / run.name / "cands.npz")["stamps"]
    for k in sorted([j for j, o in pieces.items() if o.get("chain") == chain], key=lambda j: pieces[j]["i0"]):
        s = fit["segments"][k]
        t0, t1 = stamps[s["i0"]], stamps[min(s["i1"] + 2, len(stamps) - 1)]
        ts = np.arange(t0, t1, 0.002)
        P = T.fly_signed(s["p0"], s["v0"], ts - s["t_ref"])
        j = np.flatnonzero((P[:-1, 0] > x_plane) & (P[1:, 0] <= x_plane))
        if len(j):
            j = int(j[0])
            a = (P[j, 0] - x_plane) / (P[j, 0] - P[j + 1, 0])
            return float(ts[j] + a * 0.002), P[j] + a * (P[j + 1] - P[j])
    return None


def path_crossing(ts, ps, x_plane: float = PADDLE_PLANE_X):
    j = np.flatnonzero((ps[:-1, 0] > x_plane) & (ps[1:, 0] <= x_plane))
    if not len(j):
        return None
    j = int(j[0])
    a = (ps[j, 0] - x_plane) / (ps[j, 0] - ps[j + 1, 0])
    return float(ts[j] + a * (ts[j + 1] - ts[j])), ps[j] + a * (ps[j + 1] - ps[j])


def make_filter(kind: str, fit_kw: dict = None):
    """The planner's ball predictor over the live sightings: 'ekf' = rally_play.make_predictor's default (BallEKF);
    'ff+ekf': the sightings through roplay.rally.flight_fit first (the tracker's opt-in flight_fit), then BallEKF;
    'ff': the flight fit's own state and path where it has one (BallEKF's until then)."""
    if kind in ("ekf", "ff+ekf", "ff"):
        from roplay.rally.ekf import BallEKF

        return BallEKF()
    if kind == "flight":  # roplay.rally.flight_fit.FlightEKF (rally.predictor "flight"): the fit on fixes + covariances
        from roplay.rally.flight_fit import FlightEKF

        return FlightEKF(**(fit_kw or {}))
    if kind in ("spin", "spin_aniso"):  # the robot's: robot_play sets rally.predictor "spin", prior SPIN_PRIOR ("dm")
        from roplay.rally.ball_physics import BallParams
        from roplay.rally.spin_fit import SpinAwareEKF

        return SpinAwareEKF(BallParams(), prior="dm", **({"aniso": True} if kind == "spin_aniso" else {}))
    raise SystemExit(f"unknown filter {kind!r}")


def filter_run(run: Path, live: dict, res: dict, cov: str = "live", kind: str = "ekf", min_conf: float = 0.5) -> dict:
    """(pp-detect3) what the planner gets: the live sightings through its ball filter (rally_play.make_predictor), in
    play. cov: 'live' = each sighting's covariance as the tracker hands it (the cache's C; older caches: the tracker's
    12-17 formula), 'px:<disp>,<lat>' = from that stereo noise in pixels (obs_cov), 'honest' = stereo.honest_cov_cam
    (pp-detect4). -> {"rows": per in-play visible
    frame with a matched sighting: raw / filtered 3D error, distance; "contact": per prediction made at a sighting of
    an in-play flight toward the robot before it reaches the paddle plane: lead (s), |error| at the plane (m)}."""
    import pp_truth_label as T

    rig, Th = T.geometry(run)
    cams = T.Cams(rig, Th)
    pieces = play_pieces(run)
    by_i = {r["i"]: r for r in res["rows"]}
    cross = {}
    for k, o in pieces.items():
        if o["kind"] == "in_play" and o.get("chain") == k:
            c = truth_crossing(run, pieces, k)
            if c is not None and c[0] > o["t0"]:
                cross[k] = c
    disp = lat = None
    if cov.startswith("px:"):
        disp, lat = (float(x) for x in cov[3:].split(","))
    from roplay.rally.schemas import BallObservation

    kind, _, opts = kind.partition(":")  # e.g. "ff:min_frames=6,sig_disp_px=1.5" (FlightFit's arguments)
    kw = {k: float(v) if "." in v else int(v) for k, v in (o.split("=") for o in opts.split(",") if o)}
    f = make_filter(kind, kw if kind == "flight" else None)
    ff = None
    if kind.startswith("ff"):
        from roplay.rally.flight_fit import FlightFit, simulate

        ff = FlightFit(rig, **kw)
    rows, contact = [], []
    t_prev = None
    ff_ms = []
    for i, lv in enumerate(live["live"]):
        if lv is None:
            continue
        P = np.asarray(lv["P"], float)
        ffo = None
        if ff is not None and lv.get("uvr"):
            t0 = time.perf_counter()
            ffo = ff.update(float(lv["stamp"]), lv["uv"], lv["uvr"], cams.T_cam[0], P,
                            reset=t_prev is None or not 0.0 < float(lv["stamp"]) - t_prev <= 0.12)
            ff_ms.append(1e3 * (time.perf_counter() - t0))
        t_prev = float(lv["stamp"])
        P_raw = P
        if ffo is not None:
            P, C = ffo[0], ffo[2]
        elif disp is not None:
            C = obs_cov(cams, P, disp, lat)
        elif cov == "honest":  # (pp-detect4) what the tracker hands out with ROPLAY_BALL_HONEST_COV=1
            from roplay.rally.stereo import honest_cov_cam

            Rc = cams.T_cam[0][:3, :3]
            C = Rc @ honest_cov_cam(cams.T_inv[0][:3, :3] @ P + cams.T_inv[0][:3, 3], F_PX, B_M) @ Rc.T
        elif lv.get("C") is not None:
            C = np.asarray(lv["C"], float)
        else:  # the tracker's own formula (px_sigma 0.15 x scale 2, round blob)
            z = max(float((cams.T_inv[0][:3, :3] @ P + cams.T_inv[0][:3, 3])[2]), 0.2)
            sp = 0.15 * 2
            R = cams.T_cam[0][:3, :3]
            C = R @ np.diag([(z / F_PX * sp) ** 2] * 2 + [(z * z / (F_PX * B_M) * sp * np.sqrt(2)) ** 2]) @ R.T
        f.update(BallObservation(stamp_s=float(lv["stamp"]), pos_table_m=P, cov_m2=C, confidence=0.9, source="stereo"))
        r = by_i.get(i)
        if r is None or r.get("play") != "in_play" or not r.get("match"):
            continue
        Pt = np.array(res["_P"][i])
        own = kind == "ff" and ffo is not None  # the flight fit's own state
        xf = ffo[0] if own else (f.state_at(f.t)[0] if kind.startswith("spin") else f.x[:3])
        if r["state"] == "visible" and (r["conf"] or 0) >= min_conf:
            rows.append({"dist": r["dist"], "raw": float(np.linalg.norm(P_raw - Pt)),
                         "filt": float(np.linalg.norm(xf - Pt)), "n": int(f.n_updates), "i": i,
                         "win": len(ff.win) if ff is not None else 0, "rms": ff.rms if ff is not None else None})
        ch = pieces.get(r["seg"], {}).get("chain")
        if ch in cross and f.n_updates >= 2:  # (rally_play.PLAN_AFTER: the first plan waits for 2 frames)
            t_c, P_c = cross[ch]
            lead = t_c - float(lv["stamp"])
            if lead <= 0:
                continue
            if own:
                ts = np.arange(0.0, min(2.0, lead + 0.5), 0.002)
                ps = simulate(np.concatenate([ffo[0], ffo[1]]), ts)
                pc = path_crossing(ts + float(lv["stamp"]), ps)
            else:
                ts, ps, _, _ = f.path(min(2.0, lead + 0.5))
                pc = path_crossing(ts + f.t, ps)
            contact.append({"run": run.name, "chain": ch, "lead": round(lead, 3), "dist": r["dist"],
                            "err": None if pc is None else float(np.linalg.norm(pc[1] - P_c)),
                            "dt": None if pc is None else float(pc[0] - t_c)})
    return {"rows": rows, "contact": contact, "flights_crossing": len(cross), "ff_ms": ff_ms}


def export_flights(run: Path, live: dict, res: dict) -> dict:
    """(12-22 pp-predict) the in-play flights toward the robot that cross the paddle plane, for
    scripts/pp_predict_eval.py: per chain its truth pieces (fit2 p0 / v0 / t_ref, start stamp, hit or bounce) and its
    crossing; per live sighting the chain it matched (None: not on an in-play truth frame)."""
    import pp_truth_label as T

    fit = json.loads((T.OUT / run.name / "fit2.json").read_text())
    pieces = play_pieces(run)
    chains = {}
    for k, o in pieces.items():
        if o["kind"] != "in_play" or o.get("chain") != k:
            continue
        c = truth_crossing(run, pieces, k)
        if c is None or c[0] <= o["t0"]:
            continue
        ks = sorted([j for j, q in pieces.items() if q.get("chain") == k], key=lambda j: pieces[j]["i0"])
        chains[k] = {"t_cross": c[0], "P_cross": np.asarray(c[1]).tolist(), "hit": bool(o.get("hit")),
                     "pieces": [{"k": j, "t0": pieces[j]["t0"], "i0": pieces[j]["i0"], "i1": pieces[j]["i1"],
                                 "hit": bool(pieces[j].get("hit")), "p0": fit["segments"][j]["p0"],
                                 "v0": fit["segments"][j]["v0"], "t_ref": fit["segments"][j]["t_ref"],
                                 "P0": pieces[j].get("P0"), "V0": pieces[j].get("V0")} for j in ks]}
    by_i = {r["i"]: r for r in res["rows"]}
    on = []
    for i, lv in enumerate(live["live"]):
        r = by_i.get(i)
        ch = pieces.get(r.get("seg"), {}).get("chain") if r and r.get("play") == "in_play" and r.get("match") else None
        on.append(ch if lv is not None and ch in chains else None)
    rig, Th = T.geometry(run)
    return {"run": run.name, "chains": {str(k): v for k, v in chains.items()}, "chain_of": on,
            "truth_P": {str(i): p for i, p in res["_P"].items()},
            "play": [r.get("play") if r.get("state") == "visible" and (r.get("conf") or 0) >= 0.5 else None
                     for r in res["rows"]],
            "T_cam": np.asarray(T.Cams(rig, Th).T_cam[0], float).tolist()}


def summarise_filter(fr: List[dict]) -> dict:
    rows = [r for x in fr for r in x["rows"]]
    con = [c for x in fr for c in x["contact"]]

    def pct(a, q):
        return round(100 * float(np.percentile(a, q)), 1) if len(a) else None

    def blk(sub):
        return {"n": len(sub), "raw_p50_cm": pct([r["raw"] for r in sub], 50), "raw_p90_cm": pct([r["raw"] for r in sub], 90),
                "filt_p50_cm": pct([r["filt"] for r in sub], 50), "filt_p90_cm": pct([r["filt"] for r in sub], 90)}

    out = {"in_play_3d": blk(rows),
           "by_distance": {f"{lo:g}-{hi:g}": blk([r for r in rows if lo <= r["dist"] < hi]) for lo, hi in DIST_BINS}}
    cb = {}
    for lo, hi in LEAD_BINS:
        sub = [c for c in con if lo <= c["lead"] < hi]
        ok = [c["err"] for c in sub if c["err"] is not None]
        cb[f"{lo:g}-{hi:g}s"] = {"n": len(sub), "no_crossing": len(sub) - len(ok), "p50_cm": pct(ok, 50),
                                 "p90_cm": pct(ok, 90),
                                 "dt_p50_ms": round(1e3 * float(np.median([abs(c["dt"]) for c in sub if c["dt"] is not None])), 1)
                                 if ok else None}
    ffm = [m for x in fr for m in x.get("ff_ms", [])]
    if ffm:
        out["flight_fit_ms_mac"] = {"p50": round(float(np.median(ffm)), 2), "p90": round(float(np.percentile(ffm, 90)), 2)}
    out["contact"] = {"plane_x": PADDLE_PLANE_X, "flights": sum(x["flights_crossing"] for x in fr),
                      "flights_predicted": len({(c["run"], c["chain"]) for c in con}), "by_lead": cb}
    return out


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
    # (12-18 pp-detect3) the balls that matter for play (play_pieces): recall, precision, 3D, the lead after the hit
    ip = [r for r in vis if r.get("play") == "in_play"]
    ip_rows = [r for r in rows if r.get("play") == "in_play" and r["live"]]
    pf = [f for res in results for f in res.get("play_flights", [])]
    fl_ms = [f["first_live_ms"] for f in pf if f["first_live_ms"] is not None]
    out["in_play"] = {
        "truth_visible_frames": len(ip), "recall": rec(ip)["recall"],
        "recall_by_kind": {k: rec([r for r in vis if r.get("play") == k]) for k in PLAY_KINDS},
        # live sightings on frames with an in-play ball (visible or occluded): on that ball / all of them
        "precision": round(float(np.mean([bool(r.get("match")) for r in ip_rows])), 3) if ip_rows else None,
        "live_on_in_play_frames": len(ip_rows),
        "err_3d": err(ip),
        "by_distance": {b: {**rec([r for r in ip if _bin(r["dist"], DIST_BINS) == b]),
                            "err": err([r for r in ip if _bin(r["dist"], DIST_BINS) == b])} for lo, hi in DIST_BINS
                        for b in [f"{lo:g}-{hi:g}"]},
        "toward_robot": rec([r for r in ip if r.get("toward")]),
        "flights_from_a_hit": {"n": len(pf), "found_any": len(fl_ms),
                               "found_mean": round(float(np.mean([f["found"] for f in pf])), 3) if pf else None,
                               "first_live_ms_p50": round(float(np.median(fl_ms)), 1) if fl_ms else None,
                               "first_live_ms_p90": round(float(np.percentile(fl_ms, 90)), 1) if fl_ms else None,
                               "first_truth_ms_p50": round(float(np.median([f["first_truth_ms"] for f in pf])), 1)
                               if pf else None,
                               "list": pf}}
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
    ap.add_argument("--filter-cov", default="live", help="the filter rows' sighting covariance: 'live' (as the tracker "
                    "hands it), 'honest' (stereo.honest_cov_cam: ROPLAY_BALL_HONEST_COV's) or "
                    "'px:<disparity px>,<lateral px>' (filter_run)")
    ap.add_argument("--filter", default="ekf", help="the planner's ball filter for the filter rows (make_filter)")
    ap.add_argument("--export-flights", default=None, help="(pp-predict) write the in-play flights + the live sightings' "
                    "chains here (export_flights; for scripts/pp_predict_eval.py) and stop")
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
    if a.export_flights:
        ex = {"variant": a.variant, "truth_dir": str(T.OUT), "cache": str(cache),
              "runs": [export_flights(r, json.loads((cache / f"{r.name}.json").read_text()), res)
                       for r, res in zip(runs, results)]}
        Path(a.export_flights).write_text(json.dumps(ex, default=float))
        print(f"exported {sum(len(x['chains']) for x in ex['runs'])} flights -> {a.export_flights}")
        return 0
    if a.samjobs:
        for r, res in zip(runs, results):
            print(f"{r.name}: {add_samjobs(r, res['uncovered'])} new SAM crop jobs for unchecked live sightings")
    s = summarise(results, a.min_conf)
    # (pp-detect3) the planner's view: the sightings through its ball filter, 3D in play and the paddle-plane prediction
    s["filter"] = summarise_filter([filter_run(r, json.loads((cache / f"{r.name}.json").read_text()), res, a.filter_cov,
                                               a.filter, a.min_conf) for r, res in zip(runs, results)])
    s["filter"]["cov"], s["filter"]["kind"] = a.filter_cov, a.filter
    s["runs"] = [r.name for r in runs]
    s["variant"], s["split"], s["truth_dir"] = a.variant, a.split, str(T.OUT)
    s["unchecked_live"] = sum(len(res["uncovered"]) for res in results)
    Path(a.out).write_text(json.dumps(s, indent=1, default=float))
    print(json.dumps({k: v for k, v in s.items() if k not in ("flights",)}, indent=1, default=float))
    print("flights", {k: v for k, v in s["flights"].items() if k != "list"})
    print("in play", {k: v for k, v in s["in_play"].items() if k not in ("flights_from_a_hit", "by_distance")})
    print("filter", json.dumps(s["filter"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
