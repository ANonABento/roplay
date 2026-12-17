"""Real head-stereo recordings (`play_rally_robot.py sensors` -> <run>/stereo/) through the robot's ball tracker,
offline, scored against a looser reference finder (12-16, pp6).

Reference ("what was served"): left image only, 1/2 scale -- pixels of a loose ball colour that also changed
since the previous frame, linked frame to frame into 2D tracks (constant-velocity prediction); a track with
>= REF_MIN_DETS detections that travels >= REF_MIN_PATH_PX is one ball flight. It is slow and wide (it doesn't
need stereo, the table or the lens), and it was checked by eye on montages of every flight (--montage).

Scored per run: flights served (reference) vs flights the tracker followed, found-in-flight per flight (tracker
sightings whose left blob lies on the reference ball / reference frames), false sightings (tracker sightings
off any reference ball), per-pair tracker ms (this machine), pixel noise of the tracker's left blob around a
smooth 2D path (lens-free; the twin's noise model in metres follows from it via the lens), and the recording's
own timing (camera stamp -> read, frame drops).

    PYTHONPATH=. .venv/bin/python scripts/ball_replay_eval.py data/robot/pp_1215/*_sensors --workers 2
    ... --calib <run>_check/stereo_calib.json   # the robot's lens (else ASSUMED_K: fx 1014, no distortion)

Writes <out>/replay_eval.json (default: next to the first run).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# The head stereo's lens when the robot's stereo_calib.json isn't on this machine: the vendor's figure (ISX031,
# fx 1014 px at 1920x1536, docs/research/vendor_assets_thor_1212.md section 7), centred, no distortion (the real
# lens is visibly barrel-distorted: metres from it are approximate; pixels, counts and ms are not affected).
ASSUMED_K = dict(intrinsic=[1014.0, 1014.0, 959.5, 767.5], distortion=[0, 0, 0, 0, 0], size=[1920, 1536])
EXTRINSICS = Path(__file__).resolve().parents[1] / "data/robot/g2_2026-11-28/sensor_extrinsics.json"

# reference finder (1/2-scale pixels)
REF_HUE = (0.38, 0.85)  # (g-b)/(r-b), loose: hue ~23-51 deg (the tracker's rule is inside it)
REF_SAT = 0.30  # (r-b)/r (skin ~0.27)
REF_VAL = 50
REF_DIFF = 12  # grey-level change vs the previous frame
REF_MIN_AREA, REF_MAX_AREA = 3, 2500
REF_GATE_PX = 45.0  # link radius around the constant-velocity prediction (+ the speed)
REF_MAX_MISS = 3
REF_MIN_DETS = 5
REF_MIN_PATH_PX = 40.0
REF_SMOOTH_PX = 4.0  # a flight is smooth: median residual of a per-axis quadratic in time (a moving arm isn't)
# a serve (toward the robot): long, fast, and coming down the image (the robot's end is at the bottom). Rolling balls,
# balls on the floor and the server's bouncing / juggling stay out.
SERVE_MIN_DETS = 8
SERVE_MIN_SPAN_PX = 150.0
SERVE_MIN_DV_PX = 60.0
SERVE_MIN_STEP_PX = 5.0  # mean px per frame
HIT_PX = 14.0  # a tracker sighting within this (1/2-scale px, or the reference blob's size) is on the ball


def ref_blobs(img_bgr: np.ndarray, prev_grey: Optional[np.ndarray]):
    import cv2

    rgb = img_bgr[:, :, ::-1].astype(np.int16)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    grey = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.int16)
    rb = r - b
    m = (r > REF_VAL) & (g <= r) & (b <= g) & (rb * 100 > REF_SAT * 100 * r) & \
        ((g - b) * 100 >= REF_HUE[0] * 100 * rb) & ((g - b) * 100 <= REF_HUE[1] * 100 * rb)
    if prev_grey is None:
        return [], grey
    m &= np.abs(grey - prev_grey) > REF_DIFF
    n, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    out = []
    for k in range(1, n):
        a = st[k, cv2.CC_STAT_AREA]
        if REF_MIN_AREA <= a <= REF_MAX_AREA:
            out.append((float(cen[k, 0]), float(cen[k, 1]), float(np.sqrt(a / np.pi))))
    return out, grey


def link(frames: List[List[tuple]]) -> List[Dict]:
    """frames[i] = [(u, v, r)] -> tracks [{"i": [frame idx], "uv": [(u, v, r)]}] (greedy nearest to prediction)."""
    active, done = [], []
    for i, bl in enumerate(frames):
        used = set()
        for t in active:
            (u1, v1, _), i1 = t["uv"][-1], t["i"][-1]
            if len(t["uv"]) > 1:
                (u0, v0, _), i0 = t["uv"][-2], t["i"][-2]
                vu, vv = (u1 - u0) / (i1 - i0), (v1 - v0) / (i1 - i0)
            else:
                vu = vv = 0.0
            k = i - i1
            pu, pv = u1 + vu * k, v1 + vv * k
            gate = REF_GATE_PX + np.hypot(vu, vv) * k
            best, bd = None, gate
            for j, (u, v, r) in enumerate(bl):
                d = np.hypot(u - pu, v - pv)
                if j not in used and d < bd:
                    best, bd = j, d
            if best is not None:
                used.add(best)
                t["i"].append(i)
                t["uv"].append(bl[best])
        for t in [t for t in active if i - t["i"][-1] > REF_MAX_MISS]:
            active.remove(t)
            done.append(t)
        for j, b in enumerate(bl):
            if j not in used:
                active.append({"i": [i], "uv": [b]})
    done += active
    flights = []
    for t in done:
        uv = np.array([x[:2] for x in t["uv"]])
        path = float(np.sum(np.hypot(*np.diff(uv, axis=0).T))) if len(uv) > 1 else 0.0
        span = float(np.hypot(*(uv.max(0) - uv.min(0))))
        if len(t["i"]) >= REF_MIN_DETS and path >= REF_MIN_PATH_PX and span >= 0.5 * REF_MIN_PATH_PX \
                and _smooth(np.array(t["i"], float), uv) <= REF_SMOOTH_PX:
            flights.append(t)
    return sorted(flights, key=lambda t: t["i"][0])


def is_serve(t: Dict) -> bool:
    uv = np.array([x[:2] for x in t["uv"]])
    if len(uv) < SERVE_MIN_DETS:
        return False
    span = float(np.hypot(*(uv.max(0) - uv.min(0))))
    steps = np.hypot(*np.diff(uv, axis=0).T) / np.maximum(1, np.diff(t["i"]))
    return bool(span >= SERVE_MIN_SPAN_PX and uv[-1, 1] - uv[0, 1] >= SERVE_MIN_DV_PX and float(steps.mean()) >= SERVE_MIN_STEP_PX)


def _smooth(i: np.ndarray, uv: np.ndarray, W: int = 7) -> float:
    """Median residual (px) of quadratics in frame index over sliding windows of W detections (a bounce bends one)."""
    res = []
    for k in range(0, max(1, len(i) - W + 1)):
        ii, P = i[k:k + W], uv[k:k + W]
        if len(ii) < 4:
            return 0.0
        A = np.c_[np.ones(len(ii)), ii - ii.mean(), (ii - ii.mean()) ** 2]
        res.append(np.median(np.hypot(*(P - A @ np.linalg.lstsq(A, P, rcond=None)[0]).T)))
    return float(np.median(res))


def make_tracker(run: Path, calib: Optional[dict], legacy: bool, gpu=False):
    from roplay.rally.geometry import TableFrame
    from roplay.rally.robot_rig import head_pose_table
    from roplay.rally.stereo import StereoRig, StereoTracker

    tb = json.loads((run / "table.json").read_text())
    joints = json.loads((run / "joints.json").read_text())
    T = head_pose_table(joints, TableFrame(np.array(tb["R"]), np.array(tb["t"])))
    if calib is None:
        calib = {"intrinsics": {"left": ASSUMED_K, "right": ASSUMED_K}, "extrinsics": json.loads(EXTRINSICS.read_text())}
    rig = StereoRig.from_robot(calib["intrinsics"], calib["extrinsics"])
    if legacy:  # as the robot ran on 12-15
        from roplay.rally import stereo

        return StereoTracker(rig, T, transport_s=0.0, gpu=False, **stereo.LEGACY_1215), T
    if gpu == "points":  # the GPU path's CPU half on the CPU path's own pixels (stereo_gpu.CpuPoints)
        from roplay.rally.stereo_gpu import CpuPoints

        gpu = CpuPoints(2)
    return StereoTracker(rig, T, transport_s=0.0, gpu=gpu), T


def evaluate(job) -> dict:
    run, calib, legacy, montage, gpu = job
    import cv2

    from roplay.rally.stereo_robot import recorded_pairs

    run = Path(run)
    idx = [json.loads(x) for x in (run / "stereo" / "index.jsonl").read_text().splitlines()]
    tr, T = make_tracker(run, calib, legacy, gpu)
    frames, grey_prev, uv_tr, wall = [], None, [], []
    for (s, lb, rb), rec in zip(recorded_pairs(str(run / "stereo")), idx):
        t0 = time.perf_counter()
        o = tr.submit(s, lb, rb)
        wall.append((time.perf_counter() - t0) * 1e3)
        uv_tr.append(None if o is None else (tr.last_uv[0] / 2, tr.last_uv[1] / 2))  # -> 1/2-scale px
        img = cv2.imdecode(np.frombuffer(lb, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
        bl, grey_prev = ref_blobs(img, grey_prev)
        frames.append(bl)
    flights = link(frames)
    per, onball = [], set()
    for f in flights:
        hit = 0
        for i, (u, v, r) in zip(f["i"], f["uv"]):
            p = uv_tr[i]
            if p is not None and np.hypot(p[0] - u, p[1] - v) <= max(HIT_PX, 1.5 * r):
                hit += 1
                onball.add(i)
        hits = [i for i, (u, v, r) in zip(f["i"], f["uv"]) if uv_tr[i] is not None and
                np.hypot(uv_tr[i][0] - u, uv_tr[i][1] - v) <= max(HIT_PX, 1.5 * r)]
        after = [i for i in f["i"] if hits and i >= hits[0]]
        per.append({"first": f["i"][0], "last": f["i"][-1], "ref_frames": len(f["i"]), "tracked": hit,
                    "found": round(hit / len(f["i"]), 3), "serve": is_serve(f),
                    "found_after_acquire": round(len(hits) / len(after), 3) if after else 0.0,
                    "acquire_after_frames": (f["i"].index(hits[0]) if hits else None)})
    sightings = [i for i, p in enumerate(uv_tr) if p is not None]
    # a sighting off every reference ball: is any reference blob (moving ball colour) near it?
    false = [i for i in sightings if i not in onball and not any(np.hypot(uv_tr[i][0] - u, uv_tr[i][1] - v) <= HIT_PX
                                                                for u, v, _ in frames[i])]
    followed = [p for p in per if p["tracked"] >= REF_MIN_DETS]
    serves = [p for p in per if p["serve"]]
    sf = [p for p in serves if p["tracked"] >= REF_MIN_DETS]
    stamps = np.array([r["stamp"] for r in idx])
    reads = np.array([r["read"] for r in idx])
    gaps = np.round(np.diff(stamps) / (1 / 30.0)).astype(int)
    out = {
        "run": run.name, "tracker": "legacy_1215" if legacy else "current", "pairs": len(idx),
        "path": "cpu" if tr.gpu is None else ("points" if gpu == "points" else "gpu"),
        **({"gpu": {"fused_kernel": tr.gpu.fused, "overflows": tr.gpu.overflows, "errors": tr.gpu.errors,
                    "mem_mb": tr.gpu.memory_mb()}} if tr.gpu is not None else {}),
        "serves": len(serves), "serves_followed": len(sf),
        "serve_found_after_acquire": round(float(np.mean([p["found_after_acquire"] for p in sf])), 3) if sf else 0.0,
        "serve_acquire_after_frames_median": float(np.median([p["acquire_after_frames"] for p in sf])) if sf else None,
        "flights_ref": len(flights), "flights_followed": len(followed),
        "found_in_flight_followed": round(float(np.mean([p["found"] for p in followed])), 3) if followed else 0.0,
        "found_in_flight_all": round(float(np.mean([p["found"] for p in per])), 3) if per else 0.0,
        "sightings": len(sightings), "false_sightings": len(false),
        "false_runs": _runs(false),
        "tracker_ms": {"p50": round(float(np.median(wall)), 1), "p90": round(float(np.percentile(wall, 90)), 1),
                       "max": round(float(np.max(wall)), 1)},
        "flight_coverage_summary_rule": _coverage(tr.seen),
        "px_noise_half_scale": px_noise([uv_tr[i] for i in range(len(uv_tr))], stamps),
        "noise_by_range_m": _residuals(tr.seen, T[:3, 3]),
        "recording": {"pairs_per_s": round((len(idx) - 1) / (stamps[-1] - stamps[0]), 2),
                      "read_minus_stamp_ms": np.round(np.percentile((reads - stamps) * 1e3, [10, 50, 90]), 1).tolist(),
                      "frame_gap_counts": np.bincount(gaps).tolist()},
        "flights": per,
    }
    if montage:
        _montage(run, idx, flights, uv_tr, Path(montage))
    return out


def _residuals(seen, head) -> dict:
    import importlib.util

    spec = importlib.util.spec_from_file_location("prr", Path(__file__).with_name("play_rally_robot.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.flight_residuals(seen, head)


def _runs(ix: List[int]) -> int:
    return int(sum(1 for k, i in enumerate(ix) if k == 0 or i - ix[k - 1] > 3))


def _coverage(seen) -> dict:
    import importlib.util

    spec = importlib.util.spec_from_file_location("prr", Path(__file__).with_name("play_rally_robot.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.flight_coverage(seen)


def px_noise(uv: List[Optional[tuple]], stamps: np.ndarray, W: int = 7) -> Optional[dict]:
    """The left blob's scatter (1/2-scale px) around a quadratic in time over runs of W consecutive sightings
    (< 0.1 s apart; dof-corrected), as flight_residuals does in metres."""
    pts = [(stamps[i], p) for i, p in enumerate(uv) if p is not None]
    es = []
    for k in range(len(pts) - W + 1):
        t = np.array([x[0] for x in pts[k:k + W]])
        if np.any(np.diff(t) > 0.1):
            continue
        P = np.array([x[1] for x in pts[k:k + W]])
        if np.hypot(*(P[-1] - P[0])) < 10:  # not moving: a still blob, not a flight
            continue
        tt = t - t[W // 2]
        A = np.c_[np.ones(W), tt, tt * tt]
        r = P - A @ np.linalg.lstsq(A, P, rcond=None)[0]
        es.append(float(np.hypot(*r[W // 2])) * np.sqrt(W / (W - 3)))
    return {"n": len(es), "median": round(float(np.median(es)), 2), "p90": round(float(np.percentile(es, 90)), 2)} if es else None


def _montage(run: Path, idx, flights, uv_tr, out: Path) -> None:
    import cv2

    out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for k, f in enumerate(flights):
        if not is_serve(f):
            continue
        m = len(f["i"]) // 2
        i, (u, v, r) = f["i"][m], f["uv"][m]
        img = cv2.imread(str(run / "stereo" / f"{idx[i]['n']:06d}_l.jpg"), cv2.IMREAD_REDUCED_COLOR_2)
        for j, (uu, vv, _) in zip(f["i"], f["uv"]):
            cv2.circle(img, (int(uu), int(vv)), 2, (0, 255, 0), -1)
            if uv_tr[j] is not None:
                cv2.circle(img, (int(uv_tr[j][0]), int(uv_tr[j][1])), 6, (255, 0, 255), 1)
        cv2.putText(img, f"{k} f{i}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        tiles.append(cv2.resize(img, (480, 384)))
    for p in range(0, len(tiles), 6):
        row = tiles[p:p + 6] + [np.zeros_like(tiles[0])] * (6 - len(tiles[p:p + 6]))
        cv2.imwrite(str(out / f"{run.name}_flights_{p // 6}.jpg"), np.vstack([np.hstack(row[:3]), np.hstack(row[3:])]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--calib", help="stereo_calib.json from the robot's check stage")
    ap.add_argument("--legacy", action="store_true", help="also score the tracker as the robot ran it on 12-15")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--montage", help="write flight montages (reference = green dots, tracker = magenta rings) here")
    ap.add_argument("--path", choices=("cpu", "gpu", "auto", "points"), default="cpu",
                    help="the tracker's pixel path (pp7): cpu (default, the reference numbers), gpu (stereo_gpu), auto, "
                         "points (the GPU path's labelling on the CPU path's pixels: must equal cpu)")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    gpu = {"cpu": False, "gpu": True, "auto": None, "points": "points"}[a.path]
    calib = json.loads(Path(a.calib).read_text()) if a.calib else None
    jobs = [(r, calib, False, a.montage, gpu) for r in a.runs] + ([(r, calib, True, None, False) for r in a.runs] if a.legacy else [])
    with Pool(min(a.workers, len(jobs))) as pool:
        res = pool.map(evaluate, jobs)
    out = Path(a.out) if a.out else Path(a.runs[0]).parent / "replay_eval.json"
    out.write_text(json.dumps({"lens": "robot calib" if calib else "ASSUMED_K (fx 1014, no distortion)", "runs": res},
                              indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    for r in res:
        print(f"{r['run']} [{r['tracker']}, {r['path']}]: serves {r['serves']} followed {r['serves_followed']} found after acquire "
              f"{r['serve_found_after_acquire']} (acquired after {r['serve_acquire_after_frames_median']} frames); ref flights {r['flights_ref']}, followed {r['flights_followed']}, found "
              f"{r['found_in_flight_followed']} (all {r['found_in_flight_all']}), false {r['false_sightings']}/"
              f"{r['sightings']} ({r['false_runs']} runs), ms p50 {r['tracker_ms']['p50']} p90 {r['tracker_ms']['p90']},"
              f" summary rule {r['flight_coverage_summary_rule']}, px noise {r['px_noise_half_scale']}"
              + (f", gpu {r['gpu']}" if "gpu" in r else ""))
    print("->", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
