"""How well the server's stroke pose predicts the ball's start and its outgoing direction (12-18, pp10-detect): an
early prior for the tracker and the twin's opponent.

Inputs per run (scripts/pp_truth_label.py + scripts/pp_truth_pose.py): truth.json (the ball's fitted flights) and
pose.json (RTMW-x whole-body keypoints in both head-stereo views on the frames before each flight's start).
For each flight that leaves the server toward the robot (truth segment moving -x at its start, starting past the net):
  start      the truth ball at the segment's first frame (table m) and its velocity there (the fit's)
  hand       the hitting hand (the wrist -- RTMW body 9 / 10 -- nearest the ball's start in the left image, with the
             hand's own keypoints' mean when confident), triangulated from both views, at each frame before the start
  predict    position: the hand at the last frame before the start + the mean hand->ball offset (leave-one-out);
             direction: the hand's 3D velocity over the last 3 frames vs the ball's outgoing direction (angle), and a
             leave-one-out least-squares map hand velocity -> ball velocity
Writes the numbers into the scorecard json (key "stroke_prior") and prints them.

    PYTHONPATH=. .venv/bin/python scripts/pp_stroke_prior.py data/robot/pp_1215/*_sensors --out docs/research/pp_detect_truth.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

WRISTS = {9: "left", 10: "right"}  # COCO body: 9 left wrist, 10 right wrist
HANDS = {9: range(91, 112), 10: range(112, 133)}  # RTMW (COCO-WholeBody): left hand 91-111, right hand 112-132
MIN_KP = 0.3


def hand_px(person, j):
    kp = np.array(person["kp"])
    pts = [kp[j]] + [kp[h] for h in HANDS[j] if kp[h][2] >= MIN_KP]
    pts = np.array([p for p in pts if p[2] >= MIN_KP])
    if not len(pts):
        return None
    return pts[:, :2].mean(0), float(pts[:, 2].mean())


def flights(truth):
    """(first frame, last frame, seg) of plausible segments that start past the net moving toward the robot."""
    out = []
    for s in truth["segments"]:
        if not s["plausible"]:
            continue
        frs = [f for f in truth["frames"] if f.get("seg") == s["k"] and f["state"] == "visible"]
        if len(frs) < 4:
            continue
        P = np.array([f["P"] for f in frs])
        if P[0, 0] > 0.3 and P[-1, 0] < P[0, 0] - 0.3:
            out.append((frs, s))
    return out


def run_pairs(run: Path):
    import pp_truth_label as T

    d = T.OUT / run.name
    truth = json.loads((d / "truth.json").read_text())
    if not (d / "pose.json").exists():
        return []
    pose = {(f["i"], f["side"]): f["people"] for f in json.loads((d / "pose.json").read_text())["frames"]}
    rig, Th = T.geometry(run)
    cams = T.Cams(rig, Th)
    stamps = np.array([f["stamp"] for f in truth["frames"]])
    rows = []
    for frs, s in flights(truth):
        i0 = frs[0]["i"]
        P0 = np.array(frs[0]["P"])
        P1 = np.array(frs[min(3, len(frs) - 1)]["P"])
        v_ball = (P1 - P0) / max(stamps[frs[min(3, len(frs) - 1)]["i"]] - stamps[i0], 1e-3)
        uv0 = np.array(frs[0]["uvl"])
        track = []
        for i in range(i0 - 12, i0 + 1):
            pl, pr = pose.get((i, "l")), pose.get((i, "r"))
            if not pl or not pr:
                continue
            # the hitting hand: the wrist nearest the ball's start in the left image
            best = None
            for person in pl:
                for j in WRISTS:
                    h = hand_px(person, j)
                    if h is not None and (best is None or np.linalg.norm(h[0] - uv0) < best[0]):
                        best = (float(np.linalg.norm(h[0] - uv0)), j, h[0], person)
            if best is None:
                continue
            _, j, hl, person_l = best
            # the same person in the right view: the box nearest after a constant shift (take the best hand match)
            cands = [hand_px(p, j) for p in pr]
            cands = [c for c in cands if c is not None]
            if not cands:
                continue
            tri = [(cams.triangulate(hl, c[0]), c) for c in cands]
            tri = [(t, c) for t, c in tri if t is not None and 0.5 < t[1] < 8.0]
            if not tri:
                continue
            # the right-view hand whose triangulation reprojects best
            t, c = min(tri, key=lambda tc: np.linalg.norm(cams.project(1, tc[0][0])[0] - tc[1][0]) +
                       np.linalg.norm(cams.project(0, tc[0][0])[0] - hl))
            track.append((i, stamps[i], t[0], j))
        if len(track) < 4:
            continue
        H = np.array([x[2] for x in track])
        ts = np.array([x[1] for x in track])
        k = len(track)
        v_hand = (H[-1] - H[max(0, k - 4)]) / max(ts[-1] - ts[max(0, k - 4)], 1e-3)
        rows.append({"run": run.name, "i0": int(i0), "hand_last": H[-1].tolist(), "hand_frames": k,
                     "frames_before": int(i0 - track[-1][0]), "P0": P0.tolist(), "v_ball": v_ball.tolist(),
                     "v_hand": v_hand.tolist(), "wrist": WRISTS[track[-1][3]],
                     "hand_ball_px": round(float(np.linalg.norm(np.array(frs[0]["uvl"]) - cams.project(0, H[-1])[0])), 1)})
    return rows


def evaluate(rows):
    if len(rows) < 3:
        return {"n": len(rows), "note": "too few serves with pose in both views"}
    P0 = np.array([r["P0"] for r in rows])
    Hh = np.array([r["hand_last"] for r in rows])
    Vb = np.array([r["v_ball"] for r in rows])
    Vh = np.array([r["v_hand"] for r in rows])
    n = len(rows)
    off = P0 - Hh
    pos_err, pos_err0, ang, ang_lin, sp_err = [], [], [], [], []
    for k in range(n):
        m = np.arange(n) != k
        pred = Hh[k] + off[m].mean(0)
        pos_err.append(float(np.linalg.norm(pred - P0[k])))
        pos_err0.append(float(np.linalg.norm(Hh[k] - P0[k])))
        a = Vh[k] / max(np.linalg.norm(Vh[k]), 1e-6)
        b = Vb[k] / max(np.linalg.norm(Vb[k]), 1e-6)
        ang.append(float(np.degrees(np.arccos(np.clip(a @ b, -1, 1)))))
        X = np.c_[Vh[m], np.ones(m.sum())]
        W = np.linalg.lstsq(X, Vb[m], rcond=None)[0]
        vp = np.r_[Vh[k], 1.0] @ W
        ang_lin.append(float(np.degrees(np.arccos(np.clip(vp @ Vb[k] / max(np.linalg.norm(vp) * np.linalg.norm(Vb[k]), 1e-9), -1, 1)))))
        sp_err.append(float(abs(np.linalg.norm(vp) - np.linalg.norm(Vb[k]))))
    # the baseline a prior must beat: the mean serve direction (no pose)
    ang_mean = []
    for k in range(n):
        m = np.arange(n) != k
        mb = (Vb[m] / np.linalg.norm(Vb[m], axis=1, keepdims=True)).mean(0)
        mb /= np.linalg.norm(mb)
        ang_mean.append(float(np.degrees(np.arccos(np.clip(mb @ Vb[k] / np.linalg.norm(Vb[k]), -1, 1)))))
    med = lambda x: round(float(np.median(x)), 3)
    return {"n": n, "start_pos_err_m": {"hand_plus_mean_offset_p50": med(pos_err), "hand_alone_p50": med(pos_err0),
                                         "p90": round(float(np.percentile(pos_err, 90)), 3)},
            "direction_err_deg": {"hand_velocity_p50": med(ang), "linear_map_p50": med(ang_lin),
                                  "mean_serve_direction_p50 (no pose)": med(ang_mean)},
            "speed_err_ms_linear_map_p50": med(sp_err),
            "hand_frames_before_start_p50": med([r["frames_before"] for r in rows])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=str(ROOT / "docs" / "research" / "pp_detect_truth.json"))
    a = ap.parse_args(argv)
    import pp_truth_label as T

    rows = [r for run in T.runs_of(a.runs) if (T.OUT / run.name / "truth.json").exists() for r in run_pairs(run)]
    ev = evaluate(rows)
    ev["serves"] = rows
    out = Path(a.out)
    s = json.loads(out.read_text()) if out.exists() else {}
    s["stroke_prior"] = ev
    out.write_text(json.dumps(s, indent=1, default=float))
    print(json.dumps({k: v for k, v in ev.items() if k != "serves"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
