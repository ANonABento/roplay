"""Intent from pose (12-18, pp-anticipate): how early and how well the server's body predicts their shot -- direction
(robot's left / right), depth (short / long) and speed (push / fast) -- on the real 12-16 recordings.

Stages (truth pass 2 = $PP_TRUTH2, default ~/roplay_data/pp_truth2; pose = $PP_ANTICIPATE, default
~/roplay_data/pp_anticipate; the recordings are only read):

  strokes   the server's strokes toward the robot: truth-2 pieces that leave the far half toward the robot, grouped
            per stroke (a serve's own-side bounce splits it); the outcome of each from the truth fit: y where the ball
            reaches the robot's contact line (x = -1.0 m, table frame), its first bounce on the robot's half, its speed
            at the net. -> $PP_ANTICIPATE/strokes.json
  posejobs  pose jobs for both views over WINDOW frames before each stroke's first truth frame (frames pass 1's
            pose.json already has are reused) -> $PP_ANTICIPATE/<run>/pose_jobs.json; then
            ~/.venvs/roplay-pose/bin/python scripts/pp_truth_pose.py $PP_ANTICIPATE/<run>
  score     the server's 3D keypoints (both views, triangulated), the hit = where the ball's flight, extended back in time, meets a wrist in the
            left image (within HIT_PX; the last HIT_SEARCH frames before the first truth frame), the
            features at each time before the hit, and leave-one-stroke-out / leave-one-run-out accuracy vs the
            majority-class baseline and a fixed biomechanics rule (no training). -> docs/research/pp_anticipate_intent.json

    PYTHONPATH=. .venv/bin/python scripts/pp_intent_pose.py strokes
    PYTHONPATH=. .venv/bin/python scripts/pp_intent_pose.py posejobs
    ~/.venvs/roplay-pose/bin/python scripts/pp_truth_pose.py ~/roplay_data/pp_anticipate/2026*
    PYTHONPATH=. .venv/bin/python scripts/pp_intent_pose.py score
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

REC = Path(os.environ.get("PP_RECORDINGS", ROOT / "data" / "robot" / "pp_1215"))
TRUTH2 = Path(os.environ.get("PP_TRUTH2", Path.home() / "roplay_data" / "pp_truth2"))
TRUTH1 = Path(os.environ.get("PP_TRUTH", Path.home() / "roplay_data" / "pp_truth"))
OUT = Path(os.environ.get("PP_ANTICIPATE", Path.home() / "roplay_data" / "pp_anticipate"))
JSON_OUT = ROOT / "docs" / "research" / "pp_anticipate_intent.json"

WINDOW = 36  # frames (~1.2 s at 30 Hz) before a stroke's first truth frame that get pose
AFTER = 2
HIT_SEARCH = 22  # frames before the first truth frame where the hit is searched
HIT_PX = 120.0  # px (left image): the back-extended flight must pass this near a wrist for a hit to count
GROUP_GAP = 15  # frames: incoming pieces this close belong to one stroke
CONTACT_X = -1.0  # m, table frame: the robot's contact line (its end line is -1.37)
Y_SIDE = 0.10  # m: |y| at the contact line under this is "middle" (direction labels: left > +, right < -)
LONG_X = -0.80  # m: a first bounce beyond this (toward the robot's end line) is "long"
FAST_MS = 6.0  # m/s at the net: "fast" (a drive / smash) vs "push"
TAUS = (0, 3, 6, 9, 12, 15, 18)  # frames before the hit the features are read at (0 = at contact)

# COCO-WholeBody body keypoints (RTMW)
NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = 0, 5, 6, 7, 8, 9, 10, 11, 12
HANDS = {L_WR: range(91, 112), R_WR: range(112, 133)}
MIN_KP = 0.3


# ============================================================ strokes
def _incoming(truth) -> List[dict]:
    by: Dict[int, list] = {}
    for f in truth["frames"]:
        if f.get("seg") is not None and f["state"] == "visible":
            by.setdefault(f["seg"], []).append(f)
    out = []
    for s in truth["segments"]:
        fs = by.get(s["k"], [])
        if not s["plausible"] or len(fs) < 4:
            continue
        P = np.array([f["P"] for f in fs])
        # leaves the far half toward the robot; a sane start (a fit with a wild depth -- 3 m past the end line, under
        # the table -- is the far-range depth bias, not a shot)
        if P[0, 0] > 0.3 and P[-1, 0] < P[0, 0] - 0.3 and P[0, 0] < 2.6 and -0.15 < P[0, 2] < 1.3 and abs(P[0, 1]) < 1.0:
            out.append({"k": s["k"], "i0": fs[0]["i"], "i1": fs[-1]["i"], "P": P.tolist(),
                        "t": [f["stamp"] for f in fs], "speed": s["speed"]})
    return out


def _outcome(pieces, fit2) -> dict:
    """y at the contact line, first bounce on the robot's half, speed at the net, from the stroke's last piece's fit
    (drag + bounce model, roplay.rally.ballistics) and its measured frames."""
    from roplay.rally import ballistics as bl

    last = pieces[-1]
    g = fit2["segments"][last["k"]]
    P = np.array(last["P"])
    t = np.array(last["t"])
    # the fit's state at the piece's first frame: p0 / v0 are at t_ref; fly from there
    p0, v0 = np.array(g["p0"], float), np.array(g["v0"], float)
    t0 = t[0] - g["t_ref"] if "t_ref" in g else 0.0
    ts, ps, vs, b = bl.fly(p0, v0, 1.5 + max(0.0, t0), dt=0.002, max_bounces=2)
    # net crossing speed and the contact line
    sp_net = next((float(np.linalg.norm(vs[i])) for i in range(1, len(ps)) if ps[i - 1][0] > 0 >= ps[i][0]), None)
    y_c = next((float(ps[i][1]) for i in range(1, len(ps)) if ps[i - 1][0] > CONTACT_X >= ps[i][0]), None)
    bx = next((float(ps[i][0]) for i in b if ps[i][0] < 0), None)
    if y_c is None:  # never reaches the line in the model: the last measured y, extrapolated linearly
        v = (P[-1] - P[max(0, len(P) - 4)]) / max(t[-1] - t[max(0, len(t) - 4)], 1e-3)
        y_c = float(P[-1][1] + v[1] * (CONTACT_X - P[-1][0]) / v[0]) if v[0] < -0.1 else float(P[-1][1])
    if sp_net is None:
        sp_net = float(np.linalg.norm(v0))
    return {"y_contact": round(y_c, 3), "bounce_x": None if bx is None else round(bx, 3), "speed_net": round(sp_net, 2)}


def strokes(_args) -> int:
    rows = []
    for run in sorted(REC.glob("*_sensors")):
        d = TRUTH2 / run.name
        if not (d / "truth.json").exists():
            continue
        truth = json.loads((d / "truth.json").read_text())
        fit2 = json.loads((d / "fit2.json").read_text())
        inc = sorted(_incoming(truth), key=lambda p: p["i0"])
        groups: List[list] = []
        for p in inc:
            if groups and p["i0"] - groups[-1][-1]["i1"] <= GROUP_GAP:
                groups[-1].append(p)
            else:
                groups.append([p])
        for g in groups:
            o = _outcome(g, fit2)
            rows.append({"run": run.name, "i_first": int(g[0]["i0"]), "i_last": int(g[-1]["i1"]),
                         "pieces": [p["k"] for p in g], "start": np.round(g[0]["P"][0], 3).tolist(), **o})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "strokes.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(r)
    print(f"{len(rows)} strokes")
    return 0


def posejobs(_args) -> int:
    rows = json.loads((OUT / "strokes.json").read_text())
    for run in sorted({r["run"] for r in rows}):
        old = TRUTH1 / run / "pose_jobs.json"
        if not old.exists():
            old = TRUTH2 / run / "pose_jobs.json"
        jobs = json.loads(old.read_text())
        have = set()
        for base in (TRUTH1, TRUTH2):
            pf = base / run / "pose.json"
            if pf.exists() and pf.stat().st_size > 100:
                have |= {(f["i"], f["side"]) for f in json.loads(pf.read_text())["frames"]}
        idx = [json.loads(x) for x in (REC / run / "stereo" / "index.jsonl").read_text().splitlines()]
        want = set()
        for r in rows:
            if r["run"] == run:
                want.update(range(max(0, r["i_first"] - WINDOW), min(len(idx), r["i_first"] + AFTER)))
        frames = [[i, idx[i]["n"], s] for i in sorted(want) for s in ("l", "r") if (i, s) not in have]
        (OUT / run).mkdir(parents=True, exist_ok=True)
        (OUT / run / "pose_jobs.json").write_text(json.dumps({"stereo_dir": str(REC / run / "stereo"),
                                                              "roi": jobs["roi"], "frames": frames}))
        print(f"{run}: {len(frames)} new pose frames ({len(have)} reused)")
    return 0


# ============================================================ eval
def _pose_frames(run: str) -> Dict[tuple, list]:
    out = {}
    for base in (TRUTH1, TRUTH2, OUT):
        pf = base / run / "pose.json"
        if pf.exists() and pf.stat().st_size > 100:
            for f in json.loads(pf.read_text())["frames"]:
                if f["people"]:
                    out[(f["i"], f["side"])] = f["people"]
    return out


def _server(people, roi_c: Optional[np.ndarray]):
    """The server: the most confident person (nearest the last one's box centre when there are two)."""
    if not people:
        return None
    if roi_c is None or len(people) == 1:
        return max(people, key=lambda p: p["score"])
    return min(people, key=lambda p: np.linalg.norm(np.array(p["box"][:2]) / 2 + np.array(p["box"][2:]) / 2 - roi_c))


def _kp(person, j):
    kp = np.array(person["kp"])
    if j in HANDS:
        pts = [kp[j]] + [kp[h] for h in HANDS[j] if kp[h][2] >= MIN_KP]
        pts = np.array([p for p in pts if p[2] >= MIN_KP])
        return None if not len(pts) else pts[:, :2].mean(0)
    return kp[j][:2] if kp[j][2] >= MIN_KP else None


def skeleton(run: str, i0: int, i1: int, cams, pose) -> Dict[int, Dict[int, np.ndarray]]:
    """{frame: {keypoint: table-frame point}} for the server, frames i0..i1."""
    out = {}
    cl = cr = None
    for i in range(i0, i1 + 1):
        pl, pr = _server(pose.get((i, "l")), cl), _server(pose.get((i, "r")), cr)
        if pl is None or pr is None:
            continue
        cl = (np.array(pl["box"][:2]) + np.array(pl["box"][2:])) / 2
        cr = (np.array(pr["box"][:2]) + np.array(pr["box"][2:])) / 2
        pts = {}
        for j in (NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP):
            a, b = _kp(pl, j), _kp(pr, j)
            if a is None or b is None:
                continue
            t = cams.triangulate(a, b)
            if t is not None and 0.5 < t[1] < 8.0:
                pts[j] = t[0]
        if L_SH in pts and R_SH in pts:
            out[i] = pts
    return out


def _smooth_depth(sk):
    """The 6 cm baseline puts ~0.2-0.5 m of depth noise on a 3-4 m keypoint: replace each keypoint's x by the
    shoulders' median x over the window + its 2D-consistent offset is not recoverable, so x-derived features use the
    window median of the body's x (the server stands roughly still) -- lateral (y) and height (z) are the signal."""
    xs = [np.mean([p[0] for p in pts.values()]) for pts in sk.values()]
    return float(np.median(xs)) if xs else float("nan")


def features(sk: Dict[int, dict], i: int, hand: int) -> Optional[np.ndarray]:
    """At frame i (with i-3 for velocities): [hand y - body y, hand z - shoulder z, hand y velocity, hand z velocity,
    shoulder-line yaw (y-z plane proxy: right-left shoulder dy), body y]; table frame (+y = the robot's left)."""
    if i not in sk or hand not in sk[i]:
        return None
    p = sk[i]
    prev = next((sk[k] for k in (i - 3, i - 2, i - 4) if k in sk and hand in sk[k]), None)
    body_y = 0.5 * (p[L_SH][1] + p[R_SH][1])
    sh_z = 0.5 * (p[L_SH][2] + p[R_SH][2])
    hy, hz = p[hand][1] - body_y, p[hand][2] - sh_z
    if prev is not None:
        vy = (p[hand][1] - prev[hand][1]) * 10.0  # per ~0.1 s (3 frames)
        vz = (p[hand][2] - prev[hand][2]) * 10.0
    else:
        vy = vz = 0.0
    sh = p[L_SH] - p[R_SH]  # server's left shoulder minus right (they face -x: their left is the robot's right, -y)
    yaw = float(np.arctan2(sh[0], -sh[1]))  # 0 = square to the table; noisy (x is depth)
    return np.array([hy, hz, vy, vz, yaw, body_y])


FEATS = ["hand_y_rel", "hand_z_rel", "hand_vy", "hand_vz", "shoulder_yaw", "body_y"]


def back_flight(p0, v0, t_back: float, dt: float = 0.002):
    """The ball's path BACKWARD in time from (p0, v0) for t_back s (drag + gravity integrated with -dt; a table
    contact on the way back is un-bounced: v_before = (vx / KXY, vy / KXY, -vz / KZ)). [(t <= 0, p)]."""
    from roplay.rally import ballistics as bl

    p, v = np.array(p0, float), np.array(v0, float)
    out, t = [(0.0, p.copy())], 0.0
    while t > -t_back:
        v = v - bl.accel(v) * dt
        p = p - v * dt
        t -= dt
        if p[2] < bl.BALL_R and v[2] > 0 and bl.over_table(p):  # going back in time it came down onto the table here
            p[2] = bl.BALL_R
            v = np.array([v[0] / bl.KXY, v[1] / bl.KXY, -v[2] / bl.KZ])
        out.append((t, p.copy()))
    return out


def _hit(r, sk, pose, cams, stamps, fit2) -> tuple:
    """(hit frame, hand keypoint, px): where the ball's flight, extended back in time from its first truth piece,
    passes nearest a wrist in the left image (the bat meets the ball at the hand + ~15 cm of blade: ~50 px at 3 m).
    Searched over the HIT_SEARCH frames before the first truth frame."""
    g = fit2["segments"][r["pieces"][0]]
    t_ref = g.get("t_ref", stamps[r["i_first"]])
    path = back_flight(g["p0"], g["v0"], 1.0)
    ts = np.array([t for t, _ in path]) + t_ref
    P = np.array([p for _, p in path])
    best = None
    cl = None
    for i in range(r["i_first"] - HIT_SEARCH, r["i_first"] + 1):
        if i < 0 or i >= len(stamps):
            continue
        k = int(np.argmin(np.abs(ts - stamps[i])))
        if abs(ts[k] - stamps[i]) > 0.01:
            continue
        uv = cams.project(0, P[k])[0]
        if not np.isfinite(uv).all():
            continue
        pl = _server(pose.get((i, "l")), cl)
        if pl is None:
            continue
        cl = (np.array(pl["box"][:2]) + np.array(pl["box"][2:])) / 2
        for hand in (L_WR, R_WR):
            h = _kp(pl, hand)
            if h is None:
                continue
            d = float(np.linalg.norm(h - uv))
            if best is None or d < best[0]:
                best = (d, i, hand)
    return (best[1], best[2], best[0]) if best else (None, None, None)


def labels(r) -> Dict[str, Optional[int]]:
    y = r["y_contact"]
    d = 1 if y > Y_SIDE else (-1 if y < -Y_SIDE else 0)
    return {"dir": d, "long": None if r["bounce_x"] is None else int(r["bounce_x"] < LONG_X),
            "fast": int(r["speed_net"] >= FAST_MS)}


def _loo(X: np.ndarray, y: np.ndarray, groups: np.ndarray, cols) -> dict:
    """Leave-one-group-out nearest-centroid (standardised on the training fold) on columns `cols`; majority
    baseline on the same folds."""
    ok_m = ok_b = n = 0
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        if len(np.unique(y[tr])) < 2:
            maj = y[tr][0]
            ok_m += int((y[te] == maj).sum())
            ok_b += int((y[te] == maj).sum())
            n += int(te.sum())
            continue
        mu, sd = X[tr][:, cols].mean(0), X[tr][:, cols].std(0) + 1e-6
        Z = (X[:, cols] - mu) / sd
        cls = np.unique(y[tr])
        C = np.array([Z[tr][y[tr] == c].mean(0) for c in cls])
        pred = cls[np.argmin(((Z[te][:, None, :] - C[None]) ** 2).sum(-1), 1)]
        vals, cnt = np.unique(y[tr], return_counts=True)
        maj = vals[np.argmax(cnt)]
        ok_m += int((pred == y[te]).sum())
        ok_b += int((y[te] == maj).sum())
        n += int(te.sum())
    return {"n": n, "acc": round(ok_m / max(n, 1), 3), "majority_acc": round(ok_b / max(n, 1), 3)}


def _rule_dir(f) -> int:
    """No training: the hand's lateral swing toward contact says the side (a forehand pulled across the body goes
    cross-court; the hand moving to the robot's right / left at the hit sends it there), else its side of the body."""
    s = f[2] if abs(f[2]) > 0.15 else f[0]
    return 1 if s > 0.05 else (-1 if s < -0.05 else 0)


def evaluate(_args) -> int:
    import pp_truth_label as T

    rows = json.loads((OUT / "strokes.json").read_text())
    per = []
    for r in rows:
        run = REC / r["run"]
        pose = _pose_frames(r["run"])
        rig, Th = T.geometry(run)
        cams = T.Cams(rig, Th)
        sk = skeleton(r["run"], r["i_first"] - WINDOW, r["i_first"] + AFTER, cams, pose)
        truth = json.loads((TRUTH2 / r["run"] / "truth.json").read_text())
        fit2 = json.loads((TRUTH2 / r["run"] / "fit2.json").read_text())
        stamps = np.array([f["stamp"] for f in truth["frames"]])
        hit, hand, px = _hit(r, sk, pose, cams, stamps, fit2)
        if px is not None and px > HIT_PX:  # the flight never comes near a hand: no hit found (a toss, a bad fit)
            hit = hand = None
        lab = labels(r)
        row = {**r, **lab, "pose_frames": len(sk), "hit": hit, "hand_at_hit": {L_WR: "left", R_WR: "right"}.get(hand),
               "hit_before_first_truth": None if hit is None else r["i_first"] - hit,
               "ball_hand_px": None if px is None else round(px, 1), "feat": {}, "_sk": sk}
        per.append(row)
    # the bat hand: a serve's back-extended flight passes the toss hand too, so the hand nearest the ball at the hit
    # flips; each recording has one server -> the hand found most often in that run is the bat hand
    for run in {p["run"] for p in per}:
        hs = [p["hand_at_hit"] for p in per if p["run"] == run and p["hand_at_hit"]]
        bat = max(set(hs), key=hs.count) if hs else None
        for p in per:
            if p["run"] == run:
                p["hand"] = bat
                if p["hit"] is not None and bat is not None:
                    for tau in TAUS:
                        f = features(p["_sk"], p["hit"] - tau, L_WR if bat == "left" else R_WR)
                        if f is not None:
                            p["feat"][tau] = np.round(f, 4).tolist()
    for p in per:
        p.pop("_sk")
    usable = [p for p in per if p["hit"] is not None]
    res = {"strokes": len(per), "with_pose_and_hit": len(usable), "by_tau": {}, "label_counts": {},
           "note": "majority_acc in the folds is the leave-one-out majority (it can sit below the class share when "
                   "classes are balanced); class_share is the plain largest-class rate"}
    for k in ("dir", "long", "fast"):
        vals = [p[k] for p in per if p[k] is not None]
        res["label_counts"][k] = {str(v): vals.count(v) for v in sorted(set(vals))}
    for tau in TAUS:
        S = [p for p in usable if str(tau) in {str(k) for k in p["feat"]}]
        if len(S) < 4:
            res["by_tau"][tau] = {"n": len(S)}
            continue
        X = np.array([p["feat"][tau] for p in S])
        g_one = np.arange(len(S))
        g_run = np.array([hash(p["run"]) % 10007 for p in S])
        out = {"n": len(S)}
        for k, cols in (("dir", [0, 2, 4]), ("long", [1, 3]), ("fast", [2, 3])):
            m = np.array([p[k] is not None for p in S])
            if m.sum() < 4:
                continue
            y = np.array([p[k] for p in S])[m].astype(int)
            vals, cnt = np.unique(y, return_counts=True)
            out[k] = {"leave_one_stroke_out": _loo(X[m], y, g_one[m], cols),
                      "leave_one_run_out": _loo(X[m], y, g_run[m], cols),
                      "class_share": round(float(cnt.max() / cnt.sum()), 3)}
            if k == "dir":
                pr = np.array([_rule_dir(f) for f in X[m]])
                out[k]["rule_no_training_acc"] = round(float((pr == y).mean()), 3)
                out[k]["rule_sign_acc_on_sided"] = round(float(((np.sign(pr) == np.sign(y)) & (y != 0)).sum()
                                                               / max(1, (y != 0).sum())), 3)
        res["by_tau"][tau] = out
    res["per_stroke"] = [{k: v for k, v in p.items()} for p in per]
    JSON_OUT.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "per_stroke"}, indent=1, default=float))
    for p in per:
        print(p["run"][9:15], p["i_first"], "hit", p["hit"], p["hand_at_hit"], p["hand"], "lead", p["hit_before_first_truth"],
              "y", p["y_contact"], "bx", p["bounce_x"], "v", p["speed_net"], "pose", p["pose_frames"])
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["strokes", "posejobs", "score"])
    a = ap.parse_args(argv)
    return {"strokes": strokes, "posejobs": posejobs, "score": evaluate}[a.stage](a)


if __name__ == "__main__":
    raise SystemExit(main())
