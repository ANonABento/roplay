"""Offline ball TRUTH for the real head-stereo recordings (12-18, pp10-detect): slow, heavy, independent of the live
tracker's colour rules. Per run (`play_rally_robot.py sensors` -> <run>/stereo/ pairs + table.json + joints.json):

  cands   both views, every pair, 1/2-scale decode: a LOOSE ball-colour rule (wider than the live tracker's) AND
          motion against BOTH neighbouring frames (a flying ball changes the pixels before and after it); blobs kept
          with their colour / size / shape. Nothing about stereo, the table or tracks yet.
  tracks  per view, blobs linked into smooth 2D tracks (constant-acceleration prediction, gaps up to 4 frames);
          left and right tracks paired by time overlap and epipolar consistency (the robot's 8-term lens, TF
          baseline + its stored right yaw -- the same geometry the robot uses; the scorecard measures detection, not
          the calibration).
  fit     per paired track, split at bounces / hits (2D velocity reversals), each segment a ballistic flight with
          drag (roplay.rally.ballistics) fitted to the RAYS of both cameras (reprojection error, Huber), with one
          left/right exposure offset per run (the head cameras run free: 12-17 up to ~15 ms). The fit gives the ball
          in every frame of the segment -- also where the colour rule missed it -- in 3D and in both images.
  sam     SAM3 ("ping pong ball", facebook/sam3, local weights, MPS) on crops around the fitted ball in each
          segment frame (+- a few frames), 3x3 crops per call (native pixels: the ball is 6-40 px), and on whole
          frames sampled every --sam-every pairs (balls the colour rule never saw: the truth's own recall check).
  label   per pair: state in {visible, occluded, none}, the ball's left / right pixel and table-frame 3D (from the
          fit), the evidence (colour blob, SAM score, fit residual) and a confidence in [0, 1]; frames the fit
          disagrees with (a SAM / colour ball off the fit, or a fit through nothing) are flagged. The lowest-confidence
          frames go to a review sheet (montages + list) for a person to check.

    PYTHONPATH=. .venv/bin/python scripts/pp_truth_label.py cands data/robot/pp_1215/*_sensors --workers 3
    PYTHONPATH=. .venv/bin/python scripts/pp_truth_label.py fit   data/robot/pp_1215/*_sensors
    ~/.venvs/roplay-sam3/bin/python scripts/pp_truth_label.py sam data/robot/pp_1215/*_sensors   (no repo imports)
    PYTHONPATH=. .venv/bin/python scripts/pp_truth_label.py label data/robot/pp_1215/*_sensors
    PYTHONPATH=. .venv/bin/python scripts/pp_truth_label.py review data/robot/pp_1215/*_sensors

Output: $PP_TRUTH (default ~/roplay_data/pp_truth)/<run>/{cands.npz, tracks.json, fit.json, sam.json, truth.json}
and <PP_TRUTH>/review/ (the sheet). The recordings are only read.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = Path(os.environ.get("PP_TRUTH", Path.home() / "roplay_data" / "pp_truth"))
# the robot's 8-term GDK lens for the head stereo (12-17 check; TF extrinsics). StereoRig.from_calib applies robot 1's
# stored TF baseline + right yaw (configs/robots/agibot_g2_omnipicker_stereo_baseline.yaml) as the robot does.
CALIB = Path(os.environ.get("PP_TRUTH_CALIB", ROOT / "docs" / "research" / "pp_detect_truth_calib.json"))

# --- cands: the loose rule (1/2-scale pixels) ---
L_VAL = 40  # r
L_SAT = 0.16  # (r - b) / r   (live: 0.33; skin ~0.27: allowed here, motion + tracks sort it out)
L_HUE = (0.15, 0.97)  # (g - b) / (r - b)   (live: 0.45-0.75)
L_DIFF = 10  # grey change vs BOTH neighbours (a still thing changes neither)
L_AREA = (2, 4000)
L_MAX = 300  # blobs kept per view and frame (largest colour-weighted first)

# --- tracks ---
GATE_PX = 18.0  # full-res px around the prediction (+ 0.6 x the image speed)
MAX_MISS = 4
MIN_DETS = 6
MIN_PATH = 60.0  # full-res px travelled
EPI_PX = 60.0  # left/right track pairing: median epipolar gap (full res, before the exposure-offset fit)

# --- fit ---
FIT_HUBER_PX = 2.0
SEG_MIN = 4
FIT_BAD_PX = 4.0  # an observation this far off its segment's fit is flagged
OUTLIER_PX = 6.0  # px: dropped from a segment's fit (twice at most), then the segment refitted


def runs_of(paths) -> List[Path]:
    return [Path(p) for p in paths if (Path(p) / "stereo" / "index.jsonl").exists()]


def index(run: Path) -> List[dict]:
    return [json.loads(x) for x in (run / "stereo" / "index.jsonl").read_text().splitlines()]


# ============================================================ cands
def _blobs(img, g_prev, g_next):
    import cv2

    rgb = img[:, :, ::-1].astype(np.int16)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    rb = r - b
    m = (r > L_VAL) & (g <= r + 4) & (b <= g + 4) & (rb * 100 > L_SAT * 100 * np.maximum(r, 1)) & \
        ((g - b) * 100 >= L_HUE[0] * 100 * rb) & ((g - b) * 100 <= L_HUE[1] * 100 * rb)
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.int16)
    mot = np.ones_like(m)
    if g_prev is not None:
        mot &= np.abs(grey - g_prev) > L_DIFF
    if g_next is not None:
        mot &= np.abs(grey - g_next) > L_DIFF
    m &= mot
    m = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for k in range(1, n):
        a = int(st[k, cv2.CC_STAT_AREA])
        if not L_AREA[0] <= a <= L_AREA[1]:
            continue
        w, h = int(st[k, cv2.CC_STAT_WIDTH]), int(st[k, cv2.CC_STAT_HEIGHT])
        x0, y0 = int(st[k, cv2.CC_STAT_LEFT]), int(st[k, cv2.CC_STAT_TOP])
        sub = lab[y0:y0 + h, x0:x0 + w] == k
        px = rgb[y0:y0 + h, x0:x0 + w][sub]
        mr, mg, mb = px.mean(0)
        hue = (mg - mb) / max(mr - mb, 1)
        sat = (mr - mb) / max(mr, 1)
        fill = a / max(w * h, 1)
        # (u, v) full res, radius full res, area, hue, sat, val, fill, elongation
        out.append([2 * cen[k, 0] + 0.5, 2 * cen[k, 1] + 0.5, 2 * math.sqrt(a / math.pi), a, hue, sat, mr, fill,
                    max(w, h) / max(1, min(w, h))])
    out.sort(key=lambda x: -x[3] * (0.5 + min(1.0, abs(x[4] - 0.6) < 0.25)))
    return out[:L_MAX]


def cands_run(run: Path) -> str:
    import cv2

    o = OUT / run.name
    o.mkdir(parents=True, exist_ok=True)
    f = o / "cands.npz"
    if f.exists():
        return f"{run.name}: cached"
    idx = index(run)
    res = {"l": [], "r": []}
    for side in ("l", "r"):
        dec = lambda i: cv2.imread(str(run / "stereo" / f"{idx[i]['n']:06d}_{side}.jpg"), cv2.IMREAD_REDUCED_COLOR_2)
        grey = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.int16)
        prev_img, cur = None, dec(0)
        for i in range(len(idx)):
            nxt = dec(i + 1) if i + 1 < len(idx) else None
            bl = _blobs(cur, grey(prev_img) if prev_img is not None else None, grey(nxt) if nxt is not None else None)
            res[side].extend([[i] + b for b in bl])
            prev_img, cur = cur, nxt
    np.savez_compressed(f, l=np.array(res["l"], float).reshape(-1, 10), r=np.array(res["r"], float).reshape(-1, 10),
                        stamps=np.array([r["stamp"] for r in idx]), n=len(idx))
    return f"{run.name}: {len(idx)} pairs, blobs l {len(res['l'])} r {len(res['r'])}"


# ============================================================ geometry
def geometry(run: Path):
    """(rig, T_head_table) as the robot's tracker would have them for this run."""
    from roplay.rally.geometry import TableFrame
    from roplay.rally.robot_rig import head_pose_table
    from roplay.rally.stereo import StereoRig

    tb = json.loads((run / "table.json").read_text())
    joints = json.loads((run / "joints.json").read_text())
    T = head_pose_table(joints, TableFrame(np.array(tb["R"]), np.array(tb["t"])))
    rig = StereoRig.from_calib(json.loads(CALIB.read_text()))
    return rig, T


class Cams:
    """Both cameras in the table frame: project table points, rays from pixels."""

    def __init__(self, rig, T):
        self.rig = rig
        self.T_cam = [T @ rig.left.T_head, T @ rig.right.T_head]  # camera -> table
        self.T_inv = [np.linalg.inv(x) for x in self.T_cam]
        self.cam = [rig.left, rig.right]

    def project(self, side: int, P: np.ndarray) -> np.ndarray:
        P = np.atleast_2d(P)
        pc = (self.T_inv[side][:3, :3] @ P.T).T + self.T_inv[side][:3, 3]
        uv = self.cam[side].project(pc)
        uv[pc[:, 2] <= 0.05] = np.nan
        return uv

    def ray(self, side: int, uv) -> Tuple[np.ndarray, np.ndarray]:
        d = self.cam[side].ray(np.asarray(uv, float))
        return self.T_cam[side][:3, 3].copy(), self.T_cam[side][:3, :3] @ d

    def triangulate(self, uvl, uvr):
        o1, d1 = self.ray(0, uvl)
        o2, d2 = self.ray(1, uvr)
        w = o1 - o2
        a, b, c, d, e = d1 @ d1, d1 @ d2, d2 @ d2, d1 @ w, d2 @ w
        den = a * c - b * b
        if abs(den) < 1e-12:
            return None
        s, t = (b * e - c * d) / den, (a * e - b * d) / den
        p = 0.5 * (o1 + s * d1 + o2 + t * d2)
        return p, s


# ============================================================ tracks
def link2d(dets: np.ndarray, n: int, keep: Optional[np.ndarray] = None) -> List[dict]:
    """dets rows [i, u, v, r, area, hue, sat, val, fill, elong] -> 2D tracks {"rows": [det row index]}."""
    by = [[] for _ in range(n)]
    for k, d in enumerate(dets):
        if keep is None or keep[k]:
            by[int(d[0])].append(k)
    active, done = [], []
    for i in range(n):
        used = set()
        # longest tracks pick first
        for t in sorted(active, key=lambda t: -len(t["rows"])):
            rows = t["rows"]
            P = dets[rows[-3:], :3]
            k = i - P[-1, 0]
            if len(P) >= 3:
                tt = P[:, 0] - P[-1, 0]
                A = np.c_[np.ones(len(tt)), tt, tt * tt]
                c = np.linalg.lstsq(A, P[:, 1:3], rcond=None)[0]
                pu, pv = c[0] + c[1] * k + c[2] * k * k
                sp = float(np.hypot(*c[1]))
            elif len(P) == 2:
                vel = (P[1, 1:3] - P[0, 1:3]) / (P[1, 0] - P[0, 0])
                pu, pv = P[1, 1:3] + vel * k
                sp = float(np.hypot(*vel))
            else:
                pu, pv = P[-1, 1:3]
                sp = 60.0  # first link: allow a fast ball
            gate = GATE_PX + 0.6 * sp * k + (2.0 * sp if len(P) == 1 else 0.0)
            best, bd = None, gate
            for j in by[i]:
                if j in used:
                    continue
                dd = math.hypot(dets[j, 1] - pu, dets[j, 2] - pv)
                if dd < bd:
                    best, bd = j, dd
            if best is not None:
                used.add(best)
                rows.append(best)
        for t in [t for t in active if i - dets[t["rows"][-1], 0] > MAX_MISS]:
            active.remove(t)
            done.append(t)
        for j in by[i]:
            if j not in used:
                active.append({"rows": [j]})
    done += active
    out = []
    for t in done:
        P = dets[t["rows"], :3]
        if len(P) < MIN_DETS:
            continue
        path = float(np.sum(np.hypot(*np.diff(P[:, 1:3], axis=0).T)))
        if path < MIN_PATH:
            continue
        out.append({"rows": [int(r) for r in t["rows"]], "i0": int(P[0, 0]), "i1": int(P[-1, 0]), "path_px": round(path, 1)})
    return out


HOT_CELL_PX = 24  # full-res cells: a cell with a blob in more than HOT_SHARE of the frames is scenery (edges that
HOT_SHARE = 0.04  # flicker under JPEG / vibration), not a flight


def drop_hot(D: np.ndarray, n: int) -> np.ndarray:
    """A keep-mask over D's rows: False in hot cells."""
    if not len(D):
        return np.zeros(0, bool)
    cu, cv = (D[:, 1] // HOT_CELL_PX).astype(int), (D[:, 2] // HOT_CELL_PX).astype(int)
    key = cu * 1000 + cv
    fr = {}
    for k, i in zip(key, D[:, 0].astype(int)):
        fr.setdefault(k, set()).add(i)
    hot = {k for k, s in fr.items() if len(s) > HOT_SHARE * n}
    return np.array([k not in hot for k in key])


def tracks_run(run: Path) -> dict:
    z = np.load(OUT / run.name / "cands.npz")
    n = int(z["n"])
    L, R = z["l"], z["r"]
    tl, tr = link2d(L, n, drop_hot(L, n)), link2d(R, n, drop_hot(R, n))
    rig, T = geometry(run)
    cams = Cams(rig, T)
    pairs = []
    for a, ta in enumerate(tl):
        ra = {int(L[k, 0]): k for k in ta["rows"]}
        best = None
        for b, tb in enumerate(tr):
            rb = {int(R[k, 0]): k for k in tb["rows"]}
            common = sorted(set(ra) & set(rb))
            if len(common) < 3:
                continue
            gaps, zs = [], []
            for i in common:
                ul, ur = L[ra[i], 1:3], R[rb[i], 1:3]
                tri = cams.triangulate(ul, ur)
                if tri is None:
                    continue
                p, s = tri
                if s <= 0.2 or s > 8.0:
                    gaps.append(1e3)
                    continue
                uvr = cams.project(1, p)[0]
                uvl = cams.project(0, p)[0]
                gaps.append(float(np.hypot(*(uvr - ur)) + np.hypot(*(uvl - ul))))
                zs.append(s)
            if not gaps:
                continue
            g = float(np.median(gaps))
            if g < EPI_PX and (best is None or (len(common), -g) > (best[1], -best[2])):
                best = (b, len(common), g)
        if best is not None:
            pairs.append({"l": a, "r": best[0], "common": best[1], "epi_px": round(best[2], 1)})
    # one right track per left track and vice versa (most overlap wins)
    used_r, keep = set(), []
    for p in sorted(pairs, key=lambda p: (-p["common"], p["epi_px"])):
        if p["r"] in used_r:
            continue
        used_r.add(p["r"])
        keep.append(p)
    out = {"n": n, "left": tl, "right": tr, "pairs": sorted(keep, key=lambda p: tl[p["l"]]["i0"])}
    (OUT / run.name / "tracks.json").write_text(json.dumps(out))
    return out


# ============================================================ fit
def _fly_numba():
    from numba import njit

    from roplay.rally.ballistics import DRAG_K, G

    @njit(cache=True)
    def fly(p0, v0, ts, sign):
        """Positions at times sign * ts (ts >= 0 sorted ascending) of a ball at (p0, v0) at t=0: gravity + quadratic
        drag, RK2 at 1 ms; sign -1 integrates backwards (y(s) = x(-s): y'' = a(-y'))."""
        out = np.empty((ts.shape[0], 3))
        p = p0.copy()
        v = v0.copy() * sign
        t = 0.0
        dt = 0.001
        for j in range(ts.shape[0]):
            while t + dt <= ts[j]:
                for _ in range(1):
                    w = v * sign
                    sp = np.sqrt(w[0] ** 2 + w[1] ** 2 + w[2] ** 2)
                    a = -DRAG_K * sp * w
                    a[2] -= G
                    vm = v + 0.5 * dt * a
                    w = vm * sign
                    sp = np.sqrt(w[0] ** 2 + w[1] ** 2 + w[2] ** 2)
                    a2 = -DRAG_K * sp * w
                    a2[2] -= G
                    p = p + dt * vm
                    v = v + dt * a2
                t += dt
            out[j] = p + (ts[j] - t) * v
        return out

    return fly


_FLY = None


def fly_signed(p0, v0, ts):
    """The ball at times ts (either side of 0) from (p0, v0) at t=0 (roplay.rally.ballistics' gravity + drag)."""
    global _FLY
    if _FLY is None:
        _FLY = _fly_numba()
    ts = np.asarray(ts, float)
    out = np.empty((len(ts), 3))
    p0, v0 = np.asarray(p0, float), np.asarray(v0, float)
    for sign, sel in ((1.0, ts >= 0), (-1.0, ts < 0)):
        if sel.any():
            tt = np.abs(ts[sel])
            o = np.argsort(tt)
            r = _FLY(p0, v0, tt[o], sign)
            res = np.empty_like(r)
            res[o] = r
            out[sel] = res
    return out


def fit_segment(cams, obs_l, obs_r, offset: float, p_init=None, v_init=None):
    """obs_*: [(t, u, v)] (t: the pair stamp; the right camera's exposure is at t + offset). -> (p0, v0, t_ref, rms_px,
    per-obs residuals) with the state at t_ref (the segment's middle)."""
    from scipy.optimize import least_squares

    tl = np.array([o[0] for o in obs_l]) if obs_l else np.zeros(0)
    tr_ = np.array([o[0] for o in obs_r]) + offset if obs_r else np.zeros(0)
    allt = np.concatenate([tl, tr_])
    t_ref = float(np.median(allt))
    UL = np.array([o[1:3] for o in obs_l]).reshape(-1, 2)
    UR = np.array([o[1:3] for o in obs_r]).reshape(-1, 2)

    def resid(x):
        P_l = fly_signed(x[:3], x[3:], tl - t_ref) if len(tl) else np.zeros((0, 3))
        P_r = fly_signed(x[:3], x[3:], tr_ - t_ref) if len(tr_) else np.zeros((0, 3))
        el = (cams.project(0, P_l) - UL).ravel() if len(tl) else np.zeros(0)
        er = (cams.project(1, P_r) - UR).ravel() if len(tr_) else np.zeros(0)
        e = np.concatenate([el, er])
        return np.nan_to_num(e, nan=500.0)

    x0 = np.concatenate([p_init, v_init])
    sol = least_squares(resid, x0, loss="huber", f_scale=FIT_HUBER_PX, max_nfev=200, x_scale=[0.1] * 3 + [1.0] * 3)
    e = resid(sol.x).reshape(-1, 2)
    d = np.hypot(e[:, 0], e[:, 1])
    return sol.x[:3], sol.x[3:], t_ref, float(np.sqrt(np.mean(np.minimum(d, 20) ** 2))), d


def _split(uv: np.ndarray, ii: np.ndarray) -> List[Tuple[int, int]]:
    """Index ranges of a 2D track between velocity reversals in v (bounce: the image's vertical motion turns) or u
    (a hit / reversal). uv: (k, 2), ii: frame indices."""
    if len(ii) < 2 * SEG_MIN:
        return [(0, len(ii))]
    dv = np.diff(uv, axis=0) / np.maximum(np.diff(ii), 1)[:, None]
    cuts = [0]
    for k in range(1, len(dv)):
        a, b = dv[k - 1], dv[k]
        turn_v = a[1] > 2 and b[1] < -2  # down the image then up: a bounce (or a hit)
        rev = np.dot(a, b) < -0.2 * np.linalg.norm(a) * np.linalg.norm(b) and np.linalg.norm(a) > 3
        if (turn_v or rev) and k + 1 - cuts[-1] >= SEG_MIN:
            cuts.append(k + 1)
    cuts.append(len(ii))
    segs = [(a, b) for a, b in zip(cuts, cuts[1:])]
    merged = []
    for s in segs:
        if merged and s[1] - s[0] < SEG_MIN:
            merged[-1] = (merged[-1][0], s[1])
        else:
            merged.append(s)
    return merged


def _moves_like_a_ball(cams, dl, dr, stamps) -> bool:
    """A cheap pre-check before the fit: the pair's triangulated points (same-stamp blobs) move (>= 0.15 m/s: a rolling ball too)
    and stay in the room (a person's arm / face moves slower; mispaired tracks triangulate far away)."""
    rmap = {int(d[0]): d for d in dr}
    P, ts = [], []
    for d in dl:
        q = rmap.get(int(d[0]))
        if q is None:
            continue
        t = cams.triangulate(d[1:3], q[1:3])
        if t is None or not 0.3 < t[1] < 8.0:
            continue
        P.append(t[0])
        ts.append(stamps[int(d[0])])
    if len(P) < 3:
        return False
    P, ts = np.array(P), np.array(ts)
    inside = (np.abs(P[:, 0]) < 4.5) & (np.abs(P[:, 1]) < 3.0) & (P[:, 2] > -0.9) & (P[:, 2] < 2.6)
    if inside.mean() < 0.6:
        return False
    v = np.linalg.norm(np.diff(P, axis=0), axis=1) / np.maximum(np.diff(ts), 1e-3)
    return bool(np.median(v) >= 0.15)


def fit_run(run: Path, offsets=(-0.015, -0.01, 0.0, 0.01, 0.015)) -> dict:
    z = np.load(OUT / run.name / "cands.npz")
    stamps = z["stamps"]
    L, R = z["l"], z["r"]
    tk = json.loads((OUT / run.name / "tracks.json").read_text())
    rig, T = geometry(run)
    cams = Cams(rig, T)
    segs_in = []
    for p in tk["pairs"]:
        rl = tk["left"][p["l"]]["rows"]
        rr = tk["right"][p["r"]]["rows"]
        dl, dr = L[rl], R[rr]
        ii = dl[:, 0].astype(int)
        if not _moves_like_a_ball(cams, dl, dr, stamps):
            continue
        for a, b in _split(dl[:, 1:3], ii):
            i0, i1 = ii[a], ii[b - 1]
            ol = [(stamps[int(d[0])], d[1], d[2]) for d in dl[a:b]]
            orr = [(stamps[int(d[0])], d[1], d[2]) for d in dr if i0 <= d[0] <= i1]
            if len(ol) < SEG_MIN or len(orr) < 2:
                continue
            segs_in.append({"pair": p, "i0": int(i0), "i1": int(i1), "ol": ol, "or": orr,
                            "rows_l": [int(r) for r in rl[a:b]], "rows_r": [int(r) for r in rr if i0 <= R[r, 0] <= i1]})

    def init(sg):
        tri = []
        dr = {round(o[0], 6): o for o in sg["or"]}
        for o in sg["ol"]:
            q = dr.get(round(o[0], 6))
            if q is not None:
                t = cams.triangulate(o[1:3], q[1:3])
                if t is not None and 0.2 < t[1] < 8:
                    tri.append((o[0], t[0]))
        if len(tri) < 2:
            return None
        ts = np.array([x[0] for x in tri])
        P = np.array([x[1] for x in tri])
        t_ref = float(np.median(np.concatenate([[o[0] for o in sg["ol"]], [o[0] for o in sg["or"]]])))
        A = np.c_[np.ones(len(ts)), ts - t_ref]
        c = np.linalg.lstsq(A, P + 0.5 * np.outer((ts - t_ref) ** 2, [0, 0, 9.81]), rcond=None)[0]
        return c[0], c[1]

    # the run's left/right exposure offset: the one that fits the best ball flights best (segments that already fit a
    # fast flight well at 0 offset: a person's arm or a shirt logo would choose it otherwise)
    good = []
    for sg in segs_in:
        ini = init(sg)
        if ini is None:
            continue
        p0, v0, _, rms, _ = fit_segment(cams, sg["ol"], sg["or"], 0.0, *ini)
        if rms < 8.0 and np.linalg.norm(v0) > 1.5:
            good.append((len(sg["ol"]) + len(sg["or"]), sg, ini))
    longest = [g[1:] for g in sorted(good, key=lambda g: -g[0])[:8]]
    score = {}
    for off in offsets:
        score[off] = sum(fit_segment(cams, sg["ol"], sg["or"], off, *ini)[3] for sg, ini in longest)
    off = min(score, key=score.get) if longest else 0.0
    if longest:
        for o2 in (off - 0.005, off + 0.005):
            score[round(o2, 4)] = sum(fit_segment(cams, sg["ol"], sg["or"], o2, *ini)[3] for sg, ini in longest)
        off = min(score, key=score.get)
    segs = []
    for sg in segs_in:
        ini = init(sg)
        if ini is None:
            continue
        p0, v0, t_ref, rms, d = fit_segment(cams, sg["ol"], sg["or"], off, *ini)
        nl = len(sg["ol"])
        # robust: blobs far off the flight (a hand, the paddle, a neighbour picked up by the 2D linking) are dropped
        # and the flight refitted on the rest (twice at most); dropped blobs keep a large residual
        keep_l, keep_r = np.ones(nl, bool), np.ones(len(sg["or"]), bool)
        for _ in range(2):
            bad = d > OUTLIER_PX
            kl, kr = keep_l.copy(), keep_r.copy()
            kl[np.flatnonzero(keep_l)[bad[:keep_l.sum()]]] = False
            kr[np.flatnonzero(keep_r)[bad[keep_l.sum():]]] = False
            if (kl == keep_l).all() and (kr == keep_r).all() or kl.sum() < SEG_MIN - 1 or kr.sum() < 2:
                break
            keep_l, keep_r = kl, kr
            ol = [o for o, k in zip(sg["ol"], keep_l) if k]
            orr = [o for o, k in zip(sg["or"], keep_r) if k]
            p0, v0, t_ref, rms, d = fit_segment(cams, ol, orr, off, p0, v0 + 0.0)
            p0 = p0  # (the state at the new t_ref)
        # every blob's residual against the final flight
        tl = np.array([o[0] for o in sg["ol"]])
        trr = np.array([o[0] for o in sg["or"]]) + off
        dl = np.hypot(*(cams.project(0, fly_signed(p0, v0, tl - t_ref)) - np.array([o[1:3] for o in sg["ol"]])).T)
        dr = np.hypot(*(cams.project(1, fly_signed(p0, v0, trr - t_ref)) - np.array([o[1:3] for o in sg["or"]])).T)
        d = np.nan_to_num(np.concatenate([dl, dr]), nan=999.0)
        segs.append({"i0": sg["i0"], "i1": sg["i1"], "t_ref": t_ref, "p0": p0.tolist(), "v0": v0.tolist(),
                     "rms_px": round(rms, 2), "n_l": int(keep_l.sum()), "n_r": int(keep_r.sum()),
                     "dropped": int((~keep_l).sum() + (~keep_r).sum()),
                     "bad_l": [int(k) for k in range(nl) if d[k] > FIT_BAD_PX],
                     "resid_l": np.round(d[:nl], 2).tolist(), "resid_r": np.round(d[nl:], 2).tolist(),
                     "rows_l": sg["rows_l"], "rows_r": sg["rows_r"], "pair_epi_px": sg["pair"]["epi_px"],
                     "speed": round(float(np.linalg.norm(v0)), 2)})
    out = {"run": run.name, "offset_s": off, "offset_scores": {str(k): round(v, 2) for k, v in score.items()},
           "segments": segs}
    (OUT / run.name / "fit.json").write_text(json.dumps(out))
    return out


# ============================================================ plausible flights, predictions, SAM jobs
SEG_MAX_RMS = 6.0  # px: a 'flight' the ballistic model can't follow this well is not a ball (an arm, a shirt logo)
SEG_SPEED = (0.8, 30.0)  # m/s
SEG_MIN_L = 5
SLOW_MAX_RMS = 3.0  # px: the fit a slow segment needs (a hand moves smoothly too: SAM decides)
SLOW_SAM_SHARE = 0.5
EXT_FRAMES = 6  # frames before / after a segment checked by SAM (the colour rule's late start / early end)
SAM_EVERY = 12  # whole-frame SAM sample: every this many pairs (left)
IMG_W, IMG_H = 1920, 1536


def _np(o):
    return o.item() if hasattr(o, "item") else str(o)


def plausible(s: dict) -> bool:
    """A segment the truth keeps: a ballistic fit this good, in the room. Slow segments (a ball rolling / bouncing low on
    the table, a juggle's top, a toss) are kept as candidates too, with a tighter fit; `label` keeps them only where
    SAM confirms the ball (SLOW_SAM_SHARE of their frames)."""
    p = np.array(s["p0"])
    room = -3.5 < p[0] < 4.5 and abs(p[1]) < 2.5 and -0.85 < p[2] < 2.5
    if not room or s["speed"] > SEG_SPEED[1]:
        return False
    if s["speed"] >= SEG_SPEED[0]:
        return bool(s["rms_px"] <= SEG_MAX_RMS and s["n_l"] >= SEG_MIN_L)
    return bool(s["rms_px"] <= SLOW_MAX_RMS and s["n_l"] >= SEG_MIN - 1)


def slow(s: dict) -> bool:
    return s["speed"] < SEG_SPEED[0]


def predict(run: Path, fit_name: str = "fit.json") -> dict:
    """Per plausible segment and frame i in [i0 - EXT, i1 + EXT]: the fitted ball (table m) and its left / right pixels."""
    fit = json.loads((OUT / run.name / fit_name).read_text())
    stamps = np.load(OUT / run.name / "cands.npz")["stamps"]
    rig, T = geometry(run)
    cams = Cams(rig, T)
    off = fit["offset_s"]
    out = []
    for k, s in enumerate(fit["segments"]):
        if not plausible(s):
            continue
        ii = np.arange(max(0, s["i0"] - EXT_FRAMES), min(len(stamps), s["i1"] + EXT_FRAMES + 1))
        P = fly_signed(s["p0"], s["v0"], stamps[ii] - s["t_ref"])
        Pr = fly_signed(s["p0"], s["v0"], stamps[ii] + off - s["t_ref"])
        ul, ur = cams.project(0, P), cams.project(1, Pr)
        for j, i in enumerate(ii):
            out.append({"seg": k, "i": int(i), "inside": bool(s["i0"] <= i <= s["i1"]), "P": P[j].round(4).tolist(),
                        "uvl": ul[j].round(2).tolist(), "uvr": ur[j].round(2).tolist()})
    return {"offset_s": off, "frames": out}


def crop_id(i: int, side: str, u: float, v: float) -> str:
    """A SAM crop's key: the frame, the view and where (4 px cells): a refit that moves the flight asks again."""
    return f"{i}_{side}_{int(round(u / 4))}_{int(round(v / 4))}"


def samjobs_run(run: Path) -> str:
    pr = predict(run)
    (OUT / run.name / "pred.json").write_text(json.dumps(pr))
    idx = index(run)
    crops = []
    for f in pr["frames"]:
        for side, key in (("l", "uvl"), ("r", "uvr")):
            u, v = f[key]
            if np.isfinite(u) and -40 <= u < IMG_W + 40 and -40 <= v < IMG_H + 40:
                crops.append({"id": crop_id(f["i"], side, u, v), "n": idx[f["i"]]["n"], "side": side, "u": u, "v": v})
    frames = [{"id": f"{i}_l", "n": idx[i]["n"], "side": "l"} for i in range(0, len(idx), SAM_EVERY)]
    # every live-tracker sighting (scripts/pp_detect_score.py's replay cache), checked by SAM for the scorecard's
    # precision: is there a ball at that pixel? (independent of the truth flights: a ball the fits missed counts)
    lc = OUT / "live_cache" / f"{run.name}.json"
    if lc.exists():
        for i, lv in enumerate(json.loads(lc.read_text())["live"]):
            if lv is not None:
                crops.append({"id": f"live_{i}_l", "n": idx[i]["n"], "side": "l", "u": lv["uv"][0], "v": lv["uv"][1]})
    (OUT / run.name / "sam_jobs.json").write_text(json.dumps({"stereo_dir": str(run / "stereo"), "crops": crops,
                                                               "frames": frames}))
    return f"{run.name}: segments {len({f['seg'] for f in pr['frames']})}, crop jobs {len(crops)}, frame jobs {len(frames)}"


TRACK_SEED = 4  # pass 2 (scripts/pp_truth_samtrack.py): a front's seed = a piece's last / first this many good blobs
TRACK_MARGIN = 80  # frames around every plausible piece whose images the SAM tracker may need (the tarball's set)


def trackjobs_run(run: Path) -> str:
    """Pass 2's SAM tracker jobs: per plausible piece, view and end, a front seeded with the piece's colour blobs at
    that end (blobs on the fit only: residual <= FIT_BAD_PX; the fit's own pixels where there are too few)."""
    fit = json.loads((OUT / run.name / "fit.json").read_text())
    z = np.load(OUT / run.name / "cands.npz")
    L, R = z["l"], z["r"]
    pr = predict(run)
    by = {}
    for f in pr["frames"]:
        if f["inside"]:
            by.setdefault(f["seg"], []).append(f)
    idx = index(run)
    fronts, frames = [], set()
    for k, s in enumerate(fit["segments"]):
        if not plausible(s):
            continue
        frames.update(range(max(0, s["i0"] - TRACK_MARGIN), min(len(idx), s["i1"] + TRACK_MARGIN + 1)))
        for side, D, rows, res, key in (("l", L, s["rows_l"], s["resid_l"], "uvl"), ("r", R, s["rows_r"], s["resid_r"], "uvr")):
            good = sorted([[int(D[r, 0]), float(D[r, 1]), float(D[r, 2])] for r, e in zip(rows, res) if e <= FIT_BAD_PX])
            if len(good) < 2:
                good = sorted([[f["i"], *f[key]] for f in by.get(k, []) if np.isfinite(f[key]).all()])
            if len(good) < 2:
                continue
            fronts.append({"k": k, "side": side, "dir": 1, "seed": good[-TRACK_SEED:]})
            fronts.append({"k": k, "side": side, "dir": -1, "seed": good[:TRACK_SEED]})
    (OUT / run.name / "samtrack_jobs.json").write_text(json.dumps({
        "stereo_dir": str(run / "stereo"), "n": len(idx), "names": [r["n"] for r in idx], "fronts": fronts,
        "frames": sorted(frames)}))
    return f"{run.name}: {len(fronts)} fronts, {len(frames)} frames to ship"


POSE_BEFORE, POSE_AFTER = 14, 2  # frames around each plausible segment's start the pose runs on (the stroke / toss)


def posejobs_run(run: Path) -> str:
    """Pose jobs: both views, frames around every plausible segment, inside the far end's ROI (where the server is)."""
    fit = json.loads((OUT / run.name / "fit.json").read_text())
    idx = index(run)
    rig, T = geometry(run)
    cams = Cams(rig, T)
    box = np.array([[x, y, z] for x in (1.0, 4.5) for y in (-2.2, 2.2) for z in (-0.76, 2.3)])
    roi = {}
    for side, k in (("l", 0), ("r", 1)):
        uv = cams.project(k, box)
        uv = uv[np.isfinite(uv).all(1)]
        x0, y0 = np.clip(uv.min(0) - 40, 0, None)
        x1, y1 = np.minimum(uv.max(0) + 40, [IMG_W, IMG_H])
        roi[side] = [float(x0), float(y0), float(x1), float(y1)]
    want = set()
    for s in fit["segments"]:
        # serves / returns leaving the server: past the net, coming toward the robot (the stroke-prior study's flights)
        if plausible(s) and s["p0"][0] > 0.0 and s["v0"][0] < -1.0:
            want.update(range(max(0, s["i0"] - POSE_BEFORE), min(len(idx), s["i0"] + POSE_AFTER)))
    frames = [[i, idx[i]["n"], side] for i in sorted(want) for side in ("l", "r")]
    (OUT / run.name / "pose_jobs.json").write_text(json.dumps({"stereo_dir": str(run / "stereo"), "roi": roi,
                                                                "frames": frames}))
    return f"{run.name}: pose jobs {len(frames)}, roi {roi}"


# ============================================================ label
SAM_NEAR_PX = 10.0  # a SAM ball this close to the fit (+ its radius / 2) confirms it
SAM_OK = 0.4
COLOUR_OK_PX = 4.0
SAM_ALONE = 0.6  # a whole-frame SAM ball this sure with no truth flight near it: flagged (a missed flight or a ball
#                  at rest / in a hand -- not in play)


def label_run(run: Path, v2: bool = False) -> dict:
    """v2 (pass 2): the pieces of fit2.json, and every SAM ball any crop / the SAM tracker found in that frame and view
    counts as evidence (the pieces moved: pass 1's crops were cut around the old fits)."""
    d = OUT / run.name
    z = np.load(d / "cands.npz")
    stamps, n = z["stamps"], int(z["n"])
    L, R = z["l"], z["r"]
    fit = json.loads((d / ("fit2.json" if v2 else "fit.json")).read_text())
    pr = predict(run, "fit2.json") if v2 else json.loads((d / "pred.json").read_text())
    sam = json.loads((d / "sam.json").read_text()) if (d / "sam.json").exists() else {"crops": {}, "frames": {}}
    ev_any = sam_evidence(d) if v2 else None
    rig, T = geometry(run)
    cams = Cams(rig, T)
    segs = fit["segments"]
    # colour detections on each segment's track, by frame
    col = {}
    for k, s in enumerate(segs):
        for r, e in zip(s["rows_l"], s["resid_l"]):
            col[(k, int(L[r, 0]), "l")] = (L[r, 1:4], e)
    frames = [{"i": i, "stamp": round(float(stamps[i]), 4), "state": "none", "conf": None, "flags": []} for i in range(n)]
    cand = {}  # i -> best truth hypothesis
    per_seg = {}
    for f in pr["frames"]:
        k, i = f["seg"], f["i"]
        s = segs[k]
        q = float(np.exp(-(s["rms_px"] / 3.0) ** 2)) * min(1.0, (s["n_l"] + s["n_r"]) / 12.0)
        q = max(0.3, min(1.0, q))
        ev = {}
        for side, key in (("l", "uvl"), ("r", "uvr")):
            uv = np.array(f[key])
            c = col.get((k, i, side))
            c_col = float(np.exp(-(c[1] / 3.0) ** 2)) if c is not None else 0.0
            best = None
            dets = (ev_any.get((i, side), []) if v2 else sam["crops"].get(crop_id(i, side, *uv), [])) \
                if np.isfinite(uv).all() else []
            for sc, u, v, rr in dets:
                e = float(np.hypot(u - uv[0], v - uv[1]))
                if e <= SAM_NEAR_PX + rr / 2 and (best is None or sc > best[0]):
                    best = (sc, e, u, v, rr)
            c_sam = best[0] * float(np.exp(-(best[1] / 8.0) ** 2)) if best else 0.0
            ev[side] = {"colour_px": None if c is None else round(float(c[1]), 2), "sam": None if best is None else
                        [round(best[0], 3), round(best[1], 1)], "c": 1 - (1 - c_col) * (1 - c_sam),
                        "sam_uv": None if best is None else [best[2], best[3]], "inside": bool(np.isfinite(uv).all() and
                        0 <= uv[0] < IMG_W and 0 <= uv[1] < IMG_H)}
        seen = max(ev["l"]["c"], ev["r"]["c"])
        # v2: a ball SAM is sure of on the piece's pixel is a sure frame, whatever the piece's rms (longer pieces carry
        # SAM's centres of blurred balls: a higher rms, the same ball)
        sam_sure = 0.6 * ev["l"]["sam"][0] * float(np.exp(-(ev["l"]["sam"][1] / 8.0) ** 2)) + 0.4 * q \
            if v2 and ev["l"]["sam"] else 0.0
        if f["inside"]:
            if ev["l"]["c"] >= 0.35 or (ev["l"]["sam"] and ev["l"]["sam"][0] >= SAM_OK):
                state, conf = "visible", max(q * (0.5 + 0.5 * ev["l"]["c"]), sam_sure)
            elif not ev["l"]["inside"]:
                state, conf = "none", q  # out of the left image (the scorecard's frame is the left camera's)
            else:
                state, conf = "occluded", q * 0.7 * (1 - ev["l"]["c"])
        else:  # beyond the colour track: the ball only where SAM sees it on the extrapolated flight
            if ev["l"]["sam"] and ev["l"]["sam"][0] >= SAM_OK and ev["l"]["inside"]:
                state, conf = "visible", q * 0.8 * ev["l"]["c"]
            else:
                continue
        h = {"state": state, "conf": round(float(conf), 3), "seg": k, "P": f["P"], "uvl": f["uvl"], "uvr": f["uvr"],
             "ev": {s_: {kk: vv for kk, vv in ev[s_].items() if kk != "c"} for s_ in ev}, "seen": round(seen, 3),
             "speed": segs[k]["speed"], "slow": slow(segs[k])}
        per_seg.setdefault(k, []).append((i, h))
    rank = {"visible": 2, "occluded": 1, "none": 0}
    dropped_slow = 0
    for k, hs in per_seg.items():
        if slow(segs[k]):  # a slow segment stays only where SAM confirms the ball on it
            ok = [h["ev"]["l"]["sam"] is not None and h["ev"]["l"]["sam"][0] >= SAM_OK for _, h in hs]
            if np.mean(ok) < SLOW_SAM_SHARE:
                dropped_slow += 1
                continue
        for i, h in hs:
            old = cand.get(i)
            if old is None or (rank[h["state"]], h["conf"]) > (rank[old["state"]], old["conf"]):
                cand[i] = h
    for i, h in cand.items():
        frames[i].update(h)
    # whole-frame SAM samples: balls with no truth near them
    unexplained = []
    for jid, dets in sam["frames"].items():
        i = int(jid.split("_")[0])
        h = cand.get(i)
        for sc, u, v, rr in dets:
            near = h is not None and h["state"] == "visible" and np.hypot(u - h["uvl"][0], v - h["uvl"][1]) < 20 + rr
            if sc >= SAM_ALONE and not near:
                unexplained.append({"i": i, "uv": [u, v], "score": sc})
                frames[i]["flags"].append(f"SAM ball {sc:.2f} at ({u:.0f}, {v:.0f}) off every truth flight")
        if not dets and h is None:
            frames[i]["sam_empty"] = True
    for fr in frames:
        if fr["state"] == "none" and fr["conf"] is None:
            # a pair with no flight: sure when SAM looked and saw nothing, a little less when nobody looked
            fr["conf"] = 0.97 if fr.get("sam_empty") else (0.4 if fr["flags"] else 0.9)
        if fr["state"] == "visible":
            e = fr["ev"]["l"]
            if e["colour_px"] is not None and e["colour_px"] > FIT_BAD_PX:
                fr["flags"].append(f"colour blob {e['colour_px']:.1f} px off the fit")
            if e["sam"] is None and e["colour_px"] is not None:
                fr["flags"].append("SAM didn't confirm the colour ball")
        if fr["state"] == "occluded":
            fr["flags"].append("the fit says the ball is here; nothing seen")
    out = {"run": run.name, "pairs": n, "offset_s": fit["offset_s"],
           "segments": [dict(k=k, i0=s["i0"], i1=s["i1"], rms_px=s["rms_px"], speed=s["speed"], n_l=s["n_l"],
                             n_r=s["n_r"], plausible=plausible(s)) for k, s in enumerate(segs)],
           "slow_segments_dropped": dropped_slow, "unexplained_sam": unexplained, "frames": frames}
    if v2:
        out["pass"] = 2
    (d / "truth.json").write_text(json.dumps(out, default=_np))
    return out


# ============================================================ pass 2: pieces rebuilt on the SAM tracker's balls
MERGE_PX = 6.0  # two pieces' observations this close in >= MERGE_COMMON frames: one flight
MERGE_COMMON = 3


def sam_evidence(d: Path) -> Dict[Tuple[int, str], list]:
    """(frame, view) -> every SAM ball [score, u, v, r] seen there: pass 1's crops (any position) + the SAM tracker."""
    ev: Dict[Tuple[int, str], list] = {}
    sp = d / "sam.json"
    if sp.exists():
        for jid, dets in json.loads(sp.read_text())["crops"].items():
            if jid.startswith("live_"):
                continue  # (crops at the live tracker's pixels: the truth stays independent of it)
            i, side = jid.split("_")[:2]
            ev.setdefault((int(i), side), []).extend(dets)
    tp = d / "samtrack.json"
    if tp.exists():
        for f in json.loads(tp.read_text())["fronts"]:
            for i, u, v, r, sc in f["obs"]:
                ev.setdefault((int(i), f["side"]), []).append([sc, u, v, r])
    return ev


def _fit_piece(cams, stamps, off, ol, orr):
    """One pass-2 piece (obs [i, u, v, row]) -> the fit.json segment dict, or None."""
    rmap = {o[0]: o for o in orr}
    tri = []
    for o in ol:
        q = rmap.get(o[0])
        if q is not None:
            t = cams.triangulate(o[1:3], q[1:3])
            if t is not None and 0.2 < t[1] < 8:
                tri.append((stamps[o[0]], t[0]))
    if len(tri) < 2:
        return None
    obs_l = [(stamps[o[0]], o[1], o[2]) for o in ol]
    obs_r = [(stamps[o[0]], o[1], o[2]) for o in orr]
    t0 = float(np.median([x[0] for x in obs_l + obs_r]))
    ts = np.array([x[0] for x in tri])
    P = np.array([x[1] for x in tri])
    A = np.c_[np.ones(len(ts)), ts - t0]
    c = np.linalg.lstsq(A, P + 0.5 * np.outer((ts - t0) ** 2, [0, 0, 9.81]), rcond=None)[0]
    p0, v0, t_ref, rms, dd = fit_segment(cams, obs_l, obs_r, off, c[0], c[1])
    keep_l, keep_r = np.ones(len(ol), bool), np.ones(len(orr), bool)
    for _ in range(2):
        bad = dd > OUTLIER_PX
        kl, kr = keep_l.copy(), keep_r.copy()
        kl[np.flatnonzero(keep_l)[bad[:keep_l.sum()]]] = False
        kr[np.flatnonzero(keep_r)[bad[keep_l.sum():]]] = False
        if (kl == keep_l).all() and (kr == keep_r).all() or kl.sum() < SEG_MIN - 1 or kr.sum() < 2:
            break
        keep_l, keep_r = kl, kr
        p0, v0, t_ref, rms, dd = fit_segment(cams, [o for o, k in zip(obs_l, keep_l) if k],
                                             [o for o, k in zip(obs_r, keep_r) if k], off, p0, v0 + 0.0)
    tl = np.array([o[0] for o in obs_l])
    tr_ = np.array([o[0] for o in obs_r]) + off
    rl = np.hypot(*(cams.project(0, fly_signed(p0, v0, tl - t_ref)) - np.array([o[1:3] for o in obs_l])).T)
    rr = np.hypot(*(cams.project(1, fly_signed(p0, v0, tr_ - t_ref)) - np.array([o[1:3] for o in obs_r])).T)
    rl, rr = np.nan_to_num(rl, nan=999.0), np.nan_to_num(rr, nan=999.0)
    return {"i0": int(ol[0][0]), "i1": int(ol[-1][0]), "t_ref": t_ref, "p0": p0.tolist(), "v0": v0.tolist(),
            "rms_px": round(rms, 2), "n_l": int(keep_l.sum()), "n_r": int(keep_r.sum()),
            "dropped": int((~keep_l).sum() + (~keep_r).sum()), "n_sam_l": int(sum(o[3] < 0 for o in ol)),
            "rows_l": [o[3] for o in ol if o[3] >= 0], "resid_l": [round(float(e), 2) for o, e in zip(ol, rl) if o[3] >= 0],
            "rows_r": [o[3] for o in orr if o[3] >= 0], "resid_r": [round(float(e), 2) for o, e in zip(orr, rr) if o[3] >= 0],
            "obs_l": [list(o) for o in ol], "obs_r": [list(o) for o in orr], "speed": round(float(np.linalg.norm(v0)), 2)}


def fit2_run(run: Path) -> dict:
    """Pass 2's pieces: each plausible pass-1 piece's colour blobs + the SAM tracker's balls beyond it (both views);
    pieces whose observations coincide merged into one flight; each flight split at its image-velocity reversals and
    every piece fitted again (fit_segment, the run's exposure offset, the same outlier rule). Same format as fit.json
    (+ obs_l / obs_r: [i, u, v, cands row or -1 for a SAM ball])."""
    d = OUT / run.name
    z = np.load(d / "cands.npz")
    stamps = z["stamps"]
    L, R = z["l"], z["r"]
    fit = json.loads((d / "fit.json").read_text())
    st = json.loads((d / "samtrack.json").read_text()) if (d / "samtrack.json").exists() else {"fronts": []}
    rig, T = geometry(run)
    cams = Cams(rig, T)
    off = fit["offset_s"]
    ext: Dict[Tuple[int, str], list] = {}
    for f in st["fronts"]:
        ext.setdefault((f["k"], f["side"]), []).extend(f["obs"])
    flights = []
    for k, s in enumerate(fit["segments"]):
        if not plausible(s):
            continue
        obs = {}
        for side, D, rows, res in (("l", L, s["rows_l"], s["resid_l"]), ("r", R, s["rows_r"], s["resid_r"])):
            o = {int(D[r, 0]): [int(D[r, 0]), float(D[r, 1]), float(D[r, 2]), int(r)] for r, e in zip(rows, res)
                 if e <= OUTLIER_PX}
            for i, u, v, rr, sc in ext.get((k, side), []):
                o.setdefault(int(i), [int(i), float(u), float(v), -1])
            obs[side] = o
        flights.append({"ks": [k], "l": obs["l"], "r": obs["r"]})
    parent = list(range(len(flights)))

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a in range(len(flights)):  # pieces whose fronts ran into each other: one flight
        for b in range(a + 1, len(flights)):
            A, B = flights[a]["l"], flights[b]["l"]
            com = [i for i in A if i in B and math.hypot(A[i][1] - B[i][1], A[i][2] - B[i][2]) <= MERGE_PX]
            if len(com) >= MERGE_COMMON:
                parent[root(b)] = root(a)
    groups: Dict[int, dict] = {}
    for a, f in enumerate(flights):
        g = groups.setdefault(root(a), {"ks": [], "l": {}, "r": {}})
        g["ks"] += f["ks"]
        for side in ("l", "r"):
            for i, o in f[side].items():
                if i not in g[side] or g[side][i][3] < 0 <= o[3]:
                    g[side][i] = o  # a colour blob over a SAM centre
    segs = []
    for g in groups.values():
        ol_all = [g["l"][i] for i in sorted(g["l"])]
        if len(ol_all) < SEG_MIN:
            continue
        ii = np.array([o[0] for o in ol_all])
        for a, b in _split(np.array([o[1:3] for o in ol_all]), ii):
            ol = ol_all[a:b]
            orr = [g["r"][i] for i in sorted(g["r"]) if ol[0][0] <= i <= ol[-1][0]]
            if len(ol) < SEG_MIN or len(orr) < 2:
                continue
            sg = _fit_piece(cams, stamps, off, ol, orr)
            if sg is not None:
                sg["from"] = sorted(g["ks"])
                segs.append(sg)
    segs.sort(key=lambda s: s["i0"])
    out = {"run": run.name, "offset_s": off, "pass": 2, "segments": segs}
    (d / "fit2.json").write_text(json.dumps(out))
    return out


def review(runs: List[Path], k: int = 60) -> str:
    """The lowest-confidence frames (every run) as montages: left crop around the truth pixel (green ring = truth,
    orange = colour blob, magenta = SAM), with run / frame / state / conf / flags. -> <OUT>/review/."""
    import cv2

    rows = []
    for run in runs:
        t = json.loads((OUT / run.name / "truth.json").read_text())
        idx = index(run)
        for fr in t["frames"]:
            if fr["state"] != "none" or fr["flags"]:
                rows.append((fr["conf"], run, idx[fr["i"]]["n"], fr))
    rows.sort(key=lambda r: r[0])
    rd = OUT / "review"
    rd.mkdir(parents=True, exist_ok=True)
    lines = ["# Ball truth: the lowest-confidence frames (check each: is the green ring on the ball?)", "",
             "| # | run | frame | state | conf | flags | montage |", "|---|---|---|---|---|---|---|"]
    tiles = []
    for m, (c, run, nn, fr) in enumerate(rows[:k]):
        img = cv2.imread(str(run / "stereo" / f"{nn:06d}_l.jpg"))
        if fr.get("uvl") and np.isfinite(fr["uvl"]).all():
            u, v = fr["uvl"]
        elif fr["flags"] and "at (" in fr["flags"][0]:
            u, v = (float(x) for x in fr["flags"][0].split("at (")[1].split(")")[0].split(","))
        else:
            u, v = 960, 768
        x0, y0 = int(min(max(u - 160, 0), 1920 - 320)), int(min(max(v - 160, 0), 1536 - 320))
        cr = img[y0:y0 + 320, x0:x0 + 320].copy()
        cv2.circle(cr, (int(u - x0), int(v - y0)), 16, (0, 255, 0), 2)
        ev = fr.get("ev", {}).get("l", {})
        if ev.get("sam_uv"):
            cv2.circle(cr, (int(ev["sam_uv"][0] - x0), int(ev["sam_uv"][1] - y0)), 22, (255, 0, 255), 1)
        cr = cv2.resize(cr, (240, 240))
        cv2.putText(cr, f"#{m} {fr['state'][:3]} {c:.2f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        tiles.append(cr)
        lines.append(f"| {m} | {run.name} | {nn} | {fr['state']} | {c:.2f} | {'; '.join(fr['flags'])[:120]} | "
                     f"sheet_{m // 20}.jpg |")
    for p in range(0, len(tiles), 20):
        t = tiles[p:p + 20] + [np.zeros_like(tiles[0])] * (20 - len(tiles[p:p + 20]))
        cv2.imwrite(str(rd / f"sheet_{p // 20}.jpg"), np.vstack([np.hstack(t[r * 5:(r + 1) * 5]) for r in range(4)]))
    (rd / "README.md").write_text("\n".join(lines) + "\n")
    return str(rd)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["cands", "tracks", "fit", "samjobs", "posejobs", "label", "review",
                                          "trackjobs", "fit2", "label2"])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args(argv)
    runs = runs_of(a.runs)
    if a.stage == "cands":
        with Pool(min(a.workers, 3)) as pool:
            for msg in pool.imap_unordered(cands_run, runs):
                print(msg, flush=True)
    elif a.stage == "tracks":
        for r in runs:
            t = tracks_run(r)
            print(f"{r.name}: left tracks {len(t['left'])}, right {len(t['right'])}, paired {len(t['pairs'])}", flush=True)
    elif a.stage == "fit":
        for r in runs:
            f = fit_run(r)
            rms = [s["rms_px"] for s in f["segments"]]
            print(f"{r.name}: offset {f['offset_s'] * 1e3:.0f} ms, segments {len(rms)} (plausible "
                  f"{sum(plausible(s) for s in f['segments'])}), rms px p50 "
                  f"{np.median(rms) if rms else float('nan'):.2f}", flush=True)
    elif a.stage == "samjobs":
        for r in runs:
            print(samjobs_run(r), flush=True)
    elif a.stage == "fit2":
        for r in runs:
            f = fit2_run(r)
            print(f"{r.name}: pieces {len(f['segments'])} (plausible {sum(plausible(s) for s in f['segments'])}), "
                  f"frames covered {sum(s['i1'] - s['i0'] + 1 for s in f['segments'] if plausible(s))}", flush=True)
    elif a.stage == "label2":
        for r in runs:
            t = label_run(r, v2=True)
            st = {}
            for fr in t["frames"]:
                st[fr["state"]] = st.get(fr["state"], 0) + 1
            print(f"{r.name}: {st}, flagged {sum(bool(fr['flags']) for fr in t['frames'])}", flush=True)
    elif a.stage == "trackjobs":
        for r in runs:
            print(trackjobs_run(r), flush=True)
    elif a.stage == "posejobs":
        for r in runs:
            print(posejobs_run(r), flush=True)
    elif a.stage == "label":
        for r in runs:
            t = label_run(r)
            st = {}
            for fr in t["frames"]:
                st[fr["state"]] = st.get(fr["state"], 0) + 1
            print(f"{r.name}: {st}, flagged {sum(bool(fr['flags']) for fr in t['frames'])}", flush=True)
    elif a.stage == "review":
        print(review(runs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
