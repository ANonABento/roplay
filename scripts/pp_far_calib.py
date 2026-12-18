"""Far-range stereo depth check without new robot data (pp-detect4 step 3).

Two checks that need no truth label:
  planes   balls at rest on the table top (centre z = +0.02) or on the floor (z = -0.74: the top is 0.76 m up) give
           their true depth from the left pixel's ray alone (the ray meets the plane; the table frame was fitted with
           the table's known size); the stereo depth of the same ball (the tracker's triangulation and calibration) is
           compared. rest_samples finds them in the images: the tracker drops still balls. A distance-dependent
           disparity correction d_true = d_meas + c0 (+ c1 d_meas) is fitted on the training runs and scored on the
           held-out runs (whole runs).
  gravity  the ball's flights (the truth's pieces only split the frames into flights: in play, tosses, off the table),
           SAM's ball centres in both views triangulated with the tracker's calibration: a free constant acceleration
           fitted per flight. The fall scales with the depth scale across the ray (a toss is mostly vertical), so
           9.81 m/s^2 is a depth check by range; a correction is fitted to it on the training runs too.

    PYTHONPATH=. .venv/bin/python scripts/pp_far_calib.py data/robot/pp_1215/*_sensors [--terms 1|2] [--out x.json]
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

F_PX, B_M = 1014.0, 0.0604
REST_PX = 2.0  # full-res px: still over the gap (5 frames, ~0.17 s)
SIZE_OK = (0.6, 1.6)  # blob radius / the ball's radius at the plane depth
EPI_PX = 6.0  # full-res px off the plane point's projection, across the epipolar line
PLANES = {"table": 0.02, "floor": -0.74}  # ball centres: the top + its radius; the floor 0.76 m below the top (ITTF)
DIST_BINS = [(0, 1.5), (1.5, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.5), (4.5, 9)]


def rest_samples(run: Path, step: int = 15, gap: int = 5) -> list:
    """[(plane, range along the ray (m), z_stereo (camera depth), z_plane, frame, u, v)] for balls at rest on the table
    top / the floor, from the images (the loose TRACK colour rule, both views at 1/2): a left blob still REST_PX over
    `gap` frames, ball-sized for the depth where its ray meets the plane (SIZE_OK), round; its right blob the one
    nearest the plane point's projection along the epipolar line (+-EPI_PX, depth within +-35 %). z_stereo: the robot
    tracker's own triangulation (stereo.triangulate) with its calibration."""
    import pp_truth_label as T
    from roplay.rally import stereo as S
    from roplay.rally.stereo_robot import recorded_pairs

    rig, Th = T.geometry(run)
    cams = T.Cams(rig, Th)
    pairs = list(recorded_pairs(str(run / "stereo")))
    Ti = cams.T_inv[0]
    out = []
    for i in range(0, len(pairs) - gap, step):
        L0 = S.decode(pairs[i][1], 2)
        L1, R1 = S.decode(pairs[i + gap][1], 2), S.decode(pairs[i + gap][2], 2)
        b0 = S.blobs_in_mask(S.orange_mask_near(L0), 2, max_blobs=40)
        b1 = S.blobs_in_mask(S.orange_mask_near(L1), 2, max_blobs=40)
        br = S.blobs_in_mask(S.orange_mask_near(R1), 2, max_blobs=60)
        for bl in b1:
            if bl.elong > 1.6 or not any(abs(c.u - bl.u) <= REST_PX and abs(c.v - bl.v) <= REST_PX
                                          and 0.8 <= c.r_px / bl.r_px <= 1.25 for c in b0):
                continue
            o, d = cams.ray(0, (bl.u, bl.v))
            if d[2] >= 0:
                continue
            for name, zp in PLANES.items():
                q = o + ((zp - o[2]) / d[2]) * d
                if name == "table" and not (abs(q[0]) <= 1.30 and abs(q[1]) <= 0.70):
                    continue
                if name == "floor":
                    qt = o + ((0.0 - o[2]) / d[2]) * d  # the ray must not cross the top first, and stay in the room
                    if (abs(qt[0]) <= 1.40 and abs(qt[1]) <= 0.80) or abs(q[0]) > 4.5 or abs(q[1]) > 3.0:
                        continue
                rng = float(np.linalg.norm(q - o))
                r_exp = rig.left.fx * 0.02 / rng
                if not SIZE_OK[0] <= bl.r_px / r_exp <= SIZE_OK[1]:
                    continue
                qc = Ti[:3, :3] @ q + Ti[:3, 3]
                uvr = cams.project(1, q)[0]
                if not np.isfinite(uvr).all():
                    continue
                best = None
                for b in br:
                    if abs(b.v - uvr[1]) > EPI_PX or not 0.7 <= b.r_px / bl.r_px <= 1.4:
                        continue
                    p, gap_m = S.triangulate(rig, bl, b)
                    if not 0.65 < p[2] / qc[2] < 1.35 or gap_m > 6.0 * p[2] / rig.left.fx:
                        continue
                    if best is None or abs(b.u - uvr[0]) < best[0]:
                        best = (abs(b.u - uvr[0]), float(p[2]))
                if best is not None:
                    out.append((name, rng, best[1], float(qc[2]), i + gap, round(bl.u), round(bl.v)))
    return out


def correct_z(z: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Camera depth after the disparity correction d' = d + c0 + c1 d (d = f B / z)."""
    d = F_PX * B_M / np.asarray(z, float)
    return F_PX * B_M / (d + c[0] + (c[1] * d if len(c) > 1 else 0.0))


def fit_corr(z_live, z_plane, terms: int) -> np.ndarray:
    dm, dt = F_PX * B_M / np.asarray(z_live), F_PX * B_M / np.asarray(z_plane)
    A = np.column_stack([np.ones_like(dm), dm][:terms])
    # robust: two passes, dropping residuals > 3 MAD
    c = np.linalg.lstsq(A, dt - dm, rcond=None)[0]
    r = dt - dm - A @ c
    keep = np.abs(r - np.median(r)) <= 3 * 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
    return np.linalg.lstsq(A[keep], (dt - dm)[keep], rcond=None)[0]


def table(samples, c=None) -> dict:
    out = {}
    for lo, hi in DIST_BINS:
        s = [x for x in samples if lo <= x[1] < hi]
        if not s:
            continue
        zl, zp = np.array([x[2] for x in s]), np.array([x[3] for x in s])
        if c is not None:
            zl = correct_z(zl, c)
        rel = zl / zp - 1.0
        out[f"{lo:g}-{hi:g}"] = {"n": len(s), "n_floor": sum(x[0] == "floor" for x in s),
                                 "depth_err_p50_pct": round(100 * float(np.median(rel)), 1),
                                 "abs_err_p50_cm": round(100 * float(np.median(np.abs(zl - zp))), 1),
                                 "disp_err_p50_px": round(float(np.median(F_PX * B_M / zp - F_PX * B_M / zl)), 2)}
    return out


def sam_flights(run: Path, min_sam: float = 0.5, min_n: int = 6) -> list:
    """Per truth piece (fit2: one ballistic flight between bounces / hits; in play, tosses, off the table), the ball's
    raw stereo points: SAM's ball centres in both views (truth frames with both scores >= min_sam) triangulated with the
    tracker's calibration -- no fit, no gravity assumed. -> [{"kind", "t" (n,), "pc" (n, 3) left camera frame}]."""
    import pp_detect_score as D
    import pp_truth_label as T

    rig, Th = T.geometry(run)
    cams = T.Cams(rig, Th)
    truth = json.loads((T.OUT / run.name / "truth.json").read_text())
    pieces = D.play_pieces(run)
    Ti = cams.T_inv[0]
    by = {}
    for fr in truth["frames"]:
        ev = fr.get("ev") or {}
        lv, rv = ev.get("l") or {}, ev.get("r") or {}
        if fr.get("seg") is None or not (lv.get("sam_uv") and rv.get("sam_uv") and lv.get("sam") and rv.get("sam")):
            continue
        if lv["sam"][0] < min_sam or rv["sam"][0] < min_sam:
            continue
        tri = cams.triangulate(lv["sam_uv"], rv["sam_uv"])
        if tri is None:
            continue
        by.setdefault(fr["seg"], []).append((fr["stamp"], Ti[:3, :3] @ tri[0] + Ti[:3, 3]))
    out = []
    for k, pts in by.items():
        kind = pieces.get(k, {}).get("kind")
        if kind not in ("in_play", "server_end", "off_table") or len(pts) < min_n:
            continue
        pts.sort(key=lambda x: x[0])
        out.append({"kind": kind, "t": np.array([p[0] for p in pts]), "pc": np.array([p[1] for p in pts])})
    return out


def gravity_fit(fl: dict, T_cam: np.ndarray, c=None):
    """(mean range m, fitted vertical acceleration m/s^2, n) of one flight's raw points: p0 + v t + a t^2 / 2 per axis
    (the table frame), after the disparity correction c (None: as measured)."""
    pc = fl["pc"]
    if c is not None:
        pc = pc * (correct_z(pc[:, 2], c) / pc[:, 2])[:, None]
    P = pc @ T_cam[:3, :3].T + T_cam[:3, 3]
    t = fl["t"] - fl["t"][0]
    A = np.column_stack([np.ones_like(t), t, 0.5 * t * t])
    acc = np.linalg.lstsq(A, P[:, 2], rcond=None)[0][2]
    return float(np.mean(np.linalg.norm(pc, axis=1))), float(-acc), len(t)


def fit_gravity_corr(flights, terms: int = 1) -> np.ndarray:
    """The disparity correction that brings the flights' fitted falls to 9.81 m/s^2 (robust least squares over
    flights, each weighted by sqrt(frames))."""
    from scipy.optimize import least_squares

    def res(c):
        return np.array([(gravity_fit(f, Tc, c)[1] - 9.81) * np.sqrt(len(f["t"])) for f, Tc in flights])

    return least_squares(res, np.zeros(terms), loss="soft_l1", f_scale=2.0 * np.sqrt(10)).x


def grav_table(flights, c=None) -> dict:
    out = {}
    g_all = [gravity_fit(f, Tc, c) for f, Tc in flights]
    for lo, hi in DIST_BINS:
        g = [x for x in g_all if lo <= x[0] < hi]
        if g:
            out[f"{lo:g}-{hi:g}"] = {"flights": len(g), "frames": sum(x[2] for x in g),
                                     "fall_p50": round(float(np.median([x[1] for x in g])), 2),
                                     "fall_mean_w": round(float(np.average([x[1] for x in g],
                                                                           weights=[x[2] for x in g])), 2)}
    return out


def main(argv=None) -> int:
    import pp_detect_score as D
    import pp_truth_label as T

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--terms", type=int, default=1, help="1: a disparity offset; 2: offset + scale")
    ap.add_argument("--fit-on", default="train", choices=["train", "all"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    runs = [r for r in T.runs_of(a.runs) if (T.OUT / r.name / "truth.json").exists()]
    S = {}
    from multiprocessing import Pool

    with Pool(min(3, len(runs))) as pool:
        for r, smp in zip(runs, pool.map(rest_samples, runs)):
            S[r.name] = smp
    train = [x for r in runs if r.name not in D.HOLDOUT for x in S[r.name]]
    held = [x for r in runs if r.name in D.HOLDOUT for x in S[r.name]]
    fit_set = train if a.fit_on == "train" else train + held
    c = fit_corr([x[2] for x in fit_set], [x[3] for x in fit_set], a.terms)
    res = {"samples": {k: len(v) for k, v in S.items()},
           "distinct_balls": {k: len({(x[0], x[5] // 20, x[6] // 20) for x in v}) for k, v in S.items()},
           "terms": a.terms, "fit_on": a.fit_on, "correction_px": [round(float(v), 4) for v in c],
           "rest": {"train_before": table(train), "train_after": table(train, c),
                    "heldout_before": table(held), "heldout_after": table(held, c)}}
    FL = {}
    for r in runs:
        rig, Th = T.geometry(r)
        Tc = T.Cams(rig, Th).T_cam[0]
        FL[r.name] = [(f, Tc) for f in sam_flights(r)]
    tr_f = [x for r in runs if r.name not in D.HOLDOUT for x in FL[r.name]]
    ho_f = [x for r in runs if r.name in D.HOLDOUT for x in FL[r.name]]
    cg = fit_gravity_corr(tr_f if a.fit_on == "train" else tr_f + ho_f, a.terms)
    res["gravity_correction_px"] = [round(float(v), 4) for v in cg]
    for name, cc in (("rest_corr", c), ("gravity_corr", cg)):
        res[f"gravity_{name}"] = {"train_before": grav_table(tr_f), "train_after": grav_table(tr_f, cc),
                                  "heldout_before": grav_table(ho_f), "heldout_after": grav_table(ho_f, cc)}
    res["rest_with_gravity_corr"] = {"train_after": table(train, cg), "heldout_after": table(held, cg)}
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
