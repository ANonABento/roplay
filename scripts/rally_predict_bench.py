"""Per-frame cost of the spin-aware predictor, and the compiled flight model's equality with the numpy
reference, on recorded twin tracks (doc section 6 R0.3).

    # record tracks (the twin's 30 Hz eyes on published-physics shots) into a fixture
    .venv/bin/python scripts/rally_predict_bench.py record --n 40 --out tests/data/spin_tracks.npz
    # replay them frame by frame (update + path(1.2), as the planner does), both backends
    .venv/bin/python scripts/rally_predict_bench.py bench tests/data/spin_tracks.npz

Every frame of every track: SpinAwareEKF.update(obs), then path(1.2) (the swing planner's call; the
block planner asks 1.0 s). Times are wall clock on this machine, one core. The outputs compared between
backends: the fit (p0, v0, spin, rms) and where the predicted path crosses the contact plane.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _eval_mod():
    spec = importlib.util.spec_from_file_location("rally_predict_eval", ROOT / "scripts" / "rally_predict_eval.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def save_tracks(tracks, path):
    off, T, Z, S, meta = [0], [], [], [], []
    for tr in tracks:
        for f in tr["frames"]:
            T.append(f.stamp_s)
            Z.append(f.pos_table_m)
            S.append(np.sqrt(f.cov_m2[0, 0]))
        off.append(len(T))
        meta.append([tr["tc"][0], *tr["tc"][1], tr["bounce_t"], *tr["spin"]])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, t=np.array(T), z=np.array(Z), sigma=np.array(S), offsets=np.array(off),
                        meta=np.array(meta), kinds=np.array([tr["kind"] for tr in tracks]))


def load_tracks(path):
    """[(kind, frames as BallObservation, tc (t, point), bounce_t)]"""
    from roplay.rally.schemas import BallObservation

    d = np.load(path)
    out = []
    for i, kind in enumerate(d["kinds"]):
        a, b = d["offsets"][i], d["offsets"][i + 1]
        frames = [BallObservation(stamp_s=float(t), pos_table_m=z, cov_m2=np.eye(3) * s * s, confidence=0.95, source="sim")
                  for t, z, s in zip(d["t"][a:b], d["z"][a:b], d["sigma"][a:b])]
        m = d["meta"][i]
        out.append((str(kind), frames, (float(m[0]), m[1:4]), float(m[4])))
    return out


def replay(tracks, prm, kw, plane=-1.75, horizon=1.2):
    """Per frame: ms, and the outputs (fit vector or NaNs, predicted plane crossing (t, y, z) or NaNs)."""
    from roplay.rally.spin_fit import SpinAwareEKF

    crossing = _eval_mod().crossing
    ms, outs = [], []
    for kind, frames, tc, bt in tracks:
        ekf = SpinAwareEKF(prm, **kw)
        for f in frames:
            t0 = time.perf_counter()
            ekf.update(f)
            ts, ps, _, _ = ekf.path(horizon)
            ms.append((time.perf_counter() - t0) * 1e3)
            fit = ekf._fit
            fv = np.full(10, np.nan) if fit is None else np.concatenate([fit.p0, fit.v0, fit.spin, [fit.rms]])
            pc = crossing(ts + ekf.t, ps, plane, bt - 0.1)
            cv = np.full(3, np.nan) if pc is None else np.array([pc[0], pc[1][1], pc[1][2]])
            outs.append(np.concatenate([fv, cv]))
    return np.array(ms), np.array(outs)


def stats(ms):
    return {"frames": int(len(ms)), "median_ms": round(float(np.median(ms)), 3), "p90_ms": round(float(np.percentile(ms, 90)), 3),
            "p99_ms": round(float(np.percentile(ms, 99)), 3), "max_ms": round(float(np.max(ms)), 3)}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--n", type=int, default=40)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--shots", choices=["mixed", "dm"], default="mixed")
    r.add_argument("--out", default="tests/data/spin_tracks.npz")
    b = sub.add_parser("bench")
    b.add_argument("fixture", nargs="+")
    b.add_argument("--prior", default="flat")
    b.add_argument("--warm-iters", type=int, default=None)
    b.add_argument("--repeat", type=int, default=3, help="timing passes per backend (the best pass per frame is kept)")
    b.add_argument("--out", default="out/ping_pong/predict_bench.json")
    a = ap.parse_args()

    if a.cmd == "record":
        tr = _eval_mod().make_tracks(a.n, a.seed, "published", 1.0, -1.75, a.shots)
        save_tracks(tr, a.out)
        print(f"{len(tr)} tracks, {sum(len(t['frames']) for t in tr)} frames -> {a.out}")
        return

    from roplay.rally import ball_physics as bp
    from roplay.rally import flight_jit

    tracks = [t for f in a.fixture for t in load_tracks(f)]
    prm = bp.BallParams()
    kw = {"prior": a.prior}
    if a.warm_iters is not None:
        kw["warm_iters"] = a.warm_iters
    res = {"fixture": a.fixture, "tracks": len(tracks), "kw": kw, "numba": flight_jit.AVAILABLE}
    res["jit_warm_s"] = round(flight_jit.warm(), 3)
    timings, outputs = {}, {}
    for backend in ("numpy", "jit"):
        bp.USE_JIT = backend == "jit"
        runs = [replay(tracks, prm, kw) for _ in range(a.repeat if backend == "jit" else 1)]
        ms = np.min([r[0] for r in runs], axis=0)
        timings[backend] = stats(ms)
        outputs[backend] = runs[0][1]
    bp.USE_JIT = True
    A, B = outputs["numpy"], outputs["jit"]
    same_nan = bool(np.array_equal(np.isnan(A), np.isnan(B)))
    d = np.abs(np.nan_to_num(A) - np.nan_to_num(B))
    res.update(timings_ms_per_frame=timings,
               equality={"same_nan_pattern": same_nan, "bitwise_equal_frames": int(np.sum(np.all((A == B) | (np.isnan(A) & np.isnan(B)), axis=1))),
                         "frames": int(len(A)), "max_abs_diff_fit_pos_m": float(d[:, :3].max()), "max_abs_diff_fit_vel": float(d[:, 3:6].max()),
                         "max_abs_diff_spin_rad_s": float(d[:, 6:9].max()), "max_abs_diff_rms_m": float(d[:, 9].max()),
                         "max_abs_diff_contact_t_s": float(d[:, 10].max()), "max_abs_diff_contact_yz_m": float(d[:, 11:].max())})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
