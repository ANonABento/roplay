"""Align robot recordings to the Mac playback by the chirp markers; measure levels; cut per-utterance files.

    python scripts/speech/align.py check --rec DIR --pb PLAYBACK_DIR [tags...]     # levels + alignment, no writing
    python scripts/speech/align.py cut   --rec DIR --pb PLAYBACK_DIR --out OUT [tags...]

A recording <tag>.wav (16 kHz, 6 ch, from thor_rec.py) belongs to the block named in the run log (or the tag's
prefix). Alignment: the 16 kHz chirp template is matched on the mean of the 4 mics. The first chirp is searched in the
first 20 s, every later one within +-0.6 s of where the first predicts. A straight line rec_t = a + b * block_t is fitted
over all chirps (offset + clock drift between the Bluetooth speaker and the robot's ADC). The alignment error reported
is each chirp's leave-one-out residual (fit without it, predict it): what an utterance between chirps would be off by.

Levels: per utterance the 100-3000 Hz band energy of the 4-mic mean inside the utterance vs. the fan floor (the
quietest 10 % of 100 ms frames of the block): "speech over floor" in dB.

cut (on the Spark; needs soundfile):
  aligned/<tag>/<id>.raw.flac   6 ch as captured, [start - 0.25 s, end + 0.4 s]
  aligned/<tag>/<id>.beam.flac  mono: the live front end's MVDR beamformer + echo canceller
                                (roplay/runtime/g2/voice/segment.py Mvdr) run offline over the whole block, labelled
                                speech / noise from the playback timeline instead of Silero, the reference channel 4 as
                                the echo reference
  manifest.jsonl                id, tag, scenario, volume, text, items, cat, speaker, accent, style, noise / snr (Mac
                                mix), speech_over_floor_db, robot_overlap (fraction of the utterance the robot spoke)
  noise/<tag>_<k>.flac          s4_silence: fan + room-tone stretches between chirps (6 ch)
  echo/<tag>_<k>.flac           s4_robot: robot-only stretches (6 ch: the mics + the hardware reference)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfiltfilt

SR = 16000
REPO = Path(__file__).resolve().parents[2]


def chirp16():
    sys.path.insert(0, str(Path(__file__).parent))
    from playback import chirp
    return chirp(sr=SR)


def read(p):
    sr, x = wavfile.read(p)
    assert sr == SR, sr
    return x.astype(np.float32) / 32768.0


def mics(x):
    return x[:, :4].mean(1)


def find_chirps(m: np.ndarray, block_chirps: list) -> list:
    c = chirp16()
    sos = butter(4, [300, 7000], "bandpass", fs=SR, output="sos")
    y = sosfiltfilt(sos, m)
    corr = fftconvolve(y, c[::-1], mode="valid")
    env = np.abs(corr)

    def peak(lo, hi):
        lo, hi = max(0, int(lo)), min(len(env), int(hi))
        if hi <= lo:
            return None, 0.0
        i = lo + int(np.argmax(env[lo:hi]))
        # sub-sample: parabola on the envelope
        if 0 < i < len(env) - 1:
            a, b, cc = env[i - 1], env[i], env[i + 1]
            d = 0.5 * (a - cc) / (a - 2 * b + cc + 1e-12)
        else:
            d = 0.0
        loc = np.median(env[lo:hi]) + 1e-9
        return (i + d) / SR, float(env[i] / loc)
    t0, q0 = peak(0, 20 * SR)
    found = [(block_chirps[0], t0, q0)]
    off = t0 - block_chirps[0]
    for bc in block_chirps[1:]:
        t, q = peak((bc + off - 0.6) * SR, (bc + off + 0.6) * SR)
        if t is not None:
            found.append((bc, t, q))
            off = t - bc  # follow drift
    return found


def fit(found):
    b_t = np.array([f[0] for f in found])
    r_t = np.array([f[1] for f in found])
    A = np.stack([np.ones_like(b_t), b_t], 1)
    coef = np.linalg.lstsq(A, r_t, rcond=None)[0]
    loo = []
    if len(found) >= 3:
        for k in range(len(found)):
            keep = np.arange(len(found)) != k
            ck = np.linalg.lstsq(A[keep], r_t[keep], rcond=None)[0]
            loo.append(float(r_t[k] - (ck[0] + ck[1] * b_t[k])))
    resid = r_t - A @ coef
    return coef, resid, loo


def band_db_frames(m):
    sos = butter(4, [100, 3000], "bandpass", fs=SR, output="sos")
    y = sosfiltfilt(sos, m)
    n = len(y) // 1600
    e = (y[: n * 1600].reshape(n, 1600) ** 2).mean(1)
    return 10 * np.log10(e + 1e-12)


def block_for(tag: str, pb: Path) -> dict:
    names = [p.stem for p in pb.glob("*.json") if not p.stem.startswith("runlog")]
    # tags: pilot_v80, s1_l2_v60, s2_babble_v80, s3_overlap_v80, s4_silence, s4_robot, s5_test_v80, s5_test_noisy_v80
    if tag.startswith("s1_"):
        return json.load(open(pb / "s1_levels.json"))
    best = max((n for n in names if tag.startswith(n)), key=len)
    return json.load(open(pb / f"{best}.json"))


def check(rec: Path, tag: str, pb: Path, quiet=False) -> dict:
    x = read(rec / f"{tag}.wav")
    meta = block_for(tag, pb)
    m = mics(x)
    found = find_chirps(m, meta["chirps"])
    coef, resid, loo = fit(found)
    db = band_db_frames(m)
    floor = float(np.percentile(db, 10))
    rows = []
    for u in meta["utts"]:
        a = int((coef[0] + coef[1] * u["start"]) * 10)
        e = int((coef[0] + coef[1] * u["end"]) * 10) + 1
        if 0 <= a < e <= len(db):
            rows.append(float(np.percentile(db[a:e], 90)) - floor)
    fr = json.load(open(rec / f"{tag}.frames.json")) if (rec / f"{tag}.frames.json").exists() else None
    drops = None
    if fr and len(fr["frames"]) > 10:
        ts = np.array([t for t, _ in fr["frames"]])
        ns = np.array([n for _, n in fr["frames"]])
        wall = ts[-1] - ts[0]
        drops = dict(samples=int(ns.sum()), wall_s=round(float(wall), 2),
                     rate_est=round(float(ns[:-1].sum() / max(wall, 1e-6)), 1),
                     max_gap_ms=round(1e3 * float(np.diff(ts).max()), 1))
    out = dict(tag=tag, block=meta["block"], chirps_found=len(found), chirps=len(meta["chirps"]),
               chirp_quality=[round(f[2], 1) for f in found], offset_s=round(float(coef[0]), 4),
               drift_ppm=round(1e6 * (float(coef[1]) - 1), 1), fit_resid_ms=[round(1e3 * v, 2) for v in resid],
               loo_err_ms=[round(1e3 * v, 2) for v in loo],
               floor_db=round(floor, 1), ch_rms_dbfs=[round(float(20 * np.log10(np.sqrt(np.mean(x[:, k] ** 2)) + 1e-9)), 1) for k in range(x.shape[1])],
               peak_dbfs=round(float(20 * np.log10(np.abs(x[:, :4]).max() + 1e-9)), 1),
               speech_over_floor_db=dict(median=round(float(np.median(rows)), 1) if rows else None,
                                         p10=round(float(np.percentile(rows, 10)), 1) if rows else None,
                                         p90=round(float(np.percentile(rows, 90)), 1) if rows else None),
               hal=drops)
    if not quiet:
        print(json.dumps(out))
    return out


def beamform(x, timeline, coef, robot_ref=True):
    sys.path.insert(0, str(REPO))
    from roplay.runtime.g2.voice.segment import Mvdr
    bf = Mvdr(echo=robot_ref)
    n = len(x)
    speech = np.zeros(n, bool)
    for u in timeline:
        a = int((coef[0] + coef[1] * u["start"]) * SR)
        e = int((coef[0] + coef[1] * u["end"]) * SR)
        speech[max(a, 0):max(e, 0)] = True
    ref = x[:, 4] if x.shape[1] > 4 else None
    ref_on = None
    if ref is not None:
        e = np.convolve(ref ** 2, np.ones(800) / 800, "same")
        ref_on = e > 10 ** (-50 / 10)
    out = []
    W = 512
    for i in range(0, n - W + 1, W):
        sl = slice(i, i + W)
        y = bf(x[sl, :4], ref[sl] if (ref is not None and robot_ref) else None)
        out.append(y)
        sp = speech[sl].mean() > 0.5
        bf.label(1.0 if sp else 0.0)
        if robot_ref and ref_on is not None:
            bf.echo_learn(bool(ref_on[sl].mean() > 0.5 and not sp))
    y = np.concatenate(out)
    lag = bf.N - bf.HOP  # output lags input
    y = np.concatenate([y[lag:], np.zeros(lag, np.float32)])
    return y[:n]


def cut(rec: Path, tag: str, pb: Path, out: Path, runlog: dict):
    import soundfile as sf
    info = check(rec, tag, pb, quiet=True)
    x = read(rec / f"{tag}.wav")
    meta = block_for(tag, pb)
    coef = (info["offset_s"], 1 + info["drift_ppm"] * 1e-6)
    scen = tag.split("_v")[0] if tag[:2] in ("s1", "s2", "s3", "s5", "pi") else tag
    lg = runlog.get(tag, {})
    rows = []
    if meta["utts"]:
        beam = beamform(x, meta["utts"], coef)
        d = out / "aligned" / tag
        d.mkdir(parents=True, exist_ok=True)
        db = band_db_frames(mics(x))
        floor = float(np.percentile(db, 10))
        ref_e = np.convolve(x[:, 4] ** 2, np.ones(800) / 800, "same") if x.shape[1] > 4 else None
        for u in meta["utts"]:
            a = int((coef[0] + coef[1] * u["start"]) * SR)
            e = int((coef[0] + coef[1] * u["end"]) * SR)
            a0, e0 = max(0, a - int(0.25 * SR)), min(len(x), e + int(0.4 * SR))
            if e0 <= a0 or a < 0 or e > len(x):
                continue
            sf.write(d / f"{u['id']}.raw.flac", x[a0:e0], SR)
            sf.write(d / f"{u['id']}.beam.flac", beam[a0:e0], SR)
            sof = float(np.percentile(db[a // 1600:e // 1600 + 1], 90)) - floor
            ov = float((ref_e[a:e] > 10 ** (-50 / 10)).mean()) if ref_e is not None else 0.0
            rows.append(dict(u, tag=tag, scenario=scen, volume=lg.get("volume"), device=lg.get("device"),
                             raw=str(d / f"{u['id']}.raw.flac"), beam=str(d / f"{u['id']}.beam.flac"),
                             seconds=round((e0 - a0) / SR, 3), speech_over_floor_db=round(sof, 1),
                             robot_overlap=round(ov, 3), align_loo_ms=info["loo_err_ms"]))
    else:  # noise / echo stretches: between chirps, 0.8 s clear of each
        kind = "echo" if "robot" in tag else "noise"
        d = out / kind
        d.mkdir(parents=True, exist_ok=True)
        cs = [coef[0] + coef[1] * c for c in meta["chirps"]]
        for k in range(len(cs) - 1):
            a, e = int((cs[k] + 0.4 + 0.8) * SR), int((cs[k + 1] - 0.8) * SR)
            if e - a > SR:
                sf.write(d / f"{tag}_{k:02d}.flac", x[a:e], SR)
                rows.append(dict(id=f"{tag}_{k:02d}", tag=tag, kind=kind, path=str(d / f"{tag}_{k:02d}.flac"),
                                 seconds=round((e - a) / SR, 2)))
    return info, rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "cut"])
    ap.add_argument("--rec", required=True)
    ap.add_argument("--pb", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("tags", nargs="*")
    a = ap.parse_intermixed_args()
    rec, pb = Path(a.rec), Path(a.pb)
    tags = a.tags or sorted(Path(p).stem for p in glob.glob(str(rec / "*.wav")) if not Path(p).stem.startswith("test"))
    runlog = {}
    for p in sorted(pb.glob("runlog_*.json")) + sorted(rec.glob("runlog_*.json")):
        for e in json.load(open(p)):
            runlog[e["tag"]] = e
    if a.cmd == "check":
        for t in tags:
            check(rec, t, pb)
        return 0
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    allrows, infos = [], []
    for t in tags:
        info, rows = cut(rec, t, pb, out, runlog)
        infos.append(info)
        allrows += rows
        print(t, len(rows), "files; loo err ms", info["loo_err_ms"], flush=True)
    with open(out / "manifest.jsonl", "w") as f:
        for r in allrows:
            f.write(json.dumps(r) + "\n")
    json.dump(infos, open(out / "align_report.json", "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
