"""Software-only scenes from the clean speech (16 kHz): room echo, distance and level, crowd babble, cafe noise,
fan-like noise and the robot's own voice over the person. Runs on the Spark, CPU only. Resumable.

    python scripts/speech/augment.py --root ~/roplay-cb/speech --split train --copies 2 --workers 6
    python scripts/speech/augment.py --root ~/roplay-cb/speech --split test  --copies 1 --workers 6

Per copy one scene is drawn (tags written to the manifest):
  clean_room   the speech in a simulated room only (pyroomacoustics image-source shoebox; RT60 0.15-1.5 s;
               3x3x2.5 m to 18x14x5 m; speaker 0.4-4 m from the mic)
  babble       + 3-10 crowd voices (clean/crowd, never a target speaker), each in the same room at its own spot,
               2-6 m away, babble SNR 0-20 dB
  cafe         + dense babble (12-20 voices, reverberant) + dish clatter (short damped noise bursts), SNR 0-15 dB
  fan          + fan-like noise shaped like the G2's own fans (pilot 12-18: mics at about -30 dBFS, energy mostly
               3-7 kHz), SNR 0-20 dB in the speech band. Placeholder until the robot's real fan recordings are mixed in
  robot_echo   + the robot's own persona voice (clean/robot) through a short close path (0.15-0.4 m, the head
               speaker to the head mics), speech-to-echo ratio -6..+10 dB, overlapping the person: barge-in
  mix          babble or cafe + fan + maybe robot echo
Level: the result's speech RMS is set to -38..-18 dBFS (distance / loudness), peaks kept under -1 dBFS.
Out: <root>/aug/<split>/<id>_a<k>.flac + <root>/meta/aug_<split>.jsonl (id, src, text, items, tags, seconds),
and a NeMo manifest <root>/meta/nemo_aug_<split>.json (audio_filepath, duration, text).
"""

from __future__ import annotations

import argparse
import json
import os
import random
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000
SCENES = {"clean_room": 2, "babble": 3, "cafe": 2, "fan": 2, "robot_echo": 2, "mix": 3}
G = {}  # per-worker globals


def load16(p: Path) -> np.ndarray:
    from scipy.signal import resample_poly
    x, sr = sf.read(p, dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    if sr != SR:
        g = np.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def rms(x):
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)


def room(r: random.Random, n_src: int, close: bool = False):
    """-> list of RIRs (one per source) for one random shoebox room; source 0 is the talker."""
    import pyroomacoustics as pra
    L, W, H = r.uniform(3, 18), r.uniform(3, 14), r.uniform(2.4, 5)
    rt60 = r.uniform(0.15, 1.5)
    try:
        e_abs, order = pra.inverse_sabine(rt60, [L, W, H])
    except ValueError:
        e_abs, order = 0.5, 10
    order = min(order, 14)
    rm = pra.ShoeBox([L, W, H], fs=SR, materials=pra.Material(e_abs), max_order=order)
    mic = np.array([r.uniform(1, L - 1), r.uniform(1, W - 1), r.uniform(1.2, 1.6)])
    rm.add_microphone(mic)
    dists = []
    for k in range(n_src):
        lo, hi = ((0.15, 0.4) if close and k == n_src - 1 else (0.4, 4.0) if k == 0 else (2.0, 6.0))
        for _ in range(50):
            d, az = r.uniform(lo, hi), r.uniform(0, 2 * np.pi)
            p = mic + np.array([d * np.cos(az), d * np.sin(az), r.uniform(-0.3, 0.3)])
            if 0.2 < p[0] < L - 0.2 and 0.2 < p[1] < W - 0.2 and 0.2 < p[2] < H - 0.2:
                break
        else:
            p = mic + np.array([0.3, 0.3, 0.0])
            d = 0.42
        rm.add_source(p)
        dists.append(round(float(d), 2))
    rm.compute_rir()
    rirs = [np.asarray(rm.rir[0][k], np.float32)[: int(SR * max(0.3, 1.3 * rt60))] for k in range(n_src)]
    return rirs, dict(room=[round(L, 1), round(W, 1), round(H, 1)], rt60=round(rt60, 2), dist=dists[0],
                      dists=dists)


def conv(x, h):
    from scipy.signal import fftconvolve
    return fftconvolve(x, h)[: len(x) + len(h) // 2].astype(np.float32)


def place(n: int, x: np.ndarray, r: random.Random, loop: bool = True) -> np.ndarray:
    out = np.zeros(n, np.float32)
    if not len(x):
        return out
    if loop and len(x) < n:
        x = np.tile(x, n // len(x) + 1)
    s = r.randrange(0, max(1, len(x) - n + 1)) if len(x) >= n else 0
    seg = x[s:s + n]
    o = 0 if len(seg) >= n else r.randrange(0, n - len(seg) + 1)
    out[o:o + len(seg)] += seg
    return out


def band_rms(x):
    from scipy.signal import sosfilt, butter
    sos = butter(4, [200, 4000], "bandpass", fs=SR, output="sos")
    return rms(sosfilt(sos, x))


def fan_noise(n: int, r: random.Random) -> np.ndarray:
    """Stationary noise with the fans' shape: a broad 3-7 kHz hump, a low rumble, a few tonal lines."""
    from scipy.signal import butter, sosfilt
    w = np.random.default_rng(r.randrange(1 << 30)).standard_normal(n + SR).astype(np.float32)
    hi = sosfilt(butter(3, [r.uniform(2500, 3500), r.uniform(6500, 7600)], "bandpass", fs=SR, output="sos"), w)
    lo = sosfilt(butter(2, r.uniform(150, 400), "lowpass", fs=SR, output="sos"), w) * r.uniform(0.2, 0.8)
    t = np.arange(n + SR) / SR
    tones = sum(r.uniform(0.02, 0.1) * np.sin(2 * np.pi * r.uniform(200, 2500) * t + r.uniform(0, 6)) for _ in range(r.randint(0, 3)))
    y = (hi + lo + tones)[SR:]
    return (y / (rms(y) + 1e-9)).astype(np.float32)


def clatter(n: int, r: random.Random) -> np.ndarray:
    y = np.zeros(n, np.float32)
    rng = np.random.default_rng(r.randrange(1 << 30))
    for _ in range(int(n / SR * r.uniform(0.5, 3))):
        L = int(SR * r.uniform(0.02, 0.15))
        b = rng.standard_normal(L).astype(np.float32) * np.exp(-np.linspace(0, r.uniform(4, 12), L)).astype(np.float32)
        b *= r.uniform(0.3, 1.0)
        s = r.randrange(0, max(1, n - L))
        y[s:s + L] += b
    return y


def init(root: str):
    G["root"] = Path(root)
    cm = [json.loads(l) for l in open(G["root"] / "meta/clean_crowd.jsonl")]
    G["crowd"] = [load16(G["root"] / "clean/crowd" / f"{c['id']}.flac") for c in cm]
    rb = G["root"] / "meta/clean_robot.jsonl"
    G["robot"] = [load16(G["root"] / "clean/robot" / f"{json.loads(l)['id']}.flac") for l in open(rb)] if rb.exists() else []


def snr_mix(sig, noise, snr_db, ref=None):
    ref = band_rms(sig) if ref is None else ref
    nr = band_rms(noise)
    return noise * (ref / (nr + 1e-9)) / (10 ** (snr_db / 20))


def one(task):
    j, k, seed, split = task
    root = G["root"]
    r = random.Random(seed)
    x = load16(root / "clean" / split / f"{j['id']}.flac")
    pad = int(SR * r.uniform(0.2, 0.6))
    x = np.concatenate([np.zeros(pad, np.float32), x, np.zeros(int(SR * r.uniform(0.3, 0.8)), np.float32)])
    n = len(x)
    scene = r.choices(list(SCENES), list(SCENES.values()))[0]
    parts = {"babble": False, "cafe": False, "fan": False, "robot_echo": False}
    if scene == "mix":
        parts[r.choice(["babble", "cafe"])] = True
        parts["fan"] = True
        parts["robot_echo"] = r.random() < 0.35
    elif scene in parts:
        parts[scene] = True
    n_bab = r.randint(3, 10) if parts["babble"] else r.randint(12, 20) if parts["cafe"] else 0
    n_src = 1 + n_bab + (1 if parts["robot_echo"] else 0)
    rirs, tags = room(r, n_src, close=parts["robot_echo"])
    y = conv(x, rirs[0])[:n]
    ref = band_rms(y[pad:])
    noise = np.zeros(n, np.float32)
    if n_bab:
        b = np.zeros(n, np.float32)
        for i in range(n_bab):
            v = G["crowd"][r.randrange(len(G["crowd"]))]
            b += conv(place(n, v, r), rirs[1 + i])[:n] * r.uniform(0.4, 1.0)
        if parts["cafe"]:
            b += clatter(n, r) * rms(b) * r.uniform(0.5, 2.0)
        snr = r.uniform(0, 15) if parts["cafe"] else r.uniform(0, 20)
        noise += snr_mix(y, b, snr, ref)
        tags.update(babble_n=n_bab, babble_snr=round(snr, 1))
    if parts["fan"]:
        snr = r.uniform(0, 20)
        noise += snr_mix(y, fan_noise(n, r), snr, ref)
        tags.update(fan_snr=round(snr, 1))
    if parts["robot_echo"] and G["robot"]:
        v = G["robot"][r.randrange(len(G["robot"]))]
        e = conv(place(n, v, r, loop=False), rirs[-1])[:n]
        ser = r.uniform(-6, 10)
        noise += snr_mix(y, e, ser, ref)
        tags.update(echo_ser=round(ser, 1))
    out = y + noise
    lvl = r.uniform(-38, -18)
    g = 10 ** (lvl / 20) / (rms(y[pad:]) + 1e-9)
    out = out * g
    pk = np.abs(out).max()
    if pk > 0.89:
        out *= 0.89 / pk
    tags.update(scene=scene, level_dbfs=round(lvl, 1))
    oid = f"{j['id']}_a{k}"
    p = root / "aug" / split / f"{oid}.flac"
    sf.write(p, out.astype(np.float32), SR)
    return dict(id=oid, src=j["id"], text=j["text"], cat=j["cat"], items=j["items"], speaker=j["speaker"],
                accent=j["accent"], style=j["style"], tags=tags, seconds=round(n / SR, 3), path=str(p))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/roplay-cb/speech"))
    ap.add_argument("--split", default="train")
    ap.add_argument("--copies", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    root = Path(a.root)
    (root / "aug" / a.split).mkdir(parents=True, exist_ok=True)
    meta = root / "meta" / f"aug_{a.split}.jsonl"
    done = {json.loads(l)["id"] for l in open(meta)} if meta.exists() else set()
    clean = [json.loads(l) for l in open(root / "meta" / f"clean_{a.split}.jsonl")]
    tasks = [(j, k, hash((j["id"], k)) & 0x7FFFFFFF, a.split) for j in clean for k in range(a.copies)
             if f"{j['id']}_a{k}" not in done]
    tasks = [(j, k, int.from_bytes(f"{j['id']}{k}".encode()[-8:].ljust(8, b"0"), "little") ^ 1218, s)
             for j, k, _, s in tasks]
    if a.limit:
        tasks = tasks[:a.limit]
    print(f"{len(tasks)} to make ({len(done)} done)", flush=True)
    with Pool(a.workers, initializer=init, initargs=(str(root),)) as pool, open(meta, "a") as f:
        for i, row in enumerate(pool.imap_unordered(one, tasks, chunksize=8)):
            f.write(json.dumps(row) + "\n")
            if i % 500 == 0:
                f.flush()
                print(f"{i}/{len(tasks)}", flush=True)
    rows = [json.loads(l) for l in open(meta)]
    with open(root / "meta" / f"nemo_aug_{a.split}.json", "w") as f:
        for r_ in rows:
            f.write(json.dumps({"audio_filepath": r_["path"], "duration": r_["seconds"], "text": r_["text"]}) + "\n")
    print(f"done: {len(rows)} files, {sum(r_['seconds'] for r_ in rows) / 3600:.2f} h", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
