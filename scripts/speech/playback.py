"""Build the playback set: one WAV per block for the Mac to play to the robot, with chirp markers and a timeline.

    python scripts/speech/playback.py --root ~/roplay-cb/speech [--n-levels 80 --n-overlap 60 --n-test 200]

Blocks (48 kHz mono 16-bit, <root>/playback/<block>.wav + <block>.json timeline):
  pilot        24 training utterances, ~1 min                                     (level check + alignment)
  s1_levels    set A (training utterances): played three times, at three Mac volumes (distance / level proxy),
               robot fans only. One file; the runner plays it once per level -> s1_l1, s1_l2, s1_l3
  s2_babble    set A again, with crowd babble (3-8 voices, dry: the room adds its own echo) running through the
               whole block, per-utterance SNR 3-15 dB
  s3_overlap   set B (other training utterances), plain; the robot talks over them from its own speaker (the
               Thor side plays persona lines; their times come from the Thor log and the reference channels)
  s4_silence   3 min of nothing but chirps: fans and room tone. The robot-only echo stretch is s4_robot (the Thor
               plays persona lines, the Mac plays chirps only)
  s5_test      the held-out set (test speakers and texts), clean
  s6_mixed     (--extra) 100 more training utterances of the long categories (pick, food, nav, see, chit-chat, open)
  s5_test_noisy the held-out set again with babble / cafe noise mixed in (SNR 3-12 dB)
Every block: 1 s silence, chirp, 1.5 s silence, ... a chirp about every 30 s between utterances ..., chirp, 1 s.
Chirp: 0.4 s log sweep 400 -> 6000 Hz, Hann-tapered. Speech is set to -20 dBFS RMS; the Mac volume sets the level.
Timeline entry per utterance: id, text, items, cat, speaker, accent, style, start/end (s in the block), snr (if
mixed). Chirps: list of their start times.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
try:
    import soundfile as sf
except ImportError:  # align.py imports chirp() where soundfile is absent (the Mac venv)
    sf = None

SR = 48000
GAP = 0.9
CHIRP_EVERY = 30.0


def chirp(sr=SR, dur=0.4, f0=400.0, f1=6000.0, amp=0.5):
    t = np.arange(int(sr * dur)) / sr
    k = np.log(f1 / f0)
    x = np.sin(2 * np.pi * f0 * dur / k * (np.exp(t / dur * k) - 1))
    return (amp * x * np.hanning(len(x))).astype(np.float32)


def load(p, sr=SR):
    from scipy.signal import resample_poly
    x, s = sf.read(p, dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    if s != sr:
        g = np.gcd(s, sr)
        x = resample_poly(x, sr // g, s // g).astype(np.float32)
    return x


def rms(x):
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)


def babble_track(n, crowd, r, nv):
    out = np.zeros(n, np.float32)
    for _ in range(nv):
        pos = r.randrange(0, SR)
        while pos < n:
            v = crowd[r.randrange(len(crowd))] * r.uniform(0.5, 1.0)
            L = min(len(v), n - pos)
            out[pos:pos + L] += v[:L]
            pos += L + int(SR * r.uniform(0.1, 0.8))
    return out


def build(name, utts, root, out_dir, crowd=None, snr=None, r=None, silence_s=0.0, cafe=False):
    c = chirp()
    parts, t, chirps, tl = [np.zeros(SR, np.float32)], 1.0, [], []

    def add(x):
        nonlocal t
        parts.append(x)
        t += len(x) / SR

    chirps.append(t)
    add(c)
    add(np.zeros(int(1.5 * SR), np.float32))
    last_chirp = t
    if silence_s:
        while t < silence_s:
            add(np.zeros(int(min(CHIRP_EVERY, silence_s - t + 1) * SR), np.float32))
            chirps.append(t)
            add(c)
            add(np.zeros(int(1.5 * SR), np.float32))
    for u in utts:
        x = load(root / "clean" / u["split"] / f"{u['id']}.flac")
        x = x * (10 ** (-20 / 20) / rms(x))
        x = np.clip(x, -0.98, 0.98)
        tl.append(dict(id=u["id"], text=u["text"], items=u["items"], cat=u["cat"], speaker=u["speaker"],
                       accent=u["accent"], style=u["style"], split=u["split"], start=round(t, 4),
                       end=round(t + len(x) / SR, 4)))
        add(x)
        add(np.zeros(int(GAP * SR), np.float32))
        if t - last_chirp > CHIRP_EVERY:
            add(np.zeros(int(0.6 * SR), np.float32))
            chirps.append(t)
            add(c)
            add(np.zeros(int(1.5 * SR), np.float32))
            last_chirp = t
    add(np.zeros(int(0.6 * SR), np.float32))
    chirps.append(t)
    add(c)
    add(np.zeros(SR, np.float32))
    y = np.concatenate(parts)
    if crowd is not None:
        n0, n1 = int(chirps[0] * SR + len(c) + 0.5 * SR), int(chirps[-1] * SR - 0.5 * SR)
        b = babble_track(n1 - n0, crowd, r, r.randint(3, 8) if not cafe else 14)
        if cafe:
            rng = np.random.default_rng(r.randrange(1 << 30))
            for _ in range(int((n1 - n0) / SR * 1.5)):  # dish clatter
                L = int(SR * r.uniform(0.02, 0.12))
                s = r.randrange(0, max(1, n1 - n0 - L))
                b[s:s + L] += (rng.standard_normal(L) * np.exp(-np.linspace(0, 8, L)) * rms(b) * 3).astype(np.float32)
        # per-utterance SNR: scale the babble piecewise (smoothly) so each utterance gets its own drawn SNR
        g = np.ones(n1 - n0, np.float32)
        for u in tl:
            s = snr[0] + (snr[1] - snr[0]) * r.random()
            u["snr"] = round(s, 1)
            a, e = int(u["start"] * SR) - n0, int(u["end"] * SR) - n0
            seg = b[max(a, 0):max(e, 1)]
            g[max(a - int(0.45 * SR), 0):e + int(0.45 * SR)] = (10 ** (-20 / 20) / (rms(seg) + 1e-9)) / (10 ** (s / 20))
        from scipy.ndimage import uniform_filter1d
        g = uniform_filter1d(g, int(0.2 * SR))
        y[n0:n1] += b * g
        u0 = [u for u in tl]
        for u in u0:
            u["noise"] = "cafe" if cafe else "babble"
    pk = np.abs(y).max()
    if pk > 0.98:
        y *= 0.98 / pk
    sf.write(out_dir / f"{name}.wav", y, SR, subtype="PCM_16")
    meta = dict(block=name, sr=SR, seconds=round(len(y) / SR, 3), chirps=[round(x, 4) for x in chirps],
                chirp=dict(dur=0.4, f0=400, f1=6000), utts=tl)
    json.dump(meta, open(out_dir / f"{name}.json", "w"), indent=1)
    print(f"{name}: {len(tl)} utts, {len(y) / SR / 60:.1f} min, {len(chirps)} chirps")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/roplay-cb/speech"))
    ap.add_argument("--n-levels", type=int, default=120)
    ap.add_argument("--n-overlap", type=int, default=100)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1218)
    ap.add_argument("--extra", action="store_true",
                    help="only s6_mixed: 100 training utterances of the long categories, none used by another block")
    a = ap.parse_args()
    root = Path(a.root)
    out = root / "playback"
    out.mkdir(exist_ok=True)
    r = random.Random(a.seed)
    tr = [json.loads(l) for p in sorted(root.glob("meta/clean_train*.jsonl")) for l in open(p)]  # + shard files
    te = [json.loads(l) for l in open(root / "meta/clean_test.jsonl")]
    tr = [u for u in tr if 0.8 < u["seconds"] < 6.0]
    r.shuffle(tr)
    # spread over speakers: at most 1 per speaker per set where possible
    def pick(pool, n, used):
        seen, outl = set(), []
        for u in pool:
            if u["id"] in used or u["speaker"] in seen:
                continue
            outl.append(u)
            seen.add(u["speaker"])
            used.add(u["id"])
            if len(outl) == n:
                break
        if len(outl) < n:  # more than one per speaker
            for u in pool:
                if u["id"] not in used:
                    outl.append(u)
                    used.add(u["id"])
                    if len(outl) == n:
                        break
        return outl
    used = set()
    pilot = pick(tr, 24, used)
    A = pick(tr, a.n_levels, used)
    B = pick(tr, a.n_overlap, used)
    # held-out: every stt1212 line, then a spread of the rest by category
    te_s = [u for u in te if u["cat"] == "stt1212"]
    rest = [u for u in te if u["cat"] != "stt1212"]
    r.shuffle(rest)
    T = te_s + pick(rest, a.n_test - len(te_s), set())
    T.sort(key=lambda u: u["id"])
    r.shuffle(T)
    crowd_m = [json.loads(l) for l in open(root / "meta/clean_crowd.jsonl")]
    crowd = [load(root / "clean/crowd" / f"{c['id']}.flac") for c in crowd_m]
    crowd = [x * (10 ** (-20 / 20) / rms(x)) for x in crowd]
    # the robot's own lines for the Thor to play (s3_overlap, s4_robot): 16 kHz mono 16-bit WAV
    (out / "robot").mkdir(exist_ok=True)
    for l in open(root / "meta/clean_robot.jsonl"):
        u = json.loads(l)
        x = load(root / "clean/robot" / f"{u['id']}.flac", 16000)
        x = x * (10 ** (-16 / 20) / rms(x))
        sf.write(out / "robot" / f"{u['id']}.wav", np.clip(x, -0.98, 0.98), 16000, subtype="PCM_16")
    if a.extra:
        # 12-18: sets A/B were drawn while generation (sorted by text length) had only done the shortest texts, so
        # s1-s3 hold stop / yes-no / greeting words. This block adds the long categories, played plain at one level.
        used_ids = {u["id"] for b in ("pilot", "s1_levels", "s3_overlap") for u in json.load(open(out / f"{b}.json"))["utts"]}
        long_ = [u for u in tr if u["cat"] not in ("stop", "readback", "greet") and u["id"] not in used_ids]
        build("s6_mixed", pick(long_, 100, set(used_ids)), root, out)
        return 0
    build("pilot", pilot, root, out)
    build("s1_levels", A, root, out)
    build("s2_babble", A, root, out, crowd, (3, 15), random.Random(a.seed + 2))
    build("s3_overlap", B, root, out)
    build("s4_silence", [], root, out, silence_s=180)
    build("s4_robot", [], root, out, silence_s=90)
    build("s5_test", T, root, out)
    build("s5_test_noisy", T, root, out, crowd, (3, 12), random.Random(a.seed + 3), cafe=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
