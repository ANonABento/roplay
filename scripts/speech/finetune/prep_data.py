"""Manifests for the Nemotron streaming fine-tune, from our data plus the approved external sets (fetch_data.sh).

Writes into <root>/finetune/data/:
  ours_tts.json    our synthetic speakers (clean + software scenes) from manifests/train.json
  ours_robot.json  the robot-recorded training utterances (beam + raw mic 0), oversampled by the loader weight
  cv100.json       ~100 h Common Voice 17 English, spread across accents (round-robin over accents, <= N clips
                   per speaker), decoded to 16 kHz mono FLAC under ext/cv17_flac
  ls100.json       LibriSpeech train-clean-100 (text sentence-cased: the model writes casing + punctuation)
  test_ls.json     500 LibriSpeech test-clean utterances (forgetting check)
  test_cv.json     500 Common Voice test utterances across accents (forgetting check)
  noise_cuts.jsonl.gz  lhotse cuts: MUSAN noise + the robot's own fan / room-tone stretches (mic 0)
  rirs.jsonl.gz        lhotse RecordingSet: OpenSLR 28 real RIRs + simulated small / medium rooms

  venv_asr/bin/python -I prep_data.py [--root ~/roplay-cb/speech] [--workers 6] [--only cv,ls,...]
Each part is skipped if its output exists (delete it to rebuild).
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

RATE = 16000


def write_manifest(p: Path, rows):
    tmp = p.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.rename(p)
    h = sum(r["duration"] for r in rows) / 3600
    print(f"{p.name}: {len(rows)} rows, {h:.1f} h", flush=True)


def ours(root: Path, out: Path):
    rows = [json.loads(l) for l in open(root / "manifests/train.json")]
    tts = [r for r in rows if r["kind"] in ("clean", "aug")]
    rob = [r for r in rows if r["kind"].startswith("robot")]
    write_manifest(out / "ours_tts.json", tts)
    write_manifest(out / "ours_robot.json", rob)


def sentence_case(t: str) -> str:
    t = t.lower()
    t = re.sub(r"\bi\b", "I", t)
    t = re.sub(r"\bi'(m|ll|ve|d)\b", lambda m: "I'" + m.group(1), t)
    return t[:1].upper() + t[1:] + "."


def librispeech(root: Path, out: Path, split: str, name: str, sample: int = 0, max_dur: float = 20.0):
    base = root / "ext/LibriSpeech" / split
    rows = []
    for tf in sorted(base.rglob("*.trans.txt")):
        for line in open(tf):
            uid, text = line.strip().split(" ", 1)
            p = tf.parent / f"{uid}.flac"
            d = sf.info(str(p)).duration
            if d <= max_dur:
                rows.append(dict(audio_filepath=str(p), duration=round(d, 3), text=sentence_case(text),
                                 kind="librispeech", speaker=uid.split("-")[0], tag=name))
    if sample:
        random.Random(0).shuffle(rows)
        rows = rows[:sample]
    write_manifest(out / f"{name}.json", rows)


def _decode(args):
    """One CV clip: mp3 bytes -> 16 kHz mono FLAC. Returns the duration or None."""
    b, dst = args
    try:
        x, sr = sf.read(io.BytesIO(b), dtype="float32")
        if x.ndim > 1:
            x = x.mean(1)
        if sr != RATE:
            from scipy.signal import resample_poly
            g = np.gcd(sr, RATE)
            x = resample_poly(x, RATE // g, sr // g).astype(np.float32)
        # Common Voice clips carry ~0.5-1 s of silence at both ends; trim to 0.25 s around the speech
        e = np.convolve(x * x, np.ones(320) / 320, mode="same")
        on = np.where(e > max(e.max() * 1e-3, 1e-7))[0]
        if len(on):
            x = x[max(on[0] - 4000, 0):on[-1] + 4000]
        if len(x) < RATE * 0.5:
            return None
        sf.write(dst, x, RATE, format="FLAC")
        return len(x) / RATE
    except Exception:
        return None


def common_voice(root: Path, out: Path, workers: int, hours: float = 100.0, per_speaker: int = 25):
    import pyarrow.parquet as pq
    src = root / "ext/cv17/en"
    dst = root / "ext/cv17_flac"
    dst.mkdir(parents=True, exist_ok=True)

    def collect(files, cols=("path", "sentence", "accent", "client_id", "up_votes", "down_votes")):
        meta = []
        for f in files:
            t = pq.read_table(f, columns=list(cols)).to_pylist()
            for i, r in enumerate(t):
                if r["up_votes"] > r["down_votes"] and r["sentence"]:
                    r["file"], r["row"] = str(f), i
                    meta.append(r)
        return meta

    def pick(meta, budget_clips, cap):
        by_acc = defaultdict(list)
        rng = random.Random(0)
        rng.shuffle(meta)
        for r in meta:
            a = (r["accent"] or "").strip().lower() or "unspecified"
            by_acc[a].append(r)
        per_spk = defaultdict(int)
        chosen, queues = [], {a: iter(v) for a, v in by_acc.items()}
        while queues and len(chosen) < budget_clips:  # round-robin over accents
            for a in list(queues):
                for r in queues[a]:
                    if per_spk[r["client_id"]] < cap:
                        per_spk[r["client_id"]] += 1
                        chosen.append(r)
                        break
                else:
                    del queues[a]
                if len(chosen) >= budget_clips:
                    break
        return chosen

    def decode(chosen, name, tag):
        by_file = defaultdict(list)
        for r in chosen:
            by_file[r["file"]].append(r)
        rows = []
        with ProcessPoolExecutor(workers) as ex:
            for f, rs in by_file.items():
                audio = pq.read_table(f, columns=["audio"]).column("audio").to_pylist()
                jobs = [(audio[r["row"]]["bytes"], str(dst / (Path(r["path"]).stem + ".flac"))) for r in rs]
                for r, d in zip(rs, ex.map(_decode, jobs, chunksize=32)):
                    if d:
                        rows.append(dict(audio_filepath=str(dst / (Path(r["path"]).stem + ".flac")),
                                         duration=round(d, 3), text=r["sentence"].strip(), kind="cv",
                                         accent=(r["accent"] or "").strip() or "unspecified",
                                         speaker=r["client_id"][:12], tag=tag))
                print(f"  {Path(f).name}: {len(rows)} clips", flush=True)
        write_manifest(out / name, rows)

    train_files = sorted(src.glob("train-*.parquet"))
    meta = collect(train_files)
    print(f"cv train candidates: {len(meta)} clips from {len(train_files)} shards", flush=True)
    decode(pick(meta, int(hours * 3600 / 4.5), per_speaker), "cv100.json", "cv")  # ~4.5 s per trimmed clip
    test = collect(sorted(src.glob("test-*.parquet")))
    decode(pick(test, 500, 3), "test_cv.json", "test_cv")


def noise(root: Path, out: Path):
    from lhotse import CutSet, Recording, RecordingSet
    mono = root / "finetune/data/robot_noise_mono"
    mono.mkdir(parents=True, exist_ok=True)
    recs = []
    for p in sorted((root / "robot/noise").glob("*.flac")):
        x, sr = sf.read(str(p), dtype="float32")
        q = mono / p.name
        sf.write(str(q), x[:, 0] if x.ndim > 1 else x, sr)
        for k in range(150):  # the robot's own fan noise (~90 s): repeated so it is ~1/3 of the noise draws
            recs.append(Recording.from_file(str(q), recording_id=f"robot_{p.stem}_{k}"))
    for p in sorted((root / "ext/musan/noise").rglob("*.wav")):
        recs.append(Recording.from_file(str(p)))
    CutSet.from_manifests(recordings=RecordingSet.from_recordings(recs)).to_file(out / "noise_cuts.jsonl.gz")
    print(f"noise_cuts: {len(recs)} recordings", flush=True)

    base = root / "ext/RIRS_NOISES"
    rirs = [base / "real_rirs_isotropic_noises" / l.split()[-1].split("/", 1)[-1]
            for l in open(base / "real_rirs_isotropic_noises/rir_list")]
    sim = []
    for room in ("smallroom", "mediumroom"):
        sim += [base / "simulated_rirs" / l.split()[-1].split("simulated_rirs/", 1)[-1]
                for l in open(base / "simulated_rirs" / room / "rir_list")]
    random.Random(0).shuffle(sim)
    rec = [Recording.from_file(str(p), recording_id=f"rir_{i}") for i, p in enumerate(rirs + sim[:3000]) if p.exists()]
    RecordingSet.from_recordings(rec).to_file(out / "rirs.jsonl.gz")
    print(f"rirs: {len(rec)} ({len(rirs)} real listed)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path.home() / "roplay-cb/speech"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", default="ours,ls,lstest,cv,noise")
    a = ap.parse_args()
    root = Path(a.root)
    out = root / "finetune/data"
    out.mkdir(parents=True, exist_ok=True)
    only = set(a.only.split(","))
    if "ours" in only and not (out / "ours_robot.json").exists():
        ours(root, out)
    if "lstest" in only and not (out / "test_ls.json").exists():
        librispeech(root, out, "test-clean", "test_ls", sample=500, max_dur=35)
    if "ls" in only and not (out / "ls100.json").exists():
        librispeech(root, out, "train-clean-100", "ls100")
    if "cv" in only and not (out / "test_cv.json").exists():
        common_voice(root, out, a.workers)
    if "noise" in only and not (out / "rirs.jsonl.gz").exists():
        noise(root, out)


if __name__ == "__main__":
    main()
