"""First real-data pass of the Ray-Ban video -> task pipeline (2026-12-08 clips: clearing a table into a tub).

Everything runs locally on the Mac (the clips show the user's hands and voice: no frame or audio leaves the
machine). Stages, each a subcommand, each in the interpreter that has its model:

    decode   (any python + ~/bin/ffmpeg)   HEVC Main10 HLG bt2020 -> SDR jpgs at --fps (zscale + hable tone map),
                                            audio -> 16 kHz mono wav
    stt      (~/.venvs/roplay-rayban: mlx-whisper, whisper-large-v3-turbo, MIT)  words with times
    hands    (~/.venvs/roplay-rayban: MediaPipe HandLandmarker, Apache-2.0)      21 joints + handedness / frame
    objects  (~/.venvs/roplay-eyes: SAM 3 8-bit on MLX, the eyes stack's model)  text-prompt masks at 5 fps:
                                            "object" + "grey tub" + the 2 names that found most on frame 0,
                                            all names every 1 s
    events   (repo .venv, numpy + cv2)      camera motion, item tracks, pick events -> Take JSON per clip
                                            (roplay/vid2sim/tasks.py format) + per-pick facts + contact sheets
    summary  (repo .venv)                   the table across clips (markdown + json), scored against the hand
                                            labels in out/manual_gt.json, + priors across picks
    publish  (repo .venv)                   specs, summary, labels, 3 downscaled sheets -> docs/research/vid2sim_rayban_1208/

Data: raw clips in ~/roplay_data/rayban_1208/*.mp4, everything derived in ~/roplay_data/rayban_1208/out/.

    python scripts/vid2sim/rayban_pass.py decode
    ~/.venvs/roplay-rayban/bin/python scripts/vid2sim/rayban_pass.py stt
    ~/.venvs/roplay-rayban/bin/python scripts/vid2sim/rayban_pass.py hands
    ~/.venvs/roplay-eyes/bin/python scripts/vid2sim/rayban_pass.py objects
    python scripts/vid2sim/rayban_pass.py events
    python scripts/vid2sim/rayban_pass.py summary
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DATA = Path(os.path.expanduser("~/roplay_data/rayban_1208"))
OUT = DATA / "out"
FFMPEG = os.path.expanduser("~/bin/ffmpeg")
HAND_MODEL = DATA / "models" / "hand_landmarker.task"  # MediaPipe hand landmarker (Apache-2.0)
# HLG (arib-std-b67, bt2020) -> linear -> bt709 primaries -> hable tone map -> bt709 SDR, then downscale
TONEMAP = ("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,"
           "zscale=t=bt709:m=bt709:r=tv,format=yuv420p")
WIDTH = 768

# SAM 3 phrases. Every SAM 3 frame: a generic "object" (finds the table's items, the black sock the word
# "sock" misses, and things no list names) and the tub. Every --name-every s: the item names, to label tracks.
EVERY = ["object", "grey tub"]
NAMES = ["can", "cup", "white cube", "rubik's cube", "sock", "marker", "basket", "toy", "bottle"]


def clips(sel=None):
    cs = sorted(DATA.glob("*.mp4"))
    return [c for c in cs if not sel or any(s in c.stem for s in sel)]


def timed(path: Path, stage: str, seconds: float):
    f = OUT / "runtime.json"
    d = json.loads(f.read_text()) if f.exists() else {}
    d.setdefault(path.stem, {})[stage] = round(seconds, 2)
    f.write_text(json.dumps(d, indent=1))


# --- decode -------------------------------------------------------------------------------------

def cmd_decode(a):
    for c in clips(a.clips):
        fd = OUT / "frames" / c.stem
        fd.mkdir(parents=True, exist_ok=True)
        t = time.time()
        subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-threads", "2", "-i", str(c),
                        "-vf", f"fps={a.fps},{TONEMAP},scale={WIDTH}:-2", "-q:v", "3", str(fd / "%04d.jpg")], check=True)
        (OUT / "audio").mkdir(exist_ok=True)
        subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", str(c), "-vn", "-ac", "1",
                        "-ar", "16000", str(OUT / "audio" / f"{c.stem}.wav")], check=True)
        n = len(list(fd.glob("*.jpg")))
        (fd / "meta.json").write_text(json.dumps({"fps": a.fps, "n": n, "width": WIDTH, "src": c.name}))
        timed(c, "decode", time.time() - t)
        print(c.stem, n, "frames", f"{time.time() - t:.1f}s")


# Whisper's stock lines on silence / noise (never trusted as narration)
WHISPER_STOCK = {"thank you", "thanks for watching", "you", "bye", "i have a look", "so"}


# --- speech -------------------------------------------------------------------------------------

def cmd_stt(a):
    import mlx_whisper

    for c in clips(a.clips):
        t = time.time()
        # the glasses' mic is quiet (-50 dB mean on these clips): high-pass + dynamic normalisation first
        wav = OUT / "audio" / f"{c.stem}.norm.wav"
        subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", str(OUT / "audio" / f"{c.stem}.wav"),
                        "-af", "highpass=f=100,dynaudnorm=f=150:g=15:m=30", str(wav)], check=True)
        r = mlx_whisper.transcribe(str(wav), path_or_hf_repo="mlx-community/whisper-large-v3-turbo",
                                   word_timestamps=True, language="en", condition_on_previous_text=False, temperature=0.0)
        segs, words, seen = [], [], set()
        for s in r["segments"]:
            txt = s["text"].strip()
            # Whisper on near-silence repeats a stock phrase with a low log-prob: keep a segment only if
            # it's confident, says something, and isn't a repeat of an earlier one
            ok = bool(txt) and s["avg_logprob"] > -0.6 and s["no_speech_prob"] < 0.5 and s["compression_ratio"] < 2.4 \
                and txt.lower() not in seen and txt.lower().strip(" .!") not in WHISPER_STOCK
            seen.add(txt.lower())
            segs.append({"t0": round(s["start"], 2), "t1": round(s["end"], 2), "text": txt,
                         "avg_logprob": round(s["avg_logprob"], 2), "no_speech": round(s["no_speech_prob"], 2), "kept": ok})
            if ok:
                words += [{"w": w["word"].strip(), "t0": round(w["start"], 2), "t1": round(w["end"], 2),
                           "p": round(w.get("probability", 0), 2)} for w in s.get("words", [])]
        (OUT / "stt").mkdir(exist_ok=True)
        (OUT / "stt" / f"{c.stem}.json").write_text(json.dumps({"text": " ".join(w["w"] for w in words), "segments": segs,
                                                                "words": words}, indent=1))
        timed(c, "stt", time.time() - t)
        print(c.stem, "kept:", repr(" ".join(w["w"] for w in words)), f"({len(segs)} segments)", f"{time.time() - t:.1f}s")


# --- hands --------------------------------------------------------------------------------------

def cmd_hands(a):
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    for c in clips(a.clips):
        fd = OUT / "frames" / c.stem
        meta = json.loads((fd / "meta.json").read_text())
        opts = vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(HAND_MODEL)),
                                            running_mode=vision.RunningMode.VIDEO, num_hands=2,
                                            min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3,
                                            min_tracking_confidence=0.3)
        t = time.time()
        rows = []
        with vision.HandLandmarker.create_from_options(opts) as lm:
            for i in range(meta["n"]):
                im = cv2.imread(str(fd / f"{i + 1:04d}.jpg"))[:, :, ::-1].copy()
                h, w = im.shape[:2]
                r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=im), int(i * 1000 / meta["fps"]))
                hs = []
                for k, l in enumerate(r.hand_landmarks):
                    hd = r.handedness[k][0]
                    hs.append({"mp_label": hd.category_name, "score": round(hd.score, 3),
                               "uv": [[round(p.x * w, 1), round(p.y * h, 1)] for p in l],
                               "world": [[round(p.x, 4), round(p.y, 4), round(p.z, 4)] for p in r.hand_world_landmarks[k]]})
                rows.append(hs)
        (OUT / "hands").mkdir(exist_ok=True)
        (OUT / "hands" / f"{c.stem}.json").write_text(json.dumps({"fps": meta["fps"], "frames": rows}))
        timed(c, "hands", time.time() - t)
        print(c.stem, sum(len(r) > 0 for r in rows), "/", len(rows), "frames with a hand", f"{time.time() - t:.1f}s")


# --- objects (SAM 3 text prompts) ----------------------------------------------------------------

def prompts_for(stem: str):
    """The transcript's item nouns first, then the name list."""
    from roplay.vid2sim.rayban import items_from_words

    f = OUT / "stt" / f"{stem}.json"
    said = items_from_words(json.loads(f.read_text())["words"]) if f.exists() else []
    out = []
    for p in [x["item"] for x in said] + NAMES:
        if p not in out:
            out.append(p)
    return out


def _rle(m: np.ndarray):
    """Run-length (column-major-free) of a bool mask, as [start, length, ...] over the flat array."""
    f = np.concatenate([[0], m.ravel().astype(np.int8), [0]])
    d = np.flatnonzero(np.diff(f))
    return np.c_[d[0::2], d[1::2] - d[0::2]].ravel().tolist()


def cmd_objects(a):
    import cv2
    from roplay.perception.eyes.segment import MlxSam3

    seg = MlxSam3()
    for c in clips(a.clips):
        fd = OUT / "frames" / c.stem
        meta = json.loads((fd / "meta.json").read_text())
        step = max(1, int(round(meta["fps"] / a.fps)))
        names = prompts_for(c.stem)
        name_step = max(step, int(round(a.name_every * meta["fps"])))
        t = time.time()
        rows = []
        every = list(EVERY)
        for i in range(0, meta["n"], step):
            phrases = every + [p for p in names if p not in every] if (i % name_step == 0 or i + step >= meta["n"]) else every
            im = cv2.imread(str(fd / f"{i + 1:04d}.jpg"))[:, :, ::-1].copy()
            small = cv2.resize(im, (im.shape[1] // a.down, im.shape[0] // a.down), interpolation=cv2.INTER_AREA)
            enc = seg.encode(small)
            dets = []
            for ph in phrases:
                for m in seg.text(enc, ph, threshold=a.thr):
                    if m.mask.sum() < 30:
                        continue
                    dets.append({"label": ph, "score": round(float(m.score), 3),
                                 "box": [int(v * a.down) for v in m.box], "shape": list(m.mask.shape), "rle": _rle(m.mask)})
            rows.append({"i": i, "t": round(i / meta["fps"], 2), "dets": dets})
            if i == 0 and a.adapt:
                # "object" can miss items standing in a crowd (6 cans side by side came back as one
                # blob or nothing): the names that found the most items on the first frame join every frame
                cnt = {}
                for d in dets:
                    if d["label"] in names:
                        cnt[d["label"]] = cnt.get(d["label"], 0) + 1
                every += sorted(cnt, key=lambda p: -cnt[p])[:a.adapt]
            print(f"  {c.stem} {i}/{meta['n']} {len(dets)} dets", flush=True)
        (OUT / "objects").mkdir(exist_ok=True)
        (OUT / "objects" / f"{c.stem}.json").write_text(json.dumps({"fps": meta["fps"], "step": step, "down": a.down,
                                                                    "names": names, "every": every, "frames": rows}))
        timed(c, "objects", time.time() - t)
        print(c.stem, len(rows), "frames", f"{time.time() - t:.1f}s", flush=True)


# --- events / sheets / summary -------------------------------------------------------------------

def cmd_events(a):
    from roplay.vid2sim import rayban

    for c in clips(a.clips):
        t = time.time()
        res = rayban.run_clip(OUT, c.stem)
        timed(c, "events", time.time() - t)
        (OUT / "specs").mkdir(exist_ok=True)
        (OUT / "specs" / f"{c.stem}.json").write_text(json.dumps(res, indent=1))
        rayban.contact_sheet(OUT, c.stem, res, OUT / "sheets" / f"{c.stem}.jpg")
        print(c.stem, [(p["item"], p["hand"], p["t_grasp"], p["t_release"]) for p in res["picks"]])


def cmd_summary(a):
    from roplay.vid2sim import rayban

    md, js = rayban.summary(OUT)
    (OUT / "summary.md").write_text(md)
    (OUT / "summary.json").write_text(json.dumps(js, indent=1))
    print(md)


def cmd_publish(a):
    """The small results into the repo: specs, summary, hand labels, a few contact sheets (downscaled)."""
    import shutil

    import cv2

    dst = ROOT / "docs" / "research" / "vid2sim_rayban_1208"
    (dst / "specs").mkdir(parents=True, exist_ok=True)
    for f in (OUT / "specs").glob("*.json"):
        shutil.copy(f, dst / "specs" / f.name)
    for name in ("summary.md", "summary.json", "manual_gt.json", "runtime.json"):
        if (OUT / name).exists():
            shutil.copy(OUT / name, dst / name)
    for c in clips(a.clips or ["8a4fa535", "1615fd6e", "df4f8805"]):
        im = cv2.imread(str(OUT / "sheets" / f"{c.stem}.jpg"))
        cv2.imwrite(str(dst / f"sheet_{c.stem[-8:]}.jpg"), cv2.resize(im, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 70])
    print("->", dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("decode", "stt", "hands", "objects", "events", "summary", "publish"):
        p = sub.add_parser(name)
        p.add_argument("--clips", nargs="*", default=None, help="substrings of clip names (default: all)")
        if name == "decode":
            p.add_argument("--fps", type=float, default=10.0)
        if name == "objects":
            p.add_argument("--fps", type=float, default=5.0, help="SAM 3 rate (every n-th decoded frame)")
            p.add_argument("--down", type=int, default=1, help="downscale the frame before SAM 3")
            p.add_argument("--thr", type=float, default=0.4)
            p.add_argument("--name-every", type=float, default=1.0, help="seconds between frames that also get the name prompts")
            p.add_argument("--adapt", type=int, default=2, help="names that found the most items on frame 0 run every frame (0 = off)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
