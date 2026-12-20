"""Baseline: the current STT on the held-out robot-played test set (and the clean / software-augmented copies).
Word error rate and item-name accuracy, by scenario. Runs on the Spark (venv_asr: NeMo).

    python scripts/speech/stt_eval.py --root ~/roplay-cb/speech --set robot  [--audio beam|raw0] [--backend nemotron|nemotron+boost|parakeet|whisper]
    python scripts/speech/stt_eval.py --root ~/roplay-cb/speech --set clean    (the TTS audio itself: the ceiling)
    python scripts/speech/stt_eval.py --root ~/roplay-cb/speech --set aug      (software scenes of the test set)

robot: <root>/robot/manifest.jsonl (align.py cut --out <root>/robot) rows whose split is test (s5_test*, the held-out speakers and texts).
       --all-robot also scores the training-split rows played through the robot (s1-s3: more data on levels/overlap).
Nemotron runs exactly as live: the repo's NemotronStreamingSTT (cache-aware streaming, 560 ms lookahead), fed in its
own chunks. +boost = the live session's always-on words (configs/vocab core + fast_food).
WER: roplay/runtime/g2/voice/bench/stt_bench.py's normaliser and edit distance. Item-name accuracy: per item name said
(texts.py `items`), whether the normalised hypothesis contains it as whole words.
Writes <root>/results/stt_<set>_<backend>_<audio>.json (per row + per scenario).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def norm(t):
    from roplay.runtime.g2.voice.bench.stt_bench import norm as n
    t = n(t)
    t = re.sub(r"\b(uh|um|er|erm|hmm|uhh|umm|mm|ah|oh)\b", " ", t)  # fillers don't count either way
    return " ".join(t.split())


def wer_counts(ref, hyp):
    r, h = norm(ref).split(), norm(hyp).split()
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (r[i - 1] != h[j - 1]))
    return d[len(h)], len(r)


def item_hits(items, hyp):
    h = " " + norm(hyp) + " "
    alias = {"rubik's cube": ["rubik's cube", "rubiks cube", "rubik cube"], "coca cola": ["coca cola", "coke"],
             "t shirt": ["t shirt", "tshirt"]}
    out = []
    for it in items:
        k = norm(it)
        out.append(any(f" {a} " in h for a in alias.get(k, [k])))
    return out


def load_audio(p, chan=None):
    import soundfile as sf
    x, sr = sf.read(p, dtype="float32")
    if x.ndim > 1:
        x = x[:, chan or 0]
    if sr != 16000:
        from scipy.signal import resample_poly
        g = np.gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    return x


def backend(name, model=""):
    from roplay.voice.types import Audio
    if name.startswith("nemotron"):
        from roplay.voice.backends.stt_nemotron import MODEL, NemotronStreamingSTT
        boost = []
        if name.endswith("+boost"):
            from roplay.voice.vocab import load_list
            boost = load_list("core") + load_list("fast_food")
        if model:  # a fine-tuned .nemo: same class, same streaming path, only the weights differ
            import nemo.collections.asr as nemo_asr
            nemo_asr.models.ASRModel.from_pretrained = classmethod(
                lambda cls, model_name, **k: nemo_asr.models.ASRModel.restore_from(model_name, map_location="cpu"))
        s = NemotronStreamingSTT(model=model or MODEL, boost=boost)

        def f(x):
            sess = s.session()
            for i in range(0, len(x), s.chunk_samples):
                sess.feed(Audio(x[i:i + s.chunk_samples], 16000))
            return sess.finish().text
        return f
    if name == "parakeet":
        from roplay.voice.backends.stt_parakeet import ParakeetSTT
        s = ParakeetSTT()
        return lambda x: s.transcribe(Audio(x, 16000)).text
    if name == "whisper":
        from roplay.voice.backends.stt_whisper import WhisperSTT
        s = WhisperSTT()
        return lambda x: s.transcribe(Audio(x, 16000)).text
    raise SystemExit(name)


def rows_for(root: Path, which: str, all_robot: bool):
    if which == "robot":
        rows = [json.loads(l) for l in open(root / "robot/manifest.jsonl")]
        rows = [r for r in rows if "text" in r]  # (noise / echo stretches have no words)
        return [r for r in rows if all_robot or r.get("split") == "test"]
    if which == "clean":
        rows = [json.loads(l) for l in open(root / "meta/clean_test.jsonl")]
        for r in rows:
            r.update(scenario="clean_tts", beam=str(root / "clean/test" / f"{r['id']}.flac"))
        return rows
    if which == "aug":
        rows = [json.loads(l) for l in open(root / "meta/aug_test.jsonl")]
        for r in rows:
            r.update(scenario="aug_" + r["tags"]["scene"], beam=r["path"])
        return rows
    if which.startswith("manifest:"):  # any NeMo manifest (e.g. the LibriSpeech / Common Voice forgetting checks)
        p = Path(which.split(":", 1)[1])
        rows = [json.loads(l) for l in open(p)]
        for i, r in enumerate(rows):
            r.setdefault("id", Path(r["audio_filepath"]).stem)
            r.update(scenario=r.get("tag") or p.stem, beam=r["audio_filepath"])
        return rows
    raise SystemExit(which)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path.home() / "roplay-cb/speech"))
    ap.add_argument("--set", default="robot")
    ap.add_argument("--audio", default="beam", help="beam | raw0 (mic 0 of the raw capture)")
    ap.add_argument("--backend", default="nemotron")
    ap.add_argument("--all-robot", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default="", help="a .nemo path (fine-tuned Nemotron); '' = the released one")
    ap.add_argument("--out", default="", help="result path; default results/stt_<set>_<backend>_<audio>.json")
    a = ap.parse_args()
    root = Path(a.root)
    rows = rows_for(root, a.set, a.all_robot)
    if a.limit:
        rows = rows[:a.limit]
    f = backend(a.backend, a.model)
    out = []
    t0 = time.time()
    for i, r in enumerate(rows):
        p = r["raw"] if a.audio == "raw0" and "raw" in r else r["beam"]
        x = load_audio(p, 0)
        hyp = f(x)
        e, n = wer_counts(r["text"], hyp)
        out.append(dict(id=r["id"], tag=r.get("tag"), scenario=r.get("scenario"), volume=r.get("volume"),
                        cat=r.get("cat"), accent=r.get("accent"), text=r["text"], hyp=hyp, err=e, n=n,
                        items=r.get("items", []), item_hits=item_hits(r.get("items", []), hyp),
                        sof=r.get("speech_over_floor_db"), overlap=r.get("robot_overlap"), snr=r.get("snr")))
        if i % 50 == 0:
            print(f"{i}/{len(rows)} {time.time() - t0:.0f}s  {r['text']!r} -> {hyp!r}", flush=True)

    def summ(rs):
        E, N = sum(x["err"] for x in rs), sum(x["n"] for x in rs)
        hits = [h for x in rs for h in x["item_hits"]]
        return dict(n=len(rs), words=N, wer=round(100 * E / max(N, 1), 1),
                    items=len(hits), item_acc=round(100 * sum(hits) / max(len(hits), 1), 1) if hits else None)
    groups = defaultdict(list)
    for x in out:
        groups[x["tag"] or x["scenario"]].append(x)
        groups["ALL"].append(x)
    by_cat = defaultdict(list)
    for x in out:
        by_cat[x["cat"]].append(x)
    res = dict(set=a.set, backend=a.backend, audio=a.audio, by_tag={k: summ(v) for k, v in sorted(groups.items())},
               by_cat={k: summ(v) for k, v in sorted(by_cat.items())}, rows=out)
    (root / "results").mkdir(exist_ok=True)
    p = Path(a.out) if a.out else root / "results" / f"stt_{a.set}{'_all' if a.all_robot else ''}_{a.backend}_{a.audio}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(p, "w"), indent=1)
    for k, v in res["by_tag"].items():
        print(f"{k:28s} n={v['n']:4d} WER {v['wer']:5.1f}%  items {v['item_acc']}% of {v['items']}")
    print("wrote", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
