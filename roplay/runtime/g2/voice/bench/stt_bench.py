"""STT bake-off on real G2 turns (beamformed audio saved by the live loop).

    python stt_bench.py nemotron parakeet whisper whisper+menu qwen3asr-1.7b qwen3asr-1.7b+menu ...

Per backend: WER over the labelled turns, accuracy on the menu words, warm latency after end of
speech (offline models: the whole transcribe; streaming: finish() after feeding chunk by chunk).
Writes results/<backend>.json.
"""
import gc
import json
import os
import re
import sys
import time

import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__))
HERE = os.environ.get("ROPLAY_BENCH", "/data/roplay/bench")  # results, samples, gguf weights
TURNS = os.environ.get("ROPLAY_BENCH_TURNS", "/data/roplay/bench/turns_1128")  # refs.json labels these
# (turn_000-008 were overwritten by a restart before they were copied: refs for them are kept, files gone)
MENU = ("Fast-food counter. Menu: Classic Burger, Cheeseburger, Veggie Burger, Chicken Wrap, fries, "
        "onion rings, Coke, Coca-Cola, cola, lemonade, iced tea, milkshake, combo meal.")
KEY = {"coke", "cola", "coca", "combo", "drinks", "burgers", "menu", "two", "wait", "stop"}


def norm(t):
    t = t.lower().replace("-", " ").replace("uh huh", "uhhuh")
    t = re.sub(r"[^a-z0-9' ]", " ", t)
    t = t.replace("colour", "color")
    return " ".join({"2": "two", "4": "four", "1": "one"}.get(w, w) for w in t.split())


def wer_counts(ref, hyp):
    r, h = norm(ref).split(), norm(hyp).split()
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (r[i - 1] != h[j - 1]))
    return d[len(h)], len(r)


def load(name):
    """-> (transcribe(audio_np16k) -> text, streaming: bool)"""
    menu = name.endswith("+menu")
    base = name.replace("+menu", "")
    from roplay.voice.types import Audio
    if base in ("nemotron", "nemotron35"):
        from roplay.voice.backends.stt_nemotron import NemotronStreamingSTT
        s = NemotronStreamingSTT(**({"model": "nvidia/nemotron-3.5-asr-streaming-0.6b"} if base == "nemotron35" else {}))

        def f(x):
            sess = s.session()
            for i in range(0, len(x), s.chunk_samples):
                sess.feed(Audio(x[i:i + s.chunk_samples], 16000))
            t = time.perf_counter()
            text = sess.finish().text
            return text, time.perf_counter() - t
        return f
    if base == "parakeet":
        from roplay.voice.backends.stt_parakeet import ParakeetSTT
        s = ParakeetSTT()
        return lambda x: s.transcribe(Audio(x, 16000)).text
    if base == "whisper":
        from roplay.voice.backends.stt_whisper import WhisperSTT
        s = WhisperSTT()
        if not menu:
            return lambda x: s.transcribe(Audio(x, 16000), language="en").text
        ids = s.pipe.tokenizer.get_prompt_ids(MENU, return_tensors="pt").to(s.pipe.device)

        def f(x):
            out = s.pipe({"raw": x, "sampling_rate": 16000},
                         generate_kwargs={"language": "en", "task": "transcribe", "prompt_ids": ids,
                                          "max_new_tokens": 40, "no_repeat_ngram_size": 3})
            return out["text"].replace(MENU, "").strip()
        return f
    if base.startswith("qwen3asr"):
        import torch
        from qwen_asr import Qwen3ASRModel
        size = base.split("-")[1].upper()
        m = Qwen3ASRModel.from_pretrained(__import__("huggingface_hub").snapshot_download(f"Qwen/Qwen3-ASR-{size}", local_files_only=True), dtype=torch.bfloat16, device_map="cuda:0",
                                          max_new_tokens=128)
        return lambda x: m.transcribe(audio=(x, 16000), language="English", context=MENU if menu else "")[0].text
    if base == "rumble":
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor
        mid = "Reson8/Rumble-2-Flash"
        proc = AutoProcessor.from_pretrained(mid)
        m = AutoModelForMultimodalLM.from_pretrained(mid, device_map="cuda:0", dtype=torch.bfloat16)

        def f(x):
            inp = proc.apply_transcription_request(audio=x, language="English").to(m.device, dtype=m.dtype)
            out = m.generate(**inp, max_new_tokens=128)
            return proc.decode(out[:, inp["input_ids"].shape[-1]:], return_format="transcription_only")[0]
        return f
    raise SystemExit(f"unknown backend {name}")


def main():
    refs = json.load(open(os.path.join(SRC, "refs.json")))
    from roplay.voice.audio import read_wav, resample
    refs = {k: v for k, v in refs.items() if os.path.exists(f"{TURNS}/turn_{k}.wav") and int(k) > 8}
    clips = {k: resample(read_wav(f"{TURNS}/turn_{k}.wav"), 16000).samples.astype(np.float32) for k in refs}
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    for name in sys.argv[1:]:
        t0 = time.perf_counter()
        try:
            f = load(name)
            f(clips[next(iter(clips))])  # warm
        except Exception as e:  # noqa: BLE001
            print(f"== {name}: FAILED to load: {type(e).__name__}: {e}", flush=True)
            continue
        load_s = time.perf_counter() - t0
        rows, E, N, kh, kn, lat = [], 0, 0, 0, 0, []
        for k, ref in refs.items():
            t = time.perf_counter()
            out = f(clips[k])
            dt = time.perf_counter() - t
            if isinstance(out, tuple):
                out, dt = out
            e, n = wer_counts(ref, out)
            E, N = E + e, N + n
            lat.append(dt)
            hw = set(norm(out).split())
            for w in set(norm(ref).split()) & KEY:
                kn += 1
                kh += w in hw
            rows.append({"id": k, "ref": ref, "hyp": out, "ms": round(dt * 1e3), "err": e})
        res = {"backend": name, "wer": round(100 * E / N, 1), "key_acc": round(100 * kh / max(kn, 1), 1),
               "ms_median": round(1e3 * float(np.median(lat))), "ms_p90": round(1e3 * float(np.percentile(lat, 90))),
               "load_s": round(load_s, 1), "rows": rows}
        json.dump(res, open(os.path.join(HERE, "results", name.replace("/", "_") + ".json"), "w"), indent=1)
        print(f"== {name}: WER {res['wer']}%  menu/key words {res['key_acc']}%  "
              f"latency median {res['ms_median']} ms p90 {res['ms_p90']} ms  (load {res['load_s']} s)", flush=True)
        for r in rows:
            if r["err"]:
                print(f"     {r['id']} {r['ref']!r:36s} -> {r['hyp']!r}", flush=True)
        del f
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()
