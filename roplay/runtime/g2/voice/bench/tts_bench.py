"""TTS bake-off on the Thor: latency + samples for listening.

    python tts_bench.py kokoro pocket soprano qwen06 qwendesign     (env)
    python tts_bench.py omnivoice chatterbox                         (env5)

Per voice: time to first audio (streaming engines: first chunk; others: whole line), real-time
factor, and one WAV per line in tts/<engine>/<voice>_<n>.wav. results/tts_<engine>.json.
"""
import json
import os
import sys
import time

import numpy as np
import soundfile as sf

def local(repo):
    """Local snapshot path: some loaders call the Hub API even when the weights are cached."""
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, local_files_only=True)


SRC = os.path.dirname(os.path.abspath(__file__))
HERE = os.environ.get("ROPLAY_BENCH", "/data/roplay/bench")  # results, samples, gguf weights
OUT = os.path.join(HERE, "tts")
LINES = [
    "Hi there! Welcome in. What can I get started for you today?",
    "One cheeseburger combo with a large Coke, coming right up.",
    "Oh, sorry, we're all out of onion rings. Can I get you fries instead?",
    "Your total is twelve dollars and fifty cents. Thanks for waiting!",
]
DESIGNS = {  # free-text voice designs (no cloning of any real person)
    "rookie": "A young man in his early twenties working his first job at a fast-food counter: bright, eager, "
              "a little nervous, quick and upbeat, friendly American accent.",
    "burnout": "A woman in her forties at the end of a long shift: tired, deadpan, low and flat, dry humour, "
               "words trailing off.",
    "synthetic": "A cold, calm, synthetic female computer voice: precise clipped diction, eerily polite and "
                 "slightly sardonic, flat and even with small unnatural pitch jumps, clearly an AI.",
    "host": "A warm, friendly middle-aged man with a deep, relaxed voice, welcoming and unhurried.",
}
REFS = os.path.join(OUT, "refs")  # reference clips for cloning engines (made by qwendesign)


def fx_synthetic(x, sr):
    """Cheap 'AI voice' effect: a little ring modulation + a short metallic comb + slight flange."""
    t = np.arange(len(x)) / sr
    y = 0.8 * x + 0.25 * x * np.sin(2 * np.pi * 70 * t)
    d = int(0.006 * sr)
    out = y.copy()
    for k in range(d, len(y)):
        out[k] += 0.35 * out[k - d]
    m = int(0.002 * sr)
    mod = (m * (1 + np.sin(2 * np.pi * 0.3 * t)) / 2).astype(int)
    idx = np.clip(np.arange(len(out)) - mod, 0, None)
    out = 0.7 * out + 0.3 * out[idx]
    return (out / (np.abs(out).max() + 1e-6) * 0.9).astype(np.float32)


def timed_stream(make):
    """make() -> iterable of audio chunks (np arrays); whole-line engines do all the work in
    make(), so the clock starts before it. -> (audio, first_chunk_s, total_s)"""
    t0 = time.perf_counter()
    first, chunks = None, []
    for c in make():
        c = np.asarray(c, dtype=np.float32).reshape(-1)
        if first is None and len(c):
            first = time.perf_counter() - t0
        chunks.append(c)
    total = time.perf_counter() - t0
    return np.concatenate(chunks) if chunks else np.zeros(1, np.float32), first or total, total


def engines(name):
    """-> (sample_rate, streaming, {voice: fn(text) -> generator of chunks})"""
    import torch
    if name == "kokoro":
        from kokoro import KPipeline
        pipes = {"a": KPipeline(lang_code="a"), "b": KPipeline(lang_code="b")}
        voices = ["am_puck", "am_michael", "am_fenrir", "af_heart", "af_bella", "bf_emma", "bm_george"]
        return 24000, True, {v: (lambda v: lambda s: (a for _, _, a in pipes[v[0]](s, voice=v)))(v) for v in voices}
    if name == "pocket":
        from pocket_tts import TTSModel
        m = TTSModel.load_model()
        vs = {}
        for v in ["alba", "marius", "javert", "jean", "fantine", "cosette", "eponine", "azelma"]:
            try:
                vs[v] = m.get_state_for_audio_prompt(v)
            except Exception as e:  # noqa: BLE001
                print("  pocket voice", v, "unavailable:", e)
        for d in ("rookie", "synthetic"):
            p = os.path.join(REFS, f"{d}.wav")
            if os.path.exists(p):
                vs[f"clone-{d}"] = m.get_state_for_audio_prompt(p)
        return m.sample_rate, True, {k: (lambda st: lambda s: (c.cpu().numpy() for c in m.generate_audio_stream(st, s)))(st)
                                     for k, st in vs.items()}
    if name == "soprano":
        from soprano import SopranoTTS
        m = SopranoTTS(device="cuda")
        return 32000, True, {"default": lambda s: (np.asarray(c.cpu() if hasattr(c, "cpu") else c) for c in m.infer_stream(s, chunk_size=1))}
    if name in ("qwen06", "qwendesign"):
        from qwen_tts import Qwen3TTSModel
        mid = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice" if name == "qwen06" else "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
        m = Qwen3TTSModel.from_pretrained(local(mid), device_map="cuda:0", dtype=torch.bfloat16)
        if name == "qwen06":
            sp = {"ryan": "Friendly and upbeat.", "aiden": "Friendly and upbeat.", "vivian": "Warm and cheerful.",
                  "serena": "Calm and polite."}
            return 24000, False, {k: (lambda k, ins: lambda s: iter([m.generate_custom_voice(text=s, speaker=k, language="English", instruct=ins)[0][0]]))(k, ins)
                                  for k, ins in sp.items()}
        return 24000, False, {k: (lambda d: lambda s: iter([m.generate_voice_design(text=s, instruct=d, language="English")[0][0]]))(d)
                              for k, d in DESIGNS.items()}
    if name.startswith("gg"):  # qwentts.cpp (GGML, quantized): gg17design-Q8_0 / gg17design-Q4_K_M / gg06custom-Q8_0
        from faster_qwen3_tts import FasterQwen3TTS
        base, q = name[2:].split("-", 1)
        stem = {"17design": "1.7b-voicedesign", "06custom": "0.6b-customvoice"}[base]
        g = os.path.join(HERE, "gguf")
        m = FasterQwen3TTS.from_pretrained("unused", backend="ggml",
                                           gguf_talker_path=f"{g}/qwen-talker-{stem}-{q}.gguf",
                                           gguf_codec_path=f"{g}/qwen-tokenizer-12hz-{'Q4_K_M' if q == 'Q4_K_M' else 'Q8_0'}.gguf")
        cs = int(os.environ.get("FQ_CHUNK", "4"))
        if base == "17design":
            return 24000, True, {k: (lambda d: lambda s: (c for c, _, _ in m.generate_voice_design_streaming(
                text=s, instruct=d, language="English", chunk_size=cs)))(d) for k, d in DESIGNS.items()}
        return 24000, True, {k: (lambda k: lambda s: (c for c, _, _ in m.generate_custom_voice_streaming(
            text=s, speaker=k, language="English", instruct="Friendly and upbeat.", chunk_size=cs)))(k) for k in ("ryan", "vivian")}
    if name.startswith("fq"):  # faster-qwen3-tts: CUDA graphs + streaming (fq17design / fq17custom / fq06custom)
        from faster_qwen3_tts import FasterQwen3TTS
        size, kind = name[2:4], name[4:]
        mid = {"design": f"Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
               "clone": f"Qwen/Qwen3-TTS-12Hz-{'1.7B' if size == '17' else '0.6B'}-Base",
               "custom": f"Qwen/Qwen3-TTS-12Hz-{'1.7B' if size == '17' else '0.6B'}-CustomVoice"}[kind]
        m = FasterQwen3TTS.from_pretrained(local(mid) if os.path.isdir(local(mid)) else mid)
        cs = int(os.environ.get("FQ_CHUNK", "4"))
        if kind == "design":
            return 24000, True, {k: (lambda d: lambda s: (c for c, _, _ in m.generate_voice_design_streaming(
                text=s, instruct=d, language="English", chunk_size=cs)))(d) for k, d in DESIGNS.items()}
        if kind == "clone":  # the designed voices (made by 1.7B VoiceDesign), spoken by a Base model
            vs = {}
            for d in DESIGNS:
                p = os.path.join(REFS, f"{d}_short.wav")
                if os.path.exists(p):
                    vs[f"clone-{d}"] = (lambda p: lambda s: (c for c, _, _ in m.generate_voice_clone_streaming(
                        text=s, language="English", ref_audio=p, ref_text=LINES[0], chunk_size=cs)))(p)
            return 24000, True, vs
        sp = {"ryan": "Friendly and upbeat.", "vivian": "Warm and cheerful."}
        return 24000, True, {k: (lambda k, ins: lambda s: (c for c, _, _ in m.generate_custom_voice_streaming(
            text=s, speaker=k, language="English", instruct=ins, chunk_size=cs)))(k, ins) for k, ins in sp.items()}
    if name == "omnivoice":
        from omnivoice import OmniVoice
        m = OmniVoice.from_pretrained(local("k2-fsa/OmniVoice"), device_map="cuda:0", dtype=torch.float16)
        designs = {"female-young": "female, young adult, high pitch, american accent",
                   "male-mid": "male, middle-aged, low pitch, american accent",
                   "male-young": "male, young adult, moderate pitch, american accent"}
        vs = {k: (lambda d: lambda s: iter([m.generate(text=s, instruct=d)[0]]))(d) for k, d in designs.items()}
        for d in ("rookie", "synthetic"):
            p = os.path.join(REFS, f"{d}.wav")
            if os.path.exists(p):
                vs[f"clone-{d}"] = (lambda p: lambda s: iter([m.generate(text=s, ref_audio=p, ref_text=LINES[0])[0]]))(p)
        return 24000, False, vs
    if name == "chatterbox":
        import perth
        if perth.PerthImplicitWatermarker is None:  # its native part did not build here; bench only
            class _NoMark:
                def apply_watermark(self, wav, sample_rate=None):
                    return np.asarray(wav, dtype=np.float32)
            perth.PerthImplicitWatermarker = _NoMark
        from chatterbox.tts_turbo import ChatterboxTurboTTS
        m = ChatterboxTurboTTS.from_pretrained(device="cuda")
        import librosa
        _load, _res = librosa.load, librosa.resample  # this librosa returns float64; chatterbox wants float32
        librosa.load = lambda *a, **k: (lambda r: (r[0].astype(np.float32), r[1]))(_load(*a, **k))
        librosa.resample = lambda *a, **k: _res(*a, **k).astype(np.float32)
        vs = {}
        for d in ("rookie", "synthetic", "host"):
            p = os.path.join(REFS, f"{d}.wav")
            if os.path.exists(p):
                vs[f"clone-{d}"] = (lambda p: lambda s: iter([m.generate(s, audio_prompt_path=p).squeeze().cpu().numpy()]))(p)
        return m.sr, False, vs
    raise SystemExit(f"unknown engine {name}")


def main():
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    os.makedirs(REFS, exist_ok=True)
    for name in sys.argv[1:]:
        t0 = time.perf_counter()
        try:
            sr, streaming, voices = engines(name)
        except Exception as e:  # noqa: BLE001
            print(f"== {name}: FAILED to load: {type(e).__name__}: {e}", flush=True)
            continue
        print(f"== {name}: loaded in {time.perf_counter() - t0:.1f} s, {len(voices)} voices, "
              f"{'streaming' if streaming else 'whole-line'}", flush=True)
        os.makedirs(os.path.join(OUT, name), exist_ok=True)
        res = {"engine": name, "sr": sr, "streaming": streaming, "voices": {}}
        for v, fn in voices.items():
            try:
                timed_stream(lambda: fn("Warming up."))
                rows = []
                for i, line in enumerate(LINES):
                    a, first, total = timed_stream(lambda: fn(line))
                    secs = len(a) / sr
                    sf.write(os.path.join(OUT, name, f"{v}_{i}.wav"), a, sr, subtype="PCM_16")
                    rows.append({"first_s": round(first, 3), "total_s": round(total, 3), "audio_s": round(secs, 2)})
                    if name == "qwendesign" and i == 0:
                        sf.write(os.path.join(REFS, f"{v}.wav"), a, sr, subtype="PCM_16")
                    if v in ("synthetic", "af_bella", "clone-synthetic"):
                        sf.write(os.path.join(OUT, name, f"{v}+fx_{i}.wav"), fx_synthetic(a, sr), sr, subtype="PCM_16")
                first = float(np.median([r["first_s"] for r in rows]))
                rtf = sum(r["total_s"] for r in rows) / sum(r["audio_s"] for r in rows)
                res["voices"][v] = {"first_audio_ms": round(first * 1e3), "rtf": round(rtf, 2), "rows": rows}
                print(f"   {v:18s} first audio {first * 1e3:6.0f} ms   RTF {rtf:5.2f}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"   {v:18s} FAILED {type(e).__name__}: {e}", flush=True)
        json.dump(res, open(os.path.join(HERE, "results", f"tts_{name}.json"), "w"), indent=1)
        del voices
        import gc
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()
