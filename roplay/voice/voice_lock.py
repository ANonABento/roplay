"""Lock a persona's designed voice: VoiceDesign picks a new speaker on every generation (on the
G2 every sentence is a generation), so a reply could change voice mid-way. Measured with TitaNet
speaker verification on 6 lines per persona (same speaker is usually > 0.6, two of our personas
0.08): VoiceDesign replies scored 0.28 / 0.41 with each other (min 0.12); cloned from one clip
with the 1.7B Base model (ICL: speaker embedding + the clip's codes and transcript) 0.57 / 0.70.

1. Candidates to listen to (VoiceDesign, the persona's ``design`` text, one seed each):
       python -m roplay.voice.voice_lock rookie --candidates 4 --out /tmp/rookie
2. Keep the one you like -> configs/voices/refs/rookie.{spk,rvq,txt}:
       python -m roplay.voice.voice_lock rookie --pick /tmp/rookie/rookie_2.wav
   and the same pick for the 0.6B clone model (its own speaker embedding) -> configs/voices/refs06/:
       python -m roplay.voice.voice_lock rookie --pick /tmp/rookie/rookie_2.wav --size 0.6b
The persona's ``qwen3: {clone: rookie}`` then speaks through the sidecar's clone mode.

Runs wherever qwentts.cpp does (the Thor; a Mac with Metal). GGUF files come from ``--gguf``
(the sidecar's directory) or are downloaded (Serveurperso/Qwen3-TTS-GGUF).
"""

from __future__ import annotations

import argparse
import os

import numpy as np

REFS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                    "configs", "voices", "refs")
# short and lively: the designed voices sounded best on this line (picked by ear, 2026-11-29)
REF_TEXT = "Hi there! Welcome in. What can I get started for you today?"


def gguf(model: str, quant: str, folder: str | None, size: str = "1.7b"):
    stem = {"design": "qwen-talker-1.7b-voicedesign", "base": f"qwen-talker-{size}-base"}[model]
    if folder:
        t, c = os.path.join(folder, f"{stem}-{quant}.gguf"), os.path.join(folder, f"qwen-tokenizer-12hz-{quant}.gguf")
        if os.path.exists(t) and os.path.exists(c):
            return t, c
    from qwentts_cpp.models import resolve_gguf_paths

    mid = {"design": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", "base": f"Qwen/Qwen3-TTS-12Hz-{size.upper()}-Base"}[model]
    t, c = resolve_gguf_paths(mid, quant=quant)
    return str(t), str(c)


# the clone model size: "1.7b" (best) or "0.6b" (~1 GB less GPU, 0.30 vs 0.38 GPU s per spoken s;
# rated "80-90% as good" by ear 11-30). Same voice picks; each size needs its own speaker
# embedding, so each has its own refs folder. Picked in the console's Setup ($ROPLAY_DATA/tts_size).
SIZES = ("1.7b", "0.6b")
REFS_BY_SIZE = {"1.7b": REFS, "0.6b": os.path.join(os.path.dirname(REFS), "refs06")}


def tts_size() -> str:
    """The chosen clone model size: $ROPLAY_TTS_SIZE, else $ROPLAY_DATA/tts_size, else 1.7b."""
    size = os.environ.get("ROPLAY_TTS_SIZE")
    if not size:
        try:
            with open(os.path.join(os.environ.get("ROPLAY_DATA", "/data/roplay"), "tts_size")) as f:
                size = f.read().strip()
        except OSError:
            size = ""
    return size if size in SIZES else "1.7b"


def ref_paths(name: str, refs: str | None = None):
    refs = refs or REFS_BY_SIZE[tts_size()]
    return tuple(os.path.join(refs, f"{name}.{ext}") for ext in ("spk", "rvq", "txt"))


def has_ref(name: str, refs: str | None = None) -> bool:
    return all(os.path.exists(p) for p in ref_paths(name, refs))


def main(argv=None):
    import soundfile as sf
    from qwentts_cpp import QwenTTS

    from roplay.voice.voices import load_voices

    ap = argparse.ArgumentParser()
    ap.add_argument("persona")
    ap.add_argument("--candidates", type=int, default=0, help="write N VoiceDesign candidates to --out")
    ap.add_argument("--out", default=".")
    ap.add_argument("--pick", default=None, help="a candidate WAV (24 kHz) to lock in as the persona's voice")
    ap.add_argument("--text", default=REF_TEXT, help="what the candidates say (the clone's reference transcript)")
    ap.add_argument("--gguf", default=os.environ.get("ROPLAY_TTS_GGUF"))
    ap.add_argument("--size", default="1.7b", choices=SIZES, help="--pick: the clone model size the refs are for")
    ap.add_argument("--refs", default=None, help="default: the size's folder (configs/voices/refs or refs06)")
    ap.add_argument("--voices", default="configs/voices.yaml")
    a = ap.parse_args(argv)
    from roplay.paths import repo_path

    a.voices = repo_path(a.voices)  # the checkout's, whatever the cwd (roplay.paths)
    cfg = load_voices(a.voices if os.path.exists(a.voices) else None)[a.persona].for_backend("qwen3")
    if a.candidates:
        if not cfg.get("design"):
            raise SystemExit(f"{a.persona} has no qwen3 design text to build a voice from")
        q = cfg.get("quant", "Q8_0")
        tts = QwenTTS(*gguf("design", q, a.gguf))
        os.makedirs(a.out, exist_ok=True)
        for i in range(a.candidates):
            audio, sr = tts.synthesize(text=a.text, instruct=cfg["design"], seed=1000 + i, max_new_tokens=400)
            path = os.path.join(a.out, f"{a.persona}_{i}.wav")
            sf.write(path, audio, sr)
            print(f"{path}  {len(audio) / sr:.1f} s")
    if a.pick:
        audio, sr = sf.read(a.pick, dtype="float32")
        if sr != 24000:
            raise SystemExit(f"{a.pick}: need 24 kHz audio (got {sr})")
        tts = QwenTTS(*gguf("base", "Q8_0", a.gguf, a.size))
        ref = tts.extract_voice_ref(np.asarray(audio, np.float32).reshape(-1))
        refs = a.refs or REFS_BY_SIZE[a.size]
        os.makedirs(refs, exist_ok=True)
        spk, rvq, txt = ref_paths(a.persona, refs)
        ref.save(spk, rvq)
        with open(txt, "w") as f:
            f.write(a.text + "\n")
        print(f"locked {a.persona}: {spk}, {rvq}, {txt}  (set qwen3.clone: {a.persona})")


if __name__ == "__main__":
    main()
