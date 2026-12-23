"""TTS bench for one persona: what each engine does with its accent, the other language's words,
slang, sounds (sighs, hmms, laughs) and emotion. Renders a fixed set of lines per engine to WAV and
writes one static page (lines x engines, an audio player per clip) to listen and compare.

    python scripts/voice/tts_persona_bench.py mateo                       # every default engine
    python scripts/voice/tts_persona_bench.py mateo --engines design:1000 kokoro:em_alex --cats accent
    python scripts/voice/tts_persona_bench.py mateo --html-only            # redo the page from results.json

Out: ~/roplay_data/tts_bench/<persona>/<engine>/<category>_<n>.wav, results.json, index.html.
Lines: the built-in set below (Spanish code-switching), or ``--lines my.yaml`` ({category: [line, ...]};
a line is a string or {text, lang, carrier, sound}).

Engines (the robot's sizes and quant):
    design:<seed>          Qwen3-TTS 1.7B VoiceDesign, the persona's ``qwen3.design`` and ``quant``. On the robot
                           this is the voice until one is locked: a new speaker draw per sentence.
    clone                  Qwen3-TTS 1.7B Base, Q8_0, the persona's locked voice (configs/voices/refs/<clone>.*):
                           what the robot speaks with. Only when the refs exist.
    clone:<wav>            the same, cloned in memory from a candidate WAV (voice_lock --candidates): how that
                           candidate would sound once picked. Nothing is saved. A clip of a real speaker carries
                           <clip>.txt (its exact transcript, the clone's reference text) and <clip>.provenance.json
                           (source URL, licence, speaker): those clones get their own ranked section at the top of
                           the page (accent x words x pitch fit, with the source clip and a licence badge).
    kokoro:<voice>         Kokoro 82M as the robot's fallback runs it (the voice id's first letter picks the
                           language: e = Spanish phonemes, even for English words).
    kokoro-en:<voice>      Kokoro with English phonemes and that voice (a Spanish voice reading English).
    <spec>@<language>      a Qwen3 language tag for the lines that don't set one (default: the persona's
                           voice.language, else english, as the robot sends it), e.g. design:1000@spanish.
Default: design:1000..1002, clone if locked, clone:<each WAV in <out>/candidates>, kokoro:am_michael, and
kokoro / kokoro-en for each Spanish voice (ef_dora, em_alex, em_santa). The candidates are clones of a clip
that says ``--clone-text`` (voice_lock --text; or put it in <out>/candidates/text.txt).

Text goes through the robot's own steps first: ``loop.speakable`` (drops *, #, emoji, the inverted ¡ ¿) and
``audio.split_sentences`` (one generation per sentence, as the voice loop does); the pieces are joined.

Per clip: duration, generation time and real-time factor (this machine's, not the Thor's), voiced time, the
longest silence inside, whether it hit the robot's length cap; then a round trip through the robot's Whisper
model (roplay.models.registry stt ``whisper``, large-v3-turbo, English; fp16 and its output capped by the clip's
length on a Mac; ``--asr none`` to skip): the transcript, how many of the line's words came back (in order),
"fit" (Whisper's mean per-token probability of the line's own text read as English: native ~0.9, a heavy accent
~0.4-0.5; low with the words still heard = accented but understood) and its language guess (Spanish share vs
English; only very heavy accents move it). Sounds get a verdict: a sound (what Whisper wrote is an interjection),
silent, read out as a word ("sighs"), spelled out as letters, or odd (other words, long / ran on). Whisper spells
Spanish words its own way ("Kayonda" for qué onda): a miss there is not always a wrong word. These are rough
checks from the numbers: ears decide. ``<out>/notes.html``, if there, goes on top of the page.

Runs where qwentts.cpp and Kokoro run (a Mac with Metal works). Setup used on the Mac (12-12): a venv outside
the repo with ``qwentts-cpp-python==0.5.0 kokoro soundfile "transformers<5" torch pyyaml pydantic`` + spaCy's
en_core_web_sm; weights from where the robot gets them (Serveurperso/Qwen3-TTS-GGUF, hexgrad/Kokoro-82M,
openai/whisper-large-v3-turbo). Mateo's full run (17 engines x 53 lines): ~25 min TTS + ~6 min Whisper.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import html
import json
import os
import re
import sys
import time
import unicodedata
from typing import Any, Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

OUT = os.path.join(os.path.expanduser("~"), "roplay_data", "tts_bench")
RATE = 24000

CARRIER = "let me see what we have"
# (spelling, the sound it stands for): every spelling alone, then before the same carrier sentence (its
# extra length over the carrier alone is how long the sound lasted)
SOUNDS = [("Hmm", "hmm"), ("Hmmm…", "hmm"), ("Mmm-hmm", "mm-hmm"), ("Mmm", "mmm"), ("Ay", "ay"),
          ("*sighs*", "sigh"), ("(sighs)", "sigh"), ("Haaah…", "sigh"), ("Ahh…", "sigh"), ("Pfff", "pff"),
          ("Uff", "pff"), ("Jaja", "laugh"), ("Jajaja", "laugh"), ("Ha ha", "laugh"), ("Haha", "laugh"),
          ("Uh…", "uh"), ("Eh?", "eh")]


def _sound_lines() -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = [{"text": "Let me see what we have.", "carrier": CARRIER, "sound": "", "note": "carrier alone"}]
    for sp, kind in SOUNDS:
        alone = sp if sp[-1] in ".!?…*)" else sp + "."
        out.append({"text": alone, "sound": kind, "spelling": sp})
    for sp, kind in SOUNDS:
        sep = " " if sp[-1] in "…?*)" else ", "
        rest = CARRIER[0].upper() + CARRIER[1:] if sp[-1] in "?*)" else CARRIER
        out.append({"text": f"{sp}{sep}{rest}.", "carrier": CARRIER, "sound": kind, "spelling": sp})
    return out


LINES: Dict[str, List[Any]] = {
    "accent": [  # (a) plain English: the accent
        "Hi there! Welcome in. What can I get started for you today?",
        "Give me one second, I'm going to grab that for you right now.",
        "There are three things on the table: a red cup, a soda can and a little green box.",
        "Really, it's no trouble at all. I'm happy to help.",
    ],
    "mixed": [  # (b) English with Spanish words mid-sentence
        "Hola, mi hombre! What can I get you?",
        "Órale, no problem. I'll put the soda on the side.",
        "Oye, carnal, you want the fries too, or just the burger?",
        "Mira, it's right there, next to the cup. Ándale!",
        "Qué onda, my friend? Long time no see.",
    ],
    "spanish": [  # (c) a whole Spanish sentence: as the robot asks for it (English), and asked as Spanish
        "Hola, buenas tardes. ¿Qué le puedo servir hoy?",
        {"text": "Hola, buenas tardes. ¿Qué le puedo servir hoy?", "lang": "spanish", "note": "asked as Spanish"},
        "No te preocupes, ahorita te lo traigo.",
    ],
    "slang": [  # (d)
        "No manches, that was close! We're all good, though.",
        "Chill, chill, I got you. Ahorita sale.",
        "Simón, that's the one. Bien chido, right?",
    ],
    "sounds": _sound_lines(),  # (e)
    "emotion": [  # (f)
        {"text": "Haaah… long day, carnal. Okay, okay, I'm going.", "note": "tired"},
        {"text": "No way! Órale, that's amazing, mi hombre!", "note": "excited"},
        {"text": "Ay, come on, again? Okay, fine, fine. The soda.", "note": "annoyed"},
    ],
}
SPANISH_KOKORO = ("ef_dora", "em_alex", "em_santa")
LANG_SHORT = {"spanish": "es", "english": "en"}


# ------------------------------------------------------------------ lines and text
def norm_line(x: Any) -> Dict[str, Any]:
    return {"text": x} if isinstance(x, str) else dict(x)  # "lang": only when the line asks for one


def load_lines(path: Optional[str], cats: Optional[List[str]]) -> Dict[str, List[Dict[str, Any]]]:
    src = LINES
    if path:
        import yaml

        with open(path) as f:
            src = yaml.safe_load(f) or {}
    return {c: [norm_line(x) for x in v] for c, v in src.items() if not cats or c in cats}


def robot_text(text: str) -> List[str]:
    """The pieces the robot's TTS gets for this line: speakable() then one per sentence."""
    from roplay.voice.audio import split_sentences
    from roplay.voice.loop import speakable

    return split_sentences(speakable(text))


def words(text: str) -> List[str]:
    """Lower case, accents off, punctuation off ("Órale!" -> "orale")."""
    t = unicodedata.normalize("NFKD", text or "")
    t = "".join(c for c in t if not unicodedata.combining(c)).lower().replace("-", " ")
    return re.sub(r"[^a-z0-9' ]", " ", t).split()


def in_order(want: List[str], got: List[str]) -> int:
    """How many of ``want`` appear in ``got`` in order (longest common subsequence)."""
    if not want or not got:
        return 0
    prev = [0] * (len(got) + 1)
    for w in want:
        cur = [0]
        for j, g in enumerate(got):
            cur.append(prev[j] + 1 if w == g else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


LETTERS = set("bcdfghjklmnpqrstvwxz") | {"aitch", "eff", "em", "pee", "jay", "ay", "aye"}
# what Whisper writes for a sound that came out as a sound (hmm, mm-hmm, uh, ah, eh, huh, ha ha, aye, oof, pfft ...)
INTERJECTION = re.compile(r"^(h*m+h*m*|m+h+m+|u+[hm]+|a+h*|o+h+|e+h+|h+[aeu]+h+|(h+a+)+h*|a+y+e*|o+o+f+|u+f+|p+f+t*|"
                          r"hmph|ugh|whew|phew)$")


def sound_verdict(line: Dict[str, Any], heard: str, voiced_s: float, base_voiced_s: Optional[float],
                  capped: bool) -> str:
    """What became of a sound spelling: 'sound', 'silent', 'read out', 'spelled out' or 'odd'."""
    kind = line.get("sound")
    if not kind:
        return ""
    got = words(heard)
    if line.get("carrier"):
        c = words(line["carrier"])
        i = next((k for k, w in enumerate(got) if w == c[0]), len(got))
        prefix = got[:i]
        extra = voiced_s - (base_voiced_s if base_voiced_s is not None else 0.0)
    else:
        prefix, extra = got, voiced_s
    if capped or extra > 3.0:
        return "odd: long / ran on"
    said = " ".join(prefix)
    if any(w.startswith("sigh") or w == "size" for w in prefix):  # Whisper writes a spoken "sighs" as "size"
        return "read out: 'sighs'"
    if all(INTERJECTION.match(w) or (kind == "ay" and w in ("i", "hi")) for w in prefix):
        if prefix:
            return "sound: " + said
        return "silent / skipped" if extra < 0.2 else "sound: (no words heard)"
    letters = [w for w in prefix if w in LETTERS or (len(w) == 1 and w.isalpha())]
    if len(letters) >= 2:
        return "spelled out: " + said
    return "odd: heard '" + said + "'"


# ------------------------------------------------------------------ audio measures
def clip_text(wav: str, default: str) -> str:
    """A reference clip's transcript: <clip>.txt next to it (a real speaker's clip), else ``default``."""
    p = os.path.splitext(wav)[0] + ".txt"
    if os.path.exists(p):
        with open(p) as f:
            return f.read().strip()
    return default


def clip_provenance(wav: str) -> Optional[Dict[str, Any]]:
    """<clip>.provenance.json next to a reference clip from a real recording (source, licence, speaker)."""
    p = os.path.splitext(wav)[0] + ".provenance.json"
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def median_f0(x: np.ndarray, sr: int = RATE) -> Optional[float]:
    """Median pitch (Hz) over the voiced frames (librosa pYIN, 60-400 Hz); None without librosa or voice."""
    try:
        import librosa
    except ImportError:
        return None
    y = librosa.resample(np.asarray(x, np.float32), orig_sr=sr, target_sr=16000)
    if len(y) < 4096:
        return None
    f0, voiced, _ = librosa.pyin(y, fmin=60, fmax=400, sr=16000, frame_length=2048)
    v = f0[voiced & ~np.isnan(f0)]
    return round(float(np.median(v)), 1) if len(v) else None


def median_f0_file(wav: str) -> Optional[float]:
    import soundfile as sf

    x, sr = sf.read(wav, dtype="float32")
    return median_f0(x if x.ndim == 1 else x.mean(1), sr)


# pitch fit for the ranking (the ask: a younger, higher male voice): 1 inside PITCH_BAND, falling to 0 at PITCH_ZERO
# (a deep voice below, a child's or a woman's above)
PITCH_BAND, PITCH_ZERO = (125.0, 165.0), (90.0, 230.0)


def pitch_fit(f0: Optional[float]) -> Optional[float]:
    if f0 is None:
        return None
    (lo, hi), (z0, z1) = PITCH_BAND, PITCH_ZERO
    if f0 < lo:
        return max(0.0, (f0 - z0) / (lo - z0))
    if f0 > hi:
        return max(0.0, (z1 - f0) / (z1 - hi))
    return 1.0


def measure(x: np.ndarray, sr: int = RATE) -> Dict[str, float]:
    """Voiced time (20 ms frames within 35 dB of the loudest) and the longest silence inside it."""
    n = int(0.02 * sr)
    if len(x) < n:
        return {"voiced_s": 0.0, "gap_s": 0.0, "peak": float(np.abs(x).max()) if len(x) else 0.0}
    f = x[: len(x) // n * n].reshape(-1, n)
    db = 20 * np.log10(np.sqrt((f ** 2).mean(1)) + 1e-9)
    v = db > max(db.max() - 35.0, -60.0)
    idx = np.flatnonzero(v)
    gap = 0
    if len(idx) > 1:
        gap = int(np.diff(idx).max()) - 1
    return {"voiced_s": round(float(v.sum()) * 0.02, 2), "gap_s": round(gap * 0.02, 2),
            "peak": round(float(np.abs(x).max()), 3)}


# ------------------------------------------------------------------ engines
class Qwen:
    """qwentts.cpp, as voice_lock and the sidecar's clone mode use it."""

    def __init__(self, kind: str, quant: str, gguf_dir: Optional[str]):
        from qwentts_cpp import QwenTTS

        from roplay.voice.voice_lock import gguf

        self.tts = QwenTTS(*gguf(kind, quant, gguf_dir))

    def say(self, piece: str, lang: str, seed: int, **kw) -> np.ndarray:
        from roplay.voice.backends.tts_sidecar import max_frames

        a, _ = self.tts.synthesize(text=piece, lang=lang, seed=seed, max_new_tokens=max_frames(piece), **kw)
        return np.asarray(a, np.float32).reshape(-1)

    def close(self):
        self.tts.close()


class Kokoro:
    def __init__(self):
        from kokoro import KPipeline

        self.KP, self.pipes = KPipeline, {}

    def say(self, piece: str, voice: str, code: str, speed: float) -> np.ndarray:
        if code not in self.pipes:
            self.pipes[code] = self.KP(lang_code=code, repo_id="hexgrad/Kokoro-82M", device="cpu")
        out = [np.asarray(a, np.float32).reshape(-1) for _, _, a in self.pipes[code](piece, voice=voice, speed=speed)
               if a is not None]
        return np.concatenate(out) if out else np.zeros(0, np.float32)


def split_spec(spec: str):
    """'design:1000@spanish' -> ('design', '1000', 'spanish'): the Qwen3 language tag for lines that don't set one."""
    spec, _, lang = spec.partition("@")
    kind, _, arg = spec.partition(":")
    return kind, arg, lang or None


def engine_name(spec: str) -> str:
    kind, arg, lang = split_spec(spec)
    if kind == "clone" and arg:
        arg = os.path.splitext(os.path.basename(arg))[0]
    name = f"{kind}_{arg}" if arg else kind
    return name + "_" + LANG_SHORT.get(lang, lang) if lang else name


def default_engines(persona: str, cfg: Dict[str, Any], kokoro_voice: str, out: str, seeds: int) -> List[str]:
    from roplay.voice.voice_lock import has_ref

    e = [f"design:{1000 + i}" for i in range(seeds)] if cfg.get("design") else []
    if cfg.get("clone") and has_ref(cfg["clone"]):
        e.append("clone")
    e += [f"clone:{w}" for w in sorted(glob.glob(os.path.join(out, "candidates", "*.wav")))]
    e.append(f"kokoro:{kokoro_voice if kokoro_voice[:1] == 'a' else 'am_michael'}")
    for v in SPANISH_KOKORO:
        e += [f"kokoro:{v}", f"kokoro-en:{v}"]
    return e


def engine_note(spec: str, cfg: Dict[str, Any]) -> str:
    kind, arg, lang = split_spec(spec)
    return _note(kind, arg, cfg) + (f"; language tag {lang}" if lang else "")


def _note(kind: str, arg: str, cfg: Dict[str, Any]) -> str:
    if kind == "design":
        return f"Qwen3 1.7B VoiceDesign {cfg.get('quant', 'Q8_0')}, seed {arg} (unlocked: new speaker per sentence)"
    if kind == "clone":
        return f"Qwen3 1.7B Base Q8_0 clone of {os.path.basename(arg)}" if arg else \
            f"Qwen3 1.7B Base Q8_0, locked voice {cfg.get('clone')} (what the robot speaks with)"
    if kind == "kokoro":
        return f"Kokoro 82M {arg}, {'Spanish' if arg[0] == 'e' else 'English'} phonemes (the robot's fallback way)"
    return f"Kokoro 82M {arg}, English phonemes"


def render(spec: str, lines: Dict[str, List[Dict[str, Any]]], cfg: Dict[str, Any], kcfg: Dict[str, Any],
           out: str, results: Dict[str, Any], a, ref_text: str) -> None:
    import soundfile as sf

    from roplay.voice.backends.tts_sidecar import capped

    name = engine_name(spec)
    kind, arg, spec_lang = split_spec(spec)
    todo = []
    for cat, ls in lines.items():
        for i, ln in enumerate(ls):
            key = f"{name}/{cat}_{i}"
            wav = os.path.join(out, name, f"{cat}_{i}.wav")
            lang = ln.get("lang") or spec_lang or a.lang
            sig = hashlib.sha1(json.dumps([ln["text"], lang, spec, cfg.get("design")]).encode()).hexdigest()[:12]
            r = results.get(key)
            if not a.force and r and r.get("sig") == sig and os.path.exists(wav):
                continue
            todo.append((cat, i, ln, key, wav, sig, lang))
    if not todo:
        print(f"[{name}] up to date")
        return
    t0 = time.time()
    model, kw = None, {}
    if kind in ("design", "clone"):
        model = Qwen("design" if kind == "design" else "base", cfg.get("quant", "Q8_0") if kind == "design" else "Q8_0",
                     a.gguf)
        if kind == "design":
            kw = {"instruct": cfg["design"]}
        else:
            if arg:  # a candidate WAV, cloned in memory
                x, sr = sf.read(arg, dtype="float32")
                if sr != RATE:
                    raise SystemExit(f"{arg}: need 24 kHz audio")
                ref = model.tts.extract_voice_ref(np.asarray(x, np.float32).reshape(-1))
                kw = {"ref_spk_emb": ref.ref_spk_emb, "ref_codes": ref.ref_codes, "ref_text": clip_text(arg, ref_text)}
            else:
                from qwentts_cpp import load_rvq_codes, load_speaker_embedding

                from roplay.voice.voice_lock import ref_paths

                spk, rvq, txt = ref_paths(cfg["clone"])
                with open(txt) as f:
                    kw = {"ref_spk_emb": load_speaker_embedding(spk),
                          "ref_codes": load_rvq_codes(rvq, model.tts.num_codebooks()), "ref_text": f.read().strip()}
        seed = int(arg) if kind == "design" else a.seed
    else:
        model = Kokoro()
        code = arg[0] if kind == "kokoro" else "a"
        speed = float(kcfg.get("speed", 1.0)) if arg == kcfg.get("voice") else 1.0
    print(f"[{name}] loaded in {time.time() - t0:.1f} s; {len(todo)} lines")
    os.makedirs(os.path.join(out, name), exist_ok=True)
    for cat, i, ln, key, wav, sig, lang in todo:
        pieces = robot_text(ln["text"])
        chunks, gen, cap = [], 0.0, False
        for p in pieces:
            t = time.perf_counter()
            if kind in ("design", "clone"):
                x = model.say(p, lang, seed, **kw)
            else:
                x = model.say(p, arg, code, speed)
            gen += time.perf_counter() - t
            cap = cap or (kind in ("design", "clone") and capped(len(x) / RATE, p))
            chunks.append(x)
        x = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
        sf.write(wav, x, RATE, subtype="PCM_16")
        dur = len(x) / RATE
        results[key] = {"engine": name, "spec": spec, "cat": cat, "n": i, "sig": sig, "text": ln["text"],
                        "sent": " | ".join(pieces), "lang": lang, "dur_s": round(dur, 2), "gen_s": round(gen, 2),
                        "rtf": round(gen / dur, 2) if dur else None, "capped": cap, **measure(x)}
        print(f"[{name}] {cat}_{i}: {dur:4.1f} s audio, RTF {results[key]['rtf']}  {ln['text'][:50]!r}")
    if hasattr(model, "close"):
        model.close()


# ------------------------------------------------------------------ ASR round trip
class Ears:
    """The robot's Whisper (roplay.models.registry stt 'whisper'), plus its language guess."""

    def __init__(self, device: str):
        from roplay.models.registry import registry

        self.stt = registry("stt").load("whisper", device=device)
        if device == "mps":  # WhisperSTT keeps float32 off CUDA; half is ~2x faster on a Mac's GPU
            self.stt.pipe.model.half()

    def hear(self, x: np.ndarray, spanish: bool, said: str) -> Dict[str, Any]:
        """Transcript; Whisper's language guess (Spanish share vs English); and ``fit``: Whisper's mean
        per-token probability of the line's own text read as English (teacher forced). A clearly
        spoken native line scores high; a strong accent (or mush) lower. With ``heard`` near 100 %
        a low fit reads as "accented but understood"."""
        import torch

        from roplay.voice.audio import resample
        from roplay.voice.types import Audio

        a = Audio(x, RATE)
        pipe = self.stt.pipe
        a16 = resample(a, 16000).samples
        feats = pipe.feature_extractor(a16, sampling_rate=16000, return_tensors="pt").input_features
        m, tok = pipe.model, pipe.tokenizer
        feats = feats.to(m.device, m.dtype)
        # the robot's Whisper model, as WhisperSTT.transcribe asks it (English; auto for the Spanish lines),
        # one encoder pass for all three reads, the output capped by the clip's length (on a lone "Hmm."
        # an uncapped Whisper can loop to 448 tokens)
        kw = {"task": "transcribe", "max_new_tokens": int(10 + 6 * len(x) / RATE)}
        if not spanish:
            kw["language"] = "english"
        with torch.no_grad():
            enc = m.get_encoder()(feats)
            out = m.generate(encoder_outputs=enc, **kw)
            text = tok.batch_decode(out, skip_special_tokens=True)[0].strip()
            start = torch.tensor([[m.config.decoder_start_token_id]], device=m.device)
            logits = m(encoder_outputs=enc, decoder_input_ids=start).logits[0, -1].float()
            lang = m.generation_config.lang_to_id
            ids = torch.tensor(list(lang.values()), device=logits.device)
            p = torch.softmax(logits[ids], 0)
            tok.set_prefix_tokens(language="english", task="transcribe", predict_timestamps=False)
            prefix = tok.prefix_tokens
            body = tok(" " + said.strip(), add_special_tokens=False).input_ids
            dec = torch.tensor([prefix + body], device=m.device)
            lp = torch.log_softmax(m(encoder_outputs=enc, decoder_input_ids=dec[:, :-1]).logits[0].float(), -1)
            tgt = dec[0, len(prefix):]
            tl = lp[len(prefix) - 1:].gather(1, tgt[:, None])[:, 0]
            fit = float(torch.exp(tl.mean())) if len(tgt) else None
        prob = {k.strip("<|>"): float(v) for k, v in zip(lang, p)}
        en, es = prob.get("en", 0.0), prob.get("es", 0.0)
        top = max(prob, key=prob.get)
        return {"heard": text, "lang_top": top, "es_share": round(es / (en + es), 3) if en + es > 0 else None,
                "fit": None if fit is None else round(fit, 3)}


def listen(results: Dict[str, Any], lines: Dict[str, List[Dict[str, Any]]], out: str, device: Optional[str],
           force: bool = False, save=None) -> None:
    """Transcribe what has no transcript yet (``device`` None: none, scores only), then score."""
    import soundfile as sf

    todo = [k for k, r in results.items() if force or "fit" not in r or r.get("heard_sig") != r.get("sig")]
    todo = [k for k in todo if device and os.path.exists(os.path.join(out, k + ".wav"))]
    if todo:
        ears = Ears(device)
        t0 = time.time()
        for j, k in enumerate(todo, 1):
            r = results[k]
            x, _ = sf.read(os.path.join(out, k + ".wav"), dtype="float32")
            r.update(ears.hear(x, r["cat"] == "spanish", r["sent"].replace(" | ", " ")), heard_sig=r["sig"])
            if j % 25 == 0:
                print(f"[asr] {j}/{len(todo)} in {time.time() - t0:.0f} s", flush=True)
                if save:
                    save()
        print(f"[asr] {len(todo)} clips in {time.time() - t0:.0f} s")
    # pitch of the speech lines (not the sounds), for "higher / lower voice" comparisons
    pitched = [k for k, r in results.items() if r["cat"] != "sounds" and "f0" not in r
               and os.path.exists(os.path.join(out, k + ".wav"))]
    if device and pitched:
        for k in pitched:
            x, _ = sf.read(os.path.join(out, k + ".wav"), dtype="float32")
            results[k]["f0"] = median_f0(x)
    # scores need the line (expected words) and, for sounds, the same engine's carrier-alone clip
    for k, r in results.items():
        if "heard" not in r:
            continue
        ln = next((x for x in lines.get(r["cat"], []) if x["text"] == r["text"]), None)
        if ln and ln.get("sound"):
            want = words(ln["carrier"]) if ln.get("carrier") else []
        else:
            want = words(r["sent"].replace("|", " "))
        r["match"] = round(in_order(want, words(r["heard"])) / len(want), 2) if want else None
        if ln and ln.get("sound"):
            base = next((b for b in results.values() if b["engine"] == r["engine"] and b["cat"] == r["cat"]
                         and b.get("text") == "Let me see what we have."), None)
            r["verdict"] = sound_verdict(ln, r["heard"], r["voiced_s"], base["voiced_s"] if base else None, r["capped"])
        else:
            r.pop("verdict", None)


# ------------------------------------------------------------------ the page
def _pct(v):
    return "" if v is None else f"{100 * v:.0f}%"


def page(persona: str, cfg: Dict[str, Any], lines: Dict[str, List[Dict[str, Any]]], engines: List[str],
         results: Dict[str, Any], out: str) -> str:
    names = [engine_name(e) for e in engines]
    specs = dict(zip(names, engines))
    esc = html.escape
    notes = ""
    if os.path.exists(os.path.join(out, "notes.html")):
        with open(os.path.join(out, "notes.html")) as f:
            notes = f.read()

    def cell(r):
        if not r:
            return "<td class=miss>-</td>"
        flags = []
        if r.get("capped"):
            flags.append("<b class=bad>hit cap</b>")
        if r.get("gap_s", 0) > 1.0:
            flags.append(f"<b class=warn>{r['gap_s']} s silence</b>")
        v = r.get("verdict")
        if v:
            cls = "ok" if v.startswith("sound") else "bad"
            flags.append(f"<b class={cls}>{esc(v)}</b>")
        stats = f"{r['dur_s']} s · RTF {r['rtf']}"
        if r.get("match") is not None:
            stats += f" · words {_pct(r['match'])}"
        if r.get("fit") is not None and r["cat"] != "spanish":
            stats += f" · fit {_pct(r['fit'])}"
        if r.get("es_share") is not None:
            stats += f" · es {_pct(r['es_share'])}"
        heard = esc(r.get("heard", ""))
        return (f"<td><audio controls preload=none src='{esc(r['engine'])}/{r['cat']}_{r['n']}.wav'></audio>"
                f"<div class=s>{stats}</div><div class=h title='Whisper heard'>{heard}</div>"
                f"<div>{' '.join(flags)}</div></td>")

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else None

    # summary: engine x category
    srows = []
    for n in names:
        rs = [r for r in results.values() if r["engine"] == n]
        tds = []
        for c in lines:
            cr = [r for r in rs if r["cat"] == c]
            if c == "sounds":
                ok = sum(1 for r in cr if (r.get("verdict") or "").startswith("sound"))
                tot = sum(1 for r in cr if r.get("verdict"))
                tds.append(f"<td>{ok}/{tot} sounds</td>")
            else:
                tds.append(f"<td>words {_pct(mean([r.get('match') for r in cr]))}"
                           + (f" · fit {_pct(mean([r.get('fit') for r in cr]))}"
                              f" · es {_pct(mean([r.get('es_share') for r in cr]))}" if c in ("accent", "mixed") else "")
                           + "</td>")
        rtf = mean([r.get("rtf") for r in rs])
        srows.append(f"<tr><th title='{esc(engine_note(specs[n], cfg))}'>{esc(n)}</th>{''.join(tds)}"
                     f"<td>{'' if rtf is None else f'{rtf:.2f}'}</td></tr>")
    summary = (f"<table class=sum><tr><th>engine</th>{''.join(f'<th>{esc(c)}</th>' for c in lines)}<th>mean RTF</th></tr>"
               + "".join(srows) + "</table>")

    def grid(ns, head_extra=lambda n: ""):
        body = []
        head = "".join(f"<th title='{esc(engine_note(specs[n], cfg))}'>{esc(n)}{head_extra(n)}</th>" for n in ns)
        for c, ls in lines.items():
            body.append(f"<tr class=cat><th colspan={len(ns) + 1}>{esc(c)}</th></tr>")
            for i, ln in enumerate(ls):
                r0 = next((results.get(f"{n}/{c}_{i}") for n in ns if results.get(f"{n}/{c}_{i}")), None)
                sent = r0["sent"] if r0 else ""
                extra = []
                if sent and sent.replace(" | ", " ") != ln["text"]:
                    extra.append(f"TTS got: {esc(sent)}")
                if ln.get("lang"):
                    extra.append(f"lang={esc(ln['lang'])}")
                if ln.get("note"):
                    extra.append(esc(ln["note"]))
                body.append(f"<tr><th class=line>{esc(ln['text'])}<div class=s>{' · '.join(extra)}</div></th>"
                            + "".join(cell(results.get(f"{n}/{c}_{i}")) for n in ns) + "</tr>")
        return f"<table class=grid><thead><tr><th class=line>line</th>{head}</tr></thead>{''.join(body)}</table>"

    # clones of real recordings (a reference clip with <clip>.provenance.json): their own section, ranked
    real = {n: specs[n] for n in names if split_spec(specs[n])[0] == "clone" and split_spec(specs[n])[1]
            and clip_provenance(split_spec(specs[n])[1])}
    real_html = ""
    if real:
        rank = []
        for n, spec in real.items():
            rs = [r for r in results.values() if r["engine"] == n]
            fit = mean([r.get("fit") for r in rs if r["cat"] == "accent"])
            intel = mean([r.get("match") for r in rs if r["cat"] in ("accent", "mixed", "slang")])
            f0 = mean([r.get("f0") for r in rs if r.get("f0")])
            acc = None if fit is None else 1 - fit
            pf = pitch_fit(f0)
            score = acc * intel * pf if None not in (acc, intel, pf) else None
            rank.append((score if score is not None else -1, n, spec, acc, intel, f0, pf))
        rank.sort(reverse=True)

        def badge(p):
            lic = p.get("licence", "?")
            cls = "nc" if "NC" in lic else "sa" if "SA" in lic else "free"
            return f"<span class='lic {cls}'>{esc(lic)}</span>"

        def src_head(n):
            wav = split_spec(real[n])[1]
            p = clip_provenance(wav) or {}
            sf0 = p.get("f0") or median_f0_file(wav)
            return (f"<div class=src><audio controls preload=none src='{esc(os.path.relpath(wav, out))}'></audio>"
                    f"<div>{badge(p)} {esc(p.get('speaker', ''))} · source F0 {sf0 or '?'} Hz · {p.get('duration_s', '?')} s</div>"
                    f"<div class=s>{esc(p.get('why', ''))}</div><div class=h title='transcript'>{esc(p.get('transcript', ''))}</div></div>")

        rrows = "".join(
            f"<tr><td>{k + 1}</td><th>{esc(n)}</th><td>{badge(clip_provenance(split_spec(spec)[1]) or {})}</td>"
            f"<td>{'' if s < 0 else f'{s:.3f}'}</td><td>{_pct(acc)}</td><td>{_pct(intel)}</td>"
            f"<td>{'' if f0 is None else f'{f0:.0f} Hz'}</td><td>{_pct(pf)}</td></tr>"
            for k, (s, n, spec, acc, intel, f0, pf) in enumerate(rank))
        real_html = (
            "<h2>Cloned from real accented speakers</h2><p class=s>Qwen3 1.7B Base Q8_0 cloned (in memory) from each clip, "
            "as the robot would after <code>voice_lock --pick</code>. Score = accent (1 - fit on the plain English lines) x "
            "intelligibility (words heard on accent + mixed + slang) x pitch fit (mean of the median F0 of the clone's speech "
            f"lines: 1 from {PITCH_BAND[0]:.0f} to {PITCH_BAND[1]:.0f} Hz, falling to 0 at {PITCH_ZERO[0]:.0f} and "
            f"{PITCH_ZERO[1]:.0f} Hz: the ask is a younger, higher male voice). "
            "Licence badges: green = free to use, orange = share-alike (credit + same licence on what is shared), "
            "red = non-commercial.</p>"
            "<table class=sum><tr><th>#</th><th>clone</th><th>licence</th><th>score</th><th>accent</th><th>words</th>"
            f"<th>median F0</th><th>pitch fit</th></tr>{rrows}</table>"
            + grid([r[1] for r in rank], src_head))
    others = [n for n in names if n not in real]
    legend = "".join(f"<li><b>{esc(n)}</b>: {esc(engine_note(specs[n], cfg))}</li>" for n in names)
    cands = sorted(glob.glob(os.path.join(out, "candidates", "*.wav")))
    if cands:  # voice_lock --candidates: the voices to pick from (each one's clone_<name> column shows it at work)
        notes += ("<h2>Voice candidates</h2><p>" + "".join(
            f"<span style='margin-right:14px'><b>{esc(os.path.basename(c))}</b> <audio controls preload=none "
            f"src='candidates/{esc(os.path.basename(c))}'></audio></span>" for c in cands) + "</p>")
    return f"""<!DOCTYPE html><html><head><meta charset=utf-8><title>TTS bench: {esc(persona)}</title>
<style>
body{{font:13px/1.35 -apple-system,system-ui,sans-serif;margin:16px;color:#1d1d1f}}
table{{border-collapse:collapse}} td,th{{border:1px solid #ddd;padding:4px 6px;vertical-align:top;text-align:left}}
.grid th.line{{min-width:260px;max-width:320px;font-weight:500;position:sticky;left:0;background:#fafafa}}
.grid thead th{{position:sticky;top:0;background:#f0f0f0;z-index:1}}
tr.cat th{{background:#222;color:#fff;font-size:14px}} audio{{width:190px;height:30px}}
.s{{color:#666;font-size:11px}} .h{{font-size:11px;color:#234;max-width:200px}} .bad{{color:#b00020}} .warn{{color:#b06000}}
.ok{{color:#16723a}} .sum td{{white-space:nowrap}} .miss{{color:#aaa}} .notes{{max-width:980px}}
.lic{{padding:1px 5px;border-radius:3px;font-size:11px;color:#fff}} .lic.free{{background:#16723a}} .lic.sa{{background:#b06000}}
.lic.nc{{background:#b00020}} .src{{font-weight:400;max-width:230px}}
</style></head><body>
<h1>TTS bench: {esc(persona)}</h1>
{real_html}
<p>Design text: <i>{esc(cfg.get('design', ''))}</i></p>
<div class=notes>{notes}</div>
<p><b>Numbers are rough, from this Mac; your ears decide.</b> words = share of the line's words Whisper heard back in
order; fit = Whisper's mean confidence in the line's own text read as English (lower with words still heard = more
accented but understood; a native-sounding voice is high); es = Whisper's language guess, Spanish share vs English
(only very heavy accents move it); RTF = generation time /
audio time on this Mac (the Thor's differ). Sounds: each spelling alone, then before "Let me see what we have." (its
extra voiced time over the sentence alone is the sound).</p>
<h2>Summary</h2>{summary}
<ul class=s>{legend}</ul>
<h2>Every clip</h2>
{grid(others)}
</body></html>"""


# ------------------------------------------------------------------ main
def main(argv=None):
    from roplay.persona import persona_dict
    from roplay.voice.voice_lock import REF_TEXT

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("persona")
    ap.add_argument("--engines", nargs="*", default=None, help="engine specs (see the top); default: all")
    ap.add_argument("--seeds", type=int, default=3, help="design seeds in the default engines")
    ap.add_argument("--seed", type=int, default=1000, help="clone engines' sampling seed")
    ap.add_argument("--cats", nargs="*", default=None, help="only these categories")
    ap.add_argument("--lines", default=None, help="a YAML of {category: [line, ...]} instead of the built-in set")
    ap.add_argument("--lang", default=None, help="Qwen3 language tag (default: the persona's voice.language, else english)")
    ap.add_argument("--design", default=None, help="a VoiceDesign text instead of the persona's (to tune it)")
    ap.add_argument("--clone-text", default=None,
                    help="what the candidate WAVs say (voice_lock --text); default <out>/candidates/text.txt, else its default")
    ap.add_argument("--out", default=None, help="default ~/roplay_data/tts_bench/<persona>")
    ap.add_argument("--gguf", default=os.environ.get("ROPLAY_TTS_GGUF"))
    ap.add_argument("--asr", default="whisper", choices=["whisper", "none"])
    ap.add_argument("--device", default=None, help="Whisper's torch device (default mps on a Mac, else cpu)")
    ap.add_argument("--force", action="store_true", help="render again even when the clip is up to date")
    ap.add_argument("--html-only", action="store_true")
    a = ap.parse_args(argv)

    d = persona_dict(a.persona)
    if not d:
        raise SystemExit(f"no persona {a.persona!r}")
    v = d.get("voice") or {}
    cfg, kcfg = dict(v.get("qwen3") or {}), dict(v.get("kokoro") or {})
    if a.design:
        cfg["design"] = a.design
    a.lang = (a.lang or v.get("language") or "english").lower()
    out = a.out or os.path.join(OUT, a.persona)
    os.makedirs(out, exist_ok=True)
    lines = load_lines(a.lines, a.cats)
    engines = a.engines or default_engines(a.persona, cfg, kcfg.get("voice", "am_michael"), out, a.seeds)
    clone_text = a.clone_text
    if clone_text is None:
        tpath = os.path.join(out, "candidates", "text.txt")
        clone_text = open(tpath).read().strip() if os.path.exists(tpath) else REF_TEXT
    rpath = os.path.join(out, "results.json")
    results: Dict[str, Any] = {}
    if os.path.exists(rpath):
        with open(rpath) as f:
            results = json.load(f)

    def save():
        with open(rpath + ".tmp", "w") as f:
            json.dump(results, f, indent=1, ensure_ascii=False)
        os.replace(rpath + ".tmp", rpath)

    if not a.html_only:
        for e in engines:
            render(e, lines, cfg, kcfg, out, results, a, clone_text)
            save()
        if a.asr == "whisper":
            dev = a.device
            if not dev:
                import torch

                dev = "mps" if torch.backends.mps.is_available() else "cpu"
            listen(results, lines, out, dev, a.force, save)
            save()
    else:
        listen(results, lines, out, None)  # scores only
        save()
    # the page shows every engine with results, in the order run (and any earlier ones after)
    known = list(dict.fromkeys(engines + [r["spec"] for r in results.values()]))
    with open(os.path.join(out, "index.html"), "w") as f:
        f.write(page(a.persona, cfg, lines, known, results, out))
    print(f"page: {os.path.join(out, 'index.html')}")


if __name__ == "__main__":
    main()
