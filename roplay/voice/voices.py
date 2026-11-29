"""Per-persona voice settings. Each persona carries settings for every TTS backend, so the
fallback still sounds like a deliberate choice for that character.

Override or add personas in ``configs/voices.yaml`` (same shape as ``DEFAULT_VOICES``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import yaml


@dataclass
class VoiceSpec:
    persona: str = "default"
    language: str = "English"
    # Qwen3-TTS CustomVoice: a built-in speaker plus a free-text style instruction.
    qwen3: Dict[str, Any] = field(default_factory=lambda: {"speaker": "ryan", "instruct": ""})
    # Kokoro: a voice id (a = American, b = British; f/m = female/male) and speed.
    kokoro: Dict[str, Any] = field(default_factory=lambda: {"voice": "am_michael", "speed": 1.0})

    def for_backend(self, name: str) -> Dict[str, Any]:
        return dict(getattr(self, name, {}) or {})


# Starting points for the plan's personas; tune by ear on the robot.
DEFAULT_VOICES: Dict[str, Dict[str, Any]] = {
    "default": {},
    # qwen3 "clone" = the persona's voice locked from one "design" clip (roplay.voice.voice_lock; used
    # when configs/voices/refs/<name>.* exist -- VoiceDesign alone changes speaker every sentence).
    # qwen3 "design" (+ "quant") = a voice description for the 1.7B VoiceDesign model (qwen3fast
    # sidecar); without it the sidecar uses "speaker" + "instruct" on the 0.6B CustomVoice model.
    "rookie": {
        "qwen3": {"speaker": "ryan", "instruct": "Young, eager and a little nervous; quick, upbeat, "
                  "slightly rising pitch, polite.",
                  "design": "A young man in his early twenties working his first job at a fast-food counter: "
                  "bright, eager, a little nervous, quick and upbeat, friendly American accent.", "quant": "Q8_0", "clone": "rookie"},
        "kokoro": {"voice": "am_puck", "speed": 1.1},
    },
    "burnout": {
        "qwen3": {"speaker": "ryan", "instruct": "Tired and flat, end of a long shift; slow, low energy, "
                  "small sighs, words trail off.",
                  "design": "A woman in her forties at the end of a long shift: tired, deadpan, low and flat, "
                  "dry humour, words trailing off.", "quant": "Q8_0", "clone": "burnout"},
        "kokoro": {"voice": "am_michael", "speed": 0.85},
    },
    "hothead": {
        "qwen3": {"speaker": "ryan", "instruct": "Impatient and irritated but still serving; clipped, "
                  "fast, emphatic, a bit loud.",
                  "design": "A man in his thirties, impatient and irritated but still serving customers: "
                  "clipped, fast, emphatic, a bit loud.", "quant": "Q8_0", "clone": "hothead"},
        "kokoro": {"voice": "am_fenrir", "speed": 1.15},
    },
    # an original synthetic-AI character; 4-bit's slight roughness suits it (by ear, 2026-11-28)
    "synthetic": {
        "qwen3": {"design": "A cold, calm, synthetic female computer voice: precise clipped diction, eerily polite "
                  "and slightly sardonic, flat and even with small unnatural pitch jumps, clearly an AI.",
                  "quant": "Q4_K_M", "clone": "synthetic"},
        "kokoro": {"voice": "af_bella", "speed": 1.0},
    },
}


def load_voices(path: Optional[str] = None) -> Dict[str, VoiceSpec]:
    table = {k: dict(v) for k, v in DEFAULT_VOICES.items()}
    if path and os.path.exists(path):
        with open(path) as f:
            for k, v in (yaml.safe_load(f) or {}).items():
                merged = dict(table.get(k, {}))
                for key, val in (v or {}).items():  # merge backend dicts key by key
                    merged[key] = {**merged.get(key, {}), **val} if isinstance(val, dict) else val
                table[k] = merged
    out = {}
    for name, cfg in table.items():
        spec = VoiceSpec(persona=name)
        for key, val in cfg.items():
            if key in ("qwen3", "kokoro"):
                getattr(spec, key).update(val)
            else:
                setattr(spec, key, val)
        out[name] = spec
    return out
