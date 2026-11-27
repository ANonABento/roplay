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
    "rookie": {
        "qwen3": {"speaker": "ryan", "instruct": "Young, eager and a little nervous; quick, upbeat, "
                  "slightly rising pitch, polite."},
        "kokoro": {"voice": "am_puck", "speed": 1.1},
    },
    "burnout": {
        "qwen3": {"speaker": "ryan", "instruct": "Tired and flat, end of a long shift; slow, low energy, "
                  "small sighs, words trail off."},
        "kokoro": {"voice": "am_michael", "speed": 0.85},
    },
    "hothead": {
        "qwen3": {"speaker": "ryan", "instruct": "Impatient and irritated but still serving; clipped, "
                  "fast, emphatic, a bit loud."},
        "kokoro": {"voice": "am_fenrir", "speed": 1.15},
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
