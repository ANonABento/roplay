"""Per-persona voice settings. Each persona carries settings for every TTS backend, so the
fallback still sounds like a deliberate choice for that character.

The voices live in the persona files (``configs/personas/<id>.yaml``, section ``voice``); a
voices file (``configs/voices.yaml``, the console's ``voices_live.yaml``) overrides them, same shape
as ``DEFAULT_VOICES``.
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
    # barge-in: "yield" stops at once; "finish_clause" lets the words already playing finish
    barge_in: str = "yield"

    def for_backend(self, name: str) -> Dict[str, Any]:
        return dict(getattr(self, name, {}) or {})


PERSONA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "configs", "personas")


def persona_voices(folder: str = PERSONA_DIR) -> Dict[str, Dict[str, Any]]:
    """Each persona file's ``voice:`` section (configs/personas/<id>.yaml) as a voice table entry.
    Its fillers become ``qwen3.fillers``; the fillers and the persona's fixed lines (no {slots}) are
    added to ``qwen3.phrases`` so the sidecar renders them once per locked voice and plays them at once."""
    out: Dict[str, Dict[str, Any]] = {}
    for f in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if not f.endswith(".yaml"):
            continue
        with open(os.path.join(folder, f)) as fh:
            d = yaml.safe_load(fh) or {}
        v = dict(d.get("voice") or {})
        q = dict(v.pop("qwen3", None) or {})
        fillers = list(v.pop("fillers", None) or [])
        lines = [x for xs in ((d.get("character") or {}).get("lines") or {}).values() for x in xs or [] if "{" not in x and "*" not in x]
        if fillers:
            q["fillers"] = fillers
        extra = [x for x in fillers + lines if x not in (q.get("phrases") or [])]
        if extra:
            q["phrases"] = list(q.get("phrases") or []) + extra
        entry: Dict[str, Any] = {k: val for k, val in v.items() if val is not None}
        if q:
            entry["qwen3"] = q
        out[d.get("persona_id") or f[:-5]] = entry
    return out


# The voices come from the persona files (one file per persona: character, behaviour, voice, body).
DEFAULT_VOICES: Dict[str, Dict[str, Any]] = {"default": {}, **persona_voices()}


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
