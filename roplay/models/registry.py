"""One registry for every model slot: slot -> adapter name -> factory, imported only when used.

Generalises roplay.voice.registry's tables (STT/TTS: name -> "module:Class"; heavy imports happen in
the backend, so this imports on any machine). A slot's candidate in configs/models.yaml names its
adapter with `kind` (default: the candidate's name); adapters registered with ``takes_spec`` get the
candidate's ModelSpec first (a server URL, a served name, request extras ...).

    from roplay.models.registry import make, registry
    seg = make("segmenter")                       # $ROPLAY_EYES_SEG / the platform's -> TorchSam3()
    dec = make("decider", timeout=60)             # OpenAIDecider on the configured server
    stt = registry("stt").load("parakeet")        # a backend by name, as voice.registry does
    get = registry("tts").lazy("kokoro")          # loads on the first get(), once

Fallbacks stay with the caller's wrapper (roplay.voice.registry's FallbackSTT/TTS: lazy, switched
after repeated failures); `spec.fallback` says which candidate it is.
"""

from __future__ import annotations

import importlib
import threading
from typing import Any, Callable, Dict, Iterable, Optional, Union

from roplay.models.config import ModelSpec, spec

Target = Union[str, Callable[..., Any]]


def resolve_target(target: Target) -> Callable[..., Any]:
    """"module:attr[.attr]" -> the object (imported now); a callable as is."""
    if not isinstance(target, str):
        return target
    mod, attr = target.split(":")
    obj: Any = importlib.import_module(mod)
    for a in attr.split("."):
        obj = getattr(obj, a)
    return obj


def load_target(table: Dict[str, Target], name: str, **kw):
    """Make backend `name` of `table` (the old voice.registry._load)."""
    if name not in table:
        raise KeyError(f"unknown backend {name!r}; have {sorted(table)}")
    return resolve_target(table[name])(**kw)


class Lazy:
    """A zero-argument getter that makes the backend on its first call, once (thread-safe)."""

    def __init__(self, make: Callable[[], Any], name: str = ""):
        self._make, self.name, self._obj, self._lock = make, name, None, threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._obj is not None

    def __call__(self):
        if self._obj is None:
            with self._lock:
                if self._obj is None:
                    self._obj = self._make()
        return self._obj


class Registry:
    """One slot's adapters: name -> "module:attr" or a callable."""

    def __init__(self, slot: str, table: Optional[Dict[str, Target]] = None, takes_spec: Iterable[str] = ()):
        self.slot = slot
        self.table: Dict[str, Target] = dict(table or {})  # voice.registry's STT_BACKENDS / TTS_BACKENDS
        self.takes_spec = set(takes_spec)

    def register(self, name: str, target: Target, takes_spec: bool = False) -> None:
        self.table[name] = target
        (self.takes_spec.add if takes_spec else self.takes_spec.discard)(name)

    def names(self):
        return sorted(self.table)

    def __contains__(self, name: str) -> bool:
        return name in self.table

    def factory(self, name: str) -> Callable[..., Any]:
        if name not in self.table:
            raise KeyError(f"unknown {self.slot} backend {name!r}; have {sorted(self.table)}")
        return resolve_target(self.table[name])

    def load(self, name: str, **kw):
        """Make adapter `name` now (no spec: the STT/TTS backends' way)."""
        return load_target(self.table, name, **kw)

    def lazy(self, name: str, **kw) -> Lazy:
        return Lazy(lambda: self.load(name, **kw), name)

    def build(self, s: ModelSpec, **kw):
        """Make the adapter of a resolved candidate (its `kind`), with the spec when it takes one."""
        f = self.factory(s.kind)
        return f(s, **kw) if s.kind in self.takes_spec else f(**kw)

    def make(self, name: Optional[str] = None, *, context: Optional[str] = None, **kw):
        """Resolve the slot (configs/models.yaml; `name` like a flag) and make its adapter."""
        return self.build(spec(self.slot, name, context=context), **kw)


def _none(*_a, **_k):
    return None


_STT = {
    "nemotron": "roplay.voice.backends.stt_nemotron:NemotronStreamingSTT",  # streaming
    "parakeet": "roplay.voice.backends.stt_parakeet:ParakeetSTT",
    "whisper": "roplay.voice.backends.stt_whisper:WhisperSTT",
}
_REGISTRIES: Dict[str, Registry] = {
    "stt": Registry("stt", _STT),
    "tts": Registry("tts", {
        "qwen3": "roplay.voice.backends.tts_qwen3:Qwen3TTS",
        "kokoro": "roplay.voice.backends.tts_kokoro:KokoroTTS",
        "qwen3fast": "roplay.voice.backends.tts_sidecar:SidecarTTS",  # Qwen3-TTS in a sidecar process
    }),
    "turn": Registry("turn", {"smart": "roplay.voice.turn:SmartTurn", "none": _none}),
    "decider": Registry("decider", {"openai": "roplay.models.clients:openai_decider"}, takes_spec={"openai"}),
    "llm_chat": Registry("llm_chat", {"openai": "roplay.models.clients:chat_brain"}, takes_spec={"openai"}),
    "vlm": Registry("vlm", {"openai": "roplay.models.clients:chat_vlm", "mlx": "roplay.perception.eyes.vlm:MlxVlm",
                            "none": _none}, takes_spec={"openai"}),
    "segmenter": Registry("segmenter", {
        "torch": "roplay.perception.eyes.segment:TorchSam3",
        "trt": "roplay.perception.eyes.segment_trt:TrtSam3",  # the ViT as a TensorRT engine ($ROPLAY_SAM3_TRT)
        "mlx": "roplay.perception.eyes.segment:MlxSam3",
        "projection": "roplay.perception.eyes.segment:ProjectionSegmenter",
    }),
    "grip_rank": Registry("grip_rank", {  # each loads its data; None when there is none (RealGripPrior)
        "real_grips": "roplay.learn.real_grips:RealGripPrior.load",
        "agibot_prior": "roplay.learn.grip_prior:GripPrior.load",
        "scorer": "roplay.learn.grip_scorer:GripScorer.load",
    }),
}
_REGISTRIES["stt_final"] = _REGISTRIES["stt"]  # the re-check uses the streaming STT's backends


def registry(slot: str) -> Registry:
    """The slot's registry (an empty one for a slot with no adapters yet: vad, depth, grasp ...)."""
    if slot not in _REGISTRIES:
        _REGISTRIES[slot] = Registry(slot)
    return _REGISTRIES[slot]


def make(slot: str, name: Optional[str] = None, *, context: Optional[str] = None, **kw):
    """registry(slot).make(...): the configured (or named) model of `slot`, made now."""
    return registry(slot).make(name, context=context, **kw)
