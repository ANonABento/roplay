"""Pick STT/TTS backends by name and wrap them with a fallback.

The fallback is loaded lazily: it costs no GPU memory until the main backend fails once. After
``max_failures`` consecutive failures the wrapper switches to the fallback for good (the main
model is probably broken or out of memory) and says so in the log.
"""

from __future__ import annotations

import importlib
import logging
import time
from typing import Callable, Dict, Iterator, Optional

from roplay.voice.types import STT, TTS, Audio, Transcript

log = logging.getLogger("roplay.voice")

# name -> "module:Class"; imported only when used.
STT_BACKENDS: Dict[str, str] = {
    "nemotron": "roplay.voice.backends.stt_nemotron:NemotronStreamingSTT",  # streaming
    "parakeet": "roplay.voice.backends.stt_parakeet:ParakeetSTT",
    "whisper": "roplay.voice.backends.stt_whisper:WhisperSTT",
}
TTS_BACKENDS: Dict[str, str] = {
    "qwen3": "roplay.voice.backends.tts_qwen3:Qwen3TTS",
    "kokoro": "roplay.voice.backends.tts_kokoro:KokoroTTS",
}


def _load(table: Dict[str, str], name: str, **kw):
    if name not in table:
        raise KeyError(f"unknown backend {name!r}; have {sorted(table)}")
    mod, cls = table[name].split(":")
    return getattr(importlib.import_module(mod), cls)(**kw)


class _Fallback:
    def __init__(self, main: Callable[[], object], fallback: Optional[Callable[[], object]],
                 max_failures: int = 2):
        self._make_main, self._make_fb = main, fallback
        self._main = self._fb = None
        self.failures, self.max_failures, self.switched = 0, max_failures, False

    def _get_main(self):
        if self._main is None:
            self._main = self._make_main()
        return self._main

    def _get_fb(self):
        if self._fb is None:
            if self._make_fb is None:
                raise RuntimeError("main backend failed and no fallback is configured")
            t0 = time.perf_counter()
            self._fb = self._make_fb()
            log.warning("voice: loaded fallback %s in %.1f s", self._fb.name, time.perf_counter() - t0)
        return self._fb

    def _fail(self, ex: Exception) -> None:
        self.failures += 1
        log.warning("voice: main backend failed (%d/%d): %r", self.failures, self.max_failures, ex)
        if self.failures >= self.max_failures and not self.switched:
            self.switched = True
            log.error("voice: switching to fallback for the rest of this run")

    def backends(self):
        """(primary, secondary) to try, honouring a permanent switch."""
        if self.switched:
            return [self._get_fb]
        return [self._get_main, self._get_fb] if self._make_fb else [self._get_main]


class FallbackSTT(_Fallback):
    name = "stt+fallback"

    def transcribe(self, audio: Audio, language: Optional[str] = None) -> Transcript:
        err = None
        for get in self.backends():
            try:
                backend = get()
                t0 = time.perf_counter()
                tr = backend.transcribe(audio, language)
                tr.backend, tr.latency_s = backend.name, time.perf_counter() - t0
                if get == self._get_main:
                    self.failures = 0
                return tr
            except Exception as ex:  # noqa: BLE001 -- any model error should fall through
                err = ex
                if get == self._get_main:
                    self._fail(ex)
        raise RuntimeError(f"all STT backends failed: {err!r}")


class FallbackTTS(_Fallback):
    name = "tts+fallback"

    def stream(self, text: str, voice) -> Iterator[Audio]:
        err = None
        for get in self.backends():
            started = False
            try:
                backend = get()
                for chunk in backend.stream(text, voice):
                    started = True
                    yield chunk
                if get == self._get_main:
                    self.failures = 0
                return
            except Exception as ex:  # noqa: BLE001
                err = ex
                if get == self._get_main:
                    self._fail(ex)
                if started:  # don't repeat sentences the listener already heard
                    log.warning("voice: TTS failed mid-reply; rest of the reply dropped")
                    return
        raise RuntimeError(f"all TTS backends failed: {err!r}")


def make_stt(name: str = "nemotron", fallback: Optional[str] = "parakeet", **kw) -> STT:
    return FallbackSTT(lambda: _load(STT_BACKENDS, name, **kw.get(name, {})),
                       (lambda: _load(STT_BACKENDS, fallback, **kw.get(fallback, {}))) if fallback else None)


def make_tts(name: str = "qwen3", fallback: Optional[str] = "kokoro", **kw) -> TTS:
    return FallbackTTS(lambda: _load(TTS_BACKENDS, name, **kw.get(name, {})),
                       (lambda: _load(TTS_BACKENDS, fallback, **kw.get(fallback, {}))) if fallback else None)
