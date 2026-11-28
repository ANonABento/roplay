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
    "qwen3fast": "roplay.voice.backends.tts_sidecar:SidecarTTS",  # Qwen3-TTS in a sidecar process
}


def _load(table: Dict[str, str], name: str, **kw):
    if name not in table:
        raise KeyError(f"unknown backend {name!r}; have {sorted(table)}")
    mod, cls = table[name].split(":")
    return getattr(importlib.import_module(mod), cls)(**kw)


class _Fallback:
    def __init__(self, main: Callable[[], object], fallback: Optional[Callable[[], object]],
                 max_failures: int = 2, recover_s: Optional[float] = None, fallback_on: tuple = (Exception,)):
        """``recover_s``: after switching to the fallback, try the main backend again this long
        later (a sidecar that restarts comes back); None = stay on the fallback for the run.
        ``fallback_on``: the errors of the main backend that mean it is broken; any other error
        is raised as is (that request fails, the backend is kept)."""
        self.fallback_on = fallback_on
        self._make_main, self._make_fb = main, fallback
        self._main = self._fb = None
        self.failures, self.max_failures, self.switched = 0, max_failures, False
        self.recover_s, self.t_switch = recover_s, 0.0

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
            self.switched, self.t_switch = True, time.monotonic()
            log.error("voice: switching to fallback %s", f"for {self.recover_s:.0f} s" if self.recover_s
                      else "for the rest of this run")

    def backends(self):
        """(primary, secondary) to try, honouring a permanent switch."""
        if self.switched and self.recover_s is not None and time.monotonic() - self.t_switch > self.recover_s:
            self.switched, self.failures = False, 0
            log.warning("voice: trying the main backend again")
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
                    if not isinstance(ex, self.fallback_on):
                        log.warning("voice: TTS %s failed, kept (not a fallback case): %r", self._main.name, ex)
                        raise
                    self._fail(ex)
                if started:  # don't repeat sentences the listener already heard
                    log.warning("voice: TTS failed mid-reply; rest of the reply dropped")
                    return
        raise RuntimeError(f"all TTS backends failed: {err!r}")


def make_stt(name: str = "nemotron", fallback: Optional[str] = "parakeet", **kw) -> STT:
    return FallbackSTT(lambda: _load(STT_BACKENDS, name, **kw.get(name, {})),
                       (lambda: _load(STT_BACKENDS, fallback, **kw.get(fallback, {}))) if fallback else None)


def make_tts(name: str = "kokoro", fallback: Optional[str] = None, recover_s: Optional[float] = None,
             preload_fallback: bool = False, fallback_on: tuple = (Exception,), max_failures: int = 2,
             **kw) -> TTS:
    """``preload_fallback``: load the fallback now, so the first failure of the main backend costs
    a piece spoken by the fallback rather than a model load mid-reply."""
    tts = FallbackTTS(lambda: _load(TTS_BACKENDS, name, **kw.get(name, {})),
                      (lambda: _load(TTS_BACKENDS, fallback, **kw.get(fallback, {}))) if fallback else None,
                      recover_s=recover_s, fallback_on=fallback_on, max_failures=max_failures)
    if preload_fallback and fallback:
        tts._get_fb()
    return tts
