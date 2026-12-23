"""Fallback TTS: Kokoro-82M via the ``kokoro`` package. Tiny and fast (GPU or CPU), ~50 fixed
voices, speed control, no emotion control. English needs espeak-ng for unknown words.

    KPipeline(lang_code="a")(text, voice="am_michael", speed=1.0) -> (graphemes, phonemes, audio@24k)
"""

from __future__ import annotations

from typing import Iterator

from roplay.voice.audio import as_audio
from roplay.voice.types import Audio

RATE = 24000
_LANG_CODE = {"English": "a", "British": "b", "Chinese": "z"}


class KokoroTTS:
    name = "kokoro"

    def __init__(self, device: str = "cuda"):
        from kokoro import KPipeline

        self._KPipeline, self._device, self._pipes = KPipeline, device, {}

    def _pipe(self, voice_id: str, language: str):
        code = voice_id[0] if voice_id and voice_id[0] in "abefhijpz" else _LANG_CODE.get(language, "a")
        if code not in self._pipes:
            self._pipes[code] = self._KPipeline(lang_code=code, repo_id="hexgrad/Kokoro-82M",
                                                device=self._device)
        return self._pipes[code]

    def stream(self, text: str, voice) -> Iterator[Audio]:
        cfg = voice.for_backend(self.name)
        voice_id = cfg.get("voice", "am_michael")
        # Kokoro splits on newlines/sentences itself and yields one chunk per segment.
        for _, _, audio in self._pipe(voice_id, voice.language)(text, voice=voice_id,
                                                                  speed=float(cfg.get("speed", 1.0))):
            if audio is not None:
                yield as_audio(audio, RATE)
