"""Main STT: NVIDIA Parakeet-TDT 0.6B v3 via NeMo (GPU). English + 24 European languages,
punctuation and casing included. No Chinese -- the Whisper fallback covers that."""

from __future__ import annotations

import os
import tempfile
from typing import Optional

from roplay.voice.audio import resample, write_wav
from roplay.voice.types import Audio, Transcript

MODEL = "nvidia/parakeet-tdt-0.6b-v3"


class ParakeetSTT:
    name = "parakeet"

    def __init__(self, model: str = MODEL, device: str = "cuda"):
        import nemo.collections.asr as nemo_asr  # heavy; imported on demand

        self.model = nemo_asr.models.ASRModel.from_pretrained(model_name=model)
        self.model = self.model.to(device).eval()
        self.warm_up()

    def warm_up(self) -> None:
        import numpy as np

        self.transcribe(Audio(np.zeros(16000, dtype=np.float32), 16000))

    def transcribe(self, audio: Audio, language: Optional[str] = None) -> Transcript:
        a = resample(audio, 16000)
        try:  # recent NeMo accepts numpy arrays directly
            out = self.model.transcribe([a.samples], batch_size=1, verbose=False)
        except (TypeError, ValueError):  # older NeMo wants file paths
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                path = f.name
            try:
                write_wav(path, a)
                out = self.model.transcribe([path], batch_size=1, verbose=False)
            finally:
                os.remove(path)
        first = out[0][0] if isinstance(out, tuple) else out[0]  # some versions return (best, all)
        text = getattr(first, "text", first)
        return Transcript(text=str(text).strip(), language=language, backend=self.name)
