"""Fallback STT: OpenAI Whisper large-v3-turbo via Hugging Face transformers (GPU, fp16).
Multilingual (incl. Chinese), very robust; slower than Parakeet."""

from __future__ import annotations

from typing import Optional

from roplay.voice.audio import resample
from roplay.voice.types import Audio, Transcript

MODEL = "openai/whisper-large-v3-turbo"
_LANG = {"English": "english", "Chinese": "chinese", "en": "english", "zh": "chinese"}


class WhisperSTT:
    name = "whisper"

    def __init__(self, model: str = MODEL, device: str = "cuda:0"):
        import torch
        from transformers import pipeline

        self.pipe = pipeline("automatic-speech-recognition", model=model, device=device,
                             torch_dtype=torch.float16 if "cuda" in device else torch.float32)

    def transcribe(self, audio: Audio, language: Optional[str] = None) -> Transcript:
        a = resample(audio, 16000)
        kw = {"task": "transcribe"}
        if language:
            kw["language"] = _LANG.get(language, language)
        out = self.pipe({"raw": a.samples, "sampling_rate": 16000}, generate_kwargs=kw)
        return Transcript(text=out["text"].strip(), language=language, backend=self.name)
