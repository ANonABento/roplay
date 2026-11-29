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

    def transcribe(self, audio: Audio, language: Optional[str] = None, prompt: Optional[str] = None) -> Transcript:
        """``prompt``: words the speaker is likely to use (menu items, what the robot just said).
        On G2 turns it took Whisper from 9.1% to 5.5% WER and menu words from 79% to 86%. A
        prompted Whisper can loop or echo the prompt: output is capped, repeats are blocked,
        and an answer that is just a stretch of the prompt is dropped."""
        a = resample(audio, 16000)
        kw = {"task": "transcribe"}
        if language:
            kw["language"] = _LANG.get(language, language)
        if prompt:
            kw.update(prompt_ids=self.pipe.tokenizer.get_prompt_ids(prompt, return_tensors="pt").to(self.pipe.device),
                      max_new_tokens=40, no_repeat_ngram_size=3)
        out = self.pipe({"raw": a.samples, "sampling_rate": 16000}, generate_kwargs=kw)
        text = out["text"].replace(prompt, "").strip() if prompt else out["text"].strip()
        if prompt and len(text.split()) >= 4 and _norm(text) in _norm(prompt):
            text = ""  # the prompt came back, not the speech
        return Transcript(text=text, language=language, backend=self.name + ("+prompt" if prompt else ""))


def _norm(t: str) -> str:
    import re

    return " ".join(re.sub(r"[^a-z0-9' ]", " ", t.lower()).split())
