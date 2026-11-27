"""Main TTS: Qwen3-TTS 1.7B CustomVoice via the ``qwen-tts`` package (GPU, bf16).

A built-in speaker plus a free-text ``instruct`` sets each persona's tone and emotion. We
synthesize sentence by sentence so playback starts after the first sentence.

API as published with the model (Jan 2026) -- verify on first run on the Thor:
    Qwen3TTSModel.from_pretrained(id, device_map=..., dtype=...)
    model.generate_custom_voice(text=, language=, speaker=, instruct=) -> (wavs, sample_rate)
"""

from __future__ import annotations

from typing import Iterator

from roplay.voice.audio import as_audio, split_sentences
from roplay.voice.types import Audio

MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"


class Qwen3TTS:
    name = "qwen3"

    def __init__(self, model: str = MODEL, device: str = "cuda:0", attn: str = "sdpa"):
        import torch
        from qwen_tts import Qwen3TTSModel

        if "/" in model and not model.startswith("/"):  # hub id -> local snapshot, so it loads offline
            from huggingface_hub import snapshot_download

            model = snapshot_download(model)
        self.model = Qwen3TTSModel.from_pretrained(model, device_map=device, dtype=torch.bfloat16,
                                                   attn_implementation=attn)
        speakers = getattr(self.model, "get_supported_speakers", None)
        self.speakers = list(speakers()) if callable(speakers) else []

    def stream(self, text: str, voice) -> Iterator[Audio]:
        cfg = voice.for_backend(self.name)
        # 1.7B CustomVoice speakers: aiden dylan eric ono_anna ryan serena sohee uncle_fu vivian
        speaker = str(cfg.get("speaker", "ryan")).lower()
        if self.speakers and speaker not in self.speakers:
            raise ValueError(f"qwen3 speaker {speaker!r} not in {self.speakers}")
        for sentence in split_sentences(text):
            wavs, sr = self.model.generate_custom_voice(
                text=sentence, language=voice.language, speaker=speaker,
                instruct=cfg.get("instruct", "") or None)
            yield as_audio(wavs[0] if isinstance(wavs, (list, tuple)) else wavs, sr)
