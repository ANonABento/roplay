"""Small audio helpers: format conversion, resampling, WAV io, sentence splitting."""

from __future__ import annotations

import re
import wave
from typing import List

import numpy as np

from roplay.voice.types import Audio


def from_pcm16(data: bytes, rate: int, channels: int = 1) -> Audio:
    x = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        x = x[: len(x) - len(x) % channels].reshape(-1, channels).mean(axis=1)
    return Audio(x, rate)


def to_pcm16(audio: Audio) -> bytes:
    return (np.clip(audio.samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def as_audio(samples, rate: int) -> Audio:
    """Accept numpy / torch / list output from any model; return mono float32 Audio."""
    if hasattr(samples, "detach"):  # torch tensor
        samples = samples.detach().float().cpu().numpy()
    x = np.asarray(samples, dtype=np.float32).squeeze()
    if x.ndim > 1:  # (channels, n) or (n, channels)
        x = x.mean(axis=0 if x.shape[0] < x.shape[1] else 1)
    if x.size and np.abs(x).max() > 1.5:  # int16-scaled floats
        x = x / 32768.0
    return Audio(x, int(rate))


def resample(audio: Audio, rate: int) -> Audio:
    """Linear-interpolation resample. Fine for speech going to a 16 kHz speaker or ASR model."""
    if audio.rate == rate or len(audio.samples) == 0:
        return Audio(audio.samples, rate)
    n = int(round(len(audio.samples) * rate / audio.rate))
    t = np.linspace(0, len(audio.samples) - 1, n)
    return Audio(np.interp(t, np.arange(len(audio.samples)), audio.samples).astype(np.float32), rate)


def write_wav(path: str, audio: Audio) -> None:
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(audio.rate)
        w.writeframes(to_pcm16(audio))


def read_wav(path: str) -> Audio:
    with wave.open(path) as w:
        assert w.getsampwidth() == 2, "16-bit WAV only"
        return from_pcm16(w.readframes(w.getnframes()), w.getframerate(), w.getnchannels())


_SENT = re.compile(r"(?<=[.!?。！？;；])\s+|(?<=[。！？；])")


def split_sentences(text: str, max_chars: int = 220) -> List[str]:
    """Split into sentences for streaming TTS; long sentences are cut at commas, then spaces."""
    out: List[str] = []
    for s in (p.strip() for p in _SENT.split(text.strip())):
        while len(s) > max_chars:
            cut = max(s.rfind(",", 0, max_chars), s.rfind("，", 0, max_chars))
            if cut <= 0:
                cut = s.rfind(" ", 0, max_chars)
            if cut <= 0:
                cut = max_chars
            out.append(s[: cut + 1].strip())
            s = s[cut + 1 :].strip()
        if s:
            out.append(s)
    return out
