"""Data types and backend protocols shared by every part of the voice stack."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterator, Optional, Protocol

import numpy as np


@dataclass
class Audio:
    """Mono float32 samples in [-1, 1] at ``rate`` Hz."""

    samples: np.ndarray
    rate: int

    @property
    def seconds(self) -> float:
        return len(self.samples) / float(self.rate)


@dataclass
class Utterance:
    """One spoken turn, cut by the voice-activity detector."""

    audio: Audio
    stream_id: int = 0
    t_begin: float = field(default_factory=time.time)  # wall clock of the first frame
    t_end: float = field(default_factory=time.time)  # wall clock of the end-of-speech flag
    # how the end was called: the silence waited before it, and why ("model" = Smart Turn said done,
    # "silence" = hard cap, "quick" = a paused reply, "" = unknown); the felt lag includes the silence
    silence_ms: float = 0.0
    end_reason: str = ""


@dataclass
class Transcript:
    text: str
    language: Optional[str] = None
    backend: str = ""
    latency_s: float = 0.0


class STT(Protocol):
    name: str

    def transcribe(self, audio: Audio, language: Optional[str] = None) -> Transcript: ...


class TTS(Protocol):
    name: str

    def stream(self, text: str, voice: "VoiceSpec") -> Iterator[Audio]:  # noqa: F821
        """Yield audio sentence by sentence, so playback can start before synthesis ends."""
        ...


class AudioOut(Protocol):
    def play(self, audio: Audio) -> None:
        """Queue audio for playback; returns before it finishes."""

    def wait(self) -> None:
        """Block until everything queued has played."""


class AudioIn(Protocol):
    def utterances(self) -> Iterator[Utterance]: ...
