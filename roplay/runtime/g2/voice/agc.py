"""Automatic gain control for the turn audio that goes to speech-to-text.

Why: the user's voice reaches the STT very quiet (12-12, 30 lines through the live front-end:
whole-turn RMS -46.5 dBFS at 1 m, -50 at 2 m; noise floor -51 / -52.6), and Nemotron streaming
does not normalise its input: at 2 m it returned nothing on 12/30 turns as recorded, 4/30 with the
turn RMS normalised to -26 dBFS (no blanks at 1 m at any gain).

Where: a wrapper around the ``segment.Segmenter`` sink. The segmenter's decisions (VAD, energy
trigger, barge-in, echo canceller, beam, end-of-turn model on the Thor path) all run on its own
signal before the sink, so they see exactly what they saw before; only the outgoing turn audio
(the ``audio`` chunks and the ``end`` PCM) is scaled.

How (streaming-safe): one gain per turn, fixed on the turn's FIRST audio chunk and kept until its
end. The first chunk is always the preroll plus the speech onset that opened the turn (>= 320 +
96 ms, more when the beam holds the turn to aim), and its loud-window level tracks the whole
turn's RMS within ~2 dB on the recorded set (``LEVEL_OFFSET_DB``). A cross-turn tracker was the
alternative, but it lags a turn behind every change of distance (1 m -> 2 m needs ~4 dB more) and
has nothing for the first turn. The limiter is memoryless (a soft knee per sample), so the ``end``
PCM is exactly the streamed chunks concatenated.

Cost: per chunk one multiply, one compare and a tanh on the few samples above the knee; the level
is measured once per turn (32 ms window RMS + a partial sort). Timed on an M-series Mac: ~3 us per
32 ms chunk (0.01% of real time) and ~13 us for a 1 s first chunk; a few times that on the board's
A76 is still < 0.1% of the core (beam + echo there: 2.4%).

Checked (12-12 set, this module streamed as the board sends it, Nemotron on the Thor): 2 m blanks
12/30 -> 4/30 (as the offline -26 dBFS normalisation and a fixed x10), 1 m still 0/30.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from typing import Callable, Optional

import numpy as np

from roplay.runtime.g2.voice.segment import WIN
from roplay.voice.types import Audio, Utterance

log = logging.getLogger("roplay.voice")

# Whole-turn RMS the STT should get. 12-12 set (Nemotron streaming, 30 lines at 2 m): normalising
# each turn's RMS to -26 dBFS left 4/30 blanks, the same as a fixed x10 (4) and near x30 (3),
# against 12 as recorded. (stt_set_1212/score/gain.json)
TARGET_DBFS = -26.0

# How far the level we can measure on the first chunk (``speech_level``) sits above the whole
# turn's RMS, median over the 60 turns of the 12-12 set: +1.9 dB on a 416 ms first chunk (the
# shortest: preroll + start), +2.15 dB on 700 ms (sd 1.35 / 1.1 dB). Added to the target so the
# turn as a whole lands at TARGET_DBFS (replayed: median -26.7 dBFS at 1 m, -25.4 at 2 m).
LEVEL_OFFSET_DB = 2.0

# Most gain we apply (x20). The largest gain -26 dBFS normalisation needed on the 60 turns was
# x20.6 (2 m). It lifts the board's noise floor (-52.6 dBFS at 2 m) to ~-26.6 dBFS, below the x30
# level at which Nemotron still transcribed best (3 blanks); more would only lift noise.
MAX_GAIN_DB = 26.0

# Least gain (x1): never quieter than today. The STT and Smart Turn were scored on these levels;
# a loud talker is handled by the limiter, not by attenuating.
MIN_GAIN_DB = 0.0

# Fraction of the first chunk's 32 ms windows (the loudest) that set the level. The first chunk is
# preroll (320 ms, room noise) + >= 96 ms of speech onset: speech fills ~1/4 of it at minimum.
LOUD_FRACTION = 0.25

# Soft-limiter knee (-6 dBFS). On the 12-12 set the turn peaks sit 11-18.6 dB above the turn RMS,
# so at TARGET_DBFS ordinary speech peaks at <= -7.4 dBFS and passes untouched; above the knee
# samples are bent smoothly toward full scale (reached only ~4x past it), so nothing wraps or
# hard-clips.
KNEE = 0.5


def db(x: float) -> float:
    return 20.0 * math.log10(max(x, 1e-12))


def speech_level(x: np.ndarray, loud_fraction: float = LOUD_FRACTION) -> float:
    """RMS of the loudest ``loud_fraction`` of the 32 ms windows in ``x`` (linear)."""
    x = np.asarray(x, np.float32)
    n = len(x) // WIN
    if n == 0:
        return float(np.sqrt(np.mean(x * x))) if len(x) else 0.0
    p = np.mean(x[: n * WIN].reshape(n, WIN) ** 2, axis=1)
    k = max(1, math.ceil(loud_fraction * n))
    return float(np.sqrt(np.mean(np.partition(p, n - k)[n - k:])))


def soft_limit(x: np.ndarray, knee: float = KNEE) -> np.ndarray:
    """Identity below ``knee``; above it a tanh bend toward +-1 (memoryless, |y| <= 1: full scale
    only for inputs far past it, which float32 tanh rounds to 1)."""
    y = np.asarray(x, np.float32).copy()
    over = np.abs(y) > knee
    if over.any():
        a = np.abs(y[over])
        y[over] = np.sign(y[over]) * (knee + (1.0 - knee) * np.tanh((a - knee) / (1.0 - knee)))
    return y


class TurnGain:
    """Segmenter sink wrapper: scales each turn's audio to the STT's level, one gain per turn.

    ``Segmenter(TurnGain(sink), ...)``. Events other than ``audio`` / ``end`` pass through as they
    are; ``begin`` starts a new turn (gain decided on its first audio chunk)."""

    def __init__(self, sink: Callable, target_dbfs: float = TARGET_DBFS, level_offset_db: float = LEVEL_OFFSET_DB,
                 max_gain_db: float = MAX_GAIN_DB, min_gain_db: float = MIN_GAIN_DB,
                 loud_fraction: float = LOUD_FRACTION, knee: float = KNEE):
        self.sink = sink
        self.want_db = target_dbfs + level_offset_db
        self.max_gain_db, self.min_gain_db = max_gain_db, min_gain_db
        self.loud_fraction, self.knee = loud_fraction, knee
        self.gain: Optional[float] = None  # this turn's (linear); None until its first chunk
        self.gain_db: Optional[float] = None
        self.sid: Optional[int] = None

    def decide(self, x: np.ndarray) -> float:
        level_db = db(speech_level(x, self.loud_fraction))
        self.gain_db = float(np.clip(self.want_db - level_db, self.min_gain_db, self.max_gain_db))
        self.gain = 10.0 ** (self.gain_db / 20.0)
        log.info("[voice] agc     turn %s gain x%.1f (%+.1f dB; onset level %.1f dBFS)", self.sid, self.gain,
                 self.gain_db, level_db)
        return self.gain

    def apply(self, x: np.ndarray) -> np.ndarray:
        if self.gain is None:
            self.decide(x)
        return soft_limit(np.asarray(x, np.float32) * np.float32(self.gain), self.knee)

    def __call__(self, kind, *a):
        if kind == "begin":
            self.gain, self.gain_db, self.sid = None, None, a[0] if a else None
        elif kind == "audio":
            au = a[0]
            a = (Audio(self.apply(au.samples), au.rate),) + a[1:]
        elif kind == "end":
            u: Utterance = a[0]
            a = (dataclasses.replace(u, audio=Audio(self.apply(u.audio.samples), u.audio.rate)),) + a[1:]
        return self.sink(kind, *a)


def add_agc_arg(ap) -> None:
    """``--agc on|off`` (default on) for the front-ends' command lines."""
    ap.add_argument("--agc", choices=["on", "off"], default="on",
                    help="gain on the turn audio sent to STT (VAD / barge-in / echo untouched); off = as recorded")


def maybe_agc(sink: Callable, on) -> Callable:
    """``sink`` wrapped in a ``TurnGain`` if ``on`` (True or "on"), else as is."""
    return TurnGain(sink) if on in (True, "on") else sink
