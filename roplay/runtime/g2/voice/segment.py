"""Cut the G2's raw mic stream into turns ourselves (no wake word, no vendor VAD).

The voice board's ``/aima/hal/audio/capture`` is 16 kHz S16LE, 6 interleaved channels: 4 mics
then 2 reference channels (the signal going to the speaker). We

* average the mics to mono,
* run a speech detector (Silero VAD) on 32 ms windows,
* ignore the mics while the reference channels are loud -- that is the robot (or the vendor
  assistant) talking, and we must not transcribe our own voice. Half-duplex until we add echo
  cancellation (the reference channels are what an AEC needs).

Events go to ``sink`` exactly like ``audio_in.Assembler``'s: ("begin", id, t), ("audio",
Audio), ("end", Utterance), so ``StreamingListener`` transcribes while the person talks.
"""

from __future__ import annotations

import collections
import logging
import time
from typing import Callable, Optional

import numpy as np

from roplay.voice.types import Audio, Utterance

log = logging.getLogger("roplay.voice")
WIN = 512  # Silero's window at 16 kHz (32 ms)


def silero_prob() -> Callable[[np.ndarray], float]:
    import torch
    from silero_vad import load_silero_vad

    torch.set_num_threads(1)
    model = load_silero_vad()
    return lambda w: float(model(torch.from_numpy(w), 16000).item())


class Segmenter:
    def __init__(self, sink: Callable, prob: Optional[Callable[[np.ndarray], float]] = None,
                 mics: int = 4, start_p: float = 0.5, stop_p: float = 0.35, start_ms: int = 96,
                 end_silence_ms: int = 700, preroll_ms: int = 320, max_s: float = 30.0,
                 ref_rms: float = 0.01, ref_hold_ms: int = 400):
        self.sink, self.prob, self.mics = sink, prob or silero_prob(), mics
        self.start_p, self.stop_p = start_p, stop_p
        self.start_n = max(1, start_ms * 16 // WIN)
        self.end_n = max(1, end_silence_ms * 16 // WIN)
        self.pre = collections.deque(maxlen=max(1, preroll_ms * 16 // WIN))
        self.max_n = int(max_s * 16000 / WIN)
        self.ref_rms, self.ref_hold_s = ref_rms, ref_hold_ms / 1000
        self.buf = np.zeros(0, np.float32)
        self.turn = None  # list of windows while in a turn
        self.voiced = self.silent = 0
        self.robot_until = 0.0
        self.sid = 0
        self.t_begin = 0.0
        self.stats = {"windows": 0, "muted": 0, "turns": 0}
        self._last_log, self._mic_peak, self._ref_peak, self._p_max = 0.0, 0.0, 0.0, 0.0

    def feed(self, rate: int, channels: int, t: float, pcm: bytes) -> None:
        x = np.frombuffer(pcm, dtype="<i2")
        if channels > 1:
            x = x[: len(x) // channels * channels].reshape(-1, channels)
            mic = x[:, : min(self.mics, channels)].astype(np.float32).mean(axis=1) / 32768.0
            if channels > self.mics:  # reference channels: is the speaker playing?
                ref = x[:, self.mics:].astype(np.float32) / 32768.0
                r = float(np.sqrt(np.mean(ref * ref)))
                self._ref_peak = max(self._ref_peak, r)
                if r > self.ref_rms:
                    self.robot_until = t + self.ref_hold_s
        else:
            mic = x.astype(np.float32) / 32768.0
        if rate != 16000:
            from roplay.voice.audio import resample

            mic = resample(Audio(mic, rate), 16000).samples
        self._mic_peak = max(self._mic_peak, float(np.sqrt(np.mean(mic * mic))) if len(mic) else 0.0)
        if t - self._last_log >= 10:  # heartbeat: proves audio arrives and shows levels
            log.info("[voice] mic     %s mic_rms_max=%.4f ref_rms_max=%.4f speech_p_max=%.2f",
                     self.stats, self._mic_peak, self._ref_peak, self._p_max)
            self._last_log, self._mic_peak, self._ref_peak, self._p_max = t, 0.0, 0.0, 0.0
        self.buf = np.concatenate([self.buf, mic])
        while len(self.buf) >= WIN:
            w, self.buf = self.buf[:WIN], self.buf[WIN:]
            self._window(w, t)

    def _window(self, w: np.ndarray, t: float) -> None:
        self.stats["windows"] += 1
        muted = t < self.robot_until
        p = 0.0 if muted else self.prob(w)
        self._p_max = max(self._p_max, p)
        if muted:
            self.stats["muted"] += 1
        if self.turn is None:
            self.pre.append(w)
            self.voiced = self.voiced + 1 if p >= self.start_p else 0
            if self.voiced >= self.start_n:
                self.sid += 1
                self.t_begin = t - len(self.pre) * WIN / 16000
                self.turn = list(self.pre)
                self.pre.clear()
                self.silent = 0
                log.info("[voice] speech  turn %d started", self.sid)
                self.sink("begin", self.sid, self.t_begin)
                self.sink("audio", Audio(np.concatenate(self.turn), 16000))
            return
        self.turn.append(w)
        self.sink("audio", Audio(w, 16000))
        self.silent = self.silent + 1 if p < self.stop_p else 0
        if self.silent >= self.end_n or len(self.turn) >= self.max_n or (muted and self.silent >= 3):
            utt = Utterance(Audio(np.concatenate(self.turn), 16000), self.sid, self.t_begin, t)
            self.turn, self.voiced = None, 0
            self.stats["turns"] += 1
            self.sink("end", utt)
