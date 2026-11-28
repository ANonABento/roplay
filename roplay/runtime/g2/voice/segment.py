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


class Mvdr:
    """Streaming adaptive MVDR beamformer over the 4 head mics (Souden form, no mic geometry).

    Noise covariance is learned from windows the VAD calls silence, speech covariance from
    windows it calls speech; weights w_f = (Phi_n^-1 Phi_s)[:, ref] / tr(Phi_n^-1 Phi_s) are
    refreshed every ``update_s``. Until enough speech has been seen it passes the reference mic.
    On the G2 the fan/drive noise is directional at low-mid frequencies (inter-mic coherence
    0.9-0.98), so MVDR nulls it: offline on a recorded session it lifted 1-3 kHz SNR from
    2.4 to 12.0 dB and Parakeet went from 3/11 to 9/11 correct sentences.

    STFT 512 / hop 128 with sqrt-Hann weighted overlap-add: 24 ms latency. ``state_path``
    persists the covariances so a restart starts warm.
    """

    N, HOP = 512, 128

    def __init__(self, mics: int = 4, ref: int = 0, noise_tc_s: float = 2.0, speech_tc_s: float = 30.0,
                 update_s: float = 0.5, min_speech_frames: int = 375, state_path: Optional[str] = None):
        self.M, self.ref = mics, ref
        self.win = np.sqrt(np.hanning(self.N + 1)[:-1]).astype(np.float32)
        self.F = self.N // 2 + 1
        fps = 16000 / self.HOP
        self.an, self.as_ = np.exp(-1 / (noise_tc_s * fps)), np.exp(-1 / (speech_tc_s * fps))
        self.Phn = np.tile(np.eye(mics, dtype=np.complex64) * 1e-6, (self.F, 1, 1))
        self.Phy = np.zeros_like(self.Phn)
        self.n_speech, self.min_speech = 0, min_speech_frames
        self.w = np.zeros((self.F, mics), np.complex64)
        self.w[:, ref] = 1.0
        self.inb = np.zeros((self.N, mics), np.float32)
        self.fill = self.N - self.HOP  # samples already in inb (zeros at start)
        self.pend = np.zeros((0, mics), np.float32)
        self.ola = np.zeros(self.N, np.float32)
        self.frames: list = []  # STFT frames since the last VAD label
        self.update_every, self.since = int(update_s * fps), 0
        self.state_path = state_path
        if state_path:
            self.load(state_path)

    # -- persistence -----------------------------------------------------------------------
    def load(self, path: str) -> None:
        import os

        if os.path.exists(path):
            d = np.load(path)
            if d["Phn"].shape == self.Phn.shape:
                self.Phn, self.Phy, self.n_speech = d["Phn"], d["Phy"], int(d["n_speech"])
                self._update()
                log.info("[voice] beam    loaded state (%d speech frames) from %s", self.n_speech, path)

    def save(self, path: Optional[str] = None) -> None:
        path = path or self.state_path
        if path:
            np.savez(path, Phn=self.Phn, Phy=self.Phy, n_speech=self.n_speech)

    # -- streaming -------------------------------------------------------------------------
    def __call__(self, x: np.ndarray) -> np.ndarray:
        """x: (n, mics) float32 -> (n',) beamformed mono; output lags input by N-HOP samples."""
        self.pend = np.concatenate([self.pend, x[:, : self.M]])
        out = []
        while len(self.pend) >= self.HOP:
            hop, self.pend = self.pend[: self.HOP], self.pend[self.HOP:]
            self.inb = np.concatenate([self.inb[self.HOP:], hop])
            X = np.fft.rfft(self.inb * self.win[:, None], axis=0)  # (F, M)
            self.frames.append(X)
            Y = np.einsum("fm,fm->f", self.w.conj(), X)
            y = np.fft.irfft(Y, n=self.N).astype(np.float32) * self.win
            self.ola += y
            out.append(self.ola[: self.HOP] / 2.0)  # sqrt-Hann^2 at hop N/4 sums to 2
            self.ola = np.concatenate([self.ola[self.HOP:], np.zeros(self.HOP, np.float32)])
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    def label(self, p: float, muted: bool = False) -> None:
        """VAD verdict for the frames since the last call: learn noise or speech from them."""
        frames, self.frames = self.frames, []
        if muted or not frames:  # robot talking: neither the room's noise nor the user
            return
        X = np.stack(frames)  # (T, F, M)
        R = np.einsum("tfm,tfn->fmn", X, X.conj()) / len(frames)
        if p < 0.1:
            a = self.an ** len(frames)
            self.Phn = a * self.Phn + (1 - a) * R
        elif p > 0.8:
            a = self.as_ ** len(frames)
            self.Phy = a * self.Phy + (1 - a) * R if self.n_speech else R
            self.n_speech += len(frames)
        self.since += len(frames)
        if self.since >= self.update_every:
            self.since = 0
            self._update()

    def _update(self) -> None:
        """Rank-1 MVDR: steer to the principal eigenvector of the noise-whitened speech
        covariance (robust when Phi_y - Phi_n is not PSD early on), normalised to the ref mic."""
        if self.n_speech < self.min_speech:
            return
        load = 1e-3 * np.trace(self.Phn, axis1=1, axis2=2).real[:, None, None] / self.M
        Pn = self.Phn + load * np.eye(self.M)
        # generalized eigenproblem Phi_y v = lambda Phi_n v via Cholesky whitening
        L = np.linalg.cholesky(Pn)
        Li = np.linalg.inv(L)
        C = Li @ self.Phy @ np.conj(np.transpose(Li, (0, 2, 1)))
        _, V = np.linalg.eigh(C)
        u = V[:, :, -1]  # principal (largest) eigenvector, whitened space
        h = np.einsum("fmn,fn->fm", L, u)  # back to mic space: steering vector (relative TF)
        h = h / np.where(np.abs(h[:, self.ref:self.ref + 1]) < 1e-12, 1e-12, h[:, self.ref:self.ref + 1])
        Pinv_h = np.linalg.solve(Pn, h[:, :, None])[:, :, 0]
        den = np.einsum("fm,fm->f", h.conj(), Pinv_h)
        w = Pinv_h / np.where(np.abs(den) < 1e-12, 1e-12, den)[:, None]
        if np.all(np.isfinite(w)):
            self.w = w.astype(np.complex64)


class WebRtcClean:
    """Streaming WebRTC noise suppression (+ optional AGC) in 10 ms frames, ~1% of a core.

    Removes the G2's steady fan/drive whine (tones at 3.2 and 4.1 kHz, broadband 1-8 kHz)
    that otherwise masks consonants. Output lags input by < 10 ms (frames are buffered)."""

    def __init__(self, suppression: int = 3, auto_gain_dbfs: int = 0):
        from webrtc_noise_gain import AudioProcessor

        self.ap = AudioProcessor(auto_gain_dbfs, suppression)
        self.rest = np.zeros(0, np.int16)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        pcm = np.concatenate([self.rest, (np.clip(x, -1, 1) * 32767).astype(np.int16)])
        n = len(pcm) // 160 * 160
        self.rest = pcm[n:]
        out = [np.frombuffer(self.ap.Process10ms(pcm[i:i + 160].tobytes()).audio, dtype=np.int16)
               for i in range(0, n, 160)]
        return (np.concatenate(out).astype(np.float32) / 32768.0) if out else np.zeros(0, np.float32)


class BandPass:
    """Streaming Butterworth band-pass (keeps filter state across calls)."""

    def __init__(self, lo: float = 100.0, hi: float = 3000.0, rate: int = 16000, order: int = 4):
        from scipy.signal import butter, sosfilt_zi

        self.sos = butter(order, [lo, hi], btype="bandpass", fs=rate, output="sos")
        self.zi = sosfilt_zi(self.sos) * 0.0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        from scipy.signal import sosfilt

        if not len(x):
            return x
        y, self.zi = sosfilt(self.sos, x, zi=self.zi)
        return y.astype(np.float32)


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
                 ref_rms: float = 0.01, ref_hold_ms: int = 400,
                 clean: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                 vad_filter: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                 beam: Optional["Mvdr"] = None,
                 endpoint: Optional[Callable[[np.ndarray], float]] = None,
                 quick_end_ms: int = 250, recheck_ms: int = 160, endpoint_p: float = 0.5,
                 hard_end_ms: int = 1200):
        """``endpoint``: end-of-turn model (e.g. ``roplay.voice.turn.SmartTurn``). With it a
        turn ends after ``quick_end_ms`` of silence when the model says the turn is complete
        (re-checked every ``recheck_ms``), and after ``hard_end_ms`` regardless. Without it,
        after ``end_silence_ms``."""
        """``clean``: streaming denoiser for the mic mix (turn audio and VAD both use it).
        ``vad_filter``: extra streaming filter for the VAD input only (e.g. ``BandPass``)."""
        self.sink, self.prob, self.mics = sink, prob or silero_prob(), mics
        self.clean, self.vad_filter, self.beam = clean, vad_filter, beam
        # the beamformer learns from a VAD on the plain mic average, never on its own output
        self.learn_prob = (silero_prob() if prob is None else prob) if beam is not None else None
        self.lbuf = np.zeros(0, np.float32)
        self.vbuf = np.zeros(0, np.float32)
        self.start_p, self.stop_p = start_p, stop_p
        self.start_n = max(1, start_ms * 16 // WIN)
        self.end_n = max(1, end_silence_ms * 16 // WIN)
        self.endpoint, self.endpoint_p = endpoint, endpoint_p
        self.quick_n = max(1, quick_end_ms * 16 // WIN)
        self.recheck_n = max(1, recheck_ms * 16 // WIN)
        self.hard_n = max(1, hard_end_ms * 16 // WIN)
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
            mics = x[:, : min(self.mics, channels)].astype(np.float32) / 32768.0
            if self.beam is not None:
                self.lbuf = np.concatenate([self.lbuf, mics.mean(axis=1)])
                mic = self.beam(mics)
                while len(self.lbuf) >= WIN:  # label the beamformer's recent frames
                    lw, self.lbuf = self.lbuf[:WIN], self.lbuf[WIN:]
                    self.beam.label(self.learn_prob(lw), t < self.robot_until)
            else:
                mic = mics.mean(axis=1)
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
        if self.clean is not None:
            mic = self.clean(mic)
        v = self.vad_filter(mic) if self.vad_filter is not None else mic
        self.buf = np.concatenate([self.buf, mic])
        self.vbuf = np.concatenate([self.vbuf, v])
        while len(self.buf) >= WIN:
            w, self.buf = self.buf[:WIN], self.buf[WIN:]
            vw, self.vbuf = self.vbuf[:WIN], self.vbuf[WIN:]
            self._window(w, t, vw)

    def _window(self, w: np.ndarray, t: float, vw: Optional[np.ndarray] = None) -> None:
        self.stats["windows"] += 1
        muted = t < self.robot_until
        p = 0.0 if muted else self.prob(w if vw is None else vw)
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
        if self._turn_over(muted):
            utt = Utterance(Audio(np.concatenate(self.turn), 16000), self.sid, self.t_begin, t)
            self.turn, self.voiced = None, 0
            self.stats["turns"] += 1
            self.sink("end", utt)

    def _turn_over(self, muted: bool) -> bool:
        if len(self.turn) >= self.max_n or (muted and self.silent >= 3):
            return True
        if self.endpoint is None:
            return self.silent >= self.end_n
        if self.silent >= self.hard_n:
            self.end_reason = "silence"
            return True
        if self.silent >= self.quick_n and (self.silent - self.quick_n) % self.recheck_n == 0:
            import time as _t

            t0 = _t.perf_counter()
            pc = self.endpoint(np.concatenate(self.turn))
            done = pc >= self.endpoint_p
            log.info("[voice] endturn p=%.2f after %d ms silence (%.0f ms) -> %s", pc,
                     self.silent * WIN // 16, 1e3 * (_t.perf_counter() - t0), "end" if done else "wait")
            if done:
                self.end_reason = "model"
            return done
        return False
