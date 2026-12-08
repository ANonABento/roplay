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
import os
import time
from typing import Callable, Optional

import numpy as np

from roplay.voice.types import Audio, Utterance

log = logging.getLogger("roplay.voice")
WIN = 512  # Silero's window at 16 kHz (32 ms)
LEVEL_HZ = float(os.environ.get("ROPLAY_MIC_LEVEL_HZ", "2"))  # `[voice] level` lines a second (the console's mic meter)


class EchoCanceller:
    """Removes the robot's own voice from the 4 mics, in the beamformer's STFT domain.

    The voice board's capture carries the speaker signal on 2 reference channels, sampled by the
    same ADC as the mics, so the echo path is fixed (speaker and mics are both in the head) and
    needs no delay search (measured: 1.9 ms). Per bin and mic, the echo is modelled as a
    ``taps``-frame FIR on the reference STFT (6 frames = 48 ms of reverb), fit by recursive least
    squares on frames where the robot talks and nobody else does. Offline on a G2 recording this
    removed 14-17 dB of echo at 100-2000 Hz (the robot's voice ended up at the fan-noise floor);
    WebRTC AEC3 managed ~1-2 dB under the same fan noise.

    Cold start: learning from zero, it removed ~13 dB from the next robot line after ~4 s of
    robot speech (also across sessions: trained on 11-27 audio, tested on 11-28), so it is
    ``ready`` (mics open while the robot talks) after ``min_frames`` = 4 s. The state is saved and
    reloaded, so a restart starts warm.
    """

    def __init__(self, F: int, mics: int = 4, taps: int = 6, tc_s: float = 30.0, fps: float = 125.0,
                 min_frames: int = 500, update_frames: int = 62):
        self.F, self.M, self.K = F, mics, taps
        self.a = np.exp(-1 / (tc_s * fps))
        self.Rh = np.zeros((F, taps), np.complex64)  # reference history, newest first
        self.Prr = np.zeros((F, taps, taps), np.complex64)
        self.Pxr = np.zeros((F, mics, taps), np.complex64)
        self.H = np.zeros((F, mics, taps), np.complex64)
        self.n, self.min_frames = 0, min_frames
        self.update_every, self.since = update_frames, 0
        self.pending: list = []  # (X_raw, Rh) since the last learn() call

    @property
    def ready(self) -> bool:
        return self.n >= self.min_frames

    def __call__(self, X: np.ndarray, R: np.ndarray) -> np.ndarray:
        """X: (F, M) mic frame, R: (F,) reference frame -> echo-cancelled (F, M)."""
        self.Rh = np.roll(self.Rh, 1, axis=1)
        self.Rh[:, 0] = R
        self.pending.append((X, self.Rh.copy()))
        if len(self.pending) > 64:  # nobody is calling learn(): don't grow forever
            self.pending = self.pending[-64:]
        if not self.ready:
            return X
        return X - np.einsum("fmk,fk->fm", self.H, self.Rh)

    def learn(self, ok: bool) -> None:
        """Fold the frames since the last call into the echo model if ``ok`` (the robot was
        talking and nobody else was), else drop them."""
        frames, self.pending = self.pending, []
        if not ok or not frames:
            return
        X = np.stack([f[0] for f in frames])
        Rh = np.stack([f[1] for f in frames])
        a = self.a ** len(frames) if self.n else 0.0
        self.Prr = a * self.Prr + (1 - a) * np.einsum("tfk,tfl->fkl", Rh, Rh.conj()) / len(frames)
        self.Pxr = a * self.Pxr + (1 - a) * np.einsum("tfm,tfk->fmk", X, Rh.conj()) / len(frames)
        self.n += len(frames)
        self.since += len(frames)
        if self.since >= self.update_every:
            self.since = 0
            self._solve()

    def _solve(self) -> None:
        load = 1e-3 * np.trace(self.Prr, axis1=1, axis2=2).real[:, None, None] / self.K + 1e-12
        H = np.linalg.solve(self.Prr + load * np.eye(self.K), np.transpose(self.Pxr, (0, 2, 1)).conj())
        H = np.transpose(H, (0, 2, 1)).conj()  # (F, M, K): Pxr @ inv(Prr)
        if np.all(np.isfinite(H)):
            self.H = H.astype(np.complex64)

    def state(self) -> dict:
        return {"echo_Prr": self.Prr, "echo_Pxr": self.Pxr, "echo_n": self.n}

    def load(self, d) -> None:
        if "echo_Prr" in d and d["echo_Prr"].shape == self.Prr.shape:
            self.Prr, self.Pxr, self.n = d["echo_Prr"], d["echo_Pxr"], int(d["echo_n"])
            self._solve()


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

    Per-turn aim: the long-term speech covariance (30 s) points at wherever people *usually*
    stand, so a customer at the side would be partly treated as noise for tens of seconds.
    The noise model stays slow (fans don't move), but each turn is steered at its own talker:
    ``begin_turn`` collects the speech covariance of this turn only (including its onset, kept
    in a short history), ``turn_ready`` says when ~``turn_min_s`` of speech is in, and
    ``rerender`` re-synthesises the turn so far from the stored STFT frames with the new aim, so
    the first words are not lost to the old direction. ``end_turn`` returns to the long-term aim.

    Echo: pass the speaker reference to ``__call__`` and the robot's own voice is subtracted
    from every mic (``EchoCanceller``) before beamforming, so the mics can stay open while it
    talks (barge-in). ``echo_learn`` gates its training.
    """

    N, HOP = 512, 128

    def __init__(self, mics: int = 4, ref: int = 0, noise_tc_s: float = 2.0, speech_tc_s: float = 30.0,
                 update_s: float = 0.5, min_speech_frames: int = 375, state_path: Optional[str] = None,
                 turn_min_s: float = 0.3, turn_update_s: float = 0.25, turn_prior: float = 0.1,
                 history_s: float = 2.5, echo: bool = True):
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
        # per-turn aim: recent STFT frames (to re-render the turn) and recent labelled covariances
        self.idx = -1  # index of the last STFT frame
        self.ring: collections.deque = collections.deque(maxlen=int(history_s * fps))
        self.labels: collections.deque = collections.deque(maxlen=int(history_s * fps / 4) + 1)
        self.in_turn, self.turn_R, self.turn_n = False, None, 0
        self.turn_min, self.turn_prior = int(turn_min_s * fps), turn_prior
        self.turn_update_every, self.turn_since = int(turn_update_s * fps), 0
        self.turn_aimed = False
        self.match = None  # similarity of this turn's aim to the long-term aim (1 = same place)
        self.h_long = None
        self.echo = EchoCanceller(self.F, mics, fps=fps) if echo else None
        self.rinb = np.zeros(self.N, np.float32)
        self.rpend = np.zeros(0, np.float32)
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
            if self.echo is not None:
                self.echo.load(d)
                log.info("[voice] echo    loaded state (%d robot-speech frames, %s)", self.echo.n,
                         "active" if self.echo.ready else "still learning")

    def save(self, path: Optional[str] = None) -> None:
        path = path or self.state_path
        if path:
            extra = self.echo.state() if self.echo is not None else {}
            np.savez(path, Phn=self.Phn, Phy=self.Phy, n_speech=self.n_speech, **extra)

    def echo_ready(self) -> bool:
        return self.echo is not None and self.echo.ready

    def echo_learn(self, ok: bool) -> None:
        if self.echo is not None:
            self.echo.learn(ok)

    # -- streaming -------------------------------------------------------------------------
    def __call__(self, x: np.ndarray, ref: Optional[np.ndarray] = None) -> np.ndarray:
        """x: (n, mics) float32 [, ref: (n,) speaker reference] -> (n',) beamformed mono;
        output lags input by N-HOP samples."""
        self.pend = np.concatenate([self.pend, x[:, : self.M]])
        use_ref = ref is not None and self.echo is not None
        if use_ref:
            self.rpend = np.concatenate([self.rpend, ref])
        out = []
        while len(self.pend) >= self.HOP:
            hop, self.pend = self.pend[: self.HOP], self.pend[self.HOP:]
            self.inb = np.concatenate([self.inb[self.HOP:], hop])
            X = np.fft.rfft(self.inb * self.win[:, None], axis=0)  # (F, M)
            if use_ref and len(self.rpend) >= self.HOP:
                rhop, self.rpend = self.rpend[: self.HOP], self.rpend[self.HOP:]
                self.rinb = np.concatenate([self.rinb[self.HOP:], rhop])
                X = self.echo(X, np.fft.rfft(self.rinb * self.win))
            self.frames.append(X)
            self.idx += 1
            self.ring.append(X)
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
        self.labels.append((self.idx, len(frames), p, R))
        if self.in_turn and p > 0.5:
            self.turn_R = R * len(frames) if self.turn_R is None else self.turn_R + R * len(frames)
            self.turn_n += len(frames)
            self.turn_since += len(frames)
            if self.turn_n >= self.turn_min and self.turn_since >= self.turn_update_every:
                self.turn_since = 0
                self._update()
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

    # -- per-turn aim ----------------------------------------------------------------------
    def begin_turn(self, back_frames: int) -> None:
        """A turn started ``back_frames`` STFT frames ago: aim at it from its own speech."""
        start = self.idx - back_frames
        self.in_turn, self.turn_R, self.turn_n, self.turn_since, self.match = True, None, 0, 0, None
        self.turn_aimed = False
        for end, n, p, R in self.labels:
            if end > start and p > 0.5:
                self.turn_R = R * n if self.turn_R is None else self.turn_R + R * n
                self.turn_n += n
        if self.turn_n >= self.turn_min:
            self._update()

    def turn_ready(self) -> bool:
        if not (self.in_turn and self.turn_n >= self.turn_min):
            return False
        if not self.turn_aimed:  # crossed the threshold between periodic updates: aim now
            self._update()
        return True

    def end_turn(self) -> None:
        self.in_turn, self.turn_R, self.turn_n = False, None, 0
        self._update()  # back to the long-term aim (what the VAD listens through between turns)

    def rerender(self, n: int) -> np.ndarray:
        """The last ``n`` output samples again, with the current weights (shorter if the
        history does not reach that far). Also redoes the pending overlap-add tail so the
        next output continues seamlessly."""
        K, H = self.idx, self.HOP
        first_kept = K - len(self.ring) + 1  # oldest frame in the history
        end = (K + 1) * H  # output emitted so far, in frame-placement samples
        start = max(end - n, (first_kept + 3) * H)  # need all 4 overlapping frames
        j0 = max(first_kept, start // H - 3)
        frames = list(self.ring)[j0 - first_kept:]
        buf = np.zeros((K - j0) * H + self.N, np.float32)
        for i, X in enumerate(frames):
            y = np.fft.irfft(np.einsum("fm,fm->f", self.w.conj(), X), n=self.N).astype(np.float32) * self.win
            buf[i * H:i * H + self.N] += y
        out = buf[start - j0 * H:end - j0 * H] / 2.0
        tail = buf[end - j0 * H:]
        self.ola = np.concatenate([tail, np.zeros(self.N - len(tail), np.float32)])
        return out

    def _steer(self, Phy, Pn):
        """Steering vector: principal eigenvector of the noise-whitened speech covariance
        (generalized eigenproblem via Cholesky; robust when Phi_y - Phi_n is not PSD)."""
        L = np.linalg.cholesky(Pn)
        Li = np.linalg.inv(L)
        C = Li @ Phy @ np.conj(np.transpose(Li, (0, 2, 1)))
        _, V = np.linalg.eigh(C)
        u = V[:, :, -1]  # principal (largest) eigenvector, whitened space
        h = np.einsum("fmn,fn->fm", L, u)  # back to mic space: relative transfer function
        return h / np.where(np.abs(h[:, self.ref:self.ref + 1]) < 1e-12, 1e-12, h[:, self.ref:self.ref + 1])

    def _update(self) -> None:
        """Rank-1 MVDR toward this turn's talker (if a turn has enough speech) or the long-term
        speech direction, normalised to the ref mic."""
        turn = self.in_turn and self.turn_n >= self.turn_min
        if not turn and self.n_speech < self.min_speech:
            return
        load = 1e-3 * np.trace(self.Phn, axis1=1, axis2=2).real[:, None, None] / self.M
        Pn = self.Phn + load * np.eye(self.M)
        if turn:
            Phy = self.turn_R / self.turn_n
            if self.n_speech >= self.min_speech and self.turn_prior > 0:  # small pull to the usual place
                scale = (np.trace(Phy, axis1=1, axis2=2).real
                         / np.maximum(np.trace(self.Phy, axis1=1, axis2=2).real, 1e-20))[:, None, None]
                Phy = Phy + self.turn_prior * scale * self.Phy
        else:
            Phy = self.Phy
        h = self._steer(Phy, Pn)
        if not np.all(np.isfinite(h)):
            return
        if turn and self.h_long is not None:  # how far this talker is from the usual direction
            f = slice(int(300 * self.N / 16000), int(3000 * self.N / 16000))
            a, b = h[f], self.h_long[f]
            self.match = float(np.mean(np.abs(np.einsum("fm,fm->f", a.conj(), b))
                                       / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)))
        elif not turn:
            self.h_long = h
        Pinv_h = np.linalg.solve(Pn, h[:, :, None])[:, :, 0]
        den = np.einsum("fm,fm->f", h.conj(), Pinv_h)
        w = Pinv_h / np.where(np.abs(den) < 1e-12, 1e-12, den)[:, None]
        if np.all(np.isfinite(w)):
            self.w = w.astype(np.complex64)
            self.turn_aimed = turn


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


class SileroOnnx:
    """Silero VAD v5 on onnxruntime + numpy only (the voice board has no torch). Same
    numbers as ``silero_vad``'s own ONNX wrapper: 512-sample windows with the previous
    window's last 64 samples prepended, recurrent state carried."""

    def __init__(self, path: Optional[str] = None):
        import os

        import onnxruntime

        if path is None:
            import silero_vad

            path = os.path.join(os.path.dirname(silero_vad.__file__), "data", "silero_vad.onnx")
        o = onnxruntime.SessionOptions()
        o.inter_op_num_threads = o.intra_op_num_threads = 1
        self.s = onnxruntime.InferenceSession(path, sess_options=o, providers=["CPUExecutionProvider"])
        self.sr = np.array(16000, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self.state = np.zeros((2, 1, 128), np.float32)
        self.ctx = np.zeros((1, 64), np.float32)

    def __call__(self, w: np.ndarray) -> float:
        x = np.concatenate([self.ctx, np.asarray(w, np.float32).reshape(1, -1)], axis=1)
        out, self.state = self.s.run(None, {"input": x, "state": self.state, "sr": self.sr})
        self.ctx = x[:, -64:]
        return float(out.reshape(-1)[0])


def silero_prob(onnx_path: Optional[str] = None) -> Callable[[np.ndarray], float]:
    """A fresh Silero instance (each keeps its own state): torch if available, else ONNX."""
    if onnx_path is None:
        try:
            import torch
            from silero_vad import load_silero_vad
        except ImportError:
            return SileroOnnx()
        torch.set_num_threads(1)
        model = load_silero_vad()
        return lambda w: float(model(torch.from_numpy(w), 16000).item())
    return SileroOnnx(onnx_path)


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
                 hard_end_ms: int = 1200, reaim: bool = True, barge_p: float = 0.8, barge_ms: int = 360,
                 max_hold_ms: int = 400, loud_rms: float = 0.012, loud_x: float = 4.0, loud_ms: int = 0,
                 residual: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
                 residual_lag: int = 384, res_prob: Optional[Callable[[np.ndarray], float]] = None,
                 res_barge_ms: int = 160):
        """``residual``: residual echo suppressor run on the beam's output with the speaker
        reference, e.g. ``dtln_aec.DtlnAec`` (lag ``residual_lag`` samples). While the robot
        talks, the speech detector listens to ITS output (a second Silero, ``res_prob``) and a
        barge-in needs only ``res_barge_ms``; the turn audio (STT) stays the beam's linear
        output, delayed to match. Offline on G2 recordings: short words over the robot caught
        15/15 (2/15 on the beam alone), no false triggers in 38 s of robot speech; DTLN's own
        output is too suppressed to transcribe (WER 100% vs 75% on the beam)."""
        """``endpoint``: end-of-turn model (e.g. ``roplay.voice.turn.SmartTurn``). With it a
        turn ends after ``quick_end_ms`` of silence when the model says the turn is complete
        (re-checked every ``recheck_ms``), and after ``hard_end_ms`` regardless. Without it,
        after ``end_silence_ms``."""
        """``clean``: streaming denoiser for the mic mix (turn audio and VAD both use it).
        ``vad_filter``: extra streaming filter for the VAD input only (e.g. ``BandPass``)."""
        self.sink, self.prob, self.mics = sink, prob or silero_prob(), mics
        self.clean, self.vad_filter, self.beam = clean, vad_filter, beam
        # aim the beam at each turn's talker and re-render the turn before handing it out
        # (needs the beam output unfiltered, so not with ``clean``)
        self.reaim = reaim and beam is not None and clean is None and hasattr(beam, "begin_turn")
        self.holding = False
        # full duplex: once the beam's echo canceller is trained, the mics stay open while the
        # robot talks and a turn that starts then is a barge-in -- it needs barge_ms of clear
        # speech (barge_p) on the echo-cancelled signal, and the sink gets ("barge", id, t) first
        self.barge_p, self.barge_n = barge_p, max(1, barge_ms * 16 // WIN)
        # ...or loud_ms of the echo-cancelled signal well above what is left of the robot's own
        # voice: max(loud_rms, loud_x * echo floor). The speech model barely scores a short word
        # ("stop", ~0.3 s) over the robot (p 0.01-0.25 measured), but its energy is ~4x the echo
        # residual. Such a turn only opens STT; nothing is heard until the words are known.
        # OFF by default (loud_ms=0): live on the G2 (11-30) the robot's own voice leaking past the
        # canceller crossed the threshold (0.013-0.017 vs 0.012, p 0.08-0.31), Whisper transcribed
        # the leak and the robot cut itself off mid-reply. Barge-in = confirmed speech only.
        self.loud_rms, self.loud_x = loud_rms, loud_x
        self.loud_n = max(1, loud_ms * 16 // WIN) if loud_ms > 0 else 0
        self.echo_floor = loud_rms / loud_x  # tracked live while the robot talks
        self.loud = 0
        self.turn_kind: Optional[str] = None  # "speech" | "loud" for a barge turn
        # never hold a turn's audio longer than this waiting for the aim: STT must keep streaming
        # (over the robot's voice the aim can't learn, so the hold lasted the whole turn: +0.5 s)
        self.max_hold_n = max(1, max_hold_ms * 16 // WIN)
        self.held = 0
        self.raw_p = 0.0  # speech prob on the plain mic mix (not aimed anywhere)
        # the beamformer learns from a VAD on the plain mic average, never on its own output
        self.learn_prob = (silero_prob() if prob is None else prob) if beam is not None else None
        self.lbuf = np.zeros(0, np.float32)
        self.vbuf = np.zeros(0, np.float32)
        self.start_p, self.stop_p = start_p, stop_p
        self.start_n = max(1, start_ms * 16 // WIN)
        self.end_n = max(1, end_silence_ms * 16 // WIN)
        self.quick_end: Optional[Callable[[], bool]] = None  # True -> end at quick_end_ms of silence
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
        # the console's live mic meter: a short window's level a few times a second (LEVEL_HZ; 0: off), beside the
        # 10 s heartbeat above (whose peak is all the meter had)
        self._lvl_last, self._lvl_peak, self._lvl_p = 0.0, 0.0, 0.0
        self.residual = residual if beam is not None else None
        self.rbuf = np.zeros(0, np.float32)
        if self.residual is not None:
            self.res_prob = res_prob or silero_prob()  # its own state: it hears another signal
            self.barge_n = max(1, res_barge_ms * 16 // WIN)
            self.lag = residual_lag
            # the beam's output lags its input by N-HOP: the reference must lag as much; the
            # residual lags the beam by residual_lag: the turn audio must lag as much
            self.rfifo = np.zeros(beam.N - beam.HOP, np.float32)
            self.yfifo = np.zeros(residual_lag, np.float32)

    def _residual(self, y: np.ndarray, ref: Optional[np.ndarray], n_in: int) -> np.ndarray:
        """Run the residual suppressor on the beam output ``y``; returns ``y`` delayed to line
        up with the residual output (which goes to ``rbuf``)."""
        self.rfifo = np.concatenate([self.rfifo, ref if ref is not None else np.zeros(n_in, np.float32)])
        r, self.rfifo = self.rfifo[: len(y)], self.rfifo[len(y):]
        z = np.asarray(self.residual(y, r), np.float32)
        self.rbuf = np.concatenate([self.rbuf, z])
        self.yfifo = np.concatenate([self.yfifo, y])
        y, self.yfifo = self.yfifo[: len(z)], self.yfifo[len(z):]
        return y

    def feed(self, rate: int, channels: int, t: float, pcm: bytes) -> None:
        x = np.frombuffer(pcm, dtype="<i2")
        if channels > 1:
            x = x[: len(x) // channels * channels].reshape(-1, channels)
            mics = x[:, : min(self.mics, channels)].astype(np.float32) / 32768.0
            ref = x[:, self.mics:].astype(np.float32) / 32768.0 if channels > self.mics else None
            if ref is not None:  # reference channels: is the speaker playing?
                r = float(np.sqrt(np.mean(ref * ref)))
                self._ref_peak = max(self._ref_peak, r)
                if r > self.ref_rms:
                    self.robot_until = t + self.ref_hold_s
            if self.beam is not None:
                self.lbuf = np.concatenate([self.lbuf, mics.mean(axis=1)])
                mic = self.beam(mics, ref[:, 0] if ref is not None else None)
                if self.residual is not None:
                    mic = self._residual(mic, ref[:, 0] if ref is not None else None, len(mics))
                robot = t < self.robot_until
                while len(self.lbuf) >= WIN:  # label the beamformer's recent frames
                    lw, self.lbuf = self.lbuf[:WIN], self.lbuf[WIN:]
                    self.raw_p = self.learn_prob(lw)
                    self.beam.label(self.raw_p, robot)
                    if hasattr(self.beam, "echo_learn"):  # robot talking, nobody else: learn its echo
                        self.beam.echo_learn(robot and self.turn is None and self.voiced == 0)
            else:
                mic = mics.mean(axis=1)
        else:
            mic = x.astype(np.float32) / 32768.0
        if rate != 16000:
            from roplay.voice.audio import resample

            mic = resample(Audio(mic, rate), 16000).samples
        self._level(mic, t)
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
            rw = None
            if self.residual is not None and len(self.rbuf) >= WIN:
                rw, self.rbuf = self.rbuf[:WIN], self.rbuf[WIN:]
            self._window(w, t, vw, rw)

    def _level(self, mic: np.ndarray, t: float) -> None:
        """The mic's level: into the 10 s heartbeat's peak, and a `[voice] level` line LEVEL_HZ times a second (the
        loudest chunk and the highest speech probability since the last one) for the console's live meter."""
        rms = float(np.sqrt(np.mean(mic * mic))) if len(mic) else 0.0
        self._mic_peak = max(self._mic_peak, rms)
        self._lvl_peak = max(self._lvl_peak, rms)
        if LEVEL_HZ > 0 and t - self._lvl_last >= 1.0 / LEVEL_HZ:
            log.info("[voice] level   mic_rms=%.4f speech_p=%.2f", self._lvl_peak, self._lvl_p)
            self._lvl_last, self._lvl_peak, self._lvl_p = t, 0.0, 0.0

    def _window(self, w: np.ndarray, t: float, vw: Optional[np.ndarray] = None,
                rw: Optional[np.ndarray] = None) -> None:
        self.stats["windows"] += 1
        robot = t < self.robot_until
        duplex = robot and self.beam is not None and getattr(self.beam, "echo_ready", lambda: False)()
        muted = robot and not duplex  # half duplex until the echo canceller has learned
        p = 0.0 if muted else self.prob(w if vw is None else vw)
        if rw is not None:
            pr = self.res_prob(rw)  # every window, so its state is warm when the robot starts
            if duplex:
                p = pr
        if self.reaim and not robot and (self.turn is None or self.holding):
            # until the beam has aimed at this turn, it points at the usual spot and can hide a
            # talker elsewhere: let the unaimed mic mix start (and hold) a turn too
            p = max(p, self.raw_p)
        self._p_max = max(self._p_max, p)
        self._lvl_p = max(self._lvl_p, p)
        if muted:
            self.stats["muted"] += 1
        if duplex:
            self.stats["duplex"] = self.stats.get("duplex", 0) + 1
        if self.turn is None:
            self.pre.append(w)
            need_p, need_n = (self.barge_p, self.barge_n) if duplex else (self.start_p, self.start_n)
            self.voiced = self.voiced + 1 if p >= need_p else 0
            how = "speech"
            if duplex and self.loud_n:
                v = w if vw is None else vw
                e = float(np.sqrt(np.mean(v * v)))
                thr = max(self.loud_rms, self.loud_x * self.echo_floor)
                self.loud = self.loud + 1 if e >= thr else 0
                if not self.loud:  # floor: falls fast, rises slowly (speech can't drag it up)
                    a = 0.2 if e < self.echo_floor else 0.005
                    self.echo_floor += a * (e - self.echo_floor)
                if self.loud >= self.loud_n and self.voiced < need_n:
                    how = f"loud {e:.4f} > {thr:.4f}"
            else:
                self.loud = 0
            if self.voiced >= need_n or (duplex and self.loud_n and self.loud >= self.loud_n):
                self.sid += 1
                self.t_begin = t - len(self.pre) * WIN / 16000
                self.turn = list(self.pre)
                self.pre.clear()
                self.silent = 0
                if duplex:
                    log.info("[voice] barge   turn %d over the robot (%s, p %.2f, echo floor %.4f)",
                             self.sid, how, p, self.echo_floor)
                    self.stats["barge"] = self.stats.get("barge", 0) + 1
                    self.turn_kind = "speech" if how == "speech" else "loud"
                    self.sink("barge", self.sid, t, self.turn_kind)
                log.info("[voice] speech  turn %d started", self.sid)
                self.sink("begin", self.sid, self.t_begin)
                if self.reaim:  # hold the audio until the beam has aimed at this talker
                    lag = (self.beam.N - self.beam.HOP) // self.beam.HOP
                    self.beam.begin_turn((len(self.turn) * WIN + len(self.buf)) // self.beam.HOP + lag + 1)
                    self.holding, self.held = True, 0
                    if self.beam.turn_ready():
                        self._flush_aimed()
                else:
                    self.sink("audio", Audio(np.concatenate(self.turn), 16000))
            return
        self.turn.append(w)
        if self.turn_kind == "loud":  # opened on loudness alone: upgrade once it is clearly speech
            self.voiced = self.voiced + 1 if duplex and p >= self.barge_p else 0
            if self.voiced >= self.barge_n:
                self.turn_kind = "speech"
                log.info("[voice] barge   turn %d is speech (p %.2f)", self.sid, p)
                self.sink("barge", self.sid, t, "speech")
        if self.holding:
            self.held += 1
            if self.beam.turn_ready() or self.held >= self.max_hold_n:
                self._flush_aimed()
        else:
            self.sink("audio", Audio(w, 16000))
        self.silent = self.silent + 1 if p < self.stop_p else 0
        if self._turn_over(muted):
            if self.holding:
                self._flush_aimed()
            if self.reaim:
                self.beam.end_turn()
            utt = Utterance(Audio(np.concatenate(self.turn), 16000), self.sid, self.t_begin, t,
                            silence_ms=self.silent * WIN / 16, end_reason=getattr(self, "end_reason", "") or "")
            self.end_reason = ""
            self.turn, self.voiced, self.loud, self.turn_kind = None, 0, 0, None
            self.stats["turns"] += 1
            self.sink("end", utt)

    def _flush_aimed(self) -> None:
        """Re-render the held turn (and the not-yet-windowed samples) with the new aim, then
        hand it to the sink; from here on the turn streams live."""
        self.holding = False
        n_turn, n_buf = len(self.turn) * WIN, len(self.buf)
        tail = len(self.yfifo) if self.residual is not None else 0  # beam output not yet released
        want = n_turn + n_buf + tail
        r = self.beam.rerender(want)
        if len(r) == want:
            self.turn = [r[i:i + WIN] for i in range(0, n_turn, WIN)]
            self.buf = r[n_turn:n_turn + n_buf]
            if tail:
                self.yfifo = r[n_turn + n_buf:]
        else:  # history too short (very long onset): keep what we have
            log.warning("[voice] beam    could only re-render %d of %d samples", len(r), want)
        m = self.beam.match
        log.info("[voice] beam    turn %d aimed from %.2f s of its speech, match to usual direction %s",
                 self.sid, self.beam.turn_n * self.beam.HOP / 16000, "n/a" if m is None else f"{m:.2f}")
        self.sink("audio", Audio(np.concatenate(self.turn), 16000))

    def _turn_over(self, muted: bool) -> bool:
        if len(self.turn) >= self.max_n or (muted and self.silent >= 3):
            return True
        if self.quick_end is not None and self.silent >= self.quick_n and self.quick_end():
            self.end_reason = "quick"  # a reply is paused on this turn: decide now, not after Smart Turn
            log.info("[voice] endturn after %d ms silence -> end (reply paused)", self.silent * WIN // 16)
            return True
        if self.endpoint is None:
            return self.silent >= self.end_n
        if self.silent >= self.hard_n:
            self.end_reason = "silence"
            return True
        if self.silent >= self.quick_n and (self.silent - self.quick_n) % self.recheck_n == 0:
            if self.holding:  # the end-of-turn model (maybe on the Thor) needs the turn's audio
                self._flush_aimed()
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
