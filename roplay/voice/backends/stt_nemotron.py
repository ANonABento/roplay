"""Streaming STT: NVIDIA Nemotron Speech Streaming EN 0.6B via NeMo (GPU).

A cache-aware FastConformer-RNNT, the streaming sibling of Parakeet. Audio goes in as it
arrives, in fixed chunks; the encoder keeps caches so every chunk is computed once, and the
text grows while the person is still talking. Latency is set by the right (lookahead) context,
in 80 ms encoder frames:

    lookahead_frames  0 -> 80 ms chunks   1 -> 160 ms   6 -> 560 ms   13 -> 1120 ms

Use:
    stt = NemotronStreamingSTT()
    s = stt.session()
    for chunk in mic:            # any chunk length; buffered internally
        partial = s.feed(chunk)  # text so far
    tr = s.finish()              # flushes the lookahead, returns the final Transcript

``transcribe(audio)`` runs the same streaming path over a finished clip, so it also works
as a drop-in for the utterance-at-a-time loop (and as a fair benchmark against Parakeet).

Follows NeMo's cache-aware microphone demo (conformer_stream_step + pre-encode feature
cache). English only; punctuation and casing included.
"""

from __future__ import annotations

import copy
import logging
import threading
from typing import Optional, Sequence

import numpy as np

from roplay.voice.audio import resample
from roplay.voice.types import Audio, Transcript

MODEL = "nvidia/nemotron-speech-streaming-en-0.6b"
FRAME_MS = 80  # one encoder frame
RATE = 16000


class NemotronStreamingSTT:
    name = "nemotron"

    def __init__(self, model: str = MODEL, device: str = "cuda", lookahead_frames: int = 6,
                 left_frames: int = 70, boost: Sequence[str] = (), boost_alpha: float = 1.0,
                 boost_score: float = 1.0):
        """``boost``: words/phrases to favour (NeMo phrase boosting, decode time, no retraining).
        On 28 labelled G2 turns (Mac, CPU) the fast-food role's list took WER 28.7% -> 24.1% and
        menu words 76% -> 96% at alpha 2 / context score 2 (alpha 1: 25.3% / 88%; alpha 3 no
        better). Default alpha 1 / score 1: live on the G2 (11-30) alpha 2 heard "Can you tell me
        about the menu?" as "Coke meal about the menu." 3 times out of 3 and "Tell me about the
        menu" as "Coke."; alpha 1 got all of them right and still fixed "Uh coat." -> "Uh Coke"."""
        import nemo.collections.asr as nemo_asr  # heavy; imported on demand
        import torch
        from omegaconf import open_dict

        self.torch = torch
        self.model = nemo_asr.models.ASRModel.from_pretrained(model_name=model).to(device).eval()
        self.model.encoder.set_default_att_context_size([left_frames, lookahead_frames])
        self.boost_alpha, self.boost_score = boost_alpha, boost_score
        self.batched = bool(boost)  # boosting needs the batched decoder; plain greedy is cheapest
        self.lock = threading.Lock()  # decoder swaps (set_boost) wait for the running step
        self._decoding(boost)

        # Our own preprocessor: no dither, no padding, so features are deterministic.
        cfg = copy.deepcopy(self.model._cfg.preprocessor)
        with open_dict(cfg):
            cfg.dither = 0.0
            cfg.pad_to = 0
        self.pre = type(self.model).from_config_dict(cfg).to(self.model.device).eval()
        self.features = int(cfg.features)
        self.hop = int(round(cfg.window_stride * RATE))  # 160 samples = one 10 ms mel frame
        self.half_win = int(cfg.get("n_fft") or 512) // 2  # a centred frame reaches this far right
        scfg = self.model.encoder.streaming_cfg
        two = lambda v: (int(v[0]), int(v[1])) if isinstance(v, (list, tuple)) else (int(v), int(v))
        self.chunk_frames = two(scfg.chunk_size)  # mel frames per step: (first, later) = (49, 56)
        self.cache_frames = two(scfg.pre_encode_cache_size)[1]  # 9 frames of left context
        self.drop_extra = int(scfg.drop_extra_pre_encoded)
        self.lookahead_frames = lookahead_frames
        self.chunk_samples = self.chunk_frames[1] * self.hop
        self.latency_ms = (lookahead_frames + 1) * FRAME_MS
        self.warm_up()

    def _decoding(self, boost: Sequence[str]) -> None:
        import importlib.util

        from omegaconf import open_dict

        torch = self.torch
        dec = self.model.cfg.decoding
        with open_dict(dec):  # greedy, no alignments: lowest per-step cost
            dec.strategy = "greedy_batch" if self.batched else "greedy"
            dec.greedy.boosting_tree = None
            if boost:
                dec.greedy.boosting_tree = {"key_phrases_list": list(boost), "context_score": self.boost_score,
                                            "depth_scaling": 2.0,
                                            "use_triton": torch.cuda.is_available()
                                            and importlib.util.find_spec("triton") is not None}
                dec.greedy.boosting_tree_alpha = self.boost_alpha
            dec.preserve_alignments = False
            if hasattr(self.model, "joint"):
                dec.greedy.max_symbols = 10
                dec.fused_batch_size = -1
        self.model.change_decoding_strategy(dec, verbose=False)

    def set_boost(self, boost: Sequence[str]) -> None:
        """Swap the boosted words while running (``roplay.voice.vocab.Vocab.on_change``). A turn
        being decoded finishes its current step on the old words, then continues on the new."""
        import time as _time

        t = _time.perf_counter()
        with self.lock:
            self.batched = self.batched or bool(boost)
            self._decoding(boost)
        logging.getLogger("roplay.voice").info("[voice] vocab   Nemotron re-boosted with %d words in %.0f ms",
                                               len(boost), 1e3 * (_time.perf_counter() - t))

    def warm_up(self) -> None:
        self.transcribe(Audio(np.zeros(RATE, dtype=np.float32), RATE))

    def session(self) -> "StreamSession":
        return StreamSession(self)

    def transcribe(self, audio: Audio, language: Optional[str] = None) -> Transcript:
        a = resample(audio, RATE)
        s = self.session()
        for i in range(0, len(a.samples), self.chunk_samples):
            s.feed(Audio(a.samples[i:i + self.chunk_samples], RATE))
        return s.finish(language)


class StreamSession:
    """One utterance's streaming state. Not thread-safe; one session per speaker turn.

    Mel features are computed over the continuous stream, not per chunk: frame k is centred
    on sample k*hop and is computed only once the audio reaches k*hop + n_fft/2, with real
    neighbours on both sides. (Featurizing each chunk on its own zero-pads every chunk edge;
    on the Thor that produced stray full stops and repeated words at every 560 ms boundary.)
    """

    CTX = 2  # hops of left context given to the featurizer (2*160 = 320 >= n_fft/2 = 256)

    def __init__(self, stt: NemotronStreamingSTT):
        self.stt = stt
        m = stt.model
        self.cache_ch, self.cache_t, self.cache_ch_len = m.encoder.get_initial_cache_state(batch_size=1)
        self.hyps = None
        self.pred_out = None
        self.raw = np.zeros(0, dtype=np.float32)  # samples from raw_start on
        self.raw_start = 0  # absolute sample index of raw[0]
        self.total = 0  # samples received
        self.next_frame = 0  # next mel frame to hand the encoder
        self.feat_cache = None  # last cache_frames mel frames already used
        self.text = ""
        self.steps = 0

    def _frames(self, k0: int, n: int):
        """Mel frames k0..k0+n-1 of the stream (caller guarantees the audio is there)."""
        stt, torch = self.stt, self.stt.torch
        s0 = max(0, (k0 - self.CTX) * stt.hop)
        j0 = k0 - s0 // stt.hop
        x = self.raw[s0 - self.raw_start:]
        dev = stt.model.device
        with torch.inference_mode():
            sig = torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0).to(dev)
            feats, _ = stt.pre(input_signal=sig, length=torch.tensor([len(x)], device=dev))
        return feats[:, :, j0:j0 + n]

    def _ready(self, n: int) -> bool:
        last = self.next_frame + n - 1
        return last * self.stt.hop + self.stt.half_win <= self.total

    def _step(self, n: int, last: bool = False) -> None:
        stt, torch = self.stt, self.stt.torch
        feats = self._frames(self.next_frame, n)
        n = feats.shape[-1]
        first = self.feat_cache is None
        x = feats if first else torch.cat([self.feat_cache, feats], dim=-1)
        self.feat_cache = x[:, :, -stt.cache_frames:]
        self.next_frame += n
        keep_from = (max(0, self.next_frame - self.CTX) * stt.hop) - self.raw_start
        if keep_from > 0:  # forget audio no future frame needs
            self.raw, self.raw_start = self.raw[keep_from:], self.raw_start + keep_from
        with stt.lock, torch.inference_mode():
            out = stt.model.conformer_stream_step(
                processed_signal=x, processed_signal_length=torch.tensor([x.shape[-1]], device=x.device),
                cache_last_channel=self.cache_ch, cache_last_time=self.cache_t,
                cache_last_channel_len=self.cache_ch_len, keep_all_outputs=last,
                previous_hypotheses=self.hyps, previous_pred_out=self.pred_out,
                drop_extra_pre_encoded=0 if first else stt.drop_extra, return_transcription=True)
        self.pred_out, texts, self.cache_ch, self.cache_t, self.cache_ch_len, self.hyps = out[:6]
        head = texts[0] if texts else ""
        self.text = str(getattr(head, "text", head) or "").strip()
        self.steps += 1

    def _chunk(self) -> int:
        return self.stt.chunk_frames[0 if self.feat_cache is None else 1]

    def feed(self, audio: Audio) -> str:
        """Add audio (any length, any rate); returns the text so far."""
        a = resample(audio, RATE).samples.astype(np.float32, copy=False)
        self.raw = np.concatenate([self.raw, a])
        self.total += len(a)
        while self._ready(self._chunk()):
            self._step(self._chunk())
        return self.text

    def fork(self) -> "StreamSession":
        """An independent copy of this session (for an early ``finish()`` on the copy while this one
        keeps listening): audio buffer, encoder caches and decoder state are copied, the model shared."""
        import copy

        torch = self.stt.torch
        new = copy.copy(self)
        new.raw = self.raw.copy()
        clone = (lambda t: t.clone() if isinstance(t, torch.Tensor) else copy.deepcopy(t))
        new.cache_ch, new.cache_t, new.cache_ch_len = clone(self.cache_ch), clone(self.cache_t), clone(self.cache_ch_len)
        new.feat_cache = None if self.feat_cache is None else self.feat_cache.clone()
        new.pred_out = copy.deepcopy(self.pred_out)
        new.hyps = copy.deepcopy(self.hyps)
        return new

    def finish(self, language: Optional[str] = None) -> Transcript:
        """End of speech: append one chunk plus a window of silence so the lookahead sees past
        the last word, run the remaining frames (last step keeps all outputs), return text."""
        stt = self.stt
        end_frame = self.total // stt.hop + 1  # frames covering real audio
        self.feed(Audio(np.zeros(stt.chunk_samples + 2 * stt.half_win, dtype=np.float32), RATE))
        while self.next_frame < end_frame + stt.chunk_frames[1]:
            n = min(self._chunk(), (self.total - stt.half_win) // stt.hop + 1 - self.next_frame)
            if n <= 0:
                break
            self._step(n, last=self.next_frame + n >= end_frame + stt.chunk_frames[1] or n < self._chunk())
        return Transcript(text=self.text, language=language, backend=stt.name)
