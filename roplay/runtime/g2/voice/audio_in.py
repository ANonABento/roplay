"""Thor side of the mic path: accept the voice-board bridge and cut its frames into utterances.

An utterance runs from the first frame after a BEGIN flag to the END flag. A stream that goes
quiet for ``gap_s`` or runs past ``max_s`` is closed anyway so the loop never hangs.

For streaming STT, pass ``sink``: it is called as frames arrive --
``sink("begin", stream_id, t)``, ``sink("audio", Audio)``, ``sink("end", Utterance)`` -- so
transcription runs while the person is still talking. It must return quickly (queue the work).
"""

from __future__ import annotations

import logging
import queue
import socket
import threading
import time
from typing import Callable, Iterator, Optional

from roplay.runtime.g2.voice.wire import PORT, VAD_BEGIN, VAD_END, VAD_NONE, read_frame
from roplay.voice.audio import from_pcm16
from roplay.voice.types import Utterance

log = logging.getLogger("roplay.voice")


class Assembler:
    """Pure frame -> utterance logic (unit-tested without sockets)."""

    def __init__(self, max_s: float = 30.0, sink: Optional[Callable] = None):
        self.max_s = max_s
        self.sink = sink
        self._reset()

    def _reset(self):
        self.buf, self.rate, self.channels, self.stream_id, self.t_begin = bytearray(), 16000, 1, 0, None

    def _emit(self, t_end: float) -> Optional[Utterance]:
        if not self.buf:
            self._reset()
            return None
        utt = Utterance(from_pcm16(bytes(self.buf), self.rate, self.channels), self.stream_id,
                        self.t_begin or t_end, t_end)
        self._reset()
        if self.sink:
            self.sink("end", utt)
        return utt

    def feed(self, vad: int, rate: int, channels: int, stream_id: int, t: float, pcm: bytes):
        """Returns a finished Utterance or None."""
        out = None
        if vad == VAD_BEGIN and self.buf:  # new turn without an END: close the old one
            out = self._emit(t)
        if vad == VAD_NONE and self.t_begin is None:
            return out  # audio outside a turn
        if self.t_begin is None:
            self.t_begin, self.rate, self.channels, self.stream_id = t, rate, channels, stream_id
            if self.sink:
                self.sink("begin", stream_id, t)
        self.buf += pcm
        if self.sink and pcm:
            self.sink("audio", from_pcm16(pcm, rate, channels))
        if vad == VAD_END or len(self.buf) / (2 * channels * rate) >= self.max_s:
            out = self._emit(t)
        return out

    def flush(self, t: float) -> Optional[Utterance]:
        return self._emit(t) if self.t_begin is not None else None


class G2AudioIn:
    def __init__(self, port: int = PORT, bind: str = "0.0.0.0", gap_s: float = 1.5, max_s: float = 30.0,
                 sink: Optional[Callable] = None, segmenter=None):
        """``segmenter``: for the raw always-on mic stream (no VAD flags), an object with
        ``feed(rate, channels, t, pcm)`` that cuts turns itself (``segment.Segmenter``)."""
        self.port, self.bind, self.gap_s = port, bind, gap_s
        self.asm = Assembler(max_s, sink)
        self.seg = segmenter
        self.keep = sink is None  # with a sink, the sink owns finished turns
        self.q: "queue.Queue[Utterance]" = queue.Queue()
        self.last_frame = 0.0
        self.lock = threading.Lock()
        threading.Thread(target=self._serve, daemon=True).start()
        threading.Thread(target=self._watchdog, daemon=True).start()

    def _serve(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.bind, self.port))
        srv.listen(1)
        log.info("[voice] audio-in listening on %s:%d", self.bind, self.port)
        while True:
            conn, addr = srv.accept()
            log.info("[voice] bridge connected from %s", addr[0])
            with conn:
                def recv_exact(n, c=conn):
                    b = bytearray()
                    while len(b) < n:
                        chunk = c.recv(n - len(b))
                        if not chunk:
                            raise EOFError
                        b += chunk
                    return bytes(b)
                try:
                    while True:
                        frame = read_frame(recv_exact)
                        if self.seg is not None:
                            vad, rate, ch, sid, t, pcm = frame
                            self.seg.feed(rate, ch, t, pcm)
                            continue
                        with self.lock:
                            self.last_frame = time.time()
                            utt = self.asm.feed(*frame)
                        if utt and self.keep:
                            self.q.put(utt)
                except (EOFError, ConnectionError, ValueError) as ex:
                    log.warning("[voice] bridge disconnected: %r", ex)

    def _watchdog(self):
        while True:
            time.sleep(0.2)
            with self.lock:
                if self.asm.t_begin is not None and time.time() - self.last_frame > self.gap_s:
                    utt = self.asm.flush(time.time())
                    if utt:
                        if self.keep:
                            self.q.put(utt)
                        log.info("[voice] closed a turn after %.1f s of silence (no END flag)", self.gap_s)

    def utterances(self) -> Iterator[Utterance]:
        while True:
            yield self.q.get()
