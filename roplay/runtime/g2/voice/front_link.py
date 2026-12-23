"""Thor side of the voice-board front-end (``front_board.py``): turns arrive as events, ready
for the speech-to-text listener -- the same calls ``segment.Segmenter`` makes on its sink:
("barge", id, t, how), ("begin", id, t), ("audio", Audio), ("end", Utterance).

Back to the board: Smart Turn's verdict when it asks whether a turn is over (run here on the
GPU, on the turn's audio as received), and whether a reply is paused on the customer.

Times: the board stamps its own wall clock, which drifts (~8 % slow on the robot of 12-12) and
is stepped forward by its time sync (~3.3 s every ~37 s), so no long-lived offset holds. Each
event carries ``tw``, the board's clock when it was sent; a time ``t`` on that event lies only
moments before it (the same audio chunk's stamp, or that stamp less a sample-counted pre-roll),
so we map it with that event's own offset: ours = arrival - (tw - t). A turn's start is the one
time sent long after it was stamped (with the end, a whole turn later): it is taken from the
turn's begin event instead. This keeps ``interrupt.recent()`` and turn times (and so the felt
lag measured from them) on the speaker's timeline.
Turn ids get a per-connection prefix so a board restart can't reuse an id we still track.
"""

from __future__ import annotations

import logging
import socket
import threading
import time
from typing import Callable, Optional

import numpy as np

from roplay.runtime.g2.voice.wire import EV_PORT, pack_event, read_event, recv_exact_fn
from roplay.voice.types import Audio, Utterance

log = logging.getLogger("roplay.voice")


class BoardFront:
    def __init__(self, sink: Callable, endpoint: Optional[Callable[[np.ndarray], float]] = None,
                 quick: Optional[Callable[[], bool]] = None, bind: str = "0.0.0.0", port: int = EV_PORT,
                 silent_warn_s: float = 45.0):
        self.sink, self.endpoint, self.quick = sink, endpoint, quick
        self.addr = (bind, port)
        self.epoch = 0
        self.offset = 0.0  # our arrival - the board's send stamp, of the latest event that had one
        self.begun: dict = {}  # id -> (board time, our time) of the turn's begin
        self.turns: dict = {}  # id -> list of float32 chunks
        self.open: Optional[int] = None
        self.last_rx = 0.0
        self.silent_warn_s = silent_warn_s
        self.conn: Optional[socket.socket] = None
        self._send_lock = threading.Lock()
        self._closed = threading.Event()
        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(self.addr)
        self.srv.listen(1)
        self.port = self.srv.getsockname()[1]
        log.info("[voice] front   waiting for the voice board on %s:%d", bind, self.port)
        self._threads = [threading.Thread(target=self._serve, daemon=True, name="board-front"),
                         threading.Thread(target=self._watch, daemon=True, name="board-quick")]
        for t in self._threads:
            t.start()

    def close(self, timeout: float = 2.0) -> None:
        """Stop listening and end both threads (tests; the Thor process just exits)."""
        self._closed.set()
        try:  # wake a blocked accept() (closing the listener alone doesn't on macOS)
            host = "127.0.0.1" if self.addr[0] in ("", "0.0.0.0") else self.addr[0]
            socket.create_connection((host, self.port), timeout=0.5).close()
        except OSError:
            pass
        for s in (self.conn, self.srv):
            if s is not None:
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    s.close()
                except OSError:
                    pass
        for t in self._threads:
            t.join(timeout)

    # -- helpers -----------------------------------------------------------------------------
    def _t(self, t: float) -> float:
        """A board time ``t`` of the event being handled, on our clock (see module docstring)."""
        return t + self.offset

    def _t_begin(self, i: int, t: float) -> float:
        """A turn's start sent with its end: anchored on the begin event, which was sent when the
        turn opened -- the end's own offset would carry a whole turn's drift (and any clock step)."""
        if i not in self.begun:
            return self._t(t)
        tb, ours = self.begun[i]
        return ours + (t - tb)

    def _id(self, sid: int) -> int:
        return self.epoch * 1_000_000 + int(sid)

    def _send(self, msg: dict) -> None:
        c = self.conn
        if c is None:
            return
        try:
            with self._send_lock:
                c.sendall(pack_event(msg))
        except OSError:
            pass

    # -- threads -----------------------------------------------------------------------------
    def _serve(self) -> None:
        while not self._closed.is_set():
            try:
                conn, addr = self.srv.accept()
            except OSError:  # closed
                return
            if self._closed.is_set():
                conn.close()
                return
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.epoch += 1
            self.offset = 0.0
            self.begun.clear()
            self.conn, self.last_rx = conn, time.time()  # the quiet clock starts now
            log.info("[voice] front   voice board connected from %s", addr[0])
            self._send({"k": "quick", "on": bool(self.quick and self.quick())})
            rx = recv_exact_fn(conn)
            try:
                while True:
                    m, pcm = read_event(rx)
                    try:
                        self._heard(m, pcm, time.time())
                    except Exception:  # noqa: BLE001 -- one event that fails (a field missing, the loop's own
                        # handler, the endpoint model) isn't the end of hearing: this thread is the robot's ears,
                        # and with it gone nothing said afterwards -- "stop" included -- arrived any more
                        log.exception("[voice] front   event %r failed (still listening)",
                                      m.get("k") if isinstance(m, dict) else m)
            except (EOFError, OSError, ValueError) as e:
                log.warning("[voice] front   voice board disconnected: %r", e)
            self.conn = None
            try:
                conn.close()
            except OSError:
                pass
            if self.open is not None:  # don't leave the listener waiting on a turn
                self._end(self.open, None, None, None)

    def _watch(self) -> None:
        last, warned = None, False
        while not self._closed.wait(0.02):
            q = bool(self.quick()) if self.quick else False
            if self.conn is not None and q != last:
                self._send({"k": "quick", "on": q})
                last = q
            if self.conn is None:
                last = None
            quiet = self.conn is not None and time.time() - self.last_rx > self.silent_warn_s
            if quiet and not warned:
                log.warning("[voice] front   nothing from the voice board for %.0f s", self.silent_warn_s)
            warned = quiet

    # -- events ------------------------------------------------------------------------------
    def _heard(self, m: dict, pcm: bytes, rx: float) -> None:
        """One event from the board, arrived at ``rx`` on our clock."""
        self.last_rx = rx
        if isinstance(m, dict) and "tw" in m:  # an older board sends none: keep the last offset
            self.offset = rx - m["tw"]
        self._on(m, pcm)

    def _end(self, i: int, pcm: Optional[bytes], t0: Optional[float], t1: Optional[float],
             sil: float = 0.0, why: str = "") -> None:
        chunks = self.turns.pop(i, [])
        self.begun.pop(i, None)
        if pcm:
            x = np.frombuffer(pcm, "<f4").astype(np.float32)
        else:
            x = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
        now = time.time()
        self.open = None if self.open == i else self.open
        self.sink("end", Utterance(Audio(x, 16000), i, t0 if t0 is not None else now, t1 if t1 is not None else now,
                                   silence_ms=float(sil or 0.0), end_reason=str(why or "")))

    def _on(self, m: dict, pcm: bytes) -> None:
        k = m.get("k")
        if k == "log":
            log.log(m.get("lvl", logging.INFO), "[board] %s", m.get("msg", ""))
        elif k == "barge":
            self.sink("barge", self._id(m["sid"]), self._t(m["t"]), m.get("how", "speech"))
        elif k == "begin":
            i = self._id(m["sid"])
            if self.open is not None and self.open != i:  # its end was lost: close it first
                self._end(self.open, None, None, None)
            self.turns[i], self.open = [], i
            self.begun[i] = (m["t"], self._t(m["t"]))
            self.sink("begin", i, self.begun[i][1])
        elif k == "audio":
            i = self._id(m["sid"])
            if i in self.turns:  # audio of a turn we saw begin (not one cut by a reconnect)
                x = np.frombuffer(pcm, "<f4").astype(np.float32)
                self.turns[i].append(x)
                self.sink("audio", Audio(x, 16000))
        elif k == "end":
            i = self._id(m["sid"])
            if i in self.turns:
                self._end(i, pcm, self._t_begin(i, m["t0"]), self._t(m["t1"]), m.get("sil", 0.0), m.get("why", ""))
        elif k == "ep":
            i = self._id(m["sid"])
            p = 0.0
            if self.endpoint is not None and self.turns.get(i):
                t = time.perf_counter()
                p = float(self.endpoint(np.concatenate(self.turns[i])))
                log.info("[voice] endturn p=%.2f (%.0f ms)", p, 1e3 * (time.perf_counter() - t))
            self._send({"k": "ep", "n": m["n"], "p": p})
