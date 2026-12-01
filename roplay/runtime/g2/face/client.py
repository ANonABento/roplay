"""Drive the head-screen eyes (``eyes.py`` on the voice board) from the Thor.

Fire-and-forget UDP JSON to the voice board, so a missing or restarting face never slows the
voice loop. ``FaceLink`` is the ``face(kind, **kw)`` callable ``roplay.voice.loop.answer``
takes, plus two taps:

* ``tap(sink)`` wraps the segmenter's sink: turn begin -> listening (cyan dots pulse with the
  customer's voice), turn end -> thinking.
* ``heard()``: the customer has gone quiet and the end of their turn is being checked (250 ms in):
  thinking now, ~150-300 ms before the turn is confirmed; back to listening if their voice returns.
* ``on_chunk(t_play, rms)`` is ``HalSpeaker``'s per-chunk hook: at the moment each 100 ms
  of the robot's voice actually plays, the eyes go to "speaking" and bob with its loudness.
"""

from __future__ import annotations

import heapq
import json
import math
import socket
import threading
import time
from typing import Callable

import numpy as np

HOST, PORT = "10.42.0.111", 47800
HAL_LATENCY_S = 0.12  # HAL playback latency (same as hal_audio.HAL_LATENCY_S): 75-200 ms


class FaceLink:
    def __init__(self, host: str = HOST, port: int = PORT, mood_hold_s: float = 5.0):
        self.addr, self.mood_hold_s = (host, port), mood_hold_s
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.q: list = []  # (t_wall, seq, msg) to send at t_wall
        self.seq = 0
        self.cv = threading.Condition()
        self.speaking_until = 0.0
        self.early = False  # heard() switched to thinking before the turn was confirmed
        threading.Thread(target=self._timer, daemon=True).start()
        self.send(state="idle", emotion="neutral")

    # -- sending ---------------------------------------------------------------------------
    def send(self, **msg) -> None:
        try:
            self.sock.sendto(json.dumps(msg).encode(), self.addr)
        except OSError:
            pass  # the face is decoration: never let it break the voice loop

    def send_at(self, t: float, **msg) -> None:
        with self.cv:
            self.seq += 1
            heapq.heappush(self.q, (t, self.seq, msg))
            self.cv.notify()

    def _timer(self) -> None:
        while True:
            with self.cv:
                while not self.q or self.q[0][0] > time.time():
                    self.cv.wait(None if not self.q else max(0.0, self.q[0][0] - time.time()))
                _, _, msg = heapq.heappop(self.q)
            self.send(**msg)

    # -- the voice loop's face(kind, **kw) ------------------------------------------------
    def __call__(self, kind: str, **kw) -> None:
        if kind == "mood":
            self.send(emotion=kw.get("name", "neutral"), hold=self.mood_hold_s)
        elif kind == "idle":
            # the reply may still be queued in the speaker; go idle once it has played
            self.send_at(max(time.time(), self.speaking_until), state="idle", level=0.0)
        elif kind in ("listening", "thinking"):
            self.send(state=kind)

    def heard(self) -> None:
        if not self.early:
            self.early = True
            self.send(state="thinking", level=0.0)

    # -- taps ------------------------------------------------------------------------------
    def on_chunk(self, t_play: float, rms: float) -> None:
        """One chunk of robot speech starts playing (HAL-side) at ``t_play``."""
        t = t_play + HAL_LATENCY_S
        self.speaking_until = max(self.speaking_until, t + 0.1)
        self.send_at(t, state="speaking", level=round(min(1.0, rms / 0.15), 3))

    def tap(self, sink: Callable) -> Callable:
        last = [0.0]

        def wrapped(kind: str, *args) -> None:
            sink(kind, *args)
            if kind == "begin":
                self.early = False
                self.send(state="listening")
            elif kind == "audio":
                now = time.time()
                if now - last[0] >= 0.05:  # <= 20 level updates / s
                    last[0] = now
                    x = args[0].samples
                    rms = float(np.sqrt(np.mean(x * x))) if len(x) else 0.0
                    level = round(max(0.0, min(1.0, (20 * math.log10(rms + 1e-9) + 46) / 26)), 3)
                    if not self.early:
                        self.send(level=level)
                    elif level > 0.6:  # they're talking again (about -30 dBFS): not done after all
                        self.early = False
                        self.send(state="listening", level=level)
            elif kind == "end":
                if not self.early:
                    self.send(state="thinking", level=0.0)
                self.early = False

        return wrapped
