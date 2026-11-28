"""Qwen3-TTS through a sidecar process (``roplay.runtime.g2.voice.tts_sidecar``) over a unix socket.

The model runs in its own process and venv; this client only streams PCM back, so the voice loop
needs nothing beyond the standard library and numpy. Voice settings come from the persona's
``qwen3`` section: ``design`` (a voice description, 1.7B VoiceDesign, with ``quant`` Q8_0 or Q4_K_M)
or, without one, ``speaker`` + ``instruct`` (0.6B CustomVoice).

Only a sidecar that is not there (no socket, connection refused) raises ``SidecarDown``, the one
error the voice loop falls back to Kokoro for. Slow or failed generation raises other errors: the
piece (and the reply) is dropped, but the voice never switches mid-conversation. Closing the
stream (barge-in) hangs up, which stops the sidecar generating.
"""

from __future__ import annotations

import json
import os
import socket
import struct
from typing import Iterator

import numpy as np

from roplay.voice.types import Audio

SOCK = os.environ.get("ROPLAY_TTS_SOCK", "/tmp/roplay-tts.sock")


class SidecarDown(ConnectionError):
    """The sidecar process is not running (or not accepting): the only reason to fall back."""


def _read(f, n: int) -> bytes:
    b = f.read(n)
    if len(b) != n:
        raise ConnectionError("TTS sidecar closed the stream mid-reply")
    return b


class SidecarTTS:
    name = "qwen3fast"

    def __init__(self, sock: str = SOCK, first_timeout_s: float = 10.0, chunk_timeout_s: float = 2.0,
                 chunk: int = 4):
        self.sock, self.first_timeout_s, self.chunk_timeout_s, self.chunk = sock, first_timeout_s, chunk_timeout_s, chunk

    def request(self, text: str, voice) -> dict:
        cfg = voice.for_backend("qwen3")
        req = {"text": text, "language": voice.language, "chunk": self.chunk}
        if cfg.get("design"):
            req.update(design=cfg["design"], quant=cfg.get("quant", "Q8_0"))
        else:
            req.update(speaker=cfg.get("speaker", "ryan"), instruct=cfg.get("instruct", ""))
        return req

    def stream(self, text: str, voice) -> Iterator[Audio]:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.settimeout(0.5)
            try:
                s.connect(self.sock)
            except OSError as ex:  # missing socket / refused / not accepting: the process is gone
                raise SidecarDown(f"TTS sidecar not reachable at {self.sock}: {ex!r}") from ex
            s.sendall(json.dumps(self.request(text, voice)).encode() + b"\n")
            s.settimeout(self.first_timeout_s)
            f = s.makefile("rb")
            head = json.loads(f.readline() or b"{}")
            if not head.get("ok"):
                raise RuntimeError(f"TTS sidecar: {head.get('error', 'no answer')}")
            sr = int(head.get("sr", 24000))
            s.settimeout(self.chunk_timeout_s)
            while True:
                (n,) = struct.unpack("<I", _read(f, 4))
                if n == 0:
                    return
                yield Audio(np.frombuffer(_read(f, n), dtype=np.float32).copy(), sr)
        finally:
            s.close()
