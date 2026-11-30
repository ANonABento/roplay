"""Qwen3-TTS through a sidecar process (``roplay.runtime.g2.voice.tts_sidecar``) over a unix socket.

The model runs in its own process and venv; this client only streams PCM back, so the voice loop
needs nothing beyond the standard library and numpy. Voice settings come from the persona's
``qwen3`` section: ``clone`` (a voice locked with ``roplay.voice.voice_lock``, 1.7B Base; used only
when its reference files exist), else ``design`` (a voice description, 1.7B VoiceDesign, with
``quant`` Q8_0 or Q4_K_M -- a new speaker each sentence), else ``speaker`` + ``instruct`` (0.6B
CustomVoice).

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


# Common first words of a reply, pre-rendered per locked voice: a reply that starts with one plays
# it at once and generates the rest while it plays (each generation costs ~250 ms before sound on
# the Thor, even for "Sure!"). A persona can add its own with qwen3.openers.
OPENERS = ("Sure!", "Sure,", "Sure.", "Okay,", "Okay!", "Okay.", "Got it!", "Got it.", "Got it,", "Alright,",
           "All right,", "Of course!", "No problem!", "Absolutely!", "Yes!", "Yeah,", "Hmm,", "Oh,", "Sorry,",
           "Thanks!", "Hi there!", "Hey there!", "Hello!", "Welcome in!", "Great choice!", "Coming right up!")

# Whole lines said often enough to render once per locked voice and play with no GPU (11-30: the
# lines that stalled 0.7-1.1 s live were uncached ones like these). A persona adds its own with
# qwen3.phrases. Fillers are non-committal on purpose ("Mm-hm.", never "Sure!"): the brain may say no.
PHRASES = ("I'm not sure I understand.", "Sorry, could you say that again?", "Anything else?",
           "What can I get you?", "What would you like to order?", "What would you like to order today?",
           "Coming right up.", "Is that for here or to go?", "Mm-hm.", "One sec.", "Let me check.",
           "Hmm, let me see.", "Okay, one moment.")
# Any other line the TTS renders in full is kept too (learned), up to this length and count per voice;
# a line with digits is not (prices and counts change).
LEARN_MAX_CHARS, LEARN_MAX_LINES = 80, 400

# Each piece's audio is capped (the sidecar passes max_frames() as max_new_tokens): sampling can
# miss the end-of-speech token and run on as noise (6 s of static after a 1.4 s phrase, seen live).
# The codec ("12 Hz") runs at 12.5 frames/s. Until 11-30 the cap was 0.5 + 0.08 s/char at a
# wrongly assumed 12 fps: 9 % of live pieces were cut at it mid-word ("...big, creamy," ended
# "big, cr-"), because this voice takes 0.045 s/char typically, 0.07-0.11 in the slow tail, plus
# leading silence and ~0.6 s at a dash. Now ~2.5x the typical length.
FPS = 12.5
CAP_KEY = "cap2"  # in the phrase cache key: audio learned under the old, too-short cap is never replayed


def max_frames(text: str) -> int:
    return int(FPS * max(2.0, 1.0 + 0.12 * len(text)))


def capped(seconds: float, text: str) -> bool:
    """The audio ran to the cap: the model was cut off, not done (within half a frame)."""
    return seconds >= (max_frames(text) - 0.5) / FPS


def phrase_key(text: str) -> str:
    """Same line, same audio: case and spacing don't matter, punctuation does ("Sure!" vs "Sure.")."""
    t = text.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return " ".join(t.lower().split())


class SidecarTTS:
    name = "qwen3fast"

    def __init__(self, sock: str = SOCK, first_timeout_s: float = 10.0, chunk_timeout_s: float = 2.0,
                 chunk: int = 4, cache_dir: str | None = None):
        self.sock, self.first_timeout_s, self.chunk_timeout_s, self.chunk = sock, first_timeout_s, chunk_timeout_s, chunk
        self.cache_dir = cache_dir or os.path.join(os.environ.get("ROPLAY_DATA", "/tmp"), "openers")
        self.openers: dict = {}  # (clone name, opener) -> Audio
        self.phrases: dict = {}  # (clone name, phrase_key) -> Audio, seeded + learned (also on disk)
        self._refs: dict = {}  # clone name -> digest of its voice ref files
        self.hits = self.learned = 0
        from roplay.voice.voice_lock import REFS_BY_SIZE, tts_size

        # the size the sidecar was started with (both read $ROPLAY_DATA/tts_size at start): each
        # size has its own refs, so cached audio of one size is never played for the other
        self.size = tts_size()
        self.refs_dir = REFS_BY_SIZE[self.size]

    # -- opener cache --------------------------------------------------------------------------
    @staticmethod
    def _locked(voice):
        from roplay.voice.voice_lock import has_ref

        c = voice.for_backend("qwen3").get("clone")
        return c if c and has_ref(c) else None

    def _opener_list(self, voice):
        return tuple(OPENERS) + tuple(voice.for_backend("qwen3").get("openers") or ())

    def _key_file(self, name: str, opener: str, sub: str = "") -> str:
        import hashlib

        if name not in self._refs:
            from roplay.voice.voice_lock import ref_paths

            r = hashlib.sha1()
            for p in ref_paths(name, self.refs_dir):  # a re-locked voice (or the other size) gets fresh audio
                with open(p, "rb") as f:
                    r.update(f.read())
            self._refs[name] = r.digest()
        h = hashlib.sha1(opener.encode())
        h.update(self._refs[name])
        return os.path.join(self.cache_dir, name, sub, h.hexdigest()[:16] + ".npy")

    # -- phrase cache: whole lines --------------------------------------------------------------
    def _phrase(self, name: str, text: str):
        key = (name, phrase_key(text))
        a = self.phrases.get(key)
        if a is None:
            path = self._key_file(name, key[1] + "\0" + CAP_KEY, "phrases")
            if not os.path.exists(path):
                return None
            try:
                a = self.phrases[key] = Audio(np.load(path).astype(np.float32), 24000)
            except (OSError, ValueError):
                return None
        try:
            os.utime(self._key_file(name, key[1] + "\0" + CAP_KEY, "phrases"))  # recently used: kept when trimming
        except OSError:
            pass
        self.hits += 1
        return a

    def _learn(self, name: str, text: str, chunks) -> None:
        if not chunks:
            return
        x = np.concatenate([c.samples for c in chunks]).astype(np.float32)
        if capped(len(x) / chunks[0].rate, text):  # cut off by the cap: don't replay it forever
            return
        path = self._key_file(name, phrase_key(text) + "\0" + CAP_KEY, "phrases")
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.save(path, x)
            self.phrases[(name, phrase_key(text))] = Audio(x, chunks[0].rate)
            self.learned += 1
            d = os.path.dirname(path)
            files = sorted((os.path.join(d, f) for f in os.listdir(d)), key=os.path.getmtime)
            for old in files[:max(0, len(files) - LEARN_MAX_LINES)]:  # least recently used first
                os.remove(old)
        except OSError:
            pass

    def _learnable(self, text: str) -> bool:
        return 0 < len(text) <= LEARN_MAX_CHARS and not any(c.isdigit() for c in text)

    def _stream_learn(self, name, text: str, voice) -> Iterator[Audio]:
        """Generate; a line rendered to the end (not cut by a barge-in) is kept for next time."""
        if not name or not self._learnable(text):
            yield from self._stream(text, voice)
            return
        chunks = []
        for c in self._stream(text, voice):
            chunks.append(c)
            yield c
        self._learn(name, text, chunks)  # not reached when the consumer stops early

    def warm(self, voice) -> int:
        """Render (or load from disk) this voice's openers. Returns how many are ready; nothing for
        a voice that isn't locked (a designed voice changes speaker per generation)."""
        name = self._locked(voice)
        if not name:
            return 0
        for op in self._opener_list(voice):
            if (name, op) in self.openers:
                continue
            path = self._key_file(name, op)
            if os.path.exists(path):
                x = np.load(path)
            else:
                x = np.concatenate([c.samples for c in self._stream(op, voice)])
                os.makedirs(os.path.dirname(path), exist_ok=True)
                np.save(path, x.astype(np.float32))
            self.openers[(name, op)] = Audio(x.astype(np.float32), 24000)
        for ph in tuple(PHRASES) + tuple(voice.for_backend("qwen3").get("phrases") or ()):
            if self._phrase(name, ph) is None:
                self._learn(name, ph, list(self._stream(ph, voice)))
        self.hits = 0
        return sum(1 for k in self.openers if k[0] == name)

    def _split_opener(self, text: str, voice):
        name = self._locked(voice)
        if not name:
            return None, text
        for op in sorted(self._opener_list(voice), key=len, reverse=True):
            if (name, op) in self.openers and text[:len(op)].lower() == op.lower() and \
                    (len(text) == len(op) or text[len(op)].isspace()):
                return self.openers[(name, op)], text[len(op):].strip()
        return None, text

    def request(self, text: str, voice) -> dict:
        cfg = voice.for_backend("qwen3")
        req = {"text": text, "language": voice.language, "chunk": self.chunk}
        from roplay.voice.voice_lock import has_ref

        if cfg.get("clone") and has_ref(cfg["clone"]):  # a locked voice (voice_lock.py); else design
            req.update(clone=cfg["clone"])
        elif cfg.get("design"):
            req.update(design=cfg["design"], quant=cfg.get("quant", "Q8_0"))
        else:
            req.update(speaker=cfg.get("speaker", "ryan"), instruct=cfg.get("instruct", ""))
        return req

    def stream(self, text: str, voice) -> Iterator[Audio]:
        name = self._locked(voice)
        if name:
            whole = self._phrase(name, text)
            if whole is not None:  # the whole line was said before: no GPU at all
                yield whole
                return
        cached, rest = self._split_opener(text, voice)
        if cached is not None:
            yield cached
            if rest:
                hit = self._phrase(name, rest) if name else None
                yield from ([hit] if hit is not None else self._stream_learn(name, rest, voice))
            return
        yield from self._stream_learn(name, text, voice)

    def _stream(self, text: str, voice) -> Iterator[Audio]:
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
