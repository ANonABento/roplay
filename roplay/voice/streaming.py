"""Live transcription: feed a streaming STT while the person talks, hand out finished turns.

Plug ``StreamingListener`` in as an audio source's ``sink`` (begin / audio / end events). A
worker thread owns the STT session, so the audio thread never waits on the GPU. Each finished
turn comes out of ``turns()`` as ``(Utterance, Transcript)``; the transcript is ready about one
chunk after the end-of-speech flag instead of a whole utterance's worth of compute later.

If the streaming backend fails on a turn, that turn is transcribed whole by ``fallback`` (any
utterance STT, e.g. Parakeet), so one bad turn degrades instead of going silent.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Callable, Iterator, Optional, Tuple

from roplay.voice.loop import is_stop
from roplay.voice.recheck import keep_streamed
from roplay.voice.types import STT, Transcript, Utterance

log = logging.getLogger("roplay.voice")


class StreamingListener:
    def __init__(self, stt, fallback: Optional[STT] = None, language: Optional[str] = None,
                 on_partial: Optional[Callable[[str], None]] = None, final: Optional[STT] = None,
                 on_end: Optional[Callable[[], None]] = None,
                 on_final: Optional[Callable[[Utterance, Transcript], None]] = None,
                 final_when: Optional[Callable[[Utterance, str], Optional[str]]] = None,
                 final_prompt: Optional[Callable[[], str]] = None,
                 recites: Optional[Callable[[str, str], bool]] = None,
                 on_peek: Optional[Callable[[str], None]] = None):
        """``final``: optional utterance STT whose transcript of the whole turn replaces the
        streaming one (streaming still gives live partials). On the G2 Parakeet on the
        beamformed turn was the most accurate (9/11 vs Nemotron 7/11), for ~130 ms more.
        ``final_when(utt, streamed_text)``: run ``final`` only when this returns a reason
        (``roplay.voice.recheck.reason``); None = every turn. ``final_prompt()``: words to
        prompt ``final`` with (menu, what the robot just said). An empty final answer keeps the
        streaming text. ``recites(final_text, prompt)``: when the streaming STT heard nothing, a
        re-check that only reads back the robot's words from the prompt is dropped (the turn
        stays empty)."""
        self.recites = recites
        self.on_peek = on_peek  # peek(): the turn's words so far, finished early on a copy of the session
        self.stt, self.fallback, self.language, self.on_partial = stt, fallback, language, on_partial
        self.final, self.on_end, self.on_final = final, on_end, on_final
        self.final_when, self.final_prompt = final_when, final_prompt
        self.events: "queue.Queue[tuple]" = queue.Queue()
        self._peeked: Optional[str] = None
        self.out: "queue.Queue[Tuple[Utterance, Transcript]]" = queue.Queue()
        threading.Thread(target=self._work, daemon=True).start()

    # called from the audio thread: just queue
    def __call__(self, kind: str, *args) -> None:
        self.events.put((kind, args))

    def peek(self) -> None:
        """The end of the turn is being checked (the speaker went quiet): finish a copy of the
        streaming session now, on a side thread, and hand its text to ``on_peek`` -- the brain can
        start on it before the turn is confirmed and the real final runs. Unlike the live partial,
        which trails the audio by the model's lookahead (~0.56 s), the finished copy has the last
        word. Once per turn, again only if the partial changed (they spoke again). Thread-safe."""
        if self.on_peek is not None:
            self.events.put(("peek", ()))

    def _peek(self, sess, text: str) -> None:
        if sess is None or not hasattr(sess, "fork") or self._peeked == text:
            return
        self._peeked = text
        fork, t0 = sess.fork(), time.perf_counter()

        def run():
            try:
                words = fork.finish(self.language).text
                log.info("[voice] peek    %r in %.0f ms", words, 1e3 * (time.perf_counter() - t0))
                if words.strip():
                    self.on_peek(words)
            except Exception:  # noqa: BLE001 -- a guess; the real final is unaffected
                log.exception("[voice] peek failed")
        threading.Thread(target=run, daemon=True, name="peek").start()

    def _work(self) -> None:
        sess, failed, text, t_first = None, False, "", None
        while True:
            kind, args = self.events.get()
            try:
                if kind == "begin":
                    sess, failed, text, t_first = self.stt.session(), False, "", None
                    self._peeked = None
                elif kind == "peek":
                    if not failed:
                        self._peek(sess, text)
                elif kind == "audio" and sess is not None and not failed:
                    new = sess.feed(args[0])
                    if new and new != text:
                        text = new
                        if t_first is None:
                            t_first = time.time()
                        log.info("[voice] partial %r", text)
                        if self.on_partial:
                            self.on_partial(text)
                elif kind == "end":
                    utt = args[0]
                    t0 = time.perf_counter()
                    tr = None
                    if sess is not None and not failed:
                        try:
                            tr = sess.finish(self.language)
                        except Exception:  # noqa: BLE001
                            log.exception("[voice] streaming STT failed at end of turn; using fallback")
                    streamed = tr.text if tr is not None else ""
                    why = "every turn" if self.final_when is None else self.final_when(utt, streamed)
                    if self.final is not None and why:
                        try:
                            t1 = time.perf_counter()
                            prompt = self.final_prompt() if self.final_prompt else None
                            ftr = (self.final.transcribe(utt.audio, self.language, prompt=prompt) if prompt
                                   else self.final.transcribe(utt.audio, self.language))
                            if tr is not None and keep_streamed(streamed, ftr.text, is_stop, utt.audio.seconds, why):
                                log.info("[voice] recheck %r -> %r ignored, kept the streamed text (%s)",
                                         streamed, ftr.text, why)
                            elif (tr is not None and not streamed.strip() and prompt and self.recites
                                  and self.recites(ftr.text, prompt)):
                                log.info("[voice] recheck %r -> %r ignored, the robot's own words from the "
                                         "prompt (%s)", streamed, ftr.text, why)
                            elif ftr.text.strip() or tr is None:
                                if streamed != ftr.text:
                                    log.info("[voice] recheck %r -> %r (%s, %.0f ms)", streamed, ftr.text, why,
                                             1e3 * (time.perf_counter() - t1))
                                tr = ftr
                        except Exception:  # noqa: BLE001
                            log.exception("[voice] final STT failed; keeping the streaming text")
                    if tr is not None:
                        pass
                    elif self.fallback is not None:
                        tr = self.fallback.transcribe(utt.audio, self.language)
                    else:
                        tr = Transcript("", self.language, "none")
                    tr.latency_s = time.perf_counter() - t0
                    log.info("[voice] stt     %6.0f ms backend=%r audio_s=%.2f wall_s=%.2f lag_s=%.3f "
                             "first_words_s=%s text=%r", 1e3 * tr.latency_s, tr.backend, utt.audio.seconds,
                             utt.t_end - utt.t_begin, time.time() - utt.t_end,
                             None if t_first is None else round(t_first - utt.t_begin, 2), tr.text)
                    sess = None
                    if self.on_final is not None:  # e.g. barge-in: resume or cancel the robot's reply
                        try:
                            self.on_final(utt, tr)
                        except Exception:  # noqa: BLE001
                            log.exception("[voice] on_final hook failed")
                    self.out.put((utt, tr))
                    if self.on_end is not None:
                        self.on_end()
            except Exception:  # noqa: BLE001 -- fall back for the rest of this turn
                log.exception("[voice] streaming STT failed on %s; this turn goes to the fallback", kind)
                failed = True

    def turns(self) -> Iterator[Tuple[Utterance, Transcript]]:
        while True:
            yield self.out.get()
