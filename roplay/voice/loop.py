"""The conversation loop: utterance -> STT -> respond -> TTS -> speaker, with per-stage timing.

``respond`` is any callable text -> reply (or None to stay quiet); the orchestrator / persona
brain plugs in here. Two simple ones are provided for testing the audio path.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.request
from typing import Callable, Iterator, Optional

from roplay.voice.types import STT, TTS, AudioIn, AudioOut, Transcript, Utterance

log = logging.getLogger("roplay.voice")
Respond = Callable[[str], Optional[str]]


def echo(text: str) -> Optional[str]:
    return f"You said: {text}" if text else None


class OpenAICompatBrain:
    """Any local OpenAI-style chat server (llama.cpp server, vLLM, Ollama). Stdlib only.
    On the G2 the llama.cpp server runs on :18080 (:8080 is taken by a robot metrics service)."""

    def __init__(self, url: str = "http://127.0.0.1:18080/v1/chat/completions", model: str = "local",
                 system: str = "You are a fast-food worker robot. Answer in one or two short sentences.",
                 timeout: float = 20.0, max_turns: int = 6, max_tokens: int = 120, temperature: float = 0.6):
        self.url, self.model, self.timeout, self.max_turns = url, model, timeout, max_turns
        system = system + SPOKEN_STYLE
        self.max_tokens, self.temperature = max_tokens, temperature
        self.history = [{"role": "system", "content": system}]

    def stream(self, text: str) -> Iterator[str]:
        """Yield the reply as it is generated (OpenAI-style SSE). History is kept."""
        if not text:
            return
        self.history.append({"role": "user", "content": text})
        msgs = self.history[:1] + self.history[1:][-2 * self.max_turns:]
        body = json.dumps({"model": self.model, "messages": msgs, "max_tokens": self.max_tokens,
                           "temperature": self.temperature, "stream": True,
                           "cache_prompt": True}).encode()
        req = urllib.request.Request(self.url, body, {"Content-Type": "application/json"})
        reply = []
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    delta = json.loads(data)["choices"][0].get("delta", {}).get("content") or ""
                except (ValueError, KeyError, IndexError):
                    continue
                if delta:
                    reply.append(delta)
                    yield delta
        self.history.append({"role": "assistant", "content": "".join(reply).strip()})

    def interrupted(self, heard: str) -> None:
        """The customer cut the reply off: history keeps only what they actually heard."""
        note = (heard + " [interrupted]").strip()
        if self.history and self.history[-1]["role"] == "assistant":
            self.history[-1]["content"] = note
        else:  # the stream was closed before it could record the reply
            self.history.append({"role": "assistant", "content": note})

    def __call__(self, text: str) -> Optional[str]:
        if not text:
            return None
        self.history.append({"role": "user", "content": text})
        msgs = self.history[:1] + self.history[1:][-2 * self.max_turns:]
        body = json.dumps({"model": self.model, "messages": msgs, "max_tokens": self.max_tokens,
                           "temperature": self.temperature, "cache_prompt": True}).encode()
        req = urllib.request.Request(self.url, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            reply = json.load(r)["choices"][0]["message"]["content"].strip()
        self.history.append({"role": "assistant", "content": reply})
        return reply


import re as _re

_UNSPEAKABLE = _re.compile(r"[^\w\s.,!?;:'\"()%$&/+\-–—…。！？；，、]", _re.UNICODE)


def speakable(text: str) -> str:
    """Drop emoji / symbols / markdown the TTS would read out or choke on."""
    text = text.replace("*", "").replace("#", "").replace("`", "")
    return _re.sub(r"\s{2,}", " ", _UNSPEAKABLE.sub("", text)).strip()


MOODS = ("neutral", "happy", "smile", "sorry", "surprised", "confused")
MOOD_STYLE = (" Start every reply with one mood tag in square brackets for your face, one of [happy] [smile] "
              "[neutral] [sorry] [surprised] [confused], then the words you say. Example: "
              "[sorry] We're out of milkshakes today.")
_TAG = _re.compile(r"\[\s*([A-Za-z_]+)\s*\]")
# Qwen3-4B sometimes drops the brackets ("happy Yeah, sure!"): a bare lowercase mood word
# followed by a capitalised word counts too ("Happy to help!" does not)
_BARE = _re.compile(r"^(%s)[:\s]+(?=[A-Z])" % "|".join(MOODS))


def take_mood(text: str):
    """("[happy] Sure thing!") -> ("happy", "Sure thing!"). Unknown or missing tag -> (None, text);
    stray tags anywhere are dropped so the TTS never reads them."""
    t = text.lstrip()
    m = _TAG.match(t)
    if m:
        mood = m.group(1).lower() if m.group(1).lower() in MOODS else None
    else:
        b = _BARE.match(t)
        mood, t = (b.group(1), t[b.end():]) if b else (None, t)
    return mood, _TAG.sub("", t).strip()


SPOKEN_STYLE = (" You are speaking out loud through a speaker: reply in plain spoken English, one or two "
                "short sentences, no emojis, no lists, no markdown.")

_CLAUSE_END = ".!?;:。！？；…"
_SOFT_END = ",，、—"


# words a phrase can break in front of without sounding cut off ("We don't have that | on the menu")
_BREAK_BEFORE = {"and", "but", "so", "or", "because", "if", "when", "on", "with", "for", "in", "at",
                 "that", "which", "who", "from", "about"}
_NO_END = {"a", "an", "the", "your", "my", "our", "some", "to", "of"}


def _first_word_cut(buf: str, min_words: int, max_words: int) -> int:
    """Where to end the first piece when no punctuation came yet: in front of a natural break
    word once ``min_words`` are in, else after ``max_words``. -1 = keep waiting. Only words
    followed by a space count (the last one may still be growing)."""
    import re

    spans = [m.span() for m in re.finditer(r"\S+", buf)]
    done = spans[:-1] if buf and not buf[-1].isspace() else spans
    for k in range(min_words, len(done)):
        if buf[done[k][0]:done[k][1]].lower().strip("\"',") in _BREAK_BEFORE:
            return done[k - 1][1]
    if len(done) > max_words:
        k = max_words - 1
        while k > min_words - 1 and buf[done[k][0]:done[k][1]].lower() in _NO_END:
            k -= 1  # don't end on "a" / "the": "I can get you a | large cola" sounds cut off
        return done[k][1]
    return -1


def clauses(deltas: Iterator[str], first_min: int = 12, soft_min: int = 40, first_words: int = 3,
            first_max_words: int = 6) -> Iterator[str]:
    """Group streamed text into speakable pieces as early as possible. The first piece ends at
    sentence punctuation, at a comma once it has ``first_min`` chars, or -- if the model is
    writing one long sentence -- in front of a break word ("and", "on", "with", ...) after
    ``first_words`` words, else after ``first_max_words`` words: on the G2 a 9-word first
    sentence cost ~200 ms more than "Okay," before the robot made a sound. Later pieces end at
    sentence punctuation, or at a comma past ``soft_min`` chars (TTS runs ahead of playback by
    then, so longer pieces only improve prosody)."""
    buf, first = "", True
    for d in deltas:
        buf += d
        while True:
            cut = -1
            for i, ch in enumerate(buf):
                if ch in _CLAUSE_END and (i + 1 == len(buf) or buf[i + 1] in " \n\"')"):
                    cut = i + 1
                    break
                if ch in _SOFT_END and i + 1 >= (first_min if first else soft_min):
                    cut = i + 1
                    break
            if cut < 0 and first:
                cut = _first_word_cut(buf, first_words, first_max_words)
            if cut < 0:
                break
            piece, buf = buf[:cut].strip(), buf[cut:]
            if piece:
                yield piece
                first = False
    if buf.strip():
        yield buf.strip()


def stage(name: str, t0: float, **kw) -> None:
    """One machine-readable line per stage: grep '[voice]' in the robot log."""
    log.info("[voice] %-7s %6.0f ms %s", name, 1e3 * (time.perf_counter() - t0),
             " ".join(f"{k}={v!r}" for k, v in kw.items()))


def speak(text: str, tts: TTS, out: AudioOut, voice, wait: bool = True) -> None:
    t0 = time.perf_counter()
    first = True
    for chunk in tts.stream(text, voice):
        if first:
            stage("tts1st", t0, seconds=round(chunk.seconds, 2))
            first = False
        out.play(chunk)
    stage("tts", t0, text=text)
    if wait:
        out.wait()


def handle(utt: Utterance, stt: STT, respond: Respond, tts: TTS, out: AudioOut, voice,
           language: Optional[str] = None) -> Optional[str]:
    lag = max(0.0, time.time() - utt.t_end)
    t0 = time.perf_counter()
    tr = stt.transcribe(utt.audio, language)
    stage("stt", t0, backend=tr.backend, audio_s=round(utt.audio.seconds, 2), lag_s=round(lag, 3),
          text=tr.text)
    return answer(utt, tr, respond, tts, out, voice)


Face = Callable[..., None]  # face(kind, **kw): "listening" | "thinking" | "idle" | "mood" (name=...)


class Interrupt:
    """Barge-in generation counter. ``fire()`` bumps ``gen`` and runs the cancel hooks (e.g. the
    speaker dropping its queue); a reply started under an older generation stops itself at its
    next check, so stale speech never plays. ``busy`` says a reply is being generated or played."""

    def __init__(self):
        import threading

        self.gen, self.t, self.busy = 0, 0.0, False
        self._lock = threading.Lock()
        self._hooks: list = []

    def on_fire(self, fn: Callable[[], None]) -> None:
        self._hooks.append(fn)

    def fire(self, why: str = "") -> None:
        with self._lock:
            self.gen += 1
            self.t = time.time()
        log.info("[voice] barge   interrupt (%s), generation %d", why or "-", self.gen)
        for fn in self._hooks:
            try:
                fn()
            except Exception:  # noqa: BLE001
                log.exception("[voice] interrupt hook failed")


def heard_text(spans, heard_s: float) -> str:
    """``spans``: [(piece, audio_seconds)] in play order. Text the listener heard in the first
    ``heard_s`` seconds, cutting the piece in progress at a word in proportion to time."""
    out, t = [], 0.0
    for piece, dur in spans:
        if heard_s >= t + dur:
            out.append(piece)
        elif heard_s > t and dur > 0:
            words = piece.split()
            k = int(len(words) * (heard_s - t) / dur)
            if k:
                out.append(" ".join(words[:k]) + "-")
            break
        else:
            break
        t += dur
    return " ".join(out)


def answer(utt: Utterance, tr: Transcript, respond: Respond, tts: TTS, out: AudioOut, voice,
           face: Optional[Face] = None, interrupt: Optional[Interrupt] = None) -> Optional[str]:
    """Transcript -> reply -> speech. ``turn`` = end of speech to the reply finishing playback.
    A leading mood tag ("[happy] ...", see ``MOOD_STYLE``) goes to ``face``, never to the TTS.
    With ``interrupt``: if the customer barges in, generation and speech stop, and the brain's
    history keeps only what was actually heard (``respond.interrupted``)."""
    t1 = time.perf_counter()
    gen0 = interrupt.gen if interrupt is not None else 0
    stale = (lambda: interrupt.gen != gen0) if interrupt is not None else (lambda: False)
    if interrupt is not None:
        interrupt.busy = True
    if hasattr(out, "mark"):
        out.mark()  # start counting this reply's played audio
    streaming = hasattr(respond, "stream")
    pieces = clauses(respond.stream(tr.text)) if streaming else iter([respond(tr.text)] if tr.text else [])
    first_audio, said, spans = None, [], []
    try:
        for piece in pieces:
            if stale():
                break
            if piece:
                mood, piece = take_mood(piece)
                if mood and face is not None:
                    face("mood", name=mood)
            piece = speakable(piece) if piece else piece
            if not piece:
                continue
            if not said:
                stage("llm1st" if streaming else "respond", t1, piece=piece)
            said.append(piece)
            t2 = time.perf_counter()
            dur = 0.0
            for chunk in tts.stream(piece, voice):
                if stale():
                    break
                if first_audio is None:
                    stage("tts1st", t2, seconds=round(chunk.seconds, 2))
                out.play(chunk)
                dur += chunk.seconds
                if first_audio is None:
                    first_audio = time.time()
                    # first audio leaves for the speaker now; the HAL adds ~75-200 ms on top
                    log.info("[voice] turn    end-of-speech -> first reply audio %.2f s", first_audio - utt.t_end)
            spans.append((piece, dur))
        reply = " ".join(said) or None
        if reply and not stale():
            stage("respond", t1, reply=reply)
            out.wait()
            log.info("[voice] turn    end-of-speech -> reply finished %.2f s", time.time() - utt.t_end)
        if stale():
            if hasattr(pieces, "close"):
                pieces.close()  # closes the LLM stream: the server stops generating
            heard_s = out.heard_s(interrupt.t) if hasattr(out, "heard_s") else 0.0
            heard = heard_text(spans, heard_s)
            log.info("[voice] barge   cut after %.1f s of speech; customer heard %r (of %r)", heard_s, heard,
                     " ".join(said))
            if hasattr(respond, "interrupted"):
                respond.interrupted(heard)
            return heard or None
        if face is not None:
            face("idle")
        return reply
    finally:
        if interrupt is not None:
            interrupt.busy = False


def run(audio_in: AudioIn, stt: STT, respond: Respond, tts: TTS, out: AudioOut, voice,
        language: Optional[str] = None, min_seconds: float = 0.3) -> Iterator[Optional[str]]:
    """Serve turns forever (or until audio_in ends). Yields each reply."""
    for utt in audio_in.utterances():
        if utt.audio.seconds < min_seconds:
            log.info("[voice] skip    short utterance %.2f s", utt.audio.seconds)
            continue
        try:
            yield handle(utt, stt, respond, tts, out, voice, language)
        except Exception:  # keep serving; one bad turn must not kill the loop
            log.exception("[voice] turn failed")
            yield None


def run_streaming(turns: Iterator, respond: Respond, tts: TTS, out: AudioOut, voice,
                  min_seconds: float = 0.3, face: Optional[Face] = None,
                  interrupt: Optional[Interrupt] = None) -> Iterator[Optional[str]]:
    """Like ``run`` but for already-transcribed turns ((Utterance, Transcript) pairs from
    ``roplay.voice.streaming.StreamingListener.turns()``)."""
    for utt, tr in turns:
        if utt.audio.seconds < min_seconds or not tr.text:
            log.info("[voice] skip    %.2f s, text=%r", utt.audio.seconds, tr.text)
            if face is not None:
                face("idle")
            continue
        try:
            yield answer(utt, tr, respond, tts, out, voice, face, interrupt)
        except Exception:
            log.exception("[voice] turn failed")
            if face is not None:
                face("idle")
            yield None
