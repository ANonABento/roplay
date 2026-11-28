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


SPOKEN_STYLE = (" You are speaking out loud through a speaker: reply in plain spoken English, one or two "
                "short sentences, no emojis, no lists, no markdown.")

_CLAUSE_END = ".!?;:。！？；…"
_SOFT_END = ",，、—"


def clauses(deltas: Iterator[str], first_min: int = 12, soft_min: int = 40) -> Iterator[str]:
    """Group streamed text into speakable pieces as early as possible: the first piece may end
    at a comma once it has ``first_min`` chars (fast first audio); later pieces end at
    sentence punctuation, or at a comma past ``soft_min`` chars."""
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


def answer(utt: Utterance, tr: Transcript, respond: Respond, tts: TTS, out: AudioOut, voice) -> Optional[str]:
    """Transcript -> reply -> speech. ``turn`` = end of speech to the reply finishing playback."""
    t1 = time.perf_counter()
    streaming = hasattr(respond, "stream")
    pieces = clauses(respond.stream(tr.text)) if streaming else iter([respond(tr.text)] if tr.text else [])
    first_audio, said = None, []
    for k, piece in enumerate(pieces):
        piece = speakable(piece) if piece else piece
        if not piece:
            continue
        if k == 0:
            stage("llm1st" if streaming else "respond", t1, piece=piece)
        said.append(piece)
        t2 = time.perf_counter()
        for i, chunk in enumerate(tts.stream(piece, voice)):
            if first_audio is None:
                stage("tts1st", t2, seconds=round(chunk.seconds, 2))
            out.play(chunk)
            if first_audio is None:
                first_audio = time.time()
                # first audio leaves for the speaker now; the HAL adds ~75-200 ms on top
                log.info("[voice] turn    end-of-speech -> first reply audio %.2f s", first_audio - utt.t_end)
    reply = " ".join(said) or None
    if reply:
        stage("respond", t1, reply=reply)
        out.wait()
        log.info("[voice] turn    end-of-speech -> reply finished %.2f s", time.time() - utt.t_end)
    return reply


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
                  min_seconds: float = 0.3) -> Iterator[Optional[str]]:
    """Like ``run`` but for already-transcribed turns ((Utterance, Transcript) pairs from
    ``roplay.voice.streaming.StreamingListener.turns()``)."""
    for utt, tr in turns:
        if utt.audio.seconds < min_seconds or not tr.text:
            log.info("[voice] skip    %.2f s, text=%r", utt.audio.seconds, tr.text)
            continue
        try:
            yield answer(utt, tr, respond, tts, out, voice)
        except Exception:
            log.exception("[voice] turn failed")
            yield None
