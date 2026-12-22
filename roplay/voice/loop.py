"""The conversation loop: utterance -> STT -> respond -> TTS -> speaker, with per-stage timing.

``respond`` is any callable text -> reply (or None to stay quiet); the orchestrator / persona
brain plugs in here. Two simple ones are provided for testing the audio path.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
import urllib.request
from typing import Callable, Iterator, List, Optional, Tuple

from roplay.voice.types import STT, TTS, AudioIn, AudioOut, Transcript, Utterance

log = logging.getLogger("roplay.voice")
Respond = Callable[[str], Optional[str]]


def echo(text: str) -> Optional[str]:
    return f"You said: {text}" if text else None


class OpenAICompatBrain:
    """Any local OpenAI-style chat server (llama.cpp server, vLLM, Ollama). Stdlib only.
    On the G2 the llama.cpp server runs on :18080 (:8080 is taken by a robot metrics service)."""

    def __init__(self, url: str = "http://127.0.0.1:18080/v1/chat/completions", model: str = "local",
                 system: str = "You are a helpful robot.",
                 timeout: float = 20.0, max_turns: int = 6, max_tokens: int = 120, temperature: float = 0.6,
                 max_sentences: int = 3, soft_chars: int = 160):
        """``max_sentences`` / ``soft_chars``: stop generating at the end of the 3rd sentence, or of
        the first sentence that ends past 160 characters -- the prompt asks for one or two, this holds
        it (every spoken second costs ~0.36 s of GPU in the TTS, plus the LLM's tokens; 11-30)."""
        self.url, self.model, self.timeout, self.max_turns = url, model, timeout, max_turns
        self.max_sentences, self.soft_chars = max_sentences, soft_chars
        system = system + SPOKEN_STYLE + CUT_STYLE
        self.max_tokens, self.temperature = max_tokens, temperature
        self.history = [{"role": "system", "content": system}]
        self._start = 1  # first history message sent (see _window)

    def greeted(self, text: str) -> None:
        """The greeting was said at session start: the history shows it, so the first reply follows on."""
        self.history += [{"role": "user", "content": "(someone walks up)"}, {"role": "assistant", "content": text}]

    def _window(self) -> list:
        """System prompt + recent history. The start moves in jumps, not one turn at a time: a
        window that slides every turn changes the prompt right after the system prompt, so the
        server's prefix cache (cache_prompt / context reuse) re-reads the whole history on every
        turn once the conversation is longer than the window. Sends ``max_turns`` to
        ``2 * max_turns`` exchanges, always starting on a customer line."""
        return self.history[:1] + self.history[stable_start(self.history, self, 2 * self.max_turns):]

    def stream(self, text: str) -> Iterator[str]:
        """Yield the reply as it is generated (OpenAI-style SSE). History is kept."""
        if not text:
            return
        self._add_user(text)
        msgs = self._window()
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
                    cut = reply_cut("".join(reply), delta, self.max_sentences, self.soft_chars)
                    reply.append(delta[:cut])
                    if delta[:cut]:
                        yield delta[:cut]
                    if cut < len(delta):
                        break  # closing the stream stops the server generating
        self.history.append({"role": "assistant", "content": "".join(reply).strip()})

    def _add_user(self, text: str) -> None:
        # a reply that was cut off before a word was heard leaves two customer messages in a
        # row: they are one thought ("I want a burger" ... "and fries"), so merge them
        if len(self.history) > 1 and self.history[-1]["role"] == "user":
            self.history[-1]["content"] += " " + text
        else:
            self.history.append({"role": "user", "content": text})

    def interrupted(self, heard: str) -> None:
        """The customer cut the reply off: history keeps only what they actually heard, ending
        in a dash (CUT_STYLE tells the model what that means). No bracket marker: Qwen3-4B
        copied "[interrupted]" as its whole reply after a few of them, and went silent."""
        if self.history and self.history[-1]["role"] == "assistant":
            self.history.pop()
        heard = heard.rstrip("-").strip()
        if heard:
            self.history.append({"role": "assistant", "content": heard + " —"})

    def __call__(self, text: str) -> Optional[str]:
        if not text:
            return None
        self._add_user(text)
        msgs = self._window()
        body = json.dumps({"model": self.model, "messages": msgs, "max_tokens": self.max_tokens,
                           "temperature": self.temperature, "cache_prompt": True}).encode()
        req = urllib.request.Request(self.url, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            reply = json.load(r)["choices"][0]["message"]["content"].strip()
        self.history.append({"role": "assistant", "content": reply})
        return reply


def stable_start(msgs: list, holder, limit: int, first: int = 1) -> int:
    """Index of the first message to send, kept on ``holder._start``. It stays put until more than
    ``limit`` messages follow it, then jumps so about ``limit // 2`` remain, landing on a "user"
    message (never on an orphaned tool result or a reply). Between jumps every request shares
    the previous one's whole prefix."""
    start = max(first, getattr(holder, "_start", first))
    if len(msgs) - start > limit:
        start = max(start, len(msgs) - limit // 2)
        while start < len(msgs) and msgs[start].get("role") != "user":
            start += 1
        if start >= len(msgs):  # no customer line in the newest half: fall back to the last one
            start = max((i for i, m in enumerate(msgs) if i >= first and m.get("role") == "user"), default=first)
    holder._start = start
    return start


import re as _re

_TAGS = _re.compile(r"</?[A-Za-z][^<>]{0,40}>")
_UNSPEAKABLE = _re.compile(r"[^\w\s.,!?;:'\"()%$&/+\-–—…。！？；，、]", _re.UNICODE)


_SENT_END = re.compile(r"[.!?…]+(?=[\s\"')\]]|$)")


def _ends(text: str):
    return [m.end() for m in _SENT_END.finditer(text) if not m.group().endswith("…")]


def reply_cut(before: str, delta: str, max_sentences: int, soft_chars: int) -> int:
    """How much of ``delta`` to keep: all of it, or up to the sentence end that finishes the reply
    (a sentence end is only sure once the next character arrives: "$1." may be "$1.99")."""
    text = before + delta
    for end in _ends(text):
        if end < len(before) or end >= len(text):  # end == len(before): confirmed by this delta
            continue
        n = sum(1 for e in _ends(text[:end]))
        if n >= max_sentences or end >= soft_chars:
            return end - len(before)
    return len(delta)


def speakable(text: str) -> str:
    """Drop emoji / symbols / markdown the TTS would read out or choke on."""
    text = _TAGS.sub(" ", text)  # markup the model sometimes writes ("Fine. <br>", Gemma 12-02): never "br"
    text = _re.sub(r"`[^`\s]{0,30}`?", " ", text)  # code spans / stray "`a" fragments: never read out
    text = text.replace("*", "").replace("#", "").replace("`", "")
    return _re.sub(r"\s{2,}", " ", _UNSPEAKABLE.sub("", text)).strip()


MOODS = ("neutral", "happy", "smile", "sorry", "surprised", "confused", "annoyed", "tired", "excited", "flat")
MOOD_STYLE = (" Start every reply with one mood tag in square brackets for your face, one of [happy] [smile] "
              "[neutral] [sorry] [surprised] [confused] [annoyed] [excited], then the words you say. Example: "
              "[sorry] I can't do that right now.")
_TAG = _re.compile(r"\[\s*([A-Za-z_]+)\s*\]")
# Qwen3-4B sometimes drops the brackets ("happy Yeah, sure!"): a bare lowercase mood word
# followed by a capitalised word counts too ("Happy to help!" does not)
_BARE = _re.compile(r"^(%s)[:\s]+(?=[A-Z])" % "|".join(MOODS))


def compose_system(role: str, persona: str = "", name: str = "", style: str = "") -> str:
    """The brain's system prompt from config: the job (a role, ``roplay.role``) + the character
    (a persona's ``character.prompt``) + its reply length (``persona_live.reply_style``). Speaking
    rules (SPOKEN_STYLE, CUT_STYLE) are added by the brain itself; MOOD_STYLE by whoever drives a face."""
    parts = [f"Your name is {name}." if name else "", role.strip(), persona.strip(), style.strip()]
    return " ".join(p for p in parts if p)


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


CUT_STYLE = (" If one of your earlier replies ends with a dash, the customer talked over you and only heard "
             "up to there; never end a reply with a dash yourself.")

SPOKEN_STYLE = (" You are speaking out loud through a speaker: reply in plain spoken English, one or two "
                "short sentences, no emojis, no lists, no markdown.")

_CLAUSE_END = ".!?;:。！？；…"
_SOFT_END = ",，、—"


# words a phrase can break in front of without sounding cut off ("We don't have that | on the menu")
_BREAK_BEFORE = {"and", "but", "so", "or", "because", "if", "when", "on", "with", "for", "in", "at",
                 "that", "which", "who", "from", "about"}
_NO_END = {"a", "an", "the", "your", "my", "our", "some", "to", "of"}
# sounds with no content: never a piece of their own (12-02: "Oh!" alone, then 1.6 s of silence
# while the next clause was written and voiced), and dropped from a reply's start after a filler
_INTERJECTIONS = {"oh", "ah", "ooh", "aw", "hmm", "hm", "mm", "um", "uh", "er", "huh", "well", "wow", "whoa"}


def interjection_only(text: str) -> bool:
    """"Oh!", "Oh, hmm..." -- nothing but interjections (and punctuation)."""
    import re

    w = re.findall(r"[a-z]+(?:-[a-z]+)*", text.lower())
    return bool(w) and all(x in _INTERJECTIONS for x in w)


def drop_interjection(text: str) -> str:
    """The reply without its leading interjections ("Oh! I'm so sorry" -> "I'm so sorry"), for
    after a filler already made a sound; unchanged if nothing would be left."""
    import re

    m = re.match(r"^(?:\s*(?:%s)(?![\w-])[\s!,.…—-]*)+" % "|".join(sorted(_INTERJECTIONS, key=len, reverse=True)),
                 text, re.I)
    rest = text[m.end():] if m else text
    if not m or not rest.strip() or not re.match(r"[\"'A-Za-z0-9]", rest) or re.match(r"no\b", rest, re.I):
        return text  # (not "Oh no, sorry" -> "No, sorry": after "Mm-hm!" that sounds curt)
    return rest[0].upper() + rest[1:]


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
    then, so longer pieces only improve prosody). A first piece that would be only an
    interjection ("Oh!") runs on into the next clause."""
    buf, first = "", True
    for d in deltas:
        buf += d
        while True:
            cut = -1
            for i, ch in enumerate(buf):
                if ch in _CLAUSE_END and (i + 1 == len(buf) or buf[i + 1] in " \n\"')"):
                    cut = i + 1
                elif ch in _SOFT_END and i + 1 >= (first_min if first else soft_min):
                    cut = i + 1
                if cut > 0 and first and interjection_only(buf[:cut]):
                    cut = -1  # "Oh!" goes with the clause after it, in one breath
                if cut > 0:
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


def speak(text: str, tts: TTS, out: AudioOut, voice, wait: bool = True, memory: "Optional[SpeakerMemory]" = None) -> None:
    """Say ``text`` outside a reply (the greeting, the "I'm back" line, "ready"). ``memory``: the
    echo checks' SpeakerMemory -- its words go in, spread over the seconds they play (from the first
    chunk queued to its audio's end, plus ECHO_SLACK_S), so the mics hearing them back is known as
    the robot's own voice (before 12-08 only answer()'s replies were remembered)."""
    t0 = time.perf_counter()
    first = True
    t_play, audio_s = None, 0.0
    for chunk in tts.stream(text, voice):
        if first:
            stage("tts1st", t0, seconds=round(chunk.seconds, 2))
            first = False
            t_play = time.time()
        out.play(chunk)
        audio_s += chunk.seconds
    stage("tts", t0, text=text)
    if memory is not None and t_play is not None:
        try:
            memory.add(timed_words([(text, audio_s)], None, t_play, max(time.time(), t_play + audio_s) + ECHO_SLACK_S))
        except Exception:  # noqa: BLE001 -- the echo memory must never stop the robot talking
            log.exception("[voice] echo memory failed")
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

# s: speech heard during a job that wasn't about it is answered after the job -- only if it ended this recently by
# then. 12-15: "Maybe that's gonna do that." (bystander talk) was answered 3 minutes later, after the fetch ("Hmm,
# I'm not sure what you mean."), and "Reset material." cleared the order; a question asked while the arm works is
# still answered when the job ends soon after it
QUEUED_STALE_S = 10.0
MAX_PAUSE_S = 3.0  # s: a pause waits this long for words at least (11-28; the floor the tests pin)
PAUSE_MARGIN_S = 1.0  # s: on top of the session's p95 lag to a pause's first words (pause_window)
MAX_PAUSE_CAP_S = 8.0  # s: never longer: the person waits on a paused robot
FIRST_WORDS_KEEP = 40  # pauses remembered for that p95
CUTS_KEEP = 200  # cancels remembered for the session record (S8)


class Interrupt:
    """Barge-in control for the reply in progress.

    ``pause()`` (the customer started talking over the robot, or during its thinking) stops the
    speaker without dropping anything. Once their words are transcribed, ``confirm()`` cancels the
    reply -- ``gen`` is bumped, cancel hooks drop the queued speech and the reply stops itself at
    its next check -- or ``resume()`` carries on where it stopped (a backchannel like "uh-huh",
    the robot's own voice leaking back in, or nothing). A pause left undecided confirms itself
    after ``max_pause_s``. ``busy`` says a reply is being generated or played; ``speaking`` is
    the text of the reply so far; ``recent(t0, t1)`` the words of it that played between two
    wall times (to recognise our own echo); ``skip`` holds turn ids that were only a backchannel
    and must not get a reply.

    Two stages, so a false trigger costs a volume dip rather than a gap: ``pause()`` runs the
    "pause" hooks (on the G2: duck the speaker), ``hold()`` -- once a real word is heard -- runs
    the "hold" hooks (stop sending audio)."""

    def __init__(self, max_pause_s: float = MAX_PAUSE_S):
        import threading

        self.gen, self.t, self.busy, self.paused = 0, 0.0, False, False
        # the job in progress (the name of a tool that may move the arm: "fetch"), else None. Set by the
        # session (run.py: BrainVoice.tool_running). While a job runs, speech stops it only for a stop word or
        # words about the job (job_interrupt; 12-08 user decision, audit VO-02), and a pause with no words never
        # cancels it (VO-01)
        self.job: Callable[[], Optional[str]] = lambda: None
        self.cuts: list = []  # every cancel: {t, why, source, text, job} (S8: why did the reply / arm stop)
        self.echo = EchoLevel()  # this session's echo loudness (VO-03): loud()'s thresholds
        self._first_words: list = []  # s from a pause opening to its first transcribed words (VO-01)
        self.speaking = ""
        # what the speaker played lately, across replies (a cancelled reply's tail plays on after
        # the next one starts: 12-08), plus the reply in progress (``live``, set by answer())
        self.memory = SpeakerMemory()
        self.live: Optional[Callable[[float, float], str]] = None
        self.recent: Callable[[float, float], str] = self._recent
        self.held = False
        self.hold_why = ""  # the words that held the reply (for the "hold" hooks: the arm's reflex)
        self.quiet = False  # the current pause only listens (nothing audible changed yet)
        self.skip: dict = {}  # turn id -> why it gets no reply ("echo", "backchannel", ...)
        # turn id -> the job it was heard during (BargeJudge: not about the job, answered after it); run_streaming
        # drops one that is older than QUEUED_STALE_S by the time its answer could start
        self.queued: dict = {}
        self.done_t: Optional[float] = None  # when the last reply finished playing (not cut)
        self.max_pause_s = max_pause_s
        self._lock = threading.RLock()
        self._timer = None
        self._hooks = {"pause": [], "hold": [], "resume": [], "cancel": []}

    def _recent(self, t0: float, t1: float) -> str:
        """Words the speaker played between wall times t0 and t1: earlier replies (the memory) and
        the one in progress, in play order."""
        live = self.live(t0, t1) if self.live is not None else ""
        return " ".join(x for x in (self.memory.between(t0, t1), live) if x)

    def on(self, what: str, fn: Callable[[], None]) -> None:
        self._hooks[what].append(fn)

    def on_fire(self, fn: Callable[[], None]) -> None:  # cancel hook (older name)
        self.on("cancel", fn)

    def _run(self, what: str) -> None:
        for fn in self._hooks[what]:
            try:
                fn()
            except Exception:  # noqa: BLE001
                log.exception("[voice] %s hook failed", what)

    def pause(self, why: str = "", quiet: bool = False) -> bool:
        """``quiet``: only listen -- no "pause" hooks (the audio plays on unchanged), and if no
        real word arrives within ``max_pause_s`` the reply simply carries on."""
        import threading

        with self._lock:
            upgrade = self.paused and self.quiet and not quiet  # listening, and now it is speech
            if not upgrade and (not self.busy or self.paused):
                return False
            if upgrade and self._timer is not None:
                self._timer.cancel()
            if not upgrade:
                self.paused, self.t = True, time.time()
            self.quiet = quiet
            self._timer = threading.Timer(self.pause_window(), lambda: self._timeout(quiet))
            self._timer.daemon = True
            self._timer.start()
            run = not quiet and not self.held  # a held reply is already silent
        log.info("[voice] barge   %s (%s)%s", "listen" if quiet else "pause", why or "-",
                 ", was listening" if upgrade else "")
        if run:
            self._run("pause")
        return True

    def note_first_words(self, lag_s: float) -> None:
        """A pause got its first transcribed words ``lag_s`` after it opened (board VAD + STT lag)."""
        if 0.0 <= lag_s < 30.0:
            self._first_words = (self._first_words + [float(lag_s)])[-FIRST_WORDS_KEEP:]

    def pause_window(self) -> float:
        """How long a pause waits for words: ``max_pause_s`` (the tested floor), or longer when this
        session's STT is slower -- the p95 lag to a pause's first words + PAUSE_MARGIN_S, capped
        (audit VO-01: a fixed 3 s on a GPU shared with the eyes timed out before the words came)."""
        lags = sorted(self._first_words)
        if len(lags) < 3:
            return self.max_pause_s
        p95 = lags[min(len(lags) - 1, int(math.ceil(0.95 * len(lags))) - 1)]
        return min(max(self.max_pause_s, p95 + PAUSE_MARGIN_S), MAX_PAUSE_CAP_S)

    def _timeout(self, quiet: bool) -> None:
        if quiet and not self.held:
            self.resume("no words heard")
            return
        job = self.job() if not self.held else None
        if job:
            # 12-08 user decision (audit VO-01): a pause with no judged words (a cough, a chair, a laugh)
            # stops nothing: the speech carries on and so does the job. Only words stop a job.
            self.resume(f"no words heard in {self.pause_window():.1f} s: {job} carries on")
            return
        self.confirm("pause timed out", source="timeout")

    def confirm(self, why: str = "", source: str = "speech", text: str = "") -> None:
        """Cancel the reply (and with it the brain's turn: the arm holds). ``source``: who/what cut it --
        "stop word", "speech", "timeout", "console" ... (S8: every cut is logged and kept in ``cuts``)."""
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
            if not self.paused:
                self.t = time.time()
            self.paused = self.held = False
            self.gen += 1
            job = None
            try:
                job = self.job()
            except Exception:  # noqa: BLE001 -- a record, never a reason not to cut
                pass
            self.cuts = (self.cuts + [{"t": time.time(), "why": why, "source": source, "text": text,
                                       "job": job}])[-CUTS_KEEP:]
        log.info("[voice] barge   cancel reply (%s; source %s%s), generation %d", why or "-", source,
                 f"; during {job}" if job else "", self.gen)
        if job and source == "timeout":
            log.warning("[voice] barge   WORDLESS cancel during %s (S8)", job)
        self._run("cancel")

    @property
    def last_cut(self) -> Optional[dict]:
        return self.cuts[-1] if self.cuts else None

    def fire(self, why: str = "") -> None:  # cancel straight away
        self.confirm(why)

    def hold(self, why: str = "") -> None:
        """A real word over the robot: stop the speaker until confirm() / resume(). ``why`` (the words) is
        ``hold_why`` while the "hold" hooks run (the arm's reflex logs it: S8)."""
        with self._lock:
            if not self.paused or self.held:
                return
            self.held = True
            self.hold_why = why or "the person started talking"
        log.info("[voice] barge   hold after %.2f s", time.time() - self.t)
        self._run("hold")

    def reply_over(self) -> None:
        """The reply finished playing. A pause still open (the customer started near its end and
        is still talking) is over too: their turn is a new turn now, not a barge-in to judge."""
        with self._lock:
            self.done_t = time.time()
            if not self.paused:
                return
            if self._timer is not None:
                self._timer.cancel()
            self.paused = self.held = self.quiet = False
        log.info("[voice] barge   the reply ended first: the customer's turn is a new turn")
        # whatever the pause / hold did is undone (the speaker un-paused, a pending clause cut dropped): nothing
        # else would, and the next reply would queue behind a speaker that stays paused. (The "resume" hooks are
        # the speaker's and the face's: an arm hold is the reflex's, not lifted here.)
        self._run("resume")

    def resume(self, why: str = "") -> None:
        with self._lock:
            if not self.paused:
                return
            if self._timer is not None:
                self._timer.cancel()
            self.paused = self.held = False
        log.info("[voice] barge   resume (%s) after %.2f s", why or "-", time.time() - self.t)
        self._run("resume")


SPEAKER_MEMORY_S = 5.0  # how long played words are remembered for the echo checks
ECHO_SLACK_S = 0.5  # speaker->mic->board latency and clock offset around a turn's own seconds


class SpeakerMemory:
    """Every word the speaker played in the last ``keep_s`` seconds, with the wall times it was in
    the room, whichever reply it belonged to. Before 12-08 the echo check only knew the reply in
    progress: a cancelled reply's tail (up to LEAD_S queued in the HAL, plus its latency) and the
    reply before were forgotten the moment the next reply started, and the robot answered its own
    "I can only put" as a customer turn."""

    def __init__(self, keep_s: float = SPEAKER_MEMORY_S):
        import threading

        self.keep_s = keep_s
        self.words: list = []  # (t_start, t_end, word), in play order
        self._lock = threading.Lock()

    def add(self, timed) -> None:
        timed = [w for w in timed if w[2]]
        if not timed:
            return
        with self._lock:
            words = sorted(self.words + timed, key=lambda w: w[0])
            newest = max(w[1] for w in words)  # pruned against the newest word, not a clock
            self.words = [w for w in words if w[1] >= newest - self.keep_s]

    def between(self, t0: float, t1: float) -> str:
        with self._lock:
            return " ".join(w for a, b, w in self.words if b > t0 and a < t1)


def timed_words(spans, heard_s: Optional[Callable[[float], float]], t_lo: float, t_hi: float,
                keep_s: Optional[float] = None) -> list:
    """``spans`` [(piece, audio_seconds)] in play order -> [(t_start, t_end, word)] for the words that
    started playing, spread over their piece like ``heard_text``. ``heard_s`` (wall time -> seconds
    of this reply that had reached the room) is inverted by bisection between ``t_lo`` (the reply's
    start) and ``t_hi`` (past its last queued audio). Without it every word spans [t_lo, t_hi].
    ``keep_s``: only the words that ended within this many seconds of the reply's last audio."""
    out, c = [], 0.0
    total = heard_s(t_hi) if heard_s is not None else None
    floor = [t_lo]  # word times only grow: each search starts where the last one ended

    def wall(s: float) -> float:
        lo, hi = floor[0], t_hi
        for _ in range(22):  # ~10 us on a 30 s span; it runs once per word at the end of a reply
            mid = 0.5 * (lo + hi)
            if heard_s(mid) >= s:
                hi = mid
            else:
                lo = mid
        floor[0] = lo
        return hi

    for piece, dur in spans:
        words = piece.split()
        for k, w in enumerate(words):
            if heard_s is None:
                out.append((t_lo, t_hi, w))
                continue
            s0, s1 = c + dur * k / len(words), c + dur * (k + 1) / len(words)
            if s0 >= total - 1e-6:
                return out  # never reached the speaker
            if keep_s is not None and s1 < total - keep_s:
                continue  # long gone by the reply's end: the memory would drop it anyway
            out.append((wall(s0 + 1e-4), wall(min(s1, total)), w))
        c += dur
    return out


BACKCHANNEL = {"uh", "huh", "uhhuh", "mm", "mhm", "mmhmm", "hmm", "mmm", "yeah", "yep", "yes", "ok", "okay",
               "right", "sure", "cool", "nice", "great", "got", "it", "alright", "ah", "oh", "i", "see", "aha"}


def _words(text: str):
    return _re.sub(r"[^a-z' ]", " ", text.lower().replace("-", "")).split()


def is_backchannel(text: str) -> bool:
    """Listener noises that don't take the turn: "uh-huh", "yeah", "okay", "got it", "I see"."""
    w = _words(text)
    return 0 < len(w) <= 3 and all(x in BACKCHANNEL for x in w)


STOP_CORE = {"stop", "wait", "hold", "hang", "shh", "shush", "quiet", "pause", "enough"}
STOP_FILL = STOP_CORE | {"on", "no", "please", "ok", "okay", "just", "one", "a", "sec", "second", "be",
                         "uh", "um", "hey", "sorry", "actually"}


def is_stop(text: str) -> bool:
    """Only "stop" / "wait" / "hold on" / "no, stop" ...: the customer wants the robot to stop
    talking, not an answer (asked, Qwen3-4B replied "Okay, no stop -- I'm all ears!")."""
    w = _words(text)
    return 0 < len(w) <= 5 and all(x in STOP_FILL for x in w) and any(x in STOP_CORE for x in w)


_FILLERS = {"uh", "um", "oh", "ah", "er", "hmm", "mm", "huh"}
_SHORT_ANSWERS = {"no", "nope", "nah"}


def worth_cutting(text: str, hot=()) -> bool:
    """Words heard over the robot that are worth stopping its reply for: a stop phrase, 2+ real words,
    a word-list word ("Coke."), or "No.". One other word ("Clear.", "Okay.", "for here."-style noise)
    is not: live 11-30 such single words, mostly misheard echo, cancelled replies."""
    if is_stop(text):
        return True
    w = [x for x in _words(text) if x not in _FILLERS]
    hot = {h.lower() for h in hot}
    return len(w) >= 2 or any(x in hot or x in _SHORT_ANSWERS for x in w)


# -- speech while a job runs (the arm fetching): what stops it (12-08 user decision, audit VO-02) --------------
# Only a stop word, a "no", a correction, or a sentence naming an item / the bin stops a running job. Anything
# else (bystanders chatting next to the robot: "did you see that", "can you believe it") is heard and answered
# after the job -- never a cancel. The stop words stay the spoken stop channel (STOP_CORE, any position: "wait,
# wait"); the physical E-stop and the console STOP are the real stops.
NO_WORDS = {"no", "nope", "nah", "don't", "dont"}  # a turn that starts with one of these is about the job
CORRECTIONS = ("not that", "not this", "not the", "the other", "other one", "wrong", "instead", "never mind",
               "nevermind", "cancel", "leave it", "put it back", "put it down", "drop it", "let go", "freeze",
               "careful", "watch out", "that one", "this one")
JOB_PLACES = {"bin", "trash", "rubbish", "garbage", "basket"}  # where the job puts things (and their names)
# item words that are also verbs: "can" is the item in "the can", "soda can", "a can"; the verb in "Can you...",
# "I can't", "you can". 12-08: "Can you..." counted as naming the can (an extra Gemma call; with the arm moving
# it would have stopped it)
MODAL_ITEMS = {"can"}
_SUBJECTS = {"i", "you", "we", "they", "he", "she", "it", "someone", "somebody", "anyone", "anybody", "u", "ya",
             "who", "what", "how", "where", "which", "this", "that", "there", "one", "robot", "everyone"}
_BEFORE_VERB = {"i", "you", "we", "they", "he", "she", "it", "who", "u", "still", "also", "just", "never", "really"}
_DETERMINERS = {"the", "a", "an", "that", "this", "my", "your", "his", "her", "our", "their", "one", "each",
                "every", "some", "any", "another", "other"}


def is_modal(words, k: int) -> bool:
    """Is ``words[k]`` (a MODAL_ITEMS word) the verb here? "Can you", "can I", "I can", "you can get": the verb;
    "the can", "soda can", "a can", "the can?": the item."""
    w = words[k]
    if w not in MODAL_ITEMS:
        return False
    prev = words[k - 1] if k > 0 else None
    nxt = words[k + 1] if k + 1 < len(words) else None
    if prev in _DETERMINERS:
        return False
    if nxt in _SUBJECTS or prev in _BEFORE_VERB:
        return True
    if nxt is not None and nxt in ("not", "be", "do", "have", "get", "go", "put", "help", "see", "take", "grab",
                                   "pick", "throw", "move", "give", "try", "make", "hear", "find", "reach", "stop"):
        return True
    return prev is None and nxt is not None  # sentence-initial "Can ..." with more words is a question


def names_item(text: str, items, open_end: bool = False) -> Optional[str]:
    """The item (or place) of ``items`` these words name -- multi-word ones too ("soda can", "white cube"),
    plurals ("cans") -- or None. A modal "can" never names the can. ``open_end``: the words are a partial
    transcript, so a last "can" is undecided ("Can..." may go on "...you believe it"): not a name yet."""
    w = _words(text)
    if not w:
        return None
    for it in sorted({" ".join(_words(str(x))) for x in items if str(x).strip()}, key=lambda x: -len(x.split())):
        iw = it.split()
        if not iw:
            continue
        n = len(iw)
        for k in range(len(w) - n + 1):
            seg = w[k:k + n]
            last = seg[-1]
            if seg[:-1] != iw[:-1] or last not in (iw[-1], iw[-1] + "s", iw[-1] + "es"):
                continue
            if n == 1 and (is_modal(w, k) or (open_end and k == len(w) - 1 and last in MODAL_ITEMS)):
                continue
            return it
    return None


# -- a misheard stop word while a job runs (robot 12-12, 2 m: "Stop." came back as "Soft." and "Soph.") ----------------
# A turn this short (words, fillers left out) whose word sounds like a stop word counts as one, only while a job runs
# (job_interrupt). Tradeoff: a false stop holds the gesture / task (the person can ask again; nothing is unsafe, no
# latency: a rule, no model); a missed stop keeps the robot moving after "stop". So the match leans to stopping, kept
# tight by three anchors near-field ASR keeps intact even when it drops the rest (the 12-12 mishears kept all three):
# the first consonant (sound class), the vowel, and the first consonant after it. One consonant more or less in the
# onset and in the coda each is allowed ("stop" -> "soft": the onset's t dropped, a t added after the f).
# Checked against the repo's short turns (data/social/utterances.yaml, the tests' 1-2 word lines): no false stop;
# "Stuff?", "Soup.", "Sure." differ in the vowel, "So." has no coda, "Top." no s. A two-word turn: either word.
NEAR_STOP_MAX_WORDS = 2  # the brief of 12-12: a SHORT turn; a 3+ word sentence is judged by its words, as before
# The stop words that stop alone (STOP_CORE less "hang": a stop only in "hang on", and "hand" sounds like it).
NEAR_STOP_WORDS = STOP_CORE - {"hang"}
NEAR_STOP_CLUSTER_SLACK = 1  # consonants more or fewer allowed in the onset, and in the coda (above)

# sound classes (rough, English spelling): voiced / unvoiced pairs share one (an STT confuses them at a distance)
_CONS_CLASS = {"p": "P", "b": "P", "f": "P", "v": "P", "t": "T", "d": "T", "s": "S", "z": "S", "k": "K", "g": "K",
               "q": "K", "c": "K", "x": "K", "m": "N", "n": "N", "l": "L", "r": "R", "w": "W", "y": "Y", "h": "H",
               "j": "J"}
_DIGRAPHS = (("tch", "J"), ("ph", "P"), ("sh", "X"), ("ch", "J"), ("th", "D"), ("ck", "K"), ("gh", ""), ("wh", "W"),
             ("ng", "N"), ("qu", "KW"))
_LONG_VOWELS = (("igh", "IE"), ("ai", "AI"), ("ay", "AI"), ("ei", "AI"), ("ey", "AI"), ("ee", "EE"), ("ea", "EE"),
                ("oa", "OA"), ("oe", "OA"), ("ow", "OA"), ("oo", "UU"), ("ou", "UU"), ("ew", "UU"),
                ("ui", "UU"), ("au", "AU"), ("aw", "AU"), ("oi", "OI"), ("oy", "OI"))
_SHORT_VOWEL = {"a": "A", "e": "E", "i": "I", "o": "O", "u": "U", "y": "I"}
_MAGIC_E = {"A": "AI", "E": "EE", "I": "IE", "O": "OA", "U": "UU"}  # "wade", "hole", "pose": the vowel is long


def _syllable(word: str) -> Optional[Tuple[Tuple[str, ...], str, Tuple[str, ...]]]:
    """(onset consonant classes, vowel class, coda consonant classes) of a one-syllable word, else None. Inflections
    come off first ("stopped", "stops" -> "stop")."""
    w = _re.sub(r"[^a-z]", "", word.lower())
    for suf in ("ing", "ed", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[:-len(suf)]
            if len(w) >= 2 and w[-1] == w[-2]:
                w = w[:-1]  # "stopp" -> "stop"
            break
    magic = False  # a silent final e ("pause", "hole"); after one vowel letter it makes that vowel long ("hole")
    if len(w) >= 3 and w.endswith("e") and w[-2] not in "aeiouy" and any(c in "aeiouy" for c in w[:-2]):
        magic = w[-3] in "aeiou" and (len(w) < 4 or w[-4] not in "aeiou")
        w = w[:-1]
    toks: List[Tuple[str, bool]] = []  # (class, is_vowel)
    i = 0
    while i < len(w):
        for g, c in _LONG_VOWELS:
            if w.startswith(g, i) and not (g[-1] in "wy" and i + len(g) < len(w) and w[i + len(g)] in "aeiou"):
                toks.append((c, True))
                i += len(g)
                break
        else:
            for g, c in _DIGRAPHS:
                if w.startswith(g, i):
                    toks += [(ch, False) for ch in c]
                    i += len(g)
                    break
            else:
                ch = w[i]
                is_v = ch in "aeiou" or (ch == "y" and i > 0)
                toks.append(((_SHORT_VOWEL if is_v else _CONS_CLASS).get(ch, ch.upper()), is_v))
                i += 1
    vowels = [k for k, (_, v) in enumerate(toks) if v]
    if len(vowels) != 1:
        return None
    k = vowels[0]
    dedup = lambda cs: tuple(c for n, c in enumerate(cs) if n == 0 or c != cs[n - 1])  # noqa: E731
    vowel = toks[k][0]
    if magic:
        vowel = _MAGIC_E.get(vowel, vowel)
    return dedup([c for c, _ in toks[:k]]), vowel, dedup([c for c, _ in toks[k + 1:]])


def _sounds_like(word: str, target: str) -> bool:
    a, b = _syllable(word), _syllable(target)
    if a is None or b is None:
        return False
    (on_a, v_a, co_a), (on_b, v_b, co_b) = a, b
    if v_a != v_b or on_a[:1] != on_b[:1] or co_a[:1] != co_b[:1]:
        return False
    return abs(len(on_a) - len(on_b)) <= NEAR_STOP_CLUSTER_SLACK and abs(len(co_a) - len(co_b)) <= \
        NEAR_STOP_CLUSTER_SLACK


def sounds_like_stop(text: str) -> Optional[str]:
    """The stop word a short turn sounds like ("Soft." -> "stop"), else None. For a running job only (job_interrupt);
    in plain conversation a short word is never a stop."""
    w = [x for x in _words(text) if x not in _FILLERS]
    if not 0 < len(w) <= NEAR_STOP_MAX_WORDS:
        return None
    return next((t for x in w for t in sorted(NEAR_STOP_WORDS) if _sounds_like(x, t)), None)


def job_interrupt(text: str, items=(), final: bool = True) -> Optional[str]:
    """Why these words, heard while a job runs, stop it ("stop word", "no", "correction", "names the can");
    None: they don't (heard, and answered after the job). ``final`` False: a partial transcript. A short turn that
    sounds like a stop word ("Soft.", sounds_like_stop) is a stop word here."""
    w = _words(text)
    if not w:
        return None
    if is_stop(text) or any(x in STOP_CORE for x in w) or (final and sounds_like_stop(text)):
        return "stop word"
    if w[0] in NO_WORDS:
        return "no"
    joined = " " + " ".join(w) + " "
    if any(f" {c} " in joined for c in CORRECTIONS):
        return "correction"
    it = names_item(text, set(items) | JOB_PLACES, open_end=not final)
    return f"names the {it}" if it else None


def sounds_like_echo(text: str, spoken: str, threshold: float = 0.7) -> bool:
    """Is ``text`` (what the mics transcribed) a stretch of what the robot itself was saying?
    On the G2 leaked echo came back as "See you there." for "Hey there!" and "Not sure I
    understand." for "I'm not sure I understand." -- fuzzy-match it against every window of
    the robot's words of about the same length."""
    import difflib

    a, b = _words(text), _words(spoken)
    if len(a) < 3 or not b:  # 1-2 words fuzzy-match anything ("Coke." ~ "code", "Wait." ~ "with");
        return False         # the echo leaks seen were 3+ words, short ones transcribe as nothing
    s = " ".join(a)
    best = 0.0
    for n in range(max(1, len(a) - 1), len(a) + 2):
        for i in range(0, max(1, len(b) - n + 1)):
            best = max(best, difflib.SequenceMatcher(None, s, " ".join(b[i:i + n])).ratio())
    return best >= threshold


LOUD_RATIO = 2.3  # x the turn's own floor (11-30: echo-only clips 1.5-1.8x after the board's canceller)
LOUD_PEAK = 7e-3  # rms (11-30: echo-only clips peaked 3.4-4.1e-3)


def levels(samples, rate: int = 16000):
    """(loudest 50 ms rms, that / the turn's quietest 10 %) -- or None for a clip under 100 ms."""
    import numpy as np

    x = np.asarray(samples, dtype=np.float32)
    n = max(1, rate // 20)
    if len(x) < 2 * n:
        return None
    e = np.sqrt(np.mean(x[: len(x) // n * n].reshape(-1, n) ** 2, axis=1))
    top = float(e.max())
    return top, top / max(float(np.percentile(e, 10)), 1e-5)


class EchoLevel:
    """How loud the robot's own voice comes back at the mics in this session (audit VO-03). loud()'s 11-30
    thresholds were measured at one speaker volume and mic gain; 12-08 at volume 30 the echo peaked 7.2e-3 /
    11.3e-3 (2.9x / 4.8x its floor) -- "loud" by them. Every turn judged echo by its words (a run of the
    robot's words in their own seconds) is a measurement: the thresholds become ``k`` x this session's p95
    echo level, never below the 11-30 floors and never above the caps (a real customer close to the robot
    must still count as loud: the caps are logged when they bind)."""

    K = 1.25  # margin over the loudest echo seen (p95)
    PEAK_CAP = 0.03  # rms: a person at arm's length speaks well above this
    RATIO_CAP = 8.0
    KEEP = 50

    def __init__(self):
        import threading

        self.peaks: list = []
        self.ratios: list = []
        self._lock = threading.Lock()

    def add(self, samples, rate: int = 16000) -> None:
        lv = levels(samples, rate)
        if lv is None:
            return
        with self._lock:
            self.peaks = (self.peaks + [lv[0]])[-self.KEEP:]
            self.ratios = (self.ratios + [lv[1]])[-self.KEEP:]
        r, p = self.thresholds()
        log.info("[voice] echo    level %.1e rms at %.1fx its floor (%d echo turns): loud now means >= %.1e or "
                 ">= %.1fx", lv[0], lv[1], len(self.peaks), p, r)

    @staticmethod
    def _p95(xs: list) -> float:
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(math.ceil(0.95 * len(xs))) - 1)]

    def thresholds(self):
        """(ratio, peak) for loud()."""
        with self._lock:
            if not self.peaks:
                return LOUD_RATIO, LOUD_PEAK
            peak = max(LOUD_PEAK, self.K * self._p95(self.peaks))
            ratio = max(LOUD_RATIO, self.K * self._p95(self.ratios))
        if peak > self.PEAK_CAP or ratio > self.RATIO_CAP:
            log.warning("[voice] echo    the robot's echo is very loud (%.1e rms, %.1fx): loud() capped at %.1e / "
                        "%.1fx -- turn the speaker down", peak / self.K, ratio / self.K, self.PEAK_CAP, self.RATIO_CAP)
        return min(ratio, self.RATIO_CAP), min(peak, self.PEAK_CAP)


def loud(samples, rate: int = 16000, ratio: float = LOUD_RATIO, peak: float = LOUD_PEAK) -> bool:
    """Is this turn clearly the customer by level alone? Its loudest 50 ms either rises ``ratio``x
    above the turn's own quietest 10%, or reaches ``peak`` rms outright (a turn talked through
    with no gap has no floor of its own). On the G2 after the canceller, 592 saved turns (11-30):
    the echo-only clips peak 3.4-4.1e-3 at 1.5-1.8x. One-way only: plenty of real, distant
    customers are as quiet as that, so "not loud" proves nothing. (Live, a customer repeating
    a menu item the robot had just offered was dropped as echo and the robot went quiet.)"""
    lv = levels(samples, rate)
    if lv is None:
        return False
    return lv[0] >= peak or lv[1] >= ratio


def recited(text: str, spoken: str, fuzzy: bool = True) -> bool:
    """Is ``text`` just the robot's own words read back? Whisper, prompted with what the robot was
    saying and given a turn with no speech in it, fills it from the prompt: live 11-30 a barge-in
    on residual echo (the clip at the noise floor, Nemotron heard nothing) came back as
    "One order." during "One order of fifty tacos...", and the reply was cancelled and restarted.
    True for a run of the robot's words in order (any length), or (``fuzzy``) a 3+ word fuzzy echo."""
    a, b = _words(text), _words(spoken)
    if not a or not b:
        return False
    n = len(a)
    if any(b[i:i + n] == a for i in range(len(b) - n + 1)):
        return True
    return fuzzy and sounds_like_echo(text, spoken)


def own_words(text: str, spoken: str, share: float = 0.8) -> bool:
    """Is ``text`` (mostly) a run of the robot's own words? 2+ words (fillers aside), and the longest
    stretch of them the robot said in that order covers at least ``share`` of them (all of them up
    to 4 words). One word never counts: "Coke." / "No." over the robot are the customer. Only
    meaningful against the words played in the turn's own seconds (``Interrupt.recent``): a
    customer repeating the robot's offer *after* it ("The bottle, please.") must get through."""
    import math

    a = [x for x in _words(text) if x not in _FILLERS]
    b = _words(spoken)
    if len(a) < 2 or not b:
        return False
    best, prev = 0, [0] * (len(b) + 1)
    for x in a:  # longest common run
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b):
            if x == y:
                cur[j + 1] = prev[j] + 1
                best = max(best, cur[j + 1])
        prev = cur
    return best >= 2 and best >= math.ceil(share * len(a) - 1e-9)


_SENT_SPLIT = _re.compile(r"(?<=[.!?…])\s+")


def dedupe_sentences(piece: str, said: list) -> str:
    """``piece`` without the sentences (2+ words) already said word for word in this reply: after a
    tool call the LLM sometimes repeats one ("I can only put things from the table into the bin!
    I'm so sorry! I can only put things from the table into the bin.", 12-08)."""
    seen = {" ".join(_words(x)) for p in said for x in _SENT_SPLIT.split(p) if len(_words(x)) >= 2}
    keep = []
    for sent in _SENT_SPLIT.split(piece):
        key = " ".join(_words(sent))
        if len(_words(sent)) >= 2 and key in seen:
            log.info("[voice] skip    %r: said already in this reply", sent)
            continue
        seen.add(key)
        keep.append(sent)
    return " ".join(keep).strip()


def repeat_scope(said: list, part_from: int) -> list:
    """What a new sentence counts as a repeat of (``dedupe_sentences``): the words of this part of the reply
    (``said[part_from:]``: since a tool last started or ended), plus the last sentence said before it -- the line
    right before a tool and the tool's own first line being the same ("Let me take a look." twice) is still one. A
    part before that is no repeat: a job's turn runs minutes, and its retry's "Practising it first." is news (12-15:
    every progress line of a second try was dropped as "said already in this reply")."""
    if part_from <= 0:
        return said
    before = [s for s in _SENT_SPLIT.split(said[part_from - 1]) if s.strip()]
    return before[-1:] + said[part_from:]


FILLERS = ("Mm-hm.", "One sec.", "Hmm, let me see.")  # non-committal; all in the TTS phrase cache


def filler_picker(lines, ready: Callable[[str], bool] = lambda _t: True, min_gap_s: float = 15.0,
                  clock: Callable[[], float] = time.monotonic) -> Callable[[], Optional[str]]:
    """Rotates through ``lines``, never one of the last two played, only lines ``ready`` says can
    play at once (cached audio: a filler that has to be generated would be as late as the reply),
    and none within ``min_gap_s`` of the last one: a filler on every turn is a tic, and a tic is
    what makes the robot sound canned (12-02: 9 turns of 9, "Mm-hm!" / "One sec!" in turn)."""
    state = {"recent": [], "i": 0, "at": None}

    def pick() -> Optional[str]:
        if state["at"] is not None and clock() - state["at"] < min_gap_s:
            return None
        ok = [x for x in lines if ready(x)]
        if not ok:
            return None
        cand = [x for x in ok if x not in state["recent"]] or [x for x in ok if x not in state["recent"][-1:]] or ok
        state["i"] += 1
        line = cand[state["i"] % len(cand)]
        state["recent"] = (state["recent"] + [line])[-2:]
        state["at"] = clock()
        return line
    return pick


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


def lag_breakdown(utt: Utterance, tr: Transcript, llm_s: float, tts_s: float, after_end_s: float) -> str:
    """One line per turn: where the felt lag went, from the customer's last word to the robot's first
    sound. ``silence`` is waited on the board before the turn is called over (Smart Turn after 250 ms,
    hard cap 1.2 s); the rest runs on the Thor (``other`` = link, queueing, the HAL not included)."""
    stt = 1e3 * (tr.latency_s or 0.0)
    rest = 1e3 * after_end_s - stt - 1e3 * llm_s - 1e3 * tts_s
    felt = utt.silence_ms + 1e3 * after_end_s
    return (f"felt {felt:4.0f} ms = silence {utt.silence_ms:4.0f} ({utt.end_reason or '?'}) + stt {stt:3.0f} "
            f"+ llm {1e3 * llm_s:3.0f} + tts {1e3 * tts_s:3.0f} + other {max(0.0, rest):3.0f}  [{tr.backend}]")


def answer(utt: Utterance, tr: Transcript, respond: Respond, tts: TTS, out: AudioOut, voice,
           face: Optional[Face] = None, interrupt: Optional[Interrupt] = None,
           filler: Optional[Callable[[], Optional[str]]] = None, filler_after_s: float = 1.5,
           filler_wait_s: float = 0.9, system=None) -> Optional[str]:
    """Transcript -> reply -> speech. ``turn`` = end of speech to the reply finishing playback.
    A leading mood tag ("[happy] ...", see ``MOOD_STYLE``) goes to ``face``, never to the TTS.
    With ``interrupt``: if the customer barges in, generation and speech stop, and the brain's
    history keeps only what was actually heard (``respond.interrupted``).
    ``filler()``: a short non-committal line ("Mm-hm.", "One sec."; never "Sure!" -- the brain may
    say no) played when the brain has written no words yet ``filler_after_s`` after the end of
    speech and ``filler_wait_s`` after this call (a slow decision, a turn that starts with a tool;
    a slow transcript alone does not count: the brain gets its own time). Until then the face
    shows "thinking", which covers a second or two without a word. After a filler, the reply's
    leading "Oh!" / "Hmm," is dropped (no "Mm-hm!... Oh!..."). None = no filler.
    ``system``: a PAUSE / STOP (``roplay.voice.system_state``) cuts the reply like a barge-in, also
    one that came between the turn being taken and this call."""
    import threading

    t1 = time.perf_counter()
    gen0 = interrupt.gen if interrupt is not None else 0
    stale = (lambda: interrupt.gen != gen0) if interrupt is not None else (lambda: False)
    if system is not None:
        cut = stale
        stale = lambda: cut() or system.mode != "run"  # noqa: E731

    def cut_why() -> str:
        """Who/what cut this reply (S8), for the brain's cancel: the console, or the barge-in's last cut."""
        if system is not None and system.mode != "run":
            return f"console: the system is {system.mode}"
        c = interrupt.last_cut if interrupt is not None else None
        return f"{c['source']}: {c['why']}" if c else "the reply was cut"
    stale.why = cut_why  # BrainVoice.stream reads it when it closes early
    first_lock, claimed = threading.Lock(), [False]  # claimed: the reply's words exist, or a filler played
    played = [None]  # the filler that played
    if interrupt is not None:
        interrupt.busy = True
    if hasattr(out, "mark"):
        out.mark()  # start counting this reply's played audio
    streaming = hasattr(respond, "stream")
    if streaming and getattr(respond, "stream_stops", False):
        # a respond that may wait a long time between pieces (the tool brain running a tool) is
        # handed the barge-in check: it must stop waiting the moment the customer cuts in, not
        # when its next piece (or the end of the tool) arrives (12-04: 23 s, 3 turns queued)
        pieces = clauses(respond.stream(tr.text, stop=stale))
    else:
        pieces = clauses(respond.stream(tr.text)) if streaming else iter([respond(tr.text)] if tr.text else [])
    first_audio, said, spans, raw, t_llm = None, [], [], [], 0.0
    # the part of the reply being spoken (BrainVoice.segment: +1 as each tool starts and ends); said[part_from:]: its
    # words
    segment_now = lambda: getattr(respond, "segment", 0)  # noqa: E731
    part, part_from = segment_now(), 0
    t_start = time.time()
    if interrupt is not None:
        interrupt.speaking = ""
        if hasattr(out, "heard_s"):
            def recent(t0: float, t1: float) -> str:
                """Words of this reply that reached the room between wall times t0 and t1."""
                a, b = heard_text(spans, out.heard_s(t0)).split(), heard_text(spans, out.heard_s(t1)).split()
                if a and a[-1].endswith("-"):
                    a = a[:-1]
                return " ".join(b[len(a):]).rstrip("-")
            interrupt.live = recent
        else:
            interrupt.live = lambda t0, t1: interrupt.speaking
    def bridge():
        with first_lock:
            if claimed[0] or stale():
                return
            text = filler()
            if not text:
                return
            claimed[0] = True
            played[0] = text
            spans.insert(0, [text, 0.0])  # it plays before any piece already waiting for its audio
            for chunk in tts.stream(text, voice):
                out.play(chunk)
                spans[0][1] += chunk.seconds
        log.info("[voice] filler  %r at %.2f s after end of speech (no words from the brain yet)", text,
                 time.time() - utt.t_end)

    timer = None
    if filler is not None:
        due = max(utt.t_end + filler_after_s, time.time() + filler_wait_s)
        timer = threading.Timer(max(0.0, due - time.time()), bridge)
        timer.daemon = True
        timer.start()
    try:
        for piece in pieces:
            if stale():
                break
            if segment_now() != part:  # a tool started or ended: a new part of the reply
                part, part_from = segment_now(), len(said)
            raw.append(piece or "")
            if piece:
                mood, piece = take_mood(piece)
                if mood and face is not None:
                    face("mood", name=mood)
            piece = speakable(piece) if piece else piece
            if piece:
                piece = dedupe_sentences(piece, repeat_scope(said, part_from))
            if not piece or not any(c.isalnum() for c in piece):
                continue  # (a lone "." from a line that joined a sentence: never sent to the TTS)
            if not said:
                with first_lock:  # words are coming: no filler now (it would only be in their way)
                    claimed[0] = True
                if played[0]:
                    piece = drop_interjection(piece)
                stage("llm1st" if streaming else "respond", t1, piece=piece)
                t_llm = time.perf_counter() - t1
            said.append(piece)
            if interrupt is not None:
                interrupt.speaking = " ".join(said)
            t2 = time.perf_counter()
            spans.append([piece, 0.0])  # live: recent() reads it while the piece plays
            gen = tts.stream(piece, voice)
            for chunk in gen:
                if stale():
                    break
                if first_audio is None:
                    stage("tts1st", t2, seconds=round(chunk.seconds, 2))
                    with first_lock:  # the filler, if it is playing, finishes queueing first
                        claimed[0] = True
                out.play(chunk)
                spans[-1][1] += chunk.seconds
                if first_audio is None:
                    first_audio = time.time()
                    # first audio leaves for the speaker now; the HAL adds ~75-200 ms on top
                    log.info("[voice] turn    end-of-speech -> first reply audio %.2f s%s", first_audio - utt.t_end,
                             f" (filler {played[0]!r} before it)" if played[0] else "")
                    log.info("[voice] lag     %s", lag_breakdown(utt, tr, t_llm, time.perf_counter() - t2,
                                                                first_audio - utt.t_end))
            if hasattr(gen, "close"):
                gen.close()  # a cut piece: the sidecar stops generating now, not when GC gets to it
            if stale():
                break  # don't wait for the LLM's next phrase to notice (11-30: 1.7-2.6 s queued turns)
        reply = " ".join(said) or None
        # the reply as logged (the console's robot line): what's new since the last tool ended -- the words before
        # a tool are logged with it ("tool ... started; said ..."). 12-15: a fetch's final line logged the whole
        # 4-minute turn ("Let me take a look. Practising it first. Here goes. ... The cube is in the bin.")
        new = " ".join(said[part_from:])
        if reply and not stale():
            stage("respond", t1, reply=new)
            out.wait()
            log.info("[voice] turn    end-of-speech -> reply finished %.2f s", time.time() - utt.t_end)
        if stale():
            if hasattr(pieces, "close"):
                pieces.close()  # closes the LLM stream: the server stops generating
            t_cut = interrupt.t if interrupt is not None else time.time()
            heard_s = out.heard_s(t_cut) if hasattr(out, "heard_s") else 0.0
            heard = heard_text(spans, heard_s)
            log.info("[voice] barge   cut after %.1f s of speech; customer heard %r (of %r)", heard_s, heard,
                     " ".join(said))
            if new:  # the console shows the robot's line from this (after the cut, which it holds chips for)
                stage("respond", t1, reply=new)
            if hasattr(respond, "interrupted"):
                respond.interrupted(heard)
            return heard or None
        if not reply:
            log.warning("[voice] empty   nothing speakable in the reply; raw=%r", "".join(raw))
        if face is not None:
            face("idle")
        return reply
    finally:
        if timer is not None:
            timer.cancel()
        if interrupt is not None:
            if not stale():
                interrupt.reply_over()
            # remember what this reply played (a cut one: all that reached the speaker, the tail
            # after the cut included) before the next reply's mark() forgets it
            try:
                heard = out.heard_s if hasattr(out, "heard_s") else None
                interrupt.memory.add(timed_words([tuple(x) for x in spans], heard, t_start, time.time() + 2.0,
                                                 interrupt.memory.keep_s))
            except Exception:  # noqa: BLE001 -- the echo memory must never break a turn
                log.exception("[voice] echo memory failed")
            interrupt.live = None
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
                  interrupt: Optional[Interrupt] = None, filler: Optional[Callable[[], Optional[str]]] = None,
                  filler_after_s: float = 0.8, system=None) -> Iterator[Optional[str]]:
    """Like ``run`` but for already-transcribed turns ((Utterance, Transcript) pairs from
    ``roplay.voice.streaming.StreamingListener.turns()``). ``system`` (``roplay.voice.system_state``):
    while it is paused no turn is answered (nor one that began while it was); once it has stopped
    the loop returns."""
    for utt, tr in turns:
        if system is not None:
            if system.stopped:
                log.info("[voice] skip    %r: the session is ending", tr.text)
                return
            why = system.skip(utt)
            if why:
                log.info("[voice] skip    %r: %s", tr.text, why)
                continue
        if interrupt is not None and utt.stream_id in interrupt.skip:
            from roplay.voice.barge import keep_skipped

            why = interrupt.skip.pop(utt.stream_id)
            if keep_skipped(interrupt, utt, why, tr.text):
                log.info("[voice] barge   %r came as the reply ended: answering it", tr.text)
            else:
                log.info("[voice] skip    %r: %s while we talked", tr.text, why)
                continue
        if interrupt is not None and utt.stream_id in interrupt.queued:
            # heard during a job and left for after it: answered only if it is still recent now the job is over
            job = interrupt.queued.pop(utt.stream_id)
            age = time.time() - utt.t_end
            if age > QUEUED_STALE_S:
                log.info("[voice] skip    %r: heard during %s %.0f s ago, too old to answer after it (> %.0f s)",
                         tr.text, job, age, QUEUED_STALE_S)
                if face is not None:
                    face("idle")
                continue
        if is_stop(tr.text):
            log.info("[voice] skip    %r: a stop phrase, nothing to answer", tr.text)
            # ... but a job may still run for it to stop (one whose reply was cut earlier: PAUSE -> RESUME)
            stop_heard = getattr(respond, "stop_heard", None)
            if stop_heard is not None:
                try:
                    stop_heard(tr.text)
                except Exception:  # noqa: BLE001
                    log.exception("[voice] stop phrase hook failed")
            if face is not None:
                face("idle")
            continue
        if interrupt is not None and tr.text and own_words(
                tr.text, interrupt.recent(utt.t_begin - ECHO_SLACK_S, utt.t_end + ECHO_SLACK_S)):
            # the robot's own words, heard in the seconds it said them, never reach the brain
            # (12-08: "I can only put", the tail of a cancelled reply, was answered as the customer)
            log.info("[voice] skip    %r: echo-dropped (the robot's own words, as it said them)", tr.text)
            if face is not None:
                face("idle")
            continue
        # a short clip is dropped unless its words are worth answering: a crisp "No." / "Cup." after VAD
        # trimming can be under min_seconds (audit VO-10)
        if not tr.text or (utt.audio.seconds < min_seconds and not worth_cutting(tr.text)):
            log.info("[voice] skip    %.2f s, text=%r", utt.audio.seconds, tr.text)
            if face is not None:
                face("idle")
            continue
        try:
            yield answer(utt, tr, respond, tts, out, voice, face, interrupt, filler, filler_after_s, system=system)
        except Exception:
            log.exception("[voice] turn failed")
            if face is not None:
                face("idle")
            yield None
