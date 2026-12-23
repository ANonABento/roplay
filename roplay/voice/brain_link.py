"""The tool-using brain (``roplay.orchestrator.brain.Brain``) as the voice loop's ``respond``.

``answer()`` in ``roplay.voice.loop`` wants ``respond.stream(text)`` -> spoken text pieces, and
``respond.interrupted(heard)`` after a barge-in. ``BrainVoice`` runs ``Brain.hear`` in a worker
thread (it decides, runs tools, decides again until no tool) and hands every piece of speech the
brain writes to the voice as it is written, across all the steps of the turn. The voice groups
the pieces for the TTS (``clauses``) and plays them with barge-in as before.

A barge-in closes the stream: the brain's ``cancel`` is set, so the reply being written stops
(the request is closed) and no tool runs after it. A tool already running finishes first -- on
the robot, stopping motion mid-move is the reflex lane's job, not the voice's. The next turn
waits for the worker to finish, so ``Brain`` is never used from two threads at once. A gesture is
not in the worker: the social session plays it off the turn (roplay.social.gesture_runner), so the
next turn never waits for one (12-12).
"""

from __future__ import annotations

import logging
import queue
import re
import threading
import time
from typing import Callable, Iterable, Iterator, Optional

log = logging.getLogger("roplay.voice")
_END = object()
# put in the turn's queue as a tool (a job or one of its steps) starts and as it ends: the words after it are a new
# part of the reply (BrainVoice.segment). 12-15: a fetch's turn ran 4 minutes; with no parts, every progress line on a
# retry was dropped as "said already in this reply", and the console's last bubble was the whole turn again
_TOOL = object()
POLL_S = 0.05  # how often a wait for the brain checks the voice's barge-in
# what the robot says when the LLM went quiet past its timeout (roplay.runtime.g2.voice.run DECIDER_TIMEOUT_S): a
# failed turn used to say nothing at all
TIMEOUT_LINE = "Sorry, I lost my train of thought. Could you say that again?"


def _timed_out(e: BaseException) -> bool:
    """Did this turn fail because the LLM didn't answer in time (a socket read timeout, also wrapped in URLError)?"""
    import socket

    seen = set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if isinstance(e, (TimeoutError, socket.timeout)) or "timed out" in str(e).lower():
            return True
        e = getattr(e, "reason", None) or e.__cause__ or e.__context__
    return False


def _norm(text: str) -> str:
    """Words only: the final transcript often differs from the last partial by a full stop or a capital."""
    return " ".join(re.sub(r"[^a-z0-9' ]", " ", (text or "").lower()).split())


# Said while a tool runs long (the twin's fetch: 80+ s of silence, 12-04 robot day) when the persona
# has no ``lines.working`` of its own.
WORKING_LINES = ("Still on it.", "Almost there.", "Just a moment.")
# a tool running this long gets a filler line ("Still on it.")... None: never. Off since robot day 12-05: a 6-minute
# real pick said ~60 of them ("annoying"); the robot works quietly and speaks for its milestones ("Let me take a
# look", "Practising it first", "Here goes": the tools' own progress lines), the result, or when spoken to
PROGRESS_AFTER_S: Optional[float] = None
PROGRESS_EVERY_S = 7.0  # ...and another this long after the robot last said anything


# The prefetched decision's tool names the item the person wants (order(items=...), fetch(item=...)): the
# session may start work for it early (TableLive.prelook: the eyes' look at the table), while the end of the
# turn is confirmed, the words rechecked and the reply spoken. How long the prefetch may take to say:
PRELOOK_DECIDE_S = 4.0
INTENT_ARGS = {"fetch": "item", "pick": "item", "order": "items"}  # tool -> its item argument


def intent_item(decision) -> Optional[str]:
    """The item a decision is about to go for ("white cube"), or None. order: the first item listed."""
    if decision is None or decision.tool not in INTENT_ARGS:
        return None
    v = str((decision.args or {}).get(INTENT_ARGS[decision.tool]) or "")
    first = next((x.strip() for x in v.replace(" and ", ",").split(",") if x.strip()), "")
    return None if first.lower().strip(".!") in ("", "none", "nothing", "cancel", "cancelled") else first


# tools that are no job of their own (instant, nothing moves): speech over them is judged as over a reply. `act` is a
# job since 12-12 (character controller plan, M0; user: "if i say stop, i expect the robot to fully stop"): a stop
# word, "no" or a correction holds a gesture, other speech is heard and answered and the gesture carries on. A gesture
# played off the turn (roplay.social.gesture_runner) is the brain's `gesture_job()`
NOT_A_JOB = ("say",)
# (said where no turn is being spoken: set_off_turn_speaker; a line said with none set goes to the log only)
_OFF_TURN: dict = {"say": None}


def set_off_turn_speaker(say: Optional[Callable[[str], None]]) -> None:
    """How a line is said when no reply is being spoken (run.py: the voice's own speak(), as RESUME's line): an apology
    for a gesture that did not happen, from the gesture's own thread after the turn ended (BrainVoice.say_now)."""
    _OFF_TURN["say"] = say


def set_cancel(ev, why: str) -> None:
    """Set the brain's cancel and say why (S8: who/what stopped the turn -- and with it a moving arm). A
    StampedEvent (roplay.voice.table_live) keeps the reason; a plain Event just gets set."""
    if ev.is_set():
        return
    try:
        ev.set(why=why)
    except TypeError:
        ev.set()
        log.info("[voice] cancel  the brain's turn: %s", why)


def _call_text(name: str, args) -> str:
    return f"{name}({', '.join(f'{k}={v}' for k, v in dict(args or {}).items())})"


class BrainVoice:
    def __init__(self, brain, join_s: float = 30.0, progress_after_s: Optional[float] = PROGRESS_AFTER_S,
                 progress_every_s: float = PROGRESS_EVERY_S, clock: Callable[[], float] = time.monotonic):
        """``join_s``: how long a new turn waits for the previous turn's worker (a tool still
        running after a barge-in) before answering anyway is refused.
        ``progress_after_s`` / ``progress_every_s``: while a tool runs longer than the first, a short
        line from the persona's ``lines.working`` (else ``WORKING_LINES``) is said, at most once
        per the second since the robot last spoke. Every tool's start and end is logged."""
        self.brain = brain
        self.join_s = join_s
        self.progress_after_s, self.progress_every_s, self.clock = progress_after_s, progress_every_s, clock
        self._tool: Optional[tuple] = None  # (name(args), started) while a tool runs
        self._said_at = clock()  # the last piece handed to the voice
        self._progress_i = 0
        self._last = ""  # the last words handed to the voice
        self._new: list = []  # words handed to the voice since the last tool started (the brain's and progress lines)
        # the part of the reply being spoken: +1 as each tool starts and ends (read by loop.answer: a sentence said in
        # an earlier part is no repeat -- a retry's "Practising it first." -- and the reply logged at the end is only
        # the last part, what's new since the last tool ended)
        self.segment = 0
        lines = getattr(getattr(getattr(brain, "persona", None), "character", None), "lines", None) or {}
        self.working = [x for x in (lines.get("working") or ()) if x.strip()] or list(WORKING_LINES)
        # why no tool may start now (the system is paused or stopping: roplay.voice.system_state), else None
        self.blocked: Callable[[], Optional[str]] = lambda: None
        # what the job is about (the barge-in's item words: naming one stops a running job, audit VO-02). run.py
        # sets the live table's (TableLive.item_words); by default the order's words and the menu
        self.job_items: Callable[[], Iterable[str]] = self._order_words
        # the turn's words as the brain should read them: run.py sets the live table's item ears (TableLive.hear_items:
        # a misheard item name -> the seen thing it sounds like), applied to the prefetch's words and the final turn alike
        self.hear_as: Callable[[str], str] = lambda text: text
        tb = getattr(brain, "tb", None)
        if tb is not None and hasattr(tb, "call"):
            inner = tb.call

            def call(name, args=None):
                what = _call_text(name, args)
                why = self.blocked() if name != "say" else None
                if why:
                    set_cancel(brain.cancel, f"console: {why}")  # nothing after it either: words come after RESUME
                    log.info("[voice] tool    %s refused: %s", what, why)
                    from roplay.storage.schemas import Receipt

                    r = Receipt(tool=name, args={k: str(v) for k, v in dict(args or {}).items()}, status="refused",
                                say=f"Not started: the staff paused you ({why}). Wait; don't retry.")
                    if hasattr(tb, "log"):
                        tb.log.append(r)
                    return r
                t0 = clock()
                outer = self._tool
                self._tool = (what, t0)
                self._tools.append(name)  # a stack: a fetch runs its steps (look, pick, ...) through here too
                said = " ".join("".join(self._new).split())
                # what was said since the last tool started (only the new words: 12-15 this was the whole turn so
                # far, 4 minutes of it by the end of a fetch): the console splits the reply there
                log.info("[voice] tool    %s started%s", what, f"; said {said!r}" if said else "")
                if name not in NOT_A_JOB:
                    self._new = []
                    self._q.put(_TOOL)  # the words after this are a new part of the reply (stream: segment)
                status, say = "error", ""
                try:
                    r = inner(name, args)
                    status = getattr(r, "status", "?")
                    if status not in ("done",):  # the tool's own words (why it failed / stopped), not the
                        say = getattr(r, "say", "") or ""  # brain's paraphrase of them (12-05: "a little trouble")
                    return r
                finally:
                    self._tool = outer
                    if self._tools:
                        self._tools.pop()
                    log.info("[voice] tool    %s %s in %.1f s%s", what, status, clock() - t0, f": {say}" if say else "")
                    if name not in NOT_A_JOB:
                        self._q.put(_TOOL)  # ... and the words after its end too (the outcome: "The can is in the bin.")
            tb.call = call
        self._tools: list = []  # the tools running now, outermost first (the job, then its steps)
        self._q: "queue.Queue" = queue.Queue()
        self._worker: Optional[threading.Thread] = None
        self.last_turn = None
        self._lock = threading.Lock()
        self._heard: Optional[str] = None  # a barge-in's heard text, applied when the worker is done
        self._busy = False  # the worker is still inside hear() (set/cleared under _lock)
        self._prepared_text: Optional[str] = None
        self._prepared_norm: Optional[str] = None
        # the prefetched words the current turn took over (stream): its decision's item may still go to the prelook
        # after the take-over (12-15 logs: the decision came back after the final transcript in every fast turn, so
        # the prelook never started and each fetch looked from scratch, 13-17 s)
        self._taken_norm: Optional[str] = None
        brain.speech = self._q.put
        brain.progress = self.say_now  # a tool's own progress line ("Let me take a look.")

    def tool_running(self) -> Optional[str]:
        """The job in progress: the name of the tool running now ("fetch"), unless it is no job of its own
        (NOT_A_JOB); else the gesture playing off the turn (the brain's `gesture_job`: "act:wave"); else None. The
        voice's barge-in judge reads it (Interrupt.job): while a job runs, only a stop word or words about the job stop
        it (12-08 user decision, audit VO-02)."""
        job = next((n for n in list(self._tools) if n not in NOT_A_JOB), None)
        return job if job is not None else self._gesture_job()

    def _gesture_job(self) -> Optional[str]:
        fn = getattr(self.brain, "gesture_job", None)
        try:
            return fn() if callable(fn) else None
        except Exception:  # noqa: BLE001 -- a read for the barge-in, never a reason to fail it
            log.exception("[voice] brain   gesture_job failed")
            return None

    def _order_words(self) -> list:
        tb = getattr(self.brain, "tb", None)
        o = getattr(getattr(tb, "world", None), "order", None)
        return [str(x) for x in (getattr(o, "items", None) or [])] + [str(k) for k in (getattr(tb, "menu", None) or {})]

    def _cut_running(self, text: str, why: str) -> bool:
        """The person spoke while a job from an earlier turn still runs with no reply attached to it -- a move
        that carried on after a console PAUSE -> RESUME (the pause cut the reply; RESUME lifted the pause's
        cancel). The barge-in judge only acts while a reply is in progress, so nothing else would stop it for
        them. B5's rule for speech during a job holds here too (12-08 decision, audit VO-02;
        loop.job_interrupt): a stop word, a "no", a correction or an item / the bin named cancels it (the arm
        holds on its next tick, no further tool); anything else is answered after the job. True: cut.
        A gesture playing off the turn (the brain's `gesture_job`) is such a job too, with or without a turn running:
        the same words hold it (the brain's `stop_gesture`); other words are answered while it plays."""
        alive = self._worker is not None and self._worker.is_alive()
        gesture = self._gesture_job()
        if (not alive or self.brain.cancel.is_set()) and gesture is None:
            return False
        job = self.tool_running() if alive and not self.brain.cancel.is_set() else gesture
        if job is None:
            return False
        from roplay.voice.loop import is_stop, job_interrupt

        try:
            items = set(self.job_items() or ())
        except Exception:  # noqa: BLE001 -- no item words: the stop words, "no" and corrections still count
            items = set()
        stop = "stop word" if is_stop(text) else job_interrupt(text, items)
        if stop is None:
            log.info("[voice] brain   %r (%s) while %s runs with no reply: not about the job, answered %s", text, why,
                     job, "beside it" if job == gesture else "after it")
            return False
        what = f"{stop}: {text!r} during {job} (no reply attached: {why})"
        if gesture is not None and callable(getattr(self.brain, "stop_gesture", None)):
            self.brain.stop_gesture(what)
        if alive and not self.brain.cancel.is_set():
            set_cancel(self.brain.cancel, what)
        return True

    def stop_heard(self, text: str = "stop") -> None:
        """A stop phrase came as a turn of its own ("Stop.", "Wait."): nothing to answer, but a job still
        running with no reply attached holds (the voice loop calls this before it drops the turn)."""
        self._cut_running(text, "a stop phrase")

    def say_now(self, line: str) -> None:
        """Say a short line now, in the turn being spoken, from the tool's thread (the live table job:
        "Let me take a look.", "Practising it first."). Its own sentence; it counts as speech, so the
        generic working lines wait their 7 s after it. Dropped once the turn was cut."""
        line = (line or "").strip()
        if not line:
            return
        if not self._busy:  # no turn is being written: said on its own (set_off_turn_speaker), not into a closed turn
            say = _OFF_TURN["say"]
            log.info("[voice] brain   off the turn: %r%s", line, "" if say is not None else " (no speaker set: log only)")
            if say is not None:
                try:
                    say(line)
                except Exception:  # noqa: BLE001 -- a line, never a reason to fail the caller
                    log.exception("[voice] brain   off-turn line failed")
            return
        if self.brain.cancel.is_set():
            return
        ended = not self._last.strip() or self._last.rstrip()[-1] in ".!?,;:"
        piece = (" " if ended else ". ") + line
        self._last, self._said_at = line, self.clock()
        self._new.append(piece)
        log.info("[voice] tool    progress: %r", line)
        self._q.put(piece)

    def _run(self, text: str, q: "queue.Queue") -> None:
        try:
            if hasattr(self.brain.decider, "last_gain_s"):
                self.brain.decider.last_gain_s = 0.0
            self.last_turn = self.brain.hear(text)
            gain = getattr(self.brain.decider, "last_gain_s", 0.0)
            log.info("[voice] brain   heard %r -> calls %s%s", text, self.last_turn.calls,
                     f" (prefetch hit, started {1e3 * gain:.0f} ms early)" if gain else "")
        except Exception as e:  # noqa: BLE001 -- the turn says nothing more; the loop keeps serving
            log.exception("[voice] brain turn failed")
            if _timed_out(e) and not self.brain.cancel.is_set():  # (12-11) the LLM went quiet: say so, not silence
                q.put(TIMEOUT_LINE)
        finally:
            with self._lock:
                if self._heard is not None:
                    self.brain.interrupted(self._heard)
                    self._heard = None
                self._busy = False
            q.put(_END)

    def prepare(self, partial: str) -> None:
        """The customer's words so far, while the end of their turn is being confirmed: start the
        brain's first decision on them now. ``stream()`` takes it over when the final transcript is
        the same words (case and punctuation aside); otherwise it is cancelled. Skipped while the
        last turn is still running (a tool)."""
        partial = self.hear_as(partial) if partial else partial
        words = _norm(partial)
        if not words or self._busy or words == self._prepared_norm or self.blocked():
            return
        try:
            if self.brain.prepare(partial):
                self._prepared_text, self._prepared_norm, self._taken_norm = partial, words, None
                log.info("[voice] brain   prefetch on %r", partial)
                self._watch_intent(words)
        except Exception:  # noqa: BLE001 -- a guess; never a reason to fail the turn
            log.exception("[voice] brain prefetch failed")

    def _watch_intent(self, words: str) -> None:
        """Once the prefetched decision is written: if it goes for an item, hand the item to the session's
        ``brain.prelook`` (if it has one) so the work for it can start now. Nothing is said or moved; the
        session decides whether the early work is used (TableLive: same item, still fresh)."""
        prelook = getattr(self.brain, "prelook", None)
        decider = getattr(self.brain, "decider", None)
        if not callable(prelook) or not hasattr(decider, "peek"):
            return

        def run():
            try:
                item = intent_item(decider.peek(PRELOOK_DECIDE_S))
                # the words are still the ones prepared, or the turn took them over (same words): not superseded
                if item and words in (self._prepared_norm, self._taken_norm) and not self.blocked():
                    prelook(item)
            except Exception:  # noqa: BLE001 -- early work is a bonus, never a reason to fail the turn
                log.exception("[voice] brain   prelook failed")
        threading.Thread(target=run, daemon=True, name="prelook-watch").start()

    stream_stops = True  # answer() passes stream(stop=...): see stream()

    def stream(self, text: str, stop: Optional[Callable[[], bool]] = None) -> Iterator[str]:
        """``stop()`` (the voice's barge-in check): checked while waiting for the brain's next
        piece. A tool can run for many seconds with no speech; without it the voice thread sat in
        the wait until the tool ended, so a barge-in neither cancelled the brain nor let the next
        turn in (12-04 robot day: 'Wait, not that one.' answered 23 s late, on the next speech)."""
        if not text:
            return
        text = self.hear_as(text)
        taken = self._prepared_norm is not None and _norm(text) == self._prepared_norm
        if taken:
            text = self._prepared_text  # the words the prefetched request was sent with
        self._taken_norm = self._prepared_norm if taken else None
        self._prepared_text = self._prepared_norm = None
        if not (self._worker is not None and self._worker.is_alive()):
            # no turn running, maybe a gesture playing off the turn: "no, ..." holds it, other words never wait for it
            self._cut_running(text, "a new turn")
        if self._worker is not None and self._worker.is_alive():  # a job's turn (a fetch): the next turn waits for it
            self._cut_running(text, "a new turn")
            log.info("[voice] brain   waiting for the last turn's tool to finish")
            t_end = time.monotonic() + self.join_s
            while self._worker.is_alive() and time.monotonic() < t_end:
                self._worker.join(POLL_S)
                if stop is not None and stop():
                    return
            if self._worker.is_alive():
                log.warning("[voice] brain   still busy after %.0f s; %r not answered", self.join_s, text)
                return
        q: "queue.Queue" = queue.Queue()
        self._q = q
        self._last, self._said_at, self._new = "", self.clock(), []

        def speech(piece, q=q):
            self._new.append(piece)
            if piece.strip():  # as handed over, not as the voice reads it: a progress line right after it (say_now,
                self._last = piece  # same thread) must see whether it ended a sentence (12-15: "again.. Let me")
            q.put(piece)
        self.brain.speech = speech
        self.brain.cancel.clear()
        self._busy = True
        self._worker = threading.Thread(target=self._run, args=(text, q), daemon=True, name="brain")
        self._worker.start()
        done = False
        try:
            while True:
                try:
                    piece = q.get(timeout=POLL_S)
                except queue.Empty:
                    if stop is not None and stop():
                        return  # finally: cancel the brain (no tool after this one; the arm holds)
                    line = self._progress()
                    if line:
                        self._said_at = self.clock()
                        yield line
                    continue
                if piece is _END:
                    done = True
                    return
                if piece is _TOOL:  # a tool started or ended: what comes next is a new part of the reply
                    self.segment += 1
                    continue
                self._said_at = self.clock()
                yield piece
        finally:
            if not done:  # closed early: a barge-in cancelled the reply (or the console paused it)
                why = getattr(stop, "why", None)
                try:
                    why = why() if callable(why) else None
                except Exception:  # noqa: BLE001 -- a reason, never a reason not to cancel
                    why = None
                set_cancel(self.brain.cancel, why or "the reply was closed early")

    def _progress(self) -> Optional[str]:
        """A short line to say now, while a tool has been running a while and the robot is quiet."""
        tool, now = self._tool, self.clock()
        if tool is None or self.brain.cancel.is_set():
            return None
        if self.progress_after_s is None:
            return None
        if now - tool[1] < self.progress_after_s or now - self._said_at < self.progress_every_s:
            return None
        line = self.working[self._progress_i % len(self.working)]
        self._progress_i += 1
        log.info("[voice] tool    %s still running (%.0f s): saying %r", tool[0], now - tool[1], line)
        # its own sentence, even after words the voice is still holding for a clause end
        ended = not self._last.strip() or self._last.rstrip()[-1] in ".!?,;:"
        self._last = line
        self._new.append(" " + line)
        return (" " if ended else ". ") + line

    def greeted(self, text: str) -> None:
        """The greeting was said at session start: the history shows it, so the first reply follows on."""
        who = self.brain.role.words.get("who", "customer")
        self.brain.msgs += [{"role": "user", "content": f"[harness] A {who} walked up."},
                            {"role": "assistant", "content": text}]

    def interrupted(self, heard: str) -> None:
        """Called by ``answer()`` after a barge-in. The history is fixed once the worker is done
        (it may still be finishing a tool), never from two threads at once."""
        if self._worker is not None:
            self._worker.join(0.3)  # a tool still running: _heard is applied when it ends
        with self._lock:
            if self._busy:
                self._heard = heard
                return
        self.brain.interrupted(heard)


# What the decider sends on TensorRT Edge-LLM (Gemma 4): thinking off per request, and no
# llama.cpp-only fields (Edge-LLM 400s on cache_prompt; None drops it).
EDGELLM_EXTRA = {"cache_prompt": None, "chat_template_kwargs": {"enable_thinking": False}}


def stub_brain(role_name: str, persona_name, url: Optional[str] = None,
               model: Optional[str] = None, extra: Optional[dict] = None, decider=None):
    """A Brain on the bake-off's instant backend (every tool works in no time): the whole voice ->
    brain -> speech path runs before the robot's skills are plugged in. Swap ``BenchSkills`` for
    the robot's skills backend when it exists (same ``Skills`` protocol). `url` / `model`: the
    decider's server and served name (default: configs/models.yaml's decider)."""
    from roplay.orchestrator.bakeoff import BenchSkills, job_world
    from roplay.orchestrator.brain import Brain, _clips
    from roplay.orchestrator.reflex import Ears
    from roplay.orchestrator.tools import ToolBox
    from roplay.orchestrator.world import WorldState
    from roplay.persona import load_persona
    from roplay.role import load_role
    from roplay.skills import load_library

    role = load_role(role_name)
    persona = persona_name if hasattr(persona_name, "behaviour") else load_persona(persona_name)  # id or profile
    places, stock, shelf = job_world(role)
    ears = Ears()
    sk = BenchSkills(ears, shelf=shelf, bin_at=role.bin_at, who=role.words.get("who", "customer"))
    tb = ToolBox(WorldState(places, persona, load_library()), sk, clips=sorted(set(_clips(persona))), stock=stock,
                 job=role, tray_at=role.home)
    if decider is None:
        from roplay.models.registry import make
        from roplay.orchestrator.decider import PrefetchDecider

        decider = PrefetchDecider(make("decider", url=url, model=model, timeout=30,
                                       extra=EDGELLM_EXTRA if extra is None else extra))
    return Brain(tb, decider, role, persona, ears=ears)
