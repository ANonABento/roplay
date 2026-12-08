"""The opening line, written by the session's own LLM from the scenario x the persona (12-08: the
user wanted the Hothead at the cleanup table to sound like the Hothead but invite table cleanup,
not a fixed line).

At session start (warm-up, off the critical path) ``GreetingJob`` asks the brain's LLM for one or
two short spoken sentences: the job's purpose and usual greeting from configs/scenarios/<id>.yaml,
the character, voice and sample lines from the persona. The line is checked (``check``: length,
plain words, names this job, names no other job's things); a good one is cached under
$ROPLAY_DATA/greetings per (scenario, persona, their content's hash, model) -- up to ``VARIANTS``
lines, one picked at random per session once they are there. A change to either file, the prompt
or the model starts a new set. A bad line, an error, no LLM (echo brain) or more than ``BUDGET_S``
since the job started: a cached line, else the scenario's greeting, else a persona greet line
(``persona_live.greet_line``). The greeting is said with whatever audio path greet() already uses
(no new TTS path: the greeting was never pre-rendered).

Logged as ``[voice] greet   '<line>' (source=llm|cache|scenario|persona)`` (the console's voicelog
reads it), plus a ``[voice] greet   ...`` line saying why an LLM line was not used.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import threading
import time
import urllib.request
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Set, Tuple

log = logging.getLogger("roplay.voice")

PROMPT_VERSION = 1  # bump when the prompt changes: the cached lines were written for the old one
BUDGET_S = 3.0  # from the job's start; the greeting never waits longer for the LLM
VARIANTS = 3  # lines cached per (scenario, persona, inputs); then no LLM call at all
MAX_WORDS = 16  # "<= ~15 words" (the prompt asks for PROMPT_MAX_WORDS: models run over)
PROMPT_MAX_WORDS = 12
MAX_SENTENCES = 2
PROMPT_WORDS = 8  # how many of the job's words the prompt lists

Chat = Callable[[List[dict]], str]

# words that say nothing about which job it is (the job's `words` defaults, articles, ...)
_GENERIC = {"request", "requests", "thing", "things", "person", "customer", "none", "item", "items", "stuff",
            "it", "the", "a", "an", "in", "on", "of", "to", "and", "or", "for", "you", "your", "i", "me", "my",
            "is", "are", "be", "what", "want", "can", "get", "hi", "hello", "hey", "there", "how", "help",
            "with", "if", "off", "out", "up", "this", "that", "do", "does", "robot", "name", "names", "its",
            "it's", "try", "as", "at", "by", "from", "then", "so", "nothing", "something", "one", "go"}
# verbs a job's boosted words may hold that any other job may say too ("put it in the bin")
_VERBS = {"put", "clear", "take", "give", "bring", "play", "hit", "call", "hold", "fetch", "pick", "stop"}
_ALLOWED = re.compile(r"[^A-Za-z0-9 .,!?'\-;:]")
_ASCII = {"’": "'", "‘": "'", "“": '"', "”": '"', "…": "...", "—": ", ",
          "–": "-", " ": " "}


def _tokens(text: str) -> List[str]:
    return re.findall(r"[a-z0-9']+", text.lower().replace("-", " "))


def _stem(w: str) -> str:
    """Plural / possessive off, so "fries" meets "fry" and "zones" meets "zone"."""
    w = w.strip("'")
    if w.endswith("'s"):
        w = w[:-2]
    if len(w) > 3 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def job_words(sc) -> List[str]:
    """The words that name this job (what the prompt asks the line to mention, in this order): what a
    request is, its items, the menu, the stations, the boosted words, where it works and puts things."""
    j = sc.job
    raw: List[str] = [j.words.get("request", ""), j.words.get("items", "")]
    raw += list(j.menu) + list(j.stations) + list(j.hotwords)
    raw += [j.home] if "home" in j.model_fields_set else []  # (unset: the "counter" default, any job)
    raw += [j.deliver] if j.deliver not in ("none", "") else []
    out: List[str] = []
    seen: Set[str] = set()
    for phrase in raw:
        for w in _tokens(phrase or ""):
            if w not in _GENERIC and w not in _VERBS and _stem(w) not in seen:
                out.append(w)
                seen.add(_stem(w))
    return out


def fit_words(sc) -> Set[str]:
    """Stems that show a line fits this job: its job words, plus the content words of its name,
    summary and usual greeting."""
    words = set(job_words(sc))
    for text in (sc.display_name, sc.summary, sc.job.greeting):
        words |= {w for w in _tokens(text or "") if _stem(w) not in _GENERIC and len(_stem(w)) > 2}
    return {_stem(w) for w in words}


def foreign_words(sc, others: Iterable) -> Set[str]:
    """Stems of the other scenarios' job words this one doesn't share: a cleanup greeting that says
    "burger" or "paddle" promises a job this session can't do."""
    own = fit_words(sc)
    out: Set[str] = set()
    for o in others:
        if o.scenario_id != sc.scenario_id:
            out |= {_stem(w) for w in job_words(o)}
    return out - own


def must_mention(sc) -> bool:
    """A job with words of its own must name one (chat only has none: any greeting fits)."""
    return bool(job_words(sc))


def build_messages(sc, persona) -> List[dict]:
    """The prompt: the job (its purpose, what it does, its usual greeting) and the character (its
    prompt, mood, voice, sample lines), then the constraints the check enforces."""
    j, ch = sc.job, persona.character
    voice = (persona.voice.qwen3 or {}).get("instruct") or (persona.voice.qwen3 or {}).get("design") or ""
    samples = [x for k in ("greet", "working", "handover") for x in (ch.lines.get(k) or []) if x.strip()][:5]
    words = job_words(sc)[:PROMPT_WORDS]
    job = [f"The job: {sc.display_name}. {sc.summary}".strip(), f"What you do: {' '.join(j.system_prompt.split())}"]
    if j.greeting:
        job.append(f'The job\'s plain greeting: "{j.greeting}"')
    who = [f"Your character: {' '.join(ch.prompt.split())}".strip(), f"Mood: {ch.mood}."]
    if voice:
        who.append(f"How you sound: {voice}")
    if samples:
        who.append("Things you say (any job; copy the attitude, not the words): "
                   + " ".join(f'"{s}"' for s in samples))
    rules = [f"Write what you say when a person walks up: one or two short spoken sentences, at most "
             f"{PROMPT_MAX_WORDS} words, in your character's voice, inviting them to do what this job does."]
    if words:
        rules.append("Mention at least one of: " + ", ".join(words) + ".")
    rules.append("Don't offer anything this job doesn't do. Plain spoken words only: no emojis, no markdown, "
                 "no asterisks, no stage directions, no quotes. Reply with the line only.")
    return [{"role": "system", "content": "You write the one line a robot says out loud to greet a person. "
                                          "Reply with that line and nothing else."},
            {"role": "user", "content": "\n".join(job + who + rules)}]


def clean(raw: str) -> str:
    """The model's reply -> the line: no thinking block, first non-empty line, no label or quotes."""
    t = re.sub(r"<think>.*?(</think>|$)", "", raw or "", flags=re.S)
    for a, b in _ASCII.items():
        t = t.replace(a, b)
    t = next((x.strip() for x in t.splitlines() if x.strip()), "")
    t = re.sub(r"^(robot|greeting|line|you|me)\s*:\s*", "", t, flags=re.I)
    if len(t) > 1 and t[0] in "\"'" and t[-1] == t[0]:
        t = t[1:-1].strip()
    return " ".join(t.split())


def check(line: str, sc, foreign: Set[str] = frozenset()) -> Optional[str]:
    """Why ``line`` (cleaned) can't be the greeting, or None: empty, too long, more than two
    sentences, anything but plain words (markdown, emoji, quotes), no word of this job (a job with
    words of its own), or a word of another job."""
    if not line:
        return "empty"
    if _ALLOWED.search(line):
        return f"not plain words ({''.join(sorted(set(_ALLOWED.findall(line))))!r})"
    words = _tokens(line)
    if not words:
        return "no words"
    if len(words) > MAX_WORDS:
        return f"too long ({len(words)} words)"
    # sentences of 2+ words ("Hi!" on its own is an interjection, not a sentence; "..." a pause)
    if len([s for s in re.split(r"(?<=[.!?])\s+", line.replace("...", ",")) if len(_tokens(s)) >= 2]) > MAX_SENTENCES:
        return "more than two sentences"
    stems = {_stem(w) for w in words}
    bad = sorted(stems & foreign)
    if bad:
        return f"names another job's {', '.join(bad)}"
    if must_mention(sc) and not stems & fit_words(sc):
        return "doesn't name the job"
    return None


def inputs_key(sc, persona, model_id: str) -> str:
    """The cache key: a hash of what the line is written from (the scenario's and persona's content,
    the console's edits included), the model and the prompt's version."""
    blob = json.dumps({"v": PROMPT_VERSION, "model": model_id,
                       "scenario": [sc.display_name, sc.summary, sc.job.model_dump(mode="json")],
                       "persona": [persona.display_name, persona.summary, persona.character.model_dump(mode="json"),
                                   persona.voice.model_dump(mode="json")]}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def cache_dir() -> Path:
    return Path(os.environ.get("ROPLAY_DATA", "/data/roplay")) / "greetings"


class GreetCache:
    """$ROPLAY_DATA/greetings/<scenario>__<persona>.json: {"key", "model", "lines"}. Another key (an
    input changed) starts over. A cache: any read or write error is only logged."""

    def __init__(self, scenario_id: str, persona_id: str, root: Optional[Path] = None):
        self.path = Path(root or cache_dir()) / f"{scenario_id}__{persona_id}.json"
        self._lock = threading.Lock()

    def lines(self, key: str) -> List[str]:
        try:
            d = json.loads(self.path.read_text())
        except FileNotFoundError:
            return []
        except Exception as e:  # noqa: BLE001
            log.warning("[voice] greet   cache %s unreadable: %r", self.path, e)
            return []
        return [x for x in d.get("lines") or [] if isinstance(x, str) and x] if d.get("key") == key else []

    def add(self, key: str, line: str, model_id: str = "", keep: int = VARIANTS) -> None:
        with self._lock:
            lines = self.lines(key)
            if line in lines:
                return
            lines = (lines + [line])[-keep:]
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps({"key": key, "model": model_id, "lines": lines}, indent=1))
                os.replace(tmp, self.path)
            except Exception as e:  # noqa: BLE001
                log.warning("[voice] greet   cache %s not saved: %r", self.path, e)


def openai_chat(url: str, model: str, extra: Optional[dict] = None, timeout: float = BUDGET_S,
                temperature: float = 0.9, max_tokens: int = 48) -> Chat:
    """messages -> the reply's text, from an OpenAI-style server (Edge-LLM, llama.cpp). ``extra``: the
    candidate's request fields (Edge-LLM: thinking off; a None value drops a field)."""

    def chat(messages: List[dict]) -> str:
        body = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens,
                "stream": False, **(extra or {})}
        body = {k: v for k, v in body.items() if v is not None}
        req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out = json.load(r)
        return out["choices"][0]["message"].get("content") or ""
    return chat


def session_llm(brain: str, decider_url: Optional[str] = None, llm_url: Optional[str] = None,
                llm_model: Optional[str] = None) -> Tuple[Optional[Chat], str]:
    """The session's own LLM for the greeting -> (chat, model id), (None, "") for the echo brain:
    the tool brain's decider (Gemma on Edge-LLM) or the chat brain's server (configs/models.yaml)."""
    from roplay.models import spec

    if brain == "tools":
        sp, url, model = spec("decider"), decider_url, None
    elif brain == "llm":
        sp, url, model = spec("llm_chat"), llm_url, llm_model
    else:
        return None, ""
    url = url or sp.chat_url
    model = model or sp.get("served_name") or sp.name
    if not url:
        return None, ""
    return openai_chat(url, model, dict(sp.get("extra") or {})), f"{sp.name}:{model}@{url}"


class GreetingJob:
    """One session's greeting. ``start()`` runs the LLM (or the cache) on its own thread; ``line()``
    waits for it at most what is left of ``budget_s`` since the start -> (text, source), the
    fallbacks when the LLM's line isn't there in time or isn't good."""

    def __init__(self, scenario, persona, chat: Optional[Chat] = None, model_id: str = "",
                 cache: Optional[GreetCache] = None, budget_s: float = BUDGET_S, rng: random.Random = random,
                 always: bool = False, others: Iterable = (), role=None):
        self.sc, self.persona, self.chat, self.model_id = scenario, persona, chat, model_id
        self.role = role if role is not None else (scenario.job if scenario is not None else None)
        self.budget_s, self.rng, self.always = budget_s, rng, always
        self.on = (persona is None or persona.behaviour.greets_first or always)
        self.writes = scenario is not None and persona is not None and self.on
        self.key = inputs_key(scenario, persona, model_id) if self.writes else ""
        self.cache = cache if cache is not None or not self.writes else \
            GreetCache(scenario.scenario_id, persona.persona_id)
        self.foreign = foreign_words(scenario, others) if self.writes else set()
        self.t0: Optional[float] = None
        self._done = threading.Event()
        self._result: Optional[Tuple[str, str]] = None
        self._cached: List[str] = []

    def start(self) -> "GreetingJob":
        self.t0 = time.time()
        if not self.writes:
            self._done.set()
            return self
        threading.Thread(target=self._work, daemon=True, name="greeting").start()
        return self

    def _work(self) -> None:
        try:
            self._cached = self.cache.lines(self.key)
            if len(self._cached) >= VARIANTS or self.chat is None:
                if self._cached:
                    self._result = (self.rng.choice(self._cached), "cache")
                return
            t0 = time.time()
            try:
                raw = self.chat(build_messages(self.sc, self.persona))
            except Exception as e:  # noqa: BLE001 -- the fallbacks say something anyway
                log.warning("[voice] greet   llm gave no line after %.1f s (%s): fallback", time.time() - t0,
                            f"{type(e).__name__}: {e}"[:200])
                raw = None
            if raw is not None:
                line = clean(raw)
                why = check(line, self.sc, self.foreign)
                if why:
                    log.warning("[voice] greet   llm line not used (%s), fallback: %r", why, raw[:200])
                else:
                    log.info("[voice] greet   llm wrote %r in %.1f s (%s)", line, time.time() - t0, self.model_id)
                    self.cache.add(self.key, line, self.model_id)
                    self._result = (line, "llm")
                    return
            if self._cached:
                self._result = (self.rng.choice(self._cached), "cache")
        except Exception:  # noqa: BLE001 -- a greeting must never break a session
            log.exception("[voice] greet   job failed")
        finally:
            self._done.set()

    def line(self) -> Tuple[str, str]:
        """-> (text, source): llm / cache, else scenario / persona (persona_live.greet_line); ("", "off")
        when the persona doesn't greet first."""
        if not self.on:
            return "", "off"
        if self.t0 is not None and not self._done.wait(max(0.0, self.budget_s - (time.time() - self.t0))):
            log.warning("[voice] greet   llm timed out (%.1f s budget): fallback", self.budget_s)
        res = self._result
        if res is None and self._cached:  # timed out after the cache was read
            res = (self.rng.choice(self._cached), "cache")
        if res is not None:
            return res
        return fallback_line(self.persona, self.role, self.rng, self.always)


def fallback_line(persona, role, rng: random.Random = random, always: bool = False) -> Tuple[str, str]:
    """The fixed greeting: the scenario's, else one of the persona's greet lines -> (text, source)."""
    from roplay.voice.persona_live import greet_line

    text = greet_line(persona, role, rng, always=always)
    if not text:
        return "", "off" if persona is not None and not persona.behaviour.greets_first and not always else "none"
    return text, "scenario" if (getattr(role, "greeting", "") or "").strip() == text else "persona"


def start_greeting(scenario_id: str, persona, brain: str, *, decider_url: Optional[str] = None,
                   llm_url: Optional[str] = None, llm_model: Optional[str] = None,
                   always: bool = False) -> GreetingJob:
    """The session's greeting job, started: the scenario by id, the other scenarios (for the check),
    the session's LLM. Never raises: a scenario that doesn't load leaves the fixed greeting."""
    sc, others, role = None, [], None
    try:
        from roplay.scenario import load_all, load_scenario

        sc = load_scenario(scenario_id)
        role = sc.job
        try:
            others = list(load_all().values())
        except Exception as e:  # noqa: BLE001 -- only the other-job check is lost
            log.warning("[voice] greet   other scenarios not loaded: %r", e)
    except Exception as e:  # noqa: BLE001
        log.warning("[voice] greet   scenario %s not loaded (%r): the fixed greeting", scenario_id, e)
    chat, model_id = None, ""
    try:
        chat, model_id = session_llm(brain, decider_url, llm_url, llm_model)
    except Exception as e:  # noqa: BLE001
        log.warning("[voice] greet   no LLM for the greeting: %r", e)
    if role is None:
        try:
            from roplay.role import load_role

            role = load_role(scenario_id)
        except Exception:  # noqa: BLE001
            role = None
    return GreetingJob(sc, persona, chat, model_id, always=always, others=others, role=role).start()


def greet_log(text: str, source: str) -> None:
    """The line the console's voicelog reads (event "greet")."""
    log.info("[voice] greet   %r (source=%s)", text, source)
