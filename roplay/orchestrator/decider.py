"""The decider: one LLM call per step returns what to say and at most one tool call.

`OpenAIDecider` talks to any local OpenAI-style chat server with function calling: on the robot,
TensorRT Edge-LLM on the Thor (:18090, Gemma 4 26B-A4B NVFP4 -- configs/models.yaml's `decider`;
edgellm_llm.sh); any other server that speaks /v1/chat/completions works too (vLLM, llama.cpp).
Stdlib only. `ScriptedDecider` replays fixed decisions for tests and for the twin's scripted runs.

`decide()` waits for the whole answer. `stream()` is for the voice: iterate it for the spoken
reply as the model writes it (so TTS starts on the first phrase, not after the tool call), then
read `.decision` for the tool call. Only the spoken part is capped (3 sentences / 160 chars by
default); the stream keeps reading after the cap so the tool call still arrives. The model has to
write its reply before the tool call for this to help; Qwen does by default.
"""

from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Protocol, Sequence, Tuple, Union

from roplay.models.dialects import Dialect, dialect as get_dialect, offered


@dataclass
class Decision:
    say: str = ""
    tool: Optional[str] = None
    args: Dict[str, str] = field(default_factory=dict)
    latency_s: float = 0.0
    first_say_s: float = 0.0  # stream(): time to the first spoken piece (0 = nothing spoken)
    raw: dict = field(default_factory=dict)
    # every tool call in the reply, in order, as (name, args); ``tool``/``args`` is the first. A model
    # may say its line AND call a body clip and a real tool in one reply (12-08: say + act).
    calls: List[Tuple[str, Dict[str, str]]] = field(default_factory=list)


class Decider(Protocol):
    def decide(self, messages: List[dict], tools: List[dict]) -> Decision: ...


def parse_message(msg: dict, tool_names: Iterable[str] = (), dialect=None) -> Decision:
    """An OpenAI-style assistant message -> Decision, parsed by the brain model's dialect
    (roplay.models.dialects; default "auto": every format the decider knows, tried in turn)."""
    return get_dialect(dialect).parse_message(msg, tool_names)


def spoken_part(content: str, final: bool = False, dialect=None, tool_names: Iterable[str] = ()) -> str:
    """The part of a reply being streamed that is safe to speak so far (the dialect's)."""
    return get_dialect(dialect).spoken_part(content, final, tool_names)


def sse_chunks(lines: Iterable[bytes]) -> Iterator[dict]:
    """OpenAI-style server-sent events -> chunk dicts."""
    for raw in lines:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        try:
            yield json.loads(data)
        except ValueError:
            continue


class DecisionStream:
    """Iterate for the spoken reply, piece by piece as it arrives (capped); ``decision`` is set
    once the iteration ends (None if the caller stopped early, e.g. the customer cut in)."""

    def __init__(self, chunks: Iterable[dict], max_sentences: int = 3, soft_chars: int = 160,
                 t0: Optional[float] = None, close: Optional[Callable[[], None]] = None,
                 tool_names: Iterable[str] = (), dialect: Union[str, Dialect, None] = None):
        self.chunks, self.max_sentences, self.soft_chars = chunks, max_sentences, soft_chars
        self.tool_names = offered(tool_names)  # {name: parameters}: what the speech rule may run
        self.dialect = get_dialect(dialect)
        self.t0 = time.time() if t0 is None else t0
        self._close = close
        self.decision: Optional[Decision] = None

    def __iter__(self) -> Iterator[str]:
        from roplay.voice.loop import reply_cut  # light: stdlib + voice types

        content, said, capped, first = "", "", False, 0.0
        calls: Dict[int, List[str]] = {}
        usage: dict = {}
        try:
            for chunk in self.chunks:
                usage = chunk.get("usage") or usage
                for ch in chunk.get("choices") or []:
                    delta = ch.get("delta") or {}
                    content += delta.get("content") or ""
                    for tc in delta.get("tool_calls") or []:
                        slot = calls.setdefault(tc.get("index", 0), ["", ""])
                        fn = tc.get("function") or {}
                        slot[0] += fn.get("name") or ""
                        a = fn.get("arguments") or ""
                        slot[1] += a if isinstance(a, str) else json.dumps(a)
                if capped:
                    continue
                new = self.dialect.spoken_part(content, tool_names=self.tool_names)[len(said):]
                if not new:
                    continue
                keep = reply_cut(said, new, self.max_sentences, self.soft_chars) if self.max_sentences else len(new)
                capped = keep < len(new)
                if new[:keep]:
                    first = first or time.time() - self.t0
                    said += new[:keep]
                    yield new[:keep]
            if not capped:
                rest = self.dialect.spoken_part(content, final=True, tool_names=self.tool_names)[len(said):].rstrip()
                if rest:
                    first = first or time.time() - self.t0
                    said += rest
                    yield rest
        finally:
            if self._close:
                self._close()
        msg = {"content": content,
               "tool_calls": [{"function": {"name": n, "arguments": a}} for _, (n, a) in sorted(calls.items()) if n]}
        d = self.dialect.parse_message(msg, self.tool_names)
        d.say, d.first_say_s, d.latency_s = said.strip(), first, time.time() - self.t0
        d.raw = {"usage": usage, "content": content}
        self.decision = d


def _recorded(chunks: Iterable[dict], on_reply: Callable[[dict], None]) -> Iterator[dict]:
    got: List[dict] = []
    try:
        for c in chunks:
            got.append(c)
            yield c
    finally:
        on_reply({"chunks": got})


def _names(tools: List[dict]) -> Dict[str, Optional[dict]]:
    """The request's tools as {name: parameters} (the speech rule checks a call written in the text against them)."""
    return offered(tools)


class OpenAIDecider:
    def __init__(self, url: str = "http://127.0.0.1:11434/v1/chat/completions", model: str = "qwen3.5:4b",
                 temperature: float = 0.2, max_tokens: int = 200, timeout: float = 60.0, extra: Optional[dict] = None,
                 dialect: Union[str, Dialect, None] = None):
        self.url, self.model = url, model
        self.temperature, self.max_tokens, self.timeout = temperature, max_tokens, timeout
        self.dialect = get_dialect(dialect)  # how this model writes replies (roplay.models.dialects)
        self.extra = {**self.dialect.extra, **(extra or {})}  # the caller's / yaml's extra wins
        self.stop: List[str] = []  # stop strings (the brain sets "<Who>:" so the model can't write the other side)
        # gets every raw reply: {"message": ...} (decide) or {"chunks": [...]} (stream) -- the bake-off's
        # --capture, the corpus for a dialect check (roplay.models.dialect_check)
        self.on_reply: Optional[Callable[[dict], None]] = None

    def decide(self, messages: List[dict], tools: List[dict]) -> Decision:
        body = {"model": self.model, "messages": messages, "tools": tools, "tool_choice": "auto",
                "temperature": self.temperature, "max_tokens": self.max_tokens, "stream": False,
                "cache_prompt": True, **({"stop": self.stop} if self.stop else {}), **self.extra}
        body = {k: v for k, v in body.items() if v is not None}  # extra {"cache_prompt": null} drops a field
        req = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            out = json.load(r)
        if self.on_reply:
            self.on_reply({"message": out["choices"][0]["message"]})
        d = self.dialect.parse_message(out["choices"][0]["message"], _names(tools))
        d.latency_s = time.time() - t0
        d.raw = out.get("usage", {})
        return d

    def open_chunks(self, messages: List[dict], tools: List[dict]):
        """Send the streamed request: (chunk iterator, close)."""
        body = {"model": self.model, "messages": messages, "tools": tools, "tool_choice": "auto",
                "temperature": self.temperature, "max_tokens": self.max_tokens, "stream": True,
                "stream_options": {"include_usage": True}, "cache_prompt": True, **({"stop": self.stop} if self.stop else {}), **self.extra}
        body = {k: v for k, v in body.items() if v is not None}  # extra {"cache_prompt": null} drops a field
        req = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        r = urllib.request.urlopen(req, timeout=self.timeout)
        return (sse_chunks(r) if self.on_reply is None else _recorded(sse_chunks(r), self.on_reply)), r.close

    def stream(self, messages: List[dict], tools: List[dict], max_sentences: int = 3,
               soft_chars: int = 160) -> DecisionStream:
        """Same request with ``stream: true``; see the module docstring."""
        t0 = time.time()
        chunks, close = self.open_chunks(messages, tools)
        return DecisionStream(chunks, max_sentences, soft_chars, t0=t0, close=close, tool_names=_names(tools),
                              dialect=self.dialect)


class _Pending:
    """A streamed request read in the background into a buffer, until taken over or cancelled."""

    def __init__(self, key: str, opener: Callable[[], tuple], tool_names: Iterable[str] = ()):
        import threading

        self.key, self.chunks, self.done, self.cancelled = key, [], False, False
        self.tool_names = offered(tool_names)
        self.t0 = time.time()
        self.t_first: Optional[float] = None
        self._cv = threading.Condition()
        self._close: Optional[Callable[[], None]] = None
        threading.Thread(target=self._read, args=(opener,), daemon=True, name="prefetch").start()

    def _read(self, opener) -> None:
        try:
            it, close = opener()
            with self._cv:
                self._close = close
                if self.cancelled:
                    close()
                    return
            for c in it:
                with self._cv:
                    if self.cancelled:
                        break
                    self.t_first = self.t_first or time.time()
                    self.chunks.append(c)
                    self._cv.notify_all()
        except Exception:  # noqa: BLE001 -- a failed prefetch is just not taken over
            pass
        finally:
            with self._cv:
                self.done = True
                self._cv.notify_all()

    def wait(self, timeout_s: float) -> bool:
        """Wait until the reply is complete (True) or cancelled / `timeout_s` passed (False)."""
        t_end = time.time() + timeout_s
        with self._cv:
            while not self.done and not self.cancelled and time.time() < t_end:
                self._cv.wait(min(0.1, max(0.0, t_end - time.time())))
            return self.done and not self.cancelled

    def cancel(self) -> None:
        with self._cv:
            self.cancelled = True
            close = self._close
            self._cv.notify_all()
        if close is not None:
            try:
                close()  # the server stops generating
            except Exception:  # noqa: BLE001
                pass

    def __iter__(self) -> Iterator[dict]:
        i = 0
        while True:
            with self._cv:
                while i >= len(self.chunks) and not self.done and not self.cancelled:
                    self._cv.wait(0.5)
                if i < len(self.chunks):
                    c = self.chunks[i]
                elif self.done or self.cancelled:
                    return
            i += 1
            yield c


class PrefetchDecider:
    """Wraps a streaming decider so a request can start before it is needed: ``prefetch(messages,
    tools)`` sends it now (e.g. on the customer's words so far, while the end of their turn is still
    being confirmed); a later ``stream()`` with exactly the same messages and tools takes it over,
    with whatever the model already wrote; anything else cancels it and asks afresh. Nothing is
    acted on until ``stream()`` is called, so a wrong guess costs GPU time, never an action."""

    def __init__(self, inner):
        self.inner = inner
        self._pending: Optional[_Pending] = None
        self.hits = self.misses = 0
        self.last_gain_s = 0.0  # how long the last taken-over request had been running (caller resets)

    @property
    def stop(self):
        return getattr(self.inner, "stop", [])

    @stop.setter
    def stop(self, v) -> None:
        self.inner.stop = v

    @staticmethod
    def _key(messages, tools) -> str:
        return json.dumps([messages, tools], sort_keys=True)

    def decide(self, messages: List[dict], tools: List[dict]) -> Decision:
        return self.inner.decide(messages, tools)

    def prefetch(self, messages: List[dict], tools: List[dict]) -> None:
        key = self._key(messages, tools)
        if self._pending is not None:
            if self._pending.key == key and not self._pending.cancelled:
                return
            self._pending.cancel()
        self._pending = _Pending(key, lambda: self.inner.open_chunks(messages, tools), _names(tools))

    def peek(self, timeout_s: float = 3.0) -> Optional[Decision]:
        """What the prefetched request decided, once its reply is complete (waits up to `timeout_s`);
        None: nothing prefetched, still writing, or cancelled. A look, not a take-over: the request stays
        pending for ``stream()``. For work worth starting early on a guess that costs no action (the
        eyes' look at the table for the item the person named: roplay.voice.table_live.prelook)."""
        p = self._pending
        if p is None or not p.wait(timeout_s):
            return None
        ds = DecisionStream(iter(list(p.chunks)), tool_names=p.tool_names, dialect=getattr(self.inner, "dialect", None))
        for _ in ds:
            pass
        return ds.decision

    def cancel(self) -> None:
        """Drop the prefetched request (the line it guessed turned out different)."""
        if self._pending is not None:
            self.misses += 1
            self._pending.cancel()
            self._pending = None

    def stream(self, messages: List[dict], tools: List[dict], max_sentences: int = 3,
               soft_chars: int = 160) -> DecisionStream:
        p, self._pending = self._pending, None
        if p is not None and p.key == self._key(messages, tools) and not p.cancelled:
            self.hits += 1
            self.last_gain_s = time.time() - p.t0
            return DecisionStream(iter(p), max_sentences, soft_chars, t0=time.time(), close=p.cancel,
                                  tool_names=_names(tools), dialect=getattr(self.inner, "dialect", None))
        if p is not None:
            self.misses += 1
            p.cancel()
        return self.inner.stream(messages, tools, max_sentences, soft_chars)


class ScriptedDecider:
    """Fixed decisions in order (tests, scripted twin runs); or a function of the messages."""

    def __init__(self, script: Union[Sequence[Decision], Callable[[List[dict]], Decision]]):
        self.script = script
        self.i = 0

    def decide(self, messages: List[dict], tools: List[dict]) -> Decision:
        if callable(self.script):
            return self.script(messages)
        if self.i >= len(self.script):
            return Decision()
        d = self.script[self.i]
        self.i += 1
        return d

    def open_chunks(self, messages: List[dict], tools: List[dict]):
        d = self.decide(messages, tools)
        calls = d.calls or ([(d.tool, d.args)] if d.tool else [])
        call = [{"index": i, "function": {"name": n, "arguments": json.dumps(a)}} for i, (n, a) in enumerate(calls)]
        return iter([{"choices": [{"delta": {"content": d.say, "tool_calls": call}}]}]), lambda: None

    def stream(self, messages: List[dict], tools: List[dict], max_sentences: int = 3,
               soft_chars: int = 160) -> DecisionStream:
        chunks, _ = self.open_chunks(messages, tools)
        return DecisionStream(list(chunks), max_sentences, soft_chars, tool_names=_names(tools))
