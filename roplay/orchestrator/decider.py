"""The decider: one LLM call per step returns what to say and at most one tool call.

`OpenAIDecider` talks to any local OpenAI-style chat server with function calling (llama.cpp
server on the Thor, Ollama on the Mac); stdlib only. `ScriptedDecider` replays fixed decisions
for tests and for the twin's scripted runs.

`decide()` waits for the whole answer. `stream()` is for the voice: iterate it for the spoken
reply as the model writes it (so TTS starts on the first phrase, not after the tool call), then
read `.decision` for the tool call. Only the spoken part is capped (3 sentences / 160 chars by
default); the stream keeps reading after the cap so the tool call still arrives. The model has to
write its reply before the tool call for this to help; Qwen does by default.
"""

from __future__ import annotations

import json
import re
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Protocol, Sequence, Union


@dataclass
class Decision:
    say: str = ""
    tool: Optional[str] = None
    args: Dict[str, str] = field(default_factory=dict)
    latency_s: float = 0.0
    first_say_s: float = 0.0  # stream(): time to the first spoken piece (0 = nothing spoken)
    raw: dict = field(default_factory=dict)


class Decider(Protocol):
    def decide(self, messages: List[dict], tools: List[dict]) -> Decision: ...


_TOOL_TAG = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
# Gemma 4's own format, when the server has no parser for it (TensorRT Edge-LLM):
#   <|tool_call>call:order{items:<|"|>1 burger<|"|>,n:2}<tool_call|>
_GEMMA_CALL = re.compile(r"<\|tool_call>\s*call:([\w.-]+)\s*\{(.*?)\}\s*<tool_call\|>", re.S)
_GEMMA_ARG = re.compile(r'(\w+)\s*:\s*(?:<\|"\|>(.*?)<\|"\|>|([^,}]*))', re.S)
_GEMMA_JUNK = re.compile(r"<\|tool_call>.*|<\|tool_response>.*|<tool_call\|>", re.S)
# Gemma 4 also leaks its chat markup through Edge-LLM: an (often empty) thinking channel even with
# thinking off -- "<|channel>thought\n...<channel|>" or just "thought\n<channel|>" -- and "<turn|>"
# at the end of its turn. Never speak any of it.
_GEMMA_THOUGHT = re.compile(r"(?:<\|channel>\s*thought\b|\A\s*thought\s*\n).*?<channel\|>", re.S)
_GEMMA_MARK = re.compile(r"<\|?(?:channel|turn)\|?>|<(?:eos|bos|pad|end_of_turn|start_of_turn)>|</s>")  # + end tokens
# A tool call written as plain text on its own line: order(items="towel") / fetch(item=fries)
_TEXT_CALL = re.compile(r"(?:^|\n)\s*`?([a-z_]+)\(([^()\n]*)\)`?\s*(?=\n|$)")
_TEXT_ARG = re.compile(r"""(\w+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^,]*))""")
# ... or brace style, often in backticks: `act{clip: 'slouched_idle'}` (Gemma, table job 2026-12-01)
_BRACE_CALL = re.compile(r"(?:^|\n)\s*`?([a-z_]+)\s*\{([^{}\n]*)\}`?\s*(?=\n|$)")
_BRACE_ARG = re.compile(r"""(\w+)\s*:\s*(?:"([^"]*)"|'([^']*)'|([^,}]*))""")
# what's left of a call cut off at the end ("Fine.\n\n`act"), and Gemma's bare thinking-channel word
# on a line of its own with no closing mark ("I don't see a banana.\n\nthought")
_STUB = re.compile(r"\n\s*`[a-z_]*\s*\Z")
_THOUGHT_LINE = re.compile(r"(?m)^[ \t]*thought[ \t]*$\n?")


def _clean(text: str, final: bool = True) -> str:
    """Model markup out of a reply: <think> blocks, Gemma's thinking channel and turn marks (the
    reply ends at <turn|>). While streaming (not final), an unclosed thinking block holds
    everything back."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = _GEMMA_THOUGHT.sub("", text)
    i = text.find("<turn|>")
    if i >= 0:
        text = text[:i]
    if not final and re.match(r"\s*(?:<\|channel>|thought\s*(?:\n|$)|t(?:h(?:o(?:u(?:g(?:h)?)?)?)?)?$)", text):
        return ""  # a thinking channel may be opening: wait for it to close
    return _THOUGHT_LINE.sub("", _GEMMA_MARK.sub("", text))


def parse_message(msg: dict, tool_names: Iterable[str] = ()) -> Decision:
    """An OpenAI-style assistant message -> Decision. Takes the first tool call; also accepts a
    tool call written into the text as <tool_call>{...}</tool_call> (Qwen's own format, when the
    server doesn't convert it), as Gemma 4's <|tool_call>call:name{k:<|"|>v<|"|>}<tool_call|>, or
    -- for one of `tool_names` only -- as a plain line like order(items="towel")."""
    text = _clean(msg.get("content") or "").strip()
    calls = msg.get("tool_calls") or []
    name, args = None, {}
    if calls:
        # the model's own output: arguments that aren't JSON, or aren't an object ('{"item": "burg', "burger",
        # [1]), go on as a call with none -- the toolbox answers "fetch needs 'item'" and the model tries
        # again. Raising here ended the turn (and the voice loop's reply) on one bad token.
        fn = calls[0].get("function") if isinstance(calls[0], dict) else None
        fn = fn if isinstance(fn, dict) else {}
        name = fn.get("name") if isinstance(fn.get("name"), str) else None
        a = fn.get("arguments") or {}
        if isinstance(a, str):
            try:
                a = json.loads(a) if a.strip() else {}
            except ValueError:
                a = {}
        args = a if isinstance(a, dict) else {}
    else:
        m = _TOOL_TAG.search(text)
        if m:
            try:
                d = json.loads(m.group(1))
                if isinstance(d, dict) and isinstance(d.get("name"), str):
                    name, args = d["name"], d.get("arguments") if isinstance(d.get("arguments"), dict) else {}
            except ValueError:
                pass
            text = _TOOL_TAG.sub("", text).strip()
        g = _GEMMA_CALL.search(text) if name is None else None
        if g:
            name = g.group(1)
            args = {k: (q if q is not None else b.strip()) for k, q, b in _GEMMA_ARG.findall(g.group(2))}
        text = _GEMMA_JUNK.sub("", text).strip()
        t = _TEXT_CALL.search(text) if name is None else None
        if t and t.group(1) in set(tool_names):
            name = t.group(1)
            args = {k: next((v for v in (q, q2, b.strip()) if v), "") for k, q, q2, b in _TEXT_ARG.findall(t.group(2))}
            text = (text[:t.start()] + text[t.end():]).strip()
        b = _BRACE_CALL.search(text) if name is None else None
        if b and b.group(1) in set(tool_names):
            name = b.group(1)
            args = {k: next((v for v in (q, q2, x.strip()) if v), "") for k, q, q2, x in _BRACE_ARG.findall(b.group(2))}
            text = (text[:b.start()] + text[b.end():]).strip()
    text = _STUB.sub("", _BRACE_CALL.sub("", text)).strip()  # never speak call syntax, known tool or not
    return Decision(say=text, tool=name, args={k: str(v) for k, v in (args or {}).items()})


_TAG_STARTS = ("<tool_call>", "<think>", "<|tool_call>", "<|channel>", "<channel|>", "<turn|>", "<tool_call|>",
               "<|tool_response>", '<|"|>')
# Gemma's call syntax with its opening tag already eaten (a second call in one reply, 12-02 capture):
# 'call:fetch{item:<|"|>burger<|"|>}<tool_call|>' must never be spoken
_BARE_GEMMA_CALL = re.compile(r"(?:^|(?<=\s))call:[\w.-]+\s*\{")


def spoken_part(content: str, final: bool = False) -> str:
    """The part of a reply being streamed that is safe to speak so far: <think> blocks dropped,
    cut where a tool call written into the text starts, and (until ``final``) a trailing "<..."
    that may still become one of those tags held back."""
    text = _clean(content, final)
    t = re.search(r"(?:^|\n)\s*(?:`|[a-z_]+\s*[({])", text)  # a tool call written as a plain line starts
    if t:
        text = text[:t.start()]
    g = _BARE_GEMMA_CALL.search(text)
    if g:
        text = text[:g.start()]
    for tag in _TAG_STARTS:
        i = text.find(tag)
        if i >= 0:
            text = text[:i]
    j = text.rfind("<")
    if not final and j >= 0 and any(t.startswith(text[j:]) for t in _TAG_STARTS):
        text = text[:j]
    return text.lstrip()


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
                 tool_names: Iterable[str] = ()):
        self.chunks, self.max_sentences, self.soft_chars = chunks, max_sentences, soft_chars
        self.tool_names = tuple(tool_names)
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
                new = spoken_part(content)[len(said):]
                if not new:
                    continue
                keep = reply_cut(said, new, self.max_sentences, self.soft_chars) if self.max_sentences else len(new)
                capped = keep < len(new)
                if new[:keep]:
                    first = first or time.time() - self.t0
                    said += new[:keep]
                    yield new[:keep]
            if not capped:
                rest = spoken_part(content, final=True)[len(said):].rstrip()
                if rest:
                    first = first or time.time() - self.t0
                    said += rest
                    yield rest
        finally:
            if self._close:
                self._close()
        msg = {"content": content,
               "tool_calls": [{"function": {"name": n, "arguments": a}} for _, (n, a) in sorted(calls.items()) if n]}
        d = parse_message(msg, self.tool_names)
        d.say, d.first_say_s, d.latency_s = said.strip(), first, time.time() - self.t0
        d.raw = {"usage": usage, "content": content}
        self.decision = d


def _names(tools: List[dict]) -> List[str]:
    return [t.get("function", {}).get("name", "") for t in tools or []]


class OpenAIDecider:
    def __init__(self, url: str = "http://127.0.0.1:11434/v1/chat/completions", model: str = "qwen3.5:4b",
                 temperature: float = 0.2, max_tokens: int = 200, timeout: float = 60.0, extra: Optional[dict] = None):
        self.url, self.model = url, model
        self.temperature, self.max_tokens, self.timeout = temperature, max_tokens, timeout
        self.extra = dict(extra or {})
        self.stop: List[str] = []  # stop strings (the brain sets "<Who>:" so the model can't write the other side)

    def decide(self, messages: List[dict], tools: List[dict]) -> Decision:
        body = {"model": self.model, "messages": messages, "tools": tools, "tool_choice": "auto",
                "temperature": self.temperature, "max_tokens": self.max_tokens, "stream": False,
                "cache_prompt": True, **({"stop": self.stop} if self.stop else {}), **self.extra}
        body = {k: v for k, v in body.items() if v is not None}  # extra {"cache_prompt": null} drops a field
        req = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            out = json.load(r)
        d = parse_message(out["choices"][0]["message"], _names(tools))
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
        return sse_chunks(r), r.close

    def stream(self, messages: List[dict], tools: List[dict], max_sentences: int = 3,
               soft_chars: int = 160) -> DecisionStream:
        """Same request with ``stream: true``; see the module docstring."""
        t0 = time.time()
        chunks, close = self.open_chunks(messages, tools)
        return DecisionStream(chunks, max_sentences, soft_chars, t0=t0, close=close, tool_names=_names(tools))


class _Pending:
    """A streamed request read in the background into a buffer, until taken over or cancelled."""

    def __init__(self, key: str, opener: Callable[[], tuple]):
        import threading

        self.key, self.chunks, self.done, self.cancelled = key, [], False, False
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
        self._pending = _Pending(key, lambda: self.inner.open_chunks(messages, tools))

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
                                  tool_names=_names(tools))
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
        call = [{"index": 0, "function": {"name": d.tool, "arguments": json.dumps(d.args)}}] if d.tool else []
        return iter([{"choices": [{"delta": {"content": d.say, "tool_calls": call}}]}]), lambda: None

    def stream(self, messages: List[dict], tools: List[dict], max_sentences: int = 3,
               soft_chars: int = 160) -> DecisionStream:
        chunks, _ = self.open_chunks(messages, tools)
        return DecisionStream(list(chunks), max_sentences, soft_chars)
