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
_GEMMA_MARK = re.compile(r"<\|?(?:channel|turn)\|?>")
# A tool call written as plain text on its own line: order(items="towel") / fetch(item=fries)
_TEXT_CALL = re.compile(r"(?:^|\n)\s*`?([a-z_]+)\(([^()\n]*)\)`?\s*(?=\n|$)")
_TEXT_ARG = re.compile(r"""(\w+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^,]*))""")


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
    return _GEMMA_MARK.sub("", text)


def parse_message(msg: dict, tool_names: Iterable[str] = ()) -> Decision:
    """An OpenAI-style assistant message -> Decision. Takes the first tool call; also accepts a
    tool call written into the text as <tool_call>{...}</tool_call> (Qwen's own format, when the
    server doesn't convert it), as Gemma 4's <|tool_call>call:name{k:<|"|>v<|"|>}<tool_call|>, or
    -- for one of `tool_names` only -- as a plain line like order(items="towel")."""
    text = _clean(msg.get("content") or "").strip()
    calls = msg.get("tool_calls") or []
    name, args = None, {}
    if calls:
        fn = calls[0].get("function", {})
        name = fn.get("name")
        a = fn.get("arguments") or {}
        args = json.loads(a) if isinstance(a, str) and a.strip() else (a if isinstance(a, dict) else {})
    else:
        m = _TOOL_TAG.search(text)
        if m:
            try:
                d = json.loads(m.group(1))
                name, args = d.get("name"), d.get("arguments") or {}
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
            args = {k: next(v for v in (q, q2, b.strip()) if v is not None) for k, q, q2, b in _TEXT_ARG.findall(t.group(2))}
            text = (text[:t.start()] + text[t.end():]).strip()
    return Decision(say=text, tool=name, args={k: str(v) for k, v in (args or {}).items()})


_TAG_STARTS = ("<tool_call>", "<think>", "<|tool_call>", "<|channel>", "<channel|>", "<turn|>")


def spoken_part(content: str, final: bool = False) -> str:
    """The part of a reply being streamed that is safe to speak so far: <think> blocks dropped,
    cut where a tool call written into the text starts, and (until ``final``) a trailing "<..."
    that may still become one of those tags held back."""
    text = _clean(content, final)
    t = re.search(r"(?:^|\n)\s*`?[a-z_]+\(", text)  # a tool call written as a plain line starts
    if t:
        text = text[:t.start()]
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

    def stream(self, messages: List[dict], tools: List[dict], max_sentences: int = 3,
               soft_chars: int = 160) -> DecisionStream:
        """Same request with ``stream: true``; see the module docstring."""
        body = {"model": self.model, "messages": messages, "tools": tools, "tool_choice": "auto",
                "temperature": self.temperature, "max_tokens": self.max_tokens, "stream": True,
                "stream_options": {"include_usage": True}, "cache_prompt": True, **({"stop": self.stop} if self.stop else {}), **self.extra}
        body = {k: v for k, v in body.items() if v is not None}  # extra {"cache_prompt": null} drops a field
        req = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        t0 = time.time()
        r = urllib.request.urlopen(req, timeout=self.timeout)
        return DecisionStream(sse_chunks(r), max_sentences, soft_chars, t0=t0, close=r.close, tool_names=_names(tools))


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

    def stream(self, messages: List[dict], tools: List[dict], max_sentences: int = 3,
               soft_chars: int = 160) -> DecisionStream:
        d = self.decide(messages, tools)
        call = [{"index": 0, "function": {"name": d.tool, "arguments": json.dumps(d.args)}}] if d.tool else []
        return DecisionStream([{"choices": [{"delta": {"content": d.say, "tool_calls": call}}]}], max_sentences, soft_chars)
