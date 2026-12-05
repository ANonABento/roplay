"""FROZEN copy of the reply parsing in roplay/orchestrator/decider.py before the brain dialects
(g2-runtime 630f94d): regexes, _clean, parse_message, spoken_part and DecisionStream, verbatim.
tests/test_dialects.py checks roplay.models.dialects against it -- do not edit."""
# flake8: noqa

from __future__ import annotations

import json
import re
import time
from typing import Callable, Dict, Iterable, Iterator, List, Optional

from roplay.orchestrator.decider import Decision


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
