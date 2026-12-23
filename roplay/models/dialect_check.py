"""Is a brain dialect a safe swap? Replays raw replies through two parsers and lists every reply where
the decision (say, tool, args) or the streamed spoken pieces differ, byte for byte.

    python -m roplay.models.dialect_check --dialect gemma4 --family gemma           # stored corpus
    python -m roplay.models.dialect_check --dialect gemma4 --captures out/bakeoff/x.replies.jsonl

The corpus: every reply text the bake-off logs keep (results/bakeoff/*.json -- they store the parsed
say/said text, which in early rounds still carried the model's leaked markup, not the raw reply),
the same texts rebuilt with each model family's own tool-call formats around them, and hand-made
cases for every regex branch. `--captures` adds real raw replies recorded by
`scripts/bakeoff.py --capture` (one JSON object per line: {"message": {...}} or {"chunks": [...]}).
A new model's gate: capture its bake-off on the Thor, then this check on the captures must print
0 differences for its dialect against "auto" (docs/research/landscape/modular_brain.md,
"Adding a new brain model").
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[2]
BAKEOFF = REPO / "results" / "bakeoff"

# the bake-off's and the jobs' tools, plus a few names the tests use
TOOL_NAMES = ("order", "fetch", "place", "pick", "hand_over", "act", "wave", "look", "discard", "say", "restock",
              "wipe", "stop", "wait", "check", "clean", "serve", "load", "unload", "fold", "sort", "move", "open")

Reply = Tuple[str, dict]  # (family: "gemma" | "qwen" | "any", OpenAI-style message or {"chunks": [...]})


def family_of(label: str) -> str:
    s = label.lower()
    return "gemma" if "gemma" in s else "qwen" if "qwen" in s else "other"


def _call_parts(c: str) -> Optional[Tuple[str, Dict[str, str]]]:
    """'place(item=fry_carton_0, where=tray) -> done' -> ('place', {'item': ..., 'where': ...})."""
    m = re.match(r"([a-z_]+)\((.*)\)(?:\s*->.*)?$", c.strip(), re.S)
    if not m:
        return None
    parts = re.split(r",\s*(?=\w+=)", m.group(2)) if m.group(2) else []
    args = {}
    for p in parts:
        k, _, v = p.partition("=")
        if k.strip():
            args[k.strip()] = v.strip()
    return m.group(1), args


def _gemma_call(name: str, args: Dict[str, str]) -> str:
    return "<|tool_call>call:" + name + "{" + ",".join(f'{k}:<|"|>{v}<|"|>' for k, v in args.items()) + "}<tool_call|>"


def _qwen_call(name: str, args: Dict[str, str]) -> str:
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}) + "\n</tool_call>"


def _line_call(name: str, args: Dict[str, str], i: int) -> str:
    if i % 2:
        return "`" + name + "{" + ", ".join(f"{k}: '{v}'" for k, v in args.items()) + "}`"
    return name + "(" + ", ".join(f'{k}="{v}"' for k, v in args.items()) + ")"


def bakeoff_corpus(root: Path = BAKEOFF) -> List[Reply]:
    """Every distinct reply text in the stored bake-off runs, as is and with its family's calls."""
    texts: Dict[str, Dict[str, None]] = {}
    calls: Dict[str, Dict[str, None]] = {}
    for f in sorted(root.glob("**/*.json")):
        fam = family_of(f.name)
        try:
            d = json.loads(f.read_text())
        except ValueError:
            continue
        for v in (d.values() if isinstance(d, dict) else ()):
            for r in (v if isinstance(v, list) else ()):
                if not isinstance(r, dict):
                    continue
                for s in ([r["say"]] if isinstance(r.get("say"), str) else []) + [s for s in r.get("said") or [] if isinstance(s, str)]:
                    texts.setdefault(fam, {})[s] = None
                for c in ([r["got"]] if isinstance(r.get("got"), str) else []) + [c for c in r.get("calls") or [] if isinstance(c, str)]:
                    calls.setdefault(fam, {})[c] = None
    out: List[Reply] = []
    for fam, ts in texts.items():
        cs = [p for p in map(_call_parts, calls.get(fam, {})) if p]
        for i, t in enumerate(ts):
            out.append((fam, {"content": t}))
            if not cs:
                continue
            name, args = cs[i % len(cs)]
            out.append((fam, {"content": t, "tool_calls": [{"function": {"name": name, "arguments": json.dumps(args)}}]}))
            out.append((fam, {"content": t + "\n\n" + _line_call(name, args, i)}))
            if fam == "gemma":
                pre = ("", "thought\n<channel|>", "<|channel>thought\n<channel|>")[i % 3]
                out.append((fam, {"content": pre + t + " " + _gemma_call(name, args) + ("<turn|>" if i % 2 else "")}))
            elif fam == "qwen":
                pre = ("", "<think>\n\n</think>\n\n")[i % 2]
                out.append((fam, {"content": pre + t + "\n" + _qwen_call(name, args)}))
    return out


# Hand-made replies: the brain tests' cases and every regex branch (both families' markup).
_ANY = [
    "", "Hi!", "On it!", "I thought so.", "I thought so too.", "I'll call: no, wait.", "1 < 2", "a <b> c",
    "Fine.\n\n`act", "Fine.\n\n`", "Sure.\n`order", "Okay.\norder(items='can')", 'Ok.\norder(items="towel", n=2)',
    "Ok.\norder(items=towel, fries)", 'Not the sneakers.\nwash(items="x")', 'Not on the list.\n\n`act(clip="arms_crossed_glare")`',
    "Fine.\n\n`act{clip: 'slouched_idle'}`", 'Sure.\nfetch{item: "burger"}', "Hmm.\nunknown_tool{a: b}",
    "Ok.\norder()", "Ok.\nact{}", "Text (with parens) inline.", "Two lines.\nSecond line here.",
    "Café — ñ unicode ✓.", "One. Two. Three. Four. Five.", "x" * 300, "Sure.\n  `fetch(item=fries)`  \nAnd more.",
    "I don't see a banana.\n<eos>", "Done.</s>", "<bos>Hello<pad>", "Ok<end_of_turn>", "<start_of_turn>model\nHi",
    # the speech rule's (12-11): a call written after the line, the name left alone, a code block, prose with brackets
    "Hi! `act(clip='wave')`", "Hi `act(clip='wave')` there.", "...today!\n\nact", "Sure.\n```json\n{\"a\": 1}\n```",
    "I'll act fast (promise)", "Use `print(x)` here.", "Fine.\n\n`act(clip='apo", "Use the `fetch` routine.",
]
_GEMMA = [
    "thought\n<channel|>Fine. One towel.<turn|>", "<|channel>thought\nhmm<channel|>Sure.",
    'Not the sneakers.\n\norder(items="towel")<turn|>', "I don't see a banana.\n\nthought", "thought", "thou", "t",
    "thought\n", "thought\n<channel|>Fine, one", "<|channel>", "<|channel>thought", "<|channel>thought\nlong thinking",
    'Sure thing! <|tool_call>call:place{item:<|"|>fry_carton_0<|"|>,where:<|"|>tray<|"|>}<tool_call|>',
    "<|tool_call>call:hand_over{}<tool_call|>", "Here. <|tool_c", "Here. <|tool_call>call:x{}",
    'Coming right up! <|tool_call>call:order{items:<|"|>burger<|"|>}<tool_call|>call:fetch{item:<|"|>burger<|"|>}<tool_call|>',
    'call:fetch{item:<|"|>burger<|"|>}<tool_call|>', "<|tool_call>call:order{items:burger, n: 2}<tool_call|>",
    "<|tool_call>call:order{items:<|\"|>a, b<|\"|>,n:2}<tool_call|><|tool_response>response:order{ok}",
    "Sure <|tool_call>call:order{items:", "Okay.<|tool_response>junk", "Hi<tool_call|>", "Fine.<turn|>ignored after",
    "<channel|>Whatever.", "<|turn>model\nHi", "Done.<|channel>", 'Say <|"|>quoted<|"|>', "Hi <|", "Hi <|\"", "Hi <tu",
    "Hi <chan", "Hi <channel|", "  thought  \nHello", "Ok.\n thought \nNext.", "thoughtful words", "the thought\nHi",
]
_QWEN = [
    "<think>hmm</think>Hi!", 'Sure.<tool_call>{"name": "order", "arguments": {"items": "soda"}}</tool_call>',
    'Sure.<tool_call>{"name": "order", "arguments": {"items": "soda"}</tool_call>',  # bad JSON
    '<tool_call>{"name": "wave"}</tool_call>', '<tool_call>{"name": "wave", "arguments": null}</tool_call>',
    "<think>\nlong\n</think>\n\nOkay.\n<tool_call>\n{\"name\": \"fetch\", \"arguments\": {\"item\": \"fries\"}}\n</tool_call>",
    "Sure.<tool", "Sure.<thi", "Sure.<think>unclosed", "Hi <t", "Hi <tool_call", "Next order?\n</think>\n\nNext order?",
    'A.<tool_call>{"name": "a", "arguments": {}}</tool_call> B.<tool_call>{"name": "b", "arguments": {}}</tool_call>',
    'Ok. <tool_call>{"name": "order", "arguments": {"items": "x", "n": 2}}</tool_call>\norder(items="y")',
]
_NATIVE = [
    {"content": "On it!", "tool_calls": [{"function": {"name": "order", "arguments": '{"items": "burger"}'}}]},
    {"content": None, "tool_calls": [{"function": {"name": "hand_over", "arguments": ""}}]},
    {"content": "Here.", "tool_calls": [{"function": {"name": "place", "arguments": {"item": "x", "where": "tray"}}}]},
    {"content": "Ok.", "tool_calls": [{"function": {"name": "a", "arguments": "{}"}}, {"function": {"name": "b"}}]},
    {"tool_calls": []}, {},
]
_NATIVE_GEMMA = [{"content": "thought\n<channel|>Sure.<turn|>", "tool_calls": [{"function": {"name": "order", "arguments": {"n": 3}}}]}]
_NATIVE_QWEN = [{"content": "<think>x</think>Ok.\nfetch{item: 'y'}", "tool_calls": [{"function": {"name": "order", "arguments": "{\"n\": 1}"}}]}]


def synthetic_corpus() -> List[Reply]:
    return ([("any", {"content": t}) for t in _ANY] + [("gemma", {"content": t}) for t in _GEMMA]
            + [("qwen", {"content": t}) for t in _QWEN] + [("any", m) for m in _NATIVE]
            + [("gemma", m) for m in _NATIVE_GEMMA] + [("qwen", m) for m in _NATIVE_QWEN])


def capture_corpus(path: Path, family: str = "any") -> List[Reply]:
    """Raw replies recorded by scripts/bakeoff.py --capture."""
    out = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out.append((r.get("family") or family, r.get("message") or {"chunks": r.get("chunks") or []}))
    return out


def corpus() -> List[Reply]:
    return bakeoff_corpus() + synthetic_corpus()


# -- comparing two parsers -------------------------------------------------------------------------

def _pieces(text: str, how) -> List[str]:
    if how == "whole":
        return [text]
    if how == "words":
        return re.findall(r"\s*\S+|\s+", text) or [text]
    return [text[i:i + how] for i in range(0, len(text), how)] or [""]


def chunk_streams(msg: dict, ways: Sequence = ("whole", 1, 3, 7, "words")) -> Iterator[List[dict]]:
    """A reply as streamed chunks, cut several ways (the tool calls, if any, in a last chunk)."""
    if "chunks" in msg:
        yield list(msg["chunks"])
        return
    tail = []
    for i, tc in enumerate(msg.get("tool_calls") or []):
        fn = dict(tc.get("function") or {})
        if not isinstance(fn.get("arguments", ""), str):
            fn["arguments"] = json.dumps(fn["arguments"])
        tail.append({"choices": [{"delta": {"tool_calls": [{"index": i, "function": fn}]}}]})
    for how in ways:
        yield [{"choices": [{"delta": {"content": p}}]} for p in _pieces(msg.get("content") or "", how)] + tail


def _stream_message(chunks: List[dict]) -> dict:
    """The whole message a list of chunks adds up to (as DecisionStream builds it)."""
    content, calls = "", {}
    for c in chunks:
        for ch in c.get("choices") or []:
            delta = ch.get("delta") or {}
            content += delta.get("content") or ""
            for tc in delta.get("tool_calls") or []:
                slot = calls.setdefault(tc.get("index", 0), ["", ""])
                fn = tc.get("function") or {}
                slot[0] += fn.get("name") or ""
                a = fn.get("arguments") or ""
                slot[1] += a if isinstance(a, str) else json.dumps(a)
    return {"content": content, "tool_calls": [{"function": {"name": n, "arguments": a}} for _, (n, a) in sorted(calls.items()) if n]}


def _outcome(parse: Callable, stream: Callable, msg: dict, names: Iterable[str], ways, pieces: bool = True) -> list:
    out = []
    whole = _stream_message(msg["chunks"]) if "chunks" in msg else msg
    for ns in ((), tuple(names)):
        try:
            d = parse(whole, ns)
            out.append(("parse", ns != (), d.say, d.tool, d.args))
        except Exception as e:  # noqa: BLE001 -- an error must match too
            out.append(("parse", ns != (), "error", type(e).__name__, str(e)))
    for chunks in chunk_streams(msg, ways):
        for cap in ((3, 160), (0, 160)):
            try:
                ds = stream(chunks, cap[0], cap[1], names)
                said = list(ds) if pieces else "".join(ds)
                d = ds.decision
                out.append(("stream", cap, said, d.say, d.tool, d.args))
            except Exception as e:  # noqa: BLE001
                out.append(("stream", cap, "error", type(e).__name__, str(e)))
    return out


def compare(a: Tuple[Callable, Callable], b: Tuple[Callable, Callable], replies: Iterable[Reply],
            names: Iterable[str] = TOOL_NAMES, ways: Sequence = ("whole", 1, 3, 7, "words"), pieces: bool = True,
            allow: Optional[Callable[[dict, tuple, tuple, list, list], bool]] = None) -> List[dict]:
    """Every reply where parser `a` and parser `b` disagree. A parser is (parse(msg, names) -> Decision,
    stream(chunks, max_sentences, soft_chars, names) -> DecisionStream). pieces=False: compare the
    spoken text a stream adds up to, not where it was cut into pieces. allow(msg, a's outcome, b's, all of a's,
    all of b's): a difference that is meant (tests/test_dialects.py: the old parser spoke code) -- not listed."""
    bad = []
    for fam, msg in replies:
        x, y = _outcome(*a, msg, names, ways, pieces), _outcome(*b, msg, names, ways, pieces)
        diff = [(p, q) for p, q in zip(x, y) if p != q and not (allow is not None and allow(msg, p, q, x, y))]
        if diff or len(x) != len(y):
            p, q = diff[0] if diff else (x, y)
            bad.append({"family": fam, "message": msg, "a": p, "b": q})
    return bad


def dialect_parser(d) -> Tuple[Callable, Callable]:
    from roplay.models.dialects import dialect
    from roplay.orchestrator.decider import DecisionStream

    d = dialect(d)
    return (lambda m, ns: d.parse_message(m, ns),
            lambda chunks, ms, sc, ns: DecisionStream(chunks, ms, sc, tool_names=ns, dialect=d))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dialect", required=True, help="the dialect to check against --against")
    ap.add_argument("--against", default="auto")
    ap.add_argument("--family", default=None, help="gemma | qwen | any: only the stored replies of this family")
    ap.add_argument("--captures", nargs="*", default=[], help="raw replies from scripts/bakeoff.py --capture")
    ap.add_argument("--no-stored", action="store_true", help="the captures only")
    ap.add_argument("--joined", action="store_true", help="streamed text may be cut into different pieces")
    a = ap.parse_args(argv)
    reps = [] if a.no_stored else [r for r in corpus() if a.family is None or r[0] in (a.family, "any")]
    for p in a.captures:
        reps += capture_corpus(Path(p), a.family or "any")
    bad = compare(dialect_parser(a.against), dialect_parser(a.dialect), reps, pieces=not a.joined)
    for b in bad[:20]:
        print(json.dumps(b, ensure_ascii=False)[:600])
    print(f"{len(reps)} replies, {len(bad)} differ ({a.dialect} vs {a.against})")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
