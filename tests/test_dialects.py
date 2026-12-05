"""Brain dialects (roplay/models/dialects.py) against the reply parsing decider.py had before them
(tests/fixtures/legacy_decider_parse.py, frozen): byte-identical decisions and spoken text --
"auto" on every reply, a model's own dialect on its family's replies."""

import importlib.util
import json
from pathlib import Path

import pytest

from roplay.models import dialect_check as dc
from roplay.models.dialects import AUTO, DIALECTS, dialect

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("legacy_decider_parse", HERE / "fixtures" / "legacy_decider_parse.py")
legacy = importlib.util.module_from_spec(_s)
_s.loader.exec_module(legacy)

OLD = (lambda m, ns: legacy.parse_message(m, ns),
       lambda chunks, ms, sc, ns: legacy.DecisionStream(chunks, ms, sc, tool_names=ns))
FULL = ("whole", 1, 3, 7, "words")  # every way of cutting a reply into stream chunks
QUICK = ("whole",)
SYNTH = dc.synthetic_corpus()


@pytest.fixture(scope="module")
def corpus():
    return dc.corpus()


def _marked(reply):
    """A reply with anything a parser acts on (markup, a call, a line break)."""
    m = reply[1]
    t = m.get("content") or ""
    return bool(m.get("tool_calls")) or any(c in t for c in "<`({\n") or "thought" in t


def _sample(replies, n=15):
    """The hand-made cases and every n-th stored reply (the slow test streams them all)."""
    return [r for i, r in enumerate(replies) if r in SYNTH or i % n == 0]


def _check(new, replies, ways, pieces=True):
    bad = dc.compare(OLD, dc.dialect_parser(new), replies, ways=ways, pieces=pieces)
    assert not bad, f"{len(bad)} of {len(replies)} differ; first: {json.dumps(bad[0], ensure_ascii=False)[:800]}"


def test_corpus_covers_both_families_and_every_branch(corpus):
    fams = {f for f, _ in corpus}
    assert {"gemma", "qwen", "any"} <= fams and len(corpus) > 30000
    texts = [m.get("content") or "" for _, m in corpus]
    for needle in ("<|tool_call>", "<tool_call>", "<think>", "<|channel>", "<channel|>", "<turn|>", "<tool_call|>",
                   "<|tool_response>", "\nthought", "call:fetch{", "`act{", "order(", "<eos>", "</s>", "`act"):
        assert any(needle in t for t in texts), needle
    assert any(m.get("tool_calls") for _, m in corpus)


def test_auto_is_the_old_parser_on_marked_replies_streamed_every_way(corpus):
    _check("auto", _sample([r for r in corpus if _marked(r)]), FULL)


def test_auto_is_the_old_parser_on_every_reply(corpus):
    _check("auto", corpus, QUICK)


# qwen: same decisions and spoken text, but auto holds back a reply's leading "t" (Gemma's "thought"
# may be opening), so 16 of 25k Qwen replies ("towel's in.") stream their first piece one chunk
# later under auto -- not byte-identical pieces, so it is not selected for a model yet.
DIALECT_FAMILY = [("gemma4", "gemma", True), ("qwen", "qwen", False)]


@pytest.mark.parametrize("name,family,pieces", DIALECT_FAMILY)
def test_a_model_dialect_is_the_old_parser_on_its_models_replies(corpus, name, family, pieces):
    mine = [r for r in corpus if r[0] in (family, "any")]
    _check(name, _sample([r for r in mine if _marked(r)]), FULL, pieces)
    _check(name, mine, QUICK, pieces)


@pytest.mark.slow
@pytest.mark.parametrize("name,family,pieces", [("auto", None, True)] + DIALECT_FAMILY)
def test_every_reply_streamed_every_way(corpus, name, family, pieces):
    _check(name, [r for r in corpus if family is None or r[0] in (family, "any")], FULL, pieces)


def test_qwen_differs_only_in_where_auto_cuts_the_first_piece():
    msg = ("qwen", {"content": "towel's in. done."})
    assert dc.compare(OLD, dc.dialect_parser("qwen"), [msg], ways=(1,))  # pieces differ ...
    assert not dc.compare(OLD, dc.dialect_parser("qwen"), [msg], ways=(1,), pieces=False)  # ... the text doesn't


def test_a_dialect_only_parses_its_own_formats():
    g, q = dialect("gemma4"), dialect("qwen")
    gem = {"content": 'Sure. <|tool_call>call:order{items:<|"|>soda<|"|>}<tool_call|><turn|>'}
    qw = {"content": '<think>hm</think>Sure.<tool_call>{"name": "order", "arguments": {"items": "soda"}}</tool_call>'}
    assert (g.parse_message(gem).say, g.parse_message(gem).tool) == ("Sure.", "order")
    assert (q.parse_message(qw).say, q.parse_message(qw).tool) == ("Sure.", "order")
    assert q.parse_message(gem).tool is None and g.parse_message(qw).tool is None
    for d in DIALECTS.values():  # plain-line calls and end tokens: every dialect
        assert d.parse_message({"content": 'Ok.\norder(items="x")<eos>'}, ["order"]).tool == "order"
        assert d.spoken_part("Fine.\n\n`act{clip: 'x'}`", final=True).strip() == "Fine."
    assert g.spoken_part("thought\n<channel|>Fine, one") == "Fine, one" and q.spoken_part("Sure.<thi") == "Sure."


def test_dialect_lookup_and_request_extra():
    assert dialect(None) is AUTO and dialect("") is AUTO and dialect(AUTO) is AUTO
    with pytest.raises(KeyError):
        dialect("klingon")
    from roplay.orchestrator.decider import OpenAIDecider

    d = OpenAIDecider(dialect="gemma4", extra={"a": 1})
    assert d.dialect is DIALECTS["gemma4"] and d.extra == {"a": 1} and OpenAIDecider().dialect is AUTO


def test_the_stream_and_decide_use_the_deciders_dialect(monkeypatch):
    import io
    import urllib.request

    from roplay.orchestrator.decider import OpenAIDecider, PrefetchDecider

    seen = []
    monkeypatch.setattr("roplay.models.dialects.Dialect.spoken_part",
                        lambda self, c, final=False: seen.append(self.name) or c)
    body = {"choices": [{"message": {"content": "Hi"}}]}
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=0: io.BytesIO(json.dumps(body).encode()))
    dec = OpenAIDecider(dialect="qwen")
    assert dec.decide([], []).say == "Hi"
    dec.open_chunks = lambda m, t: (iter([{"choices": [{"delta": {"content": "Hi."}}]}]), lambda: None)
    assert "".join(dec.stream([], [])) == "Hi." and set(seen) == {"qwen"}
    seen.clear()
    p = PrefetchDecider(dec)
    p.prefetch([], [])
    assert "".join(p.stream([], [])) == "Hi." and set(seen) == {"qwen"} and p.hits == 1


def test_the_registry_decider_takes_the_yaml_dialect():
    from roplay.models.registry import make

    from roplay.models import spec

    assert make("decider").dialect is dialect(spec("decider").get("dialect"))
    assert make("decider", dialect="auto").dialect is AUTO


def test_captured_replies_feed_the_check(monkeypatch, tmp_path):
    import io
    import urllib.request

    from roplay.orchestrator.decider import OpenAIDecider

    msg = {"content": 'thought\n<channel|>Fine. <|tool_call>call:order{items:<|"|>soda<|"|>}<tool_call|><turn|>'}
    sse = [b'data: {"choices": [{"delta": {"content": "Fine. "}}]}\n', b"data: [DONE]\n"]
    replies = iter([io.BytesIO(json.dumps({"choices": [{"message": msg}]}).encode()), io.BytesIO(b"".join(sse))])
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=0: next(replies))
    dec = OpenAIDecider(dialect="gemma4")
    got = []
    dec.on_reply = got.append
    assert dec.decide([], []).tool == "order"
    assert "".join(dec.stream([], [])) == "Fine. "
    assert got[0] == {"message": msg} and got[1]["chunks"][0]["choices"][0]["delta"]["content"] == "Fine. "
    f = tmp_path / "x.replies.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in got))
    reps = dc.capture_corpus(f, "gemma")
    assert [r[0] for r in reps] == ["gemma", "gemma"]
    assert not dc.compare(OLD, dc.dialect_parser("gemma4"), reps, ways=FULL)
    assert dc.main(["--dialect", "gemma4", "--captures", str(f), "--no-stored"]) == 0
