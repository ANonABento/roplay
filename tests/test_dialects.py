"""Brain dialects (roplay/models/dialects.py) against the reply parsing decider.py had before them
(tests/fixtures/legacy_decider_parse.py, frozen): byte-identical decisions and spoken text --
"auto" on every reply, a model's own dialect on its family's replies -- except where the old parser
spoke code, which the speech rule (12-11, `written_calls`) takes out: `_old_spoke_code` says which."""

import importlib.util
import json
import re
from pathlib import Path

import pytest

from roplay.models import dialect_check as dc
from roplay.models.dialects import AUTO, DIALECTS, dialect, offered, settle, valid_args, written_calls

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


# The golden changes of the speech rule (12-11). The frozen parser's outcome is still the golden for every reply; a new
# outcome may differ from it only where the old one spoke code, written here from the rule's statement (not from its
# code): a backticked call anywhere, a code block, a call on its own line (offered or not), Gemma's call with its tag
# eaten, a line that is only a tool's name. On the stored corpus (41.8k replies, auto) the changes are:
#   - whole replies: the call on its own line left in the speech when no tools were offered ('...\n\norder(items=
#     "soda")' said aloud: 5.6k), or when it named no offered tool ('go_to(place=...)', 'wipe_table()'), or came
#     second; a line that is only a tool's name ('Got it.\norder\nitems: ...'); calls written after the line on the
#     same line (`order(...)` `fetch(...)` `act(...)`: now run); 'call:fetch{...}' (now run)
#   - streams: the tool's name said before its "(" arrived ('...get started on?\n\nfetch': the 12-10 "\n\nact" leak,
#     any server, the Thor's Edge-LLM included), "call:fetch" likewise; Gemma's thinking word half said
#     ('thoughttomer hasn't...', 'Ok.\n though'); a line's first lowercase word held back until it is plainly a word
#     ('tower? you mean towel.': the same text, in fewer pieces, never earlier)
CODE_ANY = r"`[^`\n]*?[a-z_]+\s*[({]|```|^[ \t]*`?[a-z_]+(?:\(|[ \t]*\{)|(?:^|\s)call:[\w.-]|^[ \t]*`[a-z_]*[ \t]*$"
CODE = re.compile(CODE_ANY + r"|^[ \t]*`?(?:%s)`?[ \t]*$" % "|".join(dc.TOOL_NAMES), re.M)  # + a tool's name alone
CODE_ANY = re.compile(CODE_ANY, re.M)  # (no tools offered: a lone word is a word)


def _said(s) -> str:
    return "".join(s) if isinstance(s, list) else s


def _subsequence(small, big) -> bool:
    it = iter(big)
    return all(w in it for w in small)


def _norm(t: str) -> str:
    return " ".join((t or "").split())


def _old_spoke_code(msg, old, new, olds, news) -> bool:
    """Is this difference the speech rule's: the old outcome spoke code (or a stream said what its own whole reply
    doesn't), the new one speaks none, by taking words out only, and the call is the old one or one written in the
    reply? (A proper, structured call never changes.)"""
    content = (dc._stream_message(msg["chunks"]) if "chunks" in msg else msg).get("content") or ""
    stream = old[0] == "stream"
    o_say, n_say = (_said(old[2]), _said(new[2])) if stream else (old[2], new[2])
    o_call, n_call = (old[4:], new[4:]) if stream else (old[3:], new[3:])
    if o_call != n_call and not (o_call[0] is None and not msg.get("tool_calls") and n_call[0] and n_call[0] in content):
        return False
    if not stream:
        code = CODE if old[1] else CODE_ANY  # (old[1]: were tools offered)
        return bool(CODE.search(o_say)) and not code.search(n_say) and _subsequence("".join(n_say.split()), "".join(o_say.split()))
    if _norm(o_say) == _norm(n_say):  # the same words, cut into pieces elsewhere (a line's first word held back)
        return True
    if o_say.startswith(n_say) and re.fullmatch(r"\s*\n[ \t]*[a-z_]+", o_say[len(n_say):]):
        return True  # ... and the spoken-line cap came while it was held ("...tray)  \nhand_o": half a word, not said)
    o_whole, n_whole = olds[1][2], news[1][2]  # the whole reply's spoken line (the offered tools), each parser
    old_wrong = bool(CODE.search(o_say) or CODE.search(o_whole)) or not _norm(o_whole).startswith(_norm(o_say))
    return old_wrong and not CODE.search(n_say) and _norm(n_whole).startswith(_norm(n_say))


def _check(new, replies, ways, pieces=True):
    bad = dc.compare(OLD, dc.dialect_parser(new), replies, ways=ways, pieces=pieces, allow=_old_spoke_code)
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
                        lambda self, c, final=False, tool_names=(): seen.append(self.name) or c)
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


# --- the speech rule (12-11): a call written into the text is run or dropped, never spoken -------------------------
TOOLS = [{"type": "function", "function": {"name": "act", "parameters": {
             "type": "object", "properties": {"clip": {"type": "string", "enum": ["wave", "bow"]}}, "required": ["clip"]}}},
         {"type": "function", "function": {"name": "fetch", "parameters": {
             "type": "object", "properties": {"item": {"type": "string"}}, "required": ["item"]}}}]
LEAKED = [  # (reply text, what is said, the calls run)
    ("Hi! `act(clip='wave')`", "Hi!", [("act", {"clip": "wave"})]),  # the side talk, twin 12-10
    ("Hi `act{clip: 'bow'}` there.", "Hi there.", [("act", {"clip": "bow"})]),
    ("...today!\n\nact", "...today!", []),  # mlx-vlm streamed, 12-10: the name alone
    ("Hi! `act(clip='dance')`", "Hi!", []),  # not one of act's clips: bad args
    ("Hi! `act(wave)`", "Hi!", []),  # no clip given: bad args
    ("Hi!\nact()", "Hi!", []),
    ("Sure. `dance(style='fast')`", "Sure.", []),  # no such tool
    ("Not the sneakers.\nwash(items=\"x\")", "Not the sneakers.", []),
    ("Sure.\n```python\nprint('x')\n```", "Sure.", []),  # a code block
    ('Done.\n```json\n{"action": "hand_over", "status": "success"}\n```', "Done.", []),  # Thor tools run, 12-04
    ("Sure.\n```\nfetch(item='fries')\n```", "Sure.", [("fetch", {"item": "fries"})]),
    ("do it yourself. `fetch(item='cereal')` `act(clip='bow')`", "do it yourself.",
     [("fetch", {"item": "cereal"}), ("act", {"clip": "bow"})]),  # Thor bake-off: three calls written after the line
    ('call:fetch{item:<|"|>fries<|"|>}<tool_call|>', "", [("fetch", {"item": "fries"})]),  # Thor rush run
    ("Fine.\n\n`act(clip='apo", "Fine.", []),  # cut off at the token cap
    # robot 12-12, a persona's short replies: "<words> act:<clip>" on every turn, no native call; the voice said "Act. Nod."
    ("Four, obviously. act:wave", "Four, obviously.", [("act", {"clip": "wave"})]),
    ("What do you want? act: bow", "What do you want?", [("act", {"clip": "bow"})]),
    ("Two. act:dance", "Two.", []),  # not one of act's clips: dropped, never said
]
UNTOUCHED = ["I'll act fast (promise)", "Act now (or never)!", "Use the `fetch` routine.", "Wave (if you like).",
             "Text (with parens) inline.", "I thought so.", "Let's call it a day: done.", "Note: it's 3:30 now.",
             "Step one: fetch the cup."]


def _streamed(text, how, tools=TOOLS, d="auto"):
    from roplay.orchestrator.decider import DecisionStream

    ds = DecisionStream([{"choices": [{"delta": {"content": p}}]} for p in dc._pieces(text, how)], 3, 160,
                        tool_names=tools, dialect=d)
    said = "".join(ds)
    return said, ds.decision


@pytest.mark.parametrize("d", sorted(DIALECTS))
@pytest.mark.parametrize("text,words,calls", LEAKED)
def test_a_call_written_into_the_text_runs_when_valid_and_is_never_spoken(d, text, words, calls):
    got = dialect(d).parse_message({"content": text}, offered(TOOLS))
    assert (got.say, got.calls, got.tool) == (words, calls, calls[0][0] if calls else None)
    for how in FULL:
        said, dec = _streamed(text, how, d=d)
        assert _norm(words).startswith(_norm(said)) and "`" not in said and not CODE.search(said), (how, said)
        assert dec.calls == calls, how


@pytest.mark.parametrize("text", UNTOUCHED)
def test_prose_with_brackets_or_tool_words_is_said_as_is(text):
    for d in DIALECTS.values():
        assert d.parse_message({"content": text}, offered(TOOLS)).say == text and written_calls(text, TOOLS) == (text, [])
        for how in FULL:
            said, dec = _streamed(text, how, d=d.name)
            assert said == text and dec.tool is None, (d.name, how)


def test_a_proper_call_stands_and_a_call_also_written_into_the_text_only_leaves_the_speech():
    msg = {"content": "Hi!\n\nact", "tool_calls": [{"function": {"name": "act", "arguments": '{"clip": "wave"}'}}]}
    d = AUTO.parse_message(msg, offered(TOOLS))
    assert (d.say, d.tool, d.args, d.calls) == ("Hi!", "act", {"clip": "wave"}, [("act", {"clip": "wave"})])
    msg = {"content": "Hi! `act(clip='bow')`", "tool_calls": [{"function": {"name": "fetch", "arguments": '{"item": "x"}'}}]}
    d = AUTO.parse_message(msg, offered(TOOLS))
    assert (d.say, d.calls) == ("Hi!", [("fetch", {"item": "x"})])


def test_the_rule_reads_the_registry_schemas_and_settles_any_decision():
    from roplay.orchestrator.decider import Decision

    assert offered(TOOLS)["act"]["required"] == ["clip"] and offered(["act"]) == {"act": None}
    act = offered(TOOLS)["act"]
    assert valid_args(act, {"clip": "wave"}) and not valid_args(act, {"clip": "x"}) and not valid_args(act, {})
    assert not valid_args(act, {"clip": "wave", "n": "2"}) and valid_args(None, {"anything": "goes"})
    d = settle(Decision("Hi! `act(clip='wave')`"), TOOLS)
    assert (d.say, d.tool, d.args, d.calls) == ("Hi!", "act", {"clip": "wave"}, [("act", {"clip": "wave"})])
    keep = Decision("Sure.", "fetch", {"item": "x"}, calls=[("fetch", {"item": "x"})])
    assert settle(keep, TOOLS) is keep and keep.say == "Sure."
    mixed = settle(Decision("Sure. `act(clip='bow')`", "fetch", {"item": "x"}, calls=[("fetch", {"item": "x"})]), TOOLS)
    assert (mixed.say, mixed.calls) == ("Sure.", [("fetch", {"item": "x"})])


# --- the base's tools (checkpoint 2, N1: roplay.social.nav_lane): their calls written into the text run or leave the
# speech like act's; their receipts and end lines (roplay.runtime.navigation.nav_tools) are said as they are ----------
def _nav_tools():
    from roplay.runtime.navigation.nav_tools import NavTools
    from roplay.social import nav_lane
    from roplay.social.speech_sight import load_session_config
    from roplay.sim.venue import load_venue

    cfg = load_session_config()
    places = nav_lane.venue_places(load_venue(cfg["nav"]["venue"]), cfg["nav"]["place_aliases"])
    return places, NavTools(places, driver=None)


def _nav_schemas(places):
    return [{"type": "function", "function": {"name": "go_to", "parameters": {"type": "object", "properties": {
                "place": {"type": "string", "enum": places.names()}}, "required": ["place"]}}},
            {"type": "function", "function": {"name": "follow", "parameters": {
                "type": "object", "properties": {}, "required": []}}},
            {"type": "function", "function": {"name": "remember_place", "parameters": {
                "type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}}}]


NAV_LEAKED = [
    ("On my way. `go_to(place='shelf')`", "On my way.", [("go_to", {"place": "shelf"})]),
    ("Sure. go_to:fries", "Sure.", [("go_to", {"place": "fries"})]),  # a station's name as said, not 'frie'
    ("Sure, go_to: drinks", "Sure,", [("go_to", {"place": "drinks"})]),
    ("Sure. go_to:moon", "Sure.", []),  # no such place: dropped, never said
    ("Following you.\nfollow()", "Following you.", [("follow", {})]),  # no parameters: a call all the same
    ("Got it. `remember_place(name='corner')`", "Got it.", [("remember_place", {"name": "corner"})]),
]


@pytest.mark.parametrize("d", sorted(DIALECTS))
@pytest.mark.parametrize("text,words,calls", NAV_LEAKED)
def test_a_nav_call_written_into_the_text_runs_when_valid_and_is_never_spoken(d, text, words, calls):
    places, _ = _nav_tools()
    got = dialect(d).parse_message({"content": text}, offered(_nav_schemas(places)))
    assert (got.say, got.calls) == (words, calls)


def test_the_nav_receipts_and_end_lines_are_said_as_they_are():
    from roplay.runtime.navigation.follow import LOST_LINE

    places, tools = _nav_tools()
    lines = [tools.go_to("the moon").say, "Got it: this is the corner.",  # (remember_place's, no driver needed)
             "On my way to the shelf.", "I'm at the drink shelf.", "Following you.", LOST_LINE,
             "I stopped on the way to the shelf: a person stayed in the way for 5 s.", "Go to: the shelf, then wait."]
    assert lines[0] == "I don't know a place called 'moon'. I know: burgers, counter, drinks, fries, shelf, trash."
    for text in lines:
        for d in DIALECTS.values():
            assert d.parse_message({"content": text}, offered(_nav_schemas(places))).say == text, (d.name, text)
            for how in FULL:
                said, dec = _streamed(text, how, tools=_nav_schemas(places), d=d.name)
                assert said == text and dec.tool is None, (d.name, how, text)


@pytest.mark.parametrize("d", sorted(DIALECTS))
def test_an_open_enum_lets_a_written_place_through_for_the_tool_to_resolve(d):
    """Review nav4 (the posture step's proposal): go_to's place enum lists the known names, but NavTools resolves the
    words people use (aliases) and refuses an unknown place out loud. With the enum opened (nav_lane.wire), a call
    written into the text with an alias or an unknown place reaches it instead of being dropped silently; the colon
    form stays enum-only (prose like "go_to: now" isn't a call); other tools' enums are untouched."""
    from roplay.models.dialects import open_enum

    places, _ = _nav_tools()
    open_enum("go_to", "place")
    tools = offered(_nav_schemas(places))
    for text, calls in [("Sure. `go_to(place='the drink shelf')`", [("go_to", {"place": "the drink shelf"})]),
                        ("go_to(place='the moon')", [("go_to", {"place": "the moon"})]),
                        ("Sure. go_to:moon", [])]:
        got = dialect(d).parse_message({"content": text}, tools)
        assert got.calls == calls and "go_to" not in got.say, (text, got)
    act = {"type": "object", "properties": {"clip": {"type": "string", "enum": ["wave"]}}, "required": ["clip"]}
    assert not valid_args(act, {"clip": "x"}, "act") and valid_args(act, {"clip": "wave"}, "act")
