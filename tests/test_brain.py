"""Order tool, fetch routine (persona variants, Unsure on failure), decider parsing, brain loop."""

from roplay.orchestrator.brain import Brain, system_prompt
from roplay.orchestrator.decider import Decision, ScriptedDecider, parse_message
from roplay.orchestrator.tools import ToolBox
from roplay.orchestrator.world import WorldState
from roplay.persona import load_all
from roplay.role import load_role
from roplay.skills import load_library
from tests.test_tools import PLACES, FakeSkills

ROLE = load_role()
STOCK = {"fry carton": "fries", "soda cup": "drinks", "burger box": "burgers"}


def _box(persona="rookie"):
    sk = FakeSkills()
    w = WorldState(PLACES, load_all()[persona], load_library())
    return ToolBox(w, sk, menu=ROLE.menu, stock=STOCK), sk, w


def test_order_takes_menu_words_and_counts_changes():
    tb, _, w = _box()
    assert tb.call("order", {"items": "burger and Fries"}).ok and w.order.items == ["burger", "fries"]
    assert tb.call("order", {"items": "milkshake"}).status == "refused"
    assert tb.call("order", {"items": "sodas"}).ok and w.order.items == ["soda"]
    assert w.order.changes == ["burger, fries -> soda"] and w.memory.interruption_count == 1
    assert "change #1" in w.render(0.0)


def test_fetch_routine_runs_the_steps():
    tb, sk, w = _box()
    r = tb.call("fetch", {"item": "fries"})
    assert r.ok and w.on_tray == ["fry_carton_0"] and w.at == "counter"
    assert [c[0] for c in sk.calls] == ["go_to", "look", "pick", "go_to", "place"]
    assert tb.call("fetch", {"item": "milkshake"}).status == "refused"


def test_fetch_failure_is_unsure_and_every_persona_retries_once():
    # recovery after a failed pick is robot policy (12-06, docs/research/demo1_refusals.md #5): every persona
    # looks again and tries once more; `double_checks` only words it. Either way the LLM gets an Unsure receipt.
    for persona in ("rookie", "hothead"):
        tb, sk, w = _box(persona)
        sk.pick_fails = True
        r = tb.call("fetch", {"item": "fries"})
        assert r.status == "failed" and r.say.startswith("Unsure: fetch fries stopped at pick"), persona
        assert [c[0] for c in sk.calls] == ["go_to", "look", "pick", "look", "pick"], persona  # once, not more
        assert w.holding is None


def test_burnout_skips_the_look_when_it_remembers():
    tb, sk, w = _box("burnout")
    tb.call("look", {"place": "fries"})
    sk.calls.clear()
    tb.call("fetch", {"item": "fries"})
    assert [c[0] for c in sk.calls] == ["go_to", "pick", "go_to", "place"]


def test_parse_tool_calls_both_formats():
    d = parse_message({"content": "On it!", "tool_calls": [
        {"function": {"name": "fetch", "arguments": '{"item": "fries"}'}}]})
    assert (d.say, d.tool, d.args) == ("On it!", "fetch", {"item": "fries"})
    d = parse_message({"content": 'Sure.<tool_call>{"name": "order", "arguments": {"items": "soda"}}</tool_call>'})
    assert (d.say, d.tool, d.args) == ("Sure.", "order", {"items": "soda"})
    assert parse_message({"content": "<think>hmm</think>Hi!"}).say == "Hi!"


def test_brain_loop_runs_tools_until_the_decider_stops():
    tb, sk, w = _box()
    script = [Decision("Fries, coming up.", "order", {"items": "fries"}), Decision("", "fetch", {"item": "fries"}),
              Decision("Here you go!", "hand_over", {"style": "slide"}), Decision("Enjoy!")]
    b = Brain(tb, ScriptedDecider(script), ROLE, load_all()["rookie"])
    t = b.hear("Fries please")
    assert t.calls == ["order(items=fries)", "fetch(item=fries)", "hand_over(style=slide)"]
    assert t.said == ["Fries, coming up.", "Here you go!", "Enjoy!"]
    assert all(s.receipt.ok for s in t.steps if s.receipt)
    msgs = b.messages()
    assert msgs[0]["role"] == "system" and "Menu: burger, fries, soda" in msgs[0]["content"]
    assert msgs[-2]["role"] == "tool" and "[done] Tray slid" in msgs[-2]["content"] and "[state]" in msgs[-2]["content"]


def test_personas_get_different_change_rules():
    p = load_all()
    prompts = {n: system_prompt(ROLE, x) for n, x in p.items()}
    assert "bin" in prompts["burnout"] and "confirm" in prompts["rookie"] and "push back" in prompts["hothead"]


def test_todo_tracks_the_order():
    tb, sk, w = _box("hothead")
    assert tb.todo() == "take the order"
    tb.call("order", {"items": "fries, soda"})
    assert tb.todo().startswith("fetch fries")
    tb.call("fetch", {"item": "fries"})
    assert tb.todo() == "fetch soda"
    tb.call("order", {"items": "fries"})  # changed its mind: soda off
    assert tb.todo().startswith("hand_over")
    tb.call("hand_over", {})
    assert w.order.served and tb.todo().startswith("nothing")


def test_todo_flags_an_item_no_longer_wanted():
    tb, sk, w = _box("burnout")
    tb.call("order", {"items": "fries"})
    tb.call("go_to", {"place": "fries"})
    tb.call("look", {"place": "fries"})
    tb.call("pick", {"item": "fries"})
    assert tb.todo() == "place fry_carton_0 on the tray"
    tb.call("order", {"items": "soda"})
    assert "no longer" in tb.todo()  # what to do with it is the persona's call


def test_recovery_tools_show_only_after_trouble():
    tb, sk, w = _box()
    seen = []

    class Spy:
        def decide(self, messages, tools):
            seen.append({t["function"]["name"] for t in tools})
            plan = [Decision("", "fetch", {"item": "fries"}), Decision("", "fetch", {"item": "fries"})]
            return plan[len(seen) - 1] if len(seen) <= len(plan) else Decision("")
    sk.pick_fails = True
    Brain(tb, Spy(), ROLE, load_all()["hothead"]).hear("Fries please")
    assert "go_to" not in seen[0] and "fetch" in seen[0] and "say" not in seen[0]
    assert {"go_to", "look", "pick"} <= seen[1]  # the fetch came back Unsure


def test_harness_nudges_once_when_the_order_is_half_done():
    tb, sk, w = _box()
    script = [Decision("Fries!", "order", {"items": "fries"}), Decision("", "fetch", {"item": "fries"}),
              Decision("Anything else?"), Decision("", "hand_over", {}), Decision("Enjoy!")]
    b = Brain(tb, ScriptedDecider(script), ROLE, load_all()["rookie"])
    t = b.hear("Fries please")
    assert t.calls[-1] == "hand_over()" and w.order.served
    assert any("[harness] The order isn't finished" in m["content"] for m in b.msgs if m["role"] == "user")


def test_a_repeated_call_is_skipped_not_the_end_of_the_turn():
    tb, sk, w = _box()
    script = [Decision("", "order", {"items": "fries"}), Decision("", "order", {"items": "fries"}),
              Decision("", "fetch", {"item": "fries"}), Decision("", "hand_over", {}), Decision("")]
    t = Brain(tb, ScriptedDecider(script), ROLE, load_all()["hothead"]).hear("Fries")
    assert t.steps[1].receipt.data["repeat"] and "To do: fetch fries" in t.steps[1].receipt.say
    assert w.order.served and [c[0] for c in sk.calls].count("place") == 1


def test_fetch_keeps_to_the_order():
    tb, sk, w = _box()
    assert tb.call("fetch", {"item": "fries"}).ok and w.order.items == ["fries"]  # nothing written yet: written now
    r = tb.call("fetch", {"item": "soda"})
    assert r.status == "refused" and "call order" in r.say
    tb.call("hand_over", {})
    assert tb.call("fetch", {"item": "fries"}).status == "refused"  # handed over: a new order first


def test_nudge_when_the_customer_ordered_but_nothing_was_written():
    tb, sk, w = _box("hothead")
    script = [Decision("Fries and soda, fine."), Decision("", "order", {"items": "fries, soda"}), Decision("")]
    b = Brain(tb, ScriptedDecider(script), ROLE, load_all()["hothead"])
    b.hear("Can I get fries and a soda?")
    assert w.order.items == ["fries", "soda"]
    tb2, _, _ = _box("hothead")
    b2 = Brain(tb2, ScriptedDecider([Decision("No milkshakes here."), Decision("", "order", {"items": "soda"})]),
               ROLE, load_all()["hothead"])
    b2.hear("Do you have milkshakes?")
    assert tb2.world.order.items == []  # nothing on the menu named: no nudge


def test_fetch_tries_the_next_item_when_one_is_out_of_reach():
    tb, sk, w = _box("hothead")
    real_pick = sk.pick

    def pick(obj):
        if obj.object_id == "fry_carton_0":
            sk.calls.append(("pick", obj.object_id))
            return sk._r("pick", "Can't reach fry_carton_0 cleanly.", "failed", stage="plan")
        return real_pick(obj)
    sk.pick = pick
    r = tb.call("fetch", {"item": "fries"})
    assert r.ok and w.on_tray == ["fry_carton_1"]
    assert [c[1] for c in sk.calls if c[0] == "pick"] == ["fry_carton_0", "fry_carton_1"]


def _chunks(*pieces, tool=None):
    out = [{"choices": [{"delta": {"content": p}}]} for p in pieces]
    if tool:
        name, args = tool
        out.append({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": name, "arguments": ""}}]}}]})
        for a in (args[:5], args[5:]):  # arguments arrive in pieces
            out.append({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": a}}]}}]})
    return out


def test_stream_speaks_before_the_tool_call_and_collects_it():
    from roplay.orchestrator.decider import DecisionStream
    s = DecisionStream(_chunks("Sure", ", one burger", " coming up.", tool=("order", '{"items": "burger"}')))
    said = list(s)
    assert "".join(said) == "Sure, one burger coming up."
    assert said[0] == "Sure"  # spoken as it arrives
    d = s.decision
    assert d.say == "Sure, one burger coming up." and d.tool == "order" and d.args == {"items": "burger"}
    assert d.first_say_s >= 0


def test_stream_caps_only_the_spoken_part():
    from roplay.orchestrator.decider import DecisionStream
    s = DecisionStream(_chunks("One. Two. Three. Four. ", "Five.", tool=("order", '{"items": "soda"}')), max_sentences=3)
    assert "".join(s) == "One. Two. Three."
    assert s.decision.say == "One. Two. Three." and s.decision.tool == "order"


def test_stream_holds_back_tags_written_into_the_text():
    from roplay.orchestrator.decider import DecisionStream, spoken_part
    assert spoken_part("Sure.<tool") == "Sure."
    assert spoken_part("Sure.<thi") == "Sure."
    assert spoken_part("1 < 2", final=False) == "1 < 2"
    s = DecisionStream(_chunks("<think>hmm</think>", "Okay.", "<tool_", 'call>{"name": "wave", "arguments": {}}</tool_call>'))
    assert "".join(s) == "Okay."
    assert s.decision.tool == "wave" and s.decision.say == "Okay."


def test_stream_stopped_early_closes_and_has_no_decision():
    from roplay.orchestrator.decider import DecisionStream
    closed = []
    s = DecisionStream(_chunks("Hi there. ", "More."), close=lambda: closed.append(1))
    it = iter(s)
    next(it)
    it.close()  # the customer cut in
    assert closed == [1] and s.decision is None


def test_sse_parsing_and_scripted_stream():
    from roplay.orchestrator.decider import sse_chunks
    lines = [b'data: {"choices": [{"delta": {"content": "Hi"}}]}\n', b"\n", b": ping\n", b"data: [DONE]\n", b"data: {}\n"]
    assert list(sse_chunks(lines)) == [{"choices": [{"delta": {"content": "Hi"}}]}]
    s = ScriptedDecider([Decision(say="Coming up.", tool="order", args={"items": "fries"})]).stream([], [])
    assert list(s) == ["Coming up."] and s.decision.tool == "order" and s.decision.args == {"items": "fries"}


def test_reply_cut_where_the_model_writes_the_customer_line():
    from roplay.orchestrator.bakeoff import hard_episodes, run_episode
    from roplay.orchestrator.decider import Decision, ScriptedDecider
    ep = next(e for e in hard_episodes() if e.name == "hard/second_order/hothead")
    b, sk = run_episode(ep, ScriptedDecider([Decision("Fine.", "order", {"items": "fries"}), Decision("", "fetch", {"item": "fries"}),
                                             Decision("Here.", "hand_over", {}), Decision("Next. Customer: Can I get a burger too?"),
                                             Decision("A soda.", "order", {"items": "soda"}), Decision("", "fetch", {"item": "soda"}),
                                             Decision("Here.", "hand_over", {}), Decision("")]))
    assert not any("burger" in s for s in sk.said) and "Next." in sk.said
    assert not any("Customer: Can" in (m.get("content") or "") for m in b.msgs if m["role"] == "assistant")


def test_stop_strings_sent_to_the_server(monkeypatch):
    """The brain gives the decider "<Who>:" stop strings; they go in every request body."""
    import io
    import json as _json
    import urllib.request
    from roplay.orchestrator.bakeoff import hard_episodes, run_episode
    from roplay.orchestrator.decider import OpenAIDecider
    bodies = []

    def fake(req, timeout=None):
        bodies.append(_json.loads(req.data))
        return io.BytesIO(_json.dumps({"choices": [{"message": {"content": "Hi."}}]}).encode())
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    d = OpenAIDecider()
    ep = next(e for e in hard_episodes() if e.name == "hard/second_order/hothead")
    run_episode(ep, d)
    assert d.stop == ["Customer:", "Customer ("]
    assert bodies and all(b["stop"] == ["Customer:", "Customer ("] for b in bodies)


def test_gemma_native_tool_call_in_text():
    """Edge-LLM has no Gemma 4 tool parser: the call arrives as text in Gemma's own format."""
    from roplay.orchestrator.decider import parse_message, spoken_part
    d = parse_message({"content": 'Sure thing! <|tool_call>call:place{item:<|"|>fry_carton_0<|"|>,where:<|"|>tray<|"|>}'
                                  '<tool_call|><|tool_response>'})
    assert (d.say, d.tool, d.args) == ("Sure thing!", "place", {"item": "fry_carton_0", "where": "tray"})
    d = parse_message({"content": "<|tool_call>call:hand_over{}<tool_call|>"})
    assert (d.say, d.tool, d.args) == ("", "hand_over", {})
    assert spoken_part("Here. <|tool_c").strip() == "Here." and spoken_part("Here. <|tool_call>call:x{}").strip() == "Here."


def test_streamed_reply_is_spoken_phrase_by_phrase_and_never_the_customer_line():
    from roplay.orchestrator.decider import DecisionStream
    tb, sk, _ = _box("hothead")
    said, when = [], []
    sk.say = lambda text: said.append(text)
    pieces = ["Fine", ", one", " burger.", " Anything", " else?\nCust", "omer: and fries!"]

    class Streamer:
        n = 0

        def decide(self, messages, tools):
            raise AssertionError("should stream")

        def stream(self, messages, tools, max_sentences=3, soft_chars=160):
            Streamer.n += 1
            if Streamer.n > 1:
                return DecisionStream([{"choices": [{"delta": {"content": ""}}]}], 0)

            def chunks():
                for p in pieces:
                    when.append(len(said))  # how much was spoken before this piece arrived
                    yield {"choices": [{"delta": {"content": p}}]}
                yield {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {
                    "name": "order", "arguments": '{"items": "burger"}'}}]}}]}
            return DecisionStream(chunks(), 0)

    t = Brain(tb, Streamer(), ROLE, load_all()["hothead"]).hear("Burger")
    assert said[0] == "Fine," and when[-1] >= 1  # the first phrase went out before the model finished
    assert " ".join(said) == "Fine, one burger. Anything else?" and not any("fries" in s for s in said)
    assert t.steps[0].decision.say == "Fine, one burger. Anything else?" and t.calls == ["order(items=burger)"]
    assert t.steps[0].decision.first_say_s > 0


def test_gemma_markup_is_never_spoken_and_plain_text_calls_count():
    from roplay.orchestrator.decider import DecisionStream, spoken_part
    d = parse_message({"content": "thought\n<channel|>Fine. One towel.<turn|>"})
    assert (d.say, d.tool) == ("Fine. One towel.", None)
    assert parse_message({"content": "<|channel>thought\nhmm<channel|>Sure."}).say == "Sure."
    d = parse_message({"content": 'Not the sneakers.\n\norder(items="towel")<turn|>'}, ["order", "fetch"])
    assert (d.say, d.tool, d.args) == ("Not the sneakers.", "order", {"items": "towel"})
    assert parse_message({"content": 'Not the sneakers.\nwash(items="x")'}, ["order"]).tool is None  # not offered
    assert parse_message({"content": "I thought so."}).say == "I thought so."  # the word itself stays
    assert spoken_part("thought\n", final=False) == "" and spoken_part("thou", final=False) == ""
    assert spoken_part("thought\n<channel|>Fine, one", final=False) == "Fine, one"
    pieces = ["thought\n<chan", "nel|>Fine", ", one towel.", '\norder(items="towel")<turn|>']
    ds = DecisionStream(({"choices": [{"delta": {"content": p}}]} for p in pieces), 0, tool_names=["order"])
    assert "".join(ds) == "Fine, one towel." and (ds.decision.tool, ds.decision.args) == ("order", {"items": "towel"})


def test_addition_right_after_a_finished_load_keeps_what_is_done():
    from roplay.orchestrator.bakeoff import BenchSkills, job_world
    from roplay.orchestrator.reflex import Ears
    role = load_role("laundry_washer")
    places, stock, shelf = job_world(role)
    sk = BenchSkills(Ears(), shelf=shelf)
    tb = ToolBox(WorldState(places, load_all()["rookie"], load_library()), sk, stock=stock, job=role, tray_at=role.home)
    tb.call("order", {"items": "towel"})
    assert tb.call("fetch", {"item": "towel"}).ok and tb.world.order.served
    tb.call("order", {"items": "towel, jeans"})  # "oh, and the jeans too"
    assert tb.todo().startswith("fetch jeans") and not tb.world.order.served
    tb.call("order", {"items": "socks"})  # a new load, nothing carried over
    assert tb.todo().startswith("fetch socks")


def test_no_unfinished_nudge_after_a_cancel():
    tb, sk, w = _box()
    script = [Decision("Sure.", "order", {"items": "burger"}), Decision("Cancelled.", "order", {"items": "none"}),
              Decision("Okay, nothing then.")]
    t = Brain(tb, ScriptedDecider(script), ROLE, load_all()["rookie"]).hear("A burger. No wait, cancel that.")
    assert len(t.steps) == 3 and t.said[-1] == "Okay, nothing then."


def test_a_call_written_into_the_line_is_played_not_said_on_the_main_turn():
    """12-11 (the speech rule): Gemma's "Hi! `act(clip='wave')`" and the streamed "...today!\\n\\nact" (the name out
    before its "(") were said aloud and nothing moved. Streamed (the robot's path) and whole, through the brain."""
    import json

    from roplay.orchestrator.decider import DecisionStream

    clip = sorted(load_all()["hothead"].body.clips.all())[0]
    replies = [  # (pieces as the server streams them, structured call, what is said, the clips played)
        (["Hi", "! Nice", " day today!", "\n\n", "act"], ("act", '{"clip": "%s"}' % clip), "Hi! Nice day today!", [clip]),
        (["Hi", "! `act", "(clip='%s'" % clip, ")`"], None, "Hi!", [clip]),
        (["Hi", "! `act", "(clip='dance')`"], None, "Hi!", []),  # not one of act's clips: dropped, not said
        (["Fine.\n", "```json\n", '{"a": 1}', "\n```"], None, "Fine.", []),
        (["I'll act", " fast (promise)", "."], None, "I'll act fast (promise).", []),
    ]
    for pieces, call, words, clips in replies:
        for streamed in (True, False):
            tb, sk, _ = _box("hothead")
            tb.clips = sorted(load_all()["hothead"].body.clips.all())  # act's enum (the session sets it)
            said = []
            sk.say = said.append

            class Streamer:
                n = 0

                def decide(self, messages, tools):  # the whole reply, as a server's parser would leave it
                    Streamer.n += 1
                    if Streamer.n > 1:
                        return Decision()
                    calls = [(call[0], json.loads(call[1]))] if call else []
                    return Decision("".join(pieces), *(calls[0] if calls else (None, {})), calls=calls)

                def stream(self, messages, tools, max_sentences=3, soft_chars=160):
                    Streamer.n += 1
                    if Streamer.n > 1:
                        return DecisionStream([{"choices": [{"delta": {"content": ""}}]}], 0)
                    return DecisionStream(_chunks(*pieces, tool=call), 0, tool_names=tools)

            t = Brain(tb, Streamer(), ROLE, load_all()["hothead"], stream_speech=streamed).hear("Hi!")
            assert " ".join(" ".join(said).split()) == words, (pieces, streamed, said)
            assert [r.args["clip"] for s in t.steps for r in s.shows] == clips, (pieces, streamed)


def test_backticked_plain_text_call():
    d = parse_message({"content": 'Not on the list.\n\n`act(clip="arms_crossed_glare")`'}, ["act"])
    assert (d.say, d.tool, d.args) == ("Not on the list.", "act", {"clip": "arms_crossed_glare"})


# 12-08 robot (cleanup, rookie, Gemma): the model said its answer AND called `act`; the act's receipt
# earned another decide round, and the model padded a second answer ("I'm sorry! I'm just waiting for
# your instructions...") that was spoken too -- two answers, twice the latency.
ANSWER = "I'm sorry, I can't do that. I can only put things that are on the table into the bin!"
PADDING = "I'm sorry! I'm just waiting for your instructions. Please tell me which items on the table you want me to put in the bin!"


def _spoken(b, text):
    said = []
    b.speech = said.append
    t = b.hear(text)
    return t, " ".join(" ".join(said).split())


class _Counting(ScriptedDecider):
    def __init__(self, script):
        super().__init__(script)
        self.n = 0

    def decide(self, messages, tools):
        self.n += 1
        return super().decide(messages, tools)


def test_a_line_with_a_body_clip_is_one_answer_not_two():
    for stream in (True, False):
        for clips in ([("act", {"clip": "attentive_idle"})],  # the first logged turn
                      [("act", {"clip": "attentive_idle"}), ("act", {"clip": "small_nod"})]):  # two clips at once
            tb, sk, w = _box()
            dec = _Counting([Decision(ANSWER, "act", dict(clips[0][1]), calls=clips),
                             Decision(PADDING, "act", {"clip": "small_nod"})])
            b = Brain(tb, dec, ROLE, load_all()["rookie"], stream_speech=stream)
            t, spoken = _spoken(b, "Can you get me a glass of milk?")  # (no menu word: no harness nudge)
            assert spoken == ANSWER and dec.n == 1, (stream, clips)
            assert t.said == [ANSWER] and t.calls == [f"act(clip={a['clip']})" for _, a in clips]
            assert len([r for r in tb.log if r.tool == "act"]) == len(clips) == len(t.steps[0].shows)
            # history: the clip calls + their results are valid tool pairs, and the turn ends on them
            ids = [c["id"] for c in b.msgs[-1 - len(clips)]["tool_calls"]]
            assert [m["tool_call_id"] for m in b.msgs[-len(clips):]] == ids


def test_the_nudge_after_an_answer_speaks_only_with_a_real_tool():
    # the logged line names a menu word ("can" on the table; "soda" here) and nothing is written down:
    # the harness nudges once. The padding that came back is not spoken; a line + a real tool is.
    for stream in (True, False):
        tb, sk, w = _box()
        dec = _Counting([Decision(ANSWER, "act", {"clip": "attentive_idle"}),
                         Decision(PADDING, "act", {"clip": "small_nod"}), Decision("Never asked.")])
        b = Brain(tb, dec, ROLE, load_all()["rookie"], stream_speech=stream)
        t, spoken = _spoken(b, "Can you get me a can of soda?")
        assert spoken == ANSWER and dec.n == 2 and t.said == [ANSWER], stream
        assert t.calls == ["act(clip=attentive_idle)"]  # the padding's clip isn't played either
        assert any("[harness]" in m["content"] for m in b.msgs if m["role"] == "user")
        assert b.msgs[-1] == {"role": "assistant", "content": ""}
        tb, sk, w = _box()
        dec = _Counting([Decision("Sure!", "act", {"clip": "small_nod"}),
                         Decision("Writing it down.", "order", {"items": "soda"}),
                         Decision("", "fetch", {"item": "soda"}), Decision("", "hand_over", {}),
                         Decision("Enjoy!")])
        t, spoken = _spoken(Brain(tb, dec, ROLE, load_all()["rookie"], stream_speech=stream), "A soda please")
        assert spoken == "Sure! Writing it down. Enjoy!" and w.order.served, stream


def test_the_second_logged_turn_is_one_answer_too():
    tb, sk, w = _box()
    dec = _Counting([Decision("I'm sorry, I didn't quite understand that.", "act", {"clip": "attentive_idle"}),
                     Decision(PADDING, "act", {"clip": "small_nod"})])
    t, spoken = _spoken(Brain(tb, dec, ROLE, load_all()["rookie"]), "Can you get me? I can also.")
    assert spoken == "I'm sorry, I didn't quite understand that." and dec.n == 1
    assert t.calls == ["act(clip=attentive_idle)"]


def test_a_body_clip_never_hides_a_real_call_in_the_same_reply():
    tb, sk, w = _box()
    dec = _Counting([Decision("Fries, coming up.", "act", {"clip": "small_nod"},
                              calls=[("act", {"clip": "small_nod"}), ("order", {"items": "fries"})]),
                     Decision("", "fetch", {"item": "fries"}), Decision("Here you go!", "hand_over", {}),
                     Decision("Enjoy!")])
    t = Brain(tb, dec, ROLE, load_all()["rookie"]).hear("Fries please")
    assert t.calls == ["act(clip=small_nod)", "order(items=fries)", "fetch(item=fries)", "hand_over()"]
    assert w.order.served and t.said == ["Fries, coming up.", "Here you go!", "Enjoy!"]


def test_a_line_with_a_clip_then_the_real_work_still_happens():
    # say + act with the order not started: the harness nudge (as for a bare line) gets the real tools
    tb, sk, w = _box()
    script = [Decision("Sure, fries!", "act", {"clip": "small_nod"}), Decision("", "order", {"items": "fries"}),
              Decision("", "fetch", {"item": "fries"}), Decision("", "hand_over", {}), Decision("Enjoy!")]
    t = Brain(tb, ScriptedDecider(script), ROLE, load_all()["rookie"]).hear("Fries please")
    assert t.calls == ["act(clip=small_nod)", "order(items=fries)", "fetch(item=fries)", "hand_over()"]
    assert w.order.served and t.said == ["Sure, fries!", "Enjoy!"]


def test_a_clip_with_no_words_still_lets_the_decider_speak():
    tb, sk, w = _box()
    dec = _Counting([Decision("", "act", {"clip": "small_nod"}), Decision("Hi! What can I get you?")])
    b = Brain(tb, dec, ROLE, load_all()["rookie"])
    t, spoken = _spoken(b, "Hello")
    assert spoken == "Hi! What can I get you?" and dec.n == 2 and t.calls == ["act(clip=small_nod)"]
    assert "[state]" in b.msgs[-2]["content"]  # the clip's result carries the state for the next round
    # clips only, again and again: it stops after two silent ones instead of looping
    tb, sk, w = _box()
    dec = _Counting([Decision("", "act", {"clip": "small_nod"})] * 6)
    t = Brain(tb, dec, ROLE, load_all()["rookie"]).hear("Hello")
    assert dec.n == 2 and t.said == []


def test_parse_keeps_every_tool_call():
    d = parse_message({"content": "On it!", "tool_calls": [
        {"function": {"name": "act", "arguments": '{"clip": "small_nod"}'}},
        {"function": {"name": "fetch", "arguments": '{"item": "fries"}'}}]})
    assert (d.tool, d.calls) == ("act", [("act", {"clip": "small_nod"}), ("fetch", {"item": "fries"})])
    # Gemma's own call markup, two calls written into the text
    d = parse_message({"content": 'On it!<|tool_call>call:act{clip:<|"|>small_nod<|"|>}<tool_call|>'
                                  '<|tool_call>call:fetch{item:<|"|>fries<|"|>}<tool_call|>'}, dialect="gemma4")
    assert d.say == "On it!" and d.calls == [("act", {"clip": "small_nod"}), ("fetch", {"item": "fries"})]


def test_a_tool_call_with_broken_arguments_is_a_call_the_toolbox_can_refuse():
    """The model's own output: arguments cut off mid-JSON, or not an object. That raised out of
    parse_message and ended the turn; now it's the call with no arguments ("fetch needs 'item'")."""
    for bad in ('{"item": "burg', '"burger"', "[1, 2]", "7", "null", ["burger"]):
        d = parse_message({"content": "On it!", "tool_calls": [{"function": {"name": "fetch", "arguments": bad}}]})
        assert (d.say, d.tool, d.args) == ("On it!", "fetch", {}), bad
    for calls in (["fetch"], [None], [{"function": "fetch"}], [{"function": {"name": ["fetch"]}}]):
        d = parse_message({"content": "Hm.", "tool_calls": calls})
        assert (d.say, d.tool, d.args) == ("Hm.", None, {}), calls
    for text in ('<tool_call>{"name": "fetch", "arguments": "burger"}</tool_call>', '<tool_call>{"name": 5}</tool_call>'):
        d = parse_message({"content": "Ok. " + text})
        assert d.say == "Ok." and d.args == {} and d.tool in (None, "fetch"), text
    tb, sk, _ = _box()  # ... and the toolbox says what's missing, with nothing run
    r = tb.call("fetch", {})
    assert r.status == "refused" and "needs 'item'" in r.say and not sk.calls
