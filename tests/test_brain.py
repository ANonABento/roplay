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


def test_fetch_failure_is_unsure_and_rookie_retries_once():
    tb, sk, w = _box("rookie")
    sk.pick_fails = True
    r = tb.call("fetch", {"item": "fries"})
    assert r.status == "failed" and r.say.startswith("Unsure: fetch fries stopped at pick")
    assert [c[0] for c in sk.calls].count("pick") == 2  # looked again and retried
    tb2, sk2, _ = _box("hothead")
    sk2.pick_fails = True
    tb2.call("fetch", {"item": "fries"})
    assert [c[0] for c in sk2.calls].count("pick") == 1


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


def test_backticked_plain_text_call():
    d = parse_message({"content": 'Not on the list.\n\n`act(clip="arms_crossed_glare")`'}, ["act"])
    assert (d.say, d.tool, d.args) == ("Not on the list.", "act", {"clip": "arms_crossed_glare"})
