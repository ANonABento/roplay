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


def test_slacker_skips_the_look_when_it_remembers():
    tb, sk, w = _box("slacker")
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
    assert "bin" in prompts["slacker"] and "confirm" in prompts["rookie"] and "push back" in prompts["hothead"]
