"""Reflex lane: the customer's lines, the hold timing, and the brain getting the words mid-turn."""

import pytest

from roplay.orchestrator.reflex import DETECT_S, Ears, Reflex, ScriptedCustomer


def test_lines_trigger_on_time_or_activity_and_words_come_later():
    c = ScriptedCustomer([(0.0, "A burger please."), ("pick:lift", "Actually, a soda instead!")])
    c.poll(0.0)
    assert c.said == 1 and c.ears.take(0.1) == []  # still talking
    assert c.ears.take(5.0) == ["A burger please."]
    c.poll(10.0, "pick:grasp:burger_box_0")
    assert c.said == 1
    c.poll(11.0, "pick:lift:burger_box_0")
    assert c.said == 2 and c.done()


def test_reflex_holds_once_per_line_after_the_detector_delay():
    c = ScriptedCustomer([(1.0, "Wait, stop!")])
    held = []
    r = Reflex(c, on_hold=held.append)
    assert r(0.5) is None and r(1.0) is None  # said at 1.0, not detected yet
    assert r(1.0 + DETECT_S) and held and held[0].text == "Wait, stop!"
    assert r(2.0) is None  # once per line
    assert r.held[0][1] - r.held[0][0].onset == pytest.approx(DETECT_S)


def test_lines_said_while_idle_never_hold_later():
    c = ScriptedCustomer([(0.0, "Hi")])
    r = Reflex(c)
    c.poll(0.0)
    assert r(5.0) is None  # the robot only started moving long after


def test_brain_gets_the_interruption_after_the_stopped_receipt():
    from roplay.orchestrator.brain import Brain
    from roplay.orchestrator.decider import Decision, ScriptedDecider
    from roplay.orchestrator.tools import ToolBox
    from roplay.orchestrator.world import WorldState
    from roplay.persona import load_all
    from roplay.role import load_role
    from roplay.skills import load_library
    from roplay.storage.schemas import Receipt
    from tests.test_tools import PLACES, FakeSkills

    class Stoppy(FakeSkills):
        def pick(self, obj):
            ears.hear("Actually, a soda instead!", self.t)
            self.t += 0.3
            return Receipt(tool="pick", status="stopped", say="Stopped picking at lift: holding it.",
                           data={"holding": obj.object_id, "at": "burgers"})

    ears = Ears()
    sk = Stoppy()
    w = WorldState(PLACES, load_all()["burnout"], load_library())
    tb = ToolBox(w, sk, menu=load_role().menu, stock={"burger box": "burgers"})
    from tests.test_tools import _obj
    sk.seen["burgers"] = [_obj("burger_box_0", "burger box", "burgers")]
    script = [Decision("", "fetch", {"item": "burger"}), Decision("*sigh*", "discard", {"item": "burger_box_0"}),
              Decision("")]
    b = Brain(tb, ScriptedDecider(script), load_role(), load_all()["burnout"], ears=ears)
    t = b.hear("Burger please")
    assert t.interruptions == ["Actually, a soda instead!"]
    assert t.steps[0].receipt.status == "stopped" and w.holding is None  # binned after the stop
    user = [m["content"] for m in b.msgs if m["role"] == "user"]
    assert any(u.startswith("Customer (just now): Actually, a soda instead!") for u in user)
