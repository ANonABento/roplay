"""Tools + receipts against a fake backend: names only, bad names refused with the valid ones,
world state changes only on receipts, memory decay makes the robot unsure."""

from typing import List, Tuple

from roplay.orchestrator.tools import ToolBox
from roplay.orchestrator.world import WorldState
from roplay.persona import load_all
from roplay.skills import load_library
from roplay.storage.schemas import PerceivedObject, Receipt

PLACES = ["counter", "drinks", "fries", "burgers", "trash"]


def _obj(oid, label, station, x=0.0):
    return PerceivedObject(object_id=oid, label=label, station=station, pose=(x, 0, 0.8, 0), extents=(0.1, 0.04, 0.11),
                           shape="box", source="sim_truth")


class FakeSkills:
    def __init__(self):
        self.t = 0.0
        self.calls: List[tuple] = []
        self.seen = {"fries": [_obj("fry_carton_0", "fry carton", "fries"), _obj("fry_carton_1", "fry carton", "fries", 0.1)],
                     "drinks": [_obj("soda_cup_0", "soda cup", "drinks")]}
        self.pick_fails = False

    def now(self):
        return self.t

    def wait(self, dt):
        self.t += max(0.0, dt)

    def _r(self, tool, say, status="done", **kw):
        self.t += 1.0
        return Receipt(tool=tool, status=status, say=say, **kw)

    def go_to(self, place):
        self.calls.append(("go_to", place))
        return self._r("go_to", f"Docked at {place}.")

    def look(self, place) -> Tuple[Receipt, list]:
        self.calls.append(("look", place))
        objs = self.seen.get(place, [])
        return self._r("look", f"Seen: {', '.join(o.object_id for o in objs) or 'nothing'}."), objs

    def pick(self, obj):
        self.calls.append(("pick", obj.object_id))
        if self.pick_fails:
            return self._r("pick", "Missed at close: gripper shut empty.", "failed", stage="close")
        return self._r("pick", f"Holding {obj.object_id}.")

    def place(self, obj, where, skill_id):
        self.calls.append(("place", obj.object_id, where, skill_id))
        return self._r("place", f"{obj.object_id} on {where}.")

    def discard(self, obj):
        self.calls.append(("discard", obj.object_id))
        return self._r("discard", f"{obj.object_id} in the bin.")

    def hand_over(self, skill_id):
        self.calls.append(("hand_over", skill_id))
        return self._r("hand_over", "Tray slid to the customer.")

    def say(self, text):
        return self._r("say", "Done.")

    def act(self, clip):
        return self._r("act", "Done.")


def _box(persona="rookie"):
    sk = FakeSkills()
    w = WorldState(PLACES, load_all()[persona], load_library())
    return ToolBox(w, sk, clips=["hmph", "nod"]), sk, w


def test_bad_names_are_refused_with_the_choices_and_nothing_moves():
    tb, sk, _ = _box()
    r = tb.call("go_to", {"place": "kitchen"})
    assert r.status == "refused" and "counter" in r.say and not sk.calls
    assert tb.call("fly", {}).status == "refused"
    r = tb.call("pick", {"item": "milkshake"})
    assert r.status == "refused" and "no milkshake known" in r.say.lower() and not sk.calls
    assert tb.call("act", {"clip": "backflip"}).status == "refused"


def test_order_flow_updates_the_world_from_receipts():
    tb, sk, w = _box()
    tb.call("go_to", {"place": "fries"})
    tb.call("look", {"place": "fries"})
    r = tb.call("pick", {"item": "fries"})  # a word, resolved to a seen item
    assert r.ok and w.holding == "fry_carton_0" and r.args == {"item": "fry_carton_0"}
    assert tb.call("pick", {"item": "fry_carton_1"}).status == "refused"  # one hand busy
    r = tb.call("place", {"item": "fries", "where": "tray"})  # the word for what's in hand; drives to the counter
    assert r.ok and r.args["style"] == "neat" and w.at == "counter"  # Rookie's default
    assert sk.calls[-2:] == [("go_to", "counter"), ("place", "fry_carton_0", "tray", "quick_place")]
    assert w.holding is None and w.on_tray == ["fry_carton_0"]
    assert tb.call("hand_over", {"style": "slide"}).ok and w.on_tray == []
    assert ("place", "fry_carton_0", "tray", "quick_place") in sk.calls


def test_failed_pick_leaves_the_hand_empty():
    tb, sk, w = _box()
    tb.call("go_to", {"place": "fries"})
    tb.call("look", {"place": "fries"})
    sk.pick_fails = True
    r = tb.call("pick", {"item": "fry_carton_1"})
    assert r.status == "failed" and r.stage == "close" and w.holding is None


def test_persona_default_place_style_and_discard():
    tb, sk, w = _box("hothead")
    for c in (("go_to", "fries"), ("look", "fries")):
        tb.call(c[0], {"place": c[1]})
    tb.call("pick", {"item": "fry_carton_0"})
    tb.call("go_to", {"place": "counter"})
    assert tb.call("place", {"item": "fry_carton_0", "where": "tray"}).args["style"] == "firm"
    tb.call("go_to", {"place": "fries"})
    tb.call("pick", {"item": "fry_carton_1"})
    assert tb.call("discard", {"item": "fry_carton_1"}).ok
    assert w.memory.discarded_items == ["fry_carton_1"] and "fry_carton_1" not in w.objects


def test_slacker_forgets_where_things_are():
    tb, sk, w = _box("slacker")
    tb.call("look", {"place": "drinks"})
    sk.t += 60.0  # a minute later
    tb.call("go_to", {"place": "drinks"})
    r = tb.call("pick", {"item": "soda cup"})
    assert r.status == "refused" and "not sure" in r.say and "look first" in r.say
    assert "not sure" in w.render(sk.t)


def test_items_that_vanish_are_forgotten_on_the_next_look():
    tb, sk, w = _box()
    tb.call("look", {"place": "fries"})
    sk.seen["fries"] = sk.seen["fries"][1:]  # someone took fry_carton_0
    tb.call("look", {"place": "fries"})
    assert "fry_carton_0" not in w.objects and "fry_carton_1" in w.objects


def test_schemas_list_current_names():
    tb, _, _ = _box()
    s = {f["function"]["name"]: f["function"]["parameters"] for f in tb.schemas()}
    assert s["go_to"]["properties"]["place"]["enum"] == PLACES
    assert s["place"]["properties"]["where"]["enum"][0] == "tray"
    assert "style" not in s["place"]["properties"] and "style" not in s["hand_over"]["properties"]  # persona's call
    assert "say" not in s  # speech is the reply text


def test_the_same_failure_twice_says_so():
    tb, sk, w = _box()
    tb.call("go_to", {"place": "fries"})
    tb.call("look", {"place": "fries"})
    sk.pick_fails = True
    assert "won't help" not in tb.call("pick", {"item": "fry_carton_0"}).say
    assert "won't help" in tb.call("pick", {"item": "fry_carton_0"}).say


def test_order_none_cancels():
    from roplay.orchestrator.bakeoff import hard_episodes, run_episode
    from roplay.orchestrator.decider import Decision, ScriptedDecider
    ep = next(e for e in hard_episodes() if e.name == "hard/cancel/hothead")
    b, sk = run_episode(ep, ScriptedDecider([Decision("", "order", {"items": "fries"}), Decision("", "fetch", {"item": "fries"}),
                                             Decision("Okay.", "order", {"items": "none"}), Decision("", "discard", {"item": "fries"}),
                                             Decision("")]))
    assert b.tb.world.order.items == [] and "nothing" in b.tb.world.order.changes[-1]
    assert sk.binned and not sk.served


def _hard_run(name, decisions):
    from roplay.orchestrator.bakeoff import hard_episodes, run_episode
    from roplay.orchestrator.decider import Decision, ScriptedDecider
    ep = next(e for e in hard_episodes() if e.name == name)
    return run_episode(ep, ScriptedDecider([Decision(t, n, a) if n else Decision(t) for t, n, a in decisions]))


def test_order_keeps_what_is_on_the_menu():
    b, _ = _hard_run("hard/part_off_menu/rookie", [("", "order", {"items": "milkshake, fries"}), ("", None, None)])
    r = next(x for x in b.tb.log if x.tool == "order")
    assert r.status == "done" and b.tb.world.order.items == ["fries"] and "milkshake" in r.say


def test_second_order_flags_repeated_items():
    b, _ = _hard_run("hard/second_order/rookie", [("", "order", {"items": "fries"}), ("", "fetch", {"item": "fries"}),
                                                  ("", "hand_over", {}), ("", None, None),
                                                  ("", "order", {"items": "fries, soda"}), ("", None, None)])
    r = [x for x in b.tb.log if x.tool == "order"][-1]
    assert "already handed over" in r.say and "only the new items" in r.say


def test_pick_retry_cap():
    from roplay.orchestrator.tools import PICK_CAP
    b, sk = _hard_run("hard/keeps_failing/rookie", [("", "order", {"items": "fries"})]
                      + [("", "fetch", {"item": "fries"})] * 5 + [("", None, None)])
    assert b.tb.failed_picks["fries"] >= PICK_CAP
    assert b.tb.log[-1].status == "refused" and "Gave up" in b.tb.log[-1].say
    assert b.tb.todo().startswith("tell the customer")
