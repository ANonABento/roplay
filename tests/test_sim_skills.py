"""The tools on the twin, end to end: drive, look, pick by a word for the item, carry it to the
counter, put it on the tray, slide the tray over; and the Slacker's shortcut into the bin."""

import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mink")
from roplay.sim.g2_model import G2_SRC  # noqa: E402

pytestmark = pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")


def _setup(persona):
    from roplay.orchestrator.tools import ToolBox
    from roplay.orchestrator.world import WorldState
    from roplay.persona import load_all
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills

    r = SimRobot(0, "demo_booth", start="counter")
    sk = SimSkills(r)
    w = WorldState(list(r.venue.stations), load_all()[persona], sk.lib)
    return r, w, ToolBox(w, sk)


def _clean(r, held=()):
    """Healthy, and the robot touched nothing but what it was holding."""
    others = [b for e in r.entries("bump") for b in e.data["what"] if b.split("|")[1] not in held]
    assert not others and not r.health() and not r.entries("dropped")


def test_serve_fries_on_the_tray():
    r, w, tb = _setup("rookie")
    assert tb.call("look", {"place": "fries"}).status == "failed"  # can't see it from the counter
    for name, args in [("go_to", {"place": "fries"}), ("look", {"place": "fries"}), ("pick", {"item": "fries"}),
                       ("go_to", {"place": "counter"}), ("place", {"item": "fries", "where": "tray"})]:
        rc = tb.call(name, args)
        assert rc.ok, (name, rc.say)
    assert w.on_tray == ["fry_carton_0"] and w.holding is None
    assert tb.log[3].data["skill"] == "pick_fry_carton" and tb.log[-1].args["style"] == "neat"
    rc = tb.call("hand_over", {"style": "slide"})
    assert rc.ok, rc.say
    assert rc.data["slid_m"] > 0.2 and rc.data["riders_kept"] == ["fry_carton_0"]
    assert w.on_tray == [] and "fry_carton_0" not in w.objects  # the customer's now
    _clean(r, held=("fry_carton_0", "tray_0"))


def test_slacker_bins_the_burger():
    r, w, tb = _setup("slacker")
    for name, args in [("go_to", {"place": "burgers"}), ("look", {"place": "burgers"}), ("pick", {"item": "burger"})]:
        assert tb.call(name, args).ok, name
    rc = tb.call("discard", {"item": "burger"})  # drives to the bin on its own
    assert rc.ok, rc.say
    assert w.at == "trash" and w.holding is None and w.memory.discarded_items == ["burger_box_0"]
    assert r.d.body("burger_box_0").xpos[2] < 0.3  # down in the bin
    _clean(r, held=("burger_box_0",))


def test_demo_slacker_interrupted_mid_lift_bins_the_burger_and_serves_soda():
    """The demo scene: 'Actually, a soda instead!' while lifting the burger -> held < 0.4 s, the
    Slacker's clip, burger in the bin, soda on the tray, tray slid over (decisions scripted)."""
    from roplay.orchestrator.decider import Decision as D, ScriptedDecider
    from roplay.orchestrator.session import twin_session

    plan = [D("Burger. Okay.", "order", {"items": "burger"}), D("", "fetch", {"item": "burger"}),
            D("*sigh* Soda. Sure.", "order", {"items": "soda"}), D("", "discard", {"item": "burger_box_0"}),
            D("", "fetch", {"item": "soda"}), D("", "hand_over", {}), D("")]
    s = twin_session(0, "slacker", [(0.0, "A burger on a tray, please."), ("pick:lift", "Actually, a soda instead!")],
                     ScriptedDecider(plan))
    turns = s.run()
    calls = [(st.decision.tool, st.receipt.status) for st in turns[0].steps if st.receipt]
    assert calls[1] == ("fetch", "stopped") and turns[0].interruptions == ["Actually, a soda instead!"]
    assert all(st == "done" for tool, st in calls if tool != "fetch" or calls.index((tool, st)) > 1)
    assert max(s.hold_latencies()) < 0.4
    assert [e.data["clip"] for e in s.robot.entries("act")][0] == "heavy_sigh"
    w = s.brain.tb.world
    assert w.memory.discarded_items == ["burger_box_0"] and w.order.items == ["soda"] and not w.on_tray
    assert not s.robot.health() and not s.robot.entries("dropped")
