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


from roplay.orchestrator.decider import Decision as D  # noqa: E402

DEMO = {  # persona: (scripted decisions after the interruption, clip, what happens to the burger)
    "hothead": ([D("Seriously? Fine. This one's going on the tray first.", "order", {"items": "soda"}),
                 D("", "go_to", {"place": "counter"}), D("", "place", {"item": "burger_box_0", "where": "tray"}),
                 D("", "fetch", {"item": "soda"}), D("There. Happy?", "hand_over", {})], "hmph_head_snap", "tray"),
    "rookie": ([D("A soda instead of the burger, right? I'll set the burger down on the tray.", "order", {"items": "soda"}),
                D("", "go_to", {"place": "counter"}), D("", "place", {"item": "burger_box_0", "where": "tray"}),
                D("The burger's on the tray. Getting your soda now!", "fetch", {"item": "soda"}),
                D("Here you go, enjoy!", "hand_over", {})], "quick_nod", "tray"),
    "slacker": ([D("*sigh* Soda. Sure.", "order", {"items": "soda"}), D("", "discard", {"item": "burger_box_0"}),
                 D("", "fetch", {"item": "soda"}), D("", "hand_over", {})], "heavy_sigh", "bin"),
}


@pytest.mark.parametrize("persona", list(DEMO))
def test_demo_scene_burger_then_soda(persona):
    """The demo: 'Actually, a soda instead!' while lifting the burger -> held < 0.4 s, the persona's
    clip (no LLM), the persona's choice for the burger, soda on the tray, tray slid over with
    everything on it. Decisions are scripted here; the model bake-off tests the LLM making them."""
    from roplay.orchestrator.decider import ScriptedDecider
    from roplay.orchestrator.session import twin_session

    after, clip, burger_to = DEMO[persona]
    plan = [D("", "order", {"items": "burger"}), D("", "fetch", {"item": "burger"})] + after + [D("")]
    s = twin_session(0, persona, [(0.0, "A burger on a tray, please."), ("pick:lift", "Actually, a soda instead!")],
                     ScriptedDecider(plan))
    turns = s.run()
    rcs = [st.receipt for st in turns[0].steps if st.receipt]
    assert rcs[1].tool == "fetch" and rcs[1].status == "stopped" and "holding burger_box_0" in rcs[1].say
    assert turns[0].interruptions == ["Actually, a soda instead!"]
    assert all(r.ok for r in rcs[2:]), [(r.tool, r.say) for r in rcs[2:] if not r.ok]
    assert max(s.hold_latencies()) < 0.4
    assert s.robot.entries("act")[0].data["clip"] == clip
    hand = rcs[-1]
    assert hand.tool == "hand_over" and hand.data["slid_m"] > 0.2 and not hand.data["riders_lost"]
    w = s.brain.tb.world
    if burger_to == "bin":
        assert w.memory.discarded_items == ["burger_box_0"] and hand.data["riders_kept"] == ["soda_cup_2"]
    else:
        assert sorted(hand.data["riders_kept"]) == ["burger_box_0", "soda_cup_2"]
    assert w.order.items == ["soda"] and not w.on_tray and w.holding is None
    assert not s.robot.health() and not s.robot.entries("dropped")
