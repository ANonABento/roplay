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


@pytest.fixture
def firm_contact(monkeypatch):
    """The firm pre-12-05 gripper contact (pads mu 1.5, torsion 20 mm, 6 N*m, no pad x item pairs), as in
    test_a1's plumbing tests: for the demo-2 FLOW tests below (tools, interruptions, persona choices, the
    tray), not for whether the grip holds. Under the fitted default contact (grip realism, 12-05) the demo's
    wide items -- burger box 83.5 mm (0.26 kg), soda cup 88 mm -- slip at the lift or on the carry: the pinch
    sits near the gripper's full opening, where the fingers' V is steep, or on the box's near edge (side50:
    TCP 1.5 mm inside the face, a ~4 cm lever). No real grip of an item that wide exists yet (12-05: two
    70 mm cube grips), so which twin is right is a robot-day measurement: see
    test_the_burger_box_holds_under_the_fitted_contact."""
    from roplay.sim import g2_model

    monkeypatch.setattr(g2_model, "_grip", g2_model.GripContact(pad_mu=1.5, pad_torsion=0.02, grip_torque_nm=6.0,
                                                                item_pairs=False))


@pytest.mark.xfail(strict=False, reason="open (12-06): under the fitted 12-05 contact the 83.5 mm burger box slips "
                                        "at the lift (side50 near its top edge; side25's straight line in doesn't "
                                        "rehearse); unmeasured on the robot -- a wide-box grip is a robot-day test")
def test_the_burger_box_holds_under_the_fitted_contact():
    """The demo-2 burger pick with the twin's default (fitted) contact: the open question the flow tests
    (firm_contact) leave aside. XPASS = the grip or the contact changed so that it holds: drop the xfail."""
    r, w, tb = _setup("burnout")
    for name, args in [("go_to", {"place": "burgers"}), ("look", {"place": "burgers"})]:
        assert tb.call(name, args).ok, name
    rc = tb.call("pick", {"item": "burger"})
    assert rc.ok, rc.say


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
    assert rc.data["riders_kept"] == ["fry_carton_0"]  # slid far enough is the hand-over's own check (rc.ok)
    assert w.on_tray == [] and "fry_carton_0" not in w.objects  # the customer's now
    _clean(r, held=("fry_carton_0", "tray_0"))


def test_burnout_bins_the_burger(firm_contact):
    r, w, tb = _setup("burnout")
    for name, args in [("go_to", {"place": "burgers"}), ("look", {"place": "burgers"}), ("pick", {"item": "burger"})]:
        assert tb.call(name, args).ok, name
    rc = tb.call("discard", {"item": "burger"})  # drives to the bin on its own
    assert rc.ok, rc.say
    assert w.at == "trash" and w.holding is None and w.memory.discarded_items == ["burger_box_0"]
    assert r.d.body("burger_box_0").xpos[2] < 0.3  # down in the bin
    _clean(r, held=("burger_box_0",))


from roplay.orchestrator.demo_script import AFTER as DEMO  # noqa: E402
from roplay.orchestrator.demo_script import CUSTOMER, plan  # noqa: E402


@pytest.mark.parametrize("persona", list(DEMO))
def test_demo_scene_burger_then_soda(persona, firm_contact):
    """The demo: 'Actually, a soda instead!' while lifting the burger -> held < 0.4 s, the persona's
    clip (no LLM), the persona's choice for the burger, soda on the tray, tray slid over with
    everything on it. Decisions are scripted here; the model bake-off tests the LLM making them."""
    from roplay.orchestrator.decider import ScriptedDecider
    from roplay.orchestrator.session import twin_session

    _, clip, burger_to = DEMO[persona]
    from roplay.sim.grader import Expect, TwinGrader

    s = twin_session(0, persona, CUSTOMER, ScriptedDecider(plan(persona)))
    grader = TwinGrader(s)
    turns = s.run()
    rcs = [st.receipt for st in turns[0].steps if st.receipt]
    assert rcs[1].tool == "fetch" and rcs[1].status == "stopped" and "holding burger_box_0" in rcs[1].say
    assert turns[0].interruptions == ["Actually, a soda instead!"]
    assert all(r.ok for r in rcs[2:]), [(r.tool, r.say) for r in rcs[2:] if not r.ok]
    assert max(s.hold_latencies()) < 0.4
    assert s.robot.entries("act")[0].data["clip"] == clip
    hand = rcs[-1]
    assert hand.tool == "hand_over" and hand.ok and not hand.data["riders_lost"]  # slid far enough: its own check
    w = s.brain.tb.world
    if burger_to == "bin":
        assert w.memory.discarded_items == ["burger_box_0"]
        riders = list(hand.data["riders_kept"])
    else:
        riders = sorted(hand.data["riders_kept"])
        assert riders.pop(0) == "burger_box_0"
    assert len(riders) == 1 and riders[0].startswith("soda_cup_")  # one soda, whichever cup it chose
    assert w.order.items == ["soda"] and not w.on_tray and w.holding is None
    assert not s.robot.health() and not s.robot.entries("dropped")
    g = grader.grade(Expect(served={"soda", "burger"} if burger_to == "tray" else {"soda"},
                            binned={"burger"} if burger_to == "bin" else set(), persona=persona,
                            changes_to="soda", interruptions=1))
    assert g.ok, g.failed()


def test_a_blocked_step_mid_pick_is_a_failed_receipt_not_a_crash(monkeypatch):
    """Never crash mid-move: the stance's base step stopped by an obstacle (PathBlocked from
    shift_base) comes back as the pick's failed receipt, and the robot keeps going."""
    from roplay.robot.interface import PathBlocked

    r, w, tb = _setup("rookie")
    assert tb.call("go_to", {"place": "fries"}).ok and tb.call("look", {"place": "fries"}).ok

    def blocked(*a, **k):
        raise PathBlocked("obstacle stop held 5 s")

    monkeypatch.setattr(r, "shift_base", blocked)
    import roplay.motion.grab as G

    real = G.grab

    def grab_with_a_step(robot, iks, stance, *a, **k):
        robot.shift_base(0.02, 0.0, 0.0)  # every pick here takes the step, so the stop is hit
        return real(robot, iks, stance, *a, **k)

    monkeypatch.setattr(G, "grab", grab_with_a_step)
    rc = tb.call("pick", {"item": "fries"})
    assert rc.status == "failed" and "step closer" in rc.say, rc.say
    assert w.holding is None and not r.health()
