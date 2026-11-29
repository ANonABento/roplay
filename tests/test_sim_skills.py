"""The tools on the twin: drive, look, pick by a word for the item, carry it to another table."""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mink")
from roplay.sim.g2_model import G2_SRC  # noqa: E402

pytestmark = pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")


def test_fetch_fries_to_the_counter_through_the_tools():
    from roplay.orchestrator.tools import ToolBox
    from roplay.orchestrator.world import WorldState
    from roplay.persona import load_all
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills

    r = SimRobot(0, "demo_booth", start="counter")
    sk = SimSkills(r)
    w = WorldState(list(r.venue.stations), load_all()["rookie"], sk.lib)
    tb = ToolBox(w, sk)
    assert tb.call("look", {"place": "fries"}).status == "failed"  # can't see it from the counter
    assert tb.call("go_to", {"place": "fries"}).ok
    assert "fry_carton_0" in tb.call("look", {"place": "fries"}).say
    r_pick = tb.call("pick", {"item": "fries"})
    assert r_pick.ok, r_pick.say
    assert r_pick.data["skill"] == "pick_fry_carton" and w.holding == "fry_carton_0"
    r_go = tb.call("go_to", {"place": "counter"})
    assert r_go.ok, r_go.say
    # still in the hand, up above the counter's height, and the robot touched nothing else
    assert r.d.body("fry_carton_0").xpos[2] > 0.95
    others = [b for e in r.entries("bump") for b in e.data["what"] if not b.endswith("|fry_carton_0")]
    assert not others and not r.health()
    assert "In hand: fry_carton_0" in w.render(sk.now()) and "At: counter" in w.render(sk.now())
