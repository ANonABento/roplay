"""A4: the brain at the table on the twin (scripted decider, no LLM)."""

from pathlib import Path

from roplay.orchestrator.decider import Decision, ScriptedDecider
from roplay.orchestrator.table_job import table_menu, table_session
from roplay.sim.tabletop import load

SCENE = Path(__file__).resolve().parents[1] / "data" / "robot" / "a4" / "demo_table.yaml"


def _where(s, meas, name):
    p = s.robot.d.body(name).xpos
    b = meas.bin
    return "bin" if abs(p[0] - b.x) < b.size[0] / 2 and abs(p[1] - b.y) < b.size[1] / 2 and p[2] < b.z + b.size[2] \
        else "table"


def test_menu_comes_from_the_table():
    assert table_menu(load(SCENE)) == {"sock roll": "sock roll", "can": "can"}


def test_change_of_mind_mid_lift_puts_it_back_and_bins_the_new_one():
    """'Wait, not the sock, the can!' at the lift: the arm holds, the hint says hear them out (not
    'discard the sock'), the sock goes back where it was picked from, the can goes in the bin."""
    meas = load(SCENE)
    hints = []

    def decide(msgs):
        hints.append(" ".join(str(m.get("content") or "") for m in msgs))
        n = len([m for m in msgs if m["role"] == "assistant"])
        return [Decision("Sure.", "order", {"items": "sock roll"}), Decision("", "fetch", {"item": "sock roll"}),
                Decision("Oh, the can.", "order", {"items": "can"}),
                Decision("", "place", {"item": "sock roll", "where": "table"}),
                Decision("", "fetch", {"item": "can"}), Decision("Done.")][min(n, 5)]

    s = table_session(meas, "rookie", [(0.0, "Put the sock in the bin."), ("pick:lift", "Wait, not the sock, the can!")],
                      decider=ScriptedDecider(decide))
    turns = s.run()
    rc = [st.receipt for t in turns for st in t.steps if st.receipt is not None]
    assert [r.status for r in rc] == ["done", "stopped", "done", "done", "done"], [(r.tool, r.status, r.say) for r in rc]
    assert any("cut in while you hold sock_roll_0" in h for h in hints)
    assert s.hold_latencies() and max(s.hold_latencies()) < 0.4
    assert _where(s, meas, "can_0") == "bin" and _where(s, meas, "sock_roll_0") == "table"
