"""The live table job's real-arm guards (twin robot; scripted decider): a fresh look per real pick, a
system PAUSE that pauses the move instead of cancelling it, no way home holding the item or after
the robot refused."""

import threading
from pathlib import Path

import pytest

from roplay.orchestrator.decider import Decision, ScriptedDecider
from roplay.voice import table_live
from roplay.voice.brain_link import BrainVoice
from roplay.voice.system_state import PAUSE, RUN, SystemState, follow
from roplay.voice.table_live import TableLive

SCENE = str(Path(__file__).resolve().parents[1] / "data" / "robot" / "a4" / "demo_table.yaml")


def _table(monkeypatch, tmp_path, decide=lambda m: Decision("hi")):
    monkeypatch.setattr(table_live, "DATA", tmp_path)
    t = TableLive.open(SCENE, "rookie", ScriptedDecider(decide), arm="twin", readback=False)
    return t, BrainVoice(t.brain)


def test_a_real_session_needs_a_fresh_eyes_look():
    with pytest.raises(RuntimeError, match="fresh eyes look"):
        TableLive.open(SCENE, "rookie", ScriptedDecider(lambda m: Decision("hi")), arm="real")  # before any GDK


def test_a_system_pause_pauses_the_move_a_person_still_holds_it(monkeypatch, tmp_path):
    t, bv = _table(monkeypatch, tmp_path)
    t.on_system("pause")
    t.brain.cancel.set()  # the pause cut the reply: the brain's cancel is set
    assert not t.reflex.cancelled()  # ... but that is the system's: the move isn't held as a cut-in
    t.on_system("resume")
    assert not t.brain.cancel.is_set()  # RESUME: the move (and the turn) carry on
    t.brain.cancel.set()  # the person barges in after RESUME
    assert t.reflex.cancelled()
    t.on_system("pause")
    t.brain.cancel.set()  # the pause's own cut sets it once more (SystemState's follow does, every PAUSE) ...
    t.on_system("resume")
    assert t.brain.cancel.is_set() and t.reflex.cancelled()  # ... set before the pause: stays the person's


def test_follow_tells_the_brain_before_the_cut():
    seen = []

    class Brain:
        cancel = threading.Event()

        def on_system(self, what):
            seen.append((what, self.cancel.is_set()))

    class Respond:
        brain = Brain()

    gate = [("pause", "console PAUSE", 1.0)]
    s = SystemState(read=lambda: gate[0], t0=0.0, clock=lambda: 2.0)
    follow(s, respond=Respond())
    assert s.poll() == PAUSE
    gate[0] = None
    assert s.poll() == RUN
    assert seen == [("pause", False), ("resume", True)]  # told before the cut set the cancel


def test_each_real_pick_needs_the_look_fresh(monkeypatch, tmp_path):
    t, bv = _table(monkeypatch, tmp_path)
    t.real = True  # (the guard only; the twin arm stands in)
    r = t.call("fetch", {"item": "can"})
    assert r.status == "refused" and "look at the table again" in r.say and t.out["stale_refusals"]
    looked = []
    t.look = lambda: looked.append(1) or SCENE  # the eyes hook: still not a fresh look
    assert t.call("pick", {"item": "can"}).status == "refused" and looked
    assert t.call("order", {"items": "can"}).status != "refused"  # tools that don't reach in are fine


def test_no_way_home_after_a_refusal_or_holding_the_item(monkeypatch, tmp_path):
    from roplay.sim import rehearse

    t, bv = _table(monkeypatch, tmp_path)
    t.real = True
    monkeypatch.setattr(rehearse, "recover", lambda *a, **k: pytest.fail("must not move on its own"))

    class HalRefused(RuntimeError):
        pass

    def call(name, args=None):
        raise HalRefused("joint_servo_control returned non-zero")

    monkeypatch.setattr(t, "_stale", lambda: None)
    t._call = call
    r = t.call("place", {"item": "can", "where": "table"})
    assert r.status == "failed" and t.down and "HalRefused" in t.out["no_recover"]
    t2, _ = _table(monkeypatch, tmp_path)
    t2.skills.held = type("H", (), {"item": "can_0"})()
    out = t2.close()
    assert "can_0" in out["home_skipped"] and "home_ok" not in out
