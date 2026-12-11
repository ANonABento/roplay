"""Demo 1 live: the voice loop driving the table job (twin; scripted decider, no LLM, no audio)."""

from pathlib import Path

import pytest

from roplay.orchestrator.decider import Decision, ScriptedDecider
from roplay.voice import table_live
from roplay.voice.brain_link import BrainVoice
from roplay.voice.table_live import LiveReflex, TableLive

SCENE = str(Path(__file__).resolve().parents[1] / "data" / "robot" / "a4" / "demo_table.yaml")


def test_reflex_holds_once_and_forgets_old_trips():
    t = [0.0]
    r = LiveReflex(clock=lambda: t[0])
    stopped = []
    r.on_trip = lambda: stopped.append(1)
    r.trip("hi")  # nothing moving: no brain stop, and too old by the time a move starts
    assert not stopped
    t[0] = 1.0
    assert r(5.0) is None
    r.moving = lambda: True
    r.trip("wait!")
    assert stopped == [1] and r(5.1) == "wait!" and r(5.2) is None  # once
    assert r.held == [{"why": "wait!", "t": 5.1}]


def test_a_cut_turn_holds_a_move_that_starts_after_the_trip_went_stale():
    """12-04: the person cut in while the twin's fetch was still being planned (nothing moving: the
    trip is dropped as old news), so the move then ran out in full. A cancelled brain turn holds it."""
    t = [0.0]
    r = LiveReflex(clock=lambda: t[0])
    cut = [False]
    r.cancelled = lambda: cut[0]
    r.trip("wait")
    t[0] = 1.0
    assert r(1.0) is None  # old news, and the turn goes on
    cut[0] = True  # the voice cancelled the brain's turn
    assert r(1.1) == "the person cut in" and r.held[-1] == {"why": "the person cut in", "t": 1.1}


def _table(monkeypatch, tmp_path, decide):
    monkeypatch.setattr(table_live, "DATA", tmp_path)
    t = TableLive.open(SCENE, "rookie", ScriptedDecider(decide), arm="twin", readback=False)
    return t, BrainVoice(t.brain)


def _say(bv, text):
    return "".join(p or "" for p in bv.stream(text))


def test_speech_mid_lift_holds_the_arm_and_the_brain_waits_for_the_words(monkeypatch, tmp_path):
    """'Wait!' heard while the sock is being lifted: the arm holds, the fetch says stopped, and the
    brain makes no new decision (no re-fetch) until the person's words arrive as the next turn."""
    n = []

    def decide(msgs):
        n.append(1)
        k = len([m for m in msgs if m["role"] == "assistant"])
        return [Decision("Sure.", "order", {"items": "sock roll"}), Decision("", "fetch", {"item": "sock roll"}),
                Decision("Oh, the can.", "order", {"items": "can"}),
                Decision("", "place", {"item": "sock roll", "where": "table"}),
                Decision("", "fetch", {"item": "can"}), Decision("Done.")][min(k, 5)]

    t, bv = _table(monkeypatch, tmp_path, decide)
    inner = t.robot.reflex

    def ears(now):  # the voice loop's barge-in hold, as the robot reaches the lift
        if t.skills.activity.startswith("pick:lift") and not t.reflex.held:
            t.reflex.trip("customer said 'wait'")
        return inner(now)

    t.robot.reflex = ears
    _say(bv, "Put the sock in the bin.")
    bv._worker.join(60)
    rc = [s.receipt for s in t.brain.turns[-1].steps if s.receipt]
    assert [r.status for r in rc] == ["done", "stopped"], [(r.tool, r.status, r.say) for r in rc]
    assert len(n) == 2  # the stop ended the turn: nothing decided on stale information
    assert t.brain.tb.world.holding == "sock_roll_0"
    _say(bv, "Wait, not the sock, the can!")
    bv._worker.join(60)
    rc = [s.receipt for s in t.brain.turns[-1].steps if s.receipt]
    assert [(r.tool, r.status) for r in rc] == [("order", "done"), ("place", "done"), ("fetch", "done")]
    out = t.close(bv)
    assert out.get("home_ok") and list(tmp_path.glob("a4/*_live_twin.json"))


def test_an_operator_stop_takes_the_arm_out_of_service(monkeypatch, tmp_path):
    """MotionStopped mid-fetch: a failed receipt, every later tool refused, no trip home (the arm
    waits for the operator)."""

    def decide(msgs):
        k = len([m for m in msgs if m["role"] == "assistant"])
        return [Decision("", "order", {"items": "can"}), Decision("", "fetch", {"item": "can"}),
                Decision("", "fetch", {"item": "can"}), Decision("The arm stopped, sorry.")][min(k, 3)]

    t, bv = _table(monkeypatch, tmp_path, decide)

    class MotionStopped(RuntimeError):
        pass

    real_call = t._call

    def call(name, args=None):
        if name == "fetch":
            raise MotionStopped("STOP pressed")
        return real_call(name, args)

    t._call = call
    _say(bv, "Bin the can.")
    bv._worker.join(60)
    rc = [s.receipt for s in t.brain.turns[-1].steps if s.receipt]
    assert [(r.tool, r.status) for r in rc] == [("order", "done"), ("fetch", "failed"), ("fetch", "refused")]
    assert "out of service" in rc[-1].say and t.down
    out = t.close(bv)
    assert out["held_for_operator"] and "home_ok" not in out


def test_unknown_arm_is_refused():
    with pytest.raises(ValueError):
        TableLive.open(SCENE, "rookie", ScriptedDecider(lambda m: Decision("hi")), arm="hologram")


def test_a_tube_trip_comes_home_on_its_own_once_then_holds(monkeypatch, tmp_path):
    """12-10 safety review D7: leaving the rehearsed path (RealG2's tube) is a SafetyViolation, which held the arm
    for the operator. Now the first one in a row rehearses the way home and runs it, and the session stays in
    service; a second in a row (no finished tool between) holds as before; an operator STOP still holds at once."""
    t, bv = _table(monkeypatch, tmp_path, lambda msgs: Decision("ok"))
    t.real = True
    homes = []
    monkeypatch.setattr(t, "_recover_home", lambda why, kinds: homes.append(why) or (True, None))
    trip = "SafetyViolation: left the rehearsed path: 140 mrad from the nearest rehearsed pose (idx61; tube 100 mrad)"
    r = t._arm_error("fetch", {"item": "can"}, trip, {"SafetyViolation"})
    assert not t.down and len(homes) == 1 and "went back to my start pose" in r.say and t.out["tube_trips"]
    r = t._arm_error("fetch", {"item": "can"}, trip, {"SafetyViolation"})  # again, in a row: the operator
    assert t.down and len(homes) == 1 and "out of service" in r.say
    t.down, t.tube_trips = None, 0
    monkeypatch.setattr(t, "_recover_home", lambda why, kinds: (False, "holding can_0"))  # can't come home alone
    r = t._arm_error("fetch", {"item": "can"}, trip, {"SafetyViolation"})
    assert t.down and "out of service" in r.say and t.out["no_recover"] == "holding can_0"
    t.down, t.tube_trips = None, 0
    r = t._arm_error("fetch", {"item": "can"}, "MotionStopped: console STOP", {"MotionStopped"})  # unchanged
    assert t.down == "stopped by the operator or a safety check"
    bv.close() if hasattr(bv, "close") else None
