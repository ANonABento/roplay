"""Ping pong behind the live voice loop (roplay.rally.live): stop words reach the arm mid-point,
chatter doesn't, the real arm is refused until robot day, an operator stop takes the arm out of
service, the session ends with the paddle at rest; and the console's scenario loads."""

import pytest

from roplay.orchestrator.decider import Decision, ScriptedDecider
from roplay.rally.live import RallyLive


def test_the_scenario_loads_for_the_console():
    from roplay.scenario import load_scenario

    sc = load_scenario("ping_pong")
    assert sc.job.role_id == "ping_pong" and sc.options.arm == "twin" and sc.venue == "ping_pong_table"


def test_the_real_arm_is_refused_until_robot_day():
    with pytest.raises(RuntimeError, match="robot day"):
        RallyLive.open("rookie", ScriptedDecider([]), arm="real")


def test_a_point_through_the_voice_and_the_end_of_the_session(tmp_path, monkeypatch):
    import roplay.rally.live as live_mod

    monkeypatch.setattr(live_mod, "DATA", tmp_path)
    d = ScriptedDecider([Decision("Middle!", "play_point", {"zone": "middle"}), Decision("Again?")])
    live = RallyLive.open("hothead", d)
    v = live.voice
    v.prepare("nice shot")  # chatter: no hold
    assert live.rally.reflex(0.0) is None
    assert v.stream_stops  # the voice loop then calls stream(text, stop=...): it must take it
    said = "".join(v.stream("ready", stop=lambda: False))
    assert said and any(r.tool == "play_point" for r in live.brain.tb.log)
    v.prepare("stop stop")  # a stop word holds the next tick
    assert live.rally.reflex(0.0) is not None
    live.reflex.trip()  # the voice loop's barge-in hold: does nothing to the arm
    out = live.close(v)
    assert out["rest"] in ("done", "refused") and list(tmp_path.glob("ping_pong/*_live_twin.json"))


def test_an_operator_stop_takes_the_arm_out_of_service():
    d = ScriptedDecider([])
    live = RallyLive.open("rookie", d)

    class MotionStopped(Exception):
        pass

    def stopped(name, args=None):
        raise MotionStopped("STOP pressed")

    live._call = stopped
    r1 = live.call("play_point", {"zone": "middle"})
    r2 = live.call("play_point", {"zone": "middle"})
    assert r1.status == "failed" and r2.status == "refused" and "out of service" in r2.say
