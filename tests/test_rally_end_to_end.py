"""Ping pong rung 0 end to end (spec gate 4, v4): at the robot's own 0.3 rad/s the paddle is set
before each hit and holds; points agree with the physics; the three personas play through the Brain."""

from collections import Counter

import numpy as np

from roplay.orchestrator.decider import Decision, ScriptedDecider
from roplay.rally.toolbox import rally_brain
from roplay.rally.twin import RallyTwin


def test_hold_the_line_at_the_robots_own_speed():
    tw = RallyTwin(seed=3)
    assert tw.rally.vel == 0.3
    rng = np.random.default_rng(3)
    outcomes, agree = [], 0
    for _ in range(24):
        r = tw.rally.play_point(str(rng.choice(list(tw.rally.zones))))
        hit = any(g in ("blade", "handle") for _, g in tw.truth.touches)
        agree += (r.outcome == "blocked") == hit
        outcomes.append(r.outcome)
    c = Counter(outcomes)
    assert c["blocked"] >= 0.75 * len(outcomes), c  # the person aims at the called zone (3 cm aim error)
    assert agree >= 0.9 * len(outcomes), (agree, c)  # the robot's call matches what the physics did
    assert c["aborted"] == 0 and tw.robot.health() == []
    assert tw.min_table_clear >= tw.cfg.table_clearance_m


def test_three_personas_play_a_point_through_the_brain():
    tw = RallyTwin(seed=7)
    systems = set()
    for persona in ("hothead", "rookie", "burnout"):
        d = ScriptedDecider([Decision("Backhand. Go.", "play_point", {"zone": "backhand"}), Decision("Next!")])
        brain = rally_brain(tw.rally, persona, d)
        turn = brain.hear("Ready when you are.")
        rc = [s.receipt for s in turn.steps if s.receipt is not None]
        assert [r.tool for r in rc] == ["play_point"] and rc[0].status == "done", [(r.tool, r.say) for r in rc]
        assert "Score:" in rc[0].say and rc[0].data["outcome"] in ("blocked", "passed")
        assert any("Score:" in str(m.get("content", "")) for m in brain.msgs)  # the decider sees the result
        systems.add(brain.system)
    assert len(systems) == 3  # each persona's own character in the prompt


def test_a_bad_zone_is_refused_and_nothing_moves():
    tw = RallyTwin(seed=8)
    brain = rally_brain(tw.rally, "rookie", ScriptedDecider([Decision("", "play_point", {"zone": "smash"}), Decision("Oops.")]))
    before = tw.robot.commanded_positions(tw.rally.names)
    turn = brain.hear("go")
    rc = [s.receipt for s in turn.steps if s.receipt is not None]
    assert rc[0].status == "refused" and "forehand" in rc[0].say
    assert tw.robot.commanded_positions(tw.rally.names) == before
