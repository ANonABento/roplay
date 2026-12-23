"""nav4: voice end to end in the twin session (roplay.social.nav_voice_twin). 24 lines -- go to / come back / follow /
stop / remember / find / pass me, and the failures said plainly (unknown place, blocked, lost, not found) -- each
written by a scripted model in a dialect, parsed the voice's way, run on the twin base, the robot's words graded."""

from __future__ import annotations

import pytest

from roplay.social import nav_voice_twin as nvt


def test_the_script_covers_the_brief():
    said = " ".join(f"{ln.said} {ln.then_stop or ''}".lower() for ln in nvt.SCRIPT)
    for words in ("go to", "come back", "follow me", "stop", "remember this as", "find", "pass me"):
        assert words in said
    assert len(nvt.SCRIPT) >= 20
    tools = {ln.tool for ln in nvt.SCRIPT}
    assert {"go_to", "come_back", "follow", "remember_place", "find", "pass_me"} <= tools


@pytest.mark.parametrize("dialect", ["gemma", "line"])
def test_every_line_gets_the_right_tool_and_an_honest_spoken_result(dialect):
    """gemma: the Thor's Edge-LLM's own call format; line: a call written into the text (the speech rule checks it
    against the request's tools -- so it also proves the tool was offered on that turn)."""
    rec = nvt.run(dialect)
    bad = [(r["said"], r["got_tool"], r["spoken"], r["missing"]) for r in rec["rows"] if not (r["ok_tool"] and r["ok_said"])]
    assert not bad and rec["ok"] == rec["lines"] == len(nvt.SCRIPT)


def test_the_nav_tools_stay_offered_on_a_plain_turn():
    """The table brain hides its step tools (go_to among them) until one fails; the nav lane's go_to must stay
    offered or a live model can never drive (nav4)."""
    b, tools, d, w, dec = nvt.session("tool_calls")
    from roplay.orchestrator.brain import Turn

    names = {s["function"]["name"] for s in b.tb.schemas(exclude=b._hidden(Turn("hi")))}
    assert {"go_to", "follow", "remember_place", "come_back", "find", "pass_me"} <= names
