"""Console v2 M8 (plan console_redesign_1213 g1, user Q9): a voice tool that was refused, or that failed, is a refusal
event every page sees (source tool), with the reason and a fix -- the Live page's sticky card and a toast. A tool that
ended done, or that the operator stopped, is not news. No robot, no voice process (the log lines are fed)."""

import time

import pytest

pytest.importorskip("aiohttp")
from test_console_server import _flow_rig, console  # noqa: E402,F401

from roplay.runtime.g2.console import taskdesk, voicelog  # noqa: E402


def _ev(msg):
    return voicelog.parse(time.strftime("%Y-%m-%d %H:%M:%S") + ",500 " + msg)["ev"]


def test_which_tool_endings_are_news():
    r = taskdesk.refusal_of(_ev("[voice] tool    fetch(item=cup) refused: system PAUSE (console)"))
    assert r["cmd"] == "fetch" and r["why"] == "fetch(item=cup) refused: system PAUSE (console)" and r["source"] == "tool"
    assert r["fix"]["key"] == "Space"
    r = taskdesk.refusal_of(_ev("[voice] tool    fetch(item=sock roll) failed in 41.3 s: Missed sock_roll_0 at lift: it slipped out."))
    assert r["why"] == "fetch(item=sock roll) failed after 41.3 s: Missed sock_roll_0 at lift: it slipped out."
    assert r["fix"]["page"] == "live"
    for line in ("[voice] tool    fetch(item=red can) done in 19.5 s", "[voice] tool    pick(item=can_0) started",
                 "[voice] tool    pick(item=can_0) stopped in 3.1 s: Stopped at lift: holding can_0. (console PAUSE)",
                 "[voice] tool    fetch(item=red can) still running (10 s): saying 'Still on it.'"):
        assert taskdesk.refusal_of(_ev(line)) is None, line
    assert taskdesk.refusal_of({"k": "skillset"}) is None and taskdesk.refusal_of(None) is None


def test_a_bench_refusal_keeps_its_own_fix():
    from roplay.runtime.g2.console import events
    assert events.fix_for("rehearsed: the settings differ from the rehearsal's", "bench")["label"] != taskdesk.fix_of("rehearsed: x")["label"]


def test_refused_and_failed_tools_reach_every_page_once(console, monkeypatch):
    c, ws, gate, run, calls, voice, tick, feed = _flow_rig(console, monkeypatch)
    other = type(ws)()
    c.clients.add(other)
    c.boot_gate()
    feed("[voice] tool    fetch(item=cup) refused: system PAUSE (console)")
    feed("[voice] tool    fetch(item=red can) done in 19.5 s")
    feed("[voice] tool    pick(item=can_0) failed in 2.0 s: no grip has a clear approach")
    for page in (ws, other):
        ev = [m for m in page.sent if m.get("t") == "event" and m.get("kind") == "refusal" and m.get("source") == "tool"]
        assert [e["cmd"] for e in ev] == ["fetch", "pick"]
        assert ev[1]["why"].endswith("no grip has a clear approach") and ev[1]["fix"]["page"] == "live"
