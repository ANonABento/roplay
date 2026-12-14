"""Console v2 M5 (plan console_redesign_1213): Start session's retry from the failed step, the attempts kept beside it.

The rig is test_console_server's (_flow_rig: live.sh and the health poll stubbed, the voice's log lines fed)."""

import pytest

from tests.test_console_server import _flow_rig, console, refused  # noqa: F401 -- (console: the fixture)
from roplay.runtime.g2.console.flow import ERROR, KEEP_ATTEMPTS, Flow


def test_flow_keeps_only_a_finished_keepable_step_before_the_failure():
    f = Flow(clock=lambda: 1.0)
    f.begin(["llm", "reset", "voice", "models"])
    f.ok("llm"), f.ok("reset"), f.run("voice")
    f.fail("voice", "live.sh start failed")
    assert f.state == ERROR and f.keepable("reset") and not f.keepable("llm") and not f.keepable("voice")
    assert f.msg()["retry_from"] == "voice" and f.msg()["attempt"] == 1
    f.begin(["llm", "reset", "voice", "models"], kept={"reset": "gate stayed at START"}, retry=True)
    s = {x["id"]: x for x in f.steps}
    assert s["reset"]["state"] == "ok" and s["reset"]["kept"] and s["llm"]["state"] == "pending"
    m = f.msg()
    assert m["attempt"] == 2 and len(m["attempts"]) == 1 and m["attempts"][0]["error"]["step"] == "voice"
    assert m["retry_from"] is None
    # a failure AT the keepable step: nothing to keep
    f.fail("reset", "no start pose")
    assert not f.keepable("reset")
    # the attempts list is bounded, and a fresh start clears it
    for _ in range(KEEP_ATTEMPTS + 2):
        f.begin(["reset"], retry=True)
        f.fail("reset", "again")
    assert len(f.attempts) == KEEP_ATTEMPTS and f.attempt == KEEP_ATTEMPTS + 4
    f.begin(["reset"])
    assert f.attempts == [] and f.attempt == 1


def test_retry_from_the_failed_step_keeps_reset_and_reuses_the_failed_picks(console, monkeypatch):
    c, ws, gate, run, calls, voice, tick, feed = _flow_rig(console, monkeypatch)
    homes = []
    monkeypatch.setattr(c, "home", lambda what: homes.append(what) or (True, "at the start pose"))
    c.boot_gate()
    run({"cmd": "golive", "retry": True})  # nothing failed yet: refused with its fix
    assert refused(ws, "golive") and not calls
    run({"cmd": "golive", "persona": "rookie", "scenario": "cleanup", "arm": "real"})
    feed("[voice] step    arm fail: RuntimeError: GDK is not initialized")
    s = c.session_msg()
    assert s["state"] == "error" and s["retry_from"] == "arm" and homes == ["go"]
    # the page's picks are ignored on a retry: the failed attempt's own are started again
    run({"cmd": "golive", "retry": True, "persona": "burnout", "scenario": "fast_food"})
    s = c.session_msg()
    assert s["state"] == "starting" and s["persona"] == "rookie" and s["scenario"] == "cleanup" and s["arm"] == "real"
    st = {x["id"]: x for x in s["steps"]}
    assert st["reset"]["state"] == "ok" and st["reset"].get("kept") and "GO checks the pose" in st["reset"]["detail"]
    assert homes == ["go"], "a kept RESET drives nothing"
    assert s["attempt"] == 2 and s["attempts"][0]["error"]["step"] == "arm"
    assert calls[-1][0] == "start"  # the voice process (torn down by the error) starts again


def test_retry_runs_reset_again_when_the_gate_left_start(console, monkeypatch):
    c, ws, gate, run, calls, voice, tick, feed = _flow_rig(console, monkeypatch)
    homes = []
    monkeypatch.setattr(c, "home", lambda what: homes.append(what) or (True, "at the start pose"))
    c.boot_gate()
    run({"cmd": "golive", "persona": "rookie", "scenario": "fast_food"})
    feed("[voice] step    models fail: OSError: no weights")
    assert c.session_msg()["state"] == "error"
    gate.stop("someone pressed STOP")  # the arms may have been moved by hand since
    run({"cmd": "reset"})  # (the operator's RESET, then the retry)
    n = len(homes)
    gate.pause("console PAUSE")  # not at START any more: RESET can't be kept
    run({"cmd": "stop"})
    run({"cmd": "golive", "retry": True})
    st = {x["id"]: x for x in c.session_msg()["steps"]}
    assert not st["reset"].get("kept") and len(homes) > n


def test_a_failed_step_line_reads_as_its_why_when_the_process_is_already_gone(console, monkeypatch):
    """The voice process exits right after a failed step: the health tick may see it gone before the line is read, and
    then names the step's own why (not the raw log line)."""
    import time

    from roplay.runtime.g2.console import voicelog

    c, ws, gate, run, calls, voice, tick, feed = _flow_rig(console, monkeypatch)
    c.keep(voicelog.parse(time.strftime("%Y-%m-%d %H:%M:%S") + ",500 [voice] step    arm fail: RuntimeError: GDK down"))
    assert c.voice_last_words(time.time() - 5) == "RuntimeError: GDK down"
