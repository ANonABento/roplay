"""Console server: origin check, gate commands, history (needs aiohttp, as on the Thor)."""

import asyncio
import json
import time

import pytest

from roplay.runtime.g2.console import voicelog

T = "2026-11-30 06:58:"

aiohttp = pytest.importorskip("aiohttp")


def test_origin_check():
    from roplay.runtime.g2.console.server import origin_ok

    assert origin_ok(None, "127.0.0.1:8765")  # curl / a script on the laptop
    assert origin_ok("http://127.0.0.1:8765", "127.0.0.1:8765")
    assert origin_ok("http://localhost:9000", "localhost:9000")  # tunnel on another local port
    assert not origin_ok("http://evil.example", "127.0.0.1:8765")  # a website reaching the tunnel
    assert not origin_ok("http://evil.example:8765", "evil.example:8765")  # DNS rebinding


class _WS:
    def __init__(self):
        self.sent = []

    async def send_str(self, s):
        self.sent.append(json.loads(s))


@pytest.fixture
def console(tmp_path, monkeypatch):
    from roplay.runtime.g2 import motion_gate
    from roplay.runtime.g2.console.server import Console

    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path))
    c = Console(str(tmp_path / "none.log"), "http://127.0.0.1:9", data=str(tmp_path))
    ws = _WS()
    c.clients.add(ws)
    return c, ws, motion_gate, lambda m: asyncio.run(c.command(ws, m))


def refused(ws, cmd):
    return any(f"{cmd.upper()} refused" in m.get("line", {}).get("msg", "") for m in ws.sent)


def test_start_pause_resume_reset(console, monkeypatch):
    c, ws, gate, run = console
    at_pose, calls = [False], []

    def home(what):
        calls.append(what)
        if what == "go":
            assert gate.state() is None  # moves under an open gate, like any task
            at_pose[0] = True
            return True, "at the start pose"
        return at_pose[0], "at the start pose" if at_pose[0] else "idx61_arm_r_joint1 is 400 mrad off: RESET"

    monkeypatch.setattr(c, "home", home)
    c.boot_gate()
    assert gate.state()[0] == "start"  # comes up waiting for START
    run({"cmd": "pause"})
    run({"cmd": "resume"})
    assert refused(ws, "pause") and refused(ws, "resume") and gate.state()[0] == "start"
    run({"cmd": "start"})  # arms not at the start pose
    assert calls == ["check"] and refused(ws, "start") and gate.state()[0] == "start"
    run({"cmd": "reset"})  # drives there, lands in START: doesn't start by itself
    assert calls[-1] == "go" and gate.state()[0] == "start"
    run({"cmd": "start"})
    assert gate.state() is None
    run({"cmd": "start"})
    run({"cmd": "reset"})  # running: PAUSE first
    assert gate.state() is None and calls.count("go") == 1
    run({"cmd": "pause"})
    assert gate.state() == ("pause", "console PAUSE")
    run({"cmd": "resume"})
    assert gate.state() is None
    run({"cmd": "pause"})
    run({"cmd": "reset"})  # paused: cancels the task (none running here), drives home, START
    assert gate.state()[0] == "start" and calls.count("go") == 2
    gate.stop("session ended")
    run({"cmd": "pause"})  # a stop outranks a pause
    run({"cmd": "resume"})  # the stopped task ended: no RESUME
    run({"cmd": "start"})
    assert gate.state() == ("stop", "session ended")
    run({"cmd": "reset"})
    assert gate.state()[0] == "start"
    run({"cmd": "hb", "ts": 5})
    assert ws.sent[-1] == {"t": "pong", "ts": 5}
    run({"cmd": "start"})
    monkeypatch.setattr(gate, "HB_TIMEOUT_S", 0.0)
    assert gate.state()[0] == "stop"  # the page went quiet: latched


def test_reset_that_fails_or_is_stopped_stays_stopped(console, monkeypatch):
    c, ws, gate, run = console
    gate.stop("x")
    monkeypatch.setattr(c, "home", lambda what: (False, "no start pose 'default' saved"))
    run({"cmd": "reset"})
    assert gate.state() == ("stop", "RESET failed: no start pose 'default' saved")

    def stopped_on_the_way(what):
        gate.stop("console STOP")
        return False, "stopped on the way"

    monkeypatch.setattr(c, "home", stopped_on_the_way)
    run({"cmd": "reset"})
    assert gate.state() == ("stop", "console STOP")  # the operator's stop, not overwritten


def test_reset_while_paused_waits_for_the_task_to_end(console, monkeypatch):
    c, ws, gate, run = console
    monkeypatch.setattr(c, "home", lambda what: (_ for _ in ()).throw(AssertionError("moved")))
    run({"cmd": "pause"})
    monkeypatch.setattr(gate, "activity", lambda: "arm_response.py")  # a script that never ends
    run({"cmd": "reset"})
    assert gate.state()[0] == "stop"  # left STOPPED, nothing driven under a running script
    assert any("still running" in m.get("line", {}).get("msg", "") for m in ws.sent)


def test_boot_keeps_a_stop(console):
    c, ws, gate, run = console
    gate.stop("heartbeat lost")
    c.boot_gate()
    assert gate.state() == ("stop", "heartbeat lost")


def test_home_runs_the_command(console, tmp_path):
    c, ws, gate, run = console
    c.home_cmd = "echo noise; echo RESULT '{\"ok\": true, \"why\": \"at\"}'; echo"
    assert c.home("check") == (True, "at")
    c.home_cmd = "echo RESULT '{\"ok\": false, \"why\": \"off\"}'; exit 1; echo"
    assert c.home("check") == (False, "off")
    c.home_cmd = "echo boom >&2; exit 3; echo"
    ok, why = c.home("go")
    assert not ok and "rc 3" in why and "boom" in why


def test_session_go_live_and_end(console, monkeypatch):
    c, ws, gate, run = console
    calls = []
    monkeypatch.setattr(c, "live_sh", lambda *a: calls.append(a) or (0, "ok"))
    c.personas, c.roles = [{"id": "rookie"}], [{"id": "fast_food_counter"}]
    run({"cmd": "golive", "persona": "rookie; rm -rf /", "role": "fast_food_counter"})
    assert refused(ws, "golive") and not calls
    run({"cmd": "golive", "persona": "rookie", "role": "fast_food_counter"})
    assert calls[-1][:6] == ("start", "loop", "--persona", "rookie", "--role", "fast_food_counter")
    assert (__import__("pathlib").Path(c.data) / "tts_size").read_text().strip() == "1.7b"  # the default
    assert c.session_msg()["tts"] == "1.7b"
    assert c.session_msg()["live"] and c.session_msg()["persona"] == "rookie"
    assert c.session_msg()["ready"] is False  # running, still loading its speech models
    asyncio.run(c.ingest(voicelog.parse(T + "30,000 [voice] ready   listening, 31.2 s after start")))
    assert c.session_msg()["ready"] is True and ws.sent[-1]["t"] == "session"
    run({"cmd": "golive", "persona": "rookie", "role": "fast_food_counter"})
    assert refused(ws, "golive") and len(calls) == 1  # already live
    c.keep(voicelog.parse(T + "01,000 [voice] stt   9 ms backend='n' text='Hi'"))
    c.session["since"] = 0
    run({"cmd": "end"})
    assert calls[-1] == ("stop",) and not c.session_msg()["live"]
    assert gate.state() == ("stop", "session ended")  # latched: nothing moves until RESET
    saved = list((c.data and __import__("pathlib").Path(c.data) / "sessions").iterdir())
    assert len(saved) == 1 and "text='Hi'" in saved[0].read_text()
    run({"cmd": "golive", "persona": "rookie", "role": "fast_food_counter", "tts": "70b"})
    assert refused(ws, "golive") and len(calls) == 2  # start, stop: an unknown model starts nothing
    run({"cmd": "golive", "persona": "rookie", "role": "fast_food_counter", "tts": "0.6b"})
    assert (__import__("pathlib").Path(c.data) / "tts_size").read_text().strip() == "0.6b"
    assert c.session_msg()["tts"] == "0.6b" and c.tts_size() == "0.6b"


def test_history_keeps_persona_past_the_window(tmp_path):
    from roplay.runtime.g2.console.server import Console

    c = Console(str(tmp_path / "x.log"), "http://127.0.0.1:9", history=3)
    c.keep(voicelog.parse(T + "00,000 [voice] brain   role=fast_food_counter persona=rookie"))
    for i in range(5):
        c.keep(voicelog.parse(T + f"0{i},000 [board] [voice] speech  turn {i} started"))
    h = c.history()
    assert h[0]["ev"]["k"] == "persona" and len(h) == 4


def test_adopted_session_learns_its_persona(console):
    c, ws, gate, run = console
    c.session = {"persona": None, "role": None, "since": 5.0}  # adopted before the log was read
    c.keep(voicelog.parse(T + "00,000 [voice] brain   role=fast_food_counter persona=rookie"))
    assert c.session["persona"] == "rookie" and c.session["role"] == "fast_food_counter"


def test_operator_flow_gate_and_session_stay_independent(console, monkeypatch, tmp_path):
    """The whole operator flow, as it is meant to work: the motion gate (START / PAUSE / RESUME /
    RESET) and the voice session (Go live / END SESSION) are separate. Nothing on the gate starts,
    stops or hides a session; a voice loop that dies ends the session with its crash line shown."""
    c, ws, gate, run = console
    calls, voice = [], [False]
    monkeypatch.setattr(c, "live_sh", lambda *a: calls.append(a) or voice.__setitem__(0, a[0] == "start") or (0, "ok"))
    monkeypatch.setattr(c, "home", lambda what: (True, "at the start pose"))
    monkeypatch.setattr(c.health, "poll", lambda: {"procs": {"voice": voice[0], "tts": True, "llm": True}})
    tick = lambda: asyncio.run(c.health_tick())  # noqa: E731
    c.personas, c.roles = [{"id": "burnout"}], [{"id": "fast_food_counter"}]
    sess = c.session_msg

    c.boot_gate()  # 1. console up: waiting for START, no session
    assert gate.state()[0] == "start" and not sess()["live"]
    run({"cmd": "golive", "persona": "burnout", "role": "fast_food_counter"})  # 2. Go live
    tick()
    assert sess()["live"] and sess()["ready"] is False  # loading speech models
    assert gate.state()[0] == "start"  # Go live never opens the gate
    run({"cmd": "reset"})  # 3. RESET while it loads: arms home, back to START; the loop keeps loading
    tick()
    assert gate.state()[0] == "start" and sess()["live"] and calls[-1][0] == "start"
    run({"cmd": "start"})  # 4. START while it loads: motion may run; the session is untouched
    tick()
    assert gate.state() is None and sess()["live"] and sess()["ready"] is False
    asyncio.run(c.ingest(voicelog.parse(T + "30,000 [voice] ready   listening, 31.2 s after start")))
    assert sess()["ready"] is True  # 5. listening
    run({"cmd": "pause"})  # 6. PAUSE, RESET: the gate cycles; the conversation goes on
    run({"cmd": "reset"})
    tick()
    assert gate.state()[0] == "start" and sess()["live"] and sess()["ready"]
    assert [a[0] for a in calls] == ["start"]  # the gate never touched the voice loop

    (tmp_path / "none.out").write_text("loading...\nTraceback (most recent call last):\n  File \"run.py\", line 1\n"
                                       "    x\nImportError: cannot import name 'pipeline' from 'transformers'\n")
    voice[0] = False  # 7. the voice loop crashes
    tick()
    s = sess()
    assert not s["live"] and "ImportError: cannot import name 'pipeline'" in s["ended"]["why"]
    assert any(m.get("line", {}).get("lvl") == "error" and "voice loop crashed" in m["line"]["msg"] for m in ws.sent)
    assert gate.state()[0] == "start"  # a voice crash doesn't move or open anything

    run({"cmd": "golive", "persona": "burnout", "role": "fast_food_counter"})  # 8. Go live again
    tick()
    assert sess()["live"] and sess()["ended"] is None
    run({"cmd": "end"})  # 9. END SESSION: latched stop, loop stopped, nothing left over
    tick()
    assert gate.state() == ("stop", "session ended") and not sess()["live"] and sess()["ended"] is None
    run({"cmd": "reset"})  # 10. RESET: home, START
    assert gate.state()[0] == "start"


def test_crash_reason_only_for_this_session(console, tmp_path):
    c, ws, gate, run = console
    out = tmp_path / "none.out"
    assert c.crash_reason(0) is None  # no file
    out.write_text("all fine\n")
    assert c.crash_reason(0) is None
    out.write_text("Traceback (most recent call last):\n  File \"x\", line 1\n    y\nRuntimeError: boom\nlater noise\n")
    assert c.crash_reason(0) == "RuntimeError: boom"
    import os
    os.utime(out, (1000, 1000))
    assert c.crash_reason(time.time()) is None  # from an older run
