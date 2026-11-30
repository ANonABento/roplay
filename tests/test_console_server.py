"""Console server: origin check, gate commands, history (needs aiohttp, as on the Thor)."""

import asyncio
import json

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


def test_pause_resume_reset(console, monkeypatch):
    c, ws, gate, run = console
    run({"cmd": "resume"})
    run({"cmd": "reset"})
    assert refused(ws, "resume") and refused(ws, "reset") and gate.state() is None
    run({"cmd": "pause"})
    assert gate.state() == ("pause", "console PAUSE")
    run({"cmd": "resume"})
    assert gate.state() is None
    run({"cmd": "pause"})
    run({"cmd": "reset"})  # paused: cancels the task (none running here), back to open
    assert gate.state() is None
    gate.stop("session ended")
    run({"cmd": "pause"})  # a stop outranks a pause
    run({"cmd": "resume"})  # the stopped task ended: no RESUME
    assert gate.state() == ("stop", "session ended")
    run({"cmd": "reset"})
    assert gate.state() is None
    run({"cmd": "hb", "ts": 5})
    assert ws.sent[-1] == {"t": "pong", "ts": 5}
    monkeypatch.setattr(gate, "HB_TIMEOUT_S", 0.0)
    assert gate.state()[0] == "stop"  # the page went quiet: latched


def test_reset_while_paused_waits_for_the_task_to_end(console, monkeypatch):
    c, ws, gate, run = console
    run({"cmd": "pause"})
    monkeypatch.setattr(gate, "activity", lambda: "arm_response.py")  # a script that never ends
    run({"cmd": "reset"})
    assert gate.state()[0] == "stop"  # left STOPPED, not opened under a running script
    assert any("still running" in m.get("line", {}).get("msg", "") for m in ws.sent)


def test_session_go_live_and_end(console, monkeypatch):
    c, ws, gate, run = console
    calls = []
    monkeypatch.setattr(c, "live_sh", lambda *a: calls.append(a) or (0, "ok"))
    c.personas, c.roles = [{"id": "rookie"}], [{"id": "fast_food_counter"}]
    run({"cmd": "golive", "persona": "rookie; rm -rf /", "role": "fast_food_counter"})
    assert refused(ws, "golive") and not calls
    run({"cmd": "golive", "persona": "rookie", "role": "fast_food_counter"})
    assert calls[-1][:6] == ("start", "loop", "--persona", "rookie", "--role", "fast_food_counter")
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
