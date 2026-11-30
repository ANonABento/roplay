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


def test_commands_set_the_gate(tmp_path, monkeypatch):
    from roplay.runtime.g2 import motion_gate
    from roplay.runtime.g2.console.server import Console

    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path))
    c = Console(str(tmp_path / "none.log"), "http://127.0.0.1:9")

    class WS:
        sent = []

        async def send_str(self, s):
            self.sent.append(json.loads(s))

    ws = WS()
    c.clients.add(ws)
    run = lambda m: asyncio.run(c.command(ws, m))  # noqa: E731
    run({"cmd": "pause"})
    assert motion_gate.state() == ("pause", "console PAUSE")
    run({"cmd": "stop"})
    run({"cmd": "pause"})  # after STOP only UNLOCK goes forward
    assert motion_gate.state() == ("stop", "console STOP")
    run({"cmd": "rearm"})
    assert motion_gate.state() is None
    run({"cmd": "hb", "ts": 5})
    assert ws.sent[-1] == {"t": "pong", "ts": 5}
    monkeypatch.setattr(motion_gate, "HB_TIMEOUT_S", 0.0)
    assert motion_gate.state()[0] == "stop"  # the page went quiet: latched


def test_history_keeps_persona_past_the_window(tmp_path):
    from roplay.runtime.g2.console.server import Console

    c = Console(str(tmp_path / "x.log"), "http://127.0.0.1:9", history=3)
    c.keep(voicelog.parse(T + "00,000 [voice] brain   role=fast_food_counter persona=rookie"))
    for i in range(5):
        c.keep(voicelog.parse(T + f"0{i},000 [board] [voice] speech  turn {i} started"))
    h = c.history()
    assert h[0]["ev"]["k"] == "persona" and len(h) == 4
