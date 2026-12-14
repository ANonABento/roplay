"""The console's event spine (roplay/runtime/g2/console/events.py, plan console_redesign_1213 M0): every refusal reaches
every page as one typed event with its reason and fix, and the day file; commands, state and owner changes too; the
lease (one page commands, STOP / PAUSE / END from any page)."""

import asyncio
import json
import os

import pytest

aiohttp = pytest.importorskip("aiohttp")
from test_console_server import _WS, console  # noqa: E402,F401  (the console fixture: a Console and its gate)

from roplay.runtime.g2.console import events as E  # noqa: E402


def evs(ws, kind=None):
    return [m for m in ws.sent if m.get("t") == "event" and (kind is None or m["kind"] == kind)]


def day_lines(c):
    c.spine.flush()
    d = os.path.join(c.data, E.DAY_DIR)
    out = []
    for n in sorted(os.listdir(d)):
        with open(os.path.join(d, n)) as f:
            out += [json.loads(x) for x in f]
    return out


@pytest.fixture
def two(console):
    """The console with a second page open."""
    c, ws, gate, run = console
    other = _WS()
    c.clients.add(other)
    return c, ws, other, gate, lambda m, page=ws: asyncio.run(c.command(page, m))


def test_a_refusal_reaches_every_page_once_with_its_fix_and_the_day_file(two):
    c, ws, other, gate, run = two
    c.boot_gate()
    run({"cmd": "pause"})  # in START: nothing running
    for page in (ws, other):
        r = evs(page, "refusal")
        assert len(r) == 1, page.sent
        assert r[0]["cmd"] == "pause" and r[0]["why"] == "nothing running" and r[0]["fix"]["label"]
        assert r[0]["by_page"] == c.page_of(ws) and r[0]["source"] == "console"
        assert any("PAUSE refused" in (m.get("line") or {}).get("msg", "") for m in page.sent)  # the log line, everywhere
    assert [x["kind"] for x in day_lines(c) if x["kind"] == "refusal"] == ["refusal"]


def test_start_and_go_refusals_are_events(two, monkeypatch):
    c, ws, other, gate, run = two
    c.boot_gate()
    monkeypatch.setattr(c, "home", lambda what: (False, "idx61_arm_r_joint1 is 400 mrad off: RESET"))
    run({"cmd": "start"})
    r = evs(other, "refusal")
    assert len(r) == 1 and r[0]["cmd"] == "start" and "400 mrad" in r[0]["why"]
    gate.stop("x")
    run({"cmd": "go"})  # no session: refused, and said everywhere
    assert [x["cmd"] for x in evs(other, "refusal")] == ["start", "go"]


def test_a_stopped_gate_refusal_says_hold_r(two):
    c, ws, other, gate, run = two
    gate.stop("console STOP")
    run({"cmd": "pause"})
    fix = evs(other, "refusal")[-1]["fix"]
    assert fix["key"] == "R" and "cmd" not in fix  # a fix never sends motion by itself: it names the key to hold


def test_bench_refusals_are_events_on_every_page(two):
    c, ws, other, gate, run = two
    c.boot_gate()
    run({"cmd": "skill_play", "run": "nope", "spec": {}})
    run({"cmd": "skill_clear", "run": "nope", "spec": {}, "who": ""})
    r = evs(other, "refusal")
    assert [(x["cmd"], x["source"]) for x in r] == [("skill_play", "bench"), ("skill_clear", "bench")]
    assert all(x["fix"]["label"] for x in r)


def test_every_command_is_an_event_but_the_heartbeat(two):
    c, ws, other, gate, run = two
    c.boot_gate()

    async def go():
        await c.command(ws, {"cmd": "hb", "ts": 1})
        await c.command(ws, {"cmd": "set", "key": "volume", "value": 40})
        await asyncio.sleep(0)  # (the command event goes out beside the command)
        await asyncio.gather(*list(c.tasks))

    asyncio.run(go())
    cm = evs(other, "command")
    assert [(x["cmd"], x["args"]) for x in cm] == [("set", {"key": "volume", "value": 40})]
    seqs = [x["seq"] for x in evs(other)]
    assert len(set(seqs)) == len(seqs)


def test_lease_one_page_commands_stop_and_pause_from_any(two):
    c, ws, other, gate, run = two
    c.boot_gate()
    run({"cmd": "reset"})  # the first page to command takes the free lease
    a, b = c.page_of(ws), c.page_of(other)
    assert c.lease.holder == a
    gate.start("x")
    run({"cmd": "start"}, page=other)  # another page: refused, take control is the fix
    r = evs(other, "refusal")[-1]
    assert r["cmd"] == "start" and r["fix"] == E.TAKE and r["by_page"] == b
    run({"cmd": "stop"}, page=other)  # STOP from any page
    assert gate.state()[0] == "stop"
    run({"cmd": "lease_take"}, page=other)
    le = evs(ws, "lease")[-1]
    assert c.lease.holder == b and le["forced"] and le["was"] == a and le["holder"] == b
    run({"cmd": "reset"}, page=other)
    assert gate.state()[0] == "start"
    run({"cmd": "start"})  # the first page lost it
    assert evs(ws, "refusal")[-1]["fix"] == E.TAKE


def test_watch_sends_gate_session_and_owner_changes(console):
    c, ws, gate, run = console
    from roplay.runtime.g2.console.server import gate_msg

    async def go():
        c.boot_gate()
        await c.watch(gate_msg())
        gate.rearm()
        await c.watch(gate_msg())
        c.homing = "playing wave on the robot"
        await c.watch(gate_msg())
        await c.watch(gate_msg())  # nothing changed: nothing sent
        c.homing = None
        gate.stop("console STOP")
        await c.watch(gate_msg())

    asyncio.run(go())
    st = [(x["what"], x["now"]) for x in evs(ws, "state")]
    assert st == [("gate", ["start", "console up: RESET or START"]), ("gate", None), ("gate", ["stop", "console STOP"])]
    ow = [x["owner"]["label"] for x in evs(ws, "owner")]
    assert ow == ["skill: wave", "none"]


def test_owner_of():
    o = E.owner_of
    assert o(None, None, False, False) == {"kind": "none", "label": "none"}
    assert o("driving the base", None, False, True)["kind"] == "drive"
    assert o("driving to the start pose", None, False, True)["label"] == "RESET"
    assert o("checking the way home", None, False, False)["kind"] == "reset"
    assert o("playing nod on the robot", None, True, True)["label"] == "skill: nod"
    assert o(None, "rally_play.py", False, True) == {"kind": "script", "label": "script: rally_play"}  # ssh scripts too
    assert o(None, "real_g2", True, True)["kind"] == "session"
    assert o(None, None, True, True)["label"] == "session (voice)"
    assert o(None, None, False, False, lock_owner="RealG2 loop pid 7")["kind"] == "script"
    assert o(None, None, False, False, looking="the items")["kind"] == "look"


def test_fix_for_every_known_reason_has_a_label_and_never_a_motion_command():
    for why in ("RESET first", "stopped: RESET first", "running: PAUSE first", "a session is already live: END SESSION first",
                "the session is starting: wait for Ready", "nothing running", "speed is one of operator, near",
                "unknown persona 'x'", "unplug the charger to drive", "page p1 has control: take control", "?"):
        f = E.fix_for(why)
        assert f["label"] and f.get("cmd") in (None, "lease_take"), (why, f)


def test_command_args_keep_only_small_readable_fields():
    a = E.command_args({"cmd": "skill_play", "run": "r1", "spec": {"big": list(range(999))}, "value": "x" * 500})
    assert a == {"run": "r1", "value": "x" * E.ARG_MAX}


def test_a_page_gets_its_id_the_recent_events_and_the_lease_on_connect(console):
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    c, ws, gate, run = console
    c.clients.discard(ws)
    c.boot_gate()
    asyncio.run(c.refuse(None, "pause", "nothing running"))

    async def go():
        app = web.Application()
        app.router.add_get("/ws", c.ws)
        async with TestClient(TestServer(app)) as client:
            sock = await client.ws_connect("/ws")
            got = []
            for _ in range(20):
                m = json.loads((await asyncio.wait_for(sock.receive(), 2)).data)
                got.append(m)
                if m.get("t") == "lease":
                    break
            await sock.close()
            return got

    got = asyncio.run(go())
    hello = got[0]
    assert hello["t"] == "hello" and hello["page"].startswith("p") and hello["owner"]["kind"] == "none"
    assert [e["kind"] for e in hello["events"]] == ["refusal"]
    assert got[-1]["holder"] == hello["page"]  # the first page has control
    assert c.lease.holder is None  # ... until it closes
