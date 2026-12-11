"""A page's sends never hold up another page (roplay/runtime/g2/console/outbox.py; the 12-11 audit: one frozen
page held every broadcast, and the driving page's own handlers, so its heartbeats went unread)."""

import asyncio
import json
import time

from test_console_server import _WS, console  # noqa: F401  (the console fixture)

from roplay.runtime.g2.console.outbox import SEND_WAIT_S, Outbox


class _Fine:
    def __init__(self):
        self.sent = []

    async def send_str(self, s):
        self.sent.append(s)

    async def send_bytes(self, b):
        self.sent.append(b)


class _Stuck:
    """A page whose socket never drains: every send hangs until `free` is set."""

    def __init__(self):
        self.sent, self.free, self.closed = [], asyncio.Event(), False

    async def send_str(self, s):
        await self.free.wait()
        self.sent.append(s)

    async def send_bytes(self, b):
        await self.free.wait()
        self.sent.append(b)

    async def close(self):
        self.closed = True


def test_a_slow_page_catches_up_in_order_and_frames_are_skipped_meanwhile():
    async def go():
        ws = _Stuck()
        box = Outbox(ws)
        t = time.perf_counter()
        for k in range(5):
            await box.send(f"m{k}")
        await box.send(b"frame", droppable=True)
        held = time.perf_counter() - t
        assert box.behind and box.skipped == 1 and held < SEND_WAIT_S + 0.1  # one short wait, not five
        ws.free.set()
        for _ in range(50):
            await asyncio.sleep(0.01)
            if not box.behind:
                break
        return ws.sent, box

    sent, box = asyncio.run(go())
    assert sent == [f"m{k}" for k in range(5)] and not box.behind and not box.dropped


def test_a_page_too_far_behind_is_dropped():
    async def go():
        ws, why = _Stuck(), []
        box = Outbox(ws, drop=why.append, max_backlog=100)
        for _ in range(20):
            await box.send("x" * 10)
        return box, why

    box, why = asyncio.run(go())
    assert box.dropped and why and "behind" in why[0]


def test_a_frozen_feed_page_does_not_hold_the_feed_for_the_others():
    from roplay.runtime.g2.console.feedlink import Client, FeedLink

    async def go():
        f = FeedLink(cmd="true")
        frozen, ok = Client(_Stuck()), Client(_Fine())
        f.clients |= {frozen, ok}
        t = time.perf_counter()
        for k in range(30):
            for cl in (frozen, ok):
                await f._send(cl, b"\x00frame")
        await f._send(ok, json.dumps({"names": 1}))
        return time.perf_counter() - t, frozen, ok

    spent, frozen, ok = asyncio.run(go())
    assert spent < SEND_WAIT_S + 0.2 and frozen.skipped == 29 and ok.sent == 30 + 1


def test_a_frozen_page_does_not_hold_the_broadcast_or_the_driving_pages_pong(console):
    c, ws, gate, run = console  # ws: the driving page (healthy)

    async def go():
        frozen = _Stuck()
        c.clients.add(frozen)
        t = time.perf_counter()
        for k in range(20):  # the gate loop's 10 Hz lines, two seconds of them
            await c.send_all({"t": "gate", "k": k})
        spent = time.perf_counter() - t
        t = time.perf_counter()
        await c.command(ws, {"cmd": "hb", "ts": 9})
        return spent, time.perf_counter() - t, frozen

    spent, hb, frozen = asyncio.run(go())
    assert spent < SEND_WAIT_S + 0.2 and hb < 0.05  # one short wait for the frozen page, then nothing
    assert [m.get("k") for m in ws.sent if m.get("t") == "gate"] == list(range(20)) and ws.sent[-1] == {"t": "pong", "ts": 9}
    assert frozen.sent == []
