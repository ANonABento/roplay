"""Console's PagesMixin: the open pages: sends, the page list, the command lease, the heartbeat helper's socket (/hb) and the feed's (/feed). Split out of server.py; mixed into Console there."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict, List

from aiohttp import WSMsgType, web

from roplay.runtime.g2 import motion_gate
from roplay.runtime.g2.console import hbwatch
from roplay.runtime.g2.console.outbox import Outbox
from roplay.runtime.g2.console.feedlink import Client
from roplay.runtime.g2.console.common import PAGE_QUIET_S, helper_may_beat, log, origin_ok


class PagesMixin:
    """The open pages: sends, the page list, the command lease, the heartbeat helper's socket (/hb) and the feed's (/feed). Methods of Console (server.py), moved here unchanged."""

    async def send_all(self, msg: Dict[str, Any]) -> None:
        """`msg` to every page, all at once: each page's send holds this at most outbox.SEND_WAIT_S, then that
        page catches up on its own (12-11: one frozen page held every broadcast -- and the driving page's own
        handlers, so its heartbeats went unread -- for minutes; outbox.py)."""
        if not self.clients:
            return
        s = json.dumps(msg)
        await asyncio.gather(*(self.post(ws, s) for ws in list(self.clients)))

    def outbox(self, ws) -> Outbox:
        box = self.outboxes.get(ws)
        if box is None:
            box = self.outboxes[ws] = Outbox(ws, drop=lambda why, ws=ws: self.drop_client(ws, why))
        return box

    async def post(self, ws, s: str) -> None:
        """One message to one page (in order with everything else it is sent), never held up by its link."""
        await self.outbox(ws).send(s)

    def drop_client(self, ws, why: str) -> None:
        """A page whose link is gone or far behind: forgotten and closed (its own handler then ends)."""
        self.clients.discard(ws)
        box = self.outboxes.pop(ws, None)
        if box is not None:
            box.close()
        log.warning("console page dropped: %s", why)
        close = getattr(ws, "close", None)
        if close is not None:
            try:
                t = asyncio.ensure_future(asyncio.wait_for(close(), 2.0))
                self.tasks.add(t)
                t.add_done_callback(self.tasks.discard)
                t.add_done_callback(lambda f: f.cancelled() or f.exception())  # (a close that fails: nothing to do)
            except Exception:  # noqa: BLE001
                pass

    def note(self, text: str, lvl: str = "info") -> Dict[str, Any]:
        """A console-side line for the log table (commands, link events)."""
        log.info(text)
        t = time.time()
        return {"t": "log", "line": {"at": t, "ts": time.strftime("%H:%M:%S", time.localtime(t)) + f".{int(t % 1 * 1e3):03d}",
                                     "src": "console", "lvl": lvl, "msg": text, "ev": None}}

    async def emit(self, kind: str, **fields: Any) -> Dict[str, Any]:
        """One event (events.py) to every page and to the day file."""
        ev = self.spine.make(kind, **fields)
        await self.send_all(ev)
        return ev

    def background(self, coro) -> None:
        """Run `coro` beside the caller (kept referenced until done; its failure is logged, never raised)."""
        t = asyncio.ensure_future(coro)
        self.tasks.add(t)
        t.add_done_callback(self.tasks.discard)
        t.add_done_callback(lambda f: f.cancelled() or not f.exception() or log.warning("background send: %r", f.exception()))

    def page_of(self, ws) -> str:
        pid = self.page_ids.get(ws)
        if pid is None:
            self.page_n += 1
            pid = self.page_ids[ws] = f"p{self.page_n}"
        return pid

    def pages(self) -> List[Dict[str, Any]]:
        """Every open page: its id, how long since its last heartbeat (ms; None: none yet), whether it has control."""
        now = time.monotonic()
        out = []
        for ws in list(self.clients):
            pid = self.page_of(ws)
            t = self.beats.get(pid)
            out.append({"id": pid, "hb_ms": None if t is None else round(1e3 * (now - t)),
                        "holder": pid == self.lease.holder})
        return out

    def lease_msg(self) -> Dict[str, Any]:
        hb = self.hbw.summary(time.monotonic())
        hb["rule"]["page_quiet_ms"] = round(PAGE_QUIET_S * 1e3)  # (the helper counts only while a page beat this recently)
        return {"t": "lease", "holder": self.lease.holder, "pages": self.pages(), "hb": hb}

    async def lease_to(self, ws, forced: bool) -> None:
        pid = self.page_of(ws)
        was = self.lease.holder
        if was == pid:
            return
        self.lease.take(pid)
        await self.emit("lease", holder=pid, was=was, by_page=pid, forced=bool(forced and was))
        if forced and was:
            await self.send_all(self.note(f"control taken by page {pid} from page {was}", "warn"))
        await self.send_all(self.lease_msg())

    async def hb_ws(self, request: web.Request) -> web.StreamResponse:
        """The laptop's heartbeat helper (PAGE_QUIET_S above): {"cmd": "hb", "ts"} -> the dead-man, only while a page
        was heard within PAGE_QUIET_S; never a page (no lease, no commands, not in the page list)."""
        if not origin_ok(request.headers.get("Origin"), request.headers.get("Host")):
            return web.Response(status=403, text="console: other origins may not connect")
        ws = web.WebSocketResponse(heartbeat=None, max_msg_size=1 << 12)
        await ws.prepare(request)
        self.helpers += 1
        await self.send_all(self.note(f"heartbeat helper connected ({self.helpers}): pages may go quiet up to "
                                      f"{PAGE_QUIET_S:.0f} s"))
        quiet = False
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                try:
                    m = json.loads(msg.data)
                except ValueError:
                    continue
                if not isinstance(m, dict) or m.get("cmd") != "hb":
                    continue
                now = time.monotonic()
                self.heard = {k: t for k, t in self.heard.items() if now - t <= PAGE_QUIET_S}
                ok = helper_may_beat(self.heard, now)
                self.hbw.beat(hbwatch.HELPER, ok, now)
                self.hbw.helper_counted = ok
                if ok:
                    motion_gate.heartbeat()
                    if (warn := self.hb_stats.beat()):
                        await self.send_all(self.note(warn, "warn"))
                elif not quiet:
                    log.warning("[console] heartbeat helper: no page heard in %.0f s -- its beats don't count", PAGE_QUIET_S)
                quiet = not ok
                await ws.send_str(json.dumps({"t": "pong", "ts": m.get("ts"), "counted": ok}))
        finally:
            self.helpers -= 1
            if not self.helpers:
                self.hbw.forget(hbwatch.HELPER)
                self.hbw.helper_counted = None
            await self.send_all(self.note(f"heartbeat helper disconnected ({self.helpers} left)"))
        return ws

    async def feed_ws(self, request: web.Request) -> web.StreamResponse:
        """Robot data for one page: joint states, odometry and camera frames as feed.py sends them.
        The page says what it can see ({"want": {...}}); nothing else is read from the robot for it."""
        if not origin_ok(request.headers.get("Origin"), request.headers.get("Host")):
            return web.Response(status=403, text="console: other origins may not connect")
        ws = web.WebSocketResponse(heartbeat=None, max_msg_size=1 << 14, compress=False)
        await ws.prepare(request)
        c = Client(ws)
        self.feed.clients.add(c)
        if self.feed.names:
            await self.feed._send(c, self.feed.names)
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                try:
                    m = json.loads(msg.data)
                except ValueError:
                    continue
                if isinstance(m, dict) and isinstance(m.get("want"), dict):
                    await self.feed.set_want(c, m["want"])
                elif isinstance(m, dict) and "ack" in m:  # camera bytes this page received (feedlink MAX_INFLIGHT, r3)
                    c.ack(m["ack"])
        finally:
            self.feed.clients.discard(c)
            c.out.close()
            await self.feed.push_want()
        return ws
