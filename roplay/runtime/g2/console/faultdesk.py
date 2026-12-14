"""The console's side of the robot's faults (plan console_redesign_1213 M3; faults.py holds the pure FaultWatch).

- Feed health -> FaultWatch, as each message arrives (FeedLink.on_health, every 0.5 s while a page is open): a change
  becomes `fault` events (every page, the day file) and one `faults` message with the whole list.
- Once a second (the console's health loop): NoData when the robot stopped reporting, and shelves running out.
- The first page to open, after a time with no robot data: the vendor's own logs since then (faults.scan_vendor_logs,
  in an executor), listed as "seen in the vendor log" (cleared, not yet seen) -- the user's Q16 answer.
- Commands from any page (they change only what the pages show): fault_ack {id?} (none: every unacknowledged one),
  fault_shelve {id, minutes}, fault_unshelve {id}.

Costs: nothing runs without robot data; a change is one event per fault plus one message; no file is read on the loop.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List, Optional, Tuple

from roplay.runtime.g2.console import faults as F

FIRST_LOOKBACK_S = 3600.0  # the first vendor-log read after the console starts looks back this far (it never watched)


def faults_of(health: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The structured faults of a health message; an older feed (errors / estop only) mapped to the same shape."""
    if isinstance(health.get("faults"), list):
        return health["faults"]
    out = [{"id": "err:" + e, "kind": "body", "code": 0, "text": e} for e in health.get("errors") or ()]
    out += [{"id": "estop:" + k, "kind": "estop", "code": 1, "text": k.replace("_", " ") + " e-stop"}
            for k, v in (health.get("estop") or {}).items() if v]
    return out


class FaultDesk:
    def __init__(self, console, log_dir: Optional[str] = None):
        self.c = console
        self.watch = F.FaultWatch()
        self.log_dir = log_dir or F.VENDOR_LOG_DIR
        self.scan: Optional[Dict[str, Any]] = None  # the last vendor-log read: when, since, what it read and found
        self.scanning = False
        self.started = time.time()
        console.feed.on_health = self.on_health

    def msg(self) -> Dict[str, Any]:
        return {**self.watch.msg(), "log_scan": self.scan}

    # ---- the robot's report
    def on_health(self, health: Dict[str, Any]) -> None:
        changes = self.watch.update(faults_of(health))
        if changes:
            self.c.background(self.publish(changes))

    async def publish(self, changes: List[Tuple[str, Dict[str, Any]]], by_page: Optional[str] = None) -> None:
        for what, r in changes:
            if what == "data":
                continue
            await self.c.emit("fault", what=what, id=r["id"], text=r["text"], code=r["code"], state=r["state"],
                              prio=r["prio"], by_page=by_page)
            if what == "raised":
                await self.c.send_all(self.c.note(f"ROBOT FAULT: {r['text']}", "error"))
            elif what == "cleared":
                await self.c.send_all(self.c.note(f"robot fault gone: {r['text']} (until someone acknowledges it, it "
                                                  f"stays listed)", "warn"))
        await self.c.send_all(self.msg())

    async def tick(self) -> None:
        """Once a second: NoData, and shelves that ran out."""
        ch: List[Tuple[str, Dict[str, Any]]] = [("expired", r) for r in self.watch.expire()]
        if self.watch.check_data():
            await self.c.send_all(self.c.note("no robot report for %.0f s: the fault list has no data" % F.NODATA_S, "warn"))
        elif not ch:
            return
        await self.publish(ch)

    # ---- the vendor's own log, for the time no page watched
    async def page_opened(self, first: bool) -> None:
        if not first or self.scanning or not self.watch.nodata:
            return
        self.scanning = True
        self.c.background(self.read_vendor_log())

    async def read_vendor_log(self) -> None:
        now = time.time()
        since = self.watch.data_at or (self.started - FIRST_LOOKBACK_S)
        try:
            res = await asyncio.get_running_loop().run_in_executor(None, lambda: F.scan_vendor_logs(since, now, self.log_dir))
        except Exception as e:  # noqa: BLE001
            res = {"lines": [], "read": [], "partial": False, "err": repr(e)[:200], "dir": self.log_dir}
        finally:
            self.scanning = False
        recs = self.watch.past(res["lines"])
        self.scan = {"at": now, "since": since, "read": res["read"], "partial": res["partial"], "err": res["err"],
                     "dir": res["dir"], "found": len(res["lines"])}
        if recs or res["err"] or not res["read"]:
            word = (f"{len(recs)} fault line(s) in the vendor's log while no page was open" if recs else
                    f"vendor log not read: {res['err'] or 'no logs in ' + res['dir']}")
            await self.c.send_all(self.c.note(word, "warn" if recs or res["err"] else "info"))
        await self.publish([("logged", r) for r in recs])

    # ---- what a person does (any page: it changes only what the pages show)
    async def command(self, ws, m: Dict[str, Any]) -> None:
        cmd, pid = m.get("cmd"), self.c.page_of(ws)
        fid = m.get("id")
        fid = str(fid) if fid is not None else None
        if cmd == "fault_ack":
            done = self.watch.ack(fid, pid)
            if fid is not None and not done:
                return await self.c.refuse(ws, cmd, f"no unacknowledged fault {fid!r} (already acknowledged?)",
                                           fix={"label": "Open the fault list", "page": "robot/health"}, source="faults")
            return await self.publish([("ack", r) for r in done], pid)
        if cmd == "fault_shelve":
            try:
                minutes = float(m.get("minutes"))
            except (TypeError, ValueError):
                minutes = -1.0
            if minutes not in F.SHELVE_MIN:
                return await self.c.refuse(ws, cmd, "shelve for " + ", ".join(map(str, F.SHELVE_MIN)) + " minutes",
                                           source="faults")
            r = self.watch.shelve(fid or "", minutes, pid)
            if r is None:
                return await self.c.refuse(ws, cmd, f"no fault {fid!r} to shelve", source="faults")
            await self.c.send_all(self.c.note(f"fault shelved for {minutes:.0f} min by page {pid}: {r['text']}", "warn"))
            return await self.publish([("shelve", r)], pid)
        if cmd == "fault_unshelve":
            r = self.watch.unshelve(fid or "")
            if r is None:
                return await self.c.refuse(ws, cmd, f"no shelved fault {fid!r}", source="faults")
            return await self.publish([("unshelve", r)], pid)
