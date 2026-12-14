"""The console's rally desk: the Rally layout on Live (plan docs/research/console_redesign_1213.md f1, M11; user Q38/39:
a task layout in Live, stages started by script at first). Read only: nothing here starts, steers or stops a stage --
the operator's STOP / PAUSE / the dead-man act on it as on any motion, through the gate.

    {"t": "rally", ...}          to every page: a stage's live status (rally_status.py: the ball track, the planned
                                 stroke, the paddle's clearances, the person watch, the pass lines so far) + its age
    GET /rally/runs              the newest stage runs with a summary.json (newest first; pass, failed lines)
    GET /rally/run/{name}        one run's summary (every pass line)

News for every page (the event spine): a stage that ends NOT PASSED is a refusal event (source `rally`) naming the
failed lines, with the runbook's rule as its fix ("a FAIL ends that stage for the day unless the user decides
otherwise"); a refusal of the rally's own gate (the status's `refused`) is one too. A stage that passed is a log line.

Update budget: the status file is stat'ed inline RALLY_POLL_S (10 Hz, the stage's own write rate) only while a page is
open and read only when it changed; sent again RALLY_IDLE_SEND_S with nothing new (its age). The runs folder is listed
every RUNS_POLL_S (an executor) while a page is open. Nothing on the robot's side changes.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from aiohttp import web

from roplay.runtime.g2 import rally_status as RS

log = logging.getLogger("roplay.console")

SOURCE = "rally"
RALLY_POLL_S = 0.1  # = rally_status.PERIOD_S
RALLY_IDLE_SEND_S = 1.0
RUNS_POLL_S = 5.0  # s between two listings of $ROPLAY_DATA/ping_pong (a new summary is news within this)
SLEEP_NO_PAGE_S = 1.0
FAIL_FIX = {"label": "See the failed lines (Live → Rally). The runbook: a FAIL ends the stage for the day", "page": "live"}
GATE_FIX = {"label": "Nothing to do: the rally's gate held the arm (it refused a paddle too close to the table or the net)"}


def fail_why(run: Dict[str, Any]) -> str:
    failed = run.get("failed") or []
    return f"{run.get('stage')} NOT PASSED ({len(failed)} of {run.get('n')} lines): " + ", ".join(failed[:4]) + \
        (" …" if len(failed) > 4 else "")


class RallyDesk:
    def __init__(self, console: Any, env=None):
        self.c = console
        self.p = RS.path(env)
        self.status: Optional[Dict[str, Any]] = None
        self._mtime: Optional[float] = None
        self.sent_at = 0.0
        self.runs: List[Dict[str, Any]] = []
        self.runs_at = 0.0
        self._known: Optional[set] = None  # run names seen (None: not listed yet -- the first listing is history)
        self._refused_seen: set = set()
        self._primed = False

    def view(self) -> Dict[str, Any]:
        now = time.time()
        live = RS.fresh(self.status, now)
        s = dict(self.status or {})
        return {"t": "rally", **s, "live": live, "age_s": round(now - s["at"], 2) if s.get("at") else None,
                "runs": self.runs[:8], "stages": RS.STAGES}

    def read(self) -> bool:
        if not self.p:
            return False
        try:
            mt = os.stat(self.p).st_mtime
        except OSError:
            return False
        if mt == self._mtime:
            return False
        self._mtime = mt
        d = RS.read(self.p)
        if d is None:
            return False
        self.status = d
        return True

    async def news(self) -> None:
        s = self.status or {}
        keys = {(r.get("at"), r.get("why")) for r in s.get("refused") or []}
        if not self._primed:  # what was there before this console read it is history
            self._primed, self._refused_seen = True, keys
            return
        for r in s.get("refused") or []:
            k = (r.get("at"), r.get("why"))
            if k not in self._refused_seen:
                self._refused_seen.add(k)
                await self.c.emit("refusal", cmd=f"rally_{s.get('stage') or 'stage'}", why=f"the rally's gate refused: {r.get('why')}",
                                  fix=dict(GATE_FIX), source=SOURCE, by_page=None)

    async def list_runs(self) -> bool:
        """List the runs; a new one is news. True: the list changed."""
        runs = await asyncio.get_running_loop().run_in_executor(None, RS.runs, self.c.data)
        names = {r["name"] for r in runs}
        new = [] if self._known is None else [r for r in runs if r["name"] not in self._known]
        changed = self._known is None or bool(new) or [r["name"] for r in runs] != [r["name"] for r in self.runs]
        self._known = (self._known or set()) | names
        self.runs = runs
        for r in reversed(new):
            if r["pass"]:
                await self.c.send_all(self.c.note(f"RALLY {r['stage']} passed ({r['n']} lines): {r['name']}"))
            else:
                await self.c.emit("refusal", cmd=f"rally_{r['stage']}", why=fail_why(r), fix=dict(FAIL_FIX), source=SOURCE,
                                  by_page=None)
        return changed

    async def tick(self) -> None:
        now = time.time()
        new = self.read()
        if new:
            await self.news()
        if now - self.runs_at >= RUNS_POLL_S:
            self.runs_at = now
            new = await self.list_runs() or new
        if new or now - self.sent_at >= RALLY_IDLE_SEND_S:
            self.sent_at = now
            await self.c.send_all(self.view())

    async def loop(self) -> None:
        while True:
            if self.c.clients:
                try:
                    await self.tick()
                except Exception as e:  # noqa: BLE001 -- never a reason to stop the loop
                    log.warning("rally desk: %r", e)
                await asyncio.sleep(RALLY_POLL_S)
            else:
                await asyncio.sleep(SLEEP_NO_PAGE_S)

    # ---- HTTP (GET only)
    async def runs_h(self, request: web.Request) -> web.StreamResponse:
        runs = await asyncio.get_running_loop().run_in_executor(None, RS.runs, self.c.data)
        return web.json_response({"runs": runs, "stages": RS.STAGES}, headers={"Cache-Control": "no-store"})

    async def run_h(self, request: web.Request) -> web.StreamResponse:
        name = request.match_info["name"]
        if "/" in name or name.startswith("."):
            raise web.HTTPNotFound()
        s = await asyncio.get_running_loop().run_in_executor(None, RS.summary, Path(self.c.data) / RS.RUNS_DIR / name)
        if s is None:
            raise web.HTTPNotFound(text=f"no summary for {name}")
        return web.json_response(s, headers={"Cache-Control": "no-store"})

    def install(self, app: web.Application) -> None:
        app.router.add_get("/rally/runs", self.runs_h)
        app.router.add_get("/rally/run/{name}", self.run_h)


def install(app: web.Application, console: Any) -> RallyDesk:
    d = RallyDesk(console)
    console.rallydesk = d
    d.install(app)
    return d
