"""The console's side of the robot's faults (plan console_redesign_1213 M3; faults.py holds the pure FaultWatch).

- Feed health -> FaultWatch, as each message arrives (FeedLink.on_health, every 0.5 s while a page is open): a change
  becomes `fault` events (every page, the day file) and one `faults` message with the whole list.
- Once a second (the console's health loop): NoData when the robot stopped reporting, and shelves running out.
- The first page to open, after a time with no robot data: the vendor's own logs since then (faults.scan_vendor_logs,
  in an executor), listed as "seen in the vendor log" (cleared, not yet seen) -- the user's Q16 answer.
- Commands from any page (they change only what the pages show): fault_ack {id?} (none: every unacknowledged one),
  fault_shelve {id, minutes}, fault_unshelve {id}.
- M4, from the page with control: fault_clear (the guided two-step clear, fault_clear.py, its steps live on every page)
  and contact_set {on} (the vendor's contact detection, `vendor_safety on | off`, read back). Both are interlocked HERE
  (clear_block / contact_block) and again in the process that touches the robot; neither moves anything.

Costs: nothing runs without robot data; a change is one event per fault plus one message; no file is read on the loop.
"""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from roplay.runtime.g2 import motion_gate
from roplay.runtime.g2 import vendor_faults as VF
from roplay.runtime.g2.console import faults as F
from roplay.runtime.g2.console.flow import STARTING

FIRST_LOOKBACK_S = 3600.0  # the first vendor-log read after the console starts looks back this far (it never watched)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
_GDK = "source ~/app/env.sh ~/app >/dev/null 2>&1; "  # these run with the vendor GDK (system python), as home.py does
CLEAR_CMD_ENV, CONTACT_CMD_ENV = "ROPLAY_FAULT_CLEAR_CMD", "ROPLAY_CONTACT_CMD"
CLEAR_CMD = f"{_GDK}cd {shlex.quote(ROOT)} && exec python3 -u -m roplay.runtime.g2.fault_clear"
CONTACT_CMD = f"{_GDK}cd {shlex.quote(ROOT)} && exec python3 -u -m roplay.runtime.g2.vendor_safety"
# the fake console (--fake-feed): the same steps against vendor_faults.FakeVendor
FAKE_CLEAR_CMD = f"cd {shlex.quote(ROOT)} && exec {shlex.quote(sys.executable)} -u -m roplay.runtime.g2.fault_clear --fake"
FAKE_CONTACT_CMD = f"cd {shlex.quote(ROOT)} && exec {shlex.quote(sys.executable)} -u -m roplay.runtime.g2.vendor_faults fake-contact"
CLEAR_TIMEOUT_S = 30.0  # gdk_init + DDS discovery (~2 s), two clears with their waits (~2 s): far inside this
CONTACT_TIMEOUT_S = 20.0
CONTACT_OK_GATES = ("start", "stop")  # contact on / off only with nothing running or paused mid-task (a paused play
# would resume under a different safety layer than it started with)


def fake_cmds() -> None:
    """The fake console's clear and contact commands (server --fake-feed), unless set already."""
    os.environ.setdefault(CLEAR_CMD_ENV, FAKE_CLEAR_CMD)
    os.environ.setdefault(CONTACT_CMD_ENV, FAKE_CONTACT_CMD)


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
        self.clear_cmd = os.environ.get(CLEAR_CMD_ENV) or CLEAR_CMD
        self.contact_cmd = os.environ.get(CONTACT_CMD_ENV) or CONTACT_CMD
        self.clearing: Optional[Dict[str, Any]] = None  # the guided clear: running, or the last one (its steps, result)
        self.contact_busy = False
        console.feed.on_health = self.on_health

    def msg(self) -> Dict[str, Any]:
        return {**self.watch.msg(), "log_scan": self.scan, "clear": self.clearing}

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
        if cmd == "fault_clear":
            return await self.clear(ws)
        if cmd == "contact_set":
            return await self.contact_set(ws, m)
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

    # ---- M4: the guided Clear fault (fault_clear.py), interlocked here first
    def clear_block(self) -> Optional[str]:
        """Why the guided clear may not run now (None: it may). The same walls fault_clear.py checks again itself."""
        c = self.c
        if self.clearing is not None and self.clearing.get("state") == "running":
            return "a fault clear is already running"
        if c.flow.state == STARTING:
            return "the session is starting: wait for Ready (STOP ends the start)"
        if c.homing:
            return f"busy: {c.homing}"
        st = motion_gate.state()
        if not st or st[0] != "stop":
            return "the gate is not at STOP: press STOP first (a clear must not let a waiting task move on)"
        if (act := motion_gate.activity()):
            return f"{act} is still running: wait for it to end"
        if (who := motion_gate.owner()):
            return f"{who} holds the motion lock (a stream may still be alive): stop it first"
        if self.watch.nodata:
            return "no fresh robot report: the clear cannot check the e-stops (robot data is off or stale)"
        held = self.watch.present(VF.CAUSE_KINDS)
        if held:
            return f"{', '.join(r['text'] for r in held)} pressed: release it first (the cause must be gone)"
        if not [r for r in self.watch.present() if r["kind"] not in VF.CAUSE_KINDS]:
            return "the robot reports no fault to clear"
        return None

    async def clear(self, ws) -> None:
        if (why := self.clear_block()) is not None:
            return await self.c.refuse(ws, "fault_clear", why, source="faults")
        c, pid = self.c, self.c.page_of(ws)
        self.clearing = {"state": "running", "by": pid, "at": time.time(), "steps": [], "result": None}
        c.homing = "clearing a fault"  # START / RESET / DRIVE / LOOK NOW wait; the owner chip says so
        await c.send_all(c.note(f"Clear fault (page {pid}): clear_hal_error, read back, clear_motion_control_error, "
                                "read back -- nothing moves"))
        await c.send_all(c.session_msg())
        await c.send_all(self.msg())
        res: Dict[str, Any] = {}
        try:
            res = await self.run_clear()
        except BaseException as e:  # (cancelled at shutdown, a bug): the record says so; the gate was never opened
            res = {"ok": False, "why": f"the clear did not finish: {e!r}"[:300]}
            if not isinstance(e, Exception):
                raise
        finally:
            c.homing = None
            self.clearing.update(state="done" if res.get("ok") else "refused" if res.get("refused") else "failed",
                                 result=res, ended=time.time())
            await c.emit("fault", what="clear_run", id="clear", text=res.get("why") or "", code=0,
                         state=self.clearing["state"], prio="high", by_page=pid,
                         ok=bool(res.get("ok")), left=[f.get("text") for f in res.get("left") or []])
            await c.send_all(c.note(f"Clear fault: {res.get('why')}", "info" if res.get("ok") else "error"))
            await c.send_all(c.session_msg())
            await c.send_all(self.msg())
        if res.get("refused"):  # the second wall said no (the state changed since the first): a refusal like any other
            await c.refuse(ws, "fault_clear", str(res.get("why")), source="faults")

    async def run_clear(self) -> Dict[str, Any]:
        """fault_clear.py, its STEP lines passed on to every page as they come; its RESULT."""
        proc = await asyncio.create_subprocess_exec("bash", "-c", self.clear_cmd, stdout=asyncio.subprocess.PIPE,
                                                    stderr=asyncio.subprocess.STDOUT, env={**os.environ})
        res, tail = None, []

        async def read():
            nonlocal res
            async for raw in proc.stdout:
                ln = raw.decode(errors="replace").rstrip()
                if ln.startswith("STEP "):
                    try:
                        st = json.loads(ln[5:])
                    except ValueError:
                        continue
                    steps = [x for x in self.clearing["steps"] if x.get("id") != st.get("id")]
                    self.clearing["steps"] = steps + [st]
                    await self.c.send_all(self.msg())
                elif ln.startswith("RESULT "):
                    try:
                        res = json.loads(ln[7:])
                    except ValueError:
                        pass
                elif ln:
                    tail.append(ln)
                    del tail[:-5]
        try:
            await asyncio.wait_for(read(), CLEAR_TIMEOUT_S)
            await asyncio.wait_for(proc.wait(), 5.0)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            return {"ok": False, "why": f"fault_clear took over {CLEAR_TIMEOUT_S:.0f} s (stopped); see the steps"}
        if not isinstance(res, dict):
            return {"ok": False, "why": f"fault_clear gave no result (rc {proc.returncode}): {' | '.join(tail)[-200:]}"}
        return res

    # ---- M4: the vendor's contact detection on / off (Q20: read-back plus on/off, logged)
    def contact_block(self) -> Optional[str]:
        c = self.c
        if self.contact_busy:
            return "contact detection is already being set"
        if c.homing:
            return f"busy: {c.homing}"
        st = motion_gate.state()
        if not st or st[0] not in CONTACT_OK_GATES:
            return ("a task is running: STOP it first" if not st else
                    "PAUSED mid-task: STOP or RESET first (the task would resume under another safety layer)")
        if (act := motion_gate.activity()):
            return f"{act} is still running: wait for it to end"
        if (who := motion_gate.owner()):
            return f"{who} holds the motion lock: END SESSION first"
        return None

    async def contact_set(self, ws, m: Dict[str, Any]) -> None:
        on = m.get("on")
        if not isinstance(on, bool):
            return await self.c.refuse(ws, "contact_set", "say on: true or false", source="faults")
        if (why := self.contact_block()) is not None:
            return await self.c.refuse(ws, "contact_set", why, source="faults")
        c, pid = self.c, self.c.page_of(ws)
        was = ((c.feed.power or {}).get("contact") or {})
        self.contact_busy = True
        c.homing = "contact detection " + ("on" if on else "off")
        await c.send_all(c.session_msg())
        try:
            rc, out = await self.run_contact("on" if on else "off")
        finally:
            self.contact_busy, c.homing = False, None
        back = None
        for ln in reversed(out.splitlines()):
            try:
                j = json.loads(ln)
            except ValueError:
                continue
            if isinstance(j, dict) and isinstance(j.get("read_back"), dict):
                back = j["read_back"]
                break
        ok = rc == 0 and back is not None and bool(back.get("enabled")) == on
        if back is not None:  # the read-back shows on every page now, not at the feed's next 10 s read
            c.feed.power = {**(c.feed.power or {}), "contact": {**back, "at": round(time.time(), 1)}}
        await c.emit("state", what="contact", was={k: was.get(k) for k in ("enabled", "sensitivity")} if was else None,
                     now=back, why=("on at MEDIUM" if on else "off") + (" (read back)" if ok else " -- NOT confirmed"),
                     by_page=pid)
        await c.send_all(c.note(f"contact detection {'ON' if on else 'OFF'} by page {pid}: "
                                f"{'read back ' + json.dumps(back) if ok else 'NOT confirmed: ' + out[-200:]}",
                                "warn" if ok else "error"))
        await c.send_all(c.session_msg())
        if c.last_health:
            c.last_health["robot"] = c.feed.summary()
            await c.send_all({"t": "health", **c.last_health})
        if not ok:
            await c.refuse(ws, "contact_set", f"contact detection not confirmed {'on' if on else 'off'} (rc {rc}): "
                           f"{out.strip().splitlines()[-1] if out.strip() else 'no output'}"[:300], source="faults")

    async def run_contact(self, what: str) -> Tuple[int, str]:
        try:
            proc = await asyncio.create_subprocess_exec("bash", "-c", f'{self.contact_cmd} "$@"', "contact", what,
                                                        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
            out, _ = await asyncio.wait_for(proc.communicate(), CONTACT_TIMEOUT_S)
        except asyncio.TimeoutError:
            proc.kill()
            return 1, f"took over {CONTACT_TIMEOUT_S:.0f} s"
        except OSError as e:
            return 1, repr(e)
        return proc.returncode or 0, out.decode(errors="replace")
