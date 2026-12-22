"""Console's LoopsMixin: the background loops: gate / owner watch, arm status, health, and the voice log's tail (ingest, history). Split out of server.py; mixed into Console there."""

from __future__ import annotations

import asyncio
import os
import resource
import time
from typing import Any, Dict, List, Optional

from roplay.runtime.g2 import motion_gate
from roplay.runtime.g2.console import events, skillview, taskdesk, voicelog
from roplay.runtime.g2.console.flow import STARTING, VOICE_STEPS
from roplay.runtime.g2.console.common import START_TIMEOUT_S, file_tail, gate_msg


class LoopsMixin:
    """The background loops: gate / owner watch, arm status, health, and the voice log's tail (ingest, history). Methods of Console (server.py), moved here unchanged."""

    async def watch(self, gate: Dict[str, Any]) -> None:
        """State and owner changes as events (from the gate loop: within 100 ms with a page open)."""
        st = tuple(gate["state"]) if gate["state"] else None
        key = (st, self.flow.state)
        if self.watched is None or key != self.watched:
            was = self.watched
            self.watched = key
            if was is None or st != was[0]:
                await self.emit("state", what="gate", was=list(was[0]) if was and was[0] else None,
                                now=list(st) if st else None, why=st[1] if st else "open")
            if was is not None and self.flow.state != was[1]:
                err = getattr(self.flow, "error", None)
                await self.emit("state", what="session", was=was[1], now=self.flow.state,
                                why=(err or {}).get("why") if isinstance(err, dict) else None)
        lock = motion_gate.owner() if not (self.homing or gate["active"]) else None
        nav = self.navdesk.job() if self.navdesk is not None else None
        own = events.owner_of(self.homing, gate["active"], self.session is not None, st is None, self.looking_now, lock,
                              nav_job=nav)
        if own != self.owner:
            was_o, self.owner = self.owner, own
            await self.emit("owner", owner=own, was=was_o)

    async def gate_loop(self) -> None:
        last, sent = None, 0.0
        while True:  # polling also latches a lost heartbeat when no motion loop is running
            m = gate_msg()  # two small reads on tmpfs: cheaper inline than a thread hand-off
            key = (m["state"], m["active"])
            if key != last or time.time() - sent > 1.0:
                if last is None or m["state"] != last[0]:
                    await self.send_all(self.note(f"gate {'open' if not m['state'] else ': '.join(m['state'])}",
                                                  "info" if not m["state"] else "warn"))
                if last is not None and m["active"] != last[1]:
                    await self.send_all(self.note(f"motion {m['active'] + ' running' if m['active'] else 'idle'}"))
                last, sent = key, time.time()
                await self.send_all(m)
            await self.watch(m)
            # 10 Hz for open pages; 2 Hz with none (motion loops check the gate every tick themselves,
            # and a lost heartbeat still latches within a second)
            every = 0.1 if self.clients else 0.5
            due = time.monotonic() + every
            await asyncio.sleep(every)
            if self.clients:  # how late this tick woke = how long a heartbeat could wait unread (hbwatch)
                now = time.monotonic()
                self.hbw.lag(now - due, now)

    async def arm_loop(self) -> None:
        """The arm's live status to open pages: a new one as it changes (the arm writes it at 4 Hz while it moves), or
        once a second (its age). A tmpfs file stat'ed inline, like the gate's; nothing is read with no page open."""
        last, sent = None, 0.0
        while True:
            if self.clients:
                try:
                    a = self.arm.read()
                except Exception as e:  # noqa: BLE001 -- a status read is never a reason to stop the loop
                    a = {"error": f"{type(e).__name__}: {e}"}
                key = (a or {}).get("t")
                if key != last or time.time() - sent > 1.0:
                    last, sent = key, time.time()
                    await self.send_all({"t": "arm", "arm": a})
            await asyncio.sleep(0.25 if self.clients else 1.0)

    async def health_loop(self) -> None:
        while True:
            await self.health_tick()
            await asyncio.sleep(1.0)

    async def health_tick(self) -> None:
        """Once a second: services, LLM, GPU/CPU; adopts a voice loop started by hand and ends the
        session when the loop is gone (with its crash line, when it crashed)."""
        loop = asyncio.get_running_loop()
        await self.feed.tick()
        self.last_health = await loop.run_in_executor(None, self.health.poll, bool(self.clients))
        self.last_health["robot"] = self.feed.summary()
        self.last_health["console_cpu"] = self.own_cpu()
        if self.clients:  # the speed pill: read only while a page is open (a few small files, cached)
            try:
                self.last_health["speed"] = await loop.run_in_executor(None, self.speed.status)
            except Exception as e:  # noqa: BLE001 -- a status read is never a reason to stop the health loop
                self.last_health["speed"] = {"error": f"{type(e).__name__}: {e}"}
        # the fault list is pushed only on a change: its last robot report rides here, once a second, so the page can tell
        # a fresh "no fault" from a stale one (NoData after faults.NODATA_S; polish 12-14 #3)
        self.last_health["faults_at"] = self.faults.watch.data_at
        await self.send_all({"t": "health", **self.last_health})
        await self.faults.tick()
        if self.clients:  # the dead-man chip: every page's heartbeat age and who has control, once a second
            await self.send_all(self.lease_msg())
        voice = self.last_health["procs"]["voice"]
        self.parked = self.voice_parked() if voice else None
        if self.parked is not None:  # (its session is over: muted, deaf, released from the robot)
            voice = False
        starting = self.flow.state == STARTING
        if starting and self.spawned and not self.pre_spawn:
            # the voice process is loading: it must stay up and say "ready" in time
            if not voice and time.time() - self.spawned > 3.0:
                why = await loop.run_in_executor(None, self.crash_reason, self.spawned) or \
                    self.voice_last_words(self.spawned) or "the voice process exited"
                await self.fail_start(self.flow.current() or "models", why)
            elif time.time() - self.spawned > START_TIMEOUT_S:
                await self.fail_start(self.flow.current() or "models",
                                      f"no 'ready' from the voice process after {START_TIMEOUT_S:.0f} s")
        if not self.busy and not starting:  # (a start torn down this tick: its process list is stale)
            if voice and self.session is None:  # started some other way (live.sh by hand): adopt it
                p = (self.sticky.get("persona") or {})
                ev = dict(p.get("ev") or {})
                if not ev.get("persona"):  # its start line rotated out of the log: ask the process
                    ev.update(await loop.run_in_executor(None, self.health.voice_args))
                sid = self.scenario_id(ev.get("scenario"), ev.get("role"))
                self.session = {"persona": ev.get("persona"), "scenario": sid, "since": p.get("at") or time.time(),
                                "ready": True}
                self.flow.adopt()
                await self.send_all(self.note(f"session live (adopted): {ev.get('persona')} / {sid}"))
            elif not voice and self.session is not None:
                since = self.session.get("since") or 0
                why = await loop.run_in_executor(None, self.crash_reason, since)
                starting = not self.session.get("ready")
                last = self.voice_last_words(since)
                msg = (f"voice loop {'crashed while starting' if starting else 'crashed'}: {why}" if why
                       else f"voice session ended (system STOP){': ' + last if last else ''}"
                       if self.session.get("voice") == "ending"
                       else f"voice loop ended by itself: {last}" if last
                       else "voice loop ended by itself (no reason in its log; see live.out)")
                if self.parked is not None:
                    msg += f" (its models kept warm for {self.warm_s:.0f} s)"
                await self.send_all(self.note(msg, "error" if why else "warn"))
                await loop.run_in_executor(None, self.save_session)
                self.unhold()
                self.spawned = None
                self.flow.end(msg, error=bool(why))
                self.session, self.ended = None, {"why": msg, "at": time.time(), "crash": bool(why)}
        await self.send_all(self.session_msg())
        await self.llm_job_tick()

    async def llm_job_tick(self) -> None:
        j = self.llm_job
        if not j or j["proc"].poll() is None:
            return
        self.llm_job = None
        tail = file_tail(os.path.join(self.data, "llm_job.log"), 300).strip()  # (an Edge-LLM build log: MBs)
        ok = j["proc"].returncode == 0
        self.health.scan_t = 0.0
        await self.send_all(self.note(f"LLM {j['brain']} {j['action']}{' ' + j['model'] if j.get('model') else ''}: "
                                      f"{'done' if ok else 'failed'}{' · ' + tail.splitlines()[-1] if tail else ''}",
                                      "info" if ok else "error"))
        await self.send_all(self.setup_msg())

    def own_cpu(self) -> Optional[float]:
        """This process's CPU, % of one core, since the last health tick."""
        r = resource.getrusage(resource.RUSAGE_SELF)
        now, prev = (time.time(), r.ru_utime + r.ru_stime), self.cpu_prev
        self.cpu_prev = now
        return round(100 * (now[1] - prev[1]) / (now[0] - prev[0]), 1) if prev and now[0] > prev[0] else None

    async def tail_loop(self) -> None:
        f, ino, buf = None, None, ""
        while True:
            try:
                st = os.stat(self.log_path)
                if f is None or st.st_ino != ino or st.st_size < f.tell():
                    if f is not None:
                        f.close()
                    f, ino, buf = open(self.log_path, errors="replace"), st.st_ino, ""
                    if not self.lines:  # first open: the recent past, for the page's history
                        if st.st_size > 256 * 1024:
                            f.seek(st.st_size - 256 * 1024)
                            f.readline()  # a partial line
                        for ln in f.readlines():
                            if (p := voicelog.parse(ln)):
                                self.keep(p)
                chunk = f.read()
                if chunk:
                    buf += chunk
                    *done, buf = buf.split("\n")
                    for ln in done:
                        if (p := voicelog.parse(ln)):
                            await self.ingest(p)
            except FileNotFoundError:
                pass
            await asyncio.sleep(0.1)

    async def ingest(self, p: Dict[str, Any]) -> None:
        """A new log line: keep it, send it; the voice process's start-up steps tick Starting, and its
        ready line makes the session Ready (muted, waiting for Go)."""
        self.keep(p)
        await self.send_all({"t": "log", "line": p})
        ev = p["ev"]
        mine = self.spawned is not None and (p["at"] is None or p["at"] >= self.spawned - 1.0)  # not an older loop's
        if ev and ev["k"] == "step" and self.flow.state == STARTING and mine:
            if ev["ok"]:
                self.flow.ok(ev["id"], ev["detail"])
                await self.send_all(self.session_msg())
            else:
                await self.fail_start(ev["id"], ev["detail"] or "failed")
            return
        if ev and ev["k"] == "ready" and self.session is not None and not self.session.get("ready"):
            self.session["ready"] = True
            if self.flow.state == STARTING and mine:
                for step in self.flow.steps:  # the voice's own steps: its ready line comes after them all
                    if step["id"] in VOICE_STEPS and step["state"] in ("pending", "running"):
                        self.flow.ok(step["id"], step["detail"] if step["state"] == "pending" and step["detail"] else "loaded")
                if self.flow.all_ok():
                    self.flow.ready()
                    self.busy = None
                    await self.send_all(self.note("session READY: voice loaded and muted, arms at the start pose. "
                                                  "Press GO to open the gate and let it talk"))
            else:
                await self.send_all(self.note("voice loop listening"))
            await self.send_all(self.session_msg())
        if ev and ev["k"] == "skillset":  # what the brain was offered, or a call outside the skill set (skillview.py)
            await skillview.on_voice(self, ev)
        if ev and ev["k"] == "tool":  # a tool refused or failed: a refusal every page sees (taskdesk.py, M8)
            await taskdesk.on_tool(self, ev)
        if ev and ev["k"] == "system" and self.session is not None:
            # the voice follows the motion gate (roplay.voice.system_state): show its side of the one state
            voice = {"pause": "paused", "run": "live", "stop": "ending", "over": "ending",
                     "muted": "muted"}.get(ev["mode"], "live")
            if self.session.get("voice", "live") != voice:
                self.session["voice"] = voice
                await self.send_all(self.session_msg())

    def keep(self, p: Dict[str, Any]) -> None:
        if p["ev"] and p["ev"]["k"] == "level":  # the mic meter's few-a-second lines: sent, never kept (history, sessions)
            return
        self.lines.append(p)
        if p["ev"] and p["ev"]["k"] in ("persona", "vocab"):
            self.sticky[p["ev"]["k"]] = p
            if p["ev"]["k"] == "persona" and self.session is not None and not self.session.get("persona"):
                self.session.update(persona=p["ev"]["persona"], since=p["at"] or self.session["since"],
                                    scenario=self.scenario_id(p["ev"].get("scenario"), p["ev"].get("role")))

    def history(self) -> List[Dict[str, Any]]:
        kept = [p for p in self.sticky.values() if p not in self.lines]
        return sorted(kept, key=lambda p: p["at"] or 0) + list(self.lines)
