"""Console's CommandsMixin: the page's commands on /ws (START / PAUSE / RESET / STOP / session ...) and their refusals. Split out of server.py; mixed into Console there."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict, Optional

from roplay.runtime.g2 import motion_gate
from roplay.runtime.g2.console import events, skillview
from roplay.runtime.g2.console.flow import ERROR, READY, STARTING
from roplay.runtime.g2.console.common import ID, SPEED_SCENARIOS, gate_msg, log


class CommandsMixin:
    """The page's commands on /ws (START / PAUSE / RESET / STOP / session ...) and their refusals. Methods of Console (server.py), moved here unchanged."""

    async def refuse(self, ws, cmd: str, why: str, fix: Optional[Dict[str, Any]] = None, source: str = "console") -> None:
        """A refused command, seen by every page (an event with the reason and the fix, and a log line) and in the
        day file; the asking page also gets the gate and session as they are (events.py, plan g1)."""
        log.warning("[console] %s refused: %s", cmd.upper(), why)  # (in the log too: 12-12 a CLEAR refusal showed only on the page)
        await self.send_all(self.note(f"{cmd.upper()} refused: {why}", "warn"))
        await self.emit("refusal", cmd=cmd, why=why, fix=fix or events.fix_for(why, source), source=source,
                        by_page=self.page_of(ws) if ws is not None else None)
        if ws is not None:
            await self.post(ws, json.dumps(gate_msg()))
            await self.post(ws, json.dumps(self.session_msg()))

    async def command(self, ws, m: Dict[str, Any]) -> None:
        """golive {persona, scenario, arm, tts} = Start session (Off / Ended / Error -> Starting -> Ready) /
        go (Ready -> Live: START + unmute) / start (only from START, arms at the start pose; in Ready it is
        Go; refused while Starting) / pause (tap) / resume (only while paused) / reset (paused, stopped
        or START: cancel the task, drive to the start pose, back to START; never while running: PAUSE
        first; not while Starting) / stop (the gate; while Starting it also ends the start) / end (END
        SESSION; while Starting the same as STOP for the session)."""
        cmd = m.get("cmd")
        if cmd == "hb":
            motion_gate.heartbeat()
            if (warn := self.hb_stats.beat()):  # (several pages: their beats interleave, the gaps only shrink)
                await self.send_all(self.note(warn, "warn"))
            await self.post(ws, json.dumps({"t": "pong", "ts": m.get("ts")}))
            pid, now = self.page_of(ws), time.monotonic()
            self.beats[pid] = self.heard[pid] = now
            self.hbw.beat(pid, True, now)
            return
        pid = self.page_of(ws)
        # sent beside the command, never before it: a STOP must not wait on a broadcast (pages order events by seq)
        self.background(self.send_all(self.spine.make("command", cmd=cmd, args=events.command_args(m), by_page=pid)))
        if cmd == "lease_take":  # this page takes control (from another page: a force-take, logged)
            return await self.lease_to(ws, forced=True)
        if cmd == "lease_release":
            if self.lease.drop(pid):
                await self.emit("lease", holder=None, was=pid, by_page=pid, forced=False)
                await self.send_all(self.lease_msg())
            return
        if (why := self.lease.check(pid, cmd)) is not None:
            return await self.refuse(ws, cmd, why, fix=dict(events.TAKE))
        if cmd in events.LEASED_CMDS and self.lease.holder is None:  # a free lease: the page that commands takes it
            await self.lease_to(ws, forced=False)
        if cmd in ("fault_ack", "fault_shelve", "fault_unshelve", "fault_clear", "contact_set"):  # faultdesk.py
            return await self.faults.command(ws, m)
        if cmd in ("set", "pose_save", "pose_delete", "words", "station_save", "station_delete", "persona_edit",
                   "persona_copy", "persona_remove", "llm", "llm_test", "say"):
            return await self.setup_cmd(ws, m)
        if cmd == "skillset_edit":  # a persona's or a scenario's skill set (skillview.py): moves nothing
            return await skillview.edit_cmd(self, ws, m)
        if cmd == "drive":
            return await self.drive(ws, m)
        if cmd in ("nav_go", "nav_follow", "nav_stop", "place_teach", "place_forget", "landmark_accept",
                   "landmark_rename", "landmark_reject") and self.navdesk is not None:  # (landmark_*: navigation 3)
            return await self.navdesk.command(ws, m)  # Places / the nav task (navdesk.py): the base via the nav lane
        if cmd in ("factory_run", "factory_cancel"):  # factory jobs on this machine (factorydesk.py): never the robot, never the Thor
            return await self.factorydesk.command(ws, m)
        if cmd == "look_now":
            return await self.look_now(ws, m)
        if cmd == "skill_play":  # the bench's Play on robot: a rehearsed skill run, the way DRIVE runs (console/bench.py)
            from roplay.runtime.g2.console import bench

            return await bench.of(self).play(ws, m)
        if cmd == "skill_clear":  # the bench's clearance: a person clears a gesture for the robot (console/bench.py)
            from roplay.runtime.g2.console import bench

            return await bench.of(self).clear_cmd(ws, m)
        if cmd not in ("stop", "start", "pause", "resume", "reset", "end", "golive", "go"):
            return
        s = motion_gate.state()
        kind = s[0] if s else None
        loop = asyncio.get_running_loop()
        if cmd == "go" or (cmd == "start" and self.flow.state == READY):
            return await self.go(ws)
        if cmd in ("start", "reset") and self.flow.state == STARTING:
            return await self.refuse(ws, cmd, "the session is starting: wait for Ready (STOP ends the start)")
        if cmd in ("start", "reset") and self.homing:
            return await self.refuse(ws, cmd, f"RESET is {self.homing}")
        if cmd == "stop":
            motion_gate.stop("console STOP")
            if self.flow.state == STARTING:
                await self.stop_start("STOP")
        elif cmd == "pause":
            if kind in ("stop", "start"):
                return await self.refuse(ws, cmd, "stopped: RESET first" if kind == "stop" else "nothing running")
            motion_gate.pause("console PAUSE")
        elif cmd == "resume":
            if kind != "pause":
                return await self.refuse(ws, cmd, "stopped: the task ended, RESET instead" if kind else "not paused")
            motion_gate.rearm()
            motion_gate.heartbeat()  # this console keeps driving
        elif cmd == "start":
            if kind != "start":
                return await self.refuse(ws, cmd, "RESET first" if kind else "already running")
            self.homing = "checking the pose"
            await self.send_all(self.session_msg())
            try:
                ok, why = await loop.run_in_executor(None, self.home, "check")
            finally:
                self.homing = None
            if not ok:
                await self.refuse(ws, "start", why)
                return await self.send_all(self.session_msg())
            if motion_gate.state() != s:  # pressed STOP / RESET... while checking
                return await self.refuse(ws, "start", "dropped: the gate changed while checking")
            motion_gate.rearm()
            motion_gate.heartbeat()
        elif cmd == "reset":
            if not kind:
                return await self.refuse(ws, cmd, "running: PAUSE first")
            ok, why = await self.drive_home()
            if not ok and motion_gate.activity():
                return
        elif cmd == "end":
            if self.flow.state == STARTING:
                motion_gate.stop("session ended")  # first, and latched: nothing moves until RESET
                await self.stop_start("END SESSION")
            else:
                motion_gate.stop("session ended")  # first, whatever else is going on, and latched: nothing moves until RESET
                await self.send_all(gate_msg())
                if self.busy:
                    return await self.refuse(ws, cmd, f"session {self.busy} (motion is stopped)")
                self.busy = "ending"
                await self.send_all(self.session_msg())
                # the voice ends its session itself on the gate's STOP (the arm home, its record) and parks
                # with its models loaded (warm); live.sh end stops it if it neither parks nor exits in time
                path = None
                try:  # (`busy` always clears: a stuck "ending" was refused every later command that checks it)
                    rc, out = await loop.run_in_executor(None, self.live_sh, "end" if self.warm_s > 0 else "stop")
                    self.unhold()
                    path = await loop.run_in_executor(None, self.save_session)
                finally:
                    had = self.session is not None or self.spawned is not None
                    self.session, self.busy, self.ended, self.spawned = None, None, None, None
                if had:
                    self.flow.end("END SESSION")
                self.health.scan_t = 0.0
                await self.send_all(self.note(f"session ended; saved {path or 'nothing'}"))
        elif cmd == "golive":
            retry = bool(m.get("retry"))
            if retry:  # Retry from the failed step (flow.py): the failed attempt's own picks, never the page's
                if self.flow.state != ERROR or not self.last_start:
                    return await self.refuse(ws, cmd, "nothing to retry (no failed start since the console started): "
                                                      "Start session")
                m = {**m, **self.last_start}
            persona = str(m.get("persona", ""))
            if persona not in {p["id"] for p in self.personas} or not ID.match(persona):
                return await self.refuse(ws, cmd, f"unknown persona {persona!r}")
            # two choices: the scenario (what it does) and the persona (who it is); old names map
            sc = self.scenario_for(str(m.get("scenario") or ""), str(m.get("role") or ""))
            if sc is None:
                return await self.refuse(ws, cmd, f"unknown scenario {m.get('scenario') or m.get('role')!r}")
            arm = m.get("arm") or None
            if arm not in (None, "twin", "real"):
                return await self.refuse(ws, cmd, f"the arm is twin or real, not {arm!r}")
            tts = str(m.get("tts") or self.tts_size())
            if tts not in ("1.7b", "0.6b"):
                return await self.refuse(ws, cmd, f"unknown voice model {tts!r}")
            # a fresh look, not the last health poll: right after END that still lists the old loop
            if self.busy or self.session or ((await loop.run_in_executor(None, self.health.procs)).get("voice")
                                             and await loop.run_in_executor(None, self.voice_parked) is None):
                return await self.refuse(ws, cmd, "a session is already live: END SESSION first")
            if self.homing:
                return await self.refuse(ws, cmd, f"RESET is {self.homing}")
            table_scene = None
            if sc["id"] == "cleanup" and (arm or (sc.get("options") or {}).get("arm")) == "real":
                # the real arm reaches only into a table the eyes saw lately, after the robot last moved: the
                # session takes a fresh look for the person's words before every pick (--eyes local), so it
                # starts on the newest look (or none) and nothing moves until that first look
                from roplay.runtime.g2.freshlook import newest_fresh_look

                fl = await loop.run_in_executor(None, newest_fresh_look, self.looks_dir())
                table_scene = fl.get("scene")
                await self.send_all(self.note("Start session, real arm: the robot looks at the table (eyes) before each pick"
                                              + (f"; starting from {fl['scene']}" if fl.get("scene") else "")))
            if sc["id"] == "social" and (arm or (sc.get("options") or {}).get("arm")) == "real":
                # every gesture is rehearsed in a twin of the space around the robot: the newest eyes look (LOOK NOW),
                # else the scenario's measured table, said loudly (a counter that moved since would not be in it)
                from roplay.runtime.g2.freshlook import newest_fresh_look

                fl = await loop.run_in_executor(None, newest_fresh_look, self.looks_dir())
                table_scene = fl.get("scene")
                await self.send_all(self.note(
                    f"Start session, social, real arm: gestures rehearse against the look {fl['scene']}" if table_scene
                    else "Start session, social, real arm: no fresh eyes look, so gestures rehearse against the measured "
                         f"table {(sc.get('options') or {}).get('table_scene')}: press LOOK NOW first if the counter is "
                         "not that table", "info" if table_scene else "warn"))
            if sc["id"] in SPEED_SCENARIOS and (arm or (sc.get("options") or {}).get("arm")) == "real":
                if self.settings.get("speed", "operator") == "operator":  # loud: the supervised fast default (D1)
                    await self.send_all(self.note(
                        "FAST SPEED (operator only): reaching up to 1.5 rad/s, arm points under 1.0 m/s. Only you, at the "
                        "console with the e-stop, near the robot. Robot → Settings: speed = near for the slow caps.", "warn"))
            return await self.start_session(persona, sc, arm, tts, table_scene, retry=retry)
        await self.send_all(self.note(f"command {cmd.upper()}", "warn" if cmd in ("stop", "pause", "end") else "info"))
        await self.send_all(gate_msg())
        await self.send_all(self.session_msg())

    async def stop_start(self, why: str) -> None:
        """STOP / END SESSION while Starting: the start ends (Ended, not Error). Its own task finishes the
        step it is on (RESET sees the STOP) and tears down; once the voice process runs, here."""
        self.flow.aborted = why
        await self.send_all(gate_msg())
        if not self.pre_spawn:
            await self.abort_start()
