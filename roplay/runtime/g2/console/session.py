"""Console's SessionMixin: the session's one state (flow.py): Start session -> Starting -> Ready -> Go -> Live -> end; the voice process. Split out of server.py; mixed into Console there."""

from __future__ import annotations

import asyncio
import os
import subprocess
import time
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlsplit

from roplay.runtime.g2 import motion_gate
from roplay.runtime.g2.console.flow import READY, STARTING
from roplay.runtime.g2.voice import warm
from roplay.runtime.navigation.base_limits import CEILING as NAV_DEFAULT
from roplay.runtime.navigation import nav_link
from roplay.runtime.g2.console import navdesk
from roplay.runtime.g2.console.common import ARM_SCENARIOS, LIVE_SH, NAV_SPEED_ENV, ROOT, gate_msg, hold_path, log


class SessionMixin:
    """The session's one state (flow.py): Start session -> Starting -> Ready -> Go -> Live -> end; the voice process. Methods of Console (server.py), moved here unchanged."""

    def voice_parked(self) -> Optional[Dict[str, Any]]:
        """The parked (warm) voice process, if there is one now (voice/warm.py)."""
        try:
            return warm.parked(self.data)
        except Exception:  # noqa: BLE001 -- an unreadable state file: nothing parked
            return None

    def session_msg(self) -> Dict[str, Any]:
        p = self.parked
        return {"t": "session", "live": self.session is not None, "busy": self.busy, "homing": self.homing,
                "looking_now": self.looking_now,
                "voice_warm": {"pid": p.get("pid"), "until": p.get("until")} if p and not self.session else None,
                "reused": self.reused if self.session else False,
                "ended": None if self.session else self.ended,
                "start_pose": self.start_pose, **(self.session or {}), **self.flow.msg()}

    # ---- the session's one state (flow.py): Start session -> Starting -> Ready -> Go -> Live
    def hold(self) -> None:
        try:
            with open(hold_path(), "w") as f:
                f.write(f"{time.time():.3f}\n")
        except OSError as e:
            log.warning("voice hold not written: %r", e)

    def unhold(self) -> None:
        try:
            os.remove(hold_path())
        except FileNotFoundError:
            pass
        except OSError as e:
            log.warning("voice hold not removed: %r", e)

    def llm_check(self, url: str) -> Optional[str]:
        """Why the LLM server at `url` can't be used now (None: it answers)."""
        r = self.health.look(url)
        return None if r.get("ok") else f"{url} not answering ({r.get('err')})"

    def voice_last_words(self, since: float) -> Optional[str]:
        """What the voice process said last about why it stopped (this session's lines): its 'session
        over' line, else its last error line."""
        err = None
        for p in reversed(self.lines):
            if p["src"] != "voice" or (p["at"] is not None and p["at"] < since - 1.0):
                continue
            ev = p["ev"] or {}
            if ev.get("k") == "system" and ev.get("mode") == "over":
                return f"session over ({ev.get('why') or '-'})"
            if err is None and ev.get("k") == "step" and not ev.get("ok"):  # its own failed step: the why, as ingest shows it
                err = ev.get("detail") or "failed"
            elif err is None and p["lvl"] == "error":
                err = p["msg"].replace("[voice] ", "", 1)
        return err

    async def drive_home(self) -> Tuple[bool, str]:
        """RESET's motion: cancel a paused task (it must see STOP and end first), drive the arms to the
        start pose under the gate (PAUSE holds it, STOP ends it), land in START. (ok, why); ok only
        when the gate is waiting at START with the arms there."""
        loop = asyncio.get_running_loop()
        s = motion_gate.state()
        if s and s[0] == "pause":  # cancel the paused task: it must see STOP and end before anything moves
            motion_gate.stop("task cancelled (RESET while paused)")
            await self.send_all(gate_msg())
        # ... and let go of the robot (the one-mover lock): until then opening the gate for home.py opens it for
        # THAT process -- a task paused between two moves reports no activity and hasn't read the STOP yet, and
        # would carry on -- and home.py would be refused the robot anyway
        t = time.time()
        while (motion_gate.activity() or motion_gate.owner()) and time.time() - t < 3.0:
            await asyncio.sleep(0.05)
        busy, held = motion_gate.activity(), motion_gate.owner()
        if busy or held:
            what = f"{busy} still running" if busy else f"{held} still holds the robot"
            left = "left STOPPED" if s and s[0] == "pause" else "nothing changed"
            hint = "" if busy else " (a live session keeps the arm: END SESSION, then RESET)"
            await self.send_all(self.note(f"RESET: {what} after 3 s, {left}{hint}", "error"))
            await self.send_all(gate_msg())
            return False, f"{what} after 3 s ({left})"
        # the straight way home, checked in the twin first (12-10 review B14: it never was)
        self.homing = "checking the way home"
        await self.send_all(self.session_msg())
        try:
            clear, line_why = await loop.run_in_executor(None, self.home_line_check)
        finally:
            self.homing = None
        await self.send_all(self.note(f"RESET: {line_why}", "info" if clear and "NOT" not in line_why else "warn"))
        if not clear:
            if s is None or s[0] != "stop":
                motion_gate.stop(f"RESET refused: {line_why}")
            await self.send_all(gate_msg())
            await self.send_all(self.session_msg())
            return False, f"RESET refused: {line_why} -- move the arm clear by hand (or a rehearsed recover), then RESET"
        # home.py moves under the gate like any task: PAUSE holds it, STOP ends it
        self.homing = "driving to the start pose"
        motion_gate.rearm()
        motion_gate.heartbeat()
        await self.send_all(self.note(f"RESET: driving the arms to start pose '{self.start_pose}'"))
        await self.send_all(gate_msg())
        await self.send_all(self.session_msg())
        try:
            ok, why = await loop.run_in_executor(None, self.home, "go")
        except BaseException as e:  # (cancelled at shutdown, a bug): never leave the gate open behind it
            motion_gate.stop(f"RESET failed: {e!r}")
            raise
        finally:
            self.homing = None
        g = motion_gate.state()
        if ok and g is None:
            motion_gate.start(f"at start pose '{self.start_pose}'")
        elif not ok and (g is None or g[0] == "pause"):  # it failed with nothing else closing the gate
            motion_gate.stop(f"RESET failed: {why}")
        await self.send_all(self.note(f"RESET: {why}", "info" if ok else "error"))
        g = motion_gate.state()
        if ok and (g is None or g[0] != "start"):
            return False, f"the gate is {g[0] if g else 'open'} ({g[1] if g else '-'}), not waiting at START"
        return ok, why

    def kept_steps(self) -> Dict[str, str]:
        """What a retry keeps of the failed attempt (flow.py KEEPABLE), each with why it still holds. RESET: the gate
        is still at START with nothing running or holding the robot (GO's own pose check runs again before the gate
        opens, so keeping it skips no check: it only saves driving arms that are already home)."""
        kept: Dict[str, str] = {}
        g = motion_gate.state()
        if self.flow.keepable("reset") and g is not None and g[0] == "start" and not self.homing \
                and not motion_gate.activity() and not motion_gate.owner():
            kept["reset"] = (f"kept from attempt {self.flow.attempt}: the gate stayed at START ({g[1]}) and nothing "
                             "moved; GO checks the pose again")
        return kept

    async def start_session(self, persona: str, sc: Dict[str, Any], arm: Optional[str], tts: str,
                            table_scene: Optional[str], retry: bool = False) -> None:
        """Start session: Starting's steps in order (flow.py). The console's own steps run here; the
        voice process's are ticked by its log lines (ingest) and watched by health_tick. `retry`: the failed
        attempt's picks again, from its failed step (kept_steps)."""
        loop = asyncio.get_running_loop()
        self.last_start = {"persona": persona, "scenario": sc["id"], "arm": arm, "tts": tts, "table_scene": table_scene}
        kept = self.kept_steps() if retry else {}
        opts = sc.get("options") or {}
        mode = opts.get("brain", "llm")
        b = self.settings["brain"]
        args = self.go_args(persona, sc, arm, table_scene)
        url = self.brains["edge"] if mode == "tools" else None if mode == "echo" or b == "echo" else self.brains[b]
        local = mode == "llm" and b == "local"  # llama.cpp: live.sh starts it with the voice process
        armed = "--arm" in args
        real = armed and args[args.index("--arm") + 1] == "real"
        ids = (["llm"] if url and not local else []) + ["reset", "voice"] + (["llm"] if url and local else []) + \
            (["arm"] if armed else []) + (["eyes"] if "--eyes" in args else []) + ["models"]
        host = urlsplit(url).netloc if url else ""
        self.flow.begin(ids, {"llm": f"Brain LLM reachable ({host})" if url else "Brain LLM",
                              "arm": "Robot connection (GDK)" if real else "Arm (twin)",
                              "models": "Speech models and brain loaded (STT / TTS / brain)"}, kept=kept, retry=retry)
        self.busy, self.ended, self.spawned, self.pre_spawn = "starting", None, None, True
        self.session = {"persona": persona, "since": time.time(), "ready": False, "tts": tts,
                        "brain": b, "scenario": sc["id"], "scenario_name": sc["name"], "mode": mode,
                        "arm": (arm or opts.get("arm") or "twin") if sc["id"] in ARM_SCENARIOS else None}
        await self.send_all(self.note(f"Start session: {persona} / {sc['id']}" + (f", arm {self.session['arm']}"
                                                                                    if self.session["arm"] else "")))
        await self.send_all(self.session_msg())
        self.hold()  # the voice starts muted: nothing heard is answered until Go
        try:
            if url and not local:
                self.flow.run("llm", url)
                await self.send_all(self.session_msg())
                why = await loop.run_in_executor(None, self.llm_check, url)
                if why:
                    return await self.fail_start("llm", why)
                self.flow.ok("llm", url)
            if self.flow.aborted:
                return await self.abort_start()
            if "reset" not in kept:
                self.flow.run("reset", f"start pose '{self.start_pose}'")
                await self.send_all(self.session_msg())
                g = motion_gate.state()
                if g is None:  # open: only when nothing moves (then closing it first is only safer)
                    if (who := motion_gate.activity()):
                        return await self.fail_start("reset", f"{who} is running: PAUSE or STOP it first")
                    motion_gate.start("session starting")
                ok, why = await self.drive_home()
                if self.flow.aborted:
                    return await self.abort_start()
                if not ok:
                    return await self.fail_start("reset", why)
                self.flow.ok("reset", why)
            self.flow.run("voice")
            await self.send_all(self.session_msg())
            try:  # read by the TTS sidecar (restarts if its size differs, ~15 s) and the voice loop
                with open(os.path.join(self.data, "tts_size"), "w") as f:
                    f.write(tts + "\n")
            except OSError as e:
                log.warning("voice model choice not saved: %r", e)
            self.spawned = time.time()
            vargs = ("loop", "--persona", persona, *args, "--save-dir", os.path.join(self.data, "turns"),
                     "--hold-file", hold_path())
            self.reused = False
            env_same = self.spawn_env in (None, self.session_env())  # (a parked process keeps the env it started with)
            if not env_same:
                await self.send_all(self.note("warm voice process not reused: the base speed setting changed"))
            if env_same and self.warm_s > 0 and await loop.run_in_executor(None, self.voice_parked) is not None:
                # the parked process takes the session when its settings are these (else: a fresh start)
                rc, out = await loop.run_in_executor(None, self.live_sh, "reuse", *vargs)
                self.reused = rc == 0
                if not self.reused:
                    await self.send_all(self.note(f"warm voice process not reused: {(out.splitlines() or ['-'])[-1][:200]}"))
            if not self.reused:
                rc, out = await loop.run_in_executor(None, self.live_sh, "start", *vargs)
                self.spawn_env = self.session_env()
            self.health.scan_t = 0.0
            if rc != 0:
                return await self.fail_start("voice", f"live.sh start failed: {out}")
            if self.flow.aborted:
                return await self.abort_start()
            m = self.flow.step("models")
            if self.reused and m is not None:
                m["label"] = "models: warm (reused)"
            self.session["reused"] = self.reused
            self.flow.ok("voice", ("reused the warm voice process (models loaded): " if self.reused else "")
                         + (out.splitlines() or [""])[-1][:200])
            if url and local:
                self.flow.run("llm", url)
                why = await loop.run_in_executor(None, self.llm_check, url)
                if why:
                    return await self.fail_start("llm", why)
                self.flow.ok("llm", url)
            nxt = self.flow.current()
            if nxt:
                self.flow.run(nxt, "loading")
        finally:
            self.pre_spawn = False
        await self.send_all(self.note(f"Starting: voice process up, loading ({persona} / {sc['id']})"))
        await self.send_all(self.session_msg())

    async def fail_start(self, sid: str, why: str) -> None:
        """A Starting step failed: Error naming it, and nothing left half-started."""
        if self.flow.state != STARTING:
            return
        self.flow.fail(sid, why)
        await self.send_all(self.note(f"Start session failed at '{self.flow.error['label']}': {why}", "error"))
        await self.teardown(self.flow.ended or why, error=True)

    async def abort_start(self) -> None:
        why = self.flow.aborted or "stopped"
        await self.send_all(self.note(f"Start session stopped ({why}) at '{self.flow.current() or '-'}'", "warn"))
        await self.teardown(f"stopped while starting ({why})", error=False)

    async def teardown(self, why: str, error: bool) -> None:
        """Undo a start: stop the voice process if it was started, unmute, keep the session's log lines.
        The gate stays as it is (closed: START, or STOP after a stop)."""
        loop = asyncio.get_running_loop()
        if self.spawned is not None:
            await loop.run_in_executor(None, self.live_sh, "stop")
            self.spawned = None
        self.unhold()
        await loop.run_in_executor(None, self.save_session)
        self.flow.end(why, error=error)
        self.session, self.busy = None, None
        self.ended = {"why": self.flow.ended or why, "at": time.time(), "crash": error}
        self.health.scan_t = 0.0
        await self.send_all(gate_msg())
        await self.send_all(self.session_msg())

    async def go(self, ws) -> None:
        """Go (Ready only): START (the arms at the start pose, then the gate opens), then unmute: the
        voice greets and listens. Live."""
        loop = asyncio.get_running_loop()
        s = motion_gate.state()
        if self.flow.state != READY:
            return await self.refuse(ws, "go", "the session is starting: wait for Ready" if self.flow.state == STARTING
                                     else "no session waiting: Start session first")
        if not s or s[0] != "start":
            return await self.refuse(ws, "go", "the gate is open" if not s else "RESET first" if s[0] == "stop" else "PAUSED")
        if self.homing:
            return await self.refuse(ws, "go", f"RESET is {self.homing}")
        self.homing = "checking the pose"
        await self.send_all(self.session_msg())
        try:
            ok, why = await loop.run_in_executor(None, self.home, "check")
        finally:
            self.homing = None
        if not ok:
            await self.refuse(ws, "go", why)
            return await self.send_all(self.session_msg())
        if motion_gate.state() != s or self.flow.state != READY:  # STOP / END ... while checking
            return await self.refuse(ws, "go", "dropped: the gate or the session changed while checking")
        motion_gate.rearm()
        motion_gate.heartbeat()
        self.unhold()  # the voice hears it within 50 ms: unmuted, it greets
        self.flow.go()
        await self.send_all(self.note("GO: gate open, voice unmuted (it greets)"))
        await self.send_all(gate_msg())
        await self.send_all(self.session_msg())

    def tts_size(self) -> str:
        """The voice model size the TTS sidecar will use ($ROPLAY_DATA/tts_size; 1.7b by default)."""
        try:
            with open(os.path.join(self.data, "tts_size")) as f:
                s = f.read().strip()
        except OSError:
            s = ""
        return s if s in ("1.7b", "0.6b") else "1.7b"

    def session_env(self) -> Dict[str, str]:
        """What a session reads from its environment rather than its arguments: the nav lane on / off, its base speed,
        and its link to this console (navdesk.py: the status / inbox files, the taught places' root)."""
        on = self.settings.get("nav") == "on"
        return {NAV_SPEED_ENV: self.settings.get("nav_speed") or NAV_DEFAULT, "ROPLAY_NAV": "1" if on else "0",
                nav_link.LINK_ENV: "1", nav_link.PLACES_ENV: os.path.join(self.data, navdesk.PLACES_DIR)}

    def live_sh(self, *args: str):
        # 180 s: switching the voice model restarts the TTS sidecar (its start waits up to 120 s)
        try:
            r = subprocess.run(["bash", LIVE_SH, *args], cwd=ROOT, capture_output=True, text=True, errors="replace",
                               timeout=180, env={**os.environ, **self.session_env()})
        except (OSError, subprocess.SubprocessError) as e:  # an answer, not a raise: `busy` must clear
            return 1, f"live.sh {' '.join(args[:1])} failed: {e!r}"[-400:]
        return r.returncode, (r.stdout + r.stderr).strip()[-400:]

    def boot_gate(self) -> None:
        """The console comes up in START: an open gate closes until the operator presses START.
        A stop or pause left from before stays (a paused task may still be running)."""
        if motion_gate.state() is None and not motion_gate.activity():
            motion_gate.start("console up: RESET or START")

    def crash_reason(self, since: float) -> Optional[str]:
        """The voice loop's last error, from its stdout/stderr (live.sh: <log>.out), if it was
        written during this session: the line a Traceback ends with."""
        out = os.path.splitext(self.log_path)[0] + ".out"
        try:
            if os.path.getmtime(out) < since - 5:
                return None
            with open(out, "rb") as f:
                f.seek(max(0, os.path.getsize(out) - 16384))
                tail = f.read().decode(errors="replace")
        except OSError:
            return None
        if "Traceback (most recent call last)" not in tail:
            return None
        after = tail.rsplit("Traceback (most recent call last)", 1)[1].splitlines()
        for ln in after[1:]:  # the first line not indented (frames are) is the error
            if ln.strip() and not ln.startswith((" ", "\t")):
                return ln.strip()[:300]
        return None

    def save_session(self) -> Optional[str]:
        """This session's log lines -> $ROPLAY_DATA/sessions/<start>_<persona>.log"""
        if not self.session:
            return None
        since = self.session.get("since") or 0
        name = time.strftime("%Y%m%d_%H%M%S", time.localtime(since)) + f"_{self.session.get('persona') or 'voice'}.log"
        path = os.path.join(self.data, "sessions", name)
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                for p in self.lines:
                    if (p["at"] or since) >= since:
                        f.write(f"{p['ts']} {p['lvl']:5s} {p['src']:7s} {p['msg']}\n")
        except OSError as e:
            log.warning("session not saved: %r", e)
            return None
        return path
