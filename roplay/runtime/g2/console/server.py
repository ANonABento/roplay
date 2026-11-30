"""Operator console server (run ON the robot's Thor). The laptop renders; the robot only serves data.

    scripts/console.sh                      # laptop: restart it on the Thor, tunnel, open the page
    bash roplay/runtime/g2/console/console.sh start|stop|restart|status   # on the Thor itself
    # by hand: ssh -N -L 8790:127.0.0.1:8790 <thor>, then open http://127.0.0.1:8790

- Listens on 127.0.0.1 only: the laptop reaches it through the SSH tunnel, so nothing is open on
  the network. The WebSocket also refuses pages from any other origin (a website open in the
  laptop's browser could otherwise reach the tunnel and press UNLOCK).
- START / PAUSE / RESUME / RESET set the motion gate (motion_gate.py); every motion loop checks it. The
  console comes up in START (gate closed); START opens it only with the arms at the start pose
  (home.py check). RESET (paused, stopped or in START; never while running) cancels the task, drives
  the arms to the start pose (home.py go) and lands in START: nothing starts by itself. The page
  sends a heartbeat every 100 ms; if it goes quiet for 0.5 s (laptop asleep, Wi-Fi or tunnel gone,
  tab closed) the gate latches to STOP until UNLOCK.
- Conversation and logs come from tailing the voice loop's log (voicelog.py); the voice loop
  publishes nothing and pays nothing for the console.
- Status: LLM /health, which services run (/proc), Thor GPU (nvidia-smi) and CPU 11-13 (/proc/stat).
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import logging
import os
import subprocess
import time
import urllib.request
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

from aiohttp import WSMsgType, web

from roplay.runtime.g2 import motion_gate
from roplay.runtime.g2.console import voicelog

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
CPUS = (11, 12, 13)  # where our processes and gdk_service run (isolcpus elsewhere)
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
log = logging.getLogger("roplay.console")


def origin_ok(origin: Optional[str], host: Optional[str]) -> bool:
    """Same-origin and local: the page the tunnel serves, nothing else. A missing Origin is a
    non-browser client (curl, a script) on the laptop, which could use the tunnel anyway."""
    if origin is None:
        return True
    o = urlsplit(origin)
    return bool(host) and o.netloc == host and (o.hostname or "") in LOCAL_HOSTS


def gate_msg() -> Dict[str, Any]:
    s = motion_gate.state()
    return {"t": "gate", "state": list(s) if s else None, "since": motion_gate.closed_at() if s else None,
            "active": motion_gate.activity(), "now": time.time()}


LIVE_SH = os.environ.get("ROPLAY_LIVE_SH") or os.path.join(HERE, "..", "voice", "live.sh")  # env: tests
G2 = os.path.dirname(HERE)
# home.py runs with the vendor GDK, which the console's venv doesn't load: a shell with env.sh
HOME_CMD = os.environ.get("ROPLAY_HOME_CMD") or \
    f"source ~/app/env.sh ~/app >/dev/null 2>&1; exec python3 {os.path.join(G2, 'home.py')}"
VOICE_ARGS = "--brain llm --tts qwen3fast --front board"  # what a session runs besides persona / role
ID = __import__("re").compile(r"^[a-z0-9_]{1,40}$")


def roles() -> List[Dict[str, str]]:
    """configs/roles/*.yaml -> [{id, name}] for the Setup screen."""
    import yaml

    out = []
    d = os.path.join(ROOT, "configs", "roles")
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if f.endswith(".yaml"):
            try:
                name = (yaml.safe_load(open(os.path.join(d, f))) or {}).get("display_name", f[:-5])
            except Exception:  # noqa: BLE001
                name = f[:-5]
            out.append({"id": f[:-5], "name": name})
    return out


# ---------------------------------------------------------------- personas (Setup screen)
def personas() -> List[Dict[str, Any]]:
    """What the Setup screen lists: voices.yaml personas + their behaviour profile + word lists."""
    import yaml

    out = []
    try:
        voices = yaml.safe_load(open(os.path.join(ROOT, "configs", "voices.yaml"))) or {}
    except OSError:
        voices = {}
    role = None
    try:
        from roplay.role import load_role

        role = load_role("fast_food_counter")
    except Exception:  # noqa: BLE001 -- the list still shows without word counts
        pass
    for pid, v in voices.items():
        p = {"id": pid, "name": pid.capitalize(), "voice": (v or {}).get("qwen3", {}), "prompt": "", "words": []}
        try:
            d = yaml.safe_load(open(os.path.join(ROOT, "configs", "personas", f"{pid}.yaml"))) or {}
            p["name"] = d.get("display_name", p["name"])
            p["prompt"] = (d.get("orchestrator") or {}).get("system_prompt_addon", "")
        except OSError:
            pass
        try:
            from roplay.voice.vocab import Vocab

            p["words"] = Vocab.for_session(role, pid, ()).words()
        except Exception:  # noqa: BLE001
            pass
        out.append(p)
    return out


# ---------------------------------------------------------------- health
class Health:
    def __init__(self, llm: str):
        self.llm, self.cpu_prev, self.gpu, self.gpu_t, self.model, self.model_t = llm, None, None, 0.0, None, 0.0
        self.pids: Dict[str, Optional[str]] = {}
        self.scan_t = 0.0

    def _get(self, path: str, timeout: float = 0.5):
        t = time.perf_counter()
        with urllib.request.urlopen(self.llm + path, timeout=timeout) as r:
            body = r.read()
        return body, (time.perf_counter() - t) * 1e3

    SERVICES = {"voice": lambda c: b"g2.voice.run loop" in c,
                "tts": lambda c: b"tts_sidecar" in c and b"python" in c,
                "llm": lambda c: b"llama-server" in c and b"18080" in c}

    def procs(self) -> Dict[str, bool]:
        """Which services run. The pids found last time are checked each second (one stat each);
        the full /proc scan runs only every 10 s or when a known service went away."""
        alive = {k: bool(p) and self._alive(p) for k, p in self.pids.items()}
        if len(alive) < len(self.SERVICES) or not all(alive.values()) or time.time() - self.scan_t > 10:
            self.scan_t, self.pids = time.time(), {k: None for k in self.SERVICES}
            for pid, cmd in self._cmdlines():
                for k, match in self.SERVICES.items():
                    if self.pids[k] is None and match(cmd):
                        self.pids[k] = pid
            alive = {k: p is not None for k, p in self.pids.items()}
        return alive

    @staticmethod
    def _cmdlines():
        if os.path.isdir("/proc/self"):
            for pid in os.listdir("/proc"):
                if pid.isdigit():
                    try:
                        yield pid, open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ")
                    except OSError:
                        pass
            return
        try:  # no /proc (a Mac, for trying the page): ps
            out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, timeout=2).stdout
        except Exception:  # noqa: BLE001
            return
        for ln in out.splitlines():
            pid, _, cmd = ln.strip().partition(b" ")
            yield pid.decode(), cmd

    def voice_args(self) -> Dict[str, Any]:
        """persona / role from the running voice loop's command line (run.py's defaults otherwise)."""
        out: Dict[str, Any] = {"persona": "default", "role": "fast_food_counter"}
        for pid, cmd in self._cmdlines():
            if self.SERVICES["voice"](cmd):
                a = cmd.decode(errors="replace").split()
                for k in ("persona", "role"):
                    if f"--{k}" in a and a.index(f"--{k}") + 1 < len(a):
                        out[k] = a[a.index(f"--{k}") + 1]
                break
        return out

    @staticmethod
    def _alive(pid: str) -> bool:
        try:
            os.kill(int(pid), 0)
            return True
        except (OSError, ValueError):
            return False

    def cpu(self) -> Optional[float]:
        try:
            rows = {ln.split()[0]: [int(x) for x in ln.split()[1:]] for ln in open("/proc/stat") if ln.startswith("cpu")}
        except OSError:
            return None
        now = {c: rows.get(f"cpu{c}") for c in CPUS}
        prev, self.cpu_prev = self.cpu_prev, now
        if not prev or not all(now.values()) or not all(prev.values()):
            return None
        busy = tot = 0
        for c in CPUS:
            d = [a - b for a, b in zip(now[c], prev[c])]
            tot += sum(d)
            busy += sum(d) - d[3] - (d[4] if len(d) > 4 else 0)
        return 100.0 * busy / tot if tot else None

    def gpu_load(self):
        if time.time() - self.gpu_t > 5.0:  # a process spawn (~40 ms on the Thor): every 5 s
            self.gpu_t = time.time()
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2)
                u, t = [x.strip() for x in out.stdout.splitlines()[0].split(",")[:2]]
                self.gpu = {"pct": float(u), "temp": float(t)}
            except Exception:  # noqa: BLE001 -- not a Jetson / no driver: leave it out
                self.gpu = None
        return self.gpu

    def poll(self) -> Dict[str, Any]:
        h: Dict[str, Any] = {"procs": self.procs(), "cpu": self.cpu(), "gpu": self.gpu_load()}
        try:
            _, ms = self._get("/health")
            h["llm"] = {"ok": True, "ms": round(ms)}
        except Exception as e:  # noqa: BLE001
            h["llm"] = {"ok": False, "err": type(e).__name__}
        if h["llm"]["ok"] and (self.model is None or time.time() - self.model_t > 60):
            self.model_t = time.time()
            try:
                body, _ = self._get("/v1/models", 1.0)
                self.model = os.path.basename(json.loads(body)["data"][0]["id"])
            except Exception:  # noqa: BLE001
                pass
        h["llm"]["model"] = self.model
        return h


# ---------------------------------------------------------------- the app
class Console:
    """Also the session: a session is the voice loop running with one persona and role. Go live
    starts it (live.sh), END SESSION stops motion (latched), stops the voice loop and saves the
    session's log lines to $ROPLAY_DATA/sessions/. A voice loop started some other way is adopted."""

    def __init__(self, log_path: str, llm: str, history: int = 600, voice_args: str = VOICE_ARGS,
                 data: str = os.environ.get("ROPLAY_DATA", "/data/roplay"),
                 start_pose: str = os.environ.get("ROPLAY_START_POSE", "default"), home_cmd: str = HOME_CMD):
        self.log_path, self.health = log_path, Health(llm)
        self.start_pose, self.home_cmd = start_pose, home_cmd
        self.homing: Optional[str] = None  # "checking" / "homing" while home.py runs
        self.voice_args, self.data = voice_args.split(), data
        self.session: Optional[Dict[str, Any]] = None
        self.ended: Optional[Dict[str, Any]] = None  # how the last session ended, when it wasn't END SESSION
        self.busy: Optional[str] = None  # "starting" / "ending" while live.sh runs
        self.roles = roles()
        self.tasks: set = set()
        self.clients: set = set()
        self.lines: collections.deque = collections.deque(maxlen=history)
        self.last_health: Dict[str, Any] = {}
        self.sticky: Dict[str, Dict[str, Any]] = {}  # last persona / vocab line, kept past the history window
        self.personas = personas()

    async def send_all(self, msg: Dict[str, Any]) -> None:
        if not self.clients:
            return
        s = json.dumps(msg)
        for ws in list(self.clients):
            try:
                await ws.send_str(s)
            except Exception:  # noqa: BLE001 -- a client that went away
                self.clients.discard(ws)

    def note(self, text: str, lvl: str = "info") -> Dict[str, Any]:
        """A console-side line for the log table (commands, link events)."""
        log.info(text)
        t = time.time()
        return {"t": "log", "line": {"at": t, "ts": time.strftime("%H:%M:%S", time.localtime(t)) + f".{int(t % 1 * 1e3):03d}",
                                     "src": "console", "lvl": lvl, "msg": text, "ev": None}}

    async def gate_loop(self) -> None:
        last, sent = None, 0.0
        while True:  # polling also latches a lost heartbeat when no motion loop is running
            m = await asyncio.get_running_loop().run_in_executor(None, gate_msg)
            key = (m["state"], m["active"])
            if key != last or time.time() - sent > 1.0:
                if last is None or m["state"] != last[0]:
                    await self.send_all(self.note(f"gate {'open' if not m['state'] else ': '.join(m['state'])}",
                                                  "info" if not m["state"] else "warn"))
                if last is not None and m["active"] != last[1]:
                    await self.send_all(self.note(f"motion {m['active'] + ' running' if m['active'] else 'idle'}"))
                last, sent = key, time.time()
                await self.send_all(m)
            await asyncio.sleep(0.1)

    async def health_loop(self) -> None:
        while True:
            await self.health_tick()
            await asyncio.sleep(1.0)

    async def health_tick(self) -> None:
        """Once a second: services, LLM, GPU/CPU; adopts a voice loop started by hand and ends the
        session when the loop is gone (with its crash line, when it crashed)."""
        loop = asyncio.get_running_loop()
        self.last_health = await loop.run_in_executor(None, self.health.poll)
        await self.send_all({"t": "health", **self.last_health})
        voice = self.last_health["procs"]["voice"]
        if not self.busy:
            if voice and self.session is None:  # started some other way (live.sh by hand): adopt it
                p = (self.sticky.get("persona") or {})
                ev = dict(p.get("ev") or {})
                if not ev.get("persona"):  # its start line rotated out of the log: ask the process
                    ev.update(await loop.run_in_executor(None, self.health.voice_args))
                self.session = {"persona": ev.get("persona"), "role": ev.get("role"),
                                "since": p.get("at") or time.time(), "ready": True}
                await self.send_all(self.note(f"session live (adopted): {ev.get('persona')} / {ev.get('role')}"))
            elif not voice and self.session is not None:
                why = await loop.run_in_executor(None, self.crash_reason, self.session.get("since") or 0)
                starting = not self.session.get("ready")
                msg = (f"voice loop {'crashed while starting' if starting else 'crashed'}: {why}" if why
                       else "voice loop gone: session over")
                await self.send_all(self.note(msg, "error" if why else "warn"))
                await loop.run_in_executor(None, self.save_session)
                self.session, self.ended = None, {"why": msg, "at": time.time()}
        await self.send_all(self.session_msg())

    def session_msg(self) -> Dict[str, Any]:
        return {"t": "session", "live": self.session is not None, "busy": self.busy, "homing": self.homing,
                "ended": None if self.session else self.ended,
                "start_pose": self.start_pose, **(self.session or {})}

    def tts_size(self) -> str:
        """The voice model size the TTS sidecar will use ($ROPLAY_DATA/tts_size; 1.7b by default)."""
        try:
            with open(os.path.join(self.data, "tts_size")) as f:
                s = f.read().strip()
        except OSError:
            s = ""
        return s if s in ("1.7b", "0.6b") else "1.7b"

    def live_sh(self, *args: str):
        # 180 s: switching the voice model restarts the TTS sidecar (its start waits up to 120 s)
        r = subprocess.run(["bash", LIVE_SH, *args], cwd=ROOT, capture_output=True, text=True, timeout=180)
        return r.returncode, (r.stdout + r.stderr).strip()[-400:]

    def home(self, what: str, timeout: float = 300.0):  # a PAUSE mid-way counts against it
        """home.py check|go <pose> -> (ok, why). Its last line is RESULT {json}."""
        try:
            r = subprocess.run(["bash", "-c", f'{self.home_cmd} "$@"', "home", what, self.start_pose],
                               capture_output=True, text=True, timeout=timeout, check=False)
        except subprocess.TimeoutExpired:
            return False, f"home.py {what} took over {timeout:.0f} s"
        for ln in reversed(r.stdout.splitlines()):
            if ln.startswith("RESULT "):
                try:
                    res = json.loads(ln[7:])
                    return bool(res.get("ok")) and r.returncode == 0, str(res.get("why", ""))
                except ValueError:
                    break
        return False, f"home.py {what} failed (rc {r.returncode}): {(r.stdout + r.stderr).strip()[-200:]}"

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
        """A new log line: keep it, send it, and turn a starting session LIVE on the loop's ready line."""
        self.keep(p)
        await self.send_all({"t": "log", "line": p})
        if p["ev"] and p["ev"]["k"] == "ready" and self.session is not None and not self.session.get("ready"):
            self.session["ready"] = True
            await self.send_all(self.note("voice loop listening"))
            await self.send_all(self.session_msg())

    def keep(self, p: Dict[str, Any]) -> None:
        self.lines.append(p)
        if p["ev"] and p["ev"]["k"] in ("persona", "vocab"):
            self.sticky[p["ev"]["k"]] = p
            if p["ev"]["k"] == "persona" and self.session is not None and not self.session.get("persona"):
                self.session.update(persona=p["ev"]["persona"], role=p["ev"]["role"], since=p["at"] or self.session["since"])

    def history(self) -> List[Dict[str, Any]]:
        kept = [p for p in self.sticky.values() if p not in self.lines]
        return sorted(kept, key=lambda p: p["at"] or 0) + list(self.lines)

    async def index(self, request: web.Request) -> web.StreamResponse:
        return web.FileResponse(os.path.join(HERE, "index.html"), headers={"Cache-Control": "no-store"})

    async def ws(self, request: web.Request) -> web.StreamResponse:
        if not origin_ok(request.headers.get("Origin"), request.headers.get("Host")):
            return web.Response(status=403, text="console: other origins may not connect")
        ws = web.WebSocketResponse(heartbeat=None, max_msg_size=1 << 16)
        await ws.prepare(request)
        await ws.send_str(json.dumps({**gate_msg(), "t": "hello", "personas": self.personas, "roles": self.roles, "tts": self.tts_size(), "lines": self.history(),
                                      "log_path": self.log_path}))
        if self.last_health:
            await ws.send_str(json.dumps({"t": "health", **self.last_health}))
        await ws.send_str(json.dumps(self.session_msg()))
        self.clients.add(ws)
        await self.send_all(self.note(f"console connected ({len(self.clients)} open)"))
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                try:
                    m = json.loads(msg.data)
                except ValueError:
                    continue
                if m.get("cmd") in ("reset", "start", "end", "golive"):  # take seconds: keep reading heartbeats meanwhile
                    t = asyncio.create_task(self.command(ws, m))
                    self.tasks.add(t)
                    t.add_done_callback(self.tasks.discard)
                else:
                    await self.command(ws, m)
        finally:
            self.clients.discard(ws)
            await self.send_all(self.note(f"console disconnected ({len(self.clients)} open)", "warn"))
        return ws

    async def refuse(self, ws, cmd: str, why: str) -> None:
        await ws.send_str(json.dumps(self.note(f"{cmd.upper()} refused: {why}", "warn")))
        await ws.send_str(json.dumps(gate_msg()))
        await ws.send_str(json.dumps(self.session_msg()))

    async def command(self, ws, m: Dict[str, Any]) -> None:
        """start (only from START, arms at the start pose) / pause (tap) / resume (only while paused) /
        reset (paused, stopped or START: cancel the task, drive to the start pose, back to START; never
        while running: PAUSE first) / end (END SESSION) / golive {persona, role}. stop is kept for scripts."""
        cmd = m.get("cmd")
        if cmd == "hb":
            motion_gate.heartbeat()
            await ws.send_str(json.dumps({"t": "pong", "ts": m.get("ts")}))
            return
        if cmd not in ("stop", "start", "pause", "resume", "reset", "end", "golive"):
            return
        s = motion_gate.state()
        kind = s[0] if s else None
        loop = asyncio.get_running_loop()
        if cmd in ("start", "reset") and self.homing:
            return await self.refuse(ws, cmd, f"RESET is {self.homing}")
        if cmd == "stop":
            motion_gate.stop("console STOP")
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
                await self.send_all(self.note(f"START refused: {why}", "warn"))
                return await self.send_all(self.session_msg())
            if motion_gate.state() != s:  # pressed STOP / RESET... while checking
                return await self.send_all(self.note("START dropped: the gate changed while checking", "warn"))
            motion_gate.rearm()
            motion_gate.heartbeat()
        elif cmd == "reset":
            if not kind:
                return await self.refuse(ws, cmd, "running: PAUSE first")
            if kind == "pause":  # cancel the paused task: it must see STOP and end before anything moves
                motion_gate.stop("task cancelled (RESET while paused)")
                await self.send_all(gate_msg())
            t = time.time()
            while motion_gate.activity() and time.time() - t < 3.0:
                await asyncio.sleep(0.05)
            if (who := motion_gate.activity()):
                await self.send_all(self.note(f"RESET: {who} still running after 3 s, left STOPPED", "error"))
                return await self.send_all(gate_msg())
            # home.py moves under the gate like any task: PAUSE holds it, STOP ends it
            self.homing = "driving to the start pose"
            motion_gate.rearm()
            motion_gate.heartbeat()
            await self.send_all(self.note(f"RESET: driving the arms to start pose '{self.start_pose}'"))
            await self.send_all(gate_msg())
            await self.send_all(self.session_msg())
            try:
                ok, why = await loop.run_in_executor(None, self.home, "go")
            finally:
                self.homing = None
            g = motion_gate.state()
            if ok and g is None:
                motion_gate.start(f"at start pose '{self.start_pose}'")
            elif not ok and (g is None or g[0] == "pause"):  # it failed with nothing else closing the gate
                motion_gate.stop(f"RESET failed: {why}")
            await self.send_all(self.note(f"RESET: {why}", "info" if ok else "error"))
        elif cmd == "end":
            if self.busy:
                return await self.refuse(ws, cmd, f"session {self.busy}")
            motion_gate.stop("session ended")  # first, and latched: nothing moves until RESET
            await self.send_all(gate_msg())
            self.busy = "ending"
            await self.send_all(self.session_msg())
            rc, out = await loop.run_in_executor(None, self.live_sh, "stop")
            path = await loop.run_in_executor(None, self.save_session)
            self.session, self.busy, self.ended = None, None, None
            self.health.scan_t = 0.0
            await self.send_all(self.note(f"session ended; saved {path or 'nothing'}"))
        elif cmd == "golive":
            persona, role = str(m.get("persona", "")), str(m.get("role", ""))
            tts = str(m.get("tts") or self.tts_size())
            if tts not in ("1.7b", "0.6b"):
                return await self.refuse(ws, cmd, f"unknown voice model {tts!r}")
            # a fresh look, not the last health poll: right after END that still lists the old loop
            if self.busy or self.session or (await loop.run_in_executor(None, self.health.procs)).get("voice"):
                return await self.refuse(ws, cmd, "a session is already live: END SESSION first")
            if persona not in {p["id"] for p in self.personas} or role not in {r["id"] for r in self.roles} \
                    or not ID.match(persona) or not ID.match(role):
                return await self.refuse(ws, cmd, f"unknown persona/role {persona!r}/{role!r}")
            self.busy, t_go, self.ended = "starting", time.time(), None
            await self.send_all(self.session_msg())
            try:  # read by the TTS sidecar (restarts if its size differs, ~15 s) and the voice loop
                with open(os.path.join(self.data, "tts_size"), "w") as f:
                    f.write(tts + "\n")
            except OSError as e:
                log.warning("voice model choice not saved: %r", e)
            rc, out = await loop.run_in_executor(None, self.live_sh, "start", "loop", "--persona", persona, "--role", role,
                                                 *self.voice_args, "--save-dir", os.path.join(self.data, "turns"))
            self.busy = None
            if rc != 0:
                await self.send_all(self.note(f"Go live failed: {out}", "error"))
            else:
                ready = any(p["ev"] and p["ev"]["k"] == "ready" and (p["at"] or 0) >= t_go - 1 for p in self.lines)
                self.session = {"persona": persona, "role": role, "since": time.time(), "ready": ready, "tts": tts}
                self.health.scan_t = 0.0
                await self.send_all(self.note(f"session live: {persona} / {role}"))
            return await self.send_all(self.session_msg())
        await self.send_all(self.note(f"command {cmd.upper()}", "warn" if cmd in ("stop", "pause", "end") else "info"))
        await self.send_all(gate_msg())
        await self.send_all(self.session_msg())

def make_app(log_path: str, llm: str, voice_args: str = VOICE_ARGS,
             start_pose: str = os.environ.get("ROPLAY_START_POSE", "default")) -> web.Application:
    c = Console(log_path, llm, voice_args=voice_args, start_pose=start_pose)
    app = web.Application()
    app.router.add_get("/", c.index)
    app.router.add_get("/ws", c.ws)

    async def start(app):
        c.boot_gate()
        app["tasks"] = [asyncio.create_task(x()) for x in (c.gate_loop, c.health_loop, c.tail_loop)]

    async def stop(app):
        for t in app["tasks"]:
            t.cancel()

    async def close_clients(app):  # don't hold a restart for open pages (they reconnect)
        for ws in list(c.clients):
            await ws.close()

    app.on_startup.append(start)
    app.on_shutdown.append(close_clients)
    app.on_cleanup.append(stop)
    app["console"] = c
    return app


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=int(os.environ.get("ROPLAY_CONSOLE_PORT", "8790")))
    ap.add_argument("--log", default=os.environ.get("ROPLAY_LOG_FILE", "/data/roplay/live.log"),
                    help="the voice loop's log file (its ROPLAY_LOG_FILE)")
    ap.add_argument("--llm", default="http://127.0.0.1:18080")
    ap.add_argument("--voice-args", default=VOICE_ARGS, help="what Go live runs besides --persona/--role")
    ap.add_argument("--start-pose", default=os.environ.get("ROPLAY_START_POSE", "default"),
                    help="the home.py pose START needs and RESET drives to")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [console] %(message)s")
    log.info("serving http://127.0.0.1:%d (tunnel: ssh -N -L %d:127.0.0.1:%d <thor>), log %s, gate %s",
             a.port, a.port, a.port, a.log, motion_gate.DIR)
    web.run_app(make_app(a.log, a.llm, a.voice_args, a.start_pose), host="127.0.0.1", port=a.port, print=None, access_log=None,
                shutdown_timeout=2.0)


if __name__ == "__main__":
    main()
