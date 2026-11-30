"""Operator console server (run ON the robot's Thor). The laptop renders; the robot only serves data.

    cd ~/roplay_src && /data/roplay/venv/bin/python -m roplay.runtime.g2.console.server
    # laptop:  ssh -N -L 8790:127.0.0.1:8790 <thor>   then open http://127.0.0.1:8790

- Listens on 127.0.0.1 only: the laptop reaches it through the SSH tunnel, so nothing is open on
  the network. The WebSocket also refuses pages from any other origin (a website open in the
  laptop's browser could otherwise reach the tunnel and press UNLOCK).
- STOP / PAUSE / UNLOCK set the motion gate (motion_gate.py); every motion loop checks it. The page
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
    return {"t": "gate", "state": list(s) if s else None, "now": time.time()}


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
        alive = {k: bool(p) and os.path.exists(f"/proc/{p}") for k, p in self.pids.items()}
        if len(alive) < len(self.SERVICES) or not all(alive.values()) or time.time() - self.scan_t > 10:
            self.scan_t, self.pids = time.time(), {k: None for k in self.SERVICES}
            for pid in os.listdir("/proc"):
                if not pid.isdigit():
                    continue
                try:
                    cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ")
                except OSError:
                    continue
                for k, match in self.SERVICES.items():
                    if self.pids[k] is None and match(cmd):
                        self.pids[k] = pid
            alive = {k: p is not None for k, p in self.pids.items()}
        return alive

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
    def __init__(self, log_path: str, llm: str, history: int = 600):
        self.log_path, self.health = log_path, Health(llm)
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
            if m["state"] != last or time.time() - sent > 1.0:
                if m["state"] != last:
                    await self.send_all(self.note(f"gate {'open' if not m['state'] else ': '.join(m['state'])}",
                                                  "info" if not m["state"] else "warn"))
                last, sent = m["state"], time.time()
                await self.send_all(m)
            await asyncio.sleep(0.1)

    async def health_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            self.last_health = await loop.run_in_executor(None, self.health.poll)
            await self.send_all({"t": "health", **self.last_health})
            await asyncio.sleep(1.0)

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
                            self.keep(p)
                            await self.send_all({"t": "log", "line": p})
            except FileNotFoundError:
                pass
            await asyncio.sleep(0.1)

    def keep(self, p: Dict[str, Any]) -> None:
        self.lines.append(p)
        if p["ev"] and p["ev"]["k"] in ("persona", "vocab"):
            self.sticky[p["ev"]["k"]] = p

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
        await ws.send_str(json.dumps({**gate_msg(), "t": "hello", "personas": self.personas, "lines": self.history(),
                                      "log_path": self.log_path}))
        if self.last_health:
            await ws.send_str(json.dumps({"t": "health", **self.last_health}))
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
                await self.command(ws, m)
        finally:
            self.clients.discard(ws)
            await self.send_all(self.note(f"console disconnected ({len(self.clients)} open)", "warn"))
        return ws

    async def command(self, ws, m: Dict[str, Any]) -> None:
        cmd = m.get("cmd")
        if cmd == "hb":
            motion_gate.heartbeat()
            await ws.send_str(json.dumps({"t": "pong", "ts": m.get("ts")}))
            return
        s = motion_gate.state()
        if cmd == "stop":
            motion_gate.stop("console STOP")
        elif cmd == "pause":
            if s and s[0] == "stop":  # after STOP the only way forward is UNLOCK
                await ws.send_str(json.dumps(self.note("PAUSE ignored: stopped, hold UNLOCK", "warn")))
                return
            motion_gate.pause("console PAUSE")
        elif cmd == "rearm":
            motion_gate.rearm()
            motion_gate.heartbeat()  # this console keeps driving
        else:
            return
        await self.send_all(self.note(f"command {cmd.upper()}", "warn" if cmd != "rearm" else "info"))
        await self.send_all(gate_msg())


def make_app(log_path: str, llm: str) -> web.Application:
    c = Console(log_path, llm)
    app = web.Application()
    app.router.add_get("/", c.index)
    app.router.add_get("/ws", c.ws)

    async def start(app):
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
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [console] %(message)s")
    log.info("serving http://127.0.0.1:%d (tunnel: ssh -N -L %d:127.0.0.1:%d <thor>), log %s, gate %s",
             a.port, a.port, a.port, a.log, motion_gate.DIR)
    web.run_app(make_app(a.log, a.llm), host="127.0.0.1", port=a.port, print=None, access_log=None,
                shutdown_timeout=2.0)


if __name__ == "__main__":
    main()
