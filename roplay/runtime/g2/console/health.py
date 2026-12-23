"""Status for the console's health line: LLM /health, which services run (/proc), disk, CPU 11-13, GPU (split out of server.py)."""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
from typing import Any, Dict, Optional

from roplay.runtime.g2.console import setup_tools as st
from roplay.runtime.g2.console.common import CPUS
from roplay.runtime.g2.swallowed import swallowed


class Health:
    def __init__(self, llm: str, others: Optional[Dict[str, str]] = None, data: Optional[str] = None):
        self.llm, self.cpu_prev, self.gpu, self.gpu_t, self.model, self.model_t = llm, None, None, 0.0, None, 0.0
        self.pids: Dict[str, Optional[str]] = {}
        self.scan_t = 0.0
        self.urls: Dict[str, Optional[str]] = dict(others or {"local": llm})  # brain -> URL (None: no LLM)
        self.selected = next((b for b, u in self.urls.items() if u == llm), None)
        self.others: Dict[str, Dict[str, Any]] = {}  # brain -> last look, every 10 s
        self.data = data
        self.running: Dict[str, Optional[str]] = {}  # llm / edge -> the model it was started with

    def select(self, brain: str) -> None:
        """The brain whose LLM is checked every second (its health is `llm`)."""
        self.selected = brain
        url = self.urls.get(brain)
        if url != self.llm:
            self.llm, self.model, self.model_t = url, None, 0.0

    def _get(self, path: str, timeout: float = 0.5, base: Optional[str] = None):
        t = time.perf_counter()
        with urllib.request.urlopen((base or self.llm) + path, timeout=timeout) as r:
            body = r.read()
        return body, (time.perf_counter() - t) * 1e3

    def look(self, url: str) -> Dict[str, Any]:
        """One LLM server: up, ms and its model (from /v1/models, which every server here has)."""
        try:
            body, ms = self._get("/v1/models", 0.5, url)
            return {"ok": True, "ms": round(ms), "model": os.path.basename(json.loads(body)["data"][0]["id"])}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "err": type(e).__name__}

    def disk(self) -> Optional[Dict[str, float]]:
        if not self.data:
            return None
        try:
            st = os.statvfs(self.data)
        except OSError:
            return None
        return {"free_gb": round(st.f_bavail * st.f_frsize / 1e9, 1), "pct": round(100 * (1 - st.f_bavail / max(st.f_blocks, 1)))}

    SERVICES = {"voice": lambda c: b"g2.voice.run loop" in c,
                "tts": lambda c: b"tts_sidecar" in c and b"python" in c,
                "llm": lambda c: b"llama-server" in c and b"18080" in c,
                "edge": lambda c: b"trtedge" in c and b" serve " in c}

    def procs(self) -> Dict[str, bool]:
        """Which services run. The pids found last time are checked each second (one stat each);
        the full /proc scan runs only every 10 s or when a known service went away. A service not running is looked
        for among the processes started since the last check only (12-11: any service off -- edge or llm, the usual
        case -- made every call a full scan, ~500 cmdlines a second on the Thor's 3 cores)."""
        alive = {k: bool(p) and self._alive(p) for k, p in self.pids.items()}
        died = any(p and not alive.get(k) for k, p in self.pids.items())
        full = len(alive) < len(self.SERVICES) or died or time.time() - self.scan_t > 10
        now_pids = None if full or all(alive.values()) else self._pids()
        if full or (now_pids is None and not all(alive.values())):  # the full scan (or no /proc: a Mac, trying the page)
            self.scan_t, self.pids = time.time(), {k: None for k in self.SERVICES}
            seen = set()
            for pid, cmd in self._cmdlines():
                seen.add(pid)
                self._match(pid, cmd)
            self._seen = seen
            return {k: p is not None for k, p in self.pids.items()}
        if now_pids is not None:  # a service off: only what started since the last check
            new, self._seen = now_pids - getattr(self, "_seen", set()), now_pids
            for pid in sorted(new, key=int):
                cmd = self._cmdline(pid)
                if cmd is not None:
                    self._match(pid, cmd)
            alive = {k: bool(p) and (alive.get(k) or p in new) for k, p in self.pids.items()}
        return alive

    def _match(self, pid: str, cmd: bytes) -> None:
        for k, match in self.SERVICES.items():
            if self.pids.get(k) is None and match(cmd):
                self.pids[k] = pid
                if k in ("llm", "edge"):
                    self.running[k] = st.model_of(cmd, "local" if k == "llm" else "edge")

    @staticmethod
    def _cmdline(pid: str) -> Optional[bytes]:
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                return f.read().replace(b"\0", b" ")
        except OSError:
            return None

    @staticmethod
    def _pids():
        """The pids in /proc now (a set of str), or None: no /proc."""
        if not os.path.isdir("/proc/self"):
            return None
        try:
            return {p for p in os.listdir("/proc") if p.isdigit()}
        except OSError:
            return None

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
        """persona / scenario (/ an old role) from the running voice loop's command line (run.py's defaults otherwise)."""
        out: Dict[str, Any] = {"persona": "default", "scenario": None, "role": None}
        for pid, cmd in self._cmdlines():
            if self.SERVICES["voice"](cmd):
                a = cmd.decode(errors="replace").split()
                for k in ("persona", "role", "scenario"):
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
        if time.time() - self.gpu_t > 10.0:  # a process spawn (~40 ms on the Thor): every 10 s, pages open only
            self.gpu_t = time.time()
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2)
                u, t = [x.strip() for x in out.stdout.splitlines()[0].split(",")[:2]]
                self.gpu = {"pct": float(u), "temp": float(t)}
            except Exception:  # noqa: BLE001 -- not a Jetson / no driver: leave it out
                self.gpu = None
        return self.gpu

    def poll(self, watched: bool = True) -> Dict[str, Any]:
        """Services always (sessions need them); LLM, GPU and CPU only while a page is open to see them."""
        h: Dict[str, Any] = {"procs": self.procs()}
        if not watched:
            self.cpu_prev = None
            return h
        h.update(cpu=self.cpu(), gpu=self.gpu_load(), disk=self.disk())
        if self.llm is None:  # echo: no LLM to look at
            h["llm"] = {"ok": True, "none": True}
        else:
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
                except Exception as swx:  # noqa: BLE001
                    swallowed("health: read the LLM model name", swx, logger="roplay.console")
            h["llm"]["model"] = self.model
        for b, url in self.urls.items():  # the brains not in use: a look every 10 s
            if b == self.selected:
                continue
            o = self.others.get(b)
            if url and (o is None or time.time() - o["at"] > 10):
                self.others[b] = {**self.look(url), "at": time.time()}
        h["llms"] = {b: ({"ok": True, "none": True} if not u else h["llm"] if b == self.selected else self.others.get(b))
                     for b, u in self.urls.items()}
        p = h["procs"]
        h["running"] = {"local": self.running.get("llm") if p.get("llm") else None,
                        "edge": self.running.get("edge") if p.get("edge") else None}
        return h
