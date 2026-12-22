"""Operator console server (run ON the robot's Thor). The laptop renders; the robot only serves data.

    scripts/console.sh                      # laptop: restart it on the Thor, tunnel, open the page
    bash roplay/runtime/g2/console/console.sh start|stop|restart|status   # on the Thor itself
    # by hand: ssh -N -L 8790:127.0.0.1:8790 <thor>, then open http://127.0.0.1:8790

- Listens on 127.0.0.1 only: the laptop reaches it through the SSH tunnel, so nothing is open on
  the network. The WebSocket also refuses pages from any other origin (a website open in the
  laptop's browser could otherwise reach the tunnel and press UNLOCK).
- One session state (flow.py): Off -> [Start session] -> Starting (each step ticked: the brain's LLM,
  RESET to the start pose, the voice process and what it loads -- arm / GDK, eyes, speech models) ->
  Ready (voice muted, gate at START) -> [Go] (START + unmute + greeting) -> Live -> Ended; a failing
  step is Error, naming it, with whatever had started torn down. Only STOP while Starting.
- START / PAUSE / RESUME / RESET set the motion gate (motion_gate.py); every motion loop checks it. The
  console comes up in START (gate closed); START opens it only with the arms at the start pose
  (home.py check). RESET (paused, stopped or in START; never while running) cancels the task, drives
  the arms to the start pose (home.py go) and lands in START: nothing starts by itself. The page
  sends a heartbeat every 100 ms; if it goes quiet for 0.5 s (laptop asleep, Wi-Fi or tunnel gone,
  tab closed) the gate latches to STOP until UNLOCK.
- Conversation and logs come from tailing the voice loop's log (voicelog.py); the voice loop
  publishes nothing and pays nothing for the console.
- Status: LLM /health, which services run (/proc), Thor GPU (nvidia-smi) and CPU 11-13 (/proc/stat).
- Robot data (joints, health, battery, cameras) comes from feed.py, a GDK process started only while
  a page is open (feedlink.py). Bulk data rides its own socket (/feed), never the safety one (/ws).
  The robot sends bytes as the GDK holds them; the laptop decodes, colours and renders.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import logging
import math
import os
import resource
import subprocess
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

from aiohttp import WSMsgType, web

from roplay.models import default as _model, spec as _model_spec  # configs/models.yaml
from roplay.runtime.g2 import g2math, motion_gate
from roplay.runtime.g2.console import events, faultdesk, hbwatch
from roplay.runtime.g2.console import ramp as rampmod
from roplay.runtime.g2.console.outbox import Outbox
from roplay.runtime.g2.console import setup_tools as st
from roplay.runtime.g2.console import run_history, skillview, taskdesk, voicelog
from roplay.runtime.g2.console.flow import ERROR, READY, STARTING, VOICE_STEPS, Flow
from roplay.runtime.g2.console.feedlink import FEED_CMD, Client, FeedLink
from roplay.runtime.g2.voice import warm
from roplay.runtime.navigation.base_limits import CEILING as NAV_DEFAULT, SPEEDS as NAV_SPEEDS, Limits as NavLimits
from roplay.runtime.navigation import nav_link
from roplay.runtime.g2.console import factorydesk, navdesk

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static")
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


# The Mac's heartbeat helper (scripts/console_beater.py, user 12-15): browsers throttle a hidden tab's timers (Firefox,
# Safari, macOS Low Power Mode: 3.2 s gaps stopped two grip-trial runs), so a plain process on the laptop beats the
# dead-man on its own socket (/hb). The gate's 0.5 s rule is unchanged: the link to the laptop still stops the robot
# within 0.5 s. Its beats count only while a console page was heard within PAGE_QUIET_S: a page that froze, closed or
# crashed stops the robot within PAGE_QUIET_S (+0.5 s), not 0.5 s (user 12-15: "3 sec for now").
PAGE_QUIET_S = 3.0


_BUNDLE: Dict[str, Any] = {"mtime": None, "id": None}


def bundle_id(static: Optional[str] = None) -> Optional[str]:
    """The app bundle the console serves now: next.html's `next-app-<hash>.js` (r3 item 4: a page loaded before a deploy
    compares it with its own and says so). Cached on next.html's mtime: one stat per page hello. $ROPLAY_FAKE_BUNDLE
    (UI checks only): claim that bundle, as a console after a deploy would."""
    if os.environ.get("ROPLAY_FAKE_BUNDLE"):
        return os.environ["ROPLAY_FAKE_BUNDLE"]
    path = os.path.join(static or STATIC, "next.html")
    try:
        mt = os.stat(path).st_mtime
        if mt != _BUNDLE["mtime"]:
            with open(path) as f:
                m = __import__("re").search(r"next-app-[\w-]+\.js", f.read())
            _BUNDLE.update(mtime=mt, id=m.group(0) if m else None)
    except OSError:
        return None
    return _BUNDLE["id"]


def helper_may_beat(page_beats: Dict[str, float], now: float) -> bool:
    """The helper's beat counts: some open page sent a heartbeat within PAGE_QUIET_S (monotonic times)."""
    return bool(page_beats) and now - max(page_beats.values()) <= PAGE_QUIET_S


START_TIMEOUT_S = 300.0  # Starting: the voice process's "ready" must come within this of its start
HOME_CHECK_TIMEOUT_S = 30.0  # home.py check (reads the joints): as RESET's way-home check
HOME_GO_TIMEOUT_S = 300.0  # home.py go (moves the arms; a PAUSE mid-way counts against it)


def file_tail(path: str, n: int, block: int = 4096) -> str:
    """The last `n` characters of a text file, reading only its last `block` bytes (at least n); "" if unreadable."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - max(block, 4 * n)))
            return f.read().decode("utf-8", errors="replace")[-n:]
    except OSError:
        return ""


def hold_path() -> str:
    """The voice's mute while the session is Ready (run.py --hold-file): the console writes it before
    the voice process starts and removes it on Go (and whenever the session ends)."""
    return os.path.join(motion_gate.DIR, "roplay_voice_hold")


def gate_msg() -> Dict[str, Any]:
    s = motion_gate.state()
    return {"t": "gate", "state": list(s) if s else None, "since": motion_gate.closed_at() if s else None,
            "by": motion_gate.closed_by() if s else None, "active": motion_gate.activity(), "now": time.time(),
            "dir": motion_gate.DIR}


LIVE_SH = os.environ.get("ROPLAY_LIVE_SH") or os.path.join(HERE, "..", "voice", "live.sh")  # env: tests
G2 = os.path.dirname(HERE)
# home.py runs with the vendor GDK, which the console's venv doesn't load: a shell with env.sh
HOME_CMD = os.environ.get("ROPLAY_HOME_CMD") or \
    f"source ~/app/env.sh ~/app >/dev/null 2>&1; exec python3 {os.path.join(G2, 'home.py')}"
DRIVE_CMD = os.environ.get("ROPLAY_DRIVE_CMD") or \
    f"source ~/app/env.sh ~/app >/dev/null 2>&1; exec python3 {os.path.join(G2, 'drive.py')}"
ARM_SCENARIOS = ("cleanup", "ping_pong", "social")  # the scenarios that move an arm: Setup picks twin / real
# ... and those whose real arm runs at Setup's speed (--speed; the loud FAST SPEED note at Start session): the social
# session's gestures run at the same setting as the table job's picks (12-11, safety review D1)
SPEED_SCENARIOS = ("cleanup", "social")
# what a session runs besides persona / scenario; the TTS is models.yaml's console choice (qwen3fast)
VOICE_ARGS = f"--brain llm --tts {_model('tts', context='console')} --front board"
# The brains Setup offers. "local" is the console's --llm (llama.cpp; Go live starts it); "edge" is
# TensorRT Edge-LLM, started by hand (edgellm_llm.sh: its engines take long to build); "echo" has no LLM.
EDGE_LLM = os.environ.get("ROPLAY_EDGE_LLM", _model_spec("decider").server)
BRAIN_NAMES = {"local": "Local Qwen3-4B (llama.cpp)", "edge": "TensorRT Edge-LLM", "echo": "Echo (no LLM)"}
HOME_SCENE_MAX_AGE_S = 3600.0  # s: RESET's way home is checked against a look this recent (the base doesn't move in demo 1)
# LOOK NOW (the pipeline strip's button): a vision check without a session
LOOK_NOW_PHRASE = "the items"  # no words given: every item on the table (the eyes ask which one: nothing is picked)
LOOK_NOW_TIMEOUT_S = 120.0  # s: a one-shot look loads SAM 3 (~10 s) and takes ~20-30 s on the Thor

# the real arm's speed in a session (12-10 safety review D1, user: yes): "operator" = the class speeds (reaching up to
# 1.5 rad/s, arm points under 1.0 m/s) with only the operator, at the console with the e-stop, near the robot -- the
# supervised default until a live obstacle watch sets the speed from separation; "near" = the old NEAR caps
SPEEDS = ("operator", "near")
ARM_SETS = ("right", "both")  # the arms a real cleanup session picks with (voice run --arms; user 12-15: cleanup with both)
READY_PLANS = ("off", "on")  # ready plans (roplay.runtime.g2.ready_plans): off until the robot's eyes can name a kept frame
NAV_SPEED_ENV = "ROPLAY_NAV_SPEED"  # the base speed a session's nav lane drives at (roplay.social.nav_lane.nav_limits)
NAV_MODES = ("off", "on")  # the social session's base tools (go_to / follow / remember_place; session.yaml nav, $ROPLAY_NAV)
SETTINGS = {"speed": "operator", "arms": "right", "ready_plans": "off", "nav": "off", "nav_speed": NAV_DEFAULT, "start_pose": None, "brain": "local", "volume": 50, "endpoint": _model("turn"),
            "local_model": None, "edge_model": None}  # $ROPLAY_DATA/console.json; None: the CLI's / the script's
EDGE_DIR = os.environ.get("EDGELLM_DIR", "/data/roplay/edgellm")
ENDPOINTS = {"smart": "Smart Turn (answers ~250 ms after a finished sentence)", "silence": "700 ms of silence"}
# Robot -> Settings (plan M2): every setting the robot runs with, what it is and WHEN it applies, so the page never
# guesses. "choices" come from the same tuples the server checks against.
NEXT_SESSION, NEXT_PLAY, NOW = "next session", "next skill play", "now"
SETTING_INFO = {
    "speed": {"label": "Arm speed mode", "applies": [NEXT_SESSION, NEXT_PLAY], "choices": list(SPEEDS),
              "help": "operator: the class speeds (reaching up to 1.5 rad/s) with only the operator near the robot, at the "
                      "console with the e-stop; near: the slow NEAR caps"},
    "arms": {"label": "Arms (cleanup)", "applies": [NEXT_SESSION], "choices": list(ARM_SETS),
             "help": "right: the right arm first, the left only when the right's rehearsal is refused (as before 12-15); "
                     "both: each pick is planned with both arms and the better one moves (an item on the left, the left)"},
    "ready_plans": {"label": "Ready plans", "applies": [NEXT_SESSION], "choices": list(READY_PLANS),
                    "help": "pre-planned picks (cleanup, real arm): off until the eyes can name a kept frame"},
    "nav": {"label": "Navigation (base tools in the session)", "applies": [NEXT_SESSION], "choices": list(NAV_MODES),
            "help": "on: a social session offers go_to / follow / remember_place and Places can send the base "
                    "(twin base; the real robot has no base driver yet: robot-day N3 / N7)"},
    "nav_speed": {"label": "Base speed (navigation)", "applies": [NEXT_SESSION], "choices": list(NAV_SPEEDS),
                  "help": f"ceiling: our base ceiling; vendor: the vendor's navigation speed (${NAV_SPEED_ENV})",
                  # each setting's top speed in plain units, so the page never shows a bare name (polish 12-14 #6)
                  "values": {n: f"{NavLimits.named(n).vx:g} m/s" for n in NAV_SPEEDS}},
    "start_pose": {"label": "Start pose", "applies": [NOW], "help": "START checks the arms are there; RESET drives them there"},
    "brain": {"label": "Chat brain", "applies": [NEXT_SESSION], "choices": list(BRAIN_NAMES)},
    "volume": {"label": "Speaker volume", "applies": [NEXT_SESSION], "help": "0-100"},
    "endpoint": {"label": "End of turn", "applies": [NEXT_SESSION], "choices": list(ENDPOINTS)},
    "local_model": {"label": "Local LLM model", "applies": [NEXT_SESSION]},
    "edge_model": {"label": "Edge-LLM model", "applies": [NEXT_SESSION]},
}
CONTACT_INFO = {"need": g2math.VENDOR_CONTACT_SENSITIVITY_MIN, "checkout_ms": g2math.VENDOR_CONTACT_CHECKOUT_MS,
                "names": {v: k for k, v in g2math.CONTACT_SENSITIVITY.items()}}  # the read-back's judge (Robot -> Settings)
ID = __import__("re").compile(r"^[a-z0-9_]{1,40}$")


def model_name() -> Optional[str]:
    """The baked robot model in static/ (scripts/console_model.py), for the 3D view."""
    try:
        return next((f for f in sorted(os.listdir(STATIC)) if f.startswith("g2_model-") and f.endswith(".json")), None)
    except OSError:
        return None


def scenarios() -> List[Dict[str, Any]]:
    """configs/scenarios/*.yaml for the Setup screen: what the robot does -- the job (prompt, items,
    rules, boosted word lists), venue, tables, run options, scripted tests ({id, name, error} when a
    file doesn't load)."""
    from roplay.scenario import SCENARIO_DIR, load_scenario

    out = []
    order = {"default": 0, "fast_food": 1, "cleanup": 2, "ping_pong": 3}
    for p in sorted(SCENARIO_DIR.glob("*.yaml"), key=lambda p: (order.get(p.stem, 9), p.stem)):
        try:
            sc = load_scenario(p)
            r = sc.job
            out.append({"id": sc.scenario_id, "name": sc.display_name, "summary": sc.summary,
                        "venue": sc.venue or "demo_booth", "scene": sc.scene, "options": sc.options.model_dump(),
                        "persona_overrides": sc.persona_overrides,
                        "tests": [t.model_dump() for t in sc.tests],
                        "job": {"prompt": r.system_prompt, "greeting": r.greeting, "menu": r.menu, "deliver": r.deliver,
                                "finish": r.finish, "words": r.words, "rules": r.rules, "stations": r.station_items(),
                                "home": r.home, "bin_at": r.bin_at, "actions": r.actions, "vocab": r.vocab}})
        except Exception as e:  # noqa: BLE001 -- a broken file shows as broken
            out.append({"id": p.stem, "name": p.stem, "error": f"{type(e).__name__}: {e}"[:300]})
    return out


# ---------------------------------------------------------------- personas (Setup screen)
def personas(scenario_ids=("fast_food",), data: Optional[str] = None) -> List[Dict[str, Any]]:
    """What the Setup screen lists: every voice persona (built-in, configs/voices.yaml, the operator's
    copies) with its edits, behaviour profile and boosted words per scenario."""
    out = st.roster(ROOT, data)
    from roplay.voice.vocab import Vocab, load_edits

    edits = load_edits(os.path.join(data, "words.json")) if data else {}
    loaded = {}
    for r in scenario_ids:
        try:
            from roplay.scenario import load_job

            loaded[r] = load_job(r)
        except Exception:  # noqa: BLE001 -- the list still shows without word counts
            pass
    for p in out:
        p["words_by_scenario"] = {}
        for sid, job in loaded.items():
            try:
                p["words_by_scenario"][sid] = Vocab.for_session(job, p["base"] or p["id"], (), edits=edits.get(sid)).words()
            except Exception:  # noqa: BLE001
                pass
        p["words"] = p["words_by_scenario"].get("fast_food") or next(iter(p["words_by_scenario"].values()), [])
    return out


# ---------------------------------------------------------------- health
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
                except Exception:  # noqa: BLE001
                    pass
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


# ---------------------------------------------------------------- the app
class Console:
    """Also the session: a session is the voice loop running with one persona and scenario, in one state
    (flow.py). Start session (cmd golive) runs Starting's steps (LLM, RESET, the voice process started
    muted, its own load steps) to Ready; GO opens the gate and unmutes it (Live); END SESSION stops
    motion (latched), stops the voice loop and saves the session's log lines to $ROPLAY_DATA/sessions/.
    A voice loop started some other way is adopted (Live)."""

    def __init__(self, log_path: str, llm: str, history: int = 600, voice_args: str = VOICE_ARGS,
                 data: str = os.environ.get("ROPLAY_DATA", "/data/roplay"),
                 start_pose: str = os.environ.get("ROPLAY_START_POSE", "default"), home_cmd: str = HOME_CMD,
                 feed_cmd: str = FEED_CMD):
        self.data = data
        self.settings = self.load_settings()
        self.brains = {"local": llm, "edge": EDGE_LLM, "echo": None}
        self.log_path, self.health = log_path, Health(llm, self.brains, data)
        self.health.select(self.settings["brain"])
        self.start_pose, self.home_cmd = self.settings["start_pose"] or start_pose, home_cmd
        self.drive_cmd = DRIVE_CMD
        self.llm_job: Optional[Dict[str, Any]] = None  # a server starting / stopping (Popen in "proc")
        self.say_cmd = st.say_cmd  # tests swap it
        self.last_drive: Optional[Dict[str, Any]] = None
        self.homing: Optional[str] = None  # "checking" / "homing" while home.py runs
        self.looking_now: Optional[str] = None  # the phrase while a LOOK NOW runs
        self.voice_args = voice_args.split()
        self.session: Optional[Dict[str, Any]] = None
        self.ended: Optional[Dict[str, Any]] = None  # how the last session ended, when it wasn't END SESSION
        self.busy: Optional[str] = None  # "starting" (the whole Starting state) / "ending" while live.sh runs
        self.flow = Flow()  # the one session state the page shows (flow.py)
        self.last_start: Optional[Dict[str, Any]] = None  # the last Start session's picks (a retry starts them again)
        self.spawned: Optional[float] = None  # when this console started the voice process (Starting / Ready / Live)
        self.pre_spawn = False  # the Starting steps before the voice process (LLM, RESET) are running
        # the warm hold (voice/warm.py): END SESSION lets the voice process park with its models loaded
        # (muted, deaf, released from the robot) for WARM_S; the next Start session with the same settings
        # hands it the session (live.sh reuse) instead of a fresh ~30 s load
        self.warm_s = warm.WARM_S
        self.parked: Optional[Dict[str, Any]] = None  # the parked voice process (health_tick), when there is one
        self.reused = False  # this session runs on a parked voice process
        self.spawn_env: Optional[Dict[str, str]] = None  # session_env() the voice process last started with
        self.scenarios = scenarios()
        self.tasks: set = set()
        self.clients: set = set()
        self.outboxes: Dict[Any, Outbox] = {}  # page -> its sends (outbox.py)
        self.hb_stats = motion_gate.HeartbeatStats()  # the page's heartbeat gaps (S7: warn near the dead-man)
        self.lines: collections.deque = collections.deque(maxlen=history)
        self.last_health: Dict[str, Any] = {}
        self.sticky: Dict[str, Dict[str, Any]] = {}  # last persona / vocab line, kept past the history window
        self.personas = personas(self.scenario_ids() or ["fast_food"], data)
        feed_dir = os.path.join(data, "feed")  # the GDK's glog files land in its working directory
        try:
            os.makedirs(feed_dir, exist_ok=True)
        except OSError:
            feed_dir = None
        self.feed = FeedLink(feed_cmd, cwd=feed_dir)
        self.cpu_prev: Optional[tuple] = None
        # the arm process's live status (RealG2 -> arm_status.py, a tmpfs file): the speed pill (health message) and the
        # live arm strip / hand ({"t": "arm"} at up to 4 Hz while a page is open: arm_loop)
        self.arm = rampmod.ArmStatus()
        self.speed = rampmod.Speed(data, arm=self.arm)
        self.ramp = rampmod.Ramp(data)  # the Ramp screen: the robot-day checklist from the logs
        # the event spine (events.py, plan M0): refusals, commands, state and owner changes to every page + a day file
        self.spine = events.Spine(data)
        self.lease = events.Lease()  # which page may command (STOP / PAUSE / END from any page)
        self.page_ids: Dict[Any, str] = {}  # page socket -> its id ("p3"), given on connect
        self.page_n = 0
        self.beats: Dict[str, float] = {}  # page id -> monotonic time of its last heartbeat (the dead-man chip)
        # page id -> its last heartbeat, kept PAGE_QUIET_S after the page's socket closes: the helper's one rule is "a
        # page was heard within PAGE_QUIET_S" (r3: Chrome closes a frozen tab's socket and the page reconnects as a new
        # one 0.2-0.3 s later; forgetting it at once made the helper drop out for that reconnect, a gate gap)
        self.heard: Dict[str, float] = {}
        self.helpers = 0  # heartbeat helpers connected on /hb (hb_ws)
        self.hbw = hbwatch.HbWatch()  # the dead-man's health: gaps per source and as the gate counts them, loop lag (r3)
        self.owner: Dict[str, str] = events.owner_of(None, None, False, False)
        self.watched: Optional[Tuple[Any, ...]] = None  # (gate, session state) last seen by watch()
        # the robot's own faults as alarms (faultdesk.py / faults.py, plan M3): fed by the feed's health as it arrives
        self.faults = faultdesk.FaultDesk(self)
        self.navdesk: Optional[navdesk.NavDesk] = None  # Places and the nav task (navdesk.py, M10): installed with the app
        self.rallydesk: Any = None  # the Rally layout's data (rallydesk.py, M11): installed with the app
        self.factorydesk = factorydesk.FactoryDesk(self)  # factory start / retry / cancel (M11; never on the Thor)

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

    def server_id(self) -> Dict[str, Any]:
        """Which console this is (r3 item 4): its boot (the event spine's start: a page tells a restart), and the app
        bundle it serves (a page from before a deploy tells it is old)."""
        return {"boot": self.spine.boot, "bundle": bundle_id()}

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

    def start_pose_joints(self) -> Optional[Dict[str, float]]:
        """The start pose's joints from poses.json (for the 3D view's RESET ghost)."""
        try:
            with open(os.path.join(self.data, "poses.json")) as f:
                p = json.load(f).get(self.start_pose) or {}
            return {k: float(v) for k, v in (p.get("joints") or {}).items()} or None
        except (OSError, ValueError, AttributeError):
            return None

    # ---- Setup: settings ($ROPLAY_DATA/console.json), poses (poses.json), word edits (words.json)
    def load_settings(self) -> Dict[str, Any]:
        out = dict(SETTINGS)
        try:
            with open(os.path.join(self.data, "console.json")) as f:
                d = json.load(f)
        except (OSError, ValueError):
            d = {}
        if isinstance(d, dict):
            if isinstance(d.get("start_pose"), str) and ID.match(d["start_pose"]):
                out["start_pose"] = d["start_pose"]
            if d.get("brain") in BRAIN_NAMES:
                out["brain"] = d["brain"]
            if isinstance(d.get("volume"), int) and 0 <= d["volume"] <= 100:
                out["volume"] = d["volume"]
            if d.get("endpoint") in ENDPOINTS:
                out["endpoint"] = d["endpoint"]
            if d.get("speed") in SPEEDS:
                out["speed"] = d["speed"]
            if d.get("ready_plans") in READY_PLANS:
                out["ready_plans"] = d["ready_plans"]
            if d.get("arms") in ARM_SETS:
                out["arms"] = d["arms"]
            if d.get("nav_speed") in NAV_SPEEDS:
                out["nav_speed"] = d["nav_speed"]
            if d.get("nav") in NAV_MODES:
                out["nav"] = d["nav"]
            for k in ("local_model", "edge_model"):
                if isinstance(d.get(k), str) and len(d[k]) < 200:
                    out[k] = d[k]
        return out

    def save_json(self, name: str, obj) -> None:
        path = os.path.join(self.data, name)
        tmp = f"{path}.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(obj, f, indent=1)
        os.replace(tmp, path)

    def poses(self) -> Dict[str, Any]:
        try:
            with open(os.path.join(self.data, "poses.json")) as f:
                d = json.load(f)
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def stations(self) -> Dict[str, Any]:
        try:
            with open(os.path.join(self.data, "stations.json")) as f:
                d = json.load(f)
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    @staticmethod
    def boot_id() -> str:
        """Odometry starts from zero at each robot boot: a station saved before a restart is stale."""
        try:
            with open("/proc/sys/kernel/random/boot_id") as f:
                return f.read().strip()
        except OSError:
            return ""

    def word_edits(self) -> Dict[str, Any]:
        from roplay.voice.vocab import load_edits

        return load_edits(os.path.join(self.data, "words.json"))

    def setup_msg(self) -> Dict[str, Any]:
        return {"t": "setup", "settings": {**self.settings, "start_pose": self.start_pose},
                "brains": [{"id": b, "name": BRAIN_NAMES[b], "url": u} for b, u in self.brains.items()],
                "poses": {n: {"joints": p.get("joints") or {}, "saved": p.get("saved")} for n, p in self.poses().items()
                          if isinstance(p, dict)},
                "start_joints": self.start_pose_joints(), "words": self.word_edits(),
                "stations": self.stations(), "boot": self.boot_id(), "endpoints": ENDPOINTS,
                "info": SETTING_INFO, "contact": CONTACT_INFO,
                "models": self.models(), "llm_job": {k: v for k, v in self.llm_job.items() if k != "proc"} if self.llm_job else None}

    def models(self) -> Dict[str, Any]:
        try:
            return st.llm_models(self.data, EDGE_DIR)
        except OSError:
            return {"local": [], "edge": []}

    def model_for(self, brain: str) -> Optional[Dict[str, Any]]:
        """The model Setup picked for a brain (or the first one there is)."""
        ms = self.models().get(brain) or []
        want = self.settings.get(f"{brain}_model")
        return next((m for m in ms if m["id"] == want), None) or (ms[0] if ms and brain == "edge" else None) or \
            next((m for m in ms if "Qwen3-4B-Instruct" in m["id"]), ms[0] if ms else None)

    @staticmethod
    def persona_fields() -> Dict[str, Any]:
        from roplay.persona.fields import FIELDS, GROUPS

        return {"groups": list(GROUPS), "fields": FIELDS}

    def go_args(self, persona: Optional[str] = None, sc: Optional[Dict[str, Any]] = None,
                arm: Optional[str] = None, table_scene: Optional[str] = None) -> List[str]:
        """--voice-args with the Setup brain, volume and end of turn in place of any given there, the
        operator's persona edits (voices_live.yaml, the persona file) when there is a persona, and the
        scenario's run options (brain, greeting, fillers, end of turn; the arm, Setup's pick over the
        scenario's) when there is a scenario."""
        out, a = [], list(self.voice_args)
        opts = (sc or {}).get("options") or {}
        if persona:
            try:
                vpath, ppath = st.live_files(self.data, ROOT, persona, (sc or {}).get("persona_overrides"))
                out += ["--voices", vpath] + (["--persona-file", ppath] if ppath else [])
            except Exception as e:  # noqa: BLE001 -- the configs still work
                log.warning("persona edits not written: %r", e)
            if sc:  # the persona x scenario skill set, as shown on the Session page: the brain gets exactly it (M6b)
                try:
                    out += ["--skill-set", skillview.session_file(self, persona, sc["id"])]
                except Exception as e:  # noqa: BLE001 -- the session computes the same set from the configs itself
                    log.warning("skill set not written: %r", e)
        i = 0
        while i < len(a):
            if a[i] in ("--brain", "--llm-url", "--volume", "--llm-model", "--endpoint", "--voices", "--persona-prompt",
                        "--persona-file", "--decider-url", "--greet", "--filler-after", "--scenario", "--arm",
                        "--table-scene", "--role", "--eyes", "--speed", "--ready-plans", "--skill-set", "--arms") \
                    and i + 1 < len(a):
                i += 2
                continue
            out.append(a[i])
            i += 1
        b = self.settings["brain"]
        want = opts.get("brain") or "llm"
        if want == "echo" or (want == "llm" and b == "echo"):
            out += ["--brain", "echo"]
        elif want == "tools":  # the robot's Brain: its decider is Gemma on Edge-LLM, whatever chat brain is picked
            out += ["--brain", "tools", "--decider-url", self.brains["edge"] + "/v1/chat/completions"]
        else:
            out += ["--brain", "llm", "--llm-url", self.brains[b] + "/v1/chat/completions"]
        if sc:
            out += ["--scenario", sc["id"], "--greet", opts.get("greet") or "auto",
                    "--filler-after", str(opts.get("filler_after_s", 1.5))]
            if want == "tools" and sc["id"] in ARM_SCENARIOS:  # the arm: twin or real (Setup's pick), which table
                out += ["--arm", arm or opts.get("arm") or "twin"]
                if sc["id"] == "cleanup":
                    out += ["--table-scene", table_scene or opts.get("table_scene") or "data/robot/a4/demo_table.yaml"]
                    if (arm or opts.get("arm") or "twin") == "real":  # a fresh eyes look per pick, for the person's words
                        out += ["--eyes", "local", "--speed", self.settings.get("speed", "operator"),
                                "--ready-plans", self.settings.get("ready_plans", "off"),
                                "--arms", self.settings.get("arms", "right")]
                elif sc["id"] == "social":  # the real robot's mirror (gestures rehearsed against the counter), Setup's speed
                    out += ["--table-scene", table_scene or opts.get("table_scene") or "data/robot/a4/demo_table.yaml"]
                    if (arm or opts.get("arm") or "twin") == "real":
                        out += ["--speed", self.settings.get("speed", "operator")]
        return out + ["--volume", str(self.settings["volume"]),
                      "--endpoint", opts.get("endpoint") or self.settings.get("endpoint") or _model("turn")]

    def scenario_ids(self) -> List[str]:
        return [x["id"] for x in self.scenarios if not x.get("error")]

    def scenario_id(self, sid: Optional[str], role: Optional[str] = None) -> Optional[str]:
        """A scenario id from a new or an old name (scenario or role; "live" + a role was Setup's
        no-scenario pick), None when nothing matches."""
        from roplay.scenario import resolve

        try:
            sid = resolve(sid or None, role or None)
        except ValueError:
            return None
        return sid if sid in self.scenario_ids() else None

    def scenario_for(self, sid: str, role: str = "") -> Optional[Dict[str, Any]]:
        """A scenario from the list, by its id or an old scenario / role name."""
        sid = self.scenario_id(sid, role)
        return next((x for x in self.scenarios if x["id"] == sid), None) if sid else None

    async def setup_cmd(self, ws, m: Dict[str, Any]) -> None:
        """Setup: set {key, value} / pose_save {name} / pose_delete {name} / words {scenario, add, remove}.
        None of these moves anything; they apply at the next Go live / START / RESET."""
        cmd, loop = m.get("cmd"), asyncio.get_running_loop()
        if cmd == "set":
            k, v = m.get("key"), m.get("value")
            if k == "start_pose":
                if self.homing:
                    return await self.refuse(ws, cmd, f"RESET is {self.homing}")
                if not isinstance(v, str) or v not in self.poses():
                    return await self.refuse(ws, cmd, f"no saved pose {v!r}")
                self.start_pose = v
            elif k == "brain":
                if v not in BRAIN_NAMES:
                    return await self.refuse(ws, cmd, f"unknown brain {v!r}")
                self.health.select(v)
            elif k == "volume":
                if not isinstance(v, int) or isinstance(v, bool) or not 0 <= v <= 100:
                    return await self.refuse(ws, cmd, "volume is 0-100")
            elif k == "endpoint":
                if v not in ENDPOINTS:
                    return await self.refuse(ws, cmd, f"unknown end of turn {v!r}")
            elif k == "speed":
                if v not in SPEEDS:
                    return await self.refuse(ws, cmd, f"speed is one of {', '.join(SPEEDS)}")
            elif k == "arms":
                if v not in ARM_SETS:
                    return await self.refuse(ws, cmd, f"arms is one of {', '.join(ARM_SETS)}")
            elif k == "ready_plans":
                if v not in READY_PLANS:
                    return await self.refuse(ws, cmd, f"ready_plans is one of {', '.join(READY_PLANS)}")
            elif k == "nav":
                if v not in NAV_MODES:
                    return await self.refuse(ws, cmd, f"nav is one of {', '.join(NAV_MODES)}")
            elif k == "nav_speed":
                if v not in NAV_SPEEDS:
                    return await self.refuse(ws, cmd, f"nav_speed is one of {', '.join(NAV_SPEEDS)}")
            elif k in ("local_model", "edge_model"):
                if v not in {m["id"] for m in self.models().get(k[:-6], [])}:
                    return await self.refuse(ws, cmd, f"no model {v!r} on the robot")
            else:
                return await self.refuse(ws, cmd, f"unknown setting {k!r}")
            self.settings[k] = v
            try:
                self.save_json("console.json", {**self.settings, "start_pose": self.start_pose})
            except OSError as e:
                await self.send_all(self.note(f"setting not saved: {e!r}", "warn"))
            await self.send_all(self.note(f"Settings: {k} = {v} (applies: {', '.join(SETTING_INFO[k]['applies'])})"))
            await self.send_all(self.setup_msg())  # every page's Settings and "Running with" strip, at once
            if k == "start_pose":
                await self.send_all(self.session_msg())
        elif cmd == "pose_save":
            name = str(m.get("name", ""))
            if not ID.match(name):
                return await self.refuse(ws, cmd, "a pose name is a-z, 0-9 and _ (up to 40)")
            if self.homing:
                return await self.refuse(ws, cmd, f"RESET is {self.homing}")
            self.homing = "saving a pose"
            await self.send_all(self.session_msg())
            try:
                ok, why = await loop.run_in_executor(None, self.run_home, "save", name, 30.0)
            finally:
                self.homing = None
            await self.send_all(self.note(f"pose '{name}': {why}", "info" if ok else "error"))
            await self.send_all(self.session_msg())
        elif cmd == "pose_delete":
            name, all_ = str(m.get("name", "")), self.poses()
            if name == self.start_pose:
                return await self.refuse(ws, cmd, "it is the start pose: pick another first")
            if name not in all_:
                return await self.refuse(ws, cmd, f"no saved pose {name!r}")
            del all_[name]
            self.save_json("poses.json", all_)
            await self.send_all(self.note(f"pose '{name}' deleted"))
        elif cmd == "station_save":  # where the base is now, in odometry (the page has it from the feed)
            name = str(m.get("name", ""))
            if not ID.match(name):
                return await self.refuse(ws, cmd, "a station name is a-z, 0-9 and _ (up to 40)")
            try:
                x, y, yaw = (float(m[k]) for k in ("x", "y", "yaw"))
            except (KeyError, TypeError, ValueError):
                return await self.refuse(ws, cmd, "no odometry pose: turn Odometry on")
            if not all(abs(v) < 1e4 for v in (x, y, yaw)):
                return await self.refuse(ws, cmd, "odometry pose out of range")
            all_ = self.stations()
            all_[name] = {"x": round(x, 4), "y": round(y, 4), "yaw": round(yaw, 4),
                          "saved": time.strftime("%Y-%m-%d %H:%M:%S"), "boot": self.boot_id()}
            self.save_json("stations.json", all_)
            await self.send_all(self.note(f"station '{name}' saved at x {x:.2f} y {y:.2f} m (odometry)"))
        elif cmd == "station_delete":
            name, all_ = str(m.get("name", "")), self.stations()
            if name not in all_:
                return await self.refuse(ws, cmd, f"no station {name!r}")
            del all_[name]
            self.save_json("stations.json", all_)
            await self.send_all(self.note(f"station '{name}' deleted"))
        elif cmd in ("persona_edit", "persona_copy", "persona_remove"):
            try:
                if cmd == "persona_edit":
                    why = st.edit(self.data, ROOT, str(m.get("id", "")),
                                  {k: m[k] for k in ("name", "prompt", "voice", "set", "reset") if k in m})
                elif cmd == "persona_copy":
                    why = st.copy_persona(self.data, ROOT, str(m.get("from", "")), str(m.get("id", "")), m.get("name"))
                else:
                    why = st.remove(self.data, ROOT, str(m.get("id", "")))
            except (ValueError, OSError) as e:
                return await self.refuse(ws, cmd, str(e))
            self.personas = await loop.run_in_executor(None, personas, self.scenario_ids(), self.data)
            await self.send_all({"t": "personas", "personas": self.personas})
            await self.send_all(self.note(f"persona {m.get('id')}: {why} (from the next session)"))
        elif cmd == "llm":
            brain, action = m.get("brain"), m.get("action")
            if brain not in ("local", "edge") or action not in ("start", "stop"):
                return await self.refuse(ws, cmd, "llm: brain local|edge, action start|stop")
            if self.llm_job:
                return await self.refuse(ws, cmd, f"the {self.llm_job['brain']} server is already {self.llm_job['action']}ing")
            if (self.session or self.busy) and self.settings["brain"] == brain:
                return await self.refuse(ws, cmd, "the live session uses it: END SESSION first")
            model = self.model_for(brain) if action == "start" else None
            if action == "start" and not model:
                return await self.refuse(ws, cmd, f"no {brain} model on the robot")
            args, env = st.llm_job_cmd(brain, action, model, G2)
            logf = open(os.path.join(self.data, "llm_job.log"), "w")
            proc = subprocess.Popen(args, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    env={**os.environ, **env}, start_new_session=True)
            logf.close()
            self.llm_job = {"brain": brain, "action": action, "model": (model or {}).get("id"), "since": time.time(), "proc": proc}
            await self.send_all(self.note(f"LLM {brain}: {action}{' ' + model['id'] if model else ''}"
                                          + (" (a new Edge-LLM model builds its engines first: that can take long)" if brain == "edge" and action == "start" else "")))
        elif cmd == "llm_test":
            b = self.settings["brain"]
            if b == "echo":
                return await self.refuse(ws, cmd, "the echo brain has no LLM")
            text = str(m.get("text", "")).strip()[:500]
            if not text:
                return await self.refuse(ws, cmd, "say something")
            sid = self.scenario_id(str(m.get("scenario") or ""), str(m.get("role") or "")) or "fast_food"
            system = await loop.run_in_executor(None, self.system_prompt, str(m.get("persona", "")), sid)
            res = await loop.run_in_executor(None, st.llm_test, self.brains[b], system, text)
            await self.post(ws, json.dumps({"t": "llm_test", "brain": b, "text": text, **res}))
            return
        elif cmd == "say":
            text, persona = str(m.get("text", "")).strip()[:300], str(m.get("persona", "default"))
            if not text:
                return await self.refuse(ws, cmd, "nothing to say")
            if persona not in {p["id"] for p in self.personas}:
                return await self.refuse(ws, cmd, f"no persona {persona!r}")
            if not self.session and not self.busy and self.parked is not None:  # a warm voice process: the
                await asyncio.get_running_loop().run_in_executor(None, self.live_sh, "stop")  # speaker is the preview's
                self.parked = None
                self.last_health.setdefault("procs", {})["voice"] = False
            if self.session or self.busy or self.last_health.get("procs", {}).get("voice"):
                return await self.refuse(ws, cmd, "the voice loop has the speaker: END SESSION first" if not self.busy else f"busy: {self.busy}")
            tts = m.get("tts")
            if tts in ("1.7b", "0.6b"):  # the model Setup has picked: the preview uses it (as will Go live)
                try:
                    with open(os.path.join(self.data, "tts_size"), "w") as f:
                        f.write(tts + "\n")
                except OSError:
                    pass
            self.busy = "speaking a preview"
            await self.send_all(self.session_msg())
            try:
                vpath, _ = await loop.run_in_executor(None, st.live_files, self.data, ROOT, persona)
                args = self.say_cmd(ROOT, text, persona, vpath, int(m.get("volume", self.settings["volume"])))
                r = await loop.run_in_executor(None, lambda: subprocess.run(args, capture_output=True, text=True, timeout=180))
                ok, why = r.returncode == 0, (r.stdout + r.stderr).strip().splitlines()[-1:] or [""]
            except Exception as e:  # noqa: BLE001
                ok, why = False, [repr(e)]
            finally:
                self.busy = None
            await self.send_all(self.note(f"preview ({persona}): {'spoken' if ok else 'failed · ' + why[0][-200:]}", "info" if ok else "error"))
            await self.send_all({"t": "said", "persona": persona, "ok": ok})
            await self.send_all(self.session_msg())
        elif cmd == "words":
            from roplay.voice.vocab import edit_words

            sid = self.scenario_id(str(m.get("scenario") or ""), str(m.get("role") or ""))
            if sid is None:
                return await self.refuse(ws, cmd, f"unknown scenario {m.get('scenario') or m.get('role')!r}")
            add = [str(w) for w in m.get("add") or () if isinstance(w, str)]
            rm = [str(w) for w in m.get("remove") or () if isinstance(w, str)]
            if any(len(w.strip()) > 40 or not w.strip() for w in add):
                return await self.refuse(ws, cmd, "a word is 1-40 characters")
            edit_words(os.path.join(self.data, "words.json"), sid, add, rm)
            self.personas = await loop.run_in_executor(None, personas, self.scenario_ids(), self.data)
            await self.send_all({"t": "personas", "personas": self.personas})
            await self.send_all(self.note(f"words for {sid}: " + ", ".join([f"+{w}" for w in add] + [f"-{w}" for w in rm])
                                          + " (from the next session)"))
        await self.send_all(self.setup_msg())

    def system_prompt(self, persona: str, scenario: str) -> str:
        """What the voice loop's LLM gets as its system prompt for this persona and scenario (run.py)."""
        from roplay.scenario import load_job
        from roplay.voice.loop import compose_system

        try:
            r = load_job(scenario if scenario in self.scenario_ids() else "fast_food").system_prompt
        except Exception:  # noqa: BLE001
            r = ""
        p = next((x for x in self.personas if x["id"] == persona), None)
        from roplay.voice.loop import SPOKEN_STYLE
        from roplay.voice.persona_live import VERBOSITY_STYLE

        verb = (((p or {}).get("settings") or {}).get("character") or {}).get("verbosity", "normal")
        return compose_system(r, (p or {}).get("prompt", ""), style=VERBOSITY_STYLE.get(verb, "")) + SPOKEN_STYLE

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

    def home(self, what: str, timeout: Optional[float] = None):
        """home.py check|go <start pose> -> (ok, why). Timeout: HOME_CHECK_TIMEOUT_S for a check (it reads the joints:
        a hung one held `homing` -- START, GO, RESET, LOOK NOW refused -- for 5 min), HOME_GO_TIMEOUT_S for a move (a
        PAUSE mid-way counts against it)."""
        if timeout is None:
            timeout = HOME_CHECK_TIMEOUT_S if what == "check" else HOME_GO_TIMEOUT_S
        return self.run_home(what, self.start_pose, timeout)

    def run_drive(self, args: List[str], timeout: float = 120.0) -> Dict[str, Any]:
        """drive.py <args> -> its RESULT dict (ok, why, moved, blocked, fatal)."""
        try:
            r = subprocess.run(["bash", "-c", f'{self.drive_cmd} "$@"', "drive", *args],
                               capture_output=True, text=True, errors="replace", timeout=timeout, check=False)
        except subprocess.TimeoutExpired:
            return {"ok": False, "why": f"drive.py took over {timeout:.0f} s", "fatal": True}
        except (OSError, subprocess.SubprocessError) as e:
            return {"ok": False, "why": f"drive.py didn't run: {e!r}", "fatal": True}
        for ln in reversed(r.stdout.splitlines()):
            if ln.startswith("RESULT "):
                try:
                    return json.loads(ln[7:])
                except ValueError:
                    break
        return {"ok": False, "why": f"drive.py failed (rc {r.returncode}): {(r.stdout + r.stderr).strip()[-200:]}",
                "fatal": True}

    async def drive(self, ws, m: Dict[str, Any]) -> None:
        """drive {dx, dy, dyaw (deg)} | {station}: one base move from START. The gate opens for it
        (PAUSE / STOP / the dead-man act on it like on any task) and closes to START after; a robot
        error or a failure we don't understand leaves it STOPPED."""
        loop = asyncio.get_running_loop()
        s = motion_gate.state()
        if self.homing:
            return await self.refuse(ws, "drive", f"busy: {self.homing}")
        if not s or s[0] != "start":
            return await self.refuse(ws, "drive", "only from START (nothing running): " +
                                     ("a task is running" if not s else "RESET first" if s[0] == "stop" else "PAUSED"))
        if motion_gate.activity():
            return await self.refuse(ws, "drive", f"{motion_gate.activity()} is still running")
        if (who := motion_gate.owner()):  # opening the gate for drive.py would open it for that process
            return await self.refuse(ws, "drive", f"{who} holds the robot (a live session's arm?): END SESSION first")
        if m.get("station") is not None:
            st = self.stations().get(str(m["station"]))
            if not st:
                return await self.refuse(ws, "drive", f"no station {m['station']!r}")
            if st.get("boot") and st["boot"] != self.boot_id():
                return await self.refuse(ws, "drive", "that station was saved before the robot restarted (odometry starts again from zero)")
            args, what = ["to", str(st["x"]), str(st["y"]), str(math.degrees(st["yaw"]))], f"to station '{m['station']}'"
        else:
            try:
                dx, dy, dyaw = float(m.get("dx", 0)), float(m.get("dy", 0)), float(m.get("dyaw", 0))
            except (TypeError, ValueError):
                return await self.refuse(ws, "drive", "numbers please")
            if not all(math.isfinite(v) for v in (dx, dy, dyaw)) or math.hypot(dx, dy) > 0.5 or abs(dyaw) > 90:
                return await self.refuse(ws, "drive", "one step is at most 0.5 m and 90 deg")
            args, what = ["move", f"{dx:.4f}", f"{dy:.4f}", f"{dyaw:.2f}"], \
                f"{dx * 100:+.0f} cm ahead, {dy * 100:+.0f} cm left, {dyaw:+.0f} deg"
        self.homing = "driving the base"
        motion_gate.rearm()
        motion_gate.heartbeat()
        await self.send_all(self.note(f"DRIVE: {what}"))
        await self.send_all(gate_msg())
        await self.send_all(self.session_msg())
        try:
            res = await loop.run_in_executor(None, self.run_drive, args)
        except BaseException as e:  # (cancelled at shutdown, a bug): never leave the gate open behind it
            motion_gate.stop(f"DRIVE failed: {e!r}")
            raise
        finally:
            self.homing = None
        g = motion_gate.state()
        if g is None:  # it ended with the gate still open: close it again
            if res.get("fatal"):
                motion_gate.stop("DRIVE: " + str(res.get("why")))
            else:
                motion_gate.start("after a base move" + ("" if res.get("ok") else ": " + str(res.get("why"))))
        self.last_drive = {**res, "what": what, "at": time.time()}
        await self.send_all(self.note(f"DRIVE {what}: {res.get('why')}", "info" if res.get("ok") else "error" if res.get("fatal") else "warn"))
        if not res.get("ok"):  # the base said no (readiness, clearance): a refusal every page sees, with its fix
            await self.emit("refusal", cmd="drive", why=str(res.get("why")), fix=events.fix_for(str(res.get("why")), "base"),
                            source="base", by_page=self.page_of(ws))
        await self.send_all({"t": "drive", **self.last_drive})
        await self.send_all(gate_msg())
        await self.send_all(self.session_msg())

    def run_home(self, what: str, pose: str, timeout: float = 300.0):
        """home.py check|go|save <pose> -> (ok, why). Its last line is RESULT {json}."""
        r = self.run_home_result(what, pose, timeout)
        return bool(r.get("ok")) and r.get("rc") == 0, str(r.get("why", ""))

    def run_home_result(self, what: str, pose: str, timeout: float = 300.0) -> Dict[str, Any]:
        """home.py check|go|save <pose> -> its RESULT dict (+ rc), or {ok: False, why} when it didn't answer."""
        try:
            r = subprocess.run(["bash", "-c", f'{self.home_cmd} "$@"', "home", what, pose],
                               capture_output=True, text=True, errors="replace", timeout=timeout, check=False)
        except subprocess.TimeoutExpired:
            return {"ok": False, "why": f"home.py {what} took over {timeout:.0f} s"}
        except (OSError, subprocess.SubprocessError) as e:
            return {"ok": False, "why": f"home.py {what} didn't run: {e!r}"}
        for ln in reversed(r.stdout.splitlines()):
            if ln.startswith("RESULT "):
                try:
                    res = json.loads(ln[7:])
                    return {**res, "rc": r.returncode} if isinstance(res, dict) else {"ok": False, "why": "bad RESULT"}
                except ValueError:
                    break
        return {"ok": False, "why": f"home.py {what} failed (rc {r.returncode}): {(r.stdout + r.stderr).strip()[-200:]}"}

    def newest_scene(self, max_age_s: float = HOME_SCENE_MAX_AGE_S) -> Tuple[Optional[Dict[str, Any]], str]:
        """The newest look's scene.yaml (table, items) if younger than `max_age_s`: what RESET's line is checked
        against besides the robot itself. (scene or None, a word on which)."""
        import yaml

        d = self.looks_dir()
        try:
            stamps = sorted((x for x in os.listdir(d) if os.path.isfile(os.path.join(d, x, "scene.yaml"))), reverse=True)
        except OSError:
            return None, "no looks"
        for st_ in stamps[:1]:
            p = os.path.join(d, st_, "scene.yaml")
            age = time.time() - os.path.getmtime(p)
            if age > max_age_s:
                return None, f"newest look {st_} is {age / 60:.0f} min old: the robot itself only"
            try:
                with open(p) as f:
                    return yaml.safe_load(f), f"look {st_}"
            except (OSError, ValueError):
                break
        return None, "no recent look: the robot itself only"

    def home_line_check(self) -> Tuple[bool, str]:
        """RESET's straight way home, checked in the twin first (home_line.py): the arms' joints now (home.py
        check), the start pose, the newest look's table and items. (ok, why). A check that can't run says so and
        lets RESET go on as before (a recovery move must stay possible): logged loudly."""
        r = self.run_home_result("check", self.start_pose, HOME_CHECK_TIMEOUT_S)
        if r.get("ok"):
            return True, "already at the start pose"
        now, pose = r.get("now"), r.get("pose")
        if not isinstance(now, dict) or not isinstance(pose, dict):
            return True, f"way home NOT checked (home.py check gave no joints: {r.get('why', '?')})"
        scene, which = self.newest_scene()
        try:
            from roplay.runtime.g2 import home_line

            res = home_line.check(now, pose, scene)
        except Exception as e:  # noqa: BLE001
            return True, f"way home NOT checked ({type(e).__name__}: {e})"
        return bool(res["ok"]), f"{res['why']} ({which})"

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

    async def index(self, request: web.Request) -> web.StreamResponse:
        """The console page at / (console_app/ built into static/next.html; also at /next for old links). One
        console since 12-09: v2 and v3 are gone."""
        path = os.path.join(STATIC, "next.html")
        if not os.path.isfile(path):
            return web.Response(status=404, text="console not built: cd console_app && npm install && npm run build")
        return web.FileResponse(path, headers={"Cache-Control": "no-store"})

    async def runs(self, request: web.Request) -> web.StreamResponse:
        """The newest saved runs, optionally filtered by job directory."""
        rows = await asyncio.to_thread(run_history.rows, self.data, request.query.get("dir"))
        return web.json_response(rows, headers={"Cache-Control": "no-store"})

    async def run_file(self, request: web.Request) -> web.StreamResponse:
        """/runs/<dir>/<file>, /runs/<dir>/<folder>/<file> (any RUN_DIRS), or /runs/<file> (a4, old links)."""
        kind, name = request.match_info.get("dir"), request.match_info["name"]
        if kind is None:
            kind, name = (name.split("/", 1) if "/" in name else ("a4", name))
        path = await asyncio.to_thread(run_history.file_path, self.data, kind, name)
        if path is None:
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control": "no-store"})

    # ---- the eyes' looks ($ROPLAY_DATA/eyes/<stamp>/: scene.yaml, marked.png, result.json) -----------
    def local_path(self, p: Optional[str]) -> Optional[str]:
        """A path a log names, where it is here (here: as named)."""
        return p

    def looks_dir(self) -> str:
        return os.path.join(self.data, "eyes")

    def _look_path(self, stamp: str) -> Optional[str]:
        import re

        if not re.match(r"^\d{8}_\d{6}$", stamp or ""):
            return None
        d = os.path.join(self.looks_dir(), stamp)
        return d if os.path.isfile(os.path.join(d, "scene.yaml")) else None

    @staticmethod
    def _look_said(d: str) -> Dict[str, Any]:
        """What the look was asked and chose: scene.yaml's header line, result.json (beside it or in the look folder)."""
        import glob
        import re

        out: Dict[str, Any] = {}
        try:
            with open(os.path.join(d, "scene.yaml")) as f:
                head = f.readline()
            m = re.match(r"^# eyes_scene\.py \S+: (['\"])(.*)\1 -> (\S+?)\.", head)
            if m:
                out.update(phrase=m.group(2), chosen=m.group(3))
        except OSError:
            pass
        for p in [os.path.join(d, "result.json"), *sorted(glob.glob(os.path.join(d, "*", "result.json")))]:
            try:
                r = json.loads(open(p).read())
            except (OSError, ValueError):
                continue
            out.setdefault("chosen", r.get("chosen"))
            out["result"] = r
            break
        return out

    def look_times(self, p: str) -> Optional[Dict[str, Any]]:
        """A look's per-stage times (eyes/timing.read_look_times: capture, scene, segment, find, fit, write,
        other, total in s), cached 15 s per look (the Eyes view polls the list every few seconds)."""
        from roplay.perception.eyes.timing import read_look_times

        cache = self.__dict__.setdefault("_times", {})
        hit = cache.get(p)
        if hit is not None and time.time() - hit[0] < 15.0:
            return hit[1]
        try:
            t = read_look_times(p)
        except Exception:  # noqa: BLE001 -- timing is a nicety: never a failed list
            t = None
        cache[p] = (time.time(), t)
        if len(cache) > 200:
            cache.pop(next(iter(cache)))
        return t

    @staticmethod
    def run_timing(log: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """A pick_place run's rehearsal time split (rehearse_grips' `timing`: plan = the grip planner's calls,
        rehearse = the rest of the twin run, all tries), or None (logs from before it was written)."""
        t = (log.get("rehearsal") or {}).get("timing") if isinstance(log.get("rehearsal"), dict) else None
        if not isinstance(t, dict):
            return None
        return {"plan_s": t.get("plan_s"), "rehearse_s": t.get("rehearse_s"), "total_s": t.get("wall_s", t.get("total_s")),
                "tries": t.get("tries")}

    async def ramp_h(self, request: web.Request) -> web.StreamResponse:
        """The Ramp screen: the runbook's robot-day steps with what the logs say and the operator's notes
        (ramp.py). Read-only."""
        loop = asyncio.get_running_loop()
        out = await loop.run_in_executor(None, self.ramp.status, request.query.get("day"))
        return web.json_response(out, headers={"Cache-Control": "no-store"})

    async def ramp_note(self, request: web.Request) -> web.StreamResponse:
        """POST {day, step, verdict: pass|fail|skip|null, text}: the operator's result for one ramp step,
        into $ROPLAY_DATA/ramp_notes.json. It writes that file and nothing else: no command, no gate."""
        if not origin_ok(request.headers.get("Origin"), request.headers.get("Host")):
            return web.Response(status=403, text="console: other origins may not write")
        try:
            m = await request.json()
            if not isinstance(m, dict):
                raise ValueError("not an object")
            note = self.ramp.add_note(str(m.get("day") or ""), str(m.get("step") or ""), m.get("verdict"),
                                      str(m.get("text") or ""))
        except PermissionError as e:
            return web.Response(status=403, text=str(e))
        except (ValueError, TypeError) as e:
            return web.Response(status=400, text=str(e))
        except OSError as e:
            return web.Response(status=500, text=f"not saved: {e}")
        return web.json_response(note)

    async def looks(self, request: web.Request) -> web.StreamResponse:
        """The eyes' looks, newest first: stamp, phrase, chosen item, whether marked.png is there, and the
        look's per-stage times when it logged them (`times`). Read off the event loop (50 looks' files: tens of ms
        on the Thor, every few seconds while the Eyes view is open -- beside the dead-man's heartbeats)."""
        rows = await asyncio.get_running_loop().run_in_executor(None, self._looks_rows)
        return web.json_response(rows, headers={"Cache-Control": "no-store"})

    def _looks_rows(self) -> List[Dict[str, Any]]:
        d, rows = self.looks_dir(), []
        try:
            names = sorted(os.listdir(d), reverse=True)
        except FileNotFoundError:
            names = []
        for n in names:
            p = self._look_path(n)
            if p is None:
                continue
            said = self._look_said(p)
            rows.append({"stamp": n, "mtime": os.path.getmtime(os.path.join(p, "scene.yaml")),
                         "phrase": said.get("phrase"), "chosen": said.get("chosen"),
                         "marked": os.path.isfile(os.path.join(p, "marked.png")), "times": self.look_times(p)})
            if len(rows) >= 50:
                break
        return rows

    async def look(self, request: web.Request) -> web.StreamResponse:
        """One look: its scene (scene.yaml as JSON), what it was asked and chose, and the pick_place runs
        ($ROPLAY_DATA/a1) made from its scene.yaml, newest first, each with its trajectory file and its
        gate geometry (the eyes' obstacles, the unseen space kept out of) when it wrote them. Read off the event
        loop: a scene.yaml parse plus every a1 / a4 pick log (grows with each robot day)."""
        stamp = request.match_info["stamp"]
        out = await asyncio.get_running_loop().run_in_executor(None, self._look_detail, stamp)
        if out is None:
            raise web.HTTPNotFound()
        return web.json_response(out, headers={"Cache-Control": "no-store"})

    def _look_detail(self, stamp: str) -> Optional[Dict[str, Any]]:
        import yaml

        p = self._look_path(stamp)
        if p is None:
            return None
        try:
            scene = yaml.safe_load(open(os.path.join(p, "scene.yaml")).read())
        except (OSError, yaml.YAMLError) as e:
            scene = None
            said = {"error": f"scene.yaml: {e}"}
        else:
            said = {}
        said.update(self._look_said(p))
        runs = []
        want = os.path.realpath(os.path.join(p, "scene.yaml"))
        # pick_place's runs (a1) and a live session's real picks (a4/picks, table_live.pick_rehearsed: the same shape)
        files = [("a1", n, rp) for n, rp in run_history.files(self.data, "a1")]
        files += [("a4", n, rp) for n, rp in run_history.files(self.data, "a4") if n.startswith("picks/")]
        for kind, n, rp in files:
            if not n.endswith(".json"):
                continue
            try:
                with open(rp) as f:
                    log = json.load(f)
            except (OSError, ValueError):
                continue
            sf = self.local_path(log.get("scene_file"))
            if not sf or os.path.realpath(sf) != want:
                continue
            reh, real = log.get("rehearsal") or {}, log.get("real") or {}
            here = f"{kind}/{os.path.dirname(n) + '/' if os.path.dirname(n) else ''}"  # (its sidecars sit beside it)
            runs.append({"name": f"{kind}/{n}", "mtime": os.path.getmtime(rp), "item": log.get("item"),
                         "traj": f"{here}{log['traj_file']}" if log.get("traj_file") else None,
                         "gate": f"{here}{log['gate_file']}" if log.get("gate_file") else None,
                         "rehearsal_ok": reh.get("ok"), "why": reh.get("why"),
                         "real": bool(real), "real_ok": real.get("ok") if real else None, "real_why": real.get("why"),
                         "real_verdict": real.get("verdict"),
                         "real_safety_ok": (real.get("safety") or {}).get("ok") if real else None,
                         "timing": self.run_timing(log)})
        runs.sort(key=lambda r: r["mtime"], reverse=True)
        return {"stamp": stamp, "scene": scene, **said, "marked": os.path.isfile(os.path.join(p, "marked.png")),
                "runs": runs, "times": self.look_times(p)}

    # ---- LOOK NOW: a vision check on demand (no session needed; nothing moves) ----------------------------
    def look_in_flight(self, max_age_s: float = 300.0) -> Dict[str, Any]:
        """$ROPLAY_DATA/eyes/looking.json while a look runs, or {}: none, older than `max_age_s`, or its process
        gone (12-10: a console restart killed a LOOK NOW mid-look; its marker showed a look for 5 minutes)."""
        try:
            with open(os.path.join(self.looks_dir(), "looking.json")) as f:
                x = json.load(f)
            if not isinstance(x, dict) or time.time() - float(x.get("since") or 0) > max_age_s:
                return {}
        except (OSError, ValueError, TypeError):
            return {}
        pid = x.get("pid")
        if isinstance(pid, int) and pid > 0:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return {}
            except PermissionError:  # alive, someone else's
                pass
        return x

    def look_busy(self) -> Optional[str]:
        """Why a LOOK NOW can't start now (None: it can)."""
        if self.looking_now:
            return f"a look for “{self.looking_now}” is running"
        if self.session is not None or self.health.procs().get("voice"):
            return "a session is live: its own looks show here (one camera user at a time)"
        if self.homing:
            return f"RESET is {self.homing}"
        if (x := self.look_in_flight(LOOK_NOW_TIMEOUT_S)):
            return f"a look for “{x.get('phrase', '?')}” is in flight"
        return None

    def run_look(self, phrase: str) -> Dict[str, Any]:
        """One eyes look as a live session takes it (roplay.runtime.g2.eyes_look.EyesProcess: eyes_scene.py --local
        in the eyes venv, its looking.json, the same result), written where the Eyes view reads looks. No side sweep
        (the head stays: $ROPLAY_EYES_SWEEP is not passed on). The look's stages, picture and checks then show in the
        pipeline strip like any look's."""
        from roplay.runtime.g2.eyes_look import EyesProcess, worker_sock

        env = {k: v for k, v in os.environ.items() if k != "ROPLAY_EYES_SWEEP"}
        env["ROPLAY_EYES_SWEEP"] = "0"
        # the warm worker the sessions use (started here if none runs; it idles out after 600 s): SAM 3 isn't
        # reloaded on every press (12-11: 7.5-10 s of seg_load + 1.6-2.5 s of robot model a LOOK NOW)
        return EyesProcess(timeout_s=LOOK_NOW_TIMEOUT_S, out=self.looks_dir(), env=env,
                           server=worker_sock()).look(phrase, sweep=False).to_dict()

    async def look_now(self, ws, m: Dict[str, Any]) -> None:
        """LOOK NOW (the pipeline strip's button): a fresh look for `phrase` (default: everything on the table), to
        check what the eyes see without starting a session. Refused while a session is live, a look is running or
        RESET runs. The camera only: nothing moves, so the gate isn't asked."""
        phrase = " ".join(str(m.get("phrase") or "").split())[:80] or LOOK_NOW_PHRASE
        if (why := self.look_busy()):
            return await self.refuse(ws, "look now", why)
        self.looking_now = phrase
        await self.send_all(self.note(f"LOOK NOW: looking for “{phrase}”"))
        await self.send_all(self.session_msg())
        loop = asyncio.get_running_loop()
        try:
            r = await loop.run_in_executor(None, self.run_look, phrase)
        except Exception as e:  # noqa: BLE001 -- the look's own failure, said, never the console's
            r = {"kind": "error", "why": f"{type(e).__name__}: {e}", "secs": 0}
        finally:
            self.looking_now = None
        said = {"chosen": f"chose {r.get('chosen')}", "ambiguous": f"{len(r.get('hits') or [])} could be it",
                "none": "nothing matches"}.get(str(r.get("kind")), f"failed: {r.get('why') or '?'}")
        extra = f" · {r['say']}" if r.get("say") else ""
        await self.send_all(self.note(f"LOOK NOW “{phrase}”: {said} in {float(r.get('secs') or 0):.0f} s{extra}",
                                      "info" if r.get("kind") != "error" else "warn"))
        await self.send_all(self.session_msg())

    async def looking(self, request: web.Request) -> web.StreamResponse:
        """A look in flight ($ROPLAY_DATA/eyes/looking.json, written by the live session's eyes): what it is
        looking for and since when, or {} when none (older than 5 min, or its process gone: a killed look's)."""
        return web.json_response(self.look_in_flight(), headers={"Cache-Control": "no-store"})

    async def look_png(self, request: web.Request) -> web.StreamResponse:
        p = self._look_path(request.match_info["stamp"])
        if p is None or not os.path.isfile(os.path.join(p, "marked.png")):
            raise web.HTTPNotFound()
        return web.FileResponse(os.path.join(p, "marked.png"), headers={"Cache-Control": "no-store"})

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

    async def ws(self, request: web.Request) -> web.StreamResponse:
        if not origin_ok(request.headers.get("Origin"), request.headers.get("Host")):
            return web.Response(status=403, text="console: other origins may not connect")
        ws = web.WebSocketResponse(heartbeat=None, max_msg_size=1 << 16)
        await ws.prepare(request)
        await self.post(ws, json.dumps({**gate_msg(), "t": "hello", "personas": self.personas,
                                      "scenarios": self.scenarios, "persona_fields": self.persona_fields(), "tts": self.tts_size(), "lines": self.history(),
                                      "log_path": self.log_path, "llm": self.health.llm, "start_joints": self.start_pose_joints(),
                                      "model": model_name(), "page": self.page_of(ws), "events": self.spine.recent(),
                                      "owner": self.owner, "server": self.server_id()}))
        await self.post(ws, json.dumps(self.setup_msg()))
        if self.last_health:
            await self.post(ws, json.dumps({"t": "health", **self.last_health}))
        await self.post(ws, json.dumps(self.session_msg()))
        await self.post(ws, json.dumps(self.faults.msg(), default=str))
        try:
            await self.post(ws, json.dumps({"t": "arm", "arm": self.arm.read()}))
        except Exception:  # noqa: BLE001 -- (arm_loop sends it again within a second)
            pass
        for view in (self.navdesk and self.navdesk.view, self.rallydesk and self.rallydesk.view, self.factorydesk.msg):
            if view is None:  # (each desk's own loop sends it again)
                continue
            try:
                await self.post(ws, json.dumps(view()))
            except Exception:  # noqa: BLE001 -- (the desk's own loop sends it again)
                pass
        first = not self.clients
        self.clients.add(ws)
        self.feed.pages = len(self.clients)
        await self.faults.page_opened(first)  # no page watched until now: what the vendor's log saw meanwhile
        await self.send_all(self.note(f"console connected ({len(self.clients)} open)"))
        if self.lease.holder is None:  # the first page has control (until it closes or another takes it)
            await self.lease_to(ws, forced=False)
        else:
            await self.post(ws, json.dumps(self.lease_msg()))
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                try:
                    m = json.loads(msg.data)
                except ValueError:
                    continue
                if not isinstance(m, dict) or not isinstance(m.get("cmd"), str):
                    continue  # (a list, a number, {"cmd": [...]}: not a command -- and no reason to drop the heartbeat)
                # look_now: a whole eyes look (8-40 s); awaited here it held this page's heartbeats -- and its STOP --
                # unread until the look ended (12-11 profiling pass)
                if m.get("cmd") in ("reset", "start", "go", "end", "golive", "pose_save", "words", "drive", "llm_test", "say",
                                    "persona_edit", "persona_copy", "persona_remove", "skill_play", "skill_clear", "skillset_edit",
                                    "look_now", "fault_clear", "contact_set") \
                        or (m.get("cmd") == "stop" and self.flow.state == STARTING):  # take seconds: keep reading heartbeats meanwhile
                    t = asyncio.create_task(self.command(ws, m))
                    self.tasks.add(t)
                    t.add_done_callback(self.tasks.discard)
                else:
                    await self.command(ws, m)
        finally:
            self.clients.discard(ws)
            box = self.outboxes.pop(ws, None)
            if box is not None:
                box.close()
            self.feed.pages = len(self.clients)
            pid = self.page_ids.pop(ws, None)
            self.beats.pop(pid, None)
            if pid is not None:
                self.hbw.forget(pid, time.monotonic())
            await self.send_all(self.note(f"console disconnected ({len(self.clients)} open)", "warn"))
            if pid is not None and self.lease.drop(pid):  # released on disconnect: the next page to command takes it
                await self.emit("lease", holder=None, was=pid, by_page=pid, forced=False)
                await self.send_all(self.lease_msg())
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

    async def static(self, request: web.Request) -> web.StreamResponse:
        """three.js and the robot model: versioned names, so the browser keeps them for good."""
        name = request.match_info["name"]
        path = os.path.join(STATIC, name)
        if "/" in name or name.startswith(".") or not os.path.isfile(path):
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control": "public, max-age=31536000, immutable"})

    async def reply_wav(self, request: web.Request) -> web.StreamResponse:
        """A reply as the speaker played it ($ROPLAY_DATA/replies: hal_audio's debug copy)."""
        name = request.match_info["name"]
        path = os.path.join(self.data, "replies", name)
        if not __import__("re").match(r"^reply_[\d_]+\.wav$", name) or not os.path.isfile(path):
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control": "no-store"})

    async def sight_jpg(self, request: web.Request) -> web.StreamResponse:
        """A glance's frame, as the sight lane kept it ($ROPLAY_DATA/sight/<session>/<n>_<i>.jpg,
        roplay.orchestrator.sight): served from this console's own data folder for the Sight view."""
        d, name = request.match_info["dir"], request.match_info["name"]
        path = os.path.join(self.data, "sight", d, name)
        if not (__import__("re").match(r"^\d{8}_\d{6}$", d) and __import__("re").match(r"^\d{5}_\d\.jpg$", name)) \
                or not os.path.isfile(path):
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control": "public, max-age=86400"})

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


def make_app(log_path: str, llm: str, voice_args: str = VOICE_ARGS,
             start_pose: str = os.environ.get("ROPLAY_START_POSE", "default"), feed_cmd: str = FEED_CMD,
             data: str = os.environ.get("ROPLAY_DATA", "/data/roplay")) -> web.Application:
    c = Console(log_path, llm, voice_args=voice_args, start_pose=start_pose, feed_cmd=feed_cmd, data=data)
    app = web.Application()
    app.router.add_get("/", c.index)
    app.router.add_get("/runs", c.runs)
    app.router.add_get("/runs/{name}", c.run_file)
    app.router.add_get("/runs/{dir}/{name:.+}", c.run_file)
    app.router.add_get("/looks", c.looks)
    app.router.add_get("/looks/now", c.looking)
    app.router.add_get("/looks/{stamp}", c.look)
    app.router.add_get("/looks/{stamp}/marked.png", c.look_png)
    app.router.add_get("/ws", c.ws)
    app.router.add_get("/hb", c.hb_ws)
    app.router.add_get("/feed", c.feed_ws)
    app.router.add_get("/static/{name}", c.static)
    app.router.add_get("/replies/{name}", c.reply_wav)
    app.router.add_get("/sight/{dir}/{name}", c.sight_jpg)
    app.router.add_get("/ramp", c.ramp_h)
    app.router.add_post("/ramp/note", c.ramp_note)
    from roplay.runtime.g2.console import v3  # the world's data routes (/v3/*) and /next

    v3.install(app, c)
    from roplay.runtime.g2.console import browse  # the factory's jobs and the library: GET only, read models

    browse.install(app, c)
    from roplay.runtime.g2.console import bench  # the skill bench: twin runs as subprocesses, Play on robot

    bench.install(app, c, origin_ok)
    skillview.install(app)  # the persona x scenario skill sets (GET; edits are the skillset_edit command)
    navdesk.install(app, c)  # Places and the nav task: /nav/map, the lane's status to every page (M10)
    from roplay.runtime.g2.console import rallydesk  # the Rally layout: a stage's live status, its runs (M11, read only)

    rallydesk.install(app, c)
    from roplay.runtime.g2.console import runsdesk  # Runs: every saved run by day, one run's window + notes (M9, GET only)

    runsdesk.install(app, c, origin_ok)

    async def start(app):
        c.boot_gate()
        app["tasks"] = [asyncio.create_task(x()) for x in (c.gate_loop, c.health_loop, c.tail_loop, c.arm_loop,
                                                          c.navdesk.loop, c.rallydesk.loop)]

    async def stop(app):
        for t in app["tasks"]:
            t.cancel()
        c.factorydesk.close()  # (a factory run this console started stops with it)
        await c.feed.stop("console stopping")
        c.spine.close()

    async def close_clients(app):  # don't hold a restart for open pages (they reconnect)
        bye = json.dumps({"t": "bye", "why": "the console is stopping (a restart or a deploy on the Thor)"})
        for ws in list(c.clients):  # said first, so a page tells "restarting" from "gone" (r3 item 4)
            try:
                await asyncio.wait_for(ws.send_str(bye), 0.5)
            except Exception:  # noqa: BLE001 -- (a page already gone)
                pass
        for ws in list(c.clients) + [x.ws for x in c.feed.clients]:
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
    ap.add_argument("--llm", default=_model_spec("llm_chat").server)
    ap.add_argument("--voice-args", default=VOICE_ARGS, help="what Go live runs besides --persona/--scenario")
    ap.add_argument("--start-pose", default=os.environ.get("ROPLAY_START_POSE", "default"),
                    help="the home.py pose START needs and RESET drives to")
    ap.add_argument("--fake-feed", action="store_true", help="robot data from feed.py --fake (no GDK: the Mac)")
    ap.add_argument("--data", default=os.environ.get("ROPLAY_DATA", "/data/roplay"))
    ap.add_argument("--fake-voice", action="store_true",
                    help="with --fake-feed: a fake voice process walks Start session's steps (fake_voice.py; UI checks)")
    a = ap.parse_args(argv)
    if a.fake_voice and not a.fake_feed:
        ap.error("--fake-voice only with --fake-feed (never on a robot)")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [console] %(message)s")
    log.info("serving http://127.0.0.1:%d (tunnel: ssh -N -L %d:127.0.0.1:%d <thor>), log %s, gate %s",
             a.port, a.port, a.port, a.log, motion_gate.DIR)
    from roplay.runtime.g2.console.feedlink import fake_cmd

    if a.fake_feed:  # the guided clear and contact on / off against the fake robot too (vendor_faults.FakeVendor)
        faultdesk.fake_cmds()

    app = make_app(a.log, a.llm, a.voice_args, a.start_pose, fake_cmd() if a.fake_feed else FEED_CMD, a.data)
    if a.fake_voice:
        from roplay.runtime.g2.console import fake_voice

        fake_voice.install(app["console"], a.log)
    web.run_app(app, host="127.0.0.1", port=a.port, print=None, access_log=None,
                shutdown_timeout=2.0)


if __name__ == "__main__":
    main()
