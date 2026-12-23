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
import math  # noqa: F401
import os
import resource  # noqa: F401
import subprocess  # noqa: F401
import time
import urllib.request  # noqa: F401
from typing import Any, Dict, List, Optional, Tuple  # noqa: F401
from urllib.parse import urlsplit  # noqa: F401

from aiohttp import WSMsgType, web

from roplay.models import default as _model, spec as _model_spec  # noqa: F401 -- configs/models.yaml
from roplay.runtime.g2 import g2math, motion_gate  # noqa: F401
from roplay.runtime.g2.console import events, faultdesk, hbwatch
from roplay.runtime.g2.console import ramp as rampmod
from roplay.runtime.g2.console.outbox import Outbox
from roplay.runtime.g2.console import setup_tools as st
from roplay.runtime.g2.console import run_history, skillview, taskdesk, voicelog  # noqa: F401
from roplay.runtime.g2.console.flow import ERROR, READY, STARTING, VOICE_STEPS, Flow  # noqa: F401
from roplay.runtime.g2.console.feedlink import FEED_CMD, Client, FeedLink  # noqa: F401
from roplay.runtime.g2.voice import warm
from roplay.runtime.navigation.base_limits import CEILING as NAV_DEFAULT, SPEEDS as NAV_SPEEDS, Limits as NavLimits  # noqa: F401
from roplay.runtime.navigation import nav_link  # noqa: F401
from roplay.runtime.g2.console import factorydesk, navdesk

# The console was one 2,500-line file; it is split by concern into modules beside this one (no behaviour change):
#   common.py      constants and small free helpers        health.py      Health (the status line's data)
#   pages.py       pages, lease, the /hb and /feed sockets  loops.py       gate / arm / health loops, the log tail
#   setup_cmds.py  Setup: settings, poses, setup commands   session.py     Start session -> Ready -> Go -> end
#   homing.py      home.py / drive.py moves                 views.py       plain HTTP routes
#   looks.py       the eyes' looks, LOOK NOW                commands.py    the page's commands (START, STOP ...)
# Console below is those mixins plus its state (__init__); make_app wires the routes. Every name this module had
# before the split is still importable from here (tests, scripts and other branches use them): the block below,
# and the imports above marked `noqa: F401` (no longer used in this file, kept so `server.<name>` still resolves).
# A moved function reads module globals from ITS module: a test that swaps `server.X` reaches only code in this
# file. STATIC is swapped that way (tests/test_console_server.py), so STATIC and all that reads it stay here:
# bundle_id, model_name, and Console's server_id / index / ws / static.
from roplay.runtime.g2.console.common import (  # noqa: F401 -- re-exports (the old import path)
    ARM_SCENARIOS, ARM_SETS, BRAIN_NAMES, CONTACT_INFO, CPUS, DRIVE_CMD, EDGE_DIR, EDGE_LLM, ENDPOINTS, G2, HERE,
    HOME_CHECK_TIMEOUT_S, HOME_CMD, HOME_GO_TIMEOUT_S, HOME_SCENE_MAX_AGE_S, ID, LIVE_SH, LOCAL_HOSTS,
    LOOK_NOW_PHRASE, LOOK_NOW_TIMEOUT_S, NAV_MODES, NAV_SPEED_ENV, NEXT_PLAY, NEXT_SESSION, NOW, PAGE_QUIET_S,
    READY_PLANS, ROOT, SETTINGS, SETTING_INFO, SPEEDS, SPEED_SCENARIOS, START_TIMEOUT_S, VOICE_ARGS, file_tail,
    gate_msg, helper_may_beat, hold_path, log, origin_ok, personas, scenarios,
)
from roplay.runtime.g2.console.health import Health
from roplay.runtime.g2.console.pages import PagesMixin
from roplay.runtime.g2.console.loops import LoopsMixin
from roplay.runtime.g2.console.setup_cmds import SetupMixin
from roplay.runtime.g2.console.session import SessionMixin
from roplay.runtime.g2.console.homing import HomingMixin
from roplay.runtime.g2.console.views import ViewsMixin
from roplay.runtime.g2.console.looks import LooksMixin
from roplay.runtime.g2.console.commands import CommandsMixin
from roplay.runtime.g2.swallowed import swallowed

STATIC = os.path.join(HERE, "static")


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


def model_name() -> Optional[str]:
    """The baked robot model in static/ (scripts/console_model.py), for the 3D view."""
    try:
        return next((f for f in sorted(os.listdir(STATIC)) if f.startswith("g2_model-") and f.endswith(".json")), None)
    except OSError:
        return None


# ---------------------------------------------------------------- the app
class Console(PagesMixin, LoopsMixin, SetupMixin, SessionMixin, HomingMixin, ViewsMixin, LooksMixin, CommandsMixin):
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

    def server_id(self) -> Dict[str, Any]:
        """Which console this is (r3 item 4): its boot (the event spine's start: a page tells a restart), and the app
        bundle it serves (a page from before a deploy tells it is old)."""
        return {"boot": self.spine.boot, "bundle": bundle_id()}

    async def index(self, request: web.Request) -> web.StreamResponse:
        """The console page at / (console_app/ built into static/next.html; also at /next for old links). One
        console since 12-09: v2 and v3 are gone."""
        path = os.path.join(STATIC, "next.html")
        if not os.path.isfile(path):
            return web.Response(status=404, text="console not built: cd console_app && npm install && npm run build")
        return web.FileResponse(path, headers={"Cache-Control": "no-store"})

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
        except Exception as swx:  # noqa: BLE001 -- (arm_loop sends it again within a second)
            swallowed("console: arm status for a new page", swx, logger="roplay.console")
        for view in (self.navdesk and self.navdesk.view, self.rallydesk and self.rallydesk.view, self.factorydesk.msg):
            if view is None:  # (each desk's own loop sends it again)
                continue
            try:
                await self.post(ws, json.dumps(view()))
            except Exception as swx:  # noqa: BLE001 -- (the desk's own loop sends it again)
                swallowed("console: desk view for a new page", swx, logger="roplay.console")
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

    async def static(self, request: web.Request) -> web.StreamResponse:
        """three.js and the robot model: versioned names, so the browser keeps them for good."""
        name = request.match_info["name"]
        path = os.path.join(STATIC, name)
        if "/" in name or name.startswith(".") or not os.path.isfile(path):
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control": "public, max-age=31536000, immutable"})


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
