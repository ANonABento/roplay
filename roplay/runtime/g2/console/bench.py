"""The console's skill bench: twin rehearsals of one registered skill on demand, and its one robot path.

    GET  /bench/skills                 every registered skill the bench reads, the one skill list (entries), the
                                       scenes and start poses, the speed slider's scale
    GET  /bench/skill/{id}             one skill: its declared parameters and, for a gesture, its speed per class
    GET  /bench/tape/{id}              a gesture's saved tape as frames (no twin: what the gate checked)
    POST /bench/runs                   {"mode": "run" | "scene", "spec": RunSpec, "replace": bool} -> {"id", "cached"}:
                                       one twin run. A finished run of the same spec on the same manifest bytes is
                                       answered from memory (cached). One at a time, no sweeps: 409 while another
                                       runs, unless `replace` (the page's settings moved on: the old run is ended)
    GET  /bench/runs/{id}?from=N       its state, its scene, its frames from N on (they come as the twin runs), result
    POST /bench/runs/{id}/stop         end it
    GET  /bench/play/{id}              may that rehearsed run be played on the robot now: every check, ok or why not
    GET  /bench/status                 the status matrix (plan M6): per skill, its newest finished rehearsal (verdict, speed,
                                       from where, age) and its last robot play

**Rehearsals persist** (plan M6, user Q25): a finished run is written to $ROPLAY_DATA/bench/runs/ (<id>.json: the run
without its frames; <id>.frames.json: its scene and frames) and read back when the console starts, so "rehearsed" and
the page's cache survive a restart. A run still counts only for the same spec on the same manifest bytes, and Play's
`rehearsed` check still wants it at most REHEARSAL_MAX_AGE_S old. The newest KEEP_DISK are kept. Robot plays are
appended to $ROPLAY_DATA/bench/plays.jsonl (the matrix's "last play").

Every twin run and catalog read is a subprocess (`python -m roplay.factory.bench.run`, roplay/factory/bench): no
MuJoCo, no planner and no heavy import in this process, whose event loop reads the safety socket's heartbeats.

**Play on robot** is a command on the safety socket ({"cmd": "skill_play", "run": id, "spec": {...}}), handled the
way the console's other real move (DRIVE, server.py) is: only from START with nothing running and no live session
holding the robot, the gate opened for this one move (PAUSE, STOP and the dead-man act on it like on any task) and
closed to START after; a failure we do not understand leaves it STOPPED. Before that it asks (`checks`):

    rehearsed     a finished twin run of exactly this spec (same skill, scene, start, params, obstacles, time scale),
                  on the same manifest bytes, at most REHEARSAL_MAX_AGE_S old
    passed        that run did the skill whole: no refusal, no contact, no clearance violation, no guard refusal
    robot caps    it was rehearsed at or under the speed the robot runs at now (`speed_now`: the console's speed
                  setting, near or operator, roplay.robot.speed_policy; the joint cap and the link-point limit from
                  the profile): never faster
    from here     it started where the robot is: the start "robot" (the live joints the page sent) or the joints at a
                  look; the player itself refuses when the robot has moved since (roplay.runtime.g2.gesture_player)
    cleared       the manifest says real_ok for this embodiment now (a person cleared it: skill_clear), and when the
                  clearance was given here (the ledger), at a speed at least this rehearsal's
    player        a robot skill player is configured ($ROPLAY_SKILL_CMD: roplay/runtime/g2/gesture_play.sh) and
                  this is a gesture with a recorded plan (the player plays gestures only)
    dead-man      a fresh heartbeat from a console page (motion_gate.deadman, strict)
    gate          START, nothing running, nobody holding the robot

The player is run as `$ROPLAY_SKILL_CMD <manifest> <skill> <record.json>` (bash, like home.py / drive.py), with
ROPLAY_OPERATOR_ONLY=1 when the console's speed is "operator", and its last line is `RESULT {json}`. The record holds
the spec, the rehearsal's result and its commanded plan. While it plays, its progress file (gesture_player.PROGRESS_FILE
on the gate's tmpfs) is forwarded to the pages as {"t": "skill_progress", ...}: the view shows the real arm from the
live joint feed with the rehearsal posed as a ghost at the plan's time.

**Clearing a skill for the robot** ({"cmd": "skill_clear", "run": id, "spec": {...}, "who": name, "ok": true|false}):
after watching a passing twin run of it, a person sets the manifest's real_ok for this embodiment (or takes it back).
Logged in the manifest's note and in $ROPLAY_DATA/bench/clearances.jsonl: who, when, at what speed (the run's), the
run, the manifest's bytes before and after. The bench's runs of the same bytes carry over (only real_ok changed).
"""

from __future__ import annotations

import asyncio
import collections
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import uuid
from typing import Any, Callable, Dict, List, Optional

from aiohttp import web

from roplay.runtime.g2 import motion_gate

BENCH = "/bench"
NO_STORE = {"Cache-Control": "no-store"}
RUNNER = ("-m", "roplay.factory.bench.run")
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
QUERY_TIMEOUT_S = 60.0  # a catalog read
RUN_TIMEOUT_S = 900.0  # a twin run's wall time (a planner pick measured ~100 s on this Mac, 12-10)
KEEP_RUNS = 12  # finished runs kept in memory, the page's cache (their frames: ~1 MB for a 100 s gesture)
KEEP_TAPES = 32  # saved tapes kept in memory (frames of a stored tape: ~0.1-1 MB)
REPLACE_WAIT_S = 10.0  # a replaced run's process is killed; this long at most for it to be gone
REHEARSAL_MAX_AGE_S = 900.0  # a rehearsal older than this is not "first": rehearse again
MAX_BODY = 1 << 16  # a run request's JSON
SKILL_CMD_ENV = "ROPLAY_SKILL_CMD"
PLAY_TIMEOUT_MARGIN_S = 60.0  # the player's wall limit: twice the rehearsed run, plus this
NEAR = "near"  # the speed class a robot enforces today (roplay.factory.gesture.speeds.NEAR)
PLAY = "skill_play"
CLEAR = "skill_clear"
PROGRESS = "skill_progress"
CLEARANCES = "clearances.jsonl"  # $ROPLAY_DATA/bench/: every clearance given or taken back here
WHO_MAX = 40  # characters of the name a clearance is logged under
FROM_HERE = ("robot", "look")  # spec.LIVE, spec.AT_LOOK: the starts that are where the robot stood
OPERATOR_ENV = "ROPLAY_OPERATOR_ONLY"  # (roplay.robot.speed_policy.OPERATOR_ENV) the player's speed, as a session's
STORE = "runs"  # $ROPLAY_DATA/bench/runs/: finished runs (module doc)
KEEP_DISK = 48  # finished runs kept on disk (a 100 s gesture's frames ~1 MB: ~50 MB at most)
PLAYS = "plays.jsonl"  # $ROPLAY_DATA/bench/: one line per robot play
META_KEYS = ("id", "mode", "spec", "key", "file", "digest", "state", "progress", "result", "error", "started", "ended", "plan")


class Run:
    """One subprocess run and what it has said so far."""

    def __init__(self, mode: str, spec: Dict[str, Any]):
        self.id = uuid.uuid4().hex[:12]
        self.mode, self.spec = mode, spec
        self.key: Optional[str] = None
        self.file: Optional[str] = None
        self.digest: Optional[str] = None
        self.state = "running"
        self.scene: Optional[Dict[str, Any]] = None
        self.frames: Dict[str, list] = {"time": [], "q": [], "base": [], "b": []}
        self.progress: Dict[str, Any] = {}
        self.result: Optional[Dict[str, Any]] = None
        self.error: Optional[str] = None
        self.started, self.ended = time.time(), None
        self.proc: Optional[asyncio.subprocess.Process] = None
        self.plan: Optional[Dict[str, Any]] = None  # a gesture's commanded ticks (run.py plan_of): the player's, not the page's
        self.frames_file: Optional[str] = None  # a run read back from disk: its scene and frames, read on first view

    def meta(self) -> Dict[str, Any]:
        """The run as it is kept on disk, without its scene and frames."""
        return {k: getattr(self, k) for k in META_KEYS}

    @classmethod
    def from_disk(cls, meta: Dict[str, Any], frames_file: str) -> "Run":
        r = cls(str(meta.get("mode") or "run"), meta.get("spec") or {})
        for k in META_KEYS:
            if k in meta:
                setattr(r, k, meta[k])
        r.frames_file = frames_file
        return r

    def load_frames(self) -> None:
        """A run read back from disk: its scene and frames (a file read: off the event loop)."""
        if self.frames_file is None:
            return
        try:
            with open(self.frames_file) as f:
                d = json.load(f)
            self.scene, self.frames = d.get("scene"), {k: d.get("frames", {}).get(k) or [] for k in self.frames}
        except (OSError, ValueError):
            self.error = self.error or "its frames on disk could not be read"
        self.frames_file = None

    def take(self, msg: Dict[str, Any]) -> None:
        t = msg.get("t")
        if t == "plan":
            self.plan = {k: v for k, v in msg.items() if k != "t"}
        elif t == "key":
            self.key, self.file, self.digest = msg.get("key"), msg.get("file"), msg.get("digest")
        elif t == "scene":
            self.scene = msg
        elif t == "frames":
            for k in self.frames:
                self.frames[k].extend(msg.get(k) or [])
        elif t == "progress":
            self.progress = {k: msg.get(k) for k in ("sim_s", "doing")}
        elif t == "result":
            self.result = msg
        elif t == "error":
            self.error = self.error or str(msg.get("why"))

    def view(self, since: int) -> Dict[str, Any]:
        n = len(self.frames["time"])
        since = max(0, min(int(since), n))
        return {"id": self.id, "mode": self.mode, "spec": self.spec, "key": self.key, "state": self.state,
                "progress": self.progress, "error": self.error, "result": self.result,
                "scene": self.scene if since == 0 else None, "started": self.started, "ended": self.ended,
                "frames": {"from": since, "n": n, **{k: v[since:] for k, v in self.frames.items()}}}


def _canon(spec: Any) -> str:
    return json.dumps(spec, sort_keys=True, separators=(",", ":"))


def clearance_required() -> bool:
    """Does a gesture need a person's clear (real_ok) to play on the robot (robot_play.yaml require_clearance)."""
    from roplay.runtime.g2.gesture_player import load_config

    return bool(load_config().get("require_clearance", True))


def normal_spec(spec: Any) -> Optional[Dict[str, Any]]:
    """A spec as a run keeps it (every field, defaults filled in), or None when it is not one."""
    from pydantic import ValidationError

    from roplay.factory.bench.spec import RunSpec

    try:
        return RunSpec.model_validate(spec).model_dump(mode="json") if isinstance(spec, dict) else None
    except ValidationError:
        return None


_CAP: Dict[str, Any] = {}  # the profile file's (path, mtime, size) -> the profile, its NEAR cap


def _profile_now() -> Dict[str, Any]:
    """The robot's profile and its NEAR cap, read again only when the profile file changes (12-11: a pydantic load of
    the whole profile per bench check / play, 8 ms warm, 94 ms cold on the Mac, on the console's event loop)."""
    from roplay.embodiment.profile import ROBOT_CONFIG_DIR, load_profile
    from roplay.factory.planner.skill import PROFILE
    from roplay.robot.speed_policy import near_cap

    f = ROBOT_CONFIG_DIR / f"{PROFILE}.yaml"
    try:
        st = f.stat()
        key = (str(f), st.st_mtime_ns, st.st_size)
    except OSError:
        key = None
    if key is None or _CAP.get("key") != key:
        _CAP.clear()
        P = load_profile(PROFILE)
        _CAP.update(key=key, cap=float(near_cap(P)), profile=P)
    return _CAP


def robot_cap() -> float:
    """The NEAR cap (rad/s): the speed measured safe with people near (the profile's)."""
    return _profile_now()["cap"]


def speed_now(mode: str) -> Dict[str, Any]:
    """What the robot runs at in the console's speed setting (`mode`: near | operator): {mode, cap_rad_s, link_m_s},
    every number from the profile (roplay.runtime.g2.gesture_player.speed_for_mode, roplay.robot.speed_policy)."""
    from roplay.runtime.g2.gesture_player import speed_for_mode

    return speed_for_mode(_profile_now()["profile"], mode)


_REAL_OK: Dict[str, Any] = {}  # manifest path -> ((mtime, size), its real_ok for the embodiment, or None)


def manifest_real_ok(path: Optional[str]) -> Optional[bool]:
    """The manifest file's real_ok for the bench's embodiment now (None: not a manifest that loads). Read again only
    when the file changes."""
    from roplay.factory.planner.skill import PROFILE

    try:
        st = os.stat(str(path))
    except (OSError, TypeError):
        return None
    key = (st.st_mtime_ns, st.st_size)
    hit = _REAL_OK.get(str(path))
    if hit is not None and hit[0] == key:
        return hit[1]
    try:
        import yaml

        from roplay.skills.manifest import parse_manifest

        ver = parse_manifest(yaml.safe_load(open(str(path)).read()), str(path)).verified_on(PROFILE)
        val: Optional[bool] = bool(ver and ver.real_ok)
    except Exception:  # noqa: BLE001 -- not a manifest that loads: say nothing about it
        val = None
    _REAL_OK[str(path)] = (key, val)
    return val


def file_digest(path: Optional[str]) -> Optional[str]:
    """The manifest file's bytes, hashed as the bench's catalog does (roplay.factory.bench.catalog._row)."""
    try:
        with open(str(path), "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:16]
    except (OSError, TypeError):
        return None


class Bench:
    def __init__(self, console: Any, origin_ok: Optional[Callable[[Optional[str], Optional[str]], bool]] = None):
        self.c = console
        self.origin_ok = origin_ok or (lambda origin, host: True)
        self.runs: "collections.OrderedDict[str, Run]" = collections.OrderedDict()
        self.tapes: "collections.OrderedDict[str, Dict[str, Any]]" = collections.OrderedDict()
        self.skill_cmd = os.environ.get(SKILL_CMD_ENV, "").strip()
        self._query: Optional[asyncio.Lock] = None
        self.last_play: Optional[Dict[str, Any]] = None
        self.plays: Dict[str, Dict[str, Any]] = {}  # skill name -> its last robot play (plays.jsonl)
        self.load_disk()

    # --- what persists (module doc) -----------------------------------------------------------------------------
    def store(self) -> Optional[str]:
        """Where finished runs are kept; None for a console with no data folder (nothing persists, nothing is read)."""
        data = getattr(self.c, "data", None)
        return os.path.join(str(data), "bench", STORE) if isinstance(data, str) and data else None

    def load_disk(self) -> None:
        """The newest KEEP_RUNS finished runs (their frames stay on disk until viewed) and every skill's last play.
        Once, when the console starts (before it serves)."""
        d = self.store()
        if d is None:
            return
        metas = []
        try:
            names = [n for n in os.listdir(d) if n.endswith(".json") and not n.endswith(".frames.json")]
        except OSError:
            names = []
        for n in names:
            try:
                with open(os.path.join(d, n)) as f:
                    m = json.load(f)
            except (OSError, ValueError):
                continue
            if isinstance(m, dict) and m.get("state") == "done" and m.get("id"):
                metas.append(m)
        for m in sorted(metas, key=lambda m: m.get("ended") or 0)[-KEEP_RUNS:]:
            self.runs[m["id"]] = Run.from_disk(m, os.path.join(d, f"{m['id']}.frames.json"))
        try:
            with open(os.path.join(os.path.dirname(d), PLAYS)) as f:
                for ln in f:
                    try:
                        e = json.loads(ln)
                    except ValueError:
                        continue
                    if isinstance(e, dict) and e.get("skill"):
                        self.plays[str(e["skill"])] = e
        except OSError:
            pass
        if self.plays:
            self.last_play = max(self.plays.values(), key=lambda e: e.get("at") or 0)

    @staticmethod
    def _write(path: str, data: Any) -> None:
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, separators=(",", ":"), default=str)
        os.replace(tmp, path)

    def save_run(self, run: Run, frames: bool = True) -> None:
        """A finished run to disk (a file write: off the event loop), the oldest past KEEP_DISK removed."""
        d = self.store()
        if d is None:
            return
        try:
            os.makedirs(d, exist_ok=True)
            if frames:
                self._write(os.path.join(d, f"{run.id}.frames.json"), {"scene": run.scene, "frames": run.frames})
            self._write(os.path.join(d, f"{run.id}.json"), run.meta())
            metas = sorted((os.path.getmtime(os.path.join(d, n)), n[:-5]) for n in os.listdir(d)
                           if n.endswith(".json") and not n.endswith(".frames.json") and n[:-5] != run.id)
            for _, rid in metas[:max(0, len(metas) + 1 - KEEP_DISK)]:  # (+1: the run just saved always stays)
                for suffix in (".json", ".frames.json"):
                    try:
                        os.unlink(os.path.join(d, rid + suffix))
                    except OSError:
                        pass
        except OSError as e:
            import logging

            logging.getLogger("roplay.console").warning("bench run %s not saved: %r", run.id, e)

    def save_play(self, entry: Dict[str, Any]) -> None:
        if self.store() is None:
            return
        try:
            path = os.path.join(os.path.dirname(self.store()), PLAYS)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "a") as f:
                f.write(json.dumps(entry, default=str) + "\n")
        except OSError:
            pass

    # --- subprocesses ---------------------------------------------------------------------------------------
    async def _spawn(self) -> asyncio.subprocess.Process:
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [ROOT, os.environ.get("PYTHONPATH")])),
               "ROPLAY_REHEARSAL_PAR": "0"}
        return await asyncio.create_subprocess_exec(sys.executable, *RUNNER, stdin=asyncio.subprocess.PIPE,
                                                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
                                                    cwd=ROOT, env=env, limit=1 << 26)

    async def _lines(self, proc: asyncio.subprocess.Process, req: Dict[str, Any], take: Callable[[Dict[str, Any]], None],
                     timeout: float) -> None:
        async def exchange() -> None:
            proc.stdin.write(json.dumps(req).encode())
            await proc.stdin.drain()
            proc.stdin.close()
            while line := await proc.stdout.readline():
                try:
                    take(json.loads(line))
                except ValueError:
                    continue
            await proc.wait()

        completed = False
        try:
            await asyncio.wait_for(exchange(), timeout)
            completed = True
        except asyncio.TimeoutError:
            take({"t": "error", "why": f"the bench run took over {timeout:.0f} s and was ended"})
        except OSError as exc:
            why = str(exc) or type(exc).__name__
            take({"t": "error", "why": f"the bench runner's I/O failed: {why}"})
        finally:
            if not completed:
                await self._kill_and_reap(proc)

    @staticmethod
    async def _kill_and_reap(proc: asyncio.subprocess.Process) -> None:
        proc.stdin.close()
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass  # the child exited before the loop received its return code
        # Stalled readers can leave the pipe paused. Drain it before waiting for the transport to finish.
        try:
            while await proc.stdout.read(1 << 16):
                pass
        except OSError:
            pass  # a failed stdout pipe has already disconnected
        finally:
            await proc.wait()

    async def query(self, req: Dict[str, Any]) -> Dict[str, Any]:
        """A catalog read (one at a time): the result, or HTTP 404 / 500 with the runner's words."""
        if self._query is None:
            self._query = asyncio.Lock()
        out: Dict[str, Any] = {}
        async with self._query:
            proc = await self._spawn()
            await self._lines(proc, req, lambda m: out.update(m) if m.get("t") in ("result", "error") else None,
                              QUERY_TIMEOUT_S)
        if out.get("t") != "result":
            why = str(out.get("why") or "the bench's catalog read gave nothing")
            raise (web.HTTPNotFound if why.startswith("no skill") else web.HTTPInternalServerError)(text=why)
        return out

    def running(self) -> Optional[Run]:
        return next((r for r in self.runs.values() if r.state == "running"), None)

    async def start(self, mode: str, spec: Dict[str, Any]) -> Run:
        run = Run(mode, spec)
        # Reserve the slot before awaiting spawn so concurrent requests see it as busy.
        self.runs[run.id] = run
        try:
            run.proc = await self._spawn()
        finally:
            if run.proc is None:
                run.state = "error"  # wake a concurrent replacement waiting in end()
                self.runs.pop(run.id, None)
        while len(self.runs) > KEEP_RUNS:
            old = next(iter(self.runs))
            if self.runs[old].state == "running":
                break
            self.runs.pop(old)

        async def go() -> None:
            try:
                await self._lines(run.proc, {"mode": mode, "spec": spec, "data": self.c.data}, run.take, RUN_TIMEOUT_S)
            except asyncio.CancelledError:
                run.error = run.error or "the bench run was cancelled"
                raise
            finally:
                run.state = "done" if run.result is not None and run.error is None else "error"
                if run.state == "error" and not run.error:
                    run.error = f"the bench run ended without a result (exit {run.proc.returncode})"
                run.ended = time.time()
            if run.state == "done":  # kept on disk: it survives a console restart (module doc)
                await asyncio.get_running_loop().run_in_executor(None, self.save_run, run)

        t = asyncio.create_task(go())
        self.c.tasks.add(t)
        t.add_done_callback(self.c.tasks.discard)
        return run

    # --- routes -------------------------------------------------------------------------------------------------
    @staticmethod
    def _json(data: Any, status: int = 200) -> web.Response:
        return web.Response(text=json.dumps(data, separators=(",", ":"), default=str), status=status,
                            content_type="application/json", headers=NO_STORE)

    def _origin(self, request: web.Request) -> None:
        if not self.origin_ok(request.headers.get("Origin"), request.headers.get("Host")):
            raise web.HTTPForbidden(text="console: other origins may not start a bench run")

    def mode(self) -> str:
        """The console's speed setting for the real arm (server.SPEEDS: operator | near; near when it has none)."""
        m = (getattr(self.c, "settings", None) or {}).get("speed") or NEAR
        return m if m in ("operator", NEAR) else NEAR

    def speed_fits(self, run: Optional[Run], use: Dict[str, Any]) -> Optional[str]:
        """Why `run` was rehearsed too fast for the robot now (gesture_player.speed_fits), else None. A rehearsal in
        the class vendor_limits fits in operator mode while robot_play.yaml allows the vendor's limits: the player
        reads the interlock (the vendor's contact detection) at play and, when it is off, plays under the operator
        caps, which refuse a plan this fast before it moves. The console can't read the detection (no GDK here)."""
        from roplay.factory.gesture.speeds import VENDOR_LIMITS
        from roplay.runtime.g2.gesture_player import load_config, speed_fits

        rs = (run.spec or {}) if run is not None else {}
        if rs.get("speed_class") == VENDOR_LIMITS and use.get("mode") == "operator" \
                and load_config().get("vendor_limits"):
            return None
        return speed_fits(self.run_speed(run, as_tuple=True), use)

    def vendor_spec(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        """A Library run asked above the evidence ceiling in operator mode is a run at the vendor's per-joint limits.
        The slider's "robot" mark is the operator top speed, which is the vendor's top (4.7 rad/s) since the
        vendor-limits merge. One uniform 4.7 would exceed the torso's 1.21 and the head's 2.5, and RunSpec refuses it
        (robot 12-12: "speed_rad_s Input should be less than or equal to 2"). So the run is rehearsed in the class
        vendor_limits, each joint at its own vendor limit. Whether it may PLAY at those limits stays the player's
        interlock, read at play time (gesture_player.vendor_use)."""
        from roplay.embodiment.profile import HARD_CEILING_RAD_S
        from roplay.factory.gesture.speeds import VENDOR_LIMITS

        v = spec.get("speed_rad_s") if isinstance(spec, dict) else None
        if v is None or float(v) <= HARD_CEILING_RAD_S or self.mode() != "operator":
            return spec
        return {**spec, "speed_class": VENDOR_LIMITS, "speed_rad_s": None}

    async def skills_h(self, request: web.Request) -> web.StreamResponse:
        res = await self.query({"mode": "skills", "data": self.c.data})
        use = speed_now(self.mode())
        # the slider's "safe on the robot" mark: the speed the robot runs at in the console's setting now
        speed = {**res["speed"], "robot": use["cap_rad_s"], "mode": use["mode"], "link_m_s": use["link_m_s"],
                 "near": res["speed"].get("robot")}
        return self._json({"skills": res["skills"], "entries": res["entries"], "scenes": res["scenes"],
                           "speed": speed, "player": bool(self.skill_cmd)})

    async def skill_h(self, request: web.Request) -> web.StreamResponse:
        res = await self.query({"mode": "skill", "id": request.match_info["id"]})
        return self._json(res["skill"])

    async def tape_h(self, request: web.Request) -> web.StreamResponse:
        """A gesture's saved tape (catalog.tape), kept while its manifest's bytes stay the same."""
        sid = request.match_info["id"]
        hit = self.tapes.get(sid)
        if hit is None or file_digest(hit.get("file")) != hit.get("digest"):
            hit = (await self.query({"mode": "tape", "id": sid}))["tape"]
            self.tapes[sid] = hit
            self.tapes.move_to_end(sid)
            while len(self.tapes) > KEEP_TAPES:
                self.tapes.popitem(last=False)
        return self._json(hit)

    def cached(self, mode: str, spec: Dict[str, Any]) -> Optional[Run]:
        """A finished run of exactly this spec whose manifest's bytes have not changed since (the page's cache)."""
        key = _canon(spec)
        return next((r for r in reversed(self.runs.values()) if r.mode == mode and r.state == "done"
                     and _canon(r.spec) == key and r.file and file_digest(r.file) == r.digest), None)

    async def end(self, run: Run, why: str) -> None:
        """End a running run and wait (at most REPLACE_WAIT_S) until it is no longer running."""
        if run.proc is not None and run.proc.returncode is None:
            run.proc.kill()
            run.error = why
        t0 = time.monotonic()
        while run.state == "running" and time.monotonic() - t0 < REPLACE_WAIT_S:
            await asyncio.sleep(0.05)

    async def start_h(self, request: web.Request) -> web.StreamResponse:
        from pydantic import ValidationError

        from roplay.factory.bench.spec import RunSpec

        self._origin(request)
        if (request.content_length or 0) > MAX_BODY:
            raise web.HTTPRequestEntityTooLarge(max_size=MAX_BODY, actual_size=request.content_length or 0)
        try:
            body = await request.json()
            mode = body.get("mode", "run")
            spec = RunSpec.model_validate(self.vendor_spec(body.get("spec") or {})).model_dump(mode="json")
        except (ValueError, AttributeError, ValidationError) as e:
            return self._json({"error": str(e)[:600]}, 422)
        if mode not in ("run", "scene"):
            return self._json({"error": "mode is run or scene"}, 422)
        if (hit := self.cached(mode, spec)) is not None:
            return self._json({"id": hit.id, "cached": True})
        if (busy := self.running()) is not None:
            if not body.get("replace"):
                return self._json({"error": "another bench run is running: one at a time", "busy": busy.id}, 409)
            await self.end(busy, "replaced: the page's settings changed")
            if self.running() is not None:
                return self._json({"error": "the run it replaces has not ended yet", "busy": busy.id}, 409)
        try:
            run = await self.start(mode, spec)
        except OSError as exc:
            return self._json({"error": f"the bench runner could not start: {exc}"}, 500)
        return self._json({"id": run.id, "cached": False})

    def _run(self, request: web.Request) -> Run:
        run = self.runs.get(request.match_info["id"])
        if run is None:
            raise web.HTTPNotFound(text="no such bench run (a console restart forgets them)")
        return run

    async def run_h(self, request: web.Request) -> web.StreamResponse:
        try:
            since = int(request.query.get("from", "0"))
        except ValueError:
            since = 0
        run = self._run(request)
        if run.frames_file is not None:  # read back from disk: its frames on first view, off the loop
            await asyncio.get_running_loop().run_in_executor(None, run.load_frames)
        return self._json(run.view(since))

    def status(self) -> Dict[str, Any]:
        """The status matrix's data (plan M6): per skill (its spec's id), the newest finished rehearsal and the last
        robot play; ages from `now` (the page shows freshness apart from pass / fail)."""
        out: Dict[str, Dict[str, Any]] = {}
        for r in sorted((r for r in self.runs.values() if r.mode == "run" and r.state == "done"), key=lambda r: r.ended or 0):
            res, sp = r.result or {}, r.spec or {}
            out.setdefault(str(sp.get("skill")), {})["rehearsal"] = {
                "id": r.id, "verdict": res.get("verdict"), "ran": bool(res.get("ran")), "ended": r.ended,
                "name": res.get("name"), "speed_rad_s": self.run_speed(r), "speed_class": sp.get("speed_class"),
                "from_here": sp.get("start") in FROM_HERE, "scene": sp.get("scene"),
                "manifest_same": file_digest(r.file) == r.digest}
        plays = {}
        for name, e in self.plays.items():
            plays[name] = {k: e.get(k) for k in ("ok", "why", "at", "speed_mode", "key")}
        return {"skills": out, "plays": plays, "now": time.time(), "max_age_s": REHEARSAL_MAX_AGE_S}

    async def status_h(self, request: web.Request) -> web.StreamResponse:
        return self._json(await asyncio.get_running_loop().run_in_executor(None, self.status))

    async def stop_h(self, request: web.Request) -> web.StreamResponse:
        self._origin(request)
        run = self._run(request)
        if run.state == "running" and run.proc is not None and run.proc.returncode is None:
            run.proc.kill()
            run.error = "stopped from the page"
        return self._json({"id": run.id, "state": run.state})

    async def play_h(self, request: web.Request) -> web.StreamResponse:
        run = self.runs.get(request.match_info["id"])
        checks = self.checks(run, run.spec if run else None)
        return self._json({"checks": checks, "ok": all(c["ok"] for c in checks), "last": self.last_play,
                           "speed": speed_now(self.mode()), "rehearsed": self.run_speed(run),
                           "clearance": self.clearance(run.file) if run is not None else None,
                           "real_ok": manifest_real_ok(run.file) if run is not None else None})

    def install(self, app: web.Application) -> None:
        app.router.add_get(f"{BENCH}/skills", self.skills_h)
        app.router.add_get(f"{BENCH}/skill/{{id:.+}}", self.skill_h)
        app.router.add_get(f"{BENCH}/tape/{{id:.+}}", self.tape_h)
        app.router.add_post(f"{BENCH}/runs", self.start_h)
        app.router.add_get(f"{BENCH}/runs/{{id}}", self.run_h)
        app.router.add_post(f"{BENCH}/runs/{{id}}/stop", self.stop_h)
        app.router.add_get(f"{BENCH}/play/{{id}}", self.play_h)
        app.router.add_get(f"{BENCH}/status", self.status_h)

    # --- the robot path -----------------------------------------------------------------------------------------
    def checks(self, run: Optional[Run], spec: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Every condition for playing `run` on the robot (module doc), each {"name", "ok", "why"}."""
        res = (run.result or {}) if run is not None else {}
        out: List[Dict[str, Any]] = []

        def check(name: str, ok: bool, why: str) -> None:
            out.append({"name": name, "ok": bool(ok), "why": "" if ok else why})

        done = run is not None and run.mode == "run" and run.state == "done"
        age = time.time() - (run.ended or 0) if run is not None and run.ended else math.inf
        check("rehearsed", done and spec is not None and _canon(spec) == _canon(run.spec) and age <= REHEARSAL_MAX_AGE_S
              and file_digest(run.file) == run.digest,
              "no finished twin rehearsal of exactly this run" if not done else
              "the settings differ from the rehearsal's" if spec is None or _canon(spec) != _canon(run.spec) else
              f"the rehearsal is {age / 60:.0f} min old (at most {REHEARSAL_MAX_AGE_S / 60:.0f}): rehearse again"
              if age > REHEARSAL_MAX_AGE_S else "the skill's manifest changed since the rehearsal: rehearse again")
        check("passed", done and res.get("verdict") == "pass" and bool(res.get("ran")),
              f"the rehearsal did not pass: {res.get('verdict') or (run.error if run else None) or 'none'}"
              + (f" ({res.get('say')})" if res.get("say") else ""))
        timing = res.get("timing") or {}
        rs = (run.spec or {}) if run is not None else {}
        use = speed_now(self.mode())
        if res.get("kind") == "action":  # the planner times its own path under the robot's NEAR caps
            fits = None if timing.get("robot_caps") else "the planner's run was not timed under the robot's caps"
        else:
            fits = self.speed_fits(run, use)
        check("robot caps", done and not timing.get("over") and fits is None,
              f"over the robot's caps: {', '.join(timing['over'])}" if timing.get("over") else str(fits))
        gesture = res.get("kind", "gesture") == "gesture"
        check("from here", not gesture or rs.get("start") in FROM_HERE,
              "rehearsed from a made-up start pose: choose Start: where the robot is (its live joints), then it plays "
              "from there")
        real_ok = manifest_real_ok(run.file) if run is not None else None
        if real_ok is None:
            real_ok = bool(res.get("real_ok"))
        cl = self.clearance(run.file) if run is not None else None
        v = self.run_speed(run)
        under = cl is None or not cl.get("ok") or v is None or float(v) <= float(cl.get("speed_rad_s") or 0.0) + 1e-9
        if not clearance_required():  # (user 12-12: the clear step removed; robot_play.yaml require_clearance)
            real_ok, under = True, True
        check("cleared", real_ok and under,
              "the skill is not cleared for the real robot (its manifest's real_ok is false: a person clears it after "
              "watching it in the twin)" if not real_ok else "" if under else
              f"cleared by {cl.get('who')} up to {cl.get('speed_rad_s')} rad/s only: this rehearsal is at {v:g}")
        has_plan = run is not None and bool(run.plan) and gesture
        check("player", bool(self.skill_cmd) and has_plan,
              f"no robot skill player on this console (${SKILL_CMD_ENV}: roplay/runtime/g2/gesture_play.sh)"
              if not self.skill_cmd else "the robot player plays gestures with a recorded plan: rehearse again"
              if gesture else "the robot player plays gestures only")
        dm = motion_gate.deadman(strict=True)
        check("dead-man", dm is None, str(dm))
        g = motion_gate.state()
        busy = (self.c.homing and f"busy: {self.c.homing}") or (motion_gate.activity() and f"{motion_gate.activity()} is running") \
            or (motion_gate.owner() and f"{motion_gate.owner()} holds the robot: END SESSION first") \
            or (self.c.busy and f"session {self.c.busy}")
        check("gate", bool(g and g[0] == "start") and not busy,
              busy or ("a task is running" if not g else "STOPPED: RESET first" if g[0] == "stop" else "PAUSED"
                       if g[0] == "pause" else "not at START"))
        return out

    def run_speed(self, run: Optional[Run], as_tuple: bool = False):
        """The joint speed (rad/s) a run was rehearsed at (as_tuple: with its link-point limit), from its spec and the
        profile (gesture_player.rehearsed_speed); None for none."""
        from roplay.runtime.g2.gesture_player import rehearsed_speed

        rs = (run.spec or {}) if run is not None else {}
        got = rehearsed_speed(_profile_now()["profile"], rs.get("speed_class"), rs.get("speed_rad_s")) \
            if run is not None else (None, None)
        return got if as_tuple else got[0]

    # --- clearing a skill for the robot ---------------------------------------------------------------------------
    def ledger(self) -> str:
        return os.path.join(self.c.data, "bench", CLEARANCES)

    def clearance(self, path: Optional[str]) -> Optional[Dict[str, Any]]:
        """The last clearance given or taken back here for this manifest file (the ledger), or None."""
        last = None
        try:
            with open(self.ledger()) as f:
                for ln in f:
                    try:
                        e = json.loads(ln)
                    except ValueError:
                        continue
                    if e.get("file") == str(path):
                        last = e
        except OSError:
            return None
        return last

    def clear(self, run: Run, who: str, ok: bool, peer: Optional[str]) -> Dict[str, Any]:
        """Set (or take back) the manifest's real_ok for the bench's embodiment after watching `run` (module doc):
        the manifest's note says who, when, at what speed; the ledger keeps the whole entry. The bench's runs of the
        old bytes carry over to the new ones (only the clearance changed). Returns the ledger entry."""
        import yaml

        from roplay.factory.planner.skill import PROFILE
        from roplay.skills.manifest import parse_manifest

        path = str(run.file)
        raw = open(path, "rb").read()
        before = hashlib.sha256(raw).hexdigest()[:16]
        data = yaml.safe_load(raw)
        ver = (data.get("verified_embodiments") or {}).get(PROFILE)
        if not isinstance(ver, dict):
            raise ValueError(f"the manifest has no verification for {PROFILE}")
        use = speed_now(self.mode())
        v, link = self.run_speed(run, as_tuple=True)
        at = time.strftime("%Y-%m-%d %H:%M:%S")
        line = (f"real robot: cleared by {who} {at} after the twin run {run.key} at {v:g} rad/s (console speed "
                f"{use['mode']})" if ok else f"real robot: clearance taken back by {who} {at}")
        ver["real_ok"] = bool(ok)
        ver["note"] = (str(ver.get("note") or "") + ("; " if ver.get("note") else "") + line)[-2000:]
        parse_manifest(data, path)  # (still a manifest: never write one that does not load)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
        os.replace(tmp, path)
        after = file_digest(path)
        for r in self.runs.values():  # the same skill, only real_ok changed: its rehearsals still stand
            if r.file == path and r.digest == before:
                r.digest = after
                if r.state == "done":
                    self.save_run(r, frames=False)
        entry = {"at": time.time(), "when": at, "who": who, "peer": peer, "ok": bool(ok), "skill": run.spec.get("skill"),
                 "name": (run.result or {}).get("name"), "file": path, "run": run.id, "run_key": run.key,
                 "speed_rad_s": v, "link_m_s": link, "speed_mode": use["mode"], "spec": run.spec,
                 "rehearsal": {k: (run.result or {}).get(k) for k in ("verdict", "scale", "form", "clearance")},
                 "digest_before": before, "digest_after": after}
        os.makedirs(os.path.dirname(self.ledger()), exist_ok=True)
        with open(self.ledger(), "a") as f:
            f.write(json.dumps(entry, default=str) + "\n")
        return entry

    async def clear_cmd(self, ws, m: Dict[str, Any]) -> None:
        """skill_clear {run, spec, who, ok}: the person clears the gesture they just watched (or takes it back)."""
        c = self.c
        run = self.runs.get(str(m.get("run") or ""))
        who = " ".join(str(m.get("who") or "").split())[:WHO_MAX]
        ok = m.get("ok", True) is not False
        spec = normal_spec(self.vendor_spec(m.get("spec") or {}))
        res = (run.result or {}) if run is not None else {}
        if not who:
            return await c.refuse(ws, CLEAR, source="bench", why="say who clears it (a name, logged with the clearance)")
        if run is None or run.state != "done" or spec is None or _canon(spec) != _canon(run.spec):
            return await c.refuse(ws, CLEAR, source="bench", why="watch a finished twin run of these settings first")
        if ok:
            if res.get("kind", "gesture") != "gesture" or res.get("verdict") != "pass" or not res.get("ran"):
                return await c.refuse(ws, CLEAR, source="bench", why="only a gesture whose twin run passed whole can be cleared")
            if file_digest(run.file) != run.digest:
                return await c.refuse(ws, CLEAR, source="bench", why="the manifest changed since that twin run: watch it again")
            if why := self.speed_fits(run, speed_now(self.mode())):
                return await c.refuse(ws, CLEAR, source="bench", why=why)
        try:
            entry = await asyncio.get_running_loop().run_in_executor(None, self.clear, run, who, ok,
                                                                     getattr(ws, "peer", None))
        except (OSError, ValueError) as e:
            return await c.refuse(ws, CLEAR, source="bench", why=f"the manifest could not be changed: {e}"[:300])
        word = f"cleared for the robot up to {entry['speed_rad_s']:g} rad/s" if ok else "no longer cleared for the robot"
        await c.send_all(c.note(f"CLEARED: {entry['name']} {word} by {who}", "warn" if ok else "info"))
        await c.send_all({"t": CLEAR, **{k: entry[k] for k in ("ok", "who", "when", "name", "skill", "speed_rad_s",
                                                                "speed_mode")}})

    # --- playing ------------------------------------------------------------------------------------------------
    def run_skill(self, args: List[str], timeout: float, env: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """The player <args> -> its RESULT dict (ok, why, fatal), as server.Console.run_drive."""
        try:
            r = subprocess.run(["bash", "-c", f'{self.skill_cmd} "$@"', "skill", *args], capture_output=True, text=True,
                               errors="replace", timeout=timeout, check=False, env={**os.environ, **(env or {})})
        except subprocess.TimeoutExpired:
            return {"ok": False, "why": f"the skill player took over {timeout:.0f} s", "fatal": True}
        except (OSError, subprocess.SubprocessError) as e:
            return {"ok": False, "why": f"the skill player didn't run: {e!r}", "fatal": True}
        for ln in reversed(r.stdout.splitlines()):
            if ln.startswith("RESULT "):
                try:
                    return json.loads(ln[7:])
                except ValueError:
                    break
        return {"ok": False, "why": f"the skill player failed (rc {r.returncode}): {(r.stdout + r.stderr).strip()[-200:]}",
                "fatal": True}

    def record(self, run: Run) -> str:
        """The rehearsal the player is handed: $ROPLAY_DATA/bench/<key>.json."""
        d = os.path.join(self.c.data, "bench")
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"{run.key}.json")
        with open(path, "w") as f:
            json.dump({"key": run.key, "spec": run.spec, "manifest": run.file, "digest": run.digest,
                       "rehearsed_at": run.ended, "data": self.c.data, "speed_mode": self.mode(),
                       "result": {k: v for k, v in (run.result or {}).items() if k != "fit"}, "plan": run.plan},
                      f, default=str)
        return path

    async def forward_progress(self, stop: asyncio.Event) -> None:
        """While the player runs: its progress file (plan time, state) to every page, as it changes."""
        from roplay.runtime.g2.gesture_player import load_config, progress_file

        every = float(load_config()["progress_every_s"])
        path, seen = progress_file(), None
        while not stop.is_set():
            try:
                with open(path) as f:
                    text = f.read()
                if text != seen:
                    seen = text
                    await self.c.send_all({"t": PROGRESS, **json.loads(text)})
            except (OSError, ValueError):
                pass
            try:
                await asyncio.wait_for(stop.wait(), every)
            except asyncio.TimeoutError:
                pass

    async def play(self, ws, m: Dict[str, Any]) -> None:
        """skill_play {run, spec}: one rehearsed skill run on the robot (module doc)."""
        from roplay.runtime.g2.console.server import gate_msg

        c = self.c
        run = self.runs.get(str(m.get("run") or ""))
        bad = [x for x in self.checks(run, normal_spec(self.vendor_spec(m.get("spec") or {}))) if not x["ok"]]
        if bad:
            return await c.refuse(ws, PLAY, source="bench", why=f"{bad[0]['name']}: {bad[0]['why']}")
        name = str(run.result.get("name") or run.spec.get("skill"))
        loop = asyncio.get_running_loop()
        try:
            path = await loop.run_in_executor(None, self.record, run)
        except OSError as e:
            return await c.refuse(ws, PLAY, source="bench", why=f"the rehearsal could not be written for the player: {e}")
        played = float((run.result.get("times") or {}).get("played_s") or run.result.get("sim_s") or 0.0)
        use = speed_now(self.mode())
        env = {OPERATOR_ENV: "1" if use["mode"] == "operator" else "0"}
        # (the head's vendor moves run at about a mean speed: up to command_peak_ratio x the planned time)
        from roplay.runtime.g2 import profile_extra
        from roplay.runtime.g2.gesture_player import progress_file

        ratio = float(profile_extra.section(_profile_now()["profile"], "head_motion")[0]["command_peak_ratio"])
        try:
            os.unlink(progress_file())
        except OSError:
            pass
        c.homing = f"playing {name} on the robot"
        motion_gate.rearm()
        motion_gate.heartbeat()
        await c.send_all(c.note(f"SKILL: {name} on the robot (rehearsed {run.key}) at {use['mode']} speed: joints up "
                                f"to {use['cap_rad_s']:g} rad/s, arm points under {use['link_m_s']:g} m/s"))
        if use["mode"] == "operator":  # loud, as a session at the operator speed (server.py, 12-10 safety review D1)
            await c.send_all(c.note(
                f"FAST SPEED (operator only): joints up to {use['cap_rad_s']:g} rad/s, arm points under "
                f"{use['link_m_s']:g} m/s. Only you, at the console with the e-stop, near the robot. Robot → Settings: "
                f"speed = near for the slow caps.", "warn"))
        await c.send_all(gate_msg())
        await c.send_all(c.session_msg())
        stop = asyncio.Event()
        fwd = asyncio.create_task(self.forward_progress(stop))
        try:
            res = await loop.run_in_executor(None, self.run_skill, [str(run.file), name, path],
                                             (1.0 + ratio) * played + PLAY_TIMEOUT_MARGIN_S, env)
        except BaseException as e:  # (cancelled at shutdown, a bug): never leave the gate open behind it
            motion_gate.stop(f"SKILL failed: {e!r}")
            raise
        finally:
            c.homing = None
            stop.set()
            await asyncio.gather(fwd, return_exceptions=True)
        if motion_gate.state() is None:  # it ended with the gate still open: close it again
            if res.get("fatal"):
                motion_gate.stop("SKILL: " + str(res.get("why")))
            else:
                motion_gate.start("after a skill" + ("" if res.get("ok") else ": " + str(res.get("why"))))
        self.last_play = {**res, "skill": name, "run": run.id, "key": run.key, "at": time.time(), "speed_mode": use["mode"],
                          "speed_now": use}
        self.plays[name] = self.last_play
        await loop.run_in_executor(None, self.save_play, self.last_play)
        await c.send_all(c.note(f"SKILL {name}: {res.get('why')}", "info" if res.get("ok") else
                                "error" if res.get("fatal") else "warn"))
        if not res.get("ok"):  # the player said no (or failed): a refusal every page sees, with its fix (plan g1)
            from roplay.runtime.g2.console import events

            await c.emit("refusal", cmd=PLAY, why=f"{name}: {res.get('why')}", fix=events.fix_for(str(res.get("why")), "bench"),
                         source="player", by_page=c.page_of(ws))
        await c.send_all({"t": PLAY, **self.last_play})
        await c.send_all(gate_msg())
        await c.send_all(c.session_msg())


def of(console: Any) -> Bench:
    """The console's bench (made on first use: a console built without make_app, as the tests build it)."""
    b = getattr(console, "bench", None)
    if b is None:
        b = console.bench = Bench(console)
    return b


def install(app: web.Application, console: Any, origin_ok=None) -> Bench:
    b = of(console)
    if origin_ok is not None:
        b.origin_ok = origin_ok
    b.install(app)
    return b
