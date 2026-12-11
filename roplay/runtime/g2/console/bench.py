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

Every twin run and catalog read is a subprocess (`python -m roplay.factory.bench.run`, roplay/factory/bench): no
MuJoCo, no planner and no heavy import in this process, whose event loop reads the safety socket's heartbeats.

**Play on robot** is a command on the safety socket ({"cmd": "skill_play", "run": id, "spec": {...}}), handled the
way the console's other real move (DRIVE, server.py) is: only from START with nothing running and no live session
holding the robot, the gate opened for this one move (PAUSE, STOP and the dead-man act on it like on any task) and
closed to START after; a failure we do not understand leaves it STOPPED. Before that it asks (`checks`):

    rehearsed     a finished twin run of exactly this spec (same skill, scene, start, params, obstacles, time scale),
                  on the same manifest bytes, at most REHEARSAL_MAX_AGE_S old
    passed        that run did the skill whole: no refusal, no contact, no clearance violation, no guard refusal
    robot caps    it was rehearsed under the robot's own caps (speed class near, or a speed at most the NEAR cap the
                  profile says is measured safe): never faster, twin only
    cleared       the manifest says real_ok for this embodiment (a person cleared it; the skills refuse otherwise)
    player        a robot skill player is configured ($ROPLAY_SKILL_CMD). None is in the repo: running a registry
                  skill on the robot needs RehearsedSkills.run_skill (roplay/runtime/g2/rehearsed.py, not changed
                  here). Until then the button stays disabled and says so
    dead-man      a fresh heartbeat from a console page (motion_gate.deadman, strict)
    gate          START, nothing running, nobody holding the robot

The player is run as `$ROPLAY_SKILL_CMD <manifest> <skill> <record.json>` (bash, like home.py / drive.py) and its
last line is `RESULT {json}`. The record holds the spec and the rehearsal's result.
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

    def take(self, msg: Dict[str, Any]) -> None:
        t = msg.get("t")
        if t == "key":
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


def normal_spec(spec: Any) -> Optional[Dict[str, Any]]:
    """A spec as a run keeps it (every field, defaults filled in), or None when it is not one."""
    from pydantic import ValidationError

    from roplay.factory.bench.spec import RunSpec

    try:
        return RunSpec.model_validate(spec).model_dump(mode="json") if isinstance(spec, dict) else None
    except ValidationError:
        return None


def robot_cap() -> float:
    """The joint speed the robot runs at most today (rad/s): the profile's NEAR cap, the one measured safe."""
    from roplay.embodiment.profile import load_profile
    from roplay.factory.planner.skill import PROFILE
    from roplay.robot.speed_policy import near_cap

    return float(near_cap(load_profile(PROFILE)))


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

    async def skills_h(self, request: web.Request) -> web.StreamResponse:
        res = await self.query({"mode": "skills", "data": self.c.data})
        return self._json({"skills": res["skills"], "entries": res["entries"], "scenes": res["scenes"],
                           "speed": res["speed"], "player": bool(self.skill_cmd)})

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
            spec = RunSpec.model_validate(body.get("spec") or {}).model_dump(mode="json")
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
        return self._json(self._run(request).view(since))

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
        return self._json({"checks": checks, "ok": all(c["ok"] for c in checks), "last": self.last_play})

    def install(self, app: web.Application) -> None:
        app.router.add_get(f"{BENCH}/skills", self.skills_h)
        app.router.add_get(f"{BENCH}/skill/{{id:.+}}", self.skill_h)
        app.router.add_get(f"{BENCH}/tape/{{id:.+}}", self.tape_h)
        app.router.add_post(f"{BENCH}/runs", self.start_h)
        app.router.add_get(f"{BENCH}/runs/{{id}}", self.run_h)
        app.router.add_post(f"{BENCH}/runs/{{id}}/stop", self.stop_h)
        app.router.add_get(f"{BENCH}/play/{{id}}", self.play_h)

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
        at, robot_speed = rs.get("speed_rad_s"), robot_cap()
        check("robot caps", done and bool(timing.get("robot_caps")) and not timing.get("over") and (
              rs.get("speed_class") == NEAR if at is None else float(at) <= robot_speed + 1e-9),
              f"over the robot's caps: {', '.join(timing['over'])}" if timing.get("over") else
              f"rehearsed at {float(at):g} rad/s: the robot runs at most {robot_speed:g} rad/s (measured safe); "
              f"rehearse at {robot_speed:g} or slower" if at is not None else
              f"rehearsed at the {timing.get('class') or rs.get('speed_class') or '?'} class: the robot runs at its own "
              f"caps ({NEAR}); rehearse at {NEAR}")
        check("cleared", bool(res.get("real_ok")), "the skill is not cleared for the real robot (its manifest's "
                                                   "real_ok is false: a person clears it after the twin)")
        check("player", bool(self.skill_cmd), f"no robot skill player on this console (${SKILL_CMD_ENV}): running a "
                                              f"registry skill on the robot needs RehearsedSkills.run_skill "
                                              f"(roplay/runtime/g2/rehearsed.py), not built")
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

    def run_skill(self, args: List[str], timeout: float) -> Dict[str, Any]:
        """The player <args> -> its RESULT dict (ok, why, fatal), as server.Console.run_drive."""
        try:
            r = subprocess.run(["bash", "-c", f'{self.skill_cmd} "$@"', "skill", *args], capture_output=True, text=True,
                               errors="replace", timeout=timeout, check=False)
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
                       "rehearsed_at": run.ended, "result": {k: v for k, v in (run.result or {}).items() if k != "fit"}},
                      f, indent=1, default=str)
        return path

    async def play(self, ws, m: Dict[str, Any]) -> None:
        """skill_play {run, spec}: one rehearsed skill run on the robot (module doc)."""
        from roplay.runtime.g2.console.server import gate_msg

        c = self.c
        run = self.runs.get(str(m.get("run") or ""))
        bad = [x for x in self.checks(run, normal_spec(m.get("spec"))) if not x["ok"]]
        if bad:
            return await c.refuse(ws, PLAY, f"{bad[0]['name']}: {bad[0]['why']}")
        name = str(run.result.get("name") or run.spec.get("skill"))
        loop = asyncio.get_running_loop()
        try:
            path = await loop.run_in_executor(None, self.record, run)
        except OSError as e:
            return await c.refuse(ws, PLAY, f"the rehearsal could not be written for the player: {e}")
        played = float((run.result.get("times") or {}).get("played_s") or run.result.get("sim_s") or 0.0)
        c.homing = f"playing {name} on the robot"
        motion_gate.rearm()
        motion_gate.heartbeat()
        await c.send_all(c.note(f"SKILL: {name} on the robot (rehearsed {run.key})"))
        await c.send_all(gate_msg())
        await c.send_all(c.session_msg())
        try:
            res = await loop.run_in_executor(None, self.run_skill, [str(run.file), name, path],
                                             2 * played + PLAY_TIMEOUT_MARGIN_S)
        except BaseException as e:  # (cancelled at shutdown, a bug): never leave the gate open behind it
            motion_gate.stop(f"SKILL failed: {e!r}")
            raise
        finally:
            c.homing = None
        if motion_gate.state() is None:  # it ended with the gate still open: close it again
            if res.get("fatal"):
                motion_gate.stop("SKILL: " + str(res.get("why")))
            else:
                motion_gate.start("after a skill" + ("" if res.get("ok") else ": " + str(res.get("why"))))
        self.last_play = {**res, "skill": name, "run": run.id, "key": run.key, "at": time.time()}
        await c.send_all(c.note(f"SKILL {name}: {res.get('why')}", "info" if res.get("ok") else
                                "error" if res.get("fatal") else "warn"))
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
