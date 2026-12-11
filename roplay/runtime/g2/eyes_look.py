"""A fresh eyes look for a live session: the person's words -> a new scene.yaml with the item they meant.

The voice session's table job (roplay.voice.table_live) calls `look(phrase)` before each real pick.
It runs the eyes as they are run by hand on robot day -- `scripts/eyes_scene.py --local "<phrase>"`
in the eyes venv, a subprocess on the Thor -- and reads back what the eyes wrote:

    $ROPLAY_DATA/eyes/<stamp>/scene.yaml        the table as seen now (robot frame)
    $ROPLAY_DATA/eyes/<stamp>/<x>_look/look.json  hits (oid, score, why) and the chosen item
    exit 0: one item chosen; exit 2: nothing matches, or a tie -- the robot asks, never guesses
    exit 2 + "NO TABLE: ... (look: <dir>; no scene written)": no table in view (LookResult.no_table)

The eyes' self-checks (B1: perception/eyes/checks.py S1-S3, CAL) come back with every look: look.json /
result.json `checks`, `say` (what to tell the person: "I can't see the bin"), `no_table`, `bin_absent` ->
LookResult.checks / say / no_table / bin_absent, so the robot says what the eyes found wrong instead of
"nothing matches", and the brain and the console (the session's looks) get them.

A warm worker (roplay.runtime.g2.eyes_server; `make_eyes("local")`): the eyes venv's
`eyes_scene.py --serve` keeps SAM 3 loaded between looks (robot day 12-05: each one-shot look reloaded
it, ~7-8 s and a GPU spike) and idles out after $ROPLAY_EYES_WARM_S (600 s). It is started at the
session's eyes check, so the first look finds it loaded. A look in it is killed like a one-shot look
(`cancel()` on STOP, the timeout: the worker goes, the next look starts a new one), and when the
worker is down or dies mid-look the look runs as before: `scripts/eyes_scene.py --local` in a
subprocess of its own, same outputs, same exit codes. The camera capture is a child process in
both (the GDK can segfault; it is retried once).

    from roplay.runtime.g2.eyes_look import EyesProcess
    eyes = EyesProcess()                 # $ROPLAY_EYES_PY, $ROPLAY_EYES_SCRIPT, $ROPLAY_EYES_TIMEOUT_S
    r = eyes.look("the white cube")      # LookResult: kind chosen / ambiguous / none / error
    if r.kind == "chosen": ... r.scene, r.chosen

`TwinEyes` is the same contract from a render of a twin table (roplay.perception.eyes.twin's
TwinSegmenter: no SAM 3, no robot): the twin session's eyes mode and the tests.

While a look runs, $ROPLAY_DATA/eyes/looking.json says what is being looked for (the console's
Eyes view shows it); it is removed when the look ends.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from roplay.models import spec

log = logging.getLogger("roplay.voice")

REPO = Path(__file__).resolve().parents[3]
EYES_PY = os.environ.get("ROPLAY_EYES_PY", "/data/roplay/eyes-venv/bin/python")
EYES_SCRIPT = os.environ.get("ROPLAY_EYES_SCRIPT", str(REPO / "scripts" / "eyes_scene.py"))
EYES_TIMEOUT_S = float(os.environ.get("ROPLAY_EYES_TIMEOUT_S", "150"))
# the warm worker's socket ("off": every look a one-shot subprocess, as before 12-05)
EYES_SERVER = os.environ.get("ROPLAY_EYES_SERVER", "")
_WORKERS: List[subprocess.Popen] = []  # workers this process started (reaped: a killed one must not look alive)
WORKER_RESTARTS = 1  # a worker that dies mid-look is started again this many times a session, then looks go one-shot
SERVER_CONNECT_S = 20.0  # a worker just started binds its socket within this (then loads SAM 3 while the look waits)
SAM3_THOR = spec("segmenter", "torch")["robot_path"]  # SAM 3 converted for torch on the Thor (robot day G2)
SIDE_M = 0.10  # candidates further apart than this sideways are told apart by side, else by distance
# The side sweep (eyes_scene.py --sweep): the head turns left and right for a shot each while a look is processed,
# so the space beside the table is seen before the reach needs it. It MOVES THE HEAD in a session by itself: ON by
# default since 12-10 (safety review D4), after the robot checks (12-10: the sweep beside a real look; the head's
# command scaled to its measured peak, re-measured at 0.30 rad/s; head moves need the dead-man).
# $ROPLAY_EYES_SWEEP: "0" / "off" off, "1" (default) the default yaws, or the yaws ("0.6,-0.6").
SWEEP_YAWS = "0.6,-0.6"  # rad (eyes/sweep.SIDE_YAWS): the head camera's ~92 deg overlaps the look ahead by ~58 deg


def sweep_yaws(value: Optional[str] = None) -> Optional[str]:
    """The side sweep's yaws from $ROPLAY_EYES_SWEEP (or `value`), or None (off). Each must be a number within
    +-1.2 rad (the eyes clamp into the head's safe range again; this catches a typo early)."""
    v = (os.environ.get("ROPLAY_EYES_SWEEP", "1") if value is None else value).strip()
    if v in ("", "0", "off"):
        return None
    if v == "1":
        return SWEEP_YAWS
    try:
        ys = [float(x) for x in v.split(",") if x.strip()]
    except ValueError:
        log.warning("[voice] eyes    ROPLAY_EYES_SWEEP=%r is not yaws: no side sweep", v)
        return None
    if not ys or any(abs(y) > 1.2 for y in ys):
        log.warning("[voice] eyes    ROPLAY_EYES_SWEEP=%r: yaws must be within +-1.2 rad: no side sweep", v)
        return None
    return ",".join(f"{y:.3f}" for y in ys)


def data_dir() -> Path:
    return Path(os.environ.get("ROPLAY_DATA", "/data/roplay"))


@dataclass
class LookResult:
    """What one look found. kind: chosen (one item: `chosen`), ambiguous (several could be it:
    `hits`), none (nothing matches), error (the eyes failed: `why`)."""
    kind: str
    phrase: str
    scene: Optional[str] = None
    chosen: Optional[str] = None
    hits: List[Dict[str, Any]] = field(default_factory=list)
    why: str = ""
    secs: float = 0.0
    tail: str = ""  # the end of the eyes' output, for the log
    checks: List[Dict[str, Any]] = field(default_factory=list)  # the eyes' self-checks that fired (S1-S3, CAL)
    say: Optional[str] = None  # what the eyes say to tell the person ("I can't see the bin"), else None
    no_table: bool = False  # no table in view: no scene was written
    bin_absent: bool = False  # no bin seen (the scene's bin is a placeholder: never a target)

    @property
    def ok(self) -> bool:
        return self.kind == "chosen" and bool(self.scene) and bool(self.chosen)

    def to_dict(self) -> Dict[str, Any]:
        out = {"kind": self.kind, "phrase": self.phrase, "scene": self.scene, "chosen": self.chosen,
               "hits": self.hits, "why": self.why, "secs": round(self.secs, 1)}
        if self.checks or self.say or self.no_table or self.bin_absent:
            out.update(checks=self.checks, say=self.say, no_table=self.no_table, bin_absent=self.bin_absent)
        return out


# -- reading what the eyes wrote -------------------------------------------------------------------
def read_look(scene_path: str) -> Dict[str, Any]:
    """{chosen, hits, phrase} from the look.json beside a scene.yaml (one folder down)."""
    d = Path(scene_path).parent
    for p in sorted(d.glob("*/look.json"), reverse=True) + [d / "look.json"]:
        if p.parent.name == "raw":  # the capture record, not the look
            continue
        try:
            x = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(x, dict) and ("hits" in x or "chosen" in x):
            return {"chosen": x.get("chosen"), "hits": list(x.get("hits") or []), "phrase": x.get("phrase")}
    return {"chosen": None, "hits": [], "phrase": None}


def read_checks(look_dir: Optional[str]) -> Dict[str, Any]:
    """{checks, say, no_table, bin_absent} the eyes wrote for one look: result.json (eyes_scene.py's add_result)
    over look.json (record.describe's `checks`), in `look_dir` or its <x>_look/ folders. Empty when none."""
    out: Dict[str, Any] = {"checks": [], "say": None, "no_table": False, "bin_absent": False}
    if not look_dir:
        return out
    d = Path(look_dir)
    dirs = [d] + sorted((x for x in d.glob("*_look") if x.is_dir()), reverse=True) if d.is_dir() else []
    for sub in dirs:
        for name in ("look.json", "result.json"):  # result.json last: it has say / no_table / bin_absent
            try:
                x = json.loads((sub / name).read_text())
            except (OSError, ValueError):
                continue
            if not isinstance(x, dict):
                continue
            if isinstance(x.get("checks"), list) and x["checks"]:
                out["checks"] = [c for c in x["checks"] if isinstance(c, dict)]
            if x.get("say"):
                out["say"] = str(x["say"])
            out["no_table"] = out["no_table"] or bool(x.get("no_table"))
            out["bin_absent"] = out["bin_absent"] or bool(x.get("bin_absent"))
        if out["checks"] or out["say"] or out["no_table"]:
            break
    return out


def no_table_dir(out: str) -> Optional[str]:
    """The look folder from eyes_scene.py's "NO TABLE: ... (look: <dir>; no scene written)" line, or None."""
    m = re.findall(r"^NO TABLE: .*\(look: (\S+?);", out or "", re.M)
    return m[-1] if m else None


def where_words(scene_path: str, oids: Sequence[str]) -> List[str]:
    """How to tell candidates apart out loud, in the robot's frame (x ahead, y to its left): by side
    when they are apart sideways, else by distance. One phrase per oid ("on my left")."""
    try:
        import yaml

        items = {it["name"]: it for it in (yaml.safe_load(Path(scene_path).read_text()) or {}).get("items", [])}
    except Exception:  # noqa: BLE001 -- no words is fine: the person can still answer
        items = {}
    pts = [(o, items[o]["x"], items[o]["y"]) for o in oids if o in items]
    if len(pts) != len(oids) or len(pts) < 2:
        return ["" for _ in oids]
    ys = [p[2] for p in pts]
    out = []
    # apart sideways by more than the widest candidate (at least SIDE_M): left / right reads clearly (audit RT-55)
    side = max([SIDE_M] + [_footprint(items[o]) for o, _, _ in pts])
    if max(ys) - min(ys) > side:
        ordered = sorted(pts, key=lambda p: -p[2])  # leftmost first
        for o, x, y in pts:
            k = ordered.index((o, x, y))
            out.append("the one on my left" if k == 0 else "the one on my right" if k == len(pts) - 1
                       else "the one in the middle")
    else:
        ordered = sorted(pts, key=lambda p: p[1])
        x_near = ordered[0][1]  # the nearest candidate's x (RT-55: it was the first oid's, in input order)
        for o, x, y in pts:
            k = ordered.index((o, x, y))
            out.append("the nearest one" if k == 0 else "the one furthest away" if k == len(pts) - 1
                       else f"the one {abs(x - x_near) * 100:.0f} cm further back than the nearest")
    return out


def _footprint(it: Dict[str, Any]) -> float:
    """An item's widest footprint (m) from a scene.yaml item: a cylinder's diameter, a box's longer side; 0 unknown."""
    try:
        d = [float(v) for v in it.get("dims") or []]
    except (TypeError, ValueError):
        return 0.0
    if not d:
        return 0.0
    return 2.0 * d[0] if it.get("shape") == "cylinder" else max(d[:2])


def finish(phrase: str, scene: Optional[str], rc: Optional[int], t0: float, tail: str = "",
           look_dir: Optional[str] = None) -> LookResult:
    """A LookResult from what a look wrote (scene.yaml + look.json + result.json) and its exit code. The eyes'
    self-checks ride along (checks / say / bin_absent); no table in view (exit 2, no scene, `look_dir` from the
    "NO TABLE" line or the tail) is kind "error" with no_table set and the eyes' own words as `why`."""
    secs = time.time() - t0
    look_dir = look_dir or no_table_dir(tail)
    if not scene or not os.path.isfile(scene):
        ck = read_checks(look_dir)
        if ck["no_table"] or (rc == 2 and look_dir):
            say = ck["say"] or "I can't see the table"
            r = LookResult("error", phrase, why=f"no table in view: {say}", secs=secs, tail=tail, checks=ck["checks"],
                           say=say, no_table=True, bin_absent=ck["bin_absent"])
            log.warning("[voice] eyes    NO TABLE: %s (look %s)", say, look_dir)
            return r
        return LookResult("error", phrase, why=f"the eyes wrote no scene (exit {rc})", secs=secs, tail=tail)
    ck = read_checks(os.path.dirname(scene))
    extra = dict(checks=ck["checks"], say=ck["say"], bin_absent=ck["bin_absent"])
    for c in ck["checks"]:
        if c.get("level") in ("warn", "error"):
            log.warning("[voice] eyes    CHECK %s %s: %s", c.get("id"), str(c.get("level")).upper(), c.get("what"))
    lk = read_look(scene)
    hits = [h for h in lk["hits"] if isinstance(h, dict)]
    if rc == 0 and lk["chosen"]:
        return LookResult("chosen", phrase, scene=scene, chosen=lk["chosen"], hits=hits, secs=secs, tail=tail,
                          why=f"{lk['chosen']} is {phrase!r}", **extra)
    if rc in (0, 2):
        cands = [h.get("oid") for h in hits if h.get("oid")]
        if len(cands) >= 2:
            return LookResult("ambiguous", phrase, scene=scene, hits=hits, secs=secs, tail=tail,
                              why=f"{len(cands)} could be {phrase!r}: {', '.join(cands)}", **extra)
        return LookResult("none", phrase, scene=scene, hits=hits, secs=secs, tail=tail,
                          why=f"nothing on the table matches {phrase!r}" + (f" ({ck['say']})" if ck["say"] else ""),
                          **extra)
    return LookResult("error", phrase, scene=scene, hits=hits, secs=secs, tail=tail, why=f"the eyes failed (exit {rc})",
                      **extra)


def log_stages(r: LookResult) -> Optional[Dict[str, Any]]:
    """One log line with the look's per-stage times as the eyes wrote them (result.json `stages`, grouped:
    eyes/timing.look_times), for the console's look timing and the session log:
    `[voice] eyes    stages capture=3.10 scene=2.04 segment=... total=46.50 look=<stamp>`. Logging only."""
    if not r.scene:
        return None
    try:
        from roplay.perception.eyes.timing import read_look_times, times_line

        t = read_look_times(os.path.dirname(r.scene))
    except Exception:  # noqa: BLE001 -- a timing line is never a reason to fail a look
        return None
    if not t:
        return None
    if t.get("total") is None and r.secs:
        t["total"] = round(r.secs, 2)
    log.info("[voice] eyes    stages %s look=%s", times_line(t), os.path.basename(os.path.dirname(r.scene)))
    return t


class _Looking:
    """$ROPLAY_DATA/eyes/looking.json while a look runs (the console's Eyes view reads it)."""

    def __init__(self, phrase: str):
        self.p = data_dir() / "eyes" / "looking.json"
        self.phrase = phrase

    def __enter__(self):
        try:
            self.p.parent.mkdir(parents=True, exist_ok=True)
            self.p.write_text(json.dumps({"phrase": self.phrase, "since": time.time(), "pid": os.getpid()}))
        except OSError:
            pass
        return self

    def __exit__(self, *exc):
        try:
            self.p.unlink()
        except OSError:
            pass


def capture_flags(aim: Optional[Sequence[float]] = None, frames: Optional[int] = None,
                  sweep: Optional[str] = None) -> List[str]:
    """eyes_scene.py's flags for a look's capture: --aim <turn>,<pitch> (rad), --frames <n>, and --sweep <yaws> (a
    side sweep; not with an aimed look, whose scene keeps the first look's views) -- none: as before."""
    out: List[str] = []
    if aim is not None:
        out += [f"--aim={float(aim[0]):.4f},{float(aim[1]):.4f}"]  # one token: a negative turn isn't read as a flag
    if frames and int(frames) > 1:
        out += ["--frames", str(int(frames))]
    if sweep and aim is None:
        out += [f"--sweep={sweep}"]  # one token, as --aim
    return out


class EyesProcess:
    """`look(phrase)` -> LookResult, by running scripts/eyes_scene.py --local in the eyes venv."""

    def __init__(self, python: str = EYES_PY, script: str = EYES_SCRIPT, timeout_s: float = EYES_TIMEOUT_S,
                 extra: Sequence[str] = (), out: Optional[str] = None, env: Optional[Dict[str, str]] = None,
                 server: Optional[str] = None):
        """`server`: the warm worker's socket path (None: a one-shot subprocess per look). `out`: where the looks are
        written -- a request flag (eyes_scene.REQUEST_FLAGS), not one of the worker's own: the console's LOOK NOW
        (out = the console's looks folder) and the session share one worker (12-11: its --out made the worker answer
        rc 99, so every LOOK NOW reloaded SAM 3)."""
        self.cmd = [python, script, "--local"] + list(extra)
        self.out_flags = [f"--out={out}"] if out else []
        self.timeout_s, self.env = timeout_s, env
        self.server = server or None
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._cancelled = False
        self._served = False  # a look is in the worker now (cancel kills the worker)
        self._conn = None
        self.served = 0  # looks the worker answered (tests, the log)
        self.restarts_left = WORKER_RESTARTS  # workers that die mid-look before this session's looks go one-shot

    def check(self) -> Optional[str]:
        """Why a look can't even start (None: it can): the eyes' python and script are there. Checked
        when the session starts (the console's Starting list), so a missing venv is named up front,
        not at the first pick."""
        import shutil

        exe = self.cmd[0]
        if not (os.path.isfile(exe) and os.access(exe, os.X_OK)) and shutil.which(exe) is None:
            return f"the eyes' python {exe} isn't there (ROPLAY_EYES_PY)"
        script = self.cmd[1] if len(self.cmd) > 1 else ""
        if script.endswith(".py") and not os.path.isfile(script):
            return f"the eyes' script {script} isn't there"
        if self.server:
            self.warm()  # loads while the session gets Ready: the first look finds SAM 3 loaded
        return None

    # -- the warm worker -------------------------------------------------------------------------------
    def _env(self) -> Dict[str, str]:
        env = dict(os.environ if self.env is None else self.env)
        env.setdefault("PYTHONUNBUFFERED", "1")
        if "ROPLAY_SAM3" not in env and os.path.isdir(SAM3_THOR):  # the weights robot day used (G2)
            env["ROPLAY_SAM3"] = SAM3_THOR
        for k in ("VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH"):  # the eyes venv, not the voice's
            env.pop(k, None)
        return env

    def worker_pid(self) -> Optional[int]:
        """The warm worker's pid while it runs, else None."""
        from roplay.runtime.g2.eyes_server import read_pid

        for w in list(_WORKERS):
            if w.poll() is not None:
                _WORKERS.remove(w)
        pid = read_pid(self.server) if self.server else None
        if pid is None:
            return None
        try:
            os.kill(pid, 0)
            return pid
        except OSError:
            return None

    def warm(self) -> Optional[str]:
        """Start the warm worker in the background if it isn't running (None: it runs or is starting)."""
        if not self.server or self.worker_pid() is not None:
            return None
        cmd = self.cmd[:2] + ["--serve", self.server] + self.cmd[2:]
        from roplay.runtime.g2.eyes_server import pid_path as _pp

        for stale in (self.server, _pp(self.server)):  # a dead worker's (killed, crashed): not the new one's
            try:
                os.unlink(stale)
            except OSError:
                pass
        try:
            os.makedirs(os.path.dirname(self.server) or ".", exist_ok=True)
            logf = open(os.path.join(os.path.dirname(self.server) or ".", "eyes_worker.log"), "ab")
        except OSError as e:
            return f"no folder for the eyes worker ({e})"
        try:
            p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=str(REPO),
                                 env=self._env(), start_new_session=True)  # its own session: outlives this process
        except OSError as e:
            return f"can't start the eyes worker ({e})"
        finally:
            logf.close()
        _WORKERS.append(p)
        from roplay.runtime.g2.eyes_server import pid_path

        t = time.time()
        while time.time() - t < 2.0 and not os.path.exists(pid_path(self.server)) and p.poll() is None:
            time.sleep(0.05)  # its pid file: a second look must not start a second worker
        log.info("[voice] eyes    worker starting (pid %d): %s", p.pid, " ".join(shlex.quote(c) for c in cmd))
        return None

    def stop_worker(self) -> None:
        """Kill the warm worker (a look in it is cancelled or took too long): the next look starts a new one."""
        pid = self.worker_pid()
        c = self._conn
        if c is not None:
            try:
                c.shutdown(2)
            except OSError:
                pass
        if pid is not None:
            import signal

            try:
                os.kill(pid, signal.SIGKILL)
                log.warning("[voice] eyes    worker %d killed", pid)
            except OSError:
                pass
            for w in list(_WORKERS):
                if w.pid == pid:
                    try:
                        w.wait(2.0)
                    except subprocess.TimeoutExpired:
                        pass

    def _look_served(self, phrase: str, t0: float, more: Sequence[str] = (),
                     timeout_s: Optional[float] = None) -> Optional[LookResult]:
        """A look in the warm worker; None: the worker can't (down, died mid-look): a one-shot look."""
        from roplay.runtime.g2 import eyes_server as es

        if self.worker_pid() is None and (why := self.warm()):
            log.warning("[voice] eyes    %s: a one-shot look instead", why)
            return None
        with self._lock:
            if self._cancelled:
                return LookResult("error", phrase, why="cancelled (the session is ending)")
            self._served = True
        req = {"phrase": phrase, "flags": self.cmd[2:]}
        if more:  # this look's own capture flags (a closer look: --aim / --frames), checked by the worker
            req["more"] = list(more)
        limit = self.timeout_s if timeout_s is None else float(timeout_s)
        reply = None
        try:
            while reply is None:
                left = limit - (time.time() - t0)
                try:
                    reply = es.ask(self.server, req, max(left, 0.1), on_conn=lambda c: setattr(self, "_conn", c))
                except es.NoWorker:  # not bound yet (just started): wait for it while it lives
                    if self._cancelled or self.worker_pid() is None or time.time() - t0 > SERVER_CONNECT_S:
                        raise
                    time.sleep(0.2)
        except TimeoutError:
            self.stop_worker()
            return LookResult("error", phrase, why=f"the eyes took over {limit:.0f} s", secs=time.time() - t0)
        except ConnectionError as e:
            if self._cancelled:
                return LookResult("error", phrase, why="cancelled (the session is ending)", secs=time.time() - t0)
            if self.restarts_left > 0:  # (12-11: one hiccup made every later look of the session reload SAM 3, +8 s)
                self.restarts_left -= 1
                log.warning("[voice] eyes    worker: %s: this look one-shot, the next one starts a new worker", e)
                return None
            log.warning("[voice] eyes    worker: %s: one-shot looks from here on (this session)", e)
            self.server = None  # a worker that died again may die again: not next to every one-shot look
            return None
        finally:
            with self._lock:
                self._served, self._conn = False, None
        if self._cancelled:
            return LookResult("error", phrase, why="cancelled (the session is ending)", secs=time.time() - t0)
        if reply.get("rc") == 99:  # a worker started with other flags
            log.warning("[voice] eyes    worker: %s: a one-shot look instead", reply.get("out"))
            return None
        self.served += 1
        out = str(reply.get("out") or "")
        m = re.findall(r"^scene: (\S+)", out, re.M)
        return finish(phrase, m[-1] if m else None, reply.get("rc"), t0, out[-1500:], look_dir=no_table_dir(out))

    def cancel(self) -> None:
        """Kill a look in flight (the session ends): look() returns kind error, 'cancelled'. A look in the
        warm worker goes with the worker (it can't be stopped half-way in there)."""
        with self._lock:
            self._cancelled = True
            p = self._proc
            served = self._served
        if p is not None and p.poll() is None:
            p.kill()
        if served:
            self.stop_worker()

    def look(self, phrase: str, aim: Optional[Sequence[float]] = None, frames: Optional[int] = None,
             timeout_s: Optional[float] = None, side: Optional[Sequence[str]] = None,
             sweep: Optional[bool] = None) -> LookResult:
        """aim: (head turn, head pitch) rad to take this look at (capture_view --aim: the head moves there and
        back); frames: depth frames for the look (their per-pixel median); timeout_s: this look's own bound.
        side: side shots taken before (an earlier look's sweep: <dir>/side_yaw+0.60 ...) to join this look's scene
        instead of a sweep of its own (the closer look); sweep: False = none, None = as the env says."""
        t0 = time.time()
        # the sweep as this looker's own env says (12-11: the console's LOOK NOW passes ROPLAY_EYES_SWEEP=0 in `env`,
        # but this read the console's os.environ -- default on -- so LOOK NOW asked for a head sweep)
        yaws = None if (sweep is False or side) else \
            sweep_yaws(None if self.env is None else self.env.get("ROPLAY_EYES_SWEEP", "1"))
        more = self.out_flags + capture_flags(aim, frames, yaws) + [f"--side={p}" for p in (side or [])]
        limit = self.timeout_s if timeout_s is None else float(timeout_s)
        if self.server:
            log.info("[voice] eyes    looking for %r (warm worker %s)", phrase, self.server)
            with _Looking(phrase):
                r = self._look_served(phrase, t0, more, limit)
            if r is not None:
                log.info("[voice] eyes    %s in %.1f s: %s", r.kind, r.secs, r.why)
                log_stages(r)
                if r.kind == "error":
                    log.warning("[voice] eyes    output: %s", r.tail[-600:])
                return r
        cmd = self.cmd + more + [phrase]
        env = self._env()
        log.info("[voice] eyes    looking for %r: %s", phrase, " ".join(shlex.quote(c) for c in cmd))
        with _Looking(phrase):
            with self._lock:
                if self._cancelled:
                    return LookResult("error", phrase, why="cancelled (the session is ending)")
                try:
                    self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                                  cwd=str(REPO), env=env)
                except OSError as e:
                    return LookResult("error", phrase, why=f"can't start the eyes ({e})", secs=time.time() - t0)
            p = self._proc
            try:
                out, _ = p.communicate(timeout=max(0.1, limit - (time.time() - t0)))
            except subprocess.TimeoutExpired:
                p.kill()
                out, _ = p.communicate()
                return LookResult("error", phrase, why=f"the eyes took over {limit:.0f} s", secs=time.time() - t0,
                                  tail=(out or "")[-1500:])
            finally:
                with self._lock:
                    self._proc = None
        rc = p.returncode
        tail = (out or "")[-1500:]
        if self._cancelled:
            return LookResult("error", phrase, why="cancelled (the session is ending)", secs=time.time() - t0, tail=tail)
        m = re.findall(r"^scene: (\S+)", out or "", re.M)
        r = finish(phrase, m[-1] if m else None, rc, t0, tail, look_dir=no_table_dir(out or ""))
        log.info("[voice] eyes    %s in %.1f s: %s", r.kind, r.secs, r.why)
        log_stages(r)
        if r.kind == "error":
            log.warning("[voice] eyes    output: %s", tail[-600:])
        return r


class TwinEyes:
    """The eyes on a twin table (no SAM 3, no robot): `look(phrase)` renders the head camera of the
    table `world()` returns now (a TabletopMeas), runs the eyes' own geometry + find on it with
    TwinSegmenter, and writes the look as eyes_scene.py does (<out>/<stamp>/scene.yaml, look.json,
    raw/look.json with the capture time). `names` (set by each look) maps the look's obj ids to the
    twin's own items (nearest centre within 5 cm)."""

    def __init__(self, world: Callable[[], Any], out: Optional[str] = None, delay_s: float = 0.0,
                 start: Optional[Dict[str, float]] = None, seed: int = 0):
        """start: the robot's joints for the look (None: eyes.twin.look_pose, the snapshot torso, arms tucked)."""
        self.world, self.out, self.delay_s, self.start, self.seed = world, out, delay_s, start, seed
        self.names: Dict[str, str] = {}
        self._cancelled = threading.Event()
        self.kept: Optional[Dict[str, Any]] = None  # the last capture (`capture`): a phrase can be named on it again
        self._n_kept = 0

    def cancel(self) -> None:
        self._cancelled.set()

    # -- one frame, named for several phrases (ready plans: roplay.runtime.g2.ready_plans) -----------------------------
    def capture(self, aim: Optional[Sequence[float]] = None, frames: Optional[int] = None) -> Dict[str, Any]:
        """One frame of the twin table now, processed as far as the eyes go without a phrase (the scene, the objects),
        kept as `self.kept` and returned: {t0 (the capture time), meas (the table rendered), ov, seg, joints}. A
        phrase is then named on it (`look_kept`) exactly as `look` names it on its own frame -- `look` is capture +
        look_kept -- so a look named later on a kept frame is the look that frame would have given."""
        from roplay.perception.eyes.objects import look_objects
        from roplay.perception.eyes.scene import build_scene
        from roplay.perception.eyes.twin import TwinSegmenter, look_pose, twin_look

        t0 = time.time()
        meas = self.world()
        start = dict(self.start) if self.start else look_pose()
        if aim is not None:
            start.update({"idx11_head_joint1": float(aim[0]), "idx13_head_joint3": float(aim[1])})
        r, fr = twin_look(meas, start, seed=self.seed, frames=frames or 1)
        view = build_scene(fr)
        seg = TwinSegmenter(r, meas)
        try:
            ov = look_objects(view, seg)
        finally:
            # the twin camera's renderer closed in this thread: the kept frame outlives this call and may be dropped in
            # another thread, and a GL context left to the garbage collector there deadlocks on macOS (CGLLockContext,
            # two threads; TableLive.twin_frame). Naming on the kept frame renders nothing (ov.enc is kept)
            cams = getattr(r, "_cameras", None)
            if cams is not None:
                cams.close()
        self._n_kept += 1
        kept = {"t0": t0, "meas": meas, "ov": ov, "seg": seg, "frames": fr, "id": f"{os.getpid()}-{self._n_kept}"}
        self.kept = kept
        return kept

    def find_kept(self, phrases: Sequence[str], kept: Optional[Dict[str, Any]] = None) -> Dict[str, List[str]]:
        """phrase -> the object ids the kept frame's look finds for it ([]: nothing). Writes nothing."""
        from roplay.perception.eyes.objects import find

        k = kept or self.kept
        if k is None:
            return {}
        return {ph: [h.oid for h in find(k["ov"], k["seg"], ph) if h.oid] for ph in phrases}

    def look_kept(self, phrase: str, kept: Optional[Dict[str, Any]] = None, folder: str = "ready") -> LookResult:
        """`phrase` named on the kept frame (`capture`): the look folder written as `look` writes it -- its capture
        time (raw/look.json "t", what freshlook judges) is the frame's, not now -- under <out>/<folder>/ (not among
        the console's looks: one frame, several namings)."""
        k = kept or self.kept
        if k is None:
            return LookResult("error", phrase, why="no kept frame to name it on")
        root = (Path(self.out) if self.out else data_dir() / "eyes") / folder
        return self._write(phrase, k, root, time.time())

    def _write(self, phrase: str, k: Dict[str, Any], root: Path, t_start: float) -> LookResult:
        """The look of `phrase` on the frame `k` (capture), written as eyes_scene.py writes one; `names` set."""
        import yaml

        from roplay.perception.eyes.objects import RELATIONS, find, to_tabletop
        from roplay.perception.eyes.record import add_result, save_look

        ov, seg, meas, fr, t0 = k["ov"], k["seg"], k["meas"], k["frames"], k["t0"]
        try:
            hits = find(ov, seg, phrase)
        except Exception as e:  # noqa: BLE001 -- the eyes failing is a result, not a crash
            log.exception("[voice] eyes    twin look failed")
            return LookResult("error", phrase, why=f"{type(e).__name__}: {e}", secs=time.time() - t_start)
        chosen = hits[0].oid if len(hits) == 1 and hits[0].oid else None
        named = {chosen: phrase} if chosen and not RELATIONS.search(phrase.lower()) else {}
        tm = to_tabletop(ov, named=named)
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(t0))
        if root.name != "ready":
            stamp = time.strftime("%Y%m%d_%H%M%S")
            while (root / stamp).exists():  # one look per second (the console's <stamp> is to the second)
                time.sleep(0.2)
                stamp = time.strftime("%Y%m%d_%H%M%S")
        else:  # (named again on a kept frame: the frame's stamp and a count, never a wait)
            n = 1
            while (root / f"{stamp}_{n}").exists():
                n += 1
            stamp = f"{stamp}_{n}"
        d = root / stamp
        (d / "raw").mkdir(parents=True)
        (d / "raw" / "look.json").write_text(json.dumps({"label": "look", "note": "twin eyes", "t": t0,
                                                         "joints": fr.joints}, default=float))
        saved = save_look(ov, d, tag="look", phrase=phrase, hits=hits, chosen=chosen)
        (d / "scene.yaml").write_text(f"# eyes_scene.py {stamp}: {phrase!r} -> {chosen}. Robot frame, metres. (twin)\n"
                                      + yaml.safe_dump(tm.model_dump(), sort_keys=False))
        from roplay.perception.eyes.checks import say as check_say

        checks = list(getattr(ov, "checks", None) or [])  # the self-checks, as eyes_scene.py writes them
        add_result(saved, scene=str(d / "scene.yaml"), chosen=chosen, secs=round(time.time() - t_start, 1),
                   segmenter="TwinSegmenter", vlm="none (twin)", checks=checks, say=check_say(checks),
                   bin_absent=getattr(ov, "bin", None) is None)
        _mark(ov, chosen, d / "marked.png")
        self.names = {}
        for o in ov.objects:
            if o.label == "bin":
                continue
            dd = sorted((math.hypot(o.pose[0] - t.x, o.pose[1] - t.y), t.name) for t in meas.items)
            if dd and dd[0][0] < 0.05:
                self.names[o.oid] = dd[0][1]
        r = finish(phrase, str(d / "scene.yaml"), 0 if chosen else 2, t_start)
        log_stages(r)
        return r

    def find_words(self, phrases: Sequence[str]) -> Dict[str, List[str]]:
        """One look, several phrases (the order read-back's check): phrase -> the look's object ids it finds
        ([] = nothing on the table matches). Writes nothing, chooses nothing, adopts nothing."""
        from roplay.perception.eyes.objects import find, look_objects
        from roplay.perception.eyes.scene import build_scene
        from roplay.perception.eyes.twin import TwinSegmenter, look_pose, twin_look

        meas = self.world()
        r, frames = twin_look(meas, look_pose())
        view = build_scene(frames)
        seg = TwinSegmenter(r, meas)
        ov = look_objects(view, seg)
        return {ph: [h.oid for h in find(ov, seg, ph) if h.oid] for ph in phrases}

    def look(self, phrase: str, aim: Optional[Sequence[float]] = None, frames: Optional[int] = None,
             timeout_s: Optional[float] = None, side: Optional[Sequence[str]] = None,
             sweep: Optional[bool] = None) -> LookResult:
        """aim: (head turn, head pitch) rad for this look (closer_look.head_aim); frames: depth frames (median).
        timeout_s: not enforced here (the twin renders in-process, a few seconds). side / sweep: EyesProcess's
        (the twin's head doesn't sweep: both are taken and unused)."""
        t0 = time.time()
        with _Looking(phrase):
            if self._cancelled.wait(self.delay_s):
                return LookResult("error", phrase, why="cancelled (the session is ending)")
            try:
                k = self.capture(aim, frames)
            except Exception as e:  # noqa: BLE001 -- the eyes failing is a result, not a crash
                log.exception("[voice] eyes    twin look failed")
                return LookResult("error", phrase, why=f"{type(e).__name__}: {e}", secs=time.time() - t0)
            return self._write(phrase, k, Path(self.out) if self.out else data_dir() / "eyes", t0)


def _mark(ov, chosen, path: Path) -> None:
    """marked.png as eyes_scene.py draws it (every object tinted and numbered, the chosen one red)."""
    try:
        import numpy as np
        from PIL import Image, ImageDraw

        img = np.array(ov.scene.frames.color).copy()
        for o in ov.objects:
            c = np.array((255, 40, 40) if o.oid == chosen else ((90, 90, 255) if o.label == "bin" else (0, 220, 220)))
            img[o.mask] = (img[o.mask] * 0.5 + c * 0.5).astype(np.uint8)
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        for o in ov.objects:
            v, u = np.nonzero(o.mask)
            if len(u):
                dr.text((u.mean() - 10, v.mean() - 6), o.oid.replace("obj_", ""), fill=(255, 255, 255))
        im.save(path)
    except Exception:  # noqa: BLE001 -- a picture for the console only
        log.debug("marked.png not drawn", exc_info=True)


def capture_frame(label: str = "drop"):
    """One head depth frame and the joints, now, on the Thor -- taken as every look takes its frame
    (scripts/eyes_scene.py's grab_local: capture_view.py in a fresh process, retried if the GDK dies
    first) but without the eyes' models: the drop check's frame (roplay.perception.drop_check). Returns
    a drop_check.Frame, or None (the capture failed: the drop stays unchecked)."""
    import importlib.util

    from roplay.perception.drop_check import Frame
    from roplay.perception.eyes.scene import load_head_frames

    if not (Path.home() / "app" / "env.sh").exists():  # not the Thor (a bench, the tests): no camera to ask
        log.info("[voice] eyes    no robot here: the drop stays unchecked")
        return None
    try:
        spec = importlib.util.spec_from_file_location("roplay_eyes_scene_cli", REPO / "scripts" / "eyes_scene.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        out = data_dir() / "eyes" / "drops" / time.strftime("%Y%m%d_%H%M%S")
        hf = load_head_frames(mod.grab_local(out, label))
    except BaseException as e:  # noqa: BLE001 -- grab_local raises SystemExit when the capture fails
        if isinstance(e, KeyboardInterrupt):
            raise
        log.warning("[voice] eyes    drop-check capture failed: %s", e)
        return None
    return Frame(hf.depth_median(), dict(hf.joints), time.time())


def worker_sock() -> Optional[str]:
    """The warm eyes worker's socket every looker on this robot shares (the session, the console's LOOK NOW, a look
    run by hand): $ROPLAY_EYES_SERVER, else $ROPLAY_DATA/eyes/worker.sock; None when ROPLAY_EYES_SERVER=off."""
    sock = os.environ.get("ROPLAY_EYES_SERVER", EYES_SERVER) or str(data_dir() / "eyes" / "worker.sock")
    return None if sock == "off" else sock


def make_eyes(kind: str, world: Optional[Callable[[], Any]] = None):
    """`--eyes` -> a looker: local (eyes_scene.py --local, the Thor), twin (TwinEyes on `world`), or a
    command line run with the phrase appended that prints `scene: <path>` (a stand-in)."""
    if kind == "local":  # the warm worker unless ROPLAY_EYES_SERVER=off
        return EyesProcess(server=worker_sock())
    if kind == "twin":
        if world is None:
            raise ValueError("twin eyes need the twin's table")
        return TwinEyes(world)
    if kind.startswith("cmd:"):
        args = shlex.split(kind[4:])
        p = EyesProcess(python=args[0], script=args[1] if len(args) > 1 else "")
        p.cmd = args  # no --local: the stand-in decides
        return p
    raise ValueError(f"eyes: local, twin or cmd:<command>, not {kind!r}")


if __name__ == "__main__":  # a quick look from the shell, as the session would take it
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    res = EyesProcess(server=worker_sock()).look(" ".join(sys.argv[1:]) or "the things on the table")  # warm (12-11)
    print(json.dumps(res.to_dict(), indent=1))
