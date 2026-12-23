"""The nav lane <-> console link: one status file the lane writes, one command inbox the console writes (console plan
docs/research/console_redesign_1213.md f4 / M10; user Q35: voice plus hold-to-go buttons, Q36: places taught by voice
and by clicking the map).

The base's tools run inside the voice process (roplay.social.nav_lane: NavTools on a driver). The console is another
process; like the arm's status (roplay.runtime.g2.arm_status) the two talk through small files on tmpfs, in the gate's
own directory (motion_gate.gate_dir: `$ROPLAY_GATE_DIR`, else /dev/shm):

- **status** (`roplay_nav_live.json`, `$ROPLAY_NAV_STATUS`): written by the lane -- where the base is (map frame), the
  job running (`go_to:<place>` / `follow`) with its target and when it began, how the last one ended, the known places,
  and its answers to the console's commands (`acks`). STATUS_MOVING_S while a job runs, STATUS_IDLE_S otherwise (its
  age is the console's NoData: older than FRESH_S = no lane).
- **inbox** (`roplay_nav_inbox.json`, `$ROPLAY_NAV_INBOX`): written by the console -- the last INBOX_KEEP commands, each
  with a `seq` and the time it was sent. The lane runs each new one once. A command older than CMD_MAX_AGE_S when the
  lane reads it is dropped (acked "stale"): a late "go" never drives. Commands already there when the lane starts are
  history, never run.

Commands: go_to {place}, follow, stop {why}, teach {name, pose?} (no pose: where the base stands now), forget {name}.
The console has already checked the gate, the lease and the session; the lane checks again what it owns (the place
is known, nothing else moving for a teach) and NavTools answers exactly as it answers the voice.

**The gate, below the tools.** While the link is on, the lane reads the motion gate every POLL_S: a closed gate (PAUSE,
STOP, the dead-man) stops a running base job at once -- the twin's base too, so the console's PAUSE means the same for
a drive as for an arm.

**Places persist.** `load_taught` merges `<ROPLAY_PLACES_DIR>/<map_id>/places.json` (the taught ones; venue stations
come from the venue file) into the lane's PlaceMap and points its saves there, so a place taught by voice or by the
console survives the session; the console writes the same file itself only while no lane runs (one writer at a time).

Cost: the lane's thread stats the inbox and reads the gate 1/POLL_S times a second (two tmpfs reads) and writes ~2 KB
of JSON at most 1/STATUS_MOVING_S times a second. Nothing on the robot's servo path.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

STATUS_FILE, STATUS_ENV = "roplay_nav_live.json", "ROPLAY_NAV_STATUS"
INBOX_FILE, INBOX_ENV = "roplay_nav_inbox.json", "ROPLAY_NAV_INBOX"
PLACES_ENV = "ROPLAY_PLACES_DIR"  # the taught places' root (the console's $ROPLAY_DATA/places)
LINK_ENV = "ROPLAY_NAV_LINK"  # "1": the session runs the link (the console sets it; a bare twin run does not)
VERSION = 1
POLL_S = 0.1  # s, the lane's tick: the inbox and the gate
STATUS_MOVING_S = 0.2  # s between two status writes while the base has a job (5 Hz: the map's robot moves smoothly)
STATUS_IDLE_S = 1.0  # s between two status writes with no job (its age only)
FRESH_S = 3.0  # s: a status older than this means no lane (the console's NoData)
CMD_MAX_AGE_S = 2.0  # s: a command older than this when the lane reads it is dropped, never run late
INBOX_KEEP = 8  # commands kept in the inbox (the lane runs every new seq, so a burst within one tick is not lost)
ACKS_KEEP = 8  # answers kept in the status
CMDS = ("go_to", "follow", "stop", "teach", "forget", "landmark")  # landmark: accept / rename / reject (navigation 3)
NAME_MAX = 40  # characters of a place's name (as the console's station names)


def _dir(env) -> str:
    from roplay.runtime.g2.motion_gate import gate_dir

    return gate_dir(env)


def status_path(env=None) -> str:
    e = os.environ if env is None else env
    return e.get(STATUS_ENV) or os.path.join(_dir(e), STATUS_FILE)


def inbox_path(env=None) -> str:
    e = os.environ if env is None else env
    return e.get(INBOX_ENV) or os.path.join(_dir(e), INBOX_FILE)


def places_file(root: str | Path, map_id: str) -> Path:
    return Path(root) / str(map_id) / "places.json"


def read_json(path: str | Path) -> Optional[Dict[str, Any]]:
    """The file's dict, or None (missing, half-written, not a dict)."""
    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def write_json(path: str | Path, d: Dict[str, Any]) -> None:
    """Atomically (tmp + rename): a reader never sees half a file."""
    path = str(path)
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, separators=(",", ":"), default=str)
    os.replace(tmp, path)


def fresh(status: Optional[Dict[str, Any]], now: Optional[float] = None) -> bool:
    """A lane is running: its status is recent."""
    if not status or not isinstance(status.get("at"), (int, float)):
        return False
    return (now if now is not None else time.time()) - status["at"] <= FRESH_S


_post_lock = threading.Lock()


def post(path: str | Path, cmd: str, clock: Callable[[], float] = time.time, **args: Any) -> int:
    """Console side: one command into the inbox. Returns its seq (one higher than any there)."""
    assert cmd in CMDS, cmd
    with _post_lock:
        d = read_json(path) or {}
        cmds = [c for c in d.get("cmds", []) if isinstance(c, dict) and isinstance(c.get("seq"), int)]
        seq = max([c["seq"] for c in cmds] + [int(d.get("seq") or 0)]) + 1
        cmds = (cmds + [{"seq": seq, "cmd": cmd, "args": args, "at": clock()}])[-INBOX_KEEP:]
        write_json(path, {"v": VERSION, "seq": seq, "cmds": cmds})
    return seq


PLACE_SPOT_KEYS = ("standoff", "stand_off", "approach", "final", "dock")  # nav4: a place's stand-off / final spots,
#   passed on as they are when the Place (or its anchor) has them (the arrive step adds them; Places reads them tolerantly)


def place_dict(p) -> Dict[str, Any]:
    out = {"name": p.name, "pose": [round(float(v), 3) for v in p.pose], "kind": p.kind, "aliases": list(p.aliases)}
    for k in PLACE_SPOT_KEYS:
        v = getattr(p, k, None)
        v = v if v is not None else (getattr(p, "anchor", None) or {}).get(k)
        if v is not None:
            out[k] = [round(float(x), 3) for x in v] if isinstance(v, (list, tuple)) else v
    return out


def load_taught(places, root: Optional[str | Path]) -> Optional[Path]:
    """Merge the taught places of `places.map_id` from `root` into `places` (venue stations stay the venue's) and
    point its saves there. Returns the file, or None (no root)."""
    if not root:
        return None
    from roplay.runtime.navigation.places import Place

    f = places_file(root, places.map_id)
    d = read_json(f) or {}
    for x in d.get("places", []):
        try:
            if x.get("kind") == "station" or x.get("name") in places.places:
                continue  # (the venue's own stations come from the venue file, never a stale copy)
            x = dict(x, pose=tuple(x["pose"]))
            places.places[x["name"]] = Place(**x)
        except (TypeError, KeyError):
            continue
    places.path = f
    return f


class Lane:
    """The lane side: runs the console's commands on `tools` (NavTools), stops a job when the gate closes, writes the
    status. `gate()` -> None when motion may run, else (kind, why) (motion_gate.state). `on_places()` after a place was
    taught or forgotten (the brain's go_to description). `clock` is wall time (the console compares ages)."""

    def __init__(self, tools, map_id: str, status: str, inbox: str, gate: Optional[Callable[[], Any]] = None,
                 on_places: Optional[Callable[[], None]] = None, driver_kind: str = "twin",
                 clock: Callable[[], float] = time.time, map_info: Optional[Dict[str, Any]] = None):
        self.tools, self.map_id, self.status_p, self.inbox_p = tools, str(map_id), status, inbox
        self.map_info = map_info  # the robot's map (vendor grid: origin, resolution, size) for the console; None: twin
        self.gate, self.on_places, self.driver_kind, self.clock = gate, on_places, driver_kind, clock
        self.acks: List[Dict[str, Any]] = []
        self.last: Optional[Dict[str, Any]] = None  # how the last job ended
        self.job_name: Optional[str] = None
        self.job_since: Optional[float] = None
        self.start_dist: Optional[float] = None
        self.stop_why: Optional[str] = None
        self._seen = int((read_json(inbox) or {}).get("seq") or 0)  # commands from before the lane: history
        self._written = 0.0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.errors = 0

    # --- the thread ---------------------------------------------------------------------------------------------
    def start(self) -> "Lane":
        self._thread = threading.Thread(target=self._run, name="nav-link", daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(1.0)

    def _run(self) -> None:
        while not self._stop.wait(POLL_S):
            try:
                self.tick()
            except Exception:  # noqa: BLE001 -- the link never takes the voice session down
                self.errors += 1

    # --- one tick ----------------------------------------------------------------------------------------------
    def tick(self) -> None:
        now = self.clock()
        self._gate_check()
        for c in self._new_cmds():
            self._ack(c, *self._run_cmd(c, now))
        self._follow_job(now)
        due = STATUS_MOVING_S if self.job_name else STATUS_IDLE_S
        if now - self._written >= due or self._dirty:
            self.write(now)

    _dirty = True

    def _gate_check(self) -> None:
        if self.gate is None:
            return
        g = self.gate()
        if g is not None and self.tools.job():
            why = f"console: {g[0].upper()}" + (f" ({g[1]})" if len(g) > 1 and g[1] else "")
            if self.tools.stop(why):
                self.stop_why = why
                self._dirty = True

    def _new_cmds(self) -> List[Dict[str, Any]]:
        d = read_json(self.inbox_p) or {}
        if int(d.get("seq") or 0) <= self._seen:
            return []
        out = sorted((c for c in d.get("cmds", []) if isinstance(c, dict) and isinstance(c.get("seq"), int)
                      and c["seq"] > self._seen), key=lambda c: c["seq"])
        self._seen = int(d["seq"])
        return out

    def _run_cmd(self, c: Dict[str, Any], now: float) -> Tuple[str, str]:
        """(status, words) for one console command."""
        cmd, args = c.get("cmd"), c.get("args") or {}
        if not isinstance(c.get("at"), (int, float)) or now - c["at"] > CMD_MAX_AGE_S:
            return "stale", f"dropped: sent {now - float(c.get('at') or 0):.1f} s ago (a late command never runs)"
        t = self.tools
        if cmd == "go_to":
            r = t.go_to(str(args.get("place", "")))
            return r.status, r.say
        if cmd == "follow":
            r = t.follow()
            return r.status, r.say
        if cmd == "stop":
            why = f"console: {args.get('why') or 'stop'}"
            if t.stop(why):
                self.stop_why = why
                return "done", "stopped"
            return "done", "nothing was moving"
        if cmd == "teach":
            name, pose = str(args.get("name", ""))[:NAME_MAX], args.get("pose")
            if pose is None:
                r = t.remember_place(name)
                ok = r.status == "done"
            else:
                try:
                    x, y, yaw = (float(v) for v in pose)
                    if not all(math.isfinite(v) for v in (x, y, yaw)):
                        raise ValueError("a place needs numbers")
                    p = t.places.teach(name, (x, y, yaw))
                    r, ok = None, True
                    said = f"Got it: the {p.name} is there."
                except (TypeError, ValueError) as e:
                    return "refused", str(e).capitalize() + "."
            if ok:
                self._places_changed()
            return (r.status, r.say) if r is not None else ("done", said)
        if cmd == "forget":
            name = str(args.get("name", ""))
            p = t.places.resolve(name)
            if p is None:
                return "refused", f"no place called {name!r}"
            if p.kind == "station":
                return "refused", f"'{p.name}' is a venue station (it comes from the venue file)"
            t.places.forget(p.name)
            self._places_changed()
            return "done", f"forgot the {p.name}"
        if cmd == "landmark":
            from roplay.runtime.navigation.landmarks import landmark_cmd

            path = getattr(t.places, "path", None)
            st, said = landmark_cmd(Path(path).parent.parent if path else None, t.places, str(args.get("op", "")),
                                    str(args.get("id", "")), (str(args["name"])[:NAME_MAX] if args.get("name") else None))
            if st == "done":
                self._places_changed()
            return st, said
        return "refused", f"unknown command {cmd!r}"

    def _places_changed(self) -> None:
        self._dirty = True
        if self.on_places is not None:
            try:
                self.on_places()
            except Exception:  # noqa: BLE001
                self.errors += 1

    def _ack(self, c: Dict[str, Any], status: str, say: str) -> None:
        self.acks = (self.acks + [{"seq": c.get("seq"), "cmd": c.get("cmd"), "args": c.get("args") or {},
                                   "status": status, "say": say, "at": self.clock()}])[-ACKS_KEEP:]
        self._dirty = True

    def _follow_job(self, now: float) -> None:
        """Notice a job start / end (NavTools runs it on its own thread)."""
        name = self.tools.job()
        if name == self.job_name:
            return
        if self.job_name is not None:  # the one we followed ended (or was replaced)
            j = self.tools.current() if hasattr(self.tools, "current") else None
            res = getattr(j, "result", None) if j is not None and j.name == self.job_name else None
            status = getattr(res, "status", None) or ("replaced" if name else "ended")
            why = getattr(res, "why", "") or ""
            if status == "stopped" and self.stop_why:
                why = self.stop_why
            self.last = {"job": self.job_name, "status": status, "why": why, "at": now,
                         "secs": round(now - (self.job_since or now), 1)}
        self.job_name, self.job_since, self.stop_why = name, (now if name else None), None
        tgt, here = self.target(), self.pose()
        self.start_dist = math.dist(here[:2], tgt["pose"][:2]) if tgt and here else None
        self._dirty = True

    # --- the status --------------------------------------------------------------------------------------------
    def pose(self) -> Optional[Tuple[float, float, float]]:
        """Where the base is (None: the robot's driver doesn't know: not localised). A robot driver's `status_pose` is
        its last read pose, localised or not; its `pose()` raises when it isn't sure (remember_place refuses)."""
        d = self.tools.driver
        try:
            p = d.status_pose() if hasattr(d, "status_pose") else d.pose()
        except ValueError:
            return None
        return tuple(float(v) for v in p) if p is not None else None  # type: ignore[return-value]

    def target(self) -> Optional[Dict[str, Any]]:
        if not self.job_name or not self.job_name.startswith("go_to:"):
            return None
        p = self.tools.places.resolve(self.job_name[len("go_to:"):])
        return {"name": p.name, "pose": [round(float(v), 3) for v in p.pose]} if p else None

    def snapshot(self, now: float) -> Dict[str, Any]:
        d = self.tools.driver
        base = getattr(d, "base", None)
        lim = getattr(base, "lim", None)
        here = self.pose()
        robot = d.status() if callable(getattr(d, "status", None)) else None  # (real_nav: localisation, mode, speed)
        speed = robot["speed"] if robot else round(float(getattr(base, "v", 0.0)), 3) if base is not None else None
        return {"v": VERSION, "at": now, "map_id": self.map_id, "driver": self.driver_kind,
                "pose": [round(here[0], 3), round(here[1], 3), round(here[2], 4)] if here else None,
                "speed": speed,
                "lim": robot["lim"] if robot else {"vx": lim.vx, "wz": lim.wz} if lim is not None else None,
                "robot": robot, "map": self.map_info,
                "job": self.job_name, "since": self.job_since, "target": self.target(), "start_dist": self.start_dist,
                "last": self.last, "can_follow": bool(getattr(d, "can_follow", lambda: False)()),
                "places": [place_dict(p) for p in sorted(self.tools.places.places.values(), key=lambda p: p.name)],
                "places_file": str(self.tools.places.path) if getattr(self.tools.places, "path", None) else None,
                "acks": self.acks, "errors": self.errors}

    def write(self, now: Optional[float] = None) -> None:
        now = self.clock() if now is None else now
        write_json(self.status_p, self.snapshot(now))
        self._written, self._dirty = now, False


def start_for(tools, map_id: str, on_places: Optional[Callable[[], None]] = None, env=None,
              gate: Optional[Callable[[], Any]] = None, map_info: Optional[Dict[str, Any]] = None) -> Lane:
    """The lane for a session: the paths from the environment, the gate's own state as the gate check. The driver's
    `kind` ("robot": real_nav) goes into the status (the console then drives the real base through it)."""
    e = os.environ if env is None else env
    if gate is None:
        from roplay.runtime.g2 import motion_gate

        gate = motion_gate.state
    return Lane(tools, map_id, status_path(e), inbox_path(e), gate=gate, on_places=on_places,
                driver_kind=getattr(tools.driver, "kind", "twin"), map_info=map_info).start()
