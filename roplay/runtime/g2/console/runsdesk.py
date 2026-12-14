"""The console's Runs page (plan docs/research/console_redesign_1213.md f5, milestone M9; user Q30-33: every kind, grouped
by day, low priority and minimal; our own three.js replay, no Rerun; operator notes on the timeline). Its purpose is
debugging what happened (a fault, a refusal, a bad pick) and the record that turns real runs into twin and data work.

Read only, from what the robot already writes under $ROPLAY_DATA (nothing new is recorded on the robot's side):

    kind      source                                         when (its window on the timeline)
    session   sessions/<YYYYMMDD_HHMMSS>_<persona>.log       the name's start .. the file's last write
              a4/<stamp>_live*.json (a table session record)
    pick      a1/*.json, a4/picks/*.json (+ .traj.json)      the log's "t" (or the name's stamp) .. + its trajectory's
                                                             length (none: the last write, at most RUN_MAX_S)
    play      bench/plays.jsonl (a skill played on the robot) its end minus the played time .. its end
    rally     ping_pong/<time>_<stage>/summary.json          the summary's write, minus RALLY_WINDOW_S
    fault     events/<day>.jsonl, kind fault, what raised    FAULT_PAD_S around the raise (to its clear, if seen)
    run       b2/, calib/ (other saved run logs)             the last write

    GET  /review/list?days=N     every run of the last N days (default LIST_DAYS), newest first, each with its `day`
                                 (the console's local day: the same days as the event day files). Stat-only: no run
                                 file is opened (the fault rows come from the event day files, cached by size+mtime)
    GET  /review/run?id=<id>     one run: its window [t0, t1], what the file says (verdict, why), the event spine's
                                 events inside the window (+EVENT_PAD_S), a session's log lines, the trajectory
                                 sidecar's URL (the page fetches it from /runs), the notes on it
    POST /review/note            {run, t, text}: an operator note at t s into the run, appended to
                                 $ROPLAY_DATA/review/notes.jsonl. It writes that file and nothing else: no command, no
                                 gate, no lease (it moves nothing, like the Ramp's notes)

Update budget (g5): nothing polls. A list or a run is read only when the page asks (opening Runs, Refresh, a click),
every file read in an executor, capped (LIST_MAX rows, LOG_MAX_BYTES of a session log, EVENTS_MAX events). With no
Runs page open this costs the Thor nothing.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from aiohttp import web

from roplay.runtime.g2.console import events as E
from roplay.runtime.g2.console import run_history

KINDS = ("session", "pick", "play", "rally", "fault", "run")
LIST_DAYS = 14  # days the list goes back by default
LIST_DAYS_MAX = 90
LIST_MAX = 500  # rows in one list (newest first)
EVENT_PAD_S = 5.0  # events this long before / after a run's window are its breadcrumbs (plan g1: the trail before)
EVENTS_MAX = 2000  # events handed with one run (a run longer than that: the newest kept, `events_cut` says so)
FAULT_PAD_S = 60.0  # a fault's window: this long before its raise and after it (or its clear)
RALLY_WINDOW_S = 120.0  # a rally stage's window before its summary was written (the stages run a few minutes at most)
RUN_MAX_S = 3600.0  # a pick / run log's window at most (its last write can be much later than the run: a rewrite)
PLAY_WINDOW_S = 10.0  # a play's window when the player didn't say how long it played
LOG_MAX_BYTES = 2_000_000  # a session log's tail read for its lines (a long day's log: the newest part)
LINES_MAX = 4000
NOTE_MAX = 500  # characters of one note
NOTES_FILE = os.path.join("review", "notes.jsonl")
SESSION_DIR = "sessions"
PLAYS_FILE = os.path.join("bench", "plays.jsonl")

_STAMP = re.compile(r"(\d{8})_(\d{6})")
_LOG_LINE = re.compile(r"^(\d\d):(\d\d):(\d\d)(?:\.(\d{1,3}))?\s+(\S+)\s+(\S+)\s?(.*)$")
_SAFE = re.compile(r"^[\w.:/@+-]{1,200}$")


def day_of(at: float) -> str:
    return time.strftime("%Y%m%d", time.localtime(at))


def stamp_time(name: str) -> Optional[float]:
    """The time a YYYYMMDD_HHMMSS in a name stands for (the console's local time), or None."""
    m = _STAMP.search(name)
    if not m:
        return None
    try:
        return time.mktime(time.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S"))
    except (ValueError, OverflowError):
        return None


def _label(name: str) -> str:
    """A run file's name without its stamp and suffix: 20261205_125019_obj_3.json -> obj_3."""
    base = os.path.basename(name).rsplit(".", 1)[0]
    rest = _STAMP.sub("", base).strip("_-")
    return rest or base


def _row(kind: str, rid: str, at: float, label: str, **extra: Any) -> Dict[str, Any]:
    return {"id": f"{kind}:{rid}", "kind": kind, "at": round(at, 3), "day": day_of(at), "label": label, **extra}


# ---- the list (stat-only) -------------------------------------------------------------------------------------------
def session_rows(data: str, since: float) -> List[Dict[str, Any]]:
    d = os.path.join(data, SESSION_DIR)
    out = []
    try:
        names = os.listdir(d)
    except OSError:
        return out
    for n in names:
        if not n.endswith(".log") or n.startswith("."):
            continue
        try:
            mt = os.stat(os.path.join(d, n)).st_mtime
        except OSError:
            continue
        t0 = stamp_time(n) or mt
        if mt >= since:
            out.append(_row("session", n, t0, _label(n), end=round(mt, 3)))
    return out


def file_rows(data: str, since: float) -> List[Dict[str, Any]]:
    """Picks, table session records and other run logs (run_history's listing: the 200 newest), not the rally's."""
    out = []
    for r in run_history.rows(data, None):
        if r["dir"] == "ping_pong" or r["mtime"] < since:
            continue
        name = r["name"]
        picks = r["dir"] == "a1" or name.startswith("a4/picks/")
        kind = "pick" if picks else "session" if r["dir"] == "a4" else "run"
        t0 = stamp_time(name) or r["mtime"]
        out.append(_row(kind, name, t0, _label(name) if picks else f"{r['dir']}: {_label(name)}", end=round(r["mtime"], 3),
                        has3d=bool(r.get("traj"))))
    return out


def _jsonl(path: str, keep: Optional[int] = None) -> List[Dict[str, Any]]:
    out = []
    try:
        with open(path) as f:
            for ln in f:
                try:
                    e = json.loads(ln)
                except ValueError:
                    continue
                if isinstance(e, dict):
                    out.append(e)
    except OSError:
        return []
    return out[-keep:] if keep else out


def play_rows(data: str, since: float) -> List[Dict[str, Any]]:
    out = []
    for e in _jsonl(os.path.join(data, PLAYS_FILE)):
        at = e.get("at")
        if not isinstance(at, (int, float)) or at < since or not e.get("skill"):
            continue
        out.append(_row("play", f"{at:.3f}", at, str(e["skill"]), ok=bool(e.get("ok")), why=str(e.get("why") or "")[:200]))
    return out


def rally_rows(data: str, since: float) -> List[Dict[str, Any]]:
    from roplay.runtime.g2 import rally_status as RS

    return [_row("rally", r["name"], r["at"], f"{r['stage']}", ok=bool(r["pass"]), why=", ".join(r["failed"][:4]))
            for r in RS.runs(data, LIST_MAX) if r["at"] >= since]


class DayFiles:
    """The event day files, parsed once per (size, mtime): the fault rows and a run's events both read them."""

    def __init__(self) -> None:
        self._cache: Dict[str, Tuple[Tuple[int, float], List[Dict[str, Any]]]] = {}

    def events(self, data: str, day: str) -> List[Dict[str, Any]]:
        path = os.path.join(data, E.DAY_DIR, day + ".jsonl")
        try:
            st = os.stat(path)
        except OSError:
            self._cache.pop(path, None)
            return []
        key = (st.st_size, st.st_mtime)
        hit = self._cache.get(path)
        if hit and hit[0] == key:
            return hit[1]
        evs = _jsonl(path)
        self._cache[path] = (key, evs)
        return evs

    def days(self, data: str, t0: float, t1: float) -> List[str]:
        out, t = [], t0
        while True:
            d = day_of(t)
            if not out or out[-1] != d:
                out.append(d)
            if t >= t1:
                break
            t = min(t1, t + 86400.0)
        return out

    def between(self, data: str, t0: float, t1: float) -> List[Dict[str, Any]]:
        return [e for d in self.days(data, t0, t1) for e in self.events(data, d)
                if isinstance(e.get("at"), (int, float)) and t0 <= e["at"] <= t1]


def fault_rows(data: str, since: float, files: DayFiles, now: float) -> List[Dict[str, Any]]:
    out = []
    for e in files.between(data, since, now):
        if e.get("kind") == "fault" and e.get("what") == "raised":
            text = str(e.get("text") or e.get("id") or "fault")
            out.append(_row("fault", f"{e['at']:.3f}:{e.get('id') or ''}", e["at"], text[:120], ok=False,
                            code=e.get("code"), fault=e.get("id")))
    return out


def list_runs(data: str, days: int, files: DayFiles, now: Optional[float] = None) -> Dict[str, Any]:
    now = time.time() if now is None else now
    since = now - max(1, min(LIST_DAYS_MAX, days)) * 86400.0
    rows: List[Dict[str, Any]] = []
    for f in (session_rows, file_rows, play_rows, rally_rows):
        rows += f(data, since)
    rows += fault_rows(data, since, files, now)
    rows.sort(key=lambda r: r["at"], reverse=True)
    notes: Dict[str, int] = {}
    for n in _jsonl(os.path.join(data, NOTES_FILE)):
        notes[str(n.get("run"))] = notes.get(str(n.get("run")), 0) + 1
    for r in rows:
        if r["id"] in notes:
            r["notes"] = notes[r["id"]]
    return {"runs": rows[:LIST_MAX], "cut": len(rows) > LIST_MAX, "days": days, "now": now, "kinds": list(KINDS)}


# ---- one run ---------------------------------------------------------------------------------------------------------
def log_lines(path: str, t0: float) -> Tuple[List[Dict[str, Any]], bool]:
    """A session log's lines with their times: HH:MM:SS.mmm on t0's day, a day added each time the clock goes back
    (a session past midnight). The newest LOG_MAX_BYTES / LINES_MAX only (`cut`)."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            if size > LOG_MAX_BYTES:
                f.seek(size - LOG_MAX_BYTES)
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return [], False
    cut = size > LOG_MAX_BYTES
    rows = text.splitlines()[1 if cut else 0:]
    if len(rows) > LINES_MAX:
        rows, cut = rows[-LINES_MAX:], True
    lt = time.localtime(t0)
    midnight = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 0, 0, 0, 0, 0, -1))
    out, day, last = [], 0.0, None
    for ln in rows:
        m = _LOG_LINE.match(ln)
        if not m:
            if out:  # a continuation (a traceback): kept on the line before
                out[-1]["msg"] += "\n" + ln[:400]
            continue
        s = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int((m.group(4) or "0").ljust(3, "0")) / 1e3
        if last is not None and s + 1.0 < last:
            day += 86400.0
        last = s
        out.append({"at": round(midnight + day + s, 3), "lvl": m.group(5), "src": m.group(6), "msg": m.group(7)[:600]})
    return out, cut


def _read_json(path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def traj_seconds(f: Optional[Dict[str, Any]]) -> float:
    """The longer of a .traj.json's rehearsal and real run, s (0: none)."""
    best = 0.0
    for k in ("rehearsal", "real"):
        tr = (f or {}).get(k)
        ts = tr.get("t") if isinstance(tr, dict) else None
        if isinstance(ts, list) and len(ts) > 1 and all(isinstance(x, (int, float)) for x in (ts[0], ts[-1])):
            best = max(best, float(ts[-1]) - float(ts[0]))
    return best


def _pick_detail(log: Dict[str, Any]) -> Dict[str, Any]:
    reh, real = log.get("rehearsal") or {}, log.get("real") or {}
    out: Dict[str, Any] = {"item": log.get("item"), "label": log.get("label")}
    if isinstance(reh, dict) and reh:
        out["rehearsal"] = {k: reh.get(k) for k in ("ok", "why", "summary", "grip") if k in reh}
    if isinstance(real, dict) and real:
        out["real"] = {k: real.get(k) for k in ("ok", "verdict", "why") if k in real}
    return out


def verdict_of(kind: str, detail: Dict[str, Any]) -> Tuple[Optional[bool], str]:
    """ok (None: no verdict) and the why, as the list and the header show it."""
    if kind == "pick":
        real, reh = detail.get("real") or {}, detail.get("rehearsal") or {}
        if real:
            return bool(real.get("ok")), str(real.get("verdict") or real.get("why") or "")
        if reh:
            return bool(reh.get("ok")), "rehearsal: " + str(reh.get("why") or "")
    if kind == "play":
        return bool(detail.get("ok")), str(detail.get("why") or "")
    if kind == "rally":
        failed = [k for k, v in (detail.get("lines") or {}).items() if not v.get("ok")]
        return bool(detail.get("pass")), ("failed: " + ", ".join(failed)) if failed else "every line passed"
    if kind == "fault":
        return False, str(detail.get("text") or detail.get("id") or "")
    return None, ""


def notes_for(data: str, rid: str) -> List[Dict[str, Any]]:
    return [n for n in _jsonl(os.path.join(data, NOTES_FILE)) if n.get("run") == rid]


def run_view(data: str, rid: str, files: DayFiles) -> Optional[Dict[str, Any]]:
    """One run as the page replays it, or None (no such run)."""
    kind, _, ref = rid.partition(":")
    if kind not in KINDS or not ref or not _SAFE.match(ref) or ".." in ref:
        return None
    out: Dict[str, Any] = {"id": rid, "kind": kind, "ref": ref, "detail": {}, "lines": [], "traj": None}
    if kind == "session" and ref.endswith(".log"):
        path = os.path.join(data, SESSION_DIR, ref)
        if not os.path.isfile(path) or "/" in ref:
            return None
        t0 = stamp_time(ref) or os.path.getmtime(path)
        t1 = max(t0, os.path.getmtime(path))
        out["lines"], out["lines_cut"] = log_lines(path, t0)
        out["label"] = _label(ref)
    elif kind in ("pick", "session", "run"):
        d, _, name = ref.partition("/")
        path = run_history.file_path(data, d, name)
        if path is None:
            return None
        log = _read_json(path) if path.endswith(".json") else None
        mt = os.path.getmtime(path)
        t0 = stamp_time(ref) or mt
        if log and isinstance(log.get("t"), str):
            try:
                t0 = time.mktime(time.strptime(log["t"][:19], "%Y-%m-%d %H:%M:%S"))
            except ValueError:
                pass
        t1 = max(t0, mt)
        out["label"] = _label(ref)
        if log:
            out["detail"] = _pick_detail(log) if kind == "pick" else {k: log.get(k) for k in ("persona", "real", "wall_s") if k in log}
            if log.get("scene") and isinstance(log["scene"], dict):
                out["scene"] = log["scene"]
        side = f"{path[:-5]}.traj.json" if path.endswith(".json") else None
        if side and os.path.isfile(side):
            out["traj"] = f"{d}/{name[:-5]}.traj.json"
            dur = traj_seconds(_read_json(side))
            if dur:  # the run is its trajectory, from the log's start (a log rewritten later says nothing of its length)
                t1 = t0 + dur
        t1 = min(t1, t0 + RUN_MAX_S)
    elif kind == "play":
        try:
            at = float(ref)
        except ValueError:
            return None
        e = next((e for e in _jsonl(os.path.join(data, PLAYS_FILE)) if isinstance(e.get("at"), (int, float))
                  and abs(e["at"] - at) < 1e-3), None)
        if e is None:
            return None
        played = (e.get("times") or {}).get("played_s") if isinstance(e.get("times"), dict) else None
        t1, t0 = at, at - float(played or PLAY_WINDOW_S)
        out["label"] = str(e.get("skill"))
        out["detail"] = {k: e.get(k) for k in ("skill", "ok", "why", "run", "speed_mode") if k in e}
    elif kind == "rally":
        from roplay.runtime.g2 import rally_status as RS

        if "/" in ref:
            return None
        s = RS.summary(os.path.join(data, RS.RUNS_DIR, ref))
        if s is None:
            return None
        t1, t0 = s["at"], s["at"] - RALLY_WINDOW_S
        out["label"] = s["stage"]
        out["detail"] = {"pass": s["pass"], "lines": s["lines"], **s["extra"]}
    else:  # fault
        at_s, _, fid = ref.partition(":")
        try:
            at = float(at_s)
        except ValueError:
            return None
        near = files.between(data, at - 1.0, at + 1.0)
        raised = next((e for e in near if e.get("kind") == "fault" and e.get("what") == "raised" and abs(e["at"] - at) < 1e-3), None)
        if raised is None:
            return None
        later = [e for e in files.between(data, at, at + 6 * 3600.0) if e.get("kind") == "fault"
                 and e.get("id") == raised.get("id") and e.get("what") in ("cleared", "clear_run")]
        end = later[0]["at"] if later else at
        t0, t1 = at - FAULT_PAD_S, end + FAULT_PAD_S
        out["label"] = str(raised.get("text") or fid)
        out["detail"] = {k: raised.get(k) for k in ("id", "code", "text", "state") if k in raised}
        out["detail"]["cleared_at"] = end if later else None
    evs = files.between(data, t0 - EVENT_PAD_S, t1 + EVENT_PAD_S)
    out["events_cut"] = len(evs) > EVENTS_MAX
    out["events"] = evs[-EVENTS_MAX:]
    out["t0"], out["t1"] = round(t0, 3), round(t1, 3)
    out["ok"], out["why"] = verdict_of(kind, out["detail"])
    out["notes"] = notes_for(data, rid)
    return out


def add_note(data: str, m: Dict[str, Any], by_page: Optional[str] = None, now: Optional[float] = None) -> Dict[str, Any]:
    rid, text = str(m.get("run") or ""), str(m.get("text") or "").strip()
    kind = rid.partition(":")[0]
    if kind not in KINDS or not _SAFE.match(rid.partition(":")[2] or "-"):
        raise ValueError("which run? (run: <kind>:<id> from /review/list)")
    if not text:
        raise ValueError("an empty note")
    t = m.get("t")
    if not isinstance(t, (int, float)) or t != t or t < 0:
        raise ValueError("t: seconds into the run")
    note = {"run": rid, "t": round(float(t), 3), "text": text[:NOTE_MAX], "at": round(time.time() if now is None else now, 3),
            "by_page": by_page}
    path = os.path.join(data, NOTES_FILE)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(note) + "\n")
    return note


class RunsDesk:
    def __init__(self, console: Any, origin_ok):
        self.c, self.origin_ok = console, origin_ok
        self.files = DayFiles()

    async def list_h(self, request: web.Request) -> web.StreamResponse:
        try:
            days = int(request.query.get("days") or LIST_DAYS)
        except ValueError:
            raise web.HTTPBadRequest(text="days: a whole number")
        out = await asyncio.get_running_loop().run_in_executor(None, list_runs, self.c.data, days, self.files)
        return web.json_response(out, headers={"Cache-Control": "no-store"})

    async def run_h(self, request: web.Request) -> web.StreamResponse:
        rid = request.query.get("id") or ""
        out = await asyncio.get_running_loop().run_in_executor(None, run_view, self.c.data, rid, self.files)
        if out is None:
            raise web.HTTPNotFound(text=f"no run {rid!r}")
        return web.json_response(out, headers={"Cache-Control": "no-store"}, dumps=lambda o: json.dumps(o, default=str))

    async def note_h(self, request: web.Request) -> web.StreamResponse:
        if not self.origin_ok(request.headers.get("Origin"), request.headers.get("Host")):
            return web.Response(status=403, text="console: other origins may not write")
        try:
            m = await request.json()
            if not isinstance(m, dict):
                raise ValueError("not an object")
            note = await asyncio.get_running_loop().run_in_executor(None, add_note, self.c.data, m, m.get("page"))
        except (ValueError, TypeError) as e:
            return web.Response(status=400, text=str(e))
        except OSError as e:
            return web.Response(status=500, text=f"not saved: {e}")
        return web.json_response(note)

    def install(self, app: web.Application) -> None:
        app.router.add_get("/review/list", self.list_h)
        app.router.add_get("/review/run", self.run_h)
        app.router.add_post("/review/note", self.note_h)


def install(app: web.Application, console: Any, origin_ok) -> RunsDesk:
    d = RunsDesk(console, origin_ok)
    console.runsdesk = d
    d.install(app)
    return d
