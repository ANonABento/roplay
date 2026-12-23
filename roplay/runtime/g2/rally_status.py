"""A ping-pong stage's live status for the operator console (plan docs/research/console_redesign_1213.md f1 Rally, M11;
user Q38/39: a Rally layout in Live, stages started by script at first). Read-only publishing, never an input to
anything -- like the arm's status (arm_status.py), and written the same way: one small JSON file on tmpfs in the gate's
directory (`$ROPLAY_RALLY_STATUS` names another path, "0" turns it off), atomically, from a writer thread fed with the
newest dict (`offer` never blocks), at most 1/PERIOD_S times a second.

The stage scripts (scripts/play_rally_robot.py: check / sensors / paddle / glide / zone, docs/research/
ping_pong_robot_day.md) don't publish yet: that is a few-line hook in the script (the rally code belongs to the ping-pong
work; this module is the contract they call). Until then the console shows what the stages already write --
`$ROPLAY_DATA/ping_pong/<time>_<stage>/summary.json`, every pass line (`runs`, `summary`) -- and who holds the arm
(the motion gate's activity / the lock owner: the owner chip).

The status, table frame (roplay.rally.geometry: origin at the table's centre, +x from the robot toward the person, +y
the robot's left, +z up; metres, robot-clock seconds):

    {"v": 1, "at": t, "stage": "glide", "run": "20261214_101500_glide", "script": "play_rally_robot.py", "t0": t,
     "state": "running" | "holding" | "point" | "done" | "aborted", "step": "stop: person",     (the prompt now)
     "ball":   {"track": [[t, x, y, z], ...] (newest BALL_KEEP), "pred": [[x, y, z], ...], "seen_age_s": s},
     "stroke": {"plan": [[x, y, z], ...] (the blade centre's planned path), "zone": "forehand", "kind": "hold" | "swing"},
     "paddle": {"p": [x, y, z], "table_clear_m": m, "table_dist_m": m, "net_clear_m": m},
     "person": {"near_m": m | None, "stop": bool, "sources": {"head": age_s, "lidar_f": age_s, "lidar_b": age_s},
                "silent_s": s (a source silent this long is a stop)},
     "lines":  {name: {"value", "need", "ok"}}     (the stage's pass lines so far, as summary.json has them),
     "refused": [{"at": t, "why": "..."}],         (the rally gate's refusals, newest REFUSED_KEEP)
     -- optional, asked of the rally side (console polish 12-14 #8; the console shows "—" and why until they come) --
     "title": "..."                                (the stage's own name for the page; else the stage id is shown)
     "score": {"rally_hits": n, "best_rally": n, "returns": n, "balls": n, "last_miss": "..."}}  (this run so far)

What a player cares about (console polish 12-14 #8) is also read from a finished run's summary.json `points` (one row per
ball, as the zone stage writes: {"zone", "outcome", "abort", "notes", "hit"}; a twin run's rows may carry
roplay.rally.metrics' "returned"): `tally` turns them into returns / balls, the best and the last rally, the last miss.

Cost on the robot: `offer` swaps one reference; the thread does json + one tmpfs write at most 10 times a second
(~3 KB with the track). The console reads it only while a page is open, only when it changed.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from roplay.runtime.g2.arm_status import Writer
from roplay.runtime.g2.swallowed import swallowed

FILE = "roplay_rally_live.json"
ENV = "ROPLAY_RALLY_STATUS"
VERSION = 1
PERIOD_S = 0.1  # 10 Hz at most: a ball flight is ~0.5-1 s, so the track shows ~5-10 points per flight on the page
FRESH_S = 2.0  # an older status: no stage is publishing (the console's NoData)
BALL_KEEP = 60  # track points kept (~2 s at 30 Hz stereo)
REFUSED_KEEP = 5
RUNS_DIR = "ping_pong"  # $ROPLAY_DATA/ping_pong/<time>_<stage>/summary.json (play_rally_robot.out_dir)
RUNS_MAX = 30  # runs listed (newest first)
STAGES = {  # the runbook's stages (docs/research/ping_pong_robot_day.md), in order; anything else is listed as is
    "setup": "setup: the table found, the head aimed (no motion)",
    "check": "0a check: every source delivers, the stereo calibration (no motion)",
    "sensors": "0b sensors: a guided recording with live checks (no motion)",
    "analyse": "0c analyse: the recording replayed (laptop or Thor)",
    "paddle": "1a paddle vs the model: tape, within 1 cm (no motion)",
    "glide": "1b glide + every stop tested, 0.3 rad/s",
    "zone": "2 the zone game (rung 0), 0.3 rad/s, with balls",
}


def path(env=None) -> Optional[str]:
    e = os.environ if env is None else env
    p = e.get(ENV)
    if p in ("0", "off"):
        return None
    from roplay.runtime.g2.motion_gate import gate_dir

    return p or os.path.join(gate_dir(e), FILE)


class Publisher:
    """The stage script's side: `offer(**fields)` from its loop (rate-limited here). Every failure is swallowed."""

    def __init__(self, stage: str, run: str = "", script: str = "play_rally_robot.py", env=None,
                 clock=time.time):
        self.p = path(env)
        self.base = {"v": VERSION, "stage": stage, "run": run, "script": script, "t0": clock()}
        self.clock = clock
        self.fields: Dict[str, Any] = {"state": "running"}
        self.track: List[List[float]] = []
        self.refused: List[Dict[str, Any]] = []
        self._last = 0.0
        self.writer = Writer(self.p) if self.p else None

    def ball(self, t: float, xyz) -> None:
        """One tracked ball position (table frame): kept for the track, sent with the next offer."""
        self.track = (self.track + [[round(float(t), 3)] + [round(float(v), 4) for v in xyz]])[-BALL_KEEP:]

    def refuse(self, why: str) -> None:
        self.refused = (self.refused + [{"at": round(self.clock(), 3), "why": str(why)}])[-REFUSED_KEEP:]
        self.offer(force=True)

    def offer(self, force: bool = False, **fields: Any) -> None:
        self.fields.update(fields)
        now = self.clock()
        if self.writer is None or (not force and now - self._last < PERIOD_S):
            return
        self._last = now
        ball = dict(self.fields.get("ball") or {}, track=self.track)
        try:
            self.writer.offer({**self.base, **self.fields, "ball": ball, "refused": self.refused, "at": now})
        except Exception as swx:  # noqa: BLE001 -- a status file is never worth anything else
            swallowed("rally status: write", swx)

    def done(self, state: str = "done") -> None:
        self.offer(force=True, state=state)


# ---- the console's side: read, never write
def read(p: Optional[str]) -> Optional[Dict[str, Any]]:
    if not p:
        return None
    try:
        with open(p) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def fresh(d: Optional[Dict[str, Any]], now: Optional[float] = None) -> bool:
    return bool(d) and isinstance(d.get("at"), (int, float)) and (now or time.time()) - d["at"] <= FRESH_S


def stage_of(name: str) -> str:
    """'20261214_101500_glide' -> 'glide'; '20261214_101500_glide_2' -> 'glide'."""
    parts = name.split("_")[2:]
    if parts and parts[-1].isdigit():
        parts = parts[:-1]
    return "_".join(parts) or name


POINTS_KEEP = 200  # ball rows kept from one summary (a stage plays tens)


def returned(row: Dict[str, Any]) -> Optional[bool]:
    """Was this ball returned? The twin's clean rule when the row has it (roplay.rally.metrics `returned`), else the
    paddle touch the stage asked about (`hit`: None = no fair shot, not counted)."""
    if isinstance(row.get("returned"), bool):
        return row["returned"]
    return row["hit"] if isinstance(row.get("hit"), bool) else None


def miss_why(row: Dict[str, Any]) -> str:
    """A missed ball in plain words: the abort reason, the stage's note, else its outcome."""
    if row.get("outcome") == "aborted" and row.get("abort"):
        return f"aborted: {row['abort']}"
    notes = row.get("notes")
    if isinstance(notes, (list, tuple)):
        notes = "; ".join(str(n) for n in notes if n)
    return str(notes or row.get("outcome") or "not returned")


def tally(points: Any) -> Optional[Dict[str, Any]]:
    """A run's balls as a player counts them: returns / balls (fair shots only), the rallies (consecutive returns; a
    row's own `rally` id when it has one), the best and the last (still going at the end: `streak`), the last miss and
    why. None: the run has no ball rows (a stage without balls)."""
    rows = [r for r in points if isinstance(r, dict)] if isinstance(points, list) else []
    fair = [(r, returned(r)) for r in rows]
    fair = [(r, ok) for r, ok in fair if ok is not None]
    if not fair:
        return None
    rallies: List[int] = []
    cur, cur_id = 0, None
    for r, ok in fair:
        rid = r.get("rally")
        if rid is not None and rid != cur_id and cur:
            rallies.append(cur)
            cur = 0
        cur_id = rid
        if ok:
            cur += 1
        else:
            rallies.append(cur)
            cur = 0
    misses = [r for r, ok in fair if not ok]
    return {"balls": len(fair), "returns": sum(1 for _, ok in fair if ok), "best": max(rallies + [cur]), "streak": cur,
            "last_miss": miss_why(misses[-1]) if misses else None}


def summary(run_dir: Path) -> Optional[Dict[str, Any]]:
    """One run's summary.json, as the console shows it: pass, its lines in order (failed first is the page's job)."""
    f = Path(run_dir) / "summary.json"
    try:
        d = json.loads(f.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict):
        return None
    lines = d.get("lines") if isinstance(d.get("lines"), dict) else {}
    return {"name": Path(run_dir).name, "stage": stage_of(Path(run_dir).name), "pass": bool(d.get("pass")),
            "at": f.stat().st_mtime, "lines": {k: {"value": v.get("value"), "need": v.get("need"), "ok": bool(v.get("ok"))}
                                               for k, v in lines.items() if isinstance(v, dict)},
            "extra": {k: v for k, v in d.items() if k not in ("pass", "lines") and isinstance(v, (str, int, float, bool))},
            "title": d.get("title") if isinstance(d.get("title"), str) else None,
            "points": [r for r in d["points"] if isinstance(r, dict)][-POINTS_KEEP:] if isinstance(d.get("points"), list) else [],
            "tally": tally(d.get("points"))}


def runs(data: str, limit: int = RUNS_MAX) -> List[Dict[str, Any]]:
    """The newest stage runs that wrote a summary (newest first): name, stage, when, pass, how many lines failed."""
    root = Path(data) / RUNS_DIR
    try:
        dirs = sorted((d for d in root.iterdir() if d.is_dir() and (d / "summary.json").exists()), reverse=True)
    except OSError:
        return []
    out = []
    for d in dirs[:limit]:
        s = summary(d)
        if s is None:
            continue
        failed = [k for k, v in s["lines"].items() if not v["ok"]]
        out.append({"name": s["name"], "stage": s["stage"], "at": s["at"], "pass": s["pass"], "n": len(s["lines"]),
                    "failed": failed, "title": s["title"], "tally": s["tally"]})
    return out
