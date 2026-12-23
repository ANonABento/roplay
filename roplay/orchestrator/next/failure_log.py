"""The failure log: one JSON line per failed or refused receipt, for the factory (design: M1,
docs/research/brain_skills_design.md section 5).

    from roplay.orchestrator.next.failure_log import attach
    attach(tb)                       # a ToolBox: its on_receipt now also writes the log (kept: what was there)

    rows = read()                    # every row of the log
    receipts.repeated(rows, 3)       # the failure kinds seen 3 times: candidates for a factory job

Where: `log_path()` = <factory root>/failures/brain.jsonl, the factory root being the repo's data convention
(`roplay.factory.job.data_root`: $ROPLAY_FACTORY_ROOT, else $ROPLAY_DATA/factory, else /data/roplay/factory on the
robot, else ~/roplay_data/factory). Never inside the repo.

Each row is `receipts.failure_row` (schema brain.failure/1) plus two fields the writer knows: `backend` ("twin" |
"real" | "stub": which skills ran it) and `wall` (unix time of the write; `t` is the session's own clock, the
twin's simulated seconds in a twin run). `embodiment` is the robot profile's id; `item` the label of the item the
call named (the world's).

Switch: $ROPLAY_FAILURE_LOG=0 turns it off (`attach` then changes nothing). On by default.

Cost: a receipt that is not a failure costs one status compare (~0.1 us). A failure costs one row, one
json.dumps and one open-append-close of a line: ~30 us on this Mac (tests/test_failure_log.py measures
it), against a tool call that took seconds. Nothing is held open and nothing runs in the decider's tick.

It never raises into the brain: any error while building or writing a row is logged (once per kind) and dropped.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from roplay.orchestrator.next.receipts import FAILURE_SCHEMA, failure_row
from roplay.storage.schemas import Receipt

log = logging.getLogger("roplay.failure_log")
SWITCH = "ROPLAY_FAILURE_LOG"  # "0": off
FOLDER, FILE = "failures", "brain.jsonl"
OnReceipt = Callable[[Receipt], None]


def enabled() -> bool:
    return os.environ.get(SWITCH, "1") != "0"


def log_path(root: Optional[str | Path] = None) -> Path:
    """The log file under the factory's data root (`root`: another root, e.g. a copy of the robot's)."""
    from roplay.factory.job import data_root

    return data_root(root) / FOLDER / FILE


def chain(*callbacks: Optional[OnReceipt]) -> Optional[OnReceipt]:
    """One on_receipt from several (None ones dropped): each gets every receipt, in order, and one that raises
    is logged and does not stop the next or reach the caller."""
    live = [c for c in callbacks if c is not None]
    if not live:
        return None
    if len(live) == 1 and isinstance(live[0], FailureLog):  # already safe on its own
        return live[0]

    def on_receipt(r: Receipt) -> None:
        for c in live:
            try:
                c(r)
            except Exception as e:  # noqa: BLE001 -- a receipt hook is never a reason to fail the tool call
                log.warning("on_receipt %s raised %s: %s", getattr(c, "__name__", type(c).__name__),
                            type(e).__name__, e)
    return on_receipt


def describe(skills) -> Dict[str, str]:
    """{"embodiment", "backend"} of a skills backend: the robot profile's id, and twin / real (the robot's
    `sees_truth`, as the motion code tells them apart) or stub (skills with no robot: the bake-off's)."""
    robot = getattr(skills, "r", None) or getattr(skills, "robot", None)
    if robot is None:
        return {"embodiment": "", "backend": "stub"}
    return {"embodiment": getattr(getattr(robot, "profile", None), "embodiment_id", "") or "",
            "backend": "twin" if getattr(robot, "sees_truth", True) else "real"}


class FailureLog:
    """An on_receipt that appends `failure_row` lines to `path`. `world`: where an item's label is looked up
    (WorldState.objects); `reports`: tool -> the Receipt.data paths its manifest says a refusal reports (M2/M4;
    empty today)."""

    def __init__(self, path: str | Path, embodiment: str = "", backend: str = "", world=None,
                 reports: Optional[Dict[str, Sequence[str]]] = None):
        self.path = Path(path)
        self.embodiment, self.backend, self.world = embodiment, backend, world
        self.reports = dict(reports or {})
        self.written = 0
        self._warned: set = set()

    def _label(self, r: Receipt) -> Optional[str]:
        oid = r.args.get("item") if r.args else None
        ob = getattr(self.world, "objects", {}).get(oid) if oid else None
        return getattr(ob, "label", None) or oid  # a menu word ("can") is its own label

    def row(self, r: Receipt) -> Optional[Dict[str, Any]]:
        row = failure_row(r, embodiment_id=self.embodiment, label=self._label(r),
                          reports=self.reports.get(r.tool, ()))
        if row is not None:
            row.update(backend=self.backend, wall=round(time.time(), 3))
        return row

    def __call__(self, r: Receipt) -> None:
        if getattr(r, "status", None) not in ("failed", "refused"):
            return
        try:
            line = json.dumps(self.row(r), default=str)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:  # one write of one line: whole or not at all
                f.write(line + "\n")
            self.written += 1
        except Exception as e:  # noqa: BLE001 -- the log is never a reason to fail the tool call
            kind = type(e).__name__
            if kind not in self._warned:  # once per kind: a full disk must not flood the session's log
                self._warned.add(kind)
                log.warning("failure log %s not written (%s: %s); further %s errors are not repeated",
                            self.path, kind, e, kind)


def attach(tb, path: Optional[str | Path] = None) -> Optional[FailureLog]:
    """Make a ToolBox write the failure log, keeping whatever `tb.on_receipt` already did. Returns the writer,
    or None when switched off ($ROPLAY_FAILURE_LOG=0) or when it could not be set up (logged, never raised)."""
    if not enabled():
        return None
    try:
        fl = FailureLog(path or log_path(), world=tb.world, **describe(tb.skills))
        tb.on_receipt = chain(tb.on_receipt, fl)
        return fl
    except Exception as e:  # noqa: BLE001 -- a session starts with or without its failure log
        log.warning("failure log not attached (%s: %s)", type(e).__name__, e)
        return None


def read(paths: Optional[Iterable[str | Path]] = None) -> List[Dict[str, Any]]:
    """The rows of these logs (default: `log_path()`), oldest first as written. A missing file is no rows; a
    line that is not a brain.failure/1 row (a torn last line) is skipped."""
    rows: List[Dict[str, Any]] = []
    for p in ([log_path()] if paths is None else paths):
        try:
            text = Path(p).read_text(encoding="utf-8")
        except OSError:
            continue
        for ln in text.splitlines():
            try:
                row = json.loads(ln)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get("schema") == FAILURE_SCHEMA:
                rows.append(row)
    return rows
