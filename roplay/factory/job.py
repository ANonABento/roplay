"""A factory job's folder: the spec, one folder per stage, an append-only log.

    <root>/<job_id>/
        spec.json                   the TaskSpec (edit it and re-run: stages whose inputs changed re-run)
        log.jsonl                   append-only, one JSON event per line (created, stage_start, stage_skip,
                                    stage_end, job_stop, ...), each with its UTC time "t"
        stages/01_intake/result.json      the stage's last StageResult (gate verdict, reason, hashes)
        stages/01_intake/...              the files the stage made
        stages/02_evidence/ ... stages/07_register/

The root: the `root` argument, else $ROPLAY_FACTORY_ROOT, else $ROPLAY_DATA/factory (the repo's data
convention; /data/roplay on the robot side), else ~/roplay_data/factory when $ROPLAY_DATA is unset
and /data/roplay does not exist (this Mac). Never inside the repo.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from roplay.factory.spec import TaskSpec
from roplay.factory.stage import STAGE_ORDER, StageResult

SPEC, LOG, STAGES, RESULT = "spec.json", "log.jsonl", "stages", "result.json"


def now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="milliseconds")


def data_root(root: Optional[str | Path] = None) -> Path:
    if root:
        return Path(root).expanduser()
    if os.environ.get("ROPLAY_FACTORY_ROOT"):
        return Path(os.environ["ROPLAY_FACTORY_ROOT"]).expanduser()
    if os.environ.get("ROPLAY_DATA"):
        return Path(os.environ["ROPLAY_DATA"]).expanduser() / "factory"
    if Path("/data/roplay").is_dir():
        return Path("/data/roplay/factory")
    return Path.home() / "roplay_data" / "factory"


class Job:
    """An open job folder. The spec is read when the job is opened (re-open to see edits)."""

    def __init__(self, path: str | Path):
        self.dir = Path(path)
        if not (self.dir / SPEC).is_file():
            raise FileNotFoundError(f"no factory job at {self.dir} (no {SPEC})")
        self.spec = TaskSpec.model_validate_json((self.dir / SPEC).read_text())

    @property
    def id(self) -> str:
        return self.dir.name

    # --- stages ---
    def stage_dir(self, name: str, create: bool = True) -> Path:
        d = self.dir / STAGES / f"{STAGE_ORDER.index(name) + 1:02d}_{name}"
        if create:
            d.mkdir(parents=True, exist_ok=True)
        return d

    def options(self, name: str) -> Dict[str, Any]:
        return dict(self.spec.stage_options.get(name, {}))

    def result(self, name: str) -> Optional[StageResult]:
        p = self.stage_dir(name, create=False) / RESULT
        if not p.is_file():
            return None
        return StageResult.model_validate_json(p.read_text())

    def write_result(self, r: StageResult) -> None:
        p = self.stage_dir(r.stage) / RESULT
        tmp = p.with_suffix(".tmp")
        tmp.write_text(r.model_dump_json(indent=1))
        tmp.replace(p)

    def clear_result(self, name: str) -> None:
        """Before a stage runs: a crash mid-run must not leave the old pass standing."""
        (self.stage_dir(name, create=False) / RESULT).unlink(missing_ok=True)

    # --- the log ---
    def log(self, event: str, **fields: Any) -> None:
        with (self.dir / LOG).open("a") as f:
            f.write(json.dumps({"t": now(), "event": event, **fields}, default=str) + "\n")

    def read_log(self) -> List[Dict[str, Any]]:
        p = self.dir / LOG
        if not p.is_file():
            return []
        out = []
        for line in p.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:  # a torn last line from a killed run
                continue
        return out


def create_job(spec: TaskSpec, root: Optional[str | Path] = None, job_id: Optional[str] = None) -> Job:
    """A new job folder for `spec` (job id: <task_id>_<UTC time> unless given)."""
    base = data_root(root)
    jid = job_id or f"{spec.task_id}_{_dt.datetime.now(_dt.timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    d = base / jid
    d.mkdir(parents=True, exist_ok=False)
    (d / SPEC).write_text(spec.model_dump_json(indent=1))
    (d / STAGES).mkdir()
    job = Job(d)
    job.log("created", task_id=spec.task_id, route=spec.route, route_reason=spec.route_reason,
            request=spec.request, source=spec.source)
    return job


def open_job(ref: str | Path, root: Optional[str | Path] = None) -> Job:
    """A job by folder path, or by id under the root."""
    p = Path(ref).expanduser()
    if (p / SPEC).is_file():
        return Job(p)
    return Job(data_root(root) / str(ref))


def list_jobs(root: Optional[str | Path] = None) -> List[Path]:
    base = data_root(root)
    return sorted(p for p in base.iterdir() if (p / SPEC).is_file()) if base.is_dir() else []
