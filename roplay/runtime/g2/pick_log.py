"""Persist a pick record and its console replay sidecars for the CLI and live session."""

from __future__ import annotations

import json
import time
from pathlib import Path
from uuid import uuid4


def _gate_geometry(record: dict) -> dict | None:
    """Move the latest rehearsal's keep-out data into the floor-frame sidecar."""
    keepout = None
    for name in ("rehearsal_first", "rehearsal"):
        rehearsal = record.get(name)
        if isinstance(rehearsal, dict) and "keepout" in rehearsal:
            keepout = rehearsal.pop("keepout")
    obstacles = (record.get("scene") or {}).get("obstacles") or []
    if keepout is None and not obstacles:
        return None
    return {"item": record.get("item"), "frame": "floor", "obstacles": obstacles, "keepout": keepout}


def write_pick_record(path: Path, record: dict) -> None:
    """Publish a complete record in one rename, including later updates from the voice session."""
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temp.write_text(json.dumps(record, indent=1, default=str))
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write_pick_log(directory: Path, log: dict) -> Path:
    """Write sidecars before the record that names them and update the log after a successful save."""
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"{time.strftime('%Y%m%d_%H%M%S')}_{log['item']}"
    path = directory / f"{stem}.json"
    i = 2
    while path.exists():
        path = directory / f"{stem}_{i}.json"
        i += 1

    record = dict(log)
    for name in ("rehearsal_first", "rehearsal", "real"):
        if isinstance(record.get(name), dict):
            record[name] = dict(record[name])
    trajectories = {name: record[name].pop("traj") for name in ("rehearsal", "real")
                    if isinstance(record.get(name), dict) and "traj" in record[name]}
    if trajectories:
        sidecar = path.with_suffix(".traj.json")
        sidecar.write_text(json.dumps({"item": record["item"], **trajectories},
                                      separators=(",", ":"), default=str))
        record["traj_file"] = sidecar.name
    gate = _gate_geometry(record)
    if gate is not None:
        sidecar = path.with_suffix(".gate.json")
        sidecar.write_text(json.dumps(gate, separators=(",", ":"), default=str))
        record["gate_file"] = sidecar.name
    record["log_file"] = path.name
    write_pick_record(path, record)
    log.update(record)
    return path
