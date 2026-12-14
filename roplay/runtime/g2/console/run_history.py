"""Read the saved run logs and replay sidecars served by the console."""

from __future__ import annotations

import os
import re
from typing import Any

RUN_DIRS = ("a1", "a4", "b2", "calib", "ping_pong")
_RUN_NAME = re.compile(r"^[\w.-]+\.jsonl?$")
_COMPONENT = re.compile(r"^[\w.-]+$")
_SIDECARS = ("traj", "gate")
_SIDECAR_SUFFIXES = tuple(f".{kind}.json" for kind in _SIDECARS)


def _is_run(name: str) -> bool:
    return bool(_RUN_NAME.match(name)) and not name.startswith(".") and not name.endswith(_SIDECAR_SUFFIXES)


def files(data: str, kind: str) -> list[tuple[str, str]]:
    """List logs at the job's top level and one folder down, excluding sidecars."""
    directory = os.path.join(data, kind)
    paths: list[tuple[str, str]] = []
    try:
        entries = os.listdir(directory)
    except (FileNotFoundError, NotADirectoryError):
        return paths
    for name in entries:
        path = os.path.join(directory, name)
        if os.path.isdir(path) and _COMPONENT.match(name) and not name.startswith("."):
            try:
                paths.extend((f"{name}/{file}", os.path.join(path, file)) for file in os.listdir(path) if _is_run(file))
            except OSError:
                continue
        elif _is_run(name):
            paths.append((name, path))
    return paths


def rows(data: str, kind: str | None) -> list[dict[str, Any]]:
    """Return up to 200 newest runs and the relative paths of any sidecars."""
    history: list[dict[str, Any]] = []
    for directory in (kind,) if kind in RUN_DIRS else RUN_DIRS:
        for name, path in files(data, directory):
            try:
                stat = os.stat(path)
            except OSError:
                continue
            row = {"name": f"{directory}/{name}", "dir": directory, "size": stat.st_size, "mtime": stat.st_mtime}
            for sidecar in _SIDECARS if path.endswith(".json") else ():
                if os.path.isfile(f"{path[:-5]}.{sidecar}.json"):
                    row[sidecar] = f"{directory}/{name[:-5]}.{sidecar}.json"
            history.append(row)
    history.sort(key=lambda row: row["mtime"], reverse=True)
    return history[:200]


def file_path(data: str, kind: str, name: str) -> str | None:
    """Return an existing run file or sidecar named by the route."""
    parts = name.split("/")
    if kind not in RUN_DIRS or not 1 <= len(parts) <= 2 or not _RUN_NAME.match(parts[-1]) \
            or any(not _COMPONENT.match(part) or part.startswith(".") for part in parts):
        return None
    path = os.path.join(data, kind, *parts)
    return path if os.path.isfile(path) else None
