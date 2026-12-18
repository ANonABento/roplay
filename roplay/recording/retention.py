"""Retention: how long recorded sessions stay, and deleting one. People's voices and faces are in them.

    $ROPLAY_RECORD_KEEP_DAYS   (default 14) sessions older than this are deleted when a new session starts
    $ROPLAY_RECORD_MAX_GB      (default 50) then the oldest go until the folder is under this size
    scripts/record/session.py delete <id>   delete one now;  ... prune   apply the two limits now

A session folder carrying a `keep` file is never pruned (a labelled set someone is working on); `delete` still
deletes it. Deleting only ever touches a folder directly under the sessions root that holds a meta.json.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from roplay.recording.streams import dir_bytes

log = logging.getLogger("roplay.voice")
KEEP_DAYS_ENV, MAX_GB_ENV = "ROPLAY_RECORD_KEEP_DAYS", "ROPLAY_RECORD_MAX_GB"
DEFAULT_KEEP_DAYS, DEFAULT_MAX_GB = 14.0, 50.0


def sessions(root: Path) -> List[Dict[str, Any]]:
    """Every session under `root`, oldest first: id, path, started (wall), bytes, kept, labelled."""
    out = []
    root = Path(root)
    if not root.is_dir():
        return out
    for p in root.iterdir():
        m = p / "meta.json"
        if not p.is_dir() or not m.is_file():
            continue
        try:
            meta = json.loads(m.read_text())
        except (OSError, ValueError):
            meta = {}
        started = (meta.get("clock") or {}).get("wall0") or p.stat().st_mtime
        try:
            lab = json.loads((p / "labels.json").read_text())
        except (OSError, ValueError):
            lab = {}
        out.append({"id": p.name, "path": str(p), "started": float(started), "bytes": dir_bytes(p),
                    "kept": (p / "keep").exists(), "scenario": meta.get("scenario"),
                    "duration_s": (meta.get("summary") or {}).get("duration_s"),
                    "labelled": lab.get("success") is not None or lab.get("quality") is not None})
    return sorted(out, key=lambda s: s["started"])


def session_dir(root: Path, sid: str) -> Path:
    """The folder of session `sid`, refused unless it is a session folder directly under `root`."""
    root = Path(root).expanduser().resolve()
    if not sid or "/" in sid or sid in (".", "..") or sid.startswith("."):
        raise ValueError(f"not a session id: {sid!r}")
    p = (root / sid).resolve()
    if p.parent != root or not (p / "meta.json").is_file():
        raise ValueError(f"no session {sid!r} under {root}")
    return p


def delete(root: Path, sid: str) -> int:
    """Delete one session folder; its size in bytes."""
    p = session_dir(root, sid)
    n = dir_bytes(p)
    shutil.rmtree(p)
    log.info("[voice] record  deleted session %s (%.1f MB)", sid, n / 1e6)
    return n


def prune(root: Path, keep_days: Optional[float] = None, max_gb: Optional[float] = None, now: Optional[float] = None,
          spare: str = "") -> List[str]:
    """Apply the limits; the ids deleted. `spare`: the session being recorded now (never deleted)."""
    keep_days = float(os.environ.get(KEEP_DAYS_ENV, DEFAULT_KEEP_DAYS)) if keep_days is None else float(keep_days)
    max_gb = float(os.environ.get(MAX_GB_ENV, DEFAULT_MAX_GB)) if max_gb is None else float(max_gb)
    now = time.time() if now is None else now
    gone: List[str] = []
    all_ = sessions(root)
    for s in all_:
        if s["id"] != spare and not s["kept"] and now - s["started"] > keep_days * 86400:
            delete(root, s["id"])
            gone.append(s["id"])
    left = [s for s in all_ if s["id"] not in gone]
    total = sum(s["bytes"] for s in left)
    for s in left:
        if total <= max_gb * 1e9:
            break
        if s["id"] == spare or s["kept"]:
            continue
        delete(root, s["id"])
        gone.append(s["id"])
        total -= s["bytes"]
    return gone


def prune_quietly(root: Path, spare: str = "") -> None:
    try:
        import sys
        import threading

        if sys.platform.startswith("linux"):  # (Linux: this thread only; elsewhere it would be the whole process)
            try:
                os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 15)
            except (AttributeError, OSError):
                pass
        gone = prune(root, spare=spare)
        if gone:
            log.info("[voice] record  retention: deleted %d old session(s)", len(gone))
    except Exception:  # noqa: BLE001
        log.exception("[voice] record  retention prune failed")
