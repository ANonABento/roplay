"""Every grip tried, with how it went: the data grasping learns from (A3).

One JSON line per pick attempt: the item (kind, shape, size), the grip (its family, e.g. "side10@+35",
and the full option name), what the fingers did and the result. The twin and the robot write
separate files (`source`), and the stats only ever mix the same source.

The planner uses it two ways:
- a grip that missed an item isn't tried on that item again (`SimSkills` keeps those per item);
- a grip family that keeps failing on a kind of item (>= BAD_MIN_TRIES tries, none held) is
  skipped for that kind, so recovery doesn't repeat a grip that's wrong every time.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

BAD_MIN_TRIES = 3  # a grip family with this many tries on a kind of item and none held is skipped for it
RESULTS = ("held", "missed", "slipped", "no_reach", "stopped")


def grip_key(name: str) -> str:
    """The grip's family: no arm prefix ("r:"), no 180-deg roll ("~"; the fingers are symmetric)."""
    return re.sub(r"^[a-z]:", "", name or "").rstrip("~")


def robot_log_path() -> Path:
    return Path(os.environ.get("ROPLAY_DATA", "/data/roplay")) / "a3" / "grips.jsonl"


class GripLog:
    def __init__(self, path: Optional[Path] = None, source: str = "twin"):
        """path None: kept in memory only (the twin's default). source: 'twin' or 'robot'."""
        self.path, self.source = (Path(path) if path else None), source
        self.records: List[Dict] = []
        if self.path and self.path.exists():
            for ln in self.path.read_text().splitlines():
                try:
                    self._keep(json.loads(ln))
                except json.JSONDecodeError:
                    continue

    def _keep(self, rec: Dict) -> None:
        """Append; a slip that replaces the same pick's "held" (a slip in the carry, after the lift said held:
        skills.py, `replaces_held`) drops that record, so one attempt counts once."""
        if rec.get("replaces_held") is not None:
            for i in range(len(self.records) - 1, -1, -1):
                r = self.records[i]
                if r.get("item") == rec.get("item") and r.get("result") == "held" and r.get("t") == rec["replaces_held"]:
                    del self.records[i]
                    break
        self.records.append(rec)

    def add(self, **rec) -> Dict:
        rec = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "source": self.source, **rec}
        rec["key"] = grip_key(rec.get("grip", ""))
        self._keep(rec)
        if self.path:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a") as f:
                    f.write(json.dumps(rec, default=str) + "\n")
            except OSError as e:  # the log never stops a pick -- but says so, once (MOT-62: the data grasps
                # are to come from was dropped silently when /data wasn't writable)
                if not getattr(self, "write_error", None):
                    self.write_error = f"{self.path}: {e}"
                    import logging

                    logging.getLogger(__name__).warning("grip log not written (%s): this session's grip records are "
                                                        "kept in memory only", self.write_error)
        return rec

    def _mine(self) -> Iterable[Dict]:
        return (r for r in self.records if r.get("source") == self.source and r.get("result") in ("held", "missed",
                                                                                                    "slipped"))

    def stats(self, kind: Optional[str] = None) -> Dict[Tuple[str, str], Tuple[int, int]]:
        """(kind, grip family) -> (held, tries). Only attempts where the fingers closed count."""
        out: Dict[Tuple[str, str], List[int]] = defaultdict(lambda: [0, 0])
        for r in self._mine():
            if kind is not None and r.get("kind") != kind:
                continue
            s = out[(r.get("kind"), r["key"])]
            s[0] += r["result"] == "held"
            s[1] += 1
        return {k: (v[0], v[1]) for k, v in out.items()}

    def bad(self, kind: str) -> Set[str]:
        """Grip families that keep failing on this kind of item."""
        return {g for (_, g), (ok, n) in self.stats(kind).items() if n >= BAD_MIN_TRIES and ok == 0}

    def table(self) -> str:
        rows = sorted(self.stats().items(), key=lambda kv: (kv[0][0] or "", -kv[1][1]))
        return "\n".join(f"{k or '?':14s} {g:22s} {ok}/{n}" for (k, g), (ok, n) in rows) or "(no grips yet)"


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Grip results per kind of item (held / tries).")
    ap.add_argument("path", nargs="?", default=str(robot_log_path()))
    ap.add_argument("--source", default="robot")
    a = ap.parse_args(argv)
    print(GripLog(Path(a.path), a.source).table())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
