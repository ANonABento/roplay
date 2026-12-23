#!/usr/bin/env python3
"""Backfill the real robot's grip log (ROPLAY_DATA/a3/grips.jsonl, what learn.real_grips ranks grips by) from the
grip trials' rows (ROPLAY_DATA/grip_trials/*/trials.jsonl).

Until 12-15 pick_place --real kept its grip outcomes in memory only (sim/skills.py), so the log held 2 rows from
12-05 and the grip choice never learned from the trials. Each trial row whose fingers closed on the item becomes
one record: held (held at the top of the lift) or slipped (slipped out at the lift). Rows where nothing was
grasped (refused in the twin, stopped on the way, no item found) are skipped. Idempotent: a row already in the log
(same trial stamp, try and grip) is not added again.

    ROPLAY_DATA=/data/roplay python scripts/grip_log_backfill.py [--dry]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def outcome(row: Dict) -> Optional[str]:
    """held / slipped for a trial row whose fingers closed on the item, else None."""
    if not row.get("grip") or not row.get("item"):
        return None
    if row.get("held") is True:
        return "held"
    if "slipped out" in str(row.get("why") or ""):
        return "slipped"
    return None


def records(rows_by_file: Iterable) -> Iterable[Dict]:
    for path, rows in rows_by_file:
        stamp = Path(path).parent.name
        for row in rows:
            res = outcome(row)
            if res is None:
                continue
            grip = row["grip"]
            yield {"item": row["item"], "kind": row.get("kind") or "", "shape": row.get("shape"),
                   "extents": row.get("dims"), "grip": grip, "arm": "left" if grip.startswith("l:") else "right",
                   "skill": "pick", "result": res, "phrase": row.get("phrase"),
                   "backfill": f"grip_trials/{stamp}#{row.get('k')}", "trial_t": row.get("t")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    from roplay.motion.grip_log import GripLog, robot_log_path

    data = os.environ.get("ROPLAY_DATA", "/data/roplay")
    files = sorted(glob.glob(os.path.join(data, "grip_trials", "*", "trials.jsonl")))
    log = GripLog(None if a.dry else robot_log_path(), source="robot")
    if a.dry and robot_log_path().exists():
        log = GripLog(robot_log_path(), source="robot")
        log.path = None  # read only
    seen = {r.get("backfill") for r in log.records if r.get("backfill")}
    added = 0
    for rec in records((f, [json.loads(ln) for ln in open(f) if ln.strip()]) for f in files):
        if rec["backfill"] in seen:
            continue
        log.add(**rec)
        seen.add(rec["backfill"])
        added += 1
    print(f"{added} trial outcomes added to {robot_log_path()}{' (dry: not written)' if a.dry else ''}")
    print(log.table())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
