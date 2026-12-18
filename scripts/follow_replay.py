"""Replay a robot follow run through the real person detection, tracker and follow controller on the Mac
(roplay.runtime.navigation.follow_replay): the follow's summary.json ticks + the watch recording made alongside it.

    ROPLAY_TWIN_STALE_OK=1 python scripts/follow_replay.py NAV_DIR REC_DIR [--lidar-alone S ...] [--offset S] [--json OUT]

NAV_DIR: data/robot/<day>/nav/<stamp>_follow (summary.json with `ticks`); REC_DIR: the watchrec folder that covers it
(scripts/watch_rec.py LABEL SECS started just before `nav_robot.py follow`). Prints the logged vs replayed state shares,
why the replay searched, the detection's agreement with the logged one, the gaps (closest, closest robot-caused, once the
person stood). --lidar-alone: one replay per value (0 = the tracker before nav-follow2; default: the follow's own).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None) -> int:
    from roplay.runtime.navigation import follow_replay as F

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("nav_dir")
    ap.add_argument("rec_dir")
    ap.add_argument("--lidar-alone", type=float, nargs="*", default=None)
    ap.add_argument("--offset", type=float, default=None, help="wall - recording clock, s (default: aligned)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    ticks = F.load_ticks(a.nav_dir)
    if not ticks:
        print("no ticks in the summary (the run ended before driving)")
        return 1
    rec = F.Recording(a.rec_dir)
    off = a.offset if a.offset is not None else F.align(ticks, rec)
    print(f"clock offset {off:.3f} (guess {rec.start_guess(ticks[0]['wall']):.3f})")
    out = {"offset": off, "runs": {}}
    for la in (a.lidar_alone if a.lidar_alone else [None]):
        rows = F.replay(ticks, rec, off, parts=lambda: F.default_parts(la))
        rep = F.report(ticks, rows)
        name = "current" if la is None else f"lidar_alone_{la:g}"
        out["runs"][name] = rep
        print(f"== {name}")
        print(json.dumps(rep, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
