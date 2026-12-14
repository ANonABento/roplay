"""The watcher's event table over every pose source run so far (roplay.social.event_bench), with the knee rule off
(configs/social/watcher.yaml) and on, plus each source's time and memory. Writes results/social/event_bench_1210.json.

    PYTHONPATH=. .venv/bin/python scripts/social/event_table.py
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

from roplay.social.event_bench import OUT, score
from roplay.social.watcher import load_watch_rules

SOURCES = ("twin_truth", "mediapipe:heavy", "mediapipe:full", "mediapipe:lite", "rtmpose-s", "rtmpose-m", "rtmw-l")
RESULT = Path(__file__).resolve().parents[2] / "results" / "social" / "event_bench_1210.json"


def main() -> None:
    base = load_watch_rules()
    knees = copy.deepcopy(base)
    knees["bowed"]["hands_above_knee"] = True
    have = [s for s in SOURCES if s == "twin_truth" or (OUT / "poses" / f"{s.replace(':', '_')}__stats.json").exists()]
    out = {"rules_as_configured": score(have, rules=base), "knee_rule_on": score(have, rules=knees), "stats": {}}
    for s in have:
        st = OUT / "poses" / f"{s.replace(':', '_')}__stats.json"
        if st.exists():
            out["stats"][s] = json.loads(st.read_text())
    for k in ("rules_as_configured", "knee_rule_on"):
        for s, v in out[k].items():
            v.pop("rows", None)
            print(k, s, {x: y for x, y in v.items() if x != "false_on"}, "false on:",
                  sorted({f"{a.split('_v')[0]}:{c}" for a, b, c, d in v["false_on"]}))
    for s, st in out["stats"].items():
        print(s, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in st.items()})
    RESULT.write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
