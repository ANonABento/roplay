"""Per-test timings for the quick tier: a full run's junit XML -> tests/durations.json (tests/conftest.py
marks a test `slow` when it took over 10 s there).

    python -m pytest tests -q --durations=0 --junitxml=/tmp/full.xml     # ~25-60 min, nothing else in parallel
    python scripts/test_durations.py /tmp/full.xml                       # -> tests/durations.json
"""

from __future__ import annotations

import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def nodeid(classname: str, name: str) -> str:
    """junit classname (tests.test_x[.TestC]) + name -> tests/test_x.py[::TestC]::name."""
    parts = classname.split(".")
    for k in range(len(parts), 0, -1):
        f = Path(*parts[:k]).with_suffix(".py")
        if (REPO / f).exists():
            return "::".join([f.as_posix(), *parts[k:], name])
    return "::".join([classname.replace(".", "/") + ".py", name])


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    src = Path(argv[0])
    out = Path(argv[1]) if len(argv) > 1 else REPO / "tests" / "durations.json"
    tests, outcome = {}, {"failed": 0, "skipped": 0}
    if src.suffix == ".jsonl":  # tests/conftest.py's ROPLAY_RECORD_DURATIONS (survives a run that dies)
        for ln in src.read_text().splitlines():
            r = json.loads(ln)
            tests[r["nodeid"]] = round(r["s"], 2)
            if r["outcome"] in outcome:
                outcome[r["outcome"]] += 1
        root = ET.Element("none")
    else:
        root = ET.parse(src).getroot()
    for tc in root.iter("testcase"):
        nid = nodeid(tc.get("classname", ""), tc.get("name", ""))
        tests[nid] = round(float(tc.get("time") or 0.0), 2)
        if tc.find("failure") is not None or tc.find("error") is not None:
            outcome["failed"] += 1
        elif tc.find("skipped") is not None:
            outcome["skipped"] += 1
    suite = next(root.iter("testsuite"), root)
    total = round(sum(tests.values()), 1)
    doc = {"generated": time.strftime("%Y-%m-%d %H:%M"), "source": f"{src.name} (setup + call + teardown)",
           "wall_s": float(suite.get("time") or total), "sum_s": total, "n": len(tests), **outcome,
           "slow_over_s": 10.0, "n_slow": sum(1 for v in tests.values() if v > 10.0),
           "tests": dict(sorted(tests.items(), key=lambda kv: -kv[1]))}
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"{out}: {len(tests)} tests, {total:.0f} s summed, {doc['n_slow']} over 10 s "
          f"({sum(v for v in tests.values() if v > 10.0):.0f} s of it)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
