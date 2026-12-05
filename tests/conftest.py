"""Test tiers (scripts/quick_test.sh): `slow` and `smoke` marks, from data rather than by hand.

- slow:  over SLOW_S in tests/durations.json (the last full timed run: scripts/test_durations.py), or
         marked @pytest.mark.slow in the file. New tests start quick until the next timed run.
- smoke: the node ids in tests/smoke.txt -- one end-to-end real-path test per area, < ~2 min together.

    pytest -m "not slow"            everything quick
    pytest -m smoke tests           the smoke set
"""

import json
import os
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SLOW_S = 10.0


def _durations():
    try:
        return json.loads((HERE / "durations.json").read_text()).get("tests", {})
    except (OSError, ValueError):
        return {}


def _smoke():
    try:
        lines = (HERE / "smoke.txt").read_text().splitlines()
    except OSError:
        return set()
    return {ln.split("#")[0].strip() for ln in lines if ln.split("#")[0].strip()}


@pytest.hookimpl(tryfirst=True)  # before -m deselects by these marks
def pytest_collection_modifyitems(config, items):
    dur, smoke = _durations(), _smoke()
    for item in items:
        nid = item.nodeid
        base = nid.split("[", 1)[0]
        secs = dur.get(nid, dur.get(base, 0.0))
        if secs > SLOW_S:
            item.add_marker(pytest.mark.slow)
        if nid in smoke or base in smoke or nid.split("::", 1)[0] in smoke:
            item.add_marker(pytest.mark.smoke)


# ROPLAY_RECORD_DURATIONS=<file>: one JSON line per test as it finishes (setup + call + teardown), so a
# timed full run that dies part-way (12-05: a bus error at ~96%, no junit written) still leaves its timings
_REC = os.environ.get("ROPLAY_RECORD_DURATIONS")
_acc = {}


def pytest_runtest_logreport(report):
    if not _REC:
        return
    a = _acc.setdefault(report.nodeid, {"s": 0.0, "outcome": "passed"})
    a["s"] += report.duration
    if report.failed:
        a["outcome"] = "failed"
    elif report.skipped and a["outcome"] == "passed":
        a["outcome"] = "skipped"
    if report.when == "teardown":
        with open(_REC, "a") as f:
            f.write(json.dumps({"nodeid": report.nodeid, "s": round(a["s"], 3), "outcome": a["outcome"]}) + "\n")
        _acc.pop(report.nodeid, None)
