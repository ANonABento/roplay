"""Test tiers (scripts/quick_test.sh): `slow` and `smoke` marks, from data rather than by hand.

- slow:  over SLOW_S in tests/durations.json (the last full timed run: scripts/test_durations.py), or
         marked @pytest.mark.slow in the file. New tests start quick until the next timed run.
- smoke: the node ids in tests/smoke.txt -- one end-to-end real-path test per area, < ~2 min together.

    pytest -m "not slow"            everything quick
    pytest -m smoke tests           the smoke set
"""

import json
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
