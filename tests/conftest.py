"""Test tiers (scripts/quick_test.sh): `slow` and `smoke` marks, from data rather than by hand.

- slow:  over SLOW_S in tests/durations.json (the last full timed run: scripts/test_durations.py), or
         marked @pytest.mark.slow in the file. New tests start quick until the next timed run.
- smoke: the node ids in tests/smoke.txt -- one end-to-end real-path test per area, < ~2 min together.

    pytest -m "not slow"            everything quick
    pytest -m smoke tests           the smoke set
"""

import faulthandler
import json
import os
import sys
import threading
import time
import warnings
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SLOW_S = 10.0
# a RealG2 in a test publishes no live arm status (arm_status: a shared tmpfs file the console reads) unless the
# test points ROPLAY_ARM_STATUS at its own tmp_path
os.environ.setdefault("ROPLAY_ARM_STATUS", "0")
# no test writes the brain's failure log (roplay.orchestrator.next.failure_log) into the real data folder; a test
# of the log attaches its own writer on a tmp_path
os.environ.setdefault("ROPLAY_FAILURE_LOG", "0")
# sight turns and gestures through act (roplay.orchestrator.sight; on by default in twin sessions) are off in tests
# unless a test turns them on itself: every other test sees the session builders exactly as before
os.environ.setdefault("ROPLAY_SIGHT", "0")
os.environ.setdefault("ROPLAY_GESTURES", "0")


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


# A native crash (segfault / bus error, e.g. in mj_step) dumps every thread's Python stack: pytest's own
# faulthandler does too, but not with -p no:faulthandler or when stderr is captured by a wrapper, so it
# is enabled here as well. ROPLAY_FAULT_LOG=<file>: write it there instead (survives a piped run).
_FAULT_FILE = None


@pytest.hookimpl(trylast=True)
def pytest_configure(config):
    global _FAULT_FILE
    path = os.environ.get("ROPLAY_FAULT_LOG")
    if path:
        _FAULT_FILE = open(path, "a")
        faulthandler.enable(file=_FAULT_FILE, all_threads=True)
    elif not faulthandler.is_enabled():
        faulthandler.enable(file=sys.__stderr__, all_threads=True)


# Threads a test leaves running outlive it into every later test. One that polls time.sleep stepped a
# later test's physics through its fake sleep (12-05: BoardFront's poller -> _SimGDK.sleep -> mj_step
# racing the test thread on one MjData: segfault / bus error ~90% into a full run). After each test:
#  - time.sleep must be the real one again (fake sleeps only through monkeypatch, tests/_sim_clock.py);
#  - a thread the test started must be gone (after a short grace). Those still running are reported as
#    a warning; ROPLAY_THREAD_LEAKS=fail makes it an error (for hunting them down).
_REAL_SLEEP = time.sleep
_LEAK_GRACE_S = 1.0


def _where(t):
    fr = sys._current_frames().get(t.ident)
    tgt = getattr(t, "_target", None)
    at = f"{os.path.relpath(fr.f_code.co_filename)}:{fr.f_lineno} in {fr.f_code.co_name}" if fr else "?"
    return f"{t.name} ({getattr(tgt, '__qualname__', tgt)}) at {at}"


class ThreadLeakWarning(UserWarning):
    pass


@pytest.fixture(autouse=True)
def _no_leaks_into_later_tests(request):
    before = set(threading.enumerate())
    yield
    assert time.sleep is _REAL_SLEEP, f"time.sleep left patched ({time.sleep!r}): patch it with monkeypatch"
    t_end = time.monotonic() + _LEAK_GRACE_S
    while True:
        left = [t for t in threading.enumerate() if t not in before and t.is_alive()]
        if not left or time.monotonic() > t_end:
            break
        left[0].join(max(0.0, t_end - time.monotonic()))
    if left:
        msg = f"{len(left)} thread(s) still running after the test: " + "; ".join(_where(t) for t in left)
        if os.environ.get("ROPLAY_THREAD_LEAKS") == "fail":
            pytest.fail(msg, pytrace=False)
        warnings.warn(msg, ThreadLeakWarning, stacklevel=1)


# The collector, the heap freeze and the GIL switch interval are the process's: a servo SegmentGuard left
# entered (a RealG2 stream nobody ended) ran every later test with the GC off (12-06 full run: the
# servo_rt tests failed only there). After each test:
#  - a RealG2 stream the test dropped open (its guard still held) is let go here, with a warning like a
#    leaked thread (ROPLAY_THREAD_LEAKS=fail: an error);
#  - anything else that leaves them changed fails the test; they are put back either way, so one leak
#    can't change the rest of the run.
class GuardLeakWarning(UserWarning):
    pass


# Some Python builds keep a few objects of their own in the permanent generation: the rlwrld-8 desktop's Ubuntu
# 3.12.3 reads gc.get_freeze_count() 375 at startup (even under -S) and again after every full collection, 0 right
# after gc.unfreeze() (the Mac's: 0). A servo guard's exit unfreezes (servo_rt._proc_exit), so there a test that
# streamed a RealG2 read 375 -> 0 or not depending on whether a full collection ran before its teardown (12-14 on the
# desktop: test_a1's torso test errored in a run, passed alone). So "frozen" is: more than the build's own.
_FREEZE_BASE = [0]


def pytest_sessionstart(session):
    import gc

    if hasattr(gc, "unfreeze"):
        gc.unfreeze()
        gc.collect()
        _FREEZE_BASE[0] = gc.get_freeze_count()


def _gc_state():
    import gc

    n = gc.get_freeze_count() if hasattr(gc, "get_freeze_count") else 0
    return gc.isenabled(), n > _FREEZE_BASE[0], sys.getswitchinterval()


@pytest.fixture(autouse=True)
def _gc_state_restored():
    import gc

    from roplay.runtime.g2 import servo_rt

    before, n0 = _gc_state(), gc.get_freeze_count()
    yield
    if (n := servo_rt.release_all()) and before == _gc_state():
        msg = f"{n} servo segment guard(s) left held: a RealG2 stream dropped open (end_servo / rt_idle)"
        if os.environ.get("ROPLAY_THREAD_LEAKS") == "fail":
            pytest.fail(msg, pytrace=False)
        warnings.warn(msg, GuardLeakWarning, stacklevel=1)
    after, n1 = _gc_state(), gc.get_freeze_count()
    if after != before:
        gc.unfreeze()
        if before[0]:
            gc.enable()
        sys.setswitchinterval(before[2])
        pytest.fail(f"GC / switch interval not restored (enabled, frozen, switch): {before} -> {after} (frozen "
                    f"objects {n0} -> {n1}, the build's own {_FREEZE_BASE[0]})", pytrace=False)
