"""Fake sleeps for the tests that run RealG2's code over a physics-backed fake GDK.

`g2common.time` and `real_g2.time` are the process-wide `time` module, so patching their `sleep`
patches every thread's sleep. A daemon thread another test left running (12-05: BoardFront's
`board-quick` poller, `time.sleep(0.02)` forever) then called `_SimGDK.sleep` -> `SimRobot.advance`
-> `mj_step` on the same MjData the test thread was stepping: a bus error / segfault ~90% into a full
run, never when the test ran alone. Here the fake sleep answers the thread that installed it and the
threads started after it (the brain worker that runs a pick, 12-06); threads already alive when it was
installed (left over from earlier tests) get the real sleep.
"""

import threading
import time

_REAL_SLEEP = time.sleep


def owner_only(fn, fallback=_REAL_SLEEP):
    """`fn` for the calling thread and threads started later; `fallback` (the real sleep) for threads
    that were already running (by object, not ident: idents get reused)."""
    owner = threading.get_ident()
    me = threading.current_thread()
    foreign = frozenset(t for t in threading.enumerate() if t is not me)

    def sleep(s):
        if threading.current_thread() in foreign:
            return fallback(s)
        return fn(s)

    sleep.owner, sleep.fake = owner, fn
    return sleep


def patch_sleep(monkeypatch, module, fn):
    """monkeypatch `module.time.sleep` with `fn`, for this thread only (see the module doc)."""
    monkeypatch.setattr(module.time, "sleep", owner_only(fn))
