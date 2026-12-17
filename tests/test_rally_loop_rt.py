"""pp7: the control loop's core split (roplay.rally.loop_rt)."""

import gc
import multiprocessing as mp
import os
import sys
import threading
import time

import pytest

from roplay.rally import loop_rt


def test_pick_control_core_least_busy_then_lowest():
    assert loop_rt.pick_control_core({3, 4, 5}, {3: 0.4, 4: 0.1, 5: 0.1}) == 4
    assert loop_rt.pick_control_core({11, 3, 7}) == 3
    assert loop_rt.pick_control_core({5, 6}, {5: 0.9}) == 6
    assert loop_rt.pick_control_cores({3, 4, 5, 11}, {3: 0.5, 11: 0.9}, 2) == [4, 5]


def test_off_does_nothing(monkeypatch):
    monkeypatch.setenv(loop_rt.ENV, "off")
    th = gc.get_threshold()
    info = loop_rt.isolate()
    assert info == {"policy": "off", "platform": sys.platform}
    assert gc.get_threshold() == th and not loop_rt.active()


def test_gc_frozen_then_restored():
    th = gc.get_threshold()
    assert loop_rt.isolate(sample_s=0.0) == {"policy": "off", "platform": sys.platform} or loop_rt.policy() != "off"
    try:
        info = loop_rt.isolate(sample_s=0.0, enable=True)
        assert info["gc"]["gen0"] == loop_rt.GC_GEN0
        assert gc.get_threshold()[0] == loop_rt.GC_GEN0
        if hasattr(gc, "get_freeze_count"):
            assert gc.get_freeze_count() > 0
    finally:
        loop_rt.release()
    assert gc.get_threshold() == th
    if hasattr(gc, "get_freeze_count"):
        assert gc.get_freeze_count() == 0


def test_rt_report_never_raises():
    r = loop_rt.rt_report()
    assert r["platform"] == sys.platform
    if sys.platform.startswith("linux"):
        assert "fifo_allowed" in r


def _child_sleep(q):
    q.put(os.getpid())
    time.sleep(5)


@pytest.mark.skipif(not sys.platform.startswith("linux") or len(os.sched_getaffinity(0)) < 2,
                    reason="Linux with >= 2 cores")
@pytest.mark.parametrize("scope", ["thread", "process"])
def test_split_threads_and_children(monkeypatch, scope):
    monkeypatch.setattr(loop_rt, "SCOPE", scope)
    cpus = os.sched_getaffinity(0)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_child_sleep, args=(q,), daemon=True)
    p.start()
    pid = q.get(timeout=30)
    ev = threading.Event()
    seen = {}

    def other():
        seen["tid"] = threading.get_native_id()
        ev.wait(5)

    t = threading.Thread(target=other, daemon=True)
    t.start()
    time.sleep(0.05)
    try:
        info = loop_rt.isolate(sample_s=0.0, enable=True)
        (ctrl,) = info["control_core"]
        assert os.sched_getaffinity(threading.get_native_id()) == {ctrl}
        assert os.sched_getaffinity(seen["tid"]) == ({ctrl} if scope == "process" else cpus - {ctrl})
        assert os.sched_getaffinity(pid) == cpus - {ctrl}
        assert os.getpriority(os.PRIO_PROCESS, pid) >= loop_rt.CHILD_NICE
        # a thread the control thread starts later inherits its core until it adopts
        box = {}

        def late():
            box["before"] = os.sched_getaffinity(0)
            loop_rt.adopt()
            box["after"] = os.sched_getaffinity(0)

        t2 = threading.Thread(target=late)
        t2.start()
        t2.join()
        assert box["before"] == {ctrl} and box["after"] == ({ctrl} if scope == "process" else cpus - {ctrl})
    finally:
        loop_rt.release()
        ev.set()
        p.terminate()
    assert os.sched_getaffinity(0) == cpus


# --- pp9: the planner processes off the cores the perfguard pins everything else to -------------------
def test_plan_cores_auto_leaves_the_pinned_cores():
    rest = {4, 5, 6, 7, 11, 12, 13}
    assert loop_rt.plan_cores(rest, {11, 12, 13}, "auto") == {4, 5, 6, 7}  # the Thor: user processes pinned to 11-13
    assert loop_rt.plan_cores(rest, None, "auto") is None  # nothing pinned (Mac, desktop): every rest core
    assert loop_rt.plan_cores(rest, {5, 6, 7, 11, 12, 13}, "auto") is None  # fewer than PLAN_CORES_MIN left
    assert loop_rt.plan_cores(rest, {11, 12, 13}, "all") is None
    assert loop_rt.plan_cores(rest, None, "4-6,9") == {4, 5, 6}  # a list, inside the rest only


def test_apply_puts_planners_on_their_cores(monkeypatch):
    sets = {}
    monkeypatch.setattr(loop_rt, "_children", lambda pid: [101, 102])
    monkeypatch.setattr(loop_rt, "_tids", lambda pid: [pid])
    monkeypatch.setattr(loop_rt, "_set", lambda tid, cpus, nice: sets.__setitem__(tid, set(cpus)) or True)
    monkeypatch.setattr(loop_rt, "_PLANNERS", {101})
    rest = {4, 5, 6, 7, 11, 12, 13}
    for k, v in (("ctrl", {3}), ("rest", rest), ("tid", threading.get_native_id()), ("scope", "process"),
                 ("pinned", {11, 12, 13})):
        monkeypatch.setitem(loop_rt._STATE, k, v)
    for env, excl, want_plan, want_other in (("auto", "0", {4, 5, 6, 7}, rest), ("all", "0", rest, rest),
                                             ("4-6", "1", {4, 5, 6}, {7, 11, 12, 13})):
        monkeypatch.setenv(loop_rt.PLAN_CORES_ENV, env)
        monkeypatch.setenv(loop_rt.PLAN_EXCLUSIVE_ENV, excl)
        out = loop_rt._apply()
        assert sets[101] == want_plan and sets[102] == want_other and out["children"] == 2
