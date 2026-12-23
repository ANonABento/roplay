"""sim2-infra: the nav sim's one time source (sim_clock). The wall clock keeps the twin's old behaviour exactly; the
robot path's defaults are untouched; the lock-step clock is deterministic, fast, and lets go of its patches."""

from __future__ import annotations

import inspect
import threading
import time

import pytest

from roplay.runtime.navigation import sim_clock
from roplay.runtime.navigation.sim_clock import Lockstep, WallClock


# --- the wall clock: today's behaviour, pinned ---------------------------------------------------------------------------
class _Ev:
    def __init__(self):
        self.got = []

    def wait(self, t):
        self.got.append(t)
        return False


def test_wall_clock_divides_by_speedup():
    ev = _Ev()
    WallClock(4.0).wait(ev, 2.0)
    WallClock(4.0).wait(ev, -1.0)
    assert ev.got == [0.5, 0.0]


def test_fake_world_default_timer_is_the_scaled_wall_clock(monkeypatch):
    from roplay.runtime.navigation.fake_vendor import CALL_S, FakeWorld

    w = FakeWorld(speedup=10.0)
    assert isinstance(w.timer, WallClock) and w.timer.speedup == 10.0
    w.speedup = 2.0  # (tests change a world's speedup: the timer follows)
    assert w.timer.speedup == 2.0
    slept = []
    monkeypatch.setattr(sim_clock.time, "sleep", lambda s: slept.append(s))
    w._call("x")
    assert slept == [pytest.approx(CALL_S / 2.0)]
    ev = _Ev()
    w.wait(ev, 1.0)
    assert ev.got == [0.5]


def test_robot_path_defaults_are_the_real_clock():
    from roplay.runtime.navigation.floor_watch import FloorWatch
    from roplay.runtime.navigation.real_nav import RealNavDriver
    from roplay.runtime.navigation.real_nav_person import TrackerSource
    from roplay.runtime.navigation.real_nav_pose import PoseWatch, TwistLink

    for cls in (RealNavDriver, PoseWatch, TwistLink, FloorWatch):
        p = inspect.signature(cls.__init__).parameters
        assert p["clock"].default is time.monotonic, cls
        if "wait" in p:
            assert p["wait"].default is None, cls
    p = inspect.signature(TrackerSource.__init__).parameters
    assert p["sleep"].default is time.sleep and p["clock"].default is time.monotonic


# --- lock-step ---------------------------------------------------------------------------------------------------------
def _trace_run():
    clk = Lockstep(pace=1000.0).install()
    trace = []
    stop = threading.Event()

    def loop(name, dt):
        ev = threading.Event()
        while not stop.is_set():
            clk.wait(ev, dt)
            trace.append((round(clk.now(), 6), name))

    ths = [threading.Thread(target=loop, args=(n, dt), daemon=True) for n, dt in (("a", 0.02), ("b", 0.05), ("c", 0.1))]
    for t in ths:
        t.start()
    t0 = time.perf_counter()
    clk.sleep(100.0)  # 100 sim s
    wall = time.perf_counter() - t0
    stop.set()
    for t in ths:
        t.join(1.0)
    st = clk.stats()
    clk.close()
    return trace, wall, st


def test_lockstep_is_deterministic_and_fast():
    t1, wall, st = _trace_run()
    t2, _, _ = _trace_run()
    assert t1 == t2
    assert len([x for x in t1 if x[1] == "a"]) >= 4990
    assert wall < 5.0  # (100 sim s; the old 4x wall clock: 25 s)
    assert st["stalls"] == 0
    assert threading.Event.wait is sim_clock._ORIG_EVENT_WAIT and time.sleep is sim_clock._ORIG_SLEEP


def test_lockstep_event_wait_join_and_locks_are_sim_aware():
    clk = Lockstep(pace=1000.0).install()
    try:
        lock = threading.Lock()  # (made by this test module: not roplay.* -> a plain lock)
        assert not isinstance(lock, sim_clock.SimLock)
        sl = sim_clock.SimLock()
        got = []

        def holder():
            with sl:
                time.sleep(5.0)  # patched: 5 sim s holding the lock (as TwistLink.send through a GDK call)
                got.append(("released", clk.now()))

        def taker():
            ev = threading.Event()
            ev.wait(1.0)  # patched: 1 sim s
            with sl:
                got.append(("took", clk.now()))

        th = [threading.Thread(target=holder), threading.Thread(target=taker)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        assert got == [("released", 5.0), ("took", 5.0)]
        assert clk.stats()["stalls"] == 0
    finally:
        clk.close()


def test_lockstep_close_restores_wall_pacing():
    clk = Lockstep(pace=100.0).install()
    clk.close()
    t0 = time.perf_counter()
    clk.wait(threading.Event(), 1.0)  # 1 sim s at 100x -> ~10 ms
    assert 0.005 < time.perf_counter() - t0 < 0.5
    assert threading.Thread.start is sim_clock._ORIG_START
