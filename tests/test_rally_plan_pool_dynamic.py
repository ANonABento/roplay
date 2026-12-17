"""pp9: the planner pool's exact solves without the batch barrier (plan_pool._exacts_dynamic), "push" (the worker hands
out each rank) and "pull" (the processes take ranks off a shared counter).

The processes are stand-in threads on real pipes running plan_pool's own pull loop (each solve sleeps a per-rank delay,
so later ranks often finish first; any other op is echoed), so the dispatch logic is tested without the planner:
results come back in rank order, a caller that stops early leaves nothing stale on the pipes, a call between two yields
keeps the later results, and a process's error is raised at its rank.
"""

from __future__ import annotations

import multiprocessing as mp
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from roplay.rally import plan_pool
from roplay.rally.plan_pool import PlanPool, PoolError


class _Kit:
    def __init__(self, delays, fail_rank):
        self.delays, self.fail_rank = delays, fail_rank

    def exact(self, ch, cands, lim, posture):
        time.sleep(self.delays.get(ch.rank, 0.0))
        if ch.rank == self.fail_rank:
            raise RuntimeError(f"boom at {ch.rank}")
        ex = None if ch.rank % 4 == 3 else SimpleNamespace(ci=ch.ci, rank=ch.rank)  # some ranks: no exact pose
        return ex, {"solved": 1}


def _server(conn, kit, shared):
    while True:
        msg = conn.recv()
        if msg is None:
            break
        op, args = msg
        if op == "exacts_pull":
            plan_pool._pull(conn, kit, shared, *args)
        elif op == "exact":
            try:
                conn.send(("ok", kit.exact(*args)))
            except RuntimeError as e:
                conn.send(("error", f"RuntimeError: {e}"))
        else:
            conn.send(("ok", (op, args)))


def _pool(procs, delays, fail_rank=None):
    pool = PlanPool.__new__(PlanPool)
    pool._conns, pool._threads = [], []
    pool._shared = (mp.Value("q", 0, lock=False), mp.Value("q", 0))
    kit = _Kit(delays, fail_rank)
    for _ in range(procs):
        a, b = mp.Pipe()
        t = threading.Thread(target=_server, args=(b, kit, pool._shared), daemon=True)
        t.start()
        pool._conns.append(a)
        pool._threads.append(t)
    pool._procs = []
    pool.lc = None
    return pool


def _stop(pool):
    for c in pool._conns:
        pool._drain(pool._conns.index(c))
        c.send(None)
    for t in pool._threads:
        t.join(timeout=2.0)


def _top(n):
    cands = [(0.1 * k, np.full(3, k, float), np.zeros(3), np.zeros(3)) for k in range(4)]
    return [SimpleNamespace(rank=k, ci=k % 4) for k in range(n)], cands


@pytest.fixture(autouse=True, params=["push", "pull"])
def _mode(request, monkeypatch):
    monkeypatch.setattr(plan_pool, "POOL_MODE", request.param)
    return request.param


def test_results_in_rank_order_with_later_ranks_finishing_first():
    delays = {0: 0.03, 1: 0.0, 2: 0.01, 4: 0.02, 5: 0.0}
    pool = _pool(3, delays)
    lc = SimpleNamespace(stats={})
    top, cands = _top(9)
    try:
        got = list(pool.exacts(lc, top, cands, None, {}))
    finally:
        _stop(pool)
    assert [None if g is None else g.rank for g in got] == [None if k % 4 == 3 else k for k in range(9)]
    for g in got:
        if g is not None:  # rebound to the caller's candidate arrays (identity), as the batch path does
            assert g.p_ball is cands[g.ci][1] and g.t_c == cands[g.ci][0]
    assert lc.stats["solved"] == 9


def test_stopping_early_leaves_no_stale_result_for_the_next_call():
    pool = _pool(3, {0: 0.0, 1: 0.03, 2: 0.03})
    lc = SimpleNamespace(stats={})
    top, cands = _top(6)
    try:
        for g in pool.exacts(lc, top, cands, None, {}):
            break  # the caller took rank 0; ranks 1-2 are still being solved
        for i in range(3):  # the next job's calls get their own answers
            pool._call(i, "screen", i)
            assert pool._get(i) == ("screen", (i,))
        assert pool._busy_map() == {}
    finally:
        _stop(pool)


def test_a_call_between_two_yields_keeps_the_later_results():
    pool = _pool(2, {0: 0.0, 1: 0.02, 2: 0.02})
    lc = SimpleNamespace(stats={})
    top, cands = _top(5)
    out = []
    try:
        for g in pool.exacts(lc, top, cands, None, {}):
            out.append(None if g is None else g.rank)
            if len(out) == 1:  # as check_plan's samples on the pool while the exacts run
                for i in range(2):
                    pool._call(i, "check", "x")
                    assert pool._get(i) == ("check", ("x",))
    finally:
        _stop(pool)
    assert out == [0, 1, 2, None, 4]


def test_a_process_error_is_raised_at_its_rank():
    pool = _pool(3, {}, fail_rank=2)
    lc = SimpleNamespace(stats={})
    top, cands = _top(6)
    seen = []
    try:
        with pytest.raises(PoolError, match="boom at 2"):
            for g in pool.exacts(lc, top, cands, None, {}):
                seen.append(g.rank)
        for i in range(3):  # the pipes are clean afterwards
            pool._call(i, "screen", 0)
            assert pool._get(i) == ("screen", (0,))
    finally:
        _stop(pool)
    assert seen == [0, 1]
