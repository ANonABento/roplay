"""The fast plan path's last step on the planner pool, one whole option per process (12-22, pp-learnplan2).

`LowCapStroke._take` goes through the screened options in rank order: per option the exact pose (IK), the stroke
(`_build`, the chain stroke first), `check_plan`, the reach rule; the first that passes is the plan. On the pool
(roplay.rally.plan_pool) only the IK went out to the processes; the stroke and the check (~2-3 ms each, with
ROPLAY_CHECK_FAST) ran one option at a time in the robot process -- and the slow plans are the ones where several
options fail in turn (recorded robot-path jobs, scripts/analysis/plan_phase_bench.py; docs/research/
pp_1222_pp-learnplan2.md). Here a process takes a whole option (`take_one`: IK, stroke, check, reach), the next rank
goes to whichever process is free (the pool's "push" order), and the robot process reads the results in rank order and
takes the first that passed -- the option the one-at-a-time loop takes -- and builds its stroke again (`_build`, ~0.1 ms,
a pure function of the option and the arm's state: the plan the process checked; a plan holds closures, so it doesn't
travel). Same code on the same inputs (only the processes' own Jacobian-cache history can differ, as for the pool's IK
since 12-14).

A re-plan's stroke starts with `pre` (the old path until the new one takes over: a closure over the old plan, which
can't go to a process). It goes as a table (`Tab`) of its exact joint values at every time the process will read it
-- check_plan's 5 ms samples (the same running sum from the plan's start), plan_reach's 10 ms ones (np.arange from the
same start); the robot process builds the plan it takes with the real `pre`.

Behind ROPLAY_POOL_TAKE=1 (lowcap_fast.POOL_TAKE, default off: the same plans, no faster at p90 on recorded jobs),
only with the fast path on (ROPLAY_RALLY_LEARNED_PLAN=1) and a pool.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

REACH_DT = 0.01  # lowcap.plan_reach's default step


@dataclass
class Tab:
    """A segment that knows its joint values only at listed times (a re-plan's `pre`, for a pool process)."""
    t0: float
    t1: float
    table: Dict[float, Dict[str, float]]
    nodes: List[Dict[str, float]] = field(default_factory=list)

    def at(self, t: float, names=None) -> Dict[str, float]:
        return dict(self.table[t])  # (a time not listed: KeyError -- the job fails, never a guessed pose)


def tabulate(pre, names) -> Optional[Tab]:
    """`pre` (a Hold, or None) as a Tab at every time check_plan / plan_reach read before pre.t1."""
    if pre is None:
        return None
    times = []
    t = pre.t0
    while t < pre.t1 + 0.01:  # check_plan's samples (the running sum from the plan's start = pre.t0)
        times.append(t)
        t += 0.005
    times += [float(x) for x in np.arange(pre.t0, pre.t1 + 0.02, REACH_DT)]  # plan_reach's
    return Tab(pre.t0, pre.t1, {x: pre.at(x, names) for x in times}, [dict(n) for n in pre.nodes])


def check_rally(kin, gate, table, cfg, names, reach_limit_m):
    """A Rally (its own body_gap: the fast check applies) holding only what check_plan / plan_reach read."""
    from roplay.rally.routine import Rally

    class _CheckRally(Rally):
        def __init__(self):  # noqa: D401 -- no robot, no zones
            self.kin, self.gate, self.table, self.cfg, self.names = kin, gate, table, cfg, list(names)
            self.reach_limit_m = reach_limit_m

    return _CheckRally()


def take_one(kit, ch, cands, lim, posture, t_go: float, state, pre: Optional[Tab], chain: bool, check_fast: bool):
    """In a pool process: _take's per-option step for one option. (ex or None, passed, why, notes, chain_used)."""
    from roplay.rally import swing_check
    from roplay.rally.lowcap import check_plan, plan_reach

    lc = kit.lc
    lc.stats.clear()
    lc.chain = bool(chain)
    swing_check.ENABLED = bool(check_fast)
    rally = kit.check_rally
    ex = lc._exact(ch, cands, lim, posture)
    if ex is None:
        why = "contact pose / push off at the exact pose"
        lc._note(why)
        return None, False, why, dict(lc.stats), False
    why, plan, used = "no plan", None, False
    for shaped, used in ([(False, True)] if chain else []) + [(False, False)]:
        plan, w = lc._build(ex, t_go, state, lim, pre, shaped=shaped, **({"chain": True} if used else {}))
        if plan is None:
            why = w
            lc._note(w.split(" needs")[0] if "needs" in w else w)
            continue
        g = check_plan(plan, rally, lim)
        if not g.ok:
            why = "gate: " + g.detail
            lc._note(("chain " if used else "") + "gate: " + g.reason)
            plan = None
            continue
        if getattr(rally, "reach_limit_m", None) is not None and plan_reach(plan, rally) > rally.reach_limit_m:
            why = "reach: the paddle past the person rule's radius"
            lc._note(why)
            plan = None
            continue
        if chain:
            lc._note("chain stroke" if used else "plain stroke (chain fell back)")
        break
    return ex, plan is not None, why, dict(lc.stats), used


def takes(pool, top, cands, lim, posture, t_go, state, pre_tab, chain: bool, check_fast: bool) -> Iterator[Tuple]:
    """take_one for each of `top` on the pool's processes (the next rank to whichever is free), results in rank order.
    Results still running when the caller stops are read and dropped before that process's next call (the pool's
    exact-solve bookkeeping)."""
    busy = pool._busy_map()
    pool._gen = gen = pool.__dict__.get("_gen", 0) + 1
    got: Dict[int, Any] = {}
    nxt = 0
    pool._sink = (gen, got)
    try:
        for k in range(len(top)):
            while k not in got:
                for i in range(pool.procs):
                    if nxt < len(top) and i not in busy:
                        pool._conns[i].send(("take", (top[nxt], cands, lim, posture, t_go, state, pre_tab, chain,
                                                      check_fast)))
                        busy[i] = (gen, nxt)
                        nxt += 1
                pool._collect()
            kind, out = got.pop(k)
            if kind != "ok":
                from roplay.rally.plan_pool import PoolError

                raise PoolError(out)
            yield out
    finally:
        if pool.__dict__.get("_sink") is not None and pool._sink[0] == gen:
            pool._sink = None


def pooled_take(lc, pool, top, cands, ekf, now, lim, state, t_go, pre) -> Tuple[Optional[object], str]:
    """LowCapStroke._take for `top` with one whole option per pool process (module doc): the same option, the same plan,
    the same notes (the options up to the one taken, in rank order)."""
    from roplay.rally import swing_check

    names = lc.rally.names
    posture = dict(zip(names, np.asarray(state[0], float).tolist()))
    tab = tabulate(pre, names)
    why = "no plan"
    chain = bool(getattr(lc, "chain", False))
    for ex, passed, w, notes, used in takes(pool, top, cands, lim, posture, t_go, state, tab, chain, swing_check.ENABLED):
        for key, v in notes.items():
            lc.stats[key] = lc.stats.get(key, 0) + v
        if not passed:
            why = w
            continue
        pool._rebind(ex, cands)
        plan, w = lc._build(ex, t_go, state, lim, pre, **({"chain": True} if used else {}))
        if plan is None:  # (can't happen: the process built this stroke from the same inputs)
            raise RuntimeError(f"pool take: the stroke the process checked didn't build here ({w})")
        return lc._accept(ex, plan, False, used, ekf, now, cands, pre)
    return None, why
