"""Keep the rally's 100 Hz control loop on time while the planner pool and the sensor processes load the CPU (pp7, 12-16).

The budget stage on the Thor (8 cores, 12-16): with 1 planner process the control loop had 0 ticks over the HAL's
15 ms watchdog; with 2-3 it had 7-18. The loop's process is runnable at the same priority as 5-7 busy children
(tracker, 3 watch sources, 1-3 planners) plus the vendor's ~1.2 cores on 11-13: when the cores are full, the
scheduler can leave the loop's wakeup (or the plan-worker thread holding the GIL the loop waits for) queued behind a
child for a slice (CFS: ~3-4 ms per runnable task at this load).

`isolate()` (Linux; nothing elsewhere) splits the cores this process may use, derived at run time, never hardcoded:
- the control core(s): the CONTROL_CORES least busy cores of our affinity set over a short /proc/stat sample (ties: the
  lowest numbers); this process on them -- scope "process" (default): every thread of it (the loop, the plan worker,
  the GDK client threads), so the thread holding the GIL the loop waits for is never queued behind a child (the
  container A/B, 12-16: with the plan worker on the busy cores the loop still missed 65 ticks in 20 s at pool 1); scope
  "thread": the loop thread alone there, every other thread with the children;
- the other cores: every child process (all their threads) at CHILD_NICE or above (a nice is only ever raised: any
  user may);
- the process's heap frozen (gc.freeze: a full collection then walks only what was made since; a gen-2 pass of this
  process -- MuJoCo, numba, the twin -- holds the GIL for ms) and gen-0 collections made rarer (GC_GEN0);
- SCHED_FIFO for the control thread only when the user may (root / RLIMIT_RTPRIO > 0) and asked
  (ROPLAY_LOOP_RT=fifo); `rt_report()` says what is possible and what would need sudo.

Scope "thread": threads started later by the control thread inherit its core: `adopt()` (the plan worker calls it at
its first job) moves the calling thread to the other cores. `sweep()` re-applies the split to every thread / child (the
play stage calls it per point). With fewer than 2 cores there is nothing to split: the nice / gc parts only.

$ROPLAY_LOOP_RT: "auto" (default since the Thor's 12-16 budget A/B: the above), "off" (nothing, the pre-pp7 state), "fifo" (also SCHED_FIFO when allowed). The budget stage's --loop-rt windows split regardless (enable=True).
Measured so far (12-16, Mac colima container, 4 cores + a 0.9-core vendor stand-in, 20 s windows; the host Mac was
loaded, so its vCPUs were preempted -- gaps of 50-135 ms happened with the loop alone on its core): ticks over 15 ms
130 -> 65 (pool 1, loop alone), 263 -> 179 and 245 -> 194 (pools 1 / 2, process scope), 181 -> 178 (pool 3); in a
saturated box the children lose a core (plan p90 and tracker p90 up). The Thor decided (12-16 budget, 30 s windows,
off -> auto): plan p90 1 proc 113 -> 101 ms, 2 procs 224 -> 88, 3 procs 253 -> 81; ticks over 15 ms 3 procs 31 -> 0.
$ROPLAY_LOOP_RT_SCOPE: "process" (default) / "thread". $ROPLAY_LOOP_CORES: the control cores (default 1).
"""

from __future__ import annotations

import gc
import os
import sys
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Set

LINUX = sys.platform.startswith("linux")
ENV = "ROPLAY_LOOP_RT"
# the children's nice: above the sensor processes' own 3 (sense_procs.SENSE_NICE) so a planner never wins a wakeup
# race against the tracker either; the plan worker thread (in this process) stays at the process's nice. CFS weights:
# nice 0 vs 5 is ~3:1 (each step ~1.25x), so a nice-0 thread runnable next to a nice-5 child gets ~75 % of the core
CHILD_NICE = int(os.environ.get("ROPLAY_LOOP_CHILD_NICE", "5"))
GC_GEN0 = 50_000  # gen-0 threshold while isolated (CPython's 2000 -> a young collection every ~25x fewer allocations)
SAMPLE_S = 0.3  # the /proc/stat sample that picks the control core (30 ticks at USER_HZ 100)
FIFO_PRIO = 10  # SCHED_FIFO priority asked (servo_rt.FIFO_PRIO's: under the kernel's own threads at 50)
SCOPE = os.environ.get("ROPLAY_LOOP_RT_SCOPE", "process").strip().lower()
# the control process's cores: its CPU is ~0.3 of a core with the pool (budget 12-16: control 21-28 %), so one core
# holds it; more only takes cores from the planner / sensor children
CONTROL_CORES = int(os.environ.get("ROPLAY_LOOP_CORES", "1"))

# pp9 (12-17): the planner pool's processes off the cores every other user process is pinned to. On the Thor the
# vendor perfguard pins user processes to 11-13 (~160 vendor processes, 70-80 % busy); a planner woken there runs at
# nice 5 beside nice-0 vendor work. The budget stage (3 planners, loop rt, 30 s windows): plan p90 64.2 / 64.2 / 65.1 /
# 67.4 / 64.6 / 67.2 ms on all the rest cores -> 54.7 / 56.7 ms on 4-7 (tracker p90 10-12 ms, watch p90 18 -> 22 ms:
# inside their bars). $ROPLAY_PLAN_CORES: "auto" (default: the rest minus cpu_budget.default_cpus(), the perfguard's
# pin, if at least PLAN_CORES_MIN cores; else all of the rest), "all" (the pp7 state) or a cpu list ("4-7", inside the
# rest). $ROPLAY_PLAN_EXCLUSIVE=1: every other child off the planners' cores (53.9 / 53.5 ms, watch p90 24-27 ms: not
# the default)
PLAN_CORES_ENV, PLAN_EXCLUSIVE_ENV = "ROPLAY_PLAN_CORES", "ROPLAY_PLAN_EXCLUSIVE"
PLAN_CORES_MIN = 2

_STATE: Dict[str, Any] = {}
_LOCK = threading.Lock()
_PLANNERS: Set[int] = set()


def register_planners(pids: Iterable[int]) -> None:
    """The planner pool's process ids (plan_pool.PlanPool registers its own): $ROPLAY_PLAN_CORES applies to them."""
    _PLANNERS.update(int(p) for p in pids)


def plan_cores(rest: Iterable[int], pinned: Optional[Set[int]] = None,
               setting: Optional[str] = None) -> Optional[Set[int]]:
    """The planner processes' cores out of `rest` ($ROPLAY_PLAN_CORES, see PLAN_CORES_ENV), or None: all of rest.
    pinned: the perfguard's default pin (cpu_budget.default_cpus())."""
    from roplay.rally.cpu_budget import parse_cpus

    rest = set(rest)
    v = (os.environ.get(PLAN_CORES_ENV, "auto") if setting is None else setting).strip().lower()
    if v in ("all", "off", "0"):
        return None
    if v in ("", "auto"):
        got = rest - set(pinned or ())
        return got if len(got) >= PLAN_CORES_MIN and got != rest else None
    got = parse_cpus(v) & rest
    return got or None


def policy() -> str:
    p = os.environ.get(ENV, "auto").strip().lower()
    return p if p in ("auto", "fifo", "off") else "off"


def _tids(pid: int) -> List[int]:
    try:
        return [int(t) for t in os.listdir(f"/proc/{pid}/task")]
    except OSError:
        return []


def _children(pid: int) -> List[int]:
    """Every descendant process of pid (Linux /proc/<pid>/task/*/children)."""
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        for t in _tids(p):
            try:
                with open(f"/proc/{p}/task/{t}/children") as f:
                    kids = [int(x) for x in f.read().split()]
            except OSError:
                kids = []
            for k in kids:
                if k not in out:
                    out.append(k)
                    todo.append(k)
    return out


def pick_control_core(cpus: Iterable[int], busy: Optional[Dict[int, float]] = None) -> int:
    """The least busy core of `cpus` (busy: {core: fraction}; missing = 0); ties: the lowest number."""
    return pick_control_cores(cpus, busy, 1)[0]


def pick_control_cores(cpus: Iterable[int], busy: Optional[Dict[int, float]] = None, n: int = 1) -> List[int]:
    """The n least busy cores of `cpus` (busy: {core: fraction}, to 1 %; missing = 0); ties: the lowest numbers."""
    busy = busy or {}
    return sorted(sorted(cpus), key=lambda c: (round(busy.get(c, 0.0), 2), c))[:max(1, n)]


def sample_busy(cpus: Iterable[int], secs: float = SAMPLE_S) -> Dict[int, float]:
    from roplay.rally.cpu_budget import core_ticks

    a = core_ticks()
    time.sleep(secs)
    b = core_ticks()
    return {c: (b[c][0] - a[c][0]) / max(1, b[c][1] - a[c][1]) for c in cpus if c in a and c in b}


def _set(tid: int, cpus: Set[int], nice: Optional[int]) -> bool:
    try:
        os.sched_setaffinity(tid, cpus)
        if nice is not None and os.getpriority(os.PRIO_PROCESS, tid) < nice:
            os.setpriority(os.PRIO_PROCESS, tid, nice)
        return True
    except (OSError, PermissionError):
        return False  # a thread that ended meanwhile / not ours


def fifo_allowed() -> bool:
    if not LINUX:
        return False
    try:
        import resource

        if os.geteuid() == 0:
            return True
        soft, _ = resource.getrlimit(resource.RLIMIT_RTPRIO)
        return soft == resource.RLIM_INFINITY or soft >= FIFO_PRIO
    except (ImportError, AttributeError, OSError, ValueError):
        return False


def rt_report() -> Dict[str, Any]:
    """What this user may do for the loop's priority (read-only): nice floor, rtprio limit, FIFO, and the sudo steps."""
    out: Dict[str, Any] = {"platform": sys.platform}
    if not LINUX:
        return out
    try:
        import resource

        out["rlimit_rtprio"] = resource.getrlimit(resource.RLIMIT_RTPRIO)
        out["rlimit_nice"] = resource.getrlimit(resource.RLIMIT_NICE)  # 20 - soft = the lowest nice we may set
    except (ImportError, AttributeError, OSError, ValueError):
        pass
    out["euid"] = os.geteuid()
    out["fifo_allowed"] = fifo_allowed()
    try:
        out["sched_rt_runtime_us"] = int(open("/proc/sys/kernel/sched_rt_runtime_us").read())
    except (OSError, ValueError):
        pass
    if not out["fifo_allowed"]:
        out["needs_sudo"] = ("SCHED_FIFO for the loop: `rtprio` for this user (/etc/security/limits.d/99-roplay-rt.conf: "
                             "'<user> - rtprio 20', then a new login) or `sudo setcap cap_sys_nice+ep <python>`; a nice "
                             "below 0: 'nice -5' in the same file. Neither is changed here (system config).")
    return out


def isolate(children: Iterable[int] = (), sample_s: float = SAMPLE_S, enable: Optional[bool] = None) -> Dict[str, Any]:
    """Split our cores: this process (or, scope "thread", the calling thread: the control loop) on the least busy one,
    the children on the rest (module doc). enable: None = as $ROPLAY_LOOP_RT says; True / False = regardless (the
    budget stage's A/B windows). Returns what it did (logged into the run's summary). `release()` undoes it."""
    with _LOCK:
        info: Dict[str, Any] = {"policy": policy(), "platform": sys.platform}
        if enable is False or (enable is None and policy() == "off"):
            return info
        if not _STATE.get("gc"):
            _STATE["gc"] = {"threshold": gc.get_threshold(), "frozen": False}
            gc.collect()
            if hasattr(gc, "freeze"):
                gc.freeze()
                _STATE["gc"]["frozen"] = True
            gc.set_threshold(GC_GEN0, *gc.get_threshold()[1:])
        info["gc"] = {"frozen": _STATE["gc"]["frozen"], "gen0": GC_GEN0}
        if not LINUX:
            return info
        cpus = os.sched_getaffinity(0)
        info["cpus"] = sorted(cpus)
        if len(cpus) < 2:
            info["split"] = "one core: nothing to split"
            return info
        busy = sample_busy(cpus, sample_s) if sample_s > 0 else {}
        ctrl = set(pick_control_cores(cpus, busy, min(CONTROL_CORES, len(cpus) - 1)))
        rest = set(cpus) - ctrl
        scope = SCOPE if SCOPE in ("process", "thread") else "process"
        from roplay.rally.cpu_budget import default_cpus

        _STATE.update(ctrl=ctrl, rest=rest, cpus=set(cpus), tid=threading.get_native_id(), pid=os.getpid(),
                      extra=set(int(c) for c in children), scope=scope, pinned=default_cpus())
        info.update(control_core=sorted(ctrl), rest=sorted(rest), scope=scope,
                    busy_pct={c: round(100 * v) for c, v in sorted(busy.items())}, child_nice=CHILD_NICE)
        info.update(_apply())
        if policy() == "fifo" and fifo_allowed():
            try:
                os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(FIFO_PRIO))  # 0 = the calling thread
                info["fifo"] = FIFO_PRIO
            except OSError as e:
                info["fifo_error"] = str(e)
        _STATE["info"] = info
        return info


def _apply() -> Dict[str, Any]:
    """The split on every thread of this process and every child process (the caller holds _LOCK)."""
    ctrl, rest, me = _STATE["ctrl"], _STATE["rest"], _STATE["tid"]
    moved, kids = 0, 0
    _set(me, ctrl, None)
    others = ctrl if _STATE.get("scope") == "process" else rest
    for t in _tids(os.getpid()):
        if t != me and _set(t, others, None):
            moved += 1
    plan = plan_cores(rest, _STATE.get("pinned"))
    excl = plan is not None and os.environ.get(PLAN_EXCLUSIVE_ENV, "0") == "1" and bool(set(rest) - plan)
    for pid in set(_children(os.getpid())) | _STATE.get("extra", set()):
        kids += 1
        cores = rest
        if plan is not None and pid in _PLANNERS:
            cores = plan
        elif excl:
            cores = set(rest) - plan
        for t in _tids(pid):
            _set(t, cores, CHILD_NICE)
    out = {"threads_moved": moved, "children": kids}
    if plan is not None:
        out.update(plan_cores=sorted(plan), plan_exclusive=excl)
    return out


def active() -> bool:
    return "ctrl" in _STATE


def adopt() -> None:
    """The calling thread (not the control loop) onto the other cores: a thread the control thread started inherits
    its one core (the plan worker calls this at its first job). Nothing while not isolated."""
    if not active() or threading.get_native_id() == _STATE.get("tid") or _STATE.get("scope") == "process":
        return
    _set(threading.get_native_id(), _STATE["rest"], None)


def sweep() -> Dict[str, Any]:
    """Re-apply the split (threads / children started since isolate); nothing while not isolated."""
    with _LOCK:
        if not active():
            return {}
        return _apply()


def release() -> None:
    """Every thread and child back on all the cores isolate() found; gc as it was (tests, the stage's end). Nice values
    stay (a process can't lower them again)."""
    with _LOCK:
        if active():
            cpus = _STATE["cpus"]
            for t in _tids(os.getpid()):
                _set(t, cpus, None)
            for pid in _children(os.getpid()):
                for t in _tids(pid):
                    _set(t, cpus, None)
            for k in ("ctrl", "rest", "cpus", "tid", "pid", "extra", "info", "scope", "pinned"):
                _STATE.pop(k, None)
        g = _STATE.pop("gc", None)
        if g:
            if g["frozen"] and hasattr(gc, "unfreeze"):
                gc.unfreeze()
            gc.set_threshold(*g["threshold"])
