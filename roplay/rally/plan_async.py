"""Planning beside the control loop (12-14): the rally's planner, re-planner and re-aim run as jobs off the 100 Hz loop.

Why: on the robot path the planner ran inside the loop (rally_play._one_ball) and took p50 144 / p90 260 ms on the
5090 desktop (pp_robot_REPORT.md), so the loop stopped streaming for that long (the HAL watchdog trips after 15 ms
without a command) and the latency guard dropped nearly every plan: the arm never swung.

The contract (the same on the robot and in the twin, so the twin's number says what the robot does):
- one job at a time. A job asked at robot time `t_req` is computed AS IF APPLIED at `t_apply = t_req + budget_s`:
  a first plan starts one command lead after t_apply, a re-plan takes over from the arm's planned state there, a
  re-aim ramps in from there;
- the loop applies the result at its first tick at or after t_apply, and only if the job finished by then (late:
  dropped), nothing it was computed from has changed since (`version`: stale -> dropped), and (rally_play's check) the
  plan's start is still ahead of the last command sent. Until then the loop keeps streaming its hold / glide / swing;
- modes: "thread" (the robot: a worker thread; the loop polls), "fixed" (twin, deterministic: computed inline, ready
  at t_apply -- the scorecard's mode), "wall" (twin dry runs: computed inline, dropped when its wall time on this
  machine was over the budget, as the robot would drop it).

Only rally state the loop never touches is read by a job: a snapshot of the ball predictor (copied at the request), the
plan / offset objects (immutable once made), the IK model (PaddleKin.ik: only jobs use it while the worker is on) and
PaddleKin.fk (a private MjData per thread). The planner's own bookkeeping (LowCapStroke._last, stats) is the worker's.
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from roplay.rally import loop_rt

# The plan budget: a job asked at t is applied at t + budget. 12-14: the planner's wall time on the robot code path
# (twin dry runs, 5090 desktop, single-threaded BLAS, 3 planner processes: job p90 33-42 ms; one process 55-58 ms);
# the Thor's is measured by R3 shadow (plan_jobs) and the robot command takes --plan-budget. The twin's cost per
# budget (returns fall ~0.35 points a ms past ~15 ms): docs/ping_pong_session_1214.md -- on the 12-13 base. pp9 (12-17,
# today's base at the robot settings: --acc 22, link 1.5, cap 1.5, 10 seeds x 30, gentle + DM, paired vs 50 ms): 90 ms
# -0.2 points (SE 2.5) with the measured eye / view / placement, -0.5 (SE 1.8) with a perfect eye; 120 ms -3.7 (SE 2.1)
# and -0.8 (SE 1.1).
# So up to ~90 ms the budget costs no measurable returns; the robot command keeps its budget above the Thor's p90.
PLAN_BUDGET_S = 0.05
# pp-robotpath (12-22): the play stages' default (scripts/play_rally_robot.py --plan-budget): the Thor's own plan p90 --
# 12-16 budget A/B with loop_rt, 3 planner processes 81 ms (1 / 2 processes 101 / 88; one cold process 74 ms) -- rounded
# up. 50 ms dropped most of the Thor's plans as late. The twin scorecard keeps PLAN_BUDGET_S (its frozen protocol); the
# twin A/B for this default (paired seeds, Thor-like plan times through PlanWorker.delay): docs/research/pp_1222_pp-robotpath.md
THOR_PLAN_BUDGET_S = 0.09
# The loop thread's GIL turn while a worker thread plans (CPython's default is 5 ms): the loop waits at most about
# this long for the interpreter after its sleep, well inside a 10 ms tick and the HAL's 15 ms watchdog
LOOP_SWITCH_S = 0.001
MODES = ("thread", "fixed", "wall")


@dataclass
class Job:
    kind: str  # "plan" (first plan for this ball) / "update" (re-plan, else re-aim)
    t_req: float
    t_apply: float
    version: int
    future: Optional[Future] = None
    result: Any = None
    wall_s: Optional[float] = None
    late: bool = False


@dataclass
class WorkerStats:
    submitted: Dict[str, int] = field(default_factory=dict)
    applied: Dict[str, int] = field(default_factory=dict)
    late: Dict[str, int] = field(default_factory=dict)
    stale: Dict[str, int] = field(default_factory=dict)
    wall_ms: List[float] = field(default_factory=list)
    kind_ms: Dict[str, List[float]] = field(default_factory=dict)  # the same, per job kind

    def add(self, kind: str, ms: float) -> None:
        self.wall_ms.append(ms)
        self.kind_ms.setdefault(kind, []).append(ms)

    def bump(self, d: Dict[str, int], kind: str) -> None:
        d[kind] = d.get(kind, 0) + 1

    def summary(self) -> Dict[str, Any]:
        w = np.array(self.wall_ms)
        out: Dict[str, Any] = {"submitted": dict(self.submitted), "applied": dict(self.applied),
                               "late": dict(self.late), "stale": dict(self.stale), "jobs": int(w.size)}
        if w.size:
            out.update(p50=round(float(np.median(w)), 1), p90=round(float(np.percentile(w, 90)), 1),
                       max=round(float(w.max()), 1))
            out["by_kind"] = {k: {"n": len(v), "p50": round(float(np.median(v)), 1),
                                  "p90": round(float(np.percentile(v, 90)), 1)} for k, v in self.kind_ms.items() if v}
        return out


class PlanWorker:
    """One planning job at a time beside the control loop (module doc)."""

    def __init__(self, budget_s: float = PLAN_BUDGET_S, mode: str = "thread", update_budget_s: Optional[float] = None,
                 delay=None):
        """update_budget_s: the budget of "update" jobs (re-plan / re-aim) when it differs from the first plan's.
        delay (twin "wall" mode only): another machine's plan time to emulate (pp-robotpath, 12-22), see `charged`."""
        if delay is not None and mode != "wall":
            raise ValueError("a plan delay emulates another machine's plan time: the twin's 'wall' mode only")
        self.delay = PlanDelay.parse(delay) if isinstance(delay, str) else delay
        if mode not in MODES:
            raise ValueError(f"plan worker mode {mode!r}: one of {MODES}")
        if not budget_s > 0 or (update_budget_s is not None and not update_budget_s > 0):
            raise ValueError("a plan budget must be > 0 s")
        self.budget_s, self.mode = float(budget_s), mode
        self.budgets = {"plan": self.budget_s, "update": float(update_budget_s or budget_s)}
        self.job: Optional[Job] = None
        self.stats = WorkerStats()
        self._pool: Optional[ThreadPoolExecutor] = None
        self._switch0: Optional[float] = None
        if mode == "thread":
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rally-plan")
            self._switch0 = sys.getswitchinterval()
            sys.setswitchinterval(min(self._switch0, LOOP_SWITCH_S))

    # -- the loop's side -------------------------------------------------------------------------
    @property
    def busy(self) -> bool:
        """A job is in flight (or a late thread job is still running: the worker takes one job at a time)."""
        if self.job is None:
            return False
        if self.job.late and self.job.future is not None and self.job.future.done():
            self.job = None
            return False
        return True

    def submit(self, kind: str, version: int, t_req: float, fn: Callable[[float], Any]) -> bool:
        """Ask for fn(t_apply) (t_apply = t_req + budget). False (nothing asked) while busy."""
        if self.busy:
            return False
        budget = self.budgets.get(kind, self.budget_s)
        job = Job(kind, float(t_req), float(t_req) + budget, int(version))
        self.stats.bump(self.stats.submitted, kind)
        if self.mode == "thread":
            def run(f=fn, t=job.t_apply, j=job, st=self.stats):
                loop_rt.adopt()  # (pp7) off the control loop's core when loop_rt.isolate() split them; else nothing
                t0 = time.perf_counter()
                try:
                    return f(t)
                finally:
                    j.wall_s = time.perf_counter() - t0
                    st.add(j.kind, j.wall_s * 1e3)  # (every job, late ones too: the planner's own time)
            job.future = self._pool.submit(run)
        else:
            t0 = time.perf_counter()
            job.result = fn(job.t_apply)
            job.wall_s = time.perf_counter() - t0
            if self.delay is not None:
                job.wall_s = self.delay.charged(job.wall_s)
            self.stats.add(kind, job.wall_s * 1e3)
            if self.mode == "wall" and job.wall_s > budget:
                job.late = True
        self.job = job
        return True

    def poll(self, now: float, version: int) -> Optional[Job]:
        """At or after the job's t_apply: the job if it can be applied (finished in time, nothing changed since), else
        None (dropped as late / stale, or not time yet). The caller still checks the plan's start against the arm."""
        job = self.job
        if job is None or now < job.t_apply - 1e-9:
            return None
        if self.mode == "thread":
            if not job.late:
                if not job.future.done():
                    job.late = True  # dropped; the worker stays busy until the thread is done (`busy`)
                    self.stats.bump(self.stats.late, job.kind)
                    return None
                job.result = job.future.result()  # (a job's exception surfaces here, in the loop: the rally aborts)
            else:
                return None
        elif job.late:  # "wall": over the budget on this machine
            self.job = None
            self.stats.bump(self.stats.late, job.kind)
            return None
        self.job = None
        if job.version != version:
            self.stats.bump(self.stats.stale, job.kind)
            return None
        return job

    def applied(self, job: Job) -> None:
        self.stats.bump(self.stats.applied, job.kind)

    def drop(self) -> None:
        """Forget the job in flight (a new ball, or the point ended). A running thread finishes into the void."""
        if self.job is not None and self.mode == "thread" and self.job.future is not None and not self.job.future.done():
            self.job.late = True
            return
        self.job = None

    def wait_idle(self) -> None:
        """Block until no job runs (the rally's end, the arm holding: the IK model is the loop's again)."""
        job, self.job = self.job, None
        if job is not None and job.future is not None:
            try:
                job.future.result()
            except Exception:  # noqa: BLE001 -- a dropped job's error doesn't matter any more
                pass

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        if self._switch0 is not None:
            sys.setswitchinterval(self._switch0)
            self._switch0 = None


class PlanDelay:
    """The plan time another machine would take (the Thor), charged to twin "wall" jobs in place of this machine's:
    "lo,hi" ms -> uniform in [lo, hi] (seeded: paired runs draw the same times), "+ms" -> this machine's wall time plus
    ms, "x<k>" -> this machine's wall time times k. A job charged over its budget is dropped as on the robot."""

    def __init__(self, kind: str, a: float, b: float = 0.0, seed: int = 0):
        self.kind, self.a, self.b = kind, float(a), float(b)
        self.rng = np.random.default_rng(seed)

    @classmethod
    def parse(cls, text: str, seed: int = 0) -> "PlanDelay":
        t = text.strip()
        if t.startswith("+"):
            return cls("add", float(t[1:]) / 1e3)
        if t.startswith("x"):
            return cls("scale", float(t[1:]))
        lo, _, hi = t.partition(",")
        return cls("uniform", float(lo) / 1e3, float(hi or lo) / 1e3, seed)

    def charged(self, wall_s: float) -> float:
        if self.kind == "add":
            return wall_s + self.a
        if self.kind == "scale":
            return wall_s * self.a
        return float(self.rng.uniform(self.a, self.b))

    def __repr__(self) -> str:
        return {"add": f"+{self.a * 1e3:g} ms", "scale": f"x{self.a:g}"}.get(
            self.kind, f"uniform {self.a * 1e3:g}-{self.b * 1e3:g} ms")


def install(rally, budget_s: float = PLAN_BUDGET_S, mode: str = "thread", update_budget_s: Optional[float] = None,
            delay=None) -> PlanWorker:
    """Plan beside the loop from now on (rally_play reads rally.plan_worker)."""
    w = PlanWorker(budget_s, mode, update_budget_s, delay)
    rally.plan_worker = w
    rally.plan_wall_guard = False  # the worker's deadline replaces the in-loop latency guard
    return w


def uninstall(rally) -> None:
    w = getattr(rally, "plan_worker", None)
    if w is not None:
        w.close()
    rally.plan_worker = None
