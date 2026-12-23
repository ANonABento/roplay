"""Fast low-cap plans (12-22, pp-learnplan): the same planner, with the IK it throws away skipped. Default off;
``ROPLAY_RALLY_LEARNED_PLAN=1`` turns it on (twin: scripts/rally_eval.py; robot path: scripts/play_rally_robot.py),
``ROPLAY_RALLY_PLAN_POSE=<.npz>`` names the pose net (roplay.rally.plan_pose; unset: RESULTS_POSE if it exists).

Where a plan job's time went (scripts/analysis/plan_phase_bench.py and plan_fast_check.py, Mac, one process, recorded
jobs; docs/research/pp_1222_pp-learnplan.md): the exact contact poses (mink IK via LibrarySolver, up to MAX_EXACT 12 a
plan, ~5-10 ms each) and the plan check (`swing.check_plan`, ~0.2 ms a 5 ms sample). ~93 % of the exact poses were
solved for options whose stroke then did not fit in the time left ("run-up: not enough time at this cap" / "chain: no
time to stage").

So, per screened option in the planner's order: first a **pre-check** -- the option's stroke built (`LowCapStroke._build`,
no check_plan) from the *predicted* exact pose (the pose net, distilled from the planner's own IK; without a net, the
library pose) under limits PRE_VEL / PRE_ACC above the plan's. An option that doesn't fit even then gets no IK. One
that does goes through the planner's own last step unchanged (`LowCapStroke._take`: the IK, the stroke at the plan's
limits, `check_plan`, the reach rule); the first that passes is the plan. So every plan made here is one the planner
would have accepted, checked by the same check_plan -- what can differ is a plan the pre-check wrongly skipped (a lost
plan: measured on recorded jobs by plan_fast_check.py) or, rarely, a later option taken.

Not covered (the planner runs in full): the run-3 stroke shape, run-7 spread terms / deferral, P2 off-centre contact and
re-plan ranking.

On the planner pool (12-22, pp-learnplan2; `_pooled`): every option is pre-checked first, then the survivors' IK goes
out through the pool (ROPLAY_POOL_TAKE=1: one whole option per process, roplay.rally.plan_pool_take) and the first that
passes in rank order is the plan -- the one the loop above takes.
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

ENV = "ROPLAY_RALLY_LEARNED_PLAN"
POSE_ENV = "ROPLAY_RALLY_PLAN_POSE"
RESULTS_POSE = Path(__file__).resolve().parents[2] / "results" / "pp_1222" / "pp-learnplan" / "pose_net.npz"
# the pre-check's limits over the plan's: the predicted pose's error and the push re-chosen at the exact pose (the
# stroke's ramp follows the push speed). Chosen on recorded jobs (scripts/analysis/plan_fast_check.py, cap 2.0, seeds
# 2 / 7 gentle + DM; docs/research/pp_1222_pp-learnplan.md): 1.15 / 1.5 and 1.3 / 2.0 lost 1 of 11-14 plans on DM
# seeds, 1.5 / 3.0 none, at about the same plan time
PRE_VEL = 1.5
PRE_ACC = 3.0
# without a pose net (the library pose: 0.03-0.38 rad off the IK's): lost 0 of 12 plans at 2.0 / 5.0, 5 at 1.1 / 1.3
LIB_PRE_VEL = 2.0
LIB_PRE_ACC = 5.0
# 12-22 (pp-learnplan2): ROPLAY_POOL_TAKE=1 -- with a planner pool, a process takes a whole option (IK, stroke,
# check_plan, reach) and the robot process takes the first that passed in rank order (roplay.rally.plan_pool_take).
# Default off: on recorded robot-path jobs (Spark, 3 cores, ROPLAY_CHECK_FAST on) the same plans bit for bit but no
# faster at p90 (pool 3: 19.5 -> 21.0 ms; p99 38 -> 31 ms): most slow jobs take their first surviving option
POOL_TAKE = os.environ.get("ROPLAY_POOL_TAKE", "0").strip().lower() not in ("", "0", "off", "false", "no")


def enabled() -> bool:
    return os.environ.get(ENV, "0").strip().lower() not in ("", "0", "off", "false", "no")


class FastPath:
    """LowCapStroke._plan with the pre-check; `lc.fast = FastPath(...)` (see install)."""

    def __init__(self, pose=None, pre_vel: Optional[float] = None, pre_acc: Optional[float] = None):
        self.pose = pose  # roplay.rally.plan_pose.PoseNet or None (the library pose)
        self.pre_vel = float(pre_vel if pre_vel is not None else (PRE_VEL if pose is not None else LIB_PRE_VEL))
        self.pre_acc = float(pre_acc if pre_acc is not None else (PRE_ACC if pose is not None else LIB_PRE_ACC))
        self.inside = False  # the planner running in full: LowCapStroke._plan doesn't come back here
        self.stats: Dict[str, int] = {}

    def _bump(self, k: str, n: int = 1) -> None:
        self.stats[k] = self.stats.get(k, 0) + n

    @staticmethod
    def usable(lc) -> bool:
        return lc.shape is None and not lc.unc_weight and lc.defer_sigma is None and not lc.off_centre \
            and not lc.replan_near and not lc.defer_frames

    def full(self, lc, *args):
        """The planner in full."""
        self.inside = True
        try:
            return lc._plan(*args)
        finally:
            self.inside = False

    def plan(self, lc, ekf, now, lim, lead, bounced, state, t_go, pre=None) -> Tuple[Optional[object], str]:
        if not self.usable(lc):
            self._bump("full: option not covered")
            return self.full(lc, ekf, now, lim, lead, bounced, state, t_go, pre)
        self._bump("jobs")
        cands, why = lc._candidates(ekf, now, lead, bounced)
        if cands is None:
            lc._note(why)
            return None, why
        opts = lc._options(cands, lim)
        if not opts:
            lc._note("no face / push lands it")
            return None, "no face / push at this cap lands it"
        loose = replace(lim, vel=lim.vel * self.pre_vel, acc=lim.acc * self.pre_acc, jerk=lim.jerk * self.pre_acc)
        posture = dict(zip(lc.rally.names, np.asarray(state[0], float).tolist()))
        pool = getattr(lc, "pool", None)
        if pool is not None and pool.usable(lc):
            return self._pooled(lc, opts, cands, ekf, now, lim, state, t_go, pre, loose, posture)
        why, tried = "run-up: not enough time at this cap", 0
        for ch in opts[:getattr(lc, "max_exact", 12)]:
            if not self.fits(lc, ch, t_go, state, loose, pre, posture):
                self._bump("pruned")
                continue
            tried += 1
            plan, why = lc._take([ch], cands, ekf, now, lim, state, t_go, pre)
            if plan is not None:
                self._bump("planned")
                self._bump("exact solves", tried)
                return plan, why
        self._bump("exact solves", tried)
        if not tried:
            lc._note("fast: no option fits in time (pre-check)")
        self._bump("refused")
        return None, why

    def _pooled(self, lc, opts, cands, ekf, now, lim, state, t_go, pre, loose, posture) -> Tuple[Optional[object], str]:
        """12-22 (pp-learnplan2): with the planner pool (roplay.rally.plan_pool), every option pre-checked first (here:
        ~0.1-0.3 ms each), then the survivors' exact solves through the pool in rank order (its "push" mode: one per
        process, the next rank as soon as one is free) and the planner's own _take -- the first that passes, as the
        one-at-a-time loop above takes it (the same options in the same order; only the pool's own Jacobian-cache
        history can differ, as for the full planner on the pool)."""
        top = [ch for ch in opts[:getattr(lc, "max_exact", 12)] if self.fits(lc, ch, t_go, state, loose, pre, posture)]
        self._bump("pruned", min(len(opts), getattr(lc, "max_exact", 12)) - len(top))
        if not top:
            lc._note("fast: no option fits in time (pre-check)")
            self._bump("refused")
            return None, "run-up: not enough time at this cap"
        self._bump("pooled jobs")
        if POOL_TAKE:  # 12-22: one whole option (IK, stroke, check) per process (roplay.rally.plan_pool_take)
            from roplay.rally.plan_pool_take import pooled_take

            plan, why = pooled_take(lc, getattr(lc, "pool"), top, cands, ekf, now, lim, state, t_go, pre)
        else:
            plan, why = lc._take(top, cands, ekf, now, lim, state, t_go, pre)
        self._bump("planned" if plan is not None else "refused")
        return plan, why

    def fits(self, lc, ch, t_go: float, state, loose, pre, posture: Dict[str, float]) -> bool:
        """The option's stroke, from the predicted exact pose (or the library pose), fits under the loosened limits."""
        if self.pose is not None:
            ch = replace(ch, q_hit=self.pose.pose(lc, ch, posture))
        for c in ((True, False) if getattr(lc, "chain", False) else (False,)):
            plan, _ = lc._build(ch, t_go, state, loose, pre, **({"chain": True} if c else {}))
            if plan is not None:
                return True
        return False


def install(lc, pose=None, **kw) -> FastPath:
    """lc (LowCapStroke) plans through FastPath from now on."""
    fp = FastPath(pose, **kw)
    lc.fast = fp
    return fp


def install_from_env(lc) -> FastPath:
    """install() with the pose net named by $ROPLAY_RALLY_PLAN_POSE, else RESULTS_POSE if it exists, else none."""
    path = os.environ.get(POSE_ENV, "").strip() or (str(RESULTS_POSE) if RESULTS_POSE.exists() else "")
    pose = None
    if path and path.lower() != "none":
        from roplay.rally.plan_pose import PoseNet

        pose = PoseNet.load(path)
    return install(lc, pose)


def uninstall(lc) -> None:
    lc.fast = None
