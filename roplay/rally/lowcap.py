"""A stroke designed for a low joint-speed cap (~1.0 rad/s): docs/research/ping_pong_rally.md section 6,
stage R3. Twin only: the robot's profile stays at 0.3 rad/s; faster caps are twin parameters.

Why the 2.5 rad/s strokes (roplay.rally.swing) return nothing at 1.0 rad/s on realistic physics: a slow
ball after a real bounce needs ~1.2-1.5 m/s of push, and the planner's strokes are short min-jerk sweeps
(their peak speed is an instant, 1.9x the mean) screened by one joint's lever (0.6 m/s per rad/s), in a
contact window 40-80 cm in front of the shoulder. At 1.0 rad/s the arm has the speed only if *every*
joint runs near the cap through contact and the move starts early. So this stroke:

1. **Starts early from a coarse prediction.** Planned on the first settled frames (rally_play's usual
   first plan), the arm moves at once; while the stroke hasn't committed (> REPLAN_UNTIL_S before
   contact) a firmer prediction that moved the contact by > REPLAN_M / REPLAN_DT re-plans it *from
   the arm's current state* (position, speed, acceleration continuous: no stop, no jump).
2. **Contact nearer the body:** the contact window is FWD 15-62 cm in front of the shoulder (the ball
   then is at / behind the end line, near its apex after a real bounce -- slow, but late: more time).
3. **A coordinated push through contact:** at the contact pose the joints run at a constant velocity
   (CRUISE_S either side of contact) along either the zonotope vertex (every joint at the cap, sign of
   n . J_i: the fastest the blade goes along the face normal, sliding a little across it -- the cap
   study's number) or the least-norm normal push (pinv(J) n: no slide); the spin-aware rubber model
   (ball_physics.impact with the blade's full surface velocity) picks the face, direction and speed
   that land the ball. One quintic from the arm's state to that contact state (a backswing appears
   by itself when the arm needs the room), the cruise, a quintic stop.
4. **Late re-aim only across the face** (rally_play._correct, unchanged): after the commit point the
   stroke itself isn't changed.

Safety: every plan goes through `swing.check_plan` (the gate with FAST_MARGIN on every 5 ms, joint
limits, a stop from contact at the acceleration limit); commands go through rally_play.Drive (clamped
under the robot's cap -- the twin's override cap in a study) and Robot.servo(); the stop checks run
every tick (stop word / person -> smooth stop; the live clearance watch); balls faster than the
profile's `max_safe_ball_speed_ms` get no stroke (the arm holds). Plans use PLAN_USE of the joint
limit so commands stay under the cap with the feedforward's lead.

    from roplay.rally.lowcap import LowCapStroke
    lc = LowCapStroke(rally)        # rally.swing_lib set; rally.predictor "spin" recommended
    lc.install()                    # rally.planner / rally.refine -> play_rally uses this stroke
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from roplay.rally import ball_physics as bp
from roplay.rally import ballistics as bl
from roplay.rally.swing import CLEAR_OVER, CLEAR_PAST, RHOS, Limits, Segment, SwingPlan, check_plan

FWD = (0.15, 0.62)  # m in front of the shoulder (x): the contact window (the 2.5 rad/s strokes: 0.40-0.80)
CRUISE_S = 0.03  # s of constant joint velocity either side of contact: a ball a little early / late
# meets the same push
SCALES = np.linspace(0.25, 1.0, 13)  # share of the joint limit the push runs at
LAND_X = 0.75  # aim the return here (person's half)
LAND_MARGIN = 0.10  # m inside the lines (the model's error)
NET_MARGIN = 0.03
MIN_LEAD_S = 0.12  # s between the stroke's start and contact, at least
REPLAN_UNTIL_S = 0.15  # s before contact: after this only the across-the-face re-aim (rally_play._correct)
REPLAN_M = 0.025  # a firmer prediction that moves the contact this far re-plans
HOLD_S = 0.12  # s: the arm reaches the backswing pose this long before its ramp (re-plans from rest after)
RAMP_S = 0.08  # s: the ramp from the backswing pose up to the push speed (at least)
STEP_I = 8  # candidate contacts every 8 predictor steps (16 ms)
MAX_CANDIDATES = 14
MAX_EXACT = 12  # screened options solved exactly and timed per plan (best scored first)
BLADE_OFF = bl.BALL_R + 0.006  # the ball's centre meets the face this far out from the blade's mid-plane
OFF_DIRS = 6  # P2 off-centre contact: directions tried around the blade centre (in the face plane)
OFF_COST = 0.10  # P2: score added per off_centre of offset (prefer the centre: the same landing, less error)
STOP_S_MIN = 0.10  # s: the quintic stop after the cruise, at least
# 12-14 (step returns), coaching options for the screen's score (twin flags; defaults = today's planner):
APEX_VZ = -0.25  # m/s: "hit at the top of the bounce or just after" -- the ball's vertical speed aimed for at contact
# (0 = the apex; 0.25 m/s down = ~25 ms after it at g). Score: apex_weight x |vz - APEX_VZ| (per m/s)
PUSH_WEIGHT = 0.2  # the score's weight on the busiest joint's push speed (share of the limit): slower pushes first
JACOBIAN = "fd"  # 12-14: the blade Jacobian of the screen and the exact pose: "fd" (block.task_jacobian's central
# differences, 15 FK) or "analytic" (PaddleKin.jacobian, MuJoCo's site Jacobian: within 2e-9 of fd, ~5x faster).
# The planner's screen computes ~250 a plan (docs/ping_pong_session_1214.md: plan time)
JAC_CACHE_MAX = 20000  # Jacobians kept per planner (~3.5 MB); cleared past this
# pp7 (12-16): the screen's vectorized path (_screen_fast / _best: the same choices, bit for bit, ~3x faster);
# ROPLAY_PLAN_FAST=0 runs the per-row reference (_screen / _evaluate) instead -- the A/B and equality checks
FAST_SCREEN = __import__("os").environ.get("ROPLAY_PLAN_FAST", "1") != "0"


# --- trajectory pieces (the SwingPlan contract: t0, t1, nodes, at(t, names)) -------------------------
def quintic_coef(x0, v0, a0, x1, v1, a1, T):
    """Per-joint quintic coefficients (6, n) for x(s), s in [0, T]."""
    T2, T3, T4, T5 = T * T, T ** 3, T ** 4, T ** 5
    c0, c1, c2 = x0, v0, a0 / 2.0
    h = x1 - x0 - v0 * T - a0 * T2 / 2
    dv = v1 - v0 - a0 * T
    da = a1 - a0
    c3 = (10 * h - 4 * dv * T + da * T2 / 2) / T3
    c4 = (-15 * h + 7 * dv * T - da * T2) / T4
    c5 = (6 * h - 3 * dv * T + da * T2 / 2) / T5
    return np.stack([c0, c1, c2, c3, c4, c5])


@dataclass
class Quintic:
    t0: float
    t1: float
    names: List[str]
    C: np.ndarray  # (6, n)
    nodes: List[Dict[str, float]] = field(default_factory=list)

    def __post_init__(self):
        self.nodes = [self._q(0.0), self._q(self.t1 - self.t0)]

    def _x(self, s: float) -> np.ndarray:
        s = min(max(s, 0.0), self.t1 - self.t0)
        return self.C[0] + s * (self.C[1] + s * (self.C[2] + s * (self.C[3] + s * (self.C[4] + s * self.C[5]))))

    def _q(self, s):
        return dict(zip(self.names, self._x(s).tolist()))

    def at(self, t: float, names=None) -> Dict[str, float]:
        return self._q(t - self.t0)

    def peaks(self, k: int = 40) -> Tuple[float, float]:
        """(max |velocity|, max |acceleration|) over all joints."""
        s = np.linspace(0.0, self.t1 - self.t0, k)
        C = self.C
        v = C[1] + s[:, None] * (2 * C[2] + s[:, None] * (3 * C[3] + s[:, None] * (4 * C[4] + 5 * s[:, None] * C[5])))
        a = 2 * C[2] + s[:, None] * (6 * C[3] + s[:, None] * (12 * C[4] + 20 * s[:, None] * C[5]))
        return float(np.abs(v).max()), float(np.abs(a).max())


@dataclass
class Linear:
    t0: float
    t1: float
    names: List[str]
    x0: np.ndarray
    vel: np.ndarray
    nodes: List[Dict[str, float]] = field(default_factory=list)

    def __post_init__(self):
        self.nodes = [self.at(self.t0), self.at(self.t1)]

    def at(self, t: float, names=None) -> Dict[str, float]:
        s = min(max(t - self.t0, 0.0), self.t1 - self.t0)
        return dict(zip(self.names, (self.x0 + self.vel * s).tolist()))


@dataclass
class Hold:
    """The arm's path before the stroke takes over (a re-plan starts on the old path)."""
    t0: float
    t1: float
    fn: object
    nodes: List[Dict[str, float]] = field(default_factory=list)

    def __post_init__(self):
        self.nodes = [self.fn(self.t0), self.fn(self.t1)]

    def at(self, t: float, names=None) -> Dict[str, float]:
        return self.fn(min(max(t, self.t0), self.t1))


@dataclass
class Staggered:
    """Run 5's kinetic chain: one quintic per joint, each with its own start (a ramp: proximal joints start
    earlier) or its own length (a stop: proximal joints carry on longer -- the follow-through). Before its
    start a joint holds x0; after its end it holds its end value."""
    t0: float
    t1: float
    names: List[str]
    x0: np.ndarray  # held before each joint's start
    starts: np.ndarray  # per joint, absolute time
    ends: np.ndarray  # per joint, absolute time
    C: np.ndarray  # (6, n): per-joint quintic in s = t - starts[j]
    nodes: List[Dict[str, float]] = field(default_factory=list)

    def __post_init__(self):
        self.nodes = [self.at(self.t0), self.at(self.t1)]

    def _x(self, t: float) -> np.ndarray:
        s = np.clip(t - self.starts, 0.0, self.ends - self.starts)
        C = self.C
        x = C[0] + s * (C[1] + s * (C[2] + s * (C[3] + s * (C[4] + s * C[5]))))
        return np.where(t < self.starts, self.x0, x)

    def at(self, t: float, names=None) -> Dict[str, float]:
        return dict(zip(self.names, self._x(t).tolist()))

    def peaks(self, k: int = 60) -> Tuple[float, float]:
        C, pv, pa = self.C, 0.0, 0.0
        for j in range(C.shape[1]):
            s = np.linspace(0.0, float(self.ends[j] - self.starts[j]), k)
            v = C[1, j] + s * (2 * C[2, j] + s * (3 * C[3, j] + s * (4 * C[4, j] + 5 * s * C[5, j])))
            a = 2 * C[2, j] + s * (6 * C[3, j] + s * (12 * C[4, j] + 20 * s * C[5, j]))
            pv, pa = max(pv, float(np.abs(v).max())), max(pa, float(np.abs(a).max()))
        return pv, pa


# run 5: the kinetic chain's timing per arm segment (s). Ramp: proximal joints start this much earlier
# (the shoulder leads, the wrist arrives last); stop: proximal joints carry on this much longer (the
# follow-through). People: racket at 25% of impact speed ~95-115 ms before contact, final approach ~80 ms,
# follow-through ~0.2 s (docs/reports/PINGPONG_REPORT_NATURAL.md); the offsets keep our ramps inside that.
CHAIN_LEAD = (0.07, 0.07, 0.07, 0.035, 0.0, 0.0, 0.0)  # joints 1-7: shoulder (1-3), elbow (4), wrist (5-7)
CHAIN_FOLLOW = (0.12, 0.12, 0.12, 0.06, 0.0, 0.0, 0.0)


def plan_reach(plan, rally, dt: float = 0.01) -> float:
    """Run 6: the farthest any paddle corner (blade + mount adapter) gets from the arm's shoulder over a plan (m)."""
    from roplay.rally.geometry import paddle_corners

    sh = np.asarray(rally.gate.shoulder_table, float)
    far = 0.0
    for t in np.arange(plan.t_start, plan.t_end + 1e-9, dt):
        pos, R = rally.kin.fk(plan.at(float(t), rally.names))
        c = paddle_corners(rally.table.to_table(pos), rally.table.rot_to_table(R), rally.cfg)
        far = max(far, float(np.linalg.norm(c - sh, axis=1).max()))
    return far


def state_of(fn, t: float, names, h: float = 0.004):
    """(q, qd, qdd) arrays of a path q = fn(t) by central differences."""
    a, b, c = (np.array([fn(x)[j] for j in names]) for x in (t - h, t, t + h))
    return b, (c - a) / (2 * h), (c - 2 * b + a) / (h * h)


# --- the planner ----------------------------------------------------------------------------------
@dataclass
class Choice:
    t_c: float
    p_ball: np.ndarray
    v_ball: np.ndarray
    w_ball: np.ndarray
    face: int
    q_hit: Dict[str, float]
    dq: np.ndarray  # joint velocity at contact (rad/s)
    u: np.ndarray  # blade velocity at contact (m/s, table frame)
    land: np.ndarray
    score: float
    off: Optional[np.ndarray] = None  # P2: the contact's offset from the blade centre in the face plane (m; None = centre)
    ci: Optional[int] = None  # 12-14: its candidate's index in the plan's candidate list (the planner pool's processes
    # get copies of the candidates, so the index, not the array's identity, names it)


class LowCapStroke:
    """rally_play planner (`rally.planner`) + re-planner (`rally.refine`) for a low cap. Needs
    `rally.swing_lib` (reach + poses over the window)."""

    def __init__(self, rally, prm: Optional[bp.BallParams] = None, fwd: Tuple[float, float] = FWD,
                 plan_use: float = 0.8, replan: bool = True, directions: Tuple[str, ...] = ("vertex", "normal")):
        """plan_use: share of the Limits' vel a plan may use (the caller passes Limits under the cap)."""
        self.rally = rally
        self.prm = prm
        self.fwd = fwd
        self.plan_use = plan_use
        self.replan = replan
        self.directions = directions
        self.stats: Dict[str, int] = {}
        self.decisions: List[dict] = []  # one per accepted plan (diagnostics)
        self._J: Dict[tuple, np.ndarray] = {}
        self.shape = None  # roplay.rally.stroke_shape.StrokeShape: human-shaped backswing / follow-through (run 3)
        # run 7 (12-08, twin options; defaults = today's planner exactly):
        self.replan_m = REPLAN_M  # a firmer prediction that moves the contact this far re-plans
        self.replan_until = REPLAN_UNTIL_S  # no full re-plan closer to contact than this
        self.unc_weight = 0.0  # > 0: contact choice penalised by the predicted spread across the face (per 5 cm)
        self.defer_sigma = None  # m: a first plan whose contact spread across the face is over this waits ...
        self.defer_lead = 0.45  # ... while the contact is still more than this far off (s)
        self.defer_frames = None  # run 7: ... or while the track has fewer frames than this (same lead rule)
        self._cand_cov = None
        # P2 (12-13, twin option; 0 = today's planner): meet the ball up to this far (m) off the blade centre, in
        # the face plane (the blade is 15.5 cm across: run 7's next step). "fallback": only where the centre
        # isn't in the library's reach; "always": every contact also tries the offsets (best score wins)
        self.off_centre = 0.0
        self.off_mode = "fallback"
        # P2 (12-13, twin option; 0 = today's): a re-plan (the arm already moving) ranks its options by score +
        # this x the contact pose's largest joint change from the current plan's (per 0.3 rad): the near ones
        # are the ones a moving arm can still make (most re-plans are refused for run-up)
        self.replan_near = 0.0

    def install(self) -> "LowCapStroke":
        self.rally.planner = self
        self.rally.refine = self.refine if self.replan else None
        return self

    # -- helpers --
    def _note(self, why: str) -> None:
        self.stats[why] = self.stats.get(why, 0) + 1

    def _prm(self) -> bp.BallParams:
        return self.prm or getattr(self.rally, "ball_prm", None) or bp.BallParams()

    def _task_jac(self, q: Dict[str, float]):
        """(Jp, Jn, [p, n]) in the table frame: block.task_jacobian's contract, by self.jacobian (JACOBIAN)."""
        if getattr(self, "jacobian", JACOBIAN) == "analytic" and getattr(self.rally.kin, "fast_ok", False):
            r = self.rally
            pos, R, Jp, Jn = r.kin.jacobian(q)
            return r.table.R @ Jp, r.table.R @ Jn, np.stack([r.table.to_table(pos), r.table.R @ R[:, 2]])
        from roplay.rally.block import task_jacobian

        return task_jacobian(self.rally.kin, self.rally.table, q)[:3]

    def _jac(self, q) -> np.ndarray:
        """The blade centre's Jacobian (table frame) at q (a pose dict, or pp7: an array in rally.names order)."""
        names = self.rally.names
        arr = isinstance(q, np.ndarray)
        key = tuple(np.round(q if arr else [q[j] for j in names], 3))
        if key not in self._J:
            if len(self._J) > JAC_CACHE_MAX:  # (a session plans thousands of times: bounded memory)
                self._J.clear()
            qd = dict(zip(names, q.tolist())) if arr else q
            r = self.rally
            if getattr(self, "fast_screen", FAST_SCREEN) and getattr(self, "jacobian", JACOBIAN) == "analytic" \
                    and getattr(r.kin, "fast_ok", False) and hasattr(r.kin, "jacobian_pos"):
                self._J[key] = r.table.R @ r.kin.jacobian_pos(qd)  # pp7: the same Jp, without the parts unused here
            else:
                self._J[key] = self._task_jac(qd)[0]
        return self._J[key]

    def _jac_at(self, q: Dict[str, float], o: np.ndarray) -> np.ndarray:
        """P2: the Jacobian of a blade point o (face plane, table frame) off the centre: the centre's plus the
        blade's turn across the face (w_perp = n x dn) crossed with o -- along the normal, the push's own axis."""
        key = ("full",) + tuple(np.round([q[j] for j in self.rally.names], 3))
        if key not in self._J:
            Jp, Jn, pn = self._task_jac(q)
            self._J[key] = (Jp, Jn, pn[1])
        Jp, Jn, n = self._J[key]
        W = np.cross(n[:, None], Jn, axis=0)  # w_perp per joint (3, k)
        return Jp + np.cross(W, np.asarray(o, float)[:, None], axis=0)

    def _dirs(self, J: np.ndarray, n: np.ndarray) -> List[Tuple[str, np.ndarray]]:
        """Joint-velocity directions (max |component| = 1) that push the blade along n."""
        out = []
        if "vertex" in self.directions:
            d = np.sign(n @ J)
            d[d == 0] = 1.0
            out.append(("vertex", d))
        if "normal" in self.directions:
            d = np.linalg.pinv(J) @ n
            m = np.abs(d).max()
            if m > 1e-9:
                out.append(("normal", d / m))
        return out

    def _candidates(self, ekf, now: float, lead: float, bounced: bool):
        r = self.rally
        ts, ps, vs, bounces = ekf.path(1.4)
        spins = getattr(ekf, "path_spin", None)
        if spins is None or len(spins) != len(ps):
            spins = np.zeros_like(ps)
        if bounced:
            b = -1
        elif not bounces or ps[bounces[0]][0] > 0:
            return None, "no bounce on our half predicted"
        else:
            b = bounces[0]
        end = bounces[1] if (not bounced and len(bounces) > 1) else (bounces[0] if bounced and bounces else len(ts))
        sx = float(r.gate.shoulder_table[0])
        lo, hi = sx + self.fwd[0], sx + self.fwd[1]
        out = []
        seen = {"window": 0, "low": 0, "soon": 0}  # 12-14 diagnostics: why path points weren't candidates
        for i in range(b + 1, end, STEP_I):
            p, v = ps[i], vs[i]
            t_c = ekf.t + float(ts[i])
            if v[0] >= 0 or not (lo <= p[0] <= hi):
                seen["window"] += 1
                continue
            over = p[0] >= -bl.TABLE_X - 0.08
            if p[2] < (CLEAR_OVER if over else CLEAR_PAST):
                seen["low"] += 1
                continue
            if t_c - now < lead + MIN_LEAD_S:
                seen["soon"] += 1
                continue
            out.append((t_c, p.copy(), v.copy(), np.asarray(spins[i], float).copy()))
        if not out:
            # (stats only) the in-window points' fate: all too soon / all too low / none in the window
            self._note("no candidate: " + ("in window but too soon" if seen["soon"] and not seen["low"] else
                                           "in window but too low" if seen["low"] and not seen["soon"] else
                                           "in window, too low or too soon" if seen["low"] else "path not in the window"))
            return None, "no contact point in reach (ball path outside the window)"
        mc = getattr(self, "max_candidates", MAX_CANDIDATES)
        if len(out) > mc:
            out = [out[k] for k in np.linspace(0, len(out) - 1, mc).round().astype(int)]
        self._cand_cov = None
        if (self.unc_weight > 0 or self.defer_sigma is not None) and hasattr(ekf, "spread_at"):
            C = ekf.spread_at([c[0] for c in out])  # run 7: the prediction's spread at each candidate
            if C is not None:
                self._cand_cov = (id(out), C)
        return out, ""

    def _across(self, cands, ci: int, n: np.ndarray) -> Optional[float]:
        """Run 7: the predicted ball's spread (1 sigma, m) in the face plane at candidate ci for face normal n."""
        cc = self._cand_cov
        if cc is None or cc[0] != id(cands):
            return None
        C = cc[1][ci]
        return float(np.sqrt(max(0.0, np.trace(C) - float(n @ C @ n))))

    def _offsets(self, n: np.ndarray) -> List[Optional[np.ndarray]]:
        """The blade points tried for the contact: the centre, then (P2 off_centre > 0) OFF_DIRS points this far
        from it in the face plane."""
        out: List[Optional[np.ndarray]] = [None]
        if self.off_centre > 0:
            a = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            e1 = np.cross(n, a)
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(n, e1)
            for k in range(OFF_DIRS):
                th = 2 * math.pi * k / OFF_DIRS
                out.append(self.off_centre * (math.cos(th) * e1 + math.sin(th) * e2))
        return out

    def _options(self, cands, lim: Limits) -> List[Choice]:
        """Screen: per (contact, face) the best (direction, speed) whose return lands, at the library's pose
        there (its Jacobian is close enough to rank); best first."""
        pool = getattr(self, "pool", None)
        if pool is not None and pool.usable(self):  # 12-14: the same screen split over processes (plan_pool)
            return pool.options(self, cands, lim.vel * self.plan_use)
        return self._screen(cands, range(len(cands)), lim.vel * self.plan_use)

    def _fast_ok(self) -> bool:
        """pp7: the vectorized screen (_screen_fast) covers today's options: the blade centre only, no spread term."""
        return getattr(self, "fast_screen", FAST_SCREEN) and not self.off_centre and not self.unc_weight

    def _screen(self, cands, cis, vmax: float) -> List[Choice]:
        """_options for the candidates `cis` (all of them, or one process's share)."""
        if self._fast_ok():
            return self._screen_fast(cands, cis, vmax)
        lib = self.rally.swing_lib
        items = []
        for ci in cis:
            t_c, p, v, w = cands[ci]
            for f, n in enumerate(lib.normals):
                if float(np.dot(v, n)) >= 0:  # the face must meet the ball
                    continue
                for o in self._offsets(n):
                    q = lib.lookup(p - n * BLADE_OFF - (0.0 if o is None else o), n)
                    if q is not None:
                        items.append((ci, f, q) if o is None else (ci, f, q, o))
                        if self.off_mode == "fallback":
                            break
        best: Dict[tuple, Choice] = {}
        for ch in self._evaluate(items, cands, vmax):
            key = (ch.ci, ch.face)
            if key not in best or ch.score < best[key].score:
                best[key] = ch
        return sorted(best.values(), key=lambda c: c.score)

    def _screen_fast(self, cands, cis, vmax: float) -> List[Choice]:
        """pp7: _screen for the blade centre, the same answer (tests/test_rally_plan_fast.py: every choice equal): the
        library poses in one pass (SwingLibrary.lookup_many) and the rows scored in arrays (_best)."""
        lib = self.rally.swing_lib
        pairs = []
        for ci in cis:
            v = cands[ci][2]
            for f, n in enumerate(lib.normals):
                if float(np.dot(v, n)) >= 0:  # the face must meet the ball
                    continue
                pairs.append((ci, f))
        if not pairs:
            return []
        pc = np.array([c for c, _ in pairs])
        pf = np.array([f for _, f in pairs])
        P = np.array([cands[c][1] for c in pc]) - lib.normals[pf] * BLADE_OFF - 0.0  # (lookup's point, as _screen)
        Q, found = lib.lookup_many(P, pf)
        return self._best([(int(pc[i]), int(pf[i]), Q[i]) for i in np.flatnonzero(found)], cands, vmax)

    def _best(self, items, cands, vmax: float) -> List[Choice]:
        """pp7: _evaluate followed by _screen's pick -- per (candidate, face) the best-scored landing row (ties: the
        first row), best first -- with the rows in arrays and a Choice made only for each pick. The same numbers in
        the same order as _evaluate's per-row loop: the products and the score's sum term by term; the Jacobians from
        the same cache; `pinv` batched (LAPACK per matrix, as one at a time). Items (centre only): (ci, face, q) with q
        a pose dict or an array in rally.names order."""
        r, lib, prm = self.rally, self.rally.swing_lib, self._prm()
        if not items:
            return []
        ref = getattr(self, "push_ref", None)
        if ref:
            sc = getattr(self, "scales", SCALES)
            speeds = np.unique(np.round(np.concatenate([sc * min(vmax, ref), sc * vmax]), 6))
            norm = float(ref)
        else:
            speeds, norm = getattr(self, "scales", SCALES) * vmax, vmax
        J = np.array([self._jac(it[2]) for it in items])  # (k, 3, joints)
        F = np.array([it[1] for it in items])
        Nf = lib.normals[F]
        dirs = []  # per direction kind, in _dirs' order: (k, joints) directions and which items have one
        if "vertex" in self.directions:
            d = np.sign(np.matmul(Nf[:, None, :], J)[:, 0, :])
            d[d == 0] = 1.0
            dirs.append((d, np.ones(len(items), bool)))
        if "normal" in self.directions:
            d = np.matmul(np.linalg.pinv(J), Nf[:, :, None])[:, :, 0]
            m = np.abs(d).max(axis=1)
            has = m > 1e-9
            dirs.append((d / np.where(has, m, 1.0)[:, None], has))
        if not dirs:
            return []
        # heads in _evaluate's order (item-major, direction-minor), those whose push moves the blade along n
        D = np.stack([x[0] for x in dirs], 1)  # (k, kinds, joints)
        H = np.stack([x[1] for x in dirs], 1)
        G = np.matmul(J[:, None, :, :], D[:, :, :, None])[:, :, :, 0]  # (k, kinds, 3): blade velocity per rad/s
        H &= np.matmul(G[:, :, None, :], np.broadcast_to(Nf[:, None, :, None], G.shape[:2] + (3, 1)))[:, :, 0, 0] > 0.05
        hi, hk = np.nonzero(H)  # (row-major: item, then kind)
        if not hi.size:
            return []
        m = len(speeds)
        DQ = (D[hi, hk][:, None, :] * speeds[None, :, None]).reshape(hi.size * m, -1)
        U = (G[hi, hk][:, None, :] * speeds[None, :, None]).reshape(hi.size * m, 3)
        hc = np.array([items[i][0] for i in hi])
        V = np.repeat(np.array([cands[c][2] for c in hc]), m, axis=0)
        N = np.repeat(Nf[hi], m, axis=0)
        rows = np.flatnonzero(np.sum((V - U) * N, 1) < 0)  # approaching: the rest can't land (_evaluate's `approach`)
        if not rows.size:
            return []
        P = np.repeat(np.array([cands[c][1] for c in hc]), m, axis=0)[rows]
        W = np.repeat(np.array([cands[c][3] for c in hc]), m, axis=0)[rows]
        V2, W2 = bp.impact(V[rows], W, N[rows], prm.paddle_e0, prm.paddle_e_slope, prm, surface_v=U[rows],
                           et0=prm.paddle_et0, et_slope=prm.paddle_et_slope)
        ok, land = bp.landing(P, V2, W2, prm, dt=0.01, net_margin=getattr(self, "net_margin", NET_MARGIN))
        ok &= (land[:, 0] >= 0.15) & (land[:, 0] <= bl.TABLE_X - LAND_MARGIN) & (np.abs(land[:, 1]) <= bl.TABLE_Y - LAND_MARGIN)
        sel = np.flatnonzero(ok)
        if not sel.size:
            return []
        k_rows = rows[sel]  # the landing rows' indices among all rows (ascending: _evaluate's order)
        land = land[sel]
        item = hi[k_rows // m]
        turns = {}
        tv = np.empty(sel.size)
        for f in np.unique(F[item]):
            n0 = float(lib.normals[f][0])
            turns[f] = math.acos(min(1.0, max(-1.0, n0)))
        for j, f in enumerate(F[item]):
            tv[j] = turns[f]
        pw = getattr(self, "push_weight", PUSH_WEIGHT)
        apex_w = getattr(self, "apex_weight", 0.0)
        score = np.abs(land[:, 0] - getattr(self, "land_x", LAND_X)) + 0.5 * np.abs(land[:, 1]) + 0.3 * tv \
            + pw * np.abs(DQ[k_rows]).max(axis=1) / max(norm, 1e-9)
        if apex_w:
            vz = np.array([cands[items[i][0]][2][2] for i in item], float)
            score = score + apex_w * np.abs(vz - APEX_VZ)
        order = np.argsort(score, kind="stable")  # _evaluate's sort (stable: ties keep row order)
        key = np.array([items[i][0] for i in item]) * len(lib.normals) + F[item]
        _, first = np.unique(key[order], return_index=True)
        names = r.names
        out = []
        for j in order[np.sort(first)]:  # each key's first row in score order, kept in that order (_screen's pick)
            ci, f, q = items[item[j]]
            t_c, p, v, w = cands[ci]
            qd = q if isinstance(q, dict) else dict(zip(names, q.tolist()))
            k = k_rows[j]
            out.append(Choice(t_c, p, v, w, int(f), qd, DQ[k].copy(), U[k].copy(), land[j], score[j], None, ci=int(ci)))
        return out

    def _evaluate(self, items, cands, vmax: float) -> List[Choice]:
        """Every (item, direction, speed) whose return lands (spin-aware rubber, the blade's full velocity)."""
        r, lib, prm = self.rally, self.rally.swing_lib, self._prm()
        ref = getattr(self, "push_ref", None)  # P1 (12-12), opt-in: a cap-independent push grid (None: today's)
        if ref:  # the grid at min(cap, ref) always included, the cap's own grid added: a higher cap only adds pushes
            sc = getattr(self, "scales", SCALES)
            speeds = np.unique(np.round(np.concatenate([sc * min(vmax, ref), sc * vmax]), 6))
            norm = float(ref)
        else:
            speeds, norm = getattr(self, "scales", SCALES) * vmax, vmax
        heads = []  # per (item, direction): (cand index, face, q, d, g, n, o); a row per speed below
        for it in items:
            ci, f, q = it[:3]
            o = it[3] if len(it) > 3 else None
            n = lib.normals[f]
            J = self._jac(q)
            Jc = J if o is None else self._jac_at(q, o)  # the contact point's velocity (off the centre: + w x o)
            for _, d in self._dirs(Jc, n):
                g = Jc @ d  # blade velocity per rad/s of the busiest joint
                if float(g @ n) <= 0.05:
                    continue
                heads.append((ci, f, q, d, g, n, o))
        if not heads:
            return []
        # 12-14: the rows (head-major, speed-minor: the order the per-row loop had, so ties sort as before) as arrays;
        # every element is the same product (d * s, g * s) as before, so the results are bit-identical
        m = len(speeds)
        DQ = (np.array([h[3] for h in heads])[:, None, :] * speeds[None, :, None]).reshape(len(heads) * m, -1)
        U = (np.array([h[4] for h in heads])[:, None, :] * speeds[None, :, None]).reshape(len(heads) * m, 3)
        hc = np.array([h[0] for h in heads])
        P = np.repeat(np.array([cands[c][1] for c in hc]), m, axis=0)
        V = np.repeat(np.array([cands[c][2] for c in hc]), m, axis=0)
        W = np.repeat(np.array([cands[c][3] for c in hc]), m, axis=0)
        N = np.repeat(np.array([h[5] for h in heads]), m, axis=0)
        approach = np.sum((V - U) * N, 1) < 0
        V2, W2 = bp.impact(V, W, N, prm.paddle_e0, prm.paddle_e_slope, prm, surface_v=U, et0=prm.paddle_et0,
                           et_slope=prm.paddle_et_slope)
        ok, land = bp.landing(P, V2, W2, prm, dt=0.01, net_margin=getattr(self, "net_margin", NET_MARGIN))
        ok &= approach & (land[:, 0] >= 0.15) & (land[:, 0] <= bl.TABLE_X - LAND_MARGIN) \
            & (np.abs(land[:, 1]) <= bl.TABLE_Y - LAND_MARGIN)
        out = []
        turns = {}
        land_x = getattr(self, "land_x", LAND_X)
        pw = getattr(self, "push_weight", PUSH_WEIGHT)
        apex_w = getattr(self, "apex_weight", 0.0)
        for k in np.flatnonzero(ok):
            ci, f, q, _, _, n, o = heads[k // m]
            dq, u = DQ[k].copy(), U[k].copy()
            t_c, p, v, w = cands[ci]
            turn = turns.get(f)
            if turn is None:
                turn = turns[f] = math.acos(min(1.0, max(-1.0, float(n[0]))))
            score = abs(land[k, 0] - land_x) + 0.5 * abs(land[k, 1]) + 0.3 * turn + pw * float(np.abs(dq).max()) / max(norm, 1e-9)
            if apex_w:  # (12-14 coaching option) meet the ball at / just after the top of its bounce
                score += apex_w * abs(float(v[2]) - APEX_VZ)
            if o is not None:
                score += OFF_COST * float(np.linalg.norm(o)) / max(self.off_centre, 1e-9)
            if self.unc_weight > 0:  # run 7: aim where the paddle covers the prediction's spread
                sa = self._across(cands, ci, n)
                if sa is not None:
                    score += self.unc_weight * sa / 0.05
            out.append(Choice(t_c, p, v, w, f, q, dq, u, land[k], score, o, ci=int(ci)))
        out.sort(key=lambda c: c.score)
        return out

    def _exact(self, ch: Choice, cands, lim: Limits, posture: Dict[str, float]) -> Optional[Choice]:
        """The exact contact pose for a screened choice -- IK from the library pose pulled toward the arm's
        own posture (the nearest arm shape: a short move) -- and the best push re-chosen there."""
        from roplay.rally.swing_lib import LibrarySolver

        r = self.rally
        n = r.swing_lib.normals[ch.face]
        solver = LibrarySolver(r.swing_lib, r.kin, r.table)
        o = getattr(ch, "off", None)
        pb, nb = r.table.to_base(ch.p_ball - n * BLADE_OFF - (0.0 if o is None else o)), r.table.dir_to_base(n)
        ok, q, *_ = solver.solve(pb, nb, seed=posture)
        if not ok:  # the posture pull didn't converge: plain IK from the library pose
            ok, q, *_ = r.kin.solve(pb, nb, ch.q_hit, iters=30, rounds=2)
            if not ok:
                self._note("exact: no IK")
                return None
        ci = ch.ci if ch.ci is not None else next(i for i, c in enumerate(cands) if c[1] is ch.p_ball)
        if o is None and self._fast_ok():  # pp7: _evaluate's first (best) row, the same Choice
            opts = self._best([(ci, ch.face, q)], cands, lim.vel * self.plan_use)
            if not opts:
                self._note("exact: push no longer lands")
            return opts[0] if opts else None
        opts = self._evaluate([(ci, ch.face, q) if o is None else (ci, ch.face, q, o)], cands, lim.vel * self.plan_use)
        if not opts:
            self._note("exact: push no longer lands")
        return opts[0] if opts else None

    def _build(self, ch: Choice, t_go: float, state, lim: Limits, pre=None, shaped: bool = False,
               chain: bool = False) -> Tuple[Optional[SwingPlan], str]:
        """The stroke for a choice: from `state` (q, qd, qdd at t_go) to the contact state, cruise, stop.
        shaped: the backswing / stop poses from `self.shape` (roplay.rally.stroke_shape; run 3), else straight."""
        r = self.rally
        names = r.names
        q0, v0, a0 = state
        xh = np.array([ch.q_hit[j] for j in names])
        t1 = ch.t_c - CRUISE_S
        T = t1 - t_go
        if T < MIN_LEAD_S - CRUISE_S:
            return None, "not enough time to get there"
        x1 = xh - ch.dq * CRUISE_S
        zero = np.zeros_like(x1)
        run = None
        # (a) "stage, then stroke": to the backswing pose as soon as the limits allow (at rest there: a
        # firmer prediction re-plans from rest, cheaply), wait, then a ramp up to the push speed (velocity
        # 3u^2 - 2u^3 of it: peak = the push speed, acceleration 1.5 V / Tr) into the cruise
        V = float(np.abs(ch.dq).max())
        Tr = max(RAMP_S, 1.5 * V / lim.acc * 1.2)
        x_pre = x1 - ch.dq * Tr / 2
        shape = self.shape if shaped else None
        if shape is not None:
            # the backswing leaning toward the human one, inside the limits (roplay.rally.stroke_shape: an LP on
            # the ramp's own velocities / accelerations); a longer ramp if that fails
            found = None
            for k in (1.0, 1.5):
                xs = shape.backswing(self, ch, xh, x1, Tr * k, lim, x1 - ch.dq * Tr * k / 2)
                if xs is None:
                    continue
                Q = Quintic(t1 - Tr * k, t1, names, quintic_coef(xs, zero, zero, x1, ch.dq, zero, Tr * k))
                pv, pa = Q.peaks()
                if pv <= lim.vel * 1.001 and pa <= lim.acc:
                    found = (Tr * k, xs)
                    break
            if not found:
                return None, "shape: no backswing within the limits"
            Tr, x_pre = found
        lead = np.zeros_like(x1)
        if chain:  # run 5: the kinetic chain -- each joint's ramp from rest, proximal joints earlier (a longer
            # ramp from further back: the shoulder's backswing grows, the wrist's doesn't)
            lead = np.array(CHAIN_LEAD[:len(x1)] + (0.0,) * max(0, len(x1) - len(CHAIN_LEAD)))
            x_pre = x1 - ch.dq * (Tr + lead) / 2
        D = float(np.abs(x_pre - q0).max())
        moving = float(np.abs(v0).max()) > 1e-6
        A1 = None
        if D < 1e-4 and not moving:
            T1 = 0.0
        elif not moving:  # from rest: the cruise profile (ramps of a share rho, then the cap) -- ~1/3 sooner
            # than min-jerk over the same limits; no sooner than needed to be there HOLD_S before the ramp
            # (a slower move: less wasted if the prediction changes, and a re-plan from a slow arm is easy)
            T1, rho = min((lim.min_time(D, rho), rho) for rho in RHOS if rho is not None)
            T1 = max(0.06, T1, T - Tr - HOLD_S)
            A1 = Segment(t_go, t_go + T1, [dict(zip(names, q0.tolist())), dict(zip(names, x_pre.tolist()))], rho)
        else:  # from a moving arm (a re-plan): the quintic to rest at the backswing pose nearest that timing
            T1, best = None, None
            want = T - Tr - HOLD_S
            for Tc in np.arange(0.06, T - Tr + 1e-9, 0.02):
                Q = Quintic(t_go, t_go + Tc, names, quintic_coef(q0, v0, a0, x_pre, zero, zero, Tc))
                pv, pa = Q.peaks()
                if pv <= lim.vel * 1.001 and pa <= lim.acc and (best is None or abs(Tc - want) < abs(best[0] - want)):
                    best = (float(Tc), Q)
            if best is not None:
                T1, A1 = best
        TrL = Tr + float(lead.max())
        if T1 is not None and T1 + TrL <= T + 1e-9:
            t_r = t1 - TrL
            run = []
            if T1 > 0:
                run.append(A1)
            if t_r > t_go + T1 + 1e-6:
                run.append(Hold(t_go + T1, t_r, lambda t, q=dict(zip(names, x_pre.tolist())): q))
            if chain:
                dur = Tr + lead
                C = np.stack([quintic_coef(np.array([x_pre[j]]), np.zeros(1), np.zeros(1), np.array([x1[j]]),
                                           np.array([ch.dq[j]]), np.zeros(1), float(dur[j]))[:, 0] for j in range(len(x1))], 1)
                S = Staggered(t_r, t1, names, x_pre.copy(), t1 - dur, np.full(len(x1), t1), C)
                pv, pa = S.peaks()
                if pv > lim.vel * 1.001 or pa > lim.acc:
                    return None, "chain: ramp over the limits"
                run.append(S)
            else:
                run.append(Quintic(t_r, t1, names, quintic_coef(x_pre, zero, zero, x1, ch.dq, zero, Tr)))
        elif chain:
            return None, "chain: no time to stage"
        elif shape is not None:
            return None, "shape: no time to stage at the shaped backswing"
        else:
            # (b) one quintic from the arm's state straight into the cruise (no stop on the way)
            A = Quintic(t_go, t1, names, quintic_coef(q0, v0, a0, x1, ch.dq, zero, T))
            pv, pa = A.peaks()
            if pv > lim.vel * 1.001 or pa > lim.acc:
                return None, "run-up: not enough time at this cap"
            run = [A]
        cruise = Linear(t1, ch.t_c + CRUISE_S, names, x1, ch.dq)
        vm = float(np.abs(ch.dq).max())
        Ts = max(STOP_S_MIN, 1.875 * vm / lim.acc * 1.3)
        x2 = x1 + ch.dq * 2 * CRUISE_S
        stop = Quintic(cruise.t1, cruise.t1 + Ts, names,
                       quintic_coef(x2, ch.dq, np.zeros_like(x2), x2 + ch.dq * Ts / 2, np.zeros_like(x2), np.zeros_like(x2), Ts))
        if chain:  # run 5: the follow-through -- proximal joints carry on longer (each stops from its own speed)
            fol = np.array(CHAIN_FOLLOW[:len(x2)] + (0.0,) * max(0, len(x2) - len(CHAIN_FOLLOW)))
            dur = Ts + fol
            C = np.stack([quintic_coef(np.array([x2[j]]), np.array([ch.dq[j]]), np.zeros(1),
                                       np.array([x2[j] + ch.dq[j] * dur[j] / 2]), np.zeros(1), np.zeros(1), float(dur[j]))[:, 0]
                          for j in range(len(x2))], 1)
            S = Staggered(cruise.t1, cruise.t1 + float(dur.max()), names, x2.copy(), np.full(len(x2), cruise.t1),
                          cruise.t1 + dur, C)
            pv, pa = S.peaks()
            if pv <= lim.vel * 1.001 and pa <= lim.acc:
                stop = S
        if shape is not None:  # the follow-through: forward and up, inside the limits (a longer stop if needed)
            done = False
            for k in (1.0, 1.5):
                xf = shape.follow(self, ch, xh, x2, Ts * k, lim, x2 + ch.dq * Ts * k / 2)
                if xf is None:
                    continue
                Q = Quintic(cruise.t1, cruise.t1 + Ts * k, names, quintic_coef(x2, ch.dq, zero, xf, zero, zero, Ts * k))
                pv, pa = Q.peaks()
                if pv <= lim.vel * 1.001 and pa <= lim.acc:
                    stop, done = Q, True
                    break
            self._note("shape: follow-through" if done else "shape: straight stop")
        segs = ([pre] if pre is not None else []) + run + [cruise, stop]
        push = float(np.dot(ch.u, self._normal(ch)))
        plan = SwingPlan(ch.t_c, ch.p_ball, self._normal(ch), push, ch.land, segs, "lowcap")
        return plan, ""

    def _normal(self, ch: Choice) -> np.ndarray:
        return self.rally.swing_lib.normals[ch.face]

    def _plan(self, ekf, now, lim, lead, bounced, state, t_go, pre=None) -> Tuple[Optional[SwingPlan], str]:
        fast = getattr(self, "fast", None)  # 12-22 (ROPLAY_RALLY_LEARNED_PLAN, default off): roplay.rally.lowcap_fast
        if fast is not None and not fast.inside:
            return fast.plan(self, ekf, now, lim, lead, bounced, state, t_go, pre)
        cands, why = self._candidates(ekf, now, lead, bounced)
        if cands is None:
            self._note(why)
            return None, why
        opts = self._options(cands, lim)
        if not opts:
            self._note("no face / push lands it")
            return None, "no face / push at this cap lands it"
        last = getattr(self, "_last", None)
        if pre is not None and self.replan_near > 0 and last is not None:
            q_old = np.array([last.q_hit[j] for j in self.rally.names])
            opts = sorted(opts, key=lambda c: c.score + self.replan_near * float(
                np.abs(np.array([c.q_hit[j] for j in self.rally.names]) - q_old).max()) / 0.3)
        return self._take(opts[:getattr(self, "max_exact", MAX_EXACT)], cands, ekf, now, lim, state, t_go, pre)

    def _take(self, top, cands, ekf, now, lim, state, t_go, pre=None) -> Tuple[Optional[SwingPlan], str]:
        """_plan's last step (12-22: split out so roplay.rally.lowcap_fast can hand it a shorter list): the exact pose
        of each screened option in rank order, its stroke, check_plan; the first that passes is the plan."""
        posture = dict(zip(self.rally.names, np.asarray(state[0], float).tolist()))
        why = "no plan"
        pool = getattr(self, "pool", None)
        exacts = pool.exacts(self, top, cands, lim, posture) if pool is not None and pool.usable(self) \
            else (self._exact(ch, cands, lim, posture) for ch in top)
        for ch, ex in zip(top, exacts):
            if ex is None:
                why = "contact pose / push off at the exact pose"
                self._note(why)
                continue
            plan = None
            tries = [(True, False), (False, False)] if self.shape is not None else [(False, False)]
            if getattr(self, "chain", False):  # run 5: the kinetic-chain stroke first, today's stroke if it can't
                tries = [(False, True)] + tries
            for shaped, chain in tries:
                # (chain passed only when on: today's call is unchanged for wrappers of _build)
                plan, w = self._build(ex, t_go, state, lim, pre, shaped=shaped, **({"chain": True} if chain else {}))
                if plan is None:
                    why = w
                    self._note(w.split(" needs")[0] if "needs" in w else w)
                    continue
                g = check_plan(plan, self.rally, lim)
                if not g.ok:
                    why = "gate: " + g.detail
                    self._note(("chain " if chain else "") + ("shape " if shaped else "") + "gate: " + g.reason)
                    plan = None
                    continue
                if getattr(self.rally, "reach_limit_m", None) is not None and \
                        plan_reach(plan, self.rally) > self.rally.reach_limit_m:
                    # run 6 (twin, opt-in): a longer paddle mount must not carry the paddle past the person rule's
                    # radius around the shoulder (minus a margin): a planner constraint on top of check_plan
                    why = "reach: the paddle past the person rule's radius"
                    self._note(why)
                    plan = None
                    continue
                if self.shape is not None:
                    self._note("shaped stroke" if shaped else "straight stroke (shape fell back)")
                if getattr(self, "chain", False):
                    self._note("chain stroke" if chain else "plain stroke (chain fell back)")
                break
            if plan is None:
                continue
            if self.defer_frames and pre is None and ex.t_c - now > self.defer_lead and \
                    len(getattr(ekf, "obs", ())) < self.defer_frames:  # run 7: too few frames for a firm velocity yet
                why = "deferred: too few frames yet"
                self._note(why)
                return None, why
            if self.defer_sigma is not None and pre is None and ex.t_c - now > self.defer_lead:
                # run 7: the first plan waits for a firmer track while there is time (a plan from a loose early
                # track is the one the arm can't take back at a low cap: re-plans get refused for run-up)
                ci = next((i for i, c in enumerate(cands) if c[1] is ex.p_ball), None)
                sa = self._across(cands, ci, self._normal(ex)) if ci is not None else None
                if sa is not None and sa > self.defer_sigma:
                    why = "deferred: track not firm yet"
                    self._note(why)
                    return None, why
            self.decisions.append({"t_lead": round(ex.t_c - now, 3), "x": round(float(ex.p_ball[0]), 3),
                                   "y": round(float(ex.p_ball[1]), 3), "z": round(float(ex.p_ball[2]), 3),
                                   "push_n": round(plan.push, 2), "blade_speed": round(float(np.linalg.norm(ex.u)), 2),
                                   "joint_peak": round(float(np.abs(ex.dq).max()), 2),
                                   "ball_speed": round(float(np.linalg.norm(ex.v_ball)), 2), "replan": pre is not None,
                                   "shaped": bool(self.shape is not None and shaped), "chain": bool(chain)})
            if getattr(ex, "off", None) is not None:  # P2 off-centre contact: how far off the blade centre
                self.decisions[-1]["off_cm"] = round(float(np.linalg.norm(ex.off)) * 100, 1)
            if self.shape is not None or getattr(self, "measure_shape", False):  # run 3: blade path vs a human's
                from roplay.rally.stroke_shape import blade_dirs

                self.decisions[-1].update(blade_dirs(self, plan, ex))
            self._last = ex
            return plan, ""
        return None, why

    # -- rally_play hooks --
    def __call__(self, rally, ekf, now: float, lim: Limits, lag: float, bounced: bool = False,
                 q0: Optional[Dict[str, float]] = None):
        """plan_swing's signature: the first plan for this ball, from rest at q0."""
        peak = getattr(rally, "ball_peak", 0.0)
        if peak > rally.cfg.max_safe_ball_speed_ms:  # the profile's fast-ball rule: the arm holds still
            self._note("ball too fast")
            return None, f"ball too fast ({peak:.1f} m/s > {rally.cfg.max_safe_ball_speed_ms})"
        q0 = dict(q0) if q0 is not None else rally._q_cmd()
        x0 = np.array([q0[j] for j in rally.names])
        z = np.zeros_like(x0)
        self._last = None
        plan, why = self._plan(ekf, now, lim, lag, bounced, (x0, z, z), now + lag)
        if plan is not None:
            self._note("planned")
            self._bounced = bounced
        return plan, why

    def refine(self, rally, ekf, now: float, lim: Limits, plan: SwingPlan, off) -> Optional[SwingPlan]:
        """Before the stroke commits: re-plan from the arm's current path state when the prediction moved."""
        last = getattr(self, "_last", None)
        if last is None or plan.kind != "lowcap" or plan.t_contact - now < self.replan_until:
            return None
        # where does the ball now cross the old contact time / plane?
        p_new, _ = ekf.state_at(plan.t_contact)
        n = plan.n
        d = p_new - last.p_ball
        if float(np.linalg.norm(d)) < self.replan_m:
            return None
        names = rally.names
        zero = {j: 0.0 for j in names}

        def old(t, plan=plan, off=off):
            q = plan.at(t, names)
            o = off.at(t) if off is not None else zero
            return {j: q[j] + o[j] for j in names}

        from roplay.rally.rally_play import PLAN_LATENCY_S

        t_go = now + PLAN_LATENCY_S
        state = state_of(old, t_go, names)
        pre = Hold(now - 0.05, t_go, old)
        prev_last = last
        bounced = bool(ekf.bounces) and ekf.last_bounce_x is not None and ekf.last_bounce_x < 0
        new, why = self._plan(ekf, now, lim, t_go - now, bounced, state, t_go, pre)
        if new is None:
            self._last = prev_last
            self._note("re-plan refused: " + why.split(":")[0][:40])
            return None
        self._note("re-planned")
        return new
