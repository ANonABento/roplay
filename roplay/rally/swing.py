"""Returns (rung 2): meet the ball with the paddle moving, so it goes back over the net.

A swing is three arm poses on a short straight stroke along the face normal n through the contact
point p: `pre` (p - n*D), `hit` (p), `post` (p + n*D). The arm glides to `pre` (rest to rest), waits,
then strokes pre -> hit -> post on one min-jerk profile timed so it passes `hit` at the predicted
contact time, at the paddle speed the return needs (the push). Every pose of the whole swing --
and of a smooth stop from any tick of it -- is cleared by the safety gate before the arm moves.

Limits (vel / acc / jerk) are the rally's *twin* limits; on the robot, RealG2 still caps at the
profile's 0.3 rad/s, so a swing plan that needs more is refused there (`Rally.can_swing`).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from roplay.rally import ballistics as bl

# (backswing, follow-through) in m, tried in order: a longer stroke gives more paddle speed at contact
# under a jerk limit (T grows as d^(1/3)); a short backswing keeps the pose off the body near the end line
STROKES = ((0.12, 0.12), (0.08, 0.20), (0.18, 0.18), (0.10, 0.30), (0.25, 0.25))
CLEAR_OVER, CLEAR_PAST = 0.20, 0.10  # blade centre height: over the table / past its end
REACH_FWD = (0.40, 0.80)  # where contact may be: this far in front of the shoulder (x). Standing 0.46 m
# back that is 5-45 cm in over the table; further back it moves behind the end line, where a deep
# ball has risen (a person stands back for the same reason)
REACH_X = (-bl.TABLE_X + 0.05, -bl.TABLE_X + 0.45)  # (at the 0.46 m stand) where contact may be: out over the
# table -- standing 0.46 m back (its chassis is 0.40 m deep), nearer the body the arm + paddle fold up
LAND_X = 0.8  # aim the return here
LEVER = 0.6  # pre-screen on the push a face may ask for: LEVER x the swing's joint-speed limit (m/s). 0.6 is
# one busy joint's lever; with every joint moving the blade goes ~1.7 m/s per rad/s along the face
# normal at the ready pose (roplay.rally.cap_analysis, docs/research/ping_pong_rally.md section 4)
TIMING: list = []  # diagnostics: (time to contact, time the sweep needs, arcs...) per timing attempt
OFF_CENTRE = 0.04  # m: aim the blade centre this far off the ball (the blade is 15.5 cm across)
STROKE_IK = dict(align_cost=0.1, angle_tol=20.0, pos_tol=0.025)
PLAN_IK_ITERS = 25  # per IK round: a contact / stroke pose that converges does so in < 25 (300 gave the same
# answers on 437 recorded contacts, 6x slower: the misses ran all 300 x 3)
FOLLOW_ARC = (0.4, 0.25)  # joint-space follow-through (swing library): this share of the run-up's arc
FAST_MARGIN = 0.05  # m more clearance for swings: at speed the arm cuts corners and trails (twin:
# 1.5 cm under the commanded pose at 3.5 rad/s); the robot's own tracking error is a Robot-day number
# pp9 (12-17): every swing sample's paddle at least SWING_EDGE_M from the table's body -- its end face and edges, which
# the over-the-table clearance never sees (+inf behind the end line). The twin rehearsal at the 12-17 spot commanded
# strokes 4-7 cm behind the end edge and measured 7.2 cm against the play stage's 10 cm line (play_rally_robot PASS
# min_table_distance_m). SWING_EDGE_M = that line + SWING_LAG_M (the twin arm's lag after its dead time, 12-17
# rehearsal point logs: <= 28 mrad at the shoulder, 1-2 cm at the blade). The over-the-table rule keeps FAST_MARGIN.
# Scorecard (robot settings, measured eye, 90 ms, 10 seeds x 30, gentle + DM, paired vs no edge rule): 10 + 5 cm -12.7
# points (SE 2.1), 10 + 2 cm -5.0 (SE 2.0), 10 + 1 cm +0.5 (SE 0.9), 10 cm -0.2 (SE 0.8). Rehearsal at the 12-17 spot
# with 11 cm: measured 14.0 / 13.8 cm (shadow / returns) against the 10 cm line (11.6 / 10.8 without the rule).
# ROPLAY_SWING_EDGE: a distance (m) for the A/B, "0" = off.
SWING_LAG_M = 0.01
_EDGE = __import__("os").environ.get("ROPLAY_SWING_EDGE", "")
SWING_EDGE_M = None if _EDGE == "0" else (float(_EDGE) if _EDGE else 0.10 + SWING_LAG_M)
SWING_BODY_GAP = 0.01  # the arm's gap to the robot's own body / other arm along every swing (the IK's body
# model, `Rally.body_gap`, the IK's scaled units: 0.01 = ~5 mm of real distance; the same rule as the glide
# routes' routine.BODY_GAP_M). Run 2 found swings ending at -13 mm (inside the model): check_plan checked the
# table / net and joint limits only (docs/research/ping_pong_rally.md section 11)


@dataclass(frozen=True)
class Limits:
    vel: float  # rad/s
    acc: float  # rad/s^2
    jerk: float  # rad/s^3

    def min_time(self, dist: float, rho: Optional[float] = None) -> float:
        """Shortest move of `dist` rad on a time profile (rho None: min-jerk -- peak vel 1.875 d/T,
        acc 5.77 d/T^2, jerk 60 d/T^3; else a cruise profile with ramps of fraction rho)."""
        if dist < 1e-9:
            return 0.0
        fv, fa, fj = PEAKS[rho]
        return max(fv * dist / self.vel, math.sqrt(fa * dist / self.acc), (fj * dist / self.jerk) ** (1 / 3))


# Time profiles: progress s(u) along a move, u = normalised time. None is min-jerk (one smooth bump of
# speed, at its peak only for an instant). A number rho is a "cruise" profile: speed ramps up smoothly
# over a fraction rho of the move (smootherstep: acceleration continuous, jerk bounded), holds, ramps
# down -- the same speed / acc / jerk limits cover a long move ~20% sooner, and a contact in the middle
# of the move is at full speed.
RHOS = (None, 0.4, 0.3, 0.22)


def _ss_int(x: float) -> float:  # integral of smootherstep from 0 to x
    return x ** 4 * (2.5 - 3 * x + x * x)


def prof_s(u: float, rho: Optional[float] = None) -> float:
    u = min(1.0, max(0.0, u))
    if rho is None:
        return u * u * u * (10 - 15 * u + 6 * u * u)
    if u > 0.5:
        return 1.0 - prof_s(1.0 - u, rho)
    if u < rho:
        return rho * _ss_int(u / rho) / (1 - rho)
    return (rho / 2 + u - rho) / (1 - rho)


def prof_ds(u: float, rho: Optional[float] = None) -> float:
    """ds/du."""
    u = min(1.0, max(0.0, u))
    if rho is None:
        return 30 * u * u * (1 - u) ** 2
    if u > 0.5:
        u = 1.0 - u
    x = min(1.0, u / rho)
    return x * x * x * (10 - 15 * x + 6 * x * x) / (1 - rho)


def prof_inv(f: float, rho: Optional[float] = None) -> float:
    """u in [0, 1] where s(u) = f."""
    lo, hi = 0.0, 1.0
    for _ in range(40):
        u = 0.5 * (lo + hi)
        if prof_s(u, rho) < f:
            lo = u
        else:
            hi = u
    return 0.5 * (lo + hi)


def _peaks(rho):
    if rho is None:
        return 1.875, 5.774, 60.0
    return 1.0 / (1 - rho), 1.875 / rho / (1 - rho), 5.7735 / rho ** 2 / (1 - rho)


PEAKS = {r: _peaks(r) for r in RHOS}


def _normals() -> np.ndarray:
    out = []
    for pitch, yaw in itertools.product(range(-30, 50, 5), range(-30, 35, 5)):
        pr, yw = math.radians(pitch), math.radians(yaw)
        out.append([math.cos(pr) * math.cos(yw), math.cos(pr) * math.sin(yw), math.sin(pr)])
    return np.array(out)


NORMALS = _normals()
PUSHES = np.arange(0.0, 3.01, 0.25)
PADDLE_E, PADDLE_T = 0.80, 0.70  # rubber: normal restitution, tangential keep (the scene's ~0.8)


def rebound(v_in: np.ndarray, n: np.ndarray, u: float) -> np.ndarray:
    """Ball velocity after a paddle moving at u along its normal n (reflected in the paddle frame)."""
    v_rel = v_in - u * n
    vn = float(np.dot(v_rel, n))
    return (v_rel - vn * n) * PADDLE_T - PADDLE_E * vn * n + u * n


def _landings(p, V, dt=0.01):  # 10 ms: 99% the same in / out calls as 3 ms, landings ~1.5 cm apart, 3x faster
    n = len(V)
    P = np.repeat(np.asarray(p, float)[None], n, 0)
    V = np.array(V, float)
    cleared, alive = np.zeros(n, bool), np.ones(n, bool)
    land = np.full((n, 2), np.nan)
    for _ in range(int(2.0 / dt)):
        sp = np.linalg.norm(V, axis=1, keepdims=True)
        V = V + (np.array([0, 0, -bl.G]) - bl.DRAG_K * sp * V) * dt
        Pn = P + V * dt
        cross = alive & (P[:, 0] < 0) & (Pn[:, 0] >= 0)
        cleared |= cross & (Pn[:, 2] >= bl.NET_H + bl.BALL_R + 0.03)
        alive &= ~(cross & (Pn[:, 2] < bl.NET_H + bl.BALL_R + 0.03))
        down = alive & (Pn[:, 2] <= bl.BALL_R)
        land[down] = Pn[down, :2]
        alive &= ~down
        P = Pn
        if not alive.any():
            break
    ok = cleared & ~np.isnan(land[:, 0]) & (land[:, 0] >= 0.15) & (land[:, 0] <= bl.TABLE_X - 0.1) \
        & (np.abs(land[:, 1]) <= bl.TABLE_Y - 0.1)
    return ok, land


# Spin-aware contact (set by plan_swing for one candidate when the rally predicts with
# roplay.rally.spin_fit and has ball physics): the ball's spin there and the BallParams; None = the
# no-spin rebound above (as before)
SPIN_CTX: dict = {"prm": None, "w": None}


def _rebound_all(p, v, N, u):
    """Outgoing velocities (and spins) for faces N at push u: spin-aware when SPIN_CTX is set."""
    prm, w = SPIN_CTX["prm"], SPIN_CTX["w"]
    if prm is None or w is None:
        v_rel = v[None, :] - u * N
        vn = np.sum(v_rel * N, axis=1)
        return (v_rel - vn[:, None] * N) * PADDLE_T - PADDLE_E * vn[:, None] * N + u * N, None
    from roplay.rally import ball_physics as bp

    return bp.paddle_hit(np.repeat(np.asarray(v, float)[None], len(N), 0), np.repeat(np.asarray(w, float)[None], len(N), 0),
                         N, u, prm)


def _landings_any(p, V, W):
    if W is None:
        return _landings(p, V)
    from roplay.rally import ball_physics as bp

    ok, land = bp.landing(np.repeat(np.asarray(p, float)[None], len(V), 0), V, W, SPIN_CTX["prm"], dt=0.01, net_margin=0.03)
    ok &= (land[:, 0] >= 0.15) & (land[:, 0] <= bl.TABLE_X - 0.1) & (np.abs(land[:, 1]) <= bl.TABLE_Y - 0.1)
    return ok, land


def return_faces(p: np.ndarray, v: np.ndarray, max_push: float, k: int = 4,
                 normals: Optional[np.ndarray] = None) -> List[Tuple[np.ndarray, float, np.ndarray]]:
    """Faces that land the ball on the person's half with the least push (<= max_push): up to k,
    best first (nearest straight-on, landing nearest LAND_X), as (normal, push, landing xy)."""
    N = NORMALS if normals is None else normals  # a swing library's faces, when planning from one
    for u in PUSHES[PUSHES <= max_push + 1e-9]:
        vn = np.sum((v[None, :] - u * N) * N, axis=1)
        V, W = _rebound_all(p, v, N, u)
        ok, land = _landings_any(p, V, W)
        ok &= vn < 0
        if ok.any():
            turn = np.arccos(np.clip(N[:, 0], -1, 1))
            score = np.where(ok, turn + 0.3 * np.abs(land[:, 0] - LAND_X) + 0.2 * np.abs(land[:, 1]), np.inf)
            order = [int(i) for i in np.argsort(score)[:k] if np.isfinite(score[i])]
            return [(N[i], float(u), land[i]) for i in order]
    return []


def return_face(p: np.ndarray, v: np.ndarray, max_push: float):
    faces = return_faces(p, v, max_push, k=1)
    return faces[0] if faces else None


@dataclass
class Segment:
    """One min-jerk sweep through joint waypoints. Two nodes: a straight line. More: a cubic spline
    through every node (no corners: a corner is an acceleration spike the arm can't follow and a
    feedforward turns into a command jump), parameterised by the max-norm joint arc."""
    t0: float
    t1: float
    nodes: List[Dict[str, float]]
    rho: Optional[float] = None  # time profile: None min-jerk, else cruise (see prof_s)

    def __post_init__(self):
        arcs = [_arc(a, b) for a, b in zip(self.nodes, self.nodes[1:])]
        self.cum = np.concatenate([[0.0], np.cumsum(arcs)])
        self.names = list(self.nodes[0])
        total = self.cum[-1]
        self.spline = None
        if len(self.nodes) > 2 and total > 1e-9:
            from scipy.interpolate import CubicSpline

            knots = self.cum / total
            keep = np.concatenate([[True], np.diff(knots) > 1e-6])
            Y = np.array([[n[j] for j in self.names] for n in self.nodes])[keep]
            self.spline = CubicSpline(knots[keep], Y, axis=0, bc_type="natural")
            ss = np.linspace(0, 1, 101)
            self.slope = float(np.abs(self.spline(ss, 1)).max())  # max |dq/ds| (rad per unit s)
        else:
            self.slope = total

    def s_at(self, t: float) -> float:
        return prof_s((t - self.t0) / max(self.t1 - self.t0, 1e-9), self.rho)

    def at(self, t: float, names: List[str]) -> Dict[str, float]:
        s = self.s_at(t)
        if self.spline is not None:
            y = self.spline(s)
            return {j: float(y[k]) for k, j in enumerate(self.names)}
        q0, q1 = self.nodes[0], self.nodes[-1]
        return {j: q0[j] + s * (q1[j] - q0[j]) for j in names}


@dataclass
class SwingPlan:
    t_contact: float  # robot clock
    p: np.ndarray  # contact point (table frame)
    n: np.ndarray  # face normal (table frame)
    push: float  # paddle speed along n at contact, m/s (planned)
    land: np.ndarray  # predicted landing on the person's half
    segments: List[Segment]
    kind: str = "continuous"  # one sweep ready -> backswing -> contact -> follow-through; or "two_phase"

    @property
    def t_start(self) -> float:
        return self.segments[0].t0

    @property
    def t_end(self) -> float:
        return self.segments[-1].t1

    def at(self, t: float, names: List[str]) -> Dict[str, float]:
        """The planned arm joints at robot time t (holds the start before, the follow-through after)."""
        for k, sg in enumerate(self.segments):
            if t < sg.t1 or k == len(self.segments) - 1:
                if t < sg.t0 and k > 0:
                    return dict(self.segments[k - 1].nodes[-1])
                return sg.at(t, names)
        return dict(self.segments[-1].nodes[-1])


def _arc(a: Dict[str, float], b: Dict[str, float]) -> float:
    return max(abs(b[j] - a[j]) for j in a)


def plan_swing(rally, ekf, now: float, lim: Limits, lag: float, bounced: bool = False,
               q0: Optional[Dict[str, float]] = None) -> Tuple[Optional[SwingPlan], str]:
    """The best swing for the ball the EKF is tracking, from the arm's commanded pose now.
    bounced: the ball has already bounced on our half (plan from where it is now).
    Returns (plan, "") or (None, why not)."""
    kin, table, gate, names = rally.kin, rally.table, rally.gate, rally.names
    lib = getattr(rally, "swing_lib", None)
    if lib is not None:  # precomputed poses (roplay.rally.swing_lib): no online IK
        from roplay.rally.swing_lib import LibrarySolver

        kin = LibrarySolver(lib, rally.kin, table)
    q0 = dict(q0) if q0 is not None else rally._q_cmd()
    p_now = table.to_table(kin.fk(q0)[0])  # where the blade is (desired)
    ts, ps, vs, bounces = ekf.path(1.2)
    t_ekf = ekf.t
    if bounced:
        b = -1
    elif not bounces or ps[bounces[0]][0] > 0:
        return None, "no bounce on our half predicted"
    else:
        b = bounces[0]
    sx = float(gate.shoulder_table[0])
    reach = (sx + REACH_FWD[0], sx + REACH_FWD[1])
    lever = LEVER  # m of paddle push per rad/s of the cap (rough pre-screen; the plan checks the real arc)
    why = "no reachable contact point"
    tried = 0
    tally = {}

    def note(w):
        nonlocal why
        why = w
        key = w.split(";")[0].split(" m/s")[0]
        tally[key] = tally.get(key, 0) + 1
    for i in range(b + 1, len(ts), 8):  # every ~16 ms after the bounce
        p, v = ps[i], vs[i]
        spins = getattr(ekf, "path_spin", None) if getattr(rally, "ball_prm", None) is not None else None
        SPIN_CTX["prm"], SPIN_CTX["w"] = (rally.ball_prm, spins[i]) if spins is not None and len(spins) == len(ps) else (None, None)
        t_c = t_ekf + float(ts[i])
        over = p[0] >= -bl.TABLE_X - 0.08
        if not (reach[0] <= p[0] <= reach[1]) or p[2] < (CLEAR_OVER if over else CLEAR_PAST) or v[0] >= 0:
            continue
        if t_c - now < 0.12:
            continue
        tried += 1
        if tried > 10:
            break
        faces = return_faces(p, v, lim.vel * lever, normals=lib.normals if lib is not None and not kin.refine else None)
        if not faces:
            note("no face / push lands it")
            continue
        for n, u, land in faces:  # the best face the wrist can make
            # the ball may meet the blade up to OFF_CENTRE from its centre: aim the blade centre that
            # far toward where it already is (in the blade's plane) -- less to move, same contact
            d = p_now - p
            d = d - np.dot(d, n) * n
            dn = float(np.linalg.norm(d))
            aim = p + (d / dn * min(dn, OFF_CENTRE) if dn > 1e-6 else 0.0)
            ok_h, q_hit, *_ = kin.solve(table.to_base(aim), table.dir_to_base(n), q0, rounds=3, iters=PLAN_IK_ITERS)
            if ok_h:
                p_blade = aim
                break
        if not ok_h:
            note("contact pose out of reach")
            continue
        plan = None
        # first choice, "direct": no backswing -- from where the paddle is straight through contact
        # into a follow-through (the ready pose sits behind most contacts: the run-up is the swing)
        run = float(np.dot(p_blade - p_now, n))
        if run > 0.06:
            for Dq in (0.08, 0.15, 0.25):
                ok_b, q_post, *_ = kin.solve(table.to_base(p_blade + n * Dq), table.dir_to_base(n), q_hit, rounds=3, iters=PLAN_IK_ITERS, **STROKE_IK)
                if not ok_b:
                    note("stroke out of reach")
                    continue
                plan = _time_direct(q0, q_hit, q_post, run, Dq, p, v, n, u, land, t_c, now + lag, lim, note)
                if plan is not None:
                    break
            if plan is None and lib is not None:
                # no follow-through pose along the face in the library (contacts near the edge of the
                # arm's reach): carry on past contact the way the joints were already moving -- a
                # swing's momentum -- for FOLLOW_ARC of the run-up's joint arc; check_plan clears it
                a1 = _arc(q0, q_hit)
                for k in FOLLOW_ARC:
                    q_post = {j: q_hit[j] + k * (q_hit[j] - q0[j]) for j in q_hit}
                    plan = _time_direct(q0, q_hit, q_post, run, run * k, p, v, n, u, land, t_c, now + lag, lim, note)
                    if plan is not None:
                        break
        for Dp, Dq in (() if plan is not None else STROKES):
            # the backswing / follow-through only need to be about right (the ball meets the paddle at
            # `hit`, which stays exact): looser poses double the strokes the arm can make
            ok_a, q_pre, *_ = kin.solve(table.to_base(p_blade - n * Dp), table.dir_to_base(n), q_hit, rounds=3, iters=PLAN_IK_ITERS, **STROKE_IK)
            ok_b, q_post, *_ = kin.solve(table.to_base(p_blade + n * Dq), table.dir_to_base(n), q_hit, rounds=3, iters=PLAN_IK_ITERS, **STROKE_IK)
            if not (ok_a and ok_b):
                note("stroke out of reach")
                continue
            plan = _time_swing(q0, q_pre, q_hit, q_post, Dp, Dq, p, v, n, u, land, t_c, now + lag, lim, note)
            if plan is not None:
                break
        if plan is None:
            continue
        g = check_plan(plan, rally, lim)
        if not g.ok:
            note(g.detail)
            continue
        return plan, ""
    stats = getattr(rally, "plan_stats", None)
    if stats is not None:
        for k, v in tally.items():
            stats[k] = stats.get(k, 0) + v
        if tried == 0:
            stats["ball path outside the arm's window"] = stats.get("ball path outside the arm's window", 0) + 1
    if tried == 0:
        return None, "no contact point in reach (ball path outside the arm's window)"
    return None, why + " | " + ", ".join(f"{k}: {v}" for k, v in tally.items())


def _time_swing(q0, q_pre, q_hit, q_post, Dp, Dq, p, v, n, u, land, t_c, t_go, lim: Limits, note) -> Optional[SwingPlan]:
    """Time a swing so the paddle passes `hit` at t_c moving at >= the push u.

    First choice, "continuous": one min-jerk sweep q0 -> pre -> hit -> post starting at t_go (the arm
    never stops at the backswing -- the whole time to contact is used). If that's too fast for the
    limits or too slow for the push, "two_phase": glide to `pre`, wait, then stroke."""
    a1, c0, c2 = _arc(q0, q_pre), _arc(q_pre, q_hit), _arc(q_hit, q_post)
    A = a1 + c0 + c2
    dt_c = t_c - t_go
    if dt_c <= 0.05 or c0 < 1e-6:
        note("not enough time to get there")
        return None
    # continuous: contact at arc a1 + c0 of A, reached at dt_c; the gentlest time profile that fits
    seg = Segment(0.0, 1.0, [q0, q_pre, q_hit, q_post])
    for rho in RHOS:
        uc = prof_inv((a1 + c0) / A, rho)
        T = dt_c / max(uc, 1e-6)
        TIMING.append((dt_c, lim.min_time(seg.slope, rho) * uc, a1, c0 + c2, seg.slope, rho))  # (have, need, ...)
        if T < lim.min_time(seg.slope, rho):  # the spline's steepest joint, not the chord
            continue
        v_c = Dp / c0 * A * prof_ds(uc, rho) / T  # paddle m/s at contact (pre -> hit is Dp of paddle travel
        # over c0 rad; checked against the physics in the twin -- the spline's tangent at `hit` is close to the chord's)
        if v_c >= u - 0.05 and (v_c <= u + 0.25 or _lands(p, v, n, v_c)):
            return SwingPlan(t_c, p, n, v_c, land, [Segment(t_go, t_go + T, [q0, q_pre, q_hit, q_post], rho)], "continuous")
    # two-phase: glide to pre and stop, then a stroke timed for the push
    L, c1 = Dp + Dq, c0 + c2
    T_lim = lim.min_time(Segment(0.0, 1.0, [q_pre, q_hit, q_post]).slope)
    us = prof_inv(c0 / c1)
    sdot = prof_ds(us)
    v_max = L * sdot / T_lim
    if u > 0.05 and v_max < u:
        note(f"needs {u:.2f} m/s of push; the arm's limits give {v_max:.2f}")
        return None
    Ts = L * sdot / u if u > 0.05 else T_lim
    t_s0 = t_c - us * Ts
    T_pre = lim.min_time(a1)
    if t_go + T_pre > t_s0:
        note("not enough time to get there")
        return None
    return SwingPlan(t_c, p, n, u, land, [Segment(t_go, t_go + T_pre, [q0, q_pre]),
                                          Segment(t_s0, t_s0 + Ts, [q_pre, q_hit, q_post])], "two_phase")


def _time_direct(q0, q_hit, q_post, run, Dq, p, v, n, u, land, t_c, t_go, lim: Limits, note) -> Optional[SwingPlan]:
    """One min-jerk sweep q0 -> hit -> post from rest, timed so contact is at t_c; the paddle covers
    `run` m (along the face normal) before contact. None if the limits or the push don't allow it."""
    a1, a2 = _arc(q0, q_hit), _arc(q_hit, q_post)
    dt_c = t_c - t_go
    if dt_c <= 0.05 or a1 < 1e-6:
        note("not enough time to get there")
        return None
    seg = Segment(0.0, 1.0, [q0, q_hit, q_post])
    why = "not enough time to get there"
    for rho in RHOS:
        uc = prof_inv(a1 / (a1 + a2), rho)
        T = dt_c / max(uc, 1e-6)
        TIMING.append((dt_c, lim.min_time(seg.slope, rho) * uc, 0.0, a1 + a2, seg.slope, rho))
        if T < lim.min_time(seg.slope, rho):
            continue
        v_c = run / a1 * (a1 + a2) * prof_ds(uc, rho) / T  # paddle speed along n at contact
        if v_c < u - 0.05:
            why = f"needs {u:.2f} m/s of push; the arm's limits give {v_c:.2f}"
            continue
        if v_c > u + 0.25 and not _lands(p, v, n, v_c):
            why = "too much push: would go long"
            continue
        return SwingPlan(t_c, p, n, v_c, land, [Segment(t_go, t_go + T, [q0, q_hit, q_post], rho)], "direct")
    note(why)
    return None


def _lands(p, v, n, push) -> bool:
    V, W = _rebound_all(p, v, np.asarray(n, float)[None], push)
    ok, _ = _landings_any(p, V, W)
    return bool(ok[0])


def body_need(rally, q0: Dict[str, float], need: float = SWING_BODY_GAP) -> float:
    """The body gap a swing starting at q0 must keep: SWING_BODY_GAP, or -- if the arm already starts
    nearer (e.g. stopped there by a stop word) -- no closer than where it starts (it may leave, never
    come closer: the routes' rule)."""
    return min(need, rally.body_gap(q0) - 1e-4)


def _samples_elsewhere(plan: SwingPlan, rally, need: Optional[float]):
    """check_plan's sample loop when it runs elsewhere, the same answer: ROPLAY_CHECK_FAST (12-22, roplay.rally.swing_check,
    here) or the planner pool (12-14, plan_pool: rally.check_pool). (first failure's GateResult or None, worst, done):
    done False -- neither applies, check_plan's own loop runs."""
    from roplay.rally import swing_check
    from roplay.rally.safety_gate import GateResult

    if swing_check.usable(rally):
        first, worst = swing_check.samples(plan, rally, need, FAST_MARGIN, SWING_EDGE_M)
        return first, worst, True
    pool = getattr(rally, "check_pool", None)
    if pool is None:
        return None, None, False
    ts, qs, t = [], [], plan.t_start
    while t <= plan.t_end + 1e-9:
        ts.append(t)
        qs.append(plan.at(t, rally.names))
        t += 0.005
    first, worst = pool.check_samples(qs, need)
    if first is None:
        return None, worst, True
    k, kind, val = first
    if kind == "limits":
        return GateResult(False, "out_of_reach", "swing passes a joint limit: " + val), None, True
    if kind == "gate":
        return val, None, True
    return GateResult(False, "robot_refused", f"swing passes {val * 1e3:.0f} (IK units) from the robot's body "
                      f"at +{ts[k] - plan.t_start:.2f} s ({'after' if ts[k] > plan.t_contact else 'before'} contact)"), None, True


def check_plan(plan: SwingPlan, rally, lim: Limits, body: bool = True):
    """The gate on every 5 ms of the swing, and on a smooth stop from the fastest point; with `body`
    (default) also the arm's gap to the robot's own body (SWING_BODY_GAP, `body_need`) on the same
    samples and at that stop pose. `body=False` (or `rally._study_no_body_check`) is the run-2 rule, for
    the cost study only (scripts/analysis/swing_body_gap_probe.py); nothing in play sets it."""
    from roplay.rally.safety_gate import GateResult
    from roplay.robot.safety import position_violations

    gate = rally.gate
    body = body and not getattr(rally, "_study_no_body_check", False) and hasattr(rally, "body_gap")
    worst = None
    t = plan.t_start
    need = body_need(rally, plan.at(t, rally.names)) if body else None
    first, worst, done = _samples_elsewhere(plan, rally, need)
    if first is not None:
        return first
    if done:
        t = plan.t_end + 1.0  # (every sample done)
    while t <= plan.t_end + 1e-9:
        q = plan.at(t, rally.names)
        bad = position_violations(rally.kin.profile, q)
        if bad:
            return GateResult(False, "out_of_reach", "swing passes a joint limit: " + bad[0])
        r = gate.pose(q, FAST_MARGIN, edge=SWING_EDGE_M)
        if not r.ok:
            return r
        if body:
            g = rally.body_gap(q)
            if g < need:
                return GateResult(False, "robot_refused", f"swing passes {g * 1e3:.0f} (IK units) from the robot's body "
                                  f"at +{t - plan.t_start:.2f} s ({'after' if t > plan.t_contact else 'before'} contact)")
        if worst is None or r.table_clearance < worst.table_clearance:
            worst = r
        t += 0.005
    # a stop from the contact instant carries on by v^2 / 2a along the stroke: check that pose too
    dt = 0.005
    qa, qb = plan.at(plan.t_contact - dt, rally.names), plan.at(plan.t_contact + dt, rally.names)
    q_stop = {j: qb[j] + (qb[j] - qa[j]) / (2 * dt) * abs((qb[j] - qa[j]) / (2 * dt)) / (2 * lim.acc) for j in rally.names}
    r = gate.pose(q_stop, FAST_MARGIN, edge=SWING_EDGE_M)
    if r.ok and body and rally.body_gap(q_stop) < need:
        return GateResult(False, "robot_refused", "a stop from contact ends inside the robot's body margin")
    return r if not r.ok else worst
