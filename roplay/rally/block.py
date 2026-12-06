"""Stage R2, "block the drive": the one return the robot's 0.3 rad/s cap allows
(docs/research/ping_pong_rally.md sections 4.2 and 6).

The robot calls a zone; the person attacks it with topspin / fast drives. Before the hit the robot sets
the paddle at the zone's contact point (picked per zone among a few) with the face that returns most of
the drives it expects there by the spin-aware contact model -- held still or pushed at the push the arm
really has at that pose (0.2-0.5 m/s at 0.28 rad/s) -- RUN back along the push so a push is possible.
Once the ball is tracked (the spin-aware predictor, its spin prior centred on the expected attack) it
decides for *this* ball: hold (the still face returns it), push through contact at the speed this ball
needs, or -- when the ~0.2 s a 0.3 rad/s arm has allows it -- slide the blade across its face / turn it a
few degrees first. Everything runs under the robot's own cap (BLOCK_LIM, under 0.3 rad/s).

Safety is the rally's (unchanged): the set pose is routed and glided like rung 0's zone (the gate on
every pose, the person check every tick); every block plan is cleared by `swing.check_plan` (gate +
FAST_MARGIN on every 5 ms, joint limits, a stop from contact); while a ball is in play the stop checks
run every tick (stop word / person -> smooth stop; the live clearance watch); commands go through
`rally_play.Drive` (clamped under the robot's cap) and `Robot.servo()`. Balls faster than the rally's
`max_safe_ball_speed_ms` (the profile: "faster: the point is called off, the arm holds still") get no
move at all: the set pose's own face blocks them (the set is chosen with that in mind). `fast_push=True`
(a twin flag, off by default) lets them have the same <= 0.3 rad/s push as slower balls.

    game = BlockGame(rally)                    # rally: routine.Rally (twin or robot), predictor "spin"
    r = game.play("forehand")                  # RallyReceipt: outcome "returned" / "return_out" / ...
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from roplay.rally import ball_physics as bp
from roplay.rally import ballistics as bl
from roplay.rally.schemas import RallyPhase, RallyReceipt
from roplay.rally.swing import (OFF_CENTRE, RHOS, Limits, Segment, SwingPlan, _arc, check_plan,
                                prof_ds, prof_inv)
from roplay.robot.interface import Interrupted
from roplay.robot.safety import SafetyViolation, position_violations

log = logging.getLogger(__name__)

# Where the paddle meets the ball: inside the robot's end line, the ball rising off its bounce. Expected
# drives into the middle zone (published physics, best face, faces +-10 deg per ball): contact 5 cm
# behind the end line 73% with <= 0.3 m/s of push, 4 cm inside 83%, 9 cm inside 97% (100% at 0.5 m/s);
# still paddle 20 / 37 / 53% (docs/research/ping_pong_rally.md section 8)
BLOCK_X = -bl.TABLE_X + 0.09
BLOCK_Z = 0.30  # m over the table top: the person aims the ball through here
# contact points tried per zone (dx, dz from BLOCK_X / BLOCK_Z): where the arm's push and reach are best
# differs across the zones (the push the arm has varies 0.2-0.5 m/s over them)
POINT_OFFSETS = ((0.0, 0.0), (-0.05, 0.0), (0.05, 0.0), (0.0, -0.04), (-0.05, -0.04))
MAX_PUSH = 0.5  # m/s along the face: the most the arm gives at 0.3 rad/s (rally doc section 4.1)
BLOCK_LIM = Limits(0.28, 25.0, 600.0)  # under the robot's 0.3 rad/s (rally_play.Drive clamps at 0.98 x the cap)
RUN = 0.03  # m of blade travel along the face before contact (the push's run-up from the set pose)
FOLLOW = 0.02  # m past contact (the push's follow-through): a short stroke fits the ~0.2 s a 0.3 rad/s arm has
HOLD_MISS = 0.05  # m: a ball crossing this close to the held blade's centre meets the blade (15.5 cm square)
PUSHES = np.round(np.arange(0.0, MAX_PUSH + 1e-9, 0.05), 3)
FACE_STEP, FACE_SPAN = 5.0, 10.0  # deg: per-ball faces tried around the set face
SETTLE_S = 0.03  # a still block arrives this long before contact
LAND_X = 0.75  # aim the return about here on the person's half
BLADE_HALF_T = 0.006  # m: half the blade's thickness (the ball's centre meets the face this far + its radius out)
PRIOR_N = 32  # expected drives per zone (and contact point) for the set face
SPIN_PRIOR_MIN = 40.0  # rad/s: the narrowest spin prior the predictor gets from the expected drives
PUSH_USE = 0.95  # plan pushes up to this share of what the arm's joint speed limit gives


SET_JOINT_MARGIN = 0.05  # rad: the whole push stroke (set -> hit -> follow-through, +50% overshoot) stays
# this far inside every joint's safe range and the coupled limits. 12-05: the backhand set's follow-through
# ended on joint 2's limit (-2.0245) and the gate refused every R1 backhand push (correctly)


Y_PULLS = (0.0, 0.05, 0.10, 0.15)  # m: the contact point moved this much toward the middle when the zone's own y
# has no set whose stroke keeps SET_JOINT_MARGIN (12-06: the backhand at the rally stand, the R1 kit's one point)
_BEST_PULL = True  # no set at the zone's own y: try every pull and keep the best-scored set, not the first
# (12-06: best-of-pulls for every zone gave attack 71.1% but DeepMind 52.2% -- it re-picked the forehand,
# 13/30 -- the first pull 65.6% / 60.0%; scripts/analysis/p1_variant.py --first-pull reproduces that)


def stroke_in_limits(profile, q_hit: Dict[str, float], dq: Dict[str, float], margin: float = SET_JOINT_MARGIN) -> bool:
    """The push stroke through q_hit along dq (rad per m of blade travel), RUN back to 1.5 x FOLLOW past,
    keeps `margin` from every joint's safe range and every |a| + |b| rule (both convex: the ends suffice)."""
    for s in (-RUN, 1.5 * FOLLOW):
        q = {j: q_hit[j] + dq[j] * s for j in q_hit}
        for j, v in q.items():
            lo, hi = profile.safe_range(j)
            if not lo + margin <= v <= hi - margin:
                return False
        for rule in profile.safety_rules.sum_abs_max:
            if all(j in q for j in rule.joints) and sum(abs(q[j]) for j in rule.joints) > rule.max - margin:
                return False
    return True


def faces_around(n0: np.ndarray, span: float = FACE_SPAN, step: float = FACE_STEP) -> np.ndarray:
    """Unit normals within +-span deg (pitch / yaw) of n0, n0 first."""
    p0, y0 = math.asin(np.clip(n0[2], -1, 1)), math.atan2(n0[1], n0[0])
    out = [np.asarray(n0, float)]
    for dp in np.arange(-span, span + 1e-9, step):
        for dy in np.arange(-span, span + 1e-9, step):
            if dp == 0 and dy == 0:
                continue
            p, y = p0 + math.radians(dp), y0 + math.radians(dy)
            out.append(np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)]))
    return np.array(out)


def face_grid(pitches=range(-40, 31, 5), yaws=range(-25, 26, 5)) -> np.ndarray:
    return np.array([[math.cos(math.radians(p)) * math.cos(math.radians(y)), math.cos(math.radians(p)) * math.sin(math.radians(y)),
                      math.sin(math.radians(p))] for p in pitches for y in yaws])


def push_window(p, v, w, N: np.ndarray, prm: bp.BallParams, pushes=PUSHES) -> Tuple[np.ndarray, np.ndarray]:
    """For faces N (k, 3) and pushes (m,): (ok (k, m): the return lands on the person's half with room,
    landing x (k, m)). Spin-aware (the published rubber's grip turns topspin into a jump off the face)."""
    k, m = len(N), len(pushes)
    NN = np.repeat(N, m, 0)
    U = np.tile(pushes, k)
    V = np.repeat(np.asarray(v, float)[None], k * m, 0)
    W = np.repeat(np.asarray(w, float)[None], k * m, 0)
    V2, W2 = bp.impact(V, W, NN, prm.paddle_e0, prm.paddle_e_slope, prm, surface_v=U[:, None] * NN,
                       et0=prm.paddle_et0, et_slope=prm.paddle_et_slope)
    approaching = np.sum((V - U[:, None] * NN) * NN, 1) < 0
    ok, land = bp.landing(np.repeat(np.asarray(p, float)[None], k * m, 0), V2, W2, prm, dt=0.01, net_margin=0.03)
    ok &= approaching & (land[:, 0] >= 0.15) & (land[:, 0] <= bl.TABLE_X - 0.10) & (np.abs(land[:, 1]) <= bl.TABLE_Y - 0.10)
    return ok.reshape(k, m), land[:, 0].reshape(k, m)


def best_push(ok_row: np.ndarray, land_row: np.ndarray, pushes=PUSHES) -> Tuple[Optional[float], float]:
    """The push in the middle of the widest run of landing pushes (robust to the arm's speed error),
    nearest LAND_X among equals; (None, 0) if none lands. Returns (push, robustness score)."""
    best, score = None, -1.0
    i = 0
    while i < len(ok_row):
        if not ok_row[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(ok_row) and ok_row[j + 1]:
            j += 1
        mid = (i + j) // 2
        width = (j - i + 1) / len(ok_row)
        s = width - 0.1 * abs(float(land_row[mid]) - LAND_X)
        if s > score:
            best, score = float(pushes[mid]), s
        i = j + 1
    return best, score


def crossing(P, V, Wd, blade: np.ndarray, n: np.ndarray, off: float):
    """Where a ball path (samples P, V, W) first meets a face n whose blade centre is at `blade`: the
    sample whose centre is within `off` of the face's plane, moving toward it. (p, v, w, index) or None."""
    d = (np.asarray(P) - blade) @ n
    k = np.flatnonzero((d <= off) & (np.asarray(V)[:, 0] < 0))
    if len(k) == 0:
        return None
    i = int(k[0])
    return P[i], V[i], Wd[i], i


def choose_set_face(states: List[tuple], prm: bp.BallParams, normals: Optional[np.ndarray] = None,
                    max_push: float = MAX_PUSH) -> List[Tuple[np.ndarray, float]]:
    """Faces ranked by how many of the expected balls (p, v, w) they return with a push <= max_push
    (robust pushes count more): [(normal, share of balls)], best first."""
    N = face_grid() if normals is None else normals
    pushes = PUSHES[PUSHES <= max_push + 1e-9]
    share = np.zeros(len(N))
    robust = np.zeros(len(N))
    for p, v, w in states:
        ok, land = push_window(p, v, w, N, prm, pushes)
        for f in range(len(N)):
            u, s = best_push(ok[f], land[f], pushes)
            if u is not None:
                share[f] += 1
                robust[f] += s
    n = max(1, len(states))
    turn = np.degrees(np.arccos(np.clip(N[:, 0], -1, 1)))
    order = np.lexsort((turn, -robust, -share))
    return [(N[i], float(share[i] / n)) for i in order]


@dataclass
class ZoneSet:
    name: str
    point: np.ndarray  # contact point the person aims through (table frame)
    face: np.ndarray  # set face normal (table frame)
    q: Dict[str, float]  # arm joints of the set pose: the nominal push's start (RUN before contact)
    q_hit: Dict[str, float]  # arm joints at the nominal contact (blade at the point, face `face`)
    hit_blade: np.ndarray  # blade centre at q_hit (table frame)
    push_max: float  # m/s along the face the arm gives at q_hit (face free, no sideways blade motion)
    dq: Dict[str, float]  # the push's joint direction at q_hit (rad per m of blade travel)
    hold_blade: np.ndarray  # blade centre at the set pose (table frame): where a held paddle meets the ball
    hold_face: np.ndarray  # face normal at the set pose (the push turns it to `face` by contact)
    prior_share: float  # share of the expected drives this set returns (held, or pushed <= push_max)
    spin_prior: Optional[Tuple[float, float, float]] = None  # the predictor's (topspin, sidespin, sigma) for this zone


class BlockGame:
    """The block-the-drive game on a Rally (twin or robot). `prm`: the ball model the faces and pushes are
    chosen with (published defaults, or the robot's calibrated BallParams after stage R1)."""

    def __init__(self, rally, prm: Optional[bp.BallParams] = None, lim: Limits = BLOCK_LIM, max_push: float = MAX_PUSH,
                 prior_mix: Optional[dict] = None, seed: int = 0, fixed_face: bool = False, use_spin_prior: bool = True,
                 fast_push: bool = False, point_offsets=POINT_OFFSETS, prior_n: int = PRIOR_N):
        """fixed_face: never change the face per ball (only position / push) -- an ablation.
        use_spin_prior: centre the spin-aware predictor's spin prior on the expected attack (topspin).
        fast_push: balls over the rally's max_safe_ball_speed_ms may be pushed too (default: held still).
        point_offsets / prior_n: contact points tried per zone, expected drives per point (fewer: faster setup)."""
        from roplay.rally.sim_launcher import ATTACK

        self.rally, self.lim, self.max_push = rally, lim, max_push
        self.prm = prm or getattr(rally, "ball_prm", None) or bp.BallParams()
        self.prior_mix = prior_mix or ATTACK
        self.fixed_face, self.use_spin_prior, self.fast_push = fixed_face, use_spin_prior, fast_push
        self.sets: Dict[str, ZoneSet] = {}
        self.stats: Dict[str, int] = {}
        self.last: Optional[dict] = None  # the last plan's choice (face turn, push, kind) for logs / tests
        self._spins: List[Tuple[float, float]] = []  # (topspin, sidespin) of the expected drives
        self.seed, self.point_offsets, self.prior_n = seed, tuple(point_offsets), prior_n

    # --- before the hit: the zone's set pose --------------------------------------------------------
    def zone_point(self, zone: str, offset=(0.0, 0.0)) -> np.ndarray:
        y = float(self.rally.zones[zone][1])
        return np.array([BLOCK_X + offset[0], y, BLOCK_Z + offset[1]])

    def expected_balls(self, point: np.ndarray, n: int = PRIOR_N) -> List[tuple]:
        """Drives the robot expects into its zone (the person's attack mix, aimed with aim error at the
        point): their path after the bounce on the robot's half and launch speed, (ps, vs, ws, speed)."""
        from roplay.rally.sim_launcher import SHOT_TYPES, aim

        names = list(self.prior_mix)
        pr = np.array([self.prior_mix[k] for k in names], float)
        rng = np.random.default_rng(self.seed)  # the same drives at every contact point compared
        out = []
        for _ in range(n * 3):
            if len(out) >= n:
                break
            kind = names[int(rng.choice(len(names), p=pr / pr.sum()))]
            speeds, spin_kind, mags, _ = SHOT_TYPES[kind]
            t = point + np.array([0.0, *rng.normal(0, 0.03, 2)])
            s = aim(t, rng, speeds, spin_kind=spin_kind, spin_mag=rng.uniform(*mags), prm=self.prm)
            if s is None:
                continue
            w0 = np.zeros(3) if s.spin is None else np.asarray(s.spin, float)
            self._spins.append((float(w0 @ bp.topspin_axis(s.vel)), float(w0[2])))
            ts, ps, vs, ws, b = bp.fly(s.start, s.vel, w0, 1.6, self.prm, max_bounces=2)
            if b and ps[b[0]][0] < 0:
                e = b[1] if len(b) > 1 else len(ps)
                out.append((ps[b[0] + 1:e], vs[b[0] + 1:e], ws[b[0] + 1:e], float(np.linalg.norm(s.vel))))
        return out

    def set_for(self, zone: str) -> Optional[ZoneSet]:
        """The zone's set pose, chosen from the drives the robot expects there (spin-aware model): faces
        ranked by the upper bound (any push <= max_push at the zone point), then the reachable ones
        re-scored with what the arm really does from the set pose -- hold it still (the set pose's own
        face, RUN back) or push through the point at <= the push the arm has there. Cleared by the gate
        with the swing margin (pushes start from it). Cached per zone."""
        if zone in self.sets:
            return self.sets[zone]
        best, spins = None, []
        y0 = float(self.rally.zones[zone][1])
        for pull in Y_PULLS:  # no set at the zone's own y (its stroke runs into a joint limit): a little toward the middle
            dy = -math.copysign(pull, y0) if abs(y0) > pull else 0.0
            for offset in self.point_offsets:
                self._spins = []
                zs = self._set_at(zone, self.zone_point(zone, offset) + np.array([0.0, dy, 0.0]))
                if zs is not None and (best is None or (zs.prior_share, zs.push_max) > (best.prior_share, best.push_max)):
                    best, spins = zs, list(self._spins)
            if best is not None and (pull == 0.0 or not _BEST_PULL):  # the zone's own y has a set: keep it
                break
        self._spins = spins
        if best is None:
            log.info("[block] no set pose for zone %s", zone)
            return None
        if self._spins and self.use_spin_prior:  # the predictor's spin prior: the attack the robot asked for
            sp = np.array(self._spins)
            best.spin_prior = (float(sp[:, 0].mean()), float(sp[:, 1].mean()), float(max(SPIN_PRIOR_MIN, sp[:, 0].std() * 1.5)))
        self.sets[zone] = best
        return best

    def _set_at(self, zone: str, point: np.ndarray) -> Optional[ZoneSet]:
        """The best set pose for contact at `point` (see set_for), or None."""
        from roplay.rally.swing import FAST_MARGIN

        r = self.rally
        paths = self.expected_balls(point, self.prior_n)
        states = [st for st in (crossing(P, V, Wd, point, np.array([1.0, 0, 0]), 0.0) for P, V, Wd, _ in paths) if st is not None]
        ranked = choose_set_face([st[:3] for st in states], self.prm, max_push=self.max_push)
        seed = r.zone_q(zone) or r._q_now()
        off = bp.BallParams().radius + BLADE_HALF_T
        best = None
        tried = 0
        for n, _ in ranked[:60]:
            ok, q_hit, *_ = r.kin.solve(r.table.to_base(point - n * off), r.table.dir_to_base(n), seed, rounds=3)
            if not ok or not r.gate.pose(q_hit, FAST_MARGIN).ok:
                continue
            pd = push_dir(r.kin, r.table, q_hit, n)
            if pd is None:
                continue
            dq, sn = pd
            q_set = {j: q_hit[j] - dq[j] * RUN for j in q_hit}
            if position_violations(r.kin.profile, q_set) or not r.gate.pose(q_set, FAST_MARGIN).ok:
                continue
            if not stroke_in_limits(r.kin.profile, q_hit, dq):
                continue
            pos, R = r.kin.fk(q_set)
            zs = ZoneSet(zone, point, np.asarray(n, float), q_set, q_hit, r.table.to_table(r.kin.fk(q_hit)[0]),
                         min(self.max_push, PUSH_USE * self.lim.vel * sn), dq, r.table.to_table(pos), r.table.R @ R[:, 2], 0.0)
            zs.prior_share = float(np.mean([self._returns(zs, *path) for path in paths])) if paths else 0.0
            if best is None or zs.prior_share > best.prior_share + 1e-9:
                best = zs
            tried += 1
            if tried >= 8:
                break
        return best

    def _returns(self, zs: ZoneSet, P, V, Wd, speed: float = 0.0) -> bool:
        """Does the set return this ball path: held still, or pushed (<= zs.push_max) through the point
        (not a ball over the fast-ball limit, unless fast_push)."""
        off = BLADE_HALF_T + bp.BallParams().radius
        st = crossing(P, V, Wd, zs.hold_blade, zs.hold_face, off)
        if st is not None and push_window(*st[:3], zs.hold_face[None], self.prm, np.zeros(1))[0][0, 0]:
            return True
        if speed > self.rally.cfg.max_safe_ball_speed_ms and not self.fast_push:
            return False
        st = crossing(P, V, Wd, zs.hit_blade, zs.face, off)
        if st is None:
            return False
        ok, _ = push_window(*st[:3], zs.face[None], self.prm, PUSHES[PUSHES <= zs.push_max + 1e-9])
        return bool(ok.any())

    # --- after the hit: this ball's block ----------------------------------------------------------
    def _note(self, why: str) -> None:
        self.stats[why] = self.stats.get(why, 0) + 1

    def plan(self, rally, ekf, now: float, lim: Limits, lag: float, bounced: bool = False,
             q0: Optional[Dict[str, float]] = None):
        """rally_play's planner hook (plan_swing's signature): what to do with the tracked ball, from the
        set pose, by the spin-aware contact model on its predicted path:
        1. hold: the still paddle returns it -> no motion (None, "holding ...");
        2. push: the set's short push through the zone point at the speed this ball needs (<= the arm's
           push there), the blade slid across its face / the face turned a few degrees if the time allows;
        3. a still block with the blade slid / the face turned, stopped before contact.
        Small moves are solved for the least max-joint travel (`nudge`); a plan that would not start
        moving before the next frame waits for it (a firmer prediction). Returns (SwingPlan, "") or
        (None, why)."""
        zs = self.sets.get(rally.called)
        if zs is None:
            return None, "no set pose"
        q0 = dict(q0) if q0 is not None else rally._q_cmd()
        kin, table = rally.kin, rally.table
        ts, ps, vs, bounces = ekf.path(1.0)
        spins = getattr(ekf, "path_spin", None)
        W = spins if spins is not None and len(spins) == len(ps) else np.zeros_like(vs)
        if not bounced:
            if not bounces or ps[bounces[0]][0] > 0:
                return None, "no bounce on our half predicted"
            first = bounces[0] + 1
        else:
            first = 0
        P, V, Wd, T = ps[first:], vs[first:], W[first:], ekf.t + ts[first:]
        fast = getattr(rally, "ball_peak", 0.0) > rally.cfg.max_safe_ball_speed_ms
        if fast and not self.fast_push:
            self._note("fast ball: held still")
            return None, f"fast ball (> {rally.cfg.max_safe_ball_speed_ms} m/s): holding still"
        push_max = zs.push_max
        pushes = PUSHES[PUSHES <= push_max + 1e-9]
        t_go = now + lag
        off = BLADE_HALF_T + bp.BallParams().radius
        at_set = _arc(q0, zs.q) < 1e-3
        if at_set:
            b_hold, n_hold = zs.hold_blade, zs.hold_face
        else:
            pos, R = kin.fk(q0)
            b_hold, n_hold = table.to_table(pos), table.R @ R[:, 2]

        def miss(p, n, blade):
            d = p - n * off - blade
            return float(np.linalg.norm(d - np.dot(d, n) * n))

        # 1. hold
        st = crossing(P, V, Wd, b_hold, n_hold, off)
        if st is not None and miss(st[0], n_hold, b_hold) < HOLD_MISS and \
                push_window(st[0], st[1], st[2], n_hold[None], self.prm, np.zeros(1))[0][0, 0]:
            self._note("hold")
            return None, "holding: the still paddle returns it"
        faces = zs.face[None] if self.fixed_face else faces_around(zs.face)
        cands = []
        for mode in (("push", "still") if len(pushes) > 1 and at_set else ("still",)):
            for n in (faces if mode == "push" else ([n_hold] + list(faces[1:]) if not self.fixed_face else [n_hold])):
                n = np.asarray(n, float)
                plane = zs.hit_blade if mode == "push" else b_hold
                st = crossing(P, V, Wd, plane, n, off)
                if st is None:
                    continue
                p, v, w, i = st
                t_c = float(T[i])
                if t_c - now < 0.06 or p[2] < 0.12:
                    continue
                if mode == "push":
                    ok, land = push_window(p, v, w, n[None], self.prm, pushes)
                    u, sc = best_push(ok[0], land[0], pushes)
                    if u is None or u <= 0.02:
                        continue
                else:
                    ok, land = push_window(p, v, w, n[None], self.prm, np.zeros(1))
                    if not ok[0, 0]:
                        continue
                    u, sc = 0.0, 0.5
                ref_n = zs.face if mode == "push" else n_hold
                turn = float(np.degrees(np.arccos(np.clip(n @ ref_n, -1, 1))))
                m = miss(p, n, plane)
                simple = mode == "push" and turn < 0.1 and m < OFF_CENTRE  # the set's own push, no re-aim
                cands.append((sc - 0.01 * turn - 1.0 * max(0.0, m - OFF_CENTRE) + (0.3 if simple else 0.0),
                              mode, n, u, p, t_c, ok[0], land[0], turn, simple))
        if not cands:
            self._note("no face / push lands it")
            return None, "no push or still block near the set one lands it"
        cands.sort(key=lambda c: -c[0])
        why = "no block pose"
        for score, mode, n, u, p, t_c, ok_row, land_row, turn, simple in cands[:6]:
            plane = zs.hit_blade if mode == "push" else b_hold
            aim = p - n * off  # the blade centre for a centred contact, slid across the face toward the blade
            dd = (plane - aim) - np.dot(plane - aim, n) * n
            dn = float(np.linalg.norm(dd))
            if dn > 1e-6:
                aim = aim + dd / dn * min(dn, OFF_CENTRE)
            if simple:
                q_hit = zs.q_hit
            else:
                q_hit = nudge(kin, table, zs.q_hit if mode == "push" else q0, aim, n)
            if q_hit is None:
                why = "block pose out of reach"
                self._note(why)
                continue
            plan = None
            if mode == "still":
                plan = _time_still(q0, q_hit, p, n, t_c, t_go, lim)
            else:
                pd = (zs.dq, None) if simple else push_dir(kin, table, q_hit, n)
                if pd is not None:
                    dq = pd[0]
                    sn = 1.0 / max(abs(x) for x in dq.values())
                    usable = ok_row & (pushes <= PUSH_USE * lim.vel * sn + 1e-9)
                    u2, _ = best_push(usable, land_row, pushes)
                    if u2 is not None and u2 > 0.02:
                        plan = _time_push(q0, q_hit, dq, sn, u2, p, n, t_c, t_go, lim, usable)
            if plan is None:
                why = f"not enough time for a {mode} block ({(t_c - t_go) * 1000:.0f} ms left)"
                self._note("not enough time: " + mode + ("" if simple else " re-aimed"))
                continue
            if plan.t_start > t_go + WAIT_S and not bounced:
                self._note("waiting for a firmer prediction")
                return None, "waiting for a firmer prediction"
            g = check_plan(plan, rally, lim)
            if not g.ok:
                why = g.detail
                self._note("gate: " + g.reason)
                continue
            self._note("planned " + plan.kind + ("" if simple else " re-aimed"))
            self.last = {"turn_deg": round(turn, 1), "push": round(plan.push, 2), "kind": plan.kind, "fast": fast,
                         "re_aimed": not simple}
            return plan, ""
        return None, why

    # --- a point ----------------------------------------------------------------------------------
    def play(self, zone: str) -> RallyReceipt:
        """Call `zone`, set the paddle, block the person's drive, judge the return."""
        from roplay.rally.rally_play import Drive, _one_ball, _Stop, can_swing

        r = self.rally
        r.called = zone
        r.points += 1
        if zone not in r.zones:
            return r._receipt("aborted", "out_of_reach", zone, notes=f"no zone {zone!r}; zones: {', '.join(r.zones)}")
        why = can_swing(r, self.lim)  # the block's limits must sit under the robot's own cap
        if why:
            return r._receipt("aborted", "robot_refused", zone, notes=why)
        p = r._person()
        if not p.ok:
            return r._receipt("aborted", "person_in_reach", zone, notes=p.detail)
        zs = self.set_for(zone)
        if zs is None:
            return r._receipt("aborted", "out_of_reach", zone, notes="the arm can't set a block face in that zone")
        legs, bad = r.route(zs.q, zone)
        if legs is None:
            return r._receipt("aborted", bad.reason, zone, notes=bad.detail)
        prev_reflex = getattr(r.robot, "reflex", None)
        prev_planner, prev_target, prev_prior = getattr(r, "planner", None), r.target, getattr(r, "spin_prior", None)
        r.target = zs.point
        r.spin_prior = zs.spin_prior
        try:
            r.robot.reflex = r.reflex  # the glide: rung 0's stop-word reflex, held by Robot.servo
            r._set(RallyPhase.SETTING)
            r.glide(legs)
            r.robot.reflex = None  # in play the stop checks run every tick (smooth stop, rally_play)
            r.planner = self.plan
            drive = Drive(r)
            r._set(RallyPhase.READY)
            outcome, notes, _, peak = _one_ball(r, self.lim, drive, True)
            r._set(RallyPhase.POST)
            r._hold_ticks(r._q_cmd(), r.cfg.post_contact_hold_s)
            if outcome == "aborted":
                return r._receipt("aborted", notes[0], zone, peak, notes=notes[1])
            return r._receipt(outcome, "none", zone, peak, notes=notes, hits=int(outcome == "returned"))
        except Interrupted as e:
            r._set(RallyPhase.ABORTING)
            reason = "person_in_reach" if "person" in e.reason else "voice_stop_word"
            return r._receipt("aborted", reason, zone, notes=f"held where it was: {e.reason}")
        except _Stop as e:
            return r._receipt("aborted", e.reason, zone, notes=e.why)
        except SafetyViolation as e:
            r._set(RallyPhase.ABORTING)
            return r._receipt("aborted", "robot_refused", zone, notes=str(e))
        finally:
            r.robot.end_servo()
            r.robot.reflex = prev_reflex
            r.planner, r.target, r.spin_prior = prev_planner, prev_target, prev_prior
            r._set(RallyPhase.INTERMISSION)


WAIT_S = 1.0 / 30.0  # a plan that starts later than the next frame waits for it (a firmer prediction)


def task_jacobian(kin, table, q: Dict[str, float], eps: float = 1e-4) -> Tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    """(blade centre (3), face normal (3), joint names): d/dq in the table frame, central differences;
    plus the blade's position / normal at q."""
    names = list(q)
    pos, R = kin.fk(q)
    p0, n0 = table.to_table(pos), table.R @ R[:, 2]
    Jp, Jn = np.zeros((3, len(names))), np.zeros((3, len(names)))
    for i, j in enumerate(names):
        a, b = dict(q), dict(q)
        a[j] += eps
        b[j] -= eps
        pa, Ra = kin.fk(a)
        pb, Rb = kin.fk(b)
        Jp[:, i] = table.R @ (pa - pb) / (2 * eps)
        Jn[:, i] = table.R @ (Ra[:, 2] - Rb[:, 2]) / (2 * eps)
    return Jp, Jn, np.stack([p0, n0]), names


def _perp_basis(n: np.ndarray) -> np.ndarray:
    a = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    return np.stack([e1, np.cross(n, e1)])


def nudge(kin, table, q0: Dict[str, float], p_target: np.ndarray, n_target: np.ndarray, iters: int = 4,
          pos_tol: float = 0.004, ang_tol_deg: float = 1.0) -> Optional[Dict[str, float]]:
    """A small move of the blade to p_target with its face along n_target (table frame) with the least
    max-joint travel: linear programs on the blade's Jacobian (minimise t, |dq_i| <= t), a few Newton
    steps, inside the joints' safe range. None if it doesn't converge (not a small move)."""
    from scipy.optimize import linprog

    from roplay.robot.safety import position_violations

    prof = kin.profile
    q = dict(q0)
    for _ in range(iters):
        Jp, Jn, (p, nn), names = task_jacobian(kin, table, q)
        ep = np.asarray(p_target, float) - p
        E = _perp_basis(nn)
        en = E @ (np.asarray(n_target, float) / np.linalg.norm(n_target) - nn)
        ang = math.degrees(math.asin(min(1.0, float(np.linalg.norm(np.cross(nn, n_target))))))
        if np.linalg.norm(ep) < pos_tol and ang < ang_tol_deg:
            return q if not position_violations(prof, q) else None
        k = len(names)
        A = np.vstack([Jp, E @ Jn])
        A_eq = np.hstack([A, np.zeros((5, 1))])
        b_eq = np.concatenate([ep, en])
        A_ub = np.vstack([np.hstack([np.eye(k), -np.ones((k, 1))]), np.hstack([-np.eye(k), -np.ones((k, 1))])])
        lo = [prof.safe_range(j)[0] - q[j] for j in names]
        hi = [prof.safe_range(j)[1] - q[j] for j in names]
        c = np.zeros(k + 1)
        c[-1] = 1.0
        res = linprog(c, A_ub=A_ub, b_ub=np.zeros(2 * k), A_eq=A_eq, b_eq=b_eq,
                      bounds=list(zip(lo, hi)) + [(0, None)], method="highs")
        if not res.success or res.x[-1] > 0.4:
            return None
        q = {j: q[j] + float(res.x[i]) for i, j in enumerate(names)}
    Jp, Jn, (p, nn), names = task_jacobian(kin, table, q)
    ang = math.degrees(math.asin(min(1.0, float(np.linalg.norm(np.cross(nn, n_target))))))
    if np.linalg.norm(np.asarray(p_target) - p) < pos_tol and ang < ang_tol_deg and not position_violations(prof, q):
        return q
    return None


def push_dir(kin, table, q: Dict[str, float], n: np.ndarray) -> Optional[Tuple[Dict[str, float], float]]:
    """The fastest push along n under a per-joint cap, the blade moving along n only (no sideways rub on
    the ball; the face may turn a few degrees over the stroke): the linear program max s, J_p dq = s n,
    |dq_i| <= 1. Returns (dq / s: rad per m of blade travel, s: m/s of blade per rad/s of the cap) or
    None. At the zone poses s is ~1.0-1.2 (0.28-0.33 m/s at 0.28 rad/s); letting the blade also slide
    across the face gives ~0.45 (rally doc section 4.1's number), holding the face too only ~0.1."""
    from scipy.optimize import linprog

    Jp, Jn, (p, nn), names = task_jacobian(kin, table, q)
    k = len(names)
    A_eq = np.hstack([Jp, -np.asarray(n, float)[:, None]])
    c = np.zeros(k + 1)
    c[-1] = -1.0
    res = linprog(c, A_eq=A_eq, b_eq=np.zeros(3), bounds=[(-1, 1)] * k + [(0, None)], method="highs")
    if not res.success or res.x[-1] < 1e-3:
        return None
    s = float(res.x[-1])
    return {j: float(res.x[i]) / s for i, j in enumerate(names)}, s


def _time_still(q0, q_hit, p, n, t_c, t_go, lim: Limits) -> Optional[SwingPlan]:
    """A still block: rest to rest to the block pose, there SETTLE_S before contact."""
    a1 = _arc(q0, q_hit)
    T = max(0.10, lim.min_time(a1)) if a1 > 1e-6 else 0.0
    t_latest = t_c - SETTLE_S - T  # start as late as allowed (the prediction firms up meanwhile)
    if t_latest < t_go:
        return None
    t0 = max(t_go, t_latest)
    nodes = [q0, q_hit] if a1 > 1e-6 else [q0, dict(q0)]
    return SwingPlan(t_c, p, n, 0.0, np.zeros(2), [Segment(t0, t0 + max(T, 1e-3), nodes)], "block_still")


def _time_push(q0, q_hit, dq, sn, u, p, n, t_c, t_go, lim: Limits, ok_row) -> Optional[SwingPlan]:
    """A push: one sweep q0 -> pre -> hit -> post (pre / post RUN / FOLLOW along the push direction dq
    through the block pose), started so the blade passes `hit` at t_c moving at ~u along the face (a
    later start = faster). The realised push must still land (ok_row over PUSHES)."""
    q_pre = {j: q_hit[j] - dq[j] * RUN for j in q_hit}
    q_post = {j: q_hit[j] + dq[j] * FOLLOW for j in q_hit}
    nodes = [q_pre, q_hit, q_post] if _arc(q0, q_pre) < 1e-3 else [q0, q_pre, q_hit, q_post]
    nodes[0] = dict(q0)
    seg = Segment(0.0, 1.0, nodes)
    A = float(seg.cum[-1])
    at_hit = float(seg.cum[-2])
    dmax = max(abs(x) for x in dq.values())  # rad per m: the chord pre -> hit is RUN * dmax rad long
    for rho in RHOS:
        uc = prof_inv(at_hit / A, rho)
        k = A * prof_ds(uc, rho) / dmax  # blade speed along n at contact = k / T
        T_min = lim.min_time(seg.slope, rho) * 1.02
        T = max(k / max(u, 1e-6), T_min)  # u, or as near as this profile gets
        t0 = t_c - uc * T
        if t0 < t_go:  # not enough time for that sweep: start now, sweep faster
            T = (t_c - t_go) / max(uc, 1e-6)
            t0 = t_go
            if T < T_min:
                continue
        v_c = k / T
        j = int(round(v_c / 0.05))
        if j >= len(ok_row) or not ok_row[j]:
            continue  # the push it would really make doesn't land
        return SwingPlan(t_c, p, n, float(v_c), np.zeros(2), [Segment(t0, t0 + T, nodes, rho)], "block_push")
    return None
