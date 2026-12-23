"""Human-shaped strokes for the low-cap planner (run 3 stage 5): the backswing and the follow-through lean toward
a human stroke's directions instead of the straight line through the push.

The straight low-cap stroke (roplay.rally.lowcap) waits at a backswing pose on the line of the push (x1 - dq Tr/2,
joint space), ramps to the push speed, cruises through contact and stops further along that line. A player's
racket instead comes from behind and below and leaves forward and up (the brush that gives topspin and the look
of a stroke).

At a low cap the straight line is nearly the only cheap way to move the blade: the push direction drives every
joint at the cap ("vertex" direction), so it moves the blade ~2.2 m per rad of max-joint travel; holding the
face while moving it any other way costs ~7x that, and even position-only ~1.5x -- more than the ramp's 25%
speed headroom (plan_use 0.8). So the shaped poses are chosen *inside the limits*: the quintic ramp from rest
at the backswing pose xs into the cruise (x1, dq) is linear in xs, so

    backswing:  max  d_back . Jp (xs - xh)  -  w |the blade's travel off that direction|_1
                s.t. every joint's ramp velocity <= vel and acceleration <= acc at 24 samples, |xs - xh|_inf <= B,
                     the blade (linearised) >= min_clear over the table top

(a linear program; the straight pose is always feasible: it is the fallback's own). The follow-through is the
same on the stop quintic from (x2, dq) to rest at xf. Jp: the blade's position Jacobian at the contact pose
(lowcap's own); the face may turn on the way, as on the straight stroke. Contact pose and push are unchanged:
the return is the one the planner screened.

Directions (stroke frame: e1 = the return's way out, horizontal; e2 = e3 x e1; e3 = up): the procedural hitter's
median right-handed wrist path at -0.12 / +0.12 s (scripts/analysis/stroke_shapes.py, ours: usable for a shipped
planner); checked -- not taken -- against OpenTTGames lifted strokes (CC BY-NC-SA, eval only) in the e1-e3 plane
their side camera resolves: back -0.81/-0.59 (real) vs -0.84/-0.55, follow +0.77/+0.64 vs +0.72/+0.70. The
lateral part is 0 (the procedural one is ~0; the real one can't be measured from the side).

Fallbacks: no LP solution, a pose the gate or the body rule refuses, a ramp / stop over the limits (checked again
on the built quintic), or a plan check_plan refuses -> the straight stroke for that choice (LowCapStroke._plan).
Nothing here bypasses check_plan.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

# (e1, e2, e3) unit directions of the racket hand from contact; scripts/analysis/stroke_shapes.py, synthetic
HUMAN_SHAPES: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = {
    "fh": ((-0.835, 0.0, -0.550), (0.718, 0.0, 0.696)),
    "bh": ((-0.861, 0.0, -0.508), (0.693, 0.0, 0.721)),
}
_S = np.linspace(0.0, 1.0, 24)


def stroke_frame(p_ball: np.ndarray, land: np.ndarray) -> np.ndarray:
    """Rows e1 (contact -> landing, horizontal), e2 (left of e1), e3 (up), table frame."""
    e1 = np.array([land[0] - p_ball[0], land[1] - p_ball[1], 0.0])
    n = np.linalg.norm(e1)
    e1 = e1 / n if n > 1e-6 else np.array([1.0, 0.0, 0.0])
    e3 = np.array([0.0, 0.0, 1.0])
    return np.stack([e1, np.cross(e3, e1), e3])


def _ramp_basis(T: float):
    """Velocity / acceleration of the rest -> (x1, v1) quintic as  vel = A_v (x1 - xs) + B_v v1  per sample
    (and the same for acc): h_p = 10s^3 - 15s^4 + 6s^5 (position), h_v = T(-4s^3 + 7s^4 - 3s^5) (end velocity)."""
    s = _S
    hp1, hp2 = (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4) / T, (60 * s - 180 * s ** 2 + 120 * s ** 3) / T ** 2
    hv1, hv2 = (-12 * s ** 2 + 28 * s ** 3 - 15 * s ** 4), (-24 * s + 84 * s ** 2 - 60 * s ** 3) / T
    return hp1, hv1, hp2, hv2


def _stop_basis(T: float):
    """The (x2, v2) -> rest quintic: vel = (xf - x2) h_p' + v2 g_v'; g_v = T(s - 6s^3 + 8s^4 - 3s^5)."""
    s = _S
    hp1, hp2 = (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4) / T, (60 * s - 180 * s ** 2 + 120 * s ** 3) / T ** 2
    gv1, gv2 = (1 - 18 * s ** 2 + 32 * s ** 3 - 15 * s ** 4), (-36 * s + 96 * s ** 2 - 60 * s ** 3) / T
    return hp1, gv1, hp2, gv2


@dataclass
class StrokeShape:
    shapes: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = field(default_factory=lambda: dict(HUMAN_SHAPES))
    travel: float = 2.0  # the shaped pose's max-joint distance from contact, x the straight pose's
    off_axis: float = 0.5  # LP weight on the blade's travel off the human direction
    use: float = 0.98  # share of the limits the LP may plan to (the built quintic is checked at 1.0)
    min_clear: float = 0.06  # m: the blade over the table top's footprint at the shaped poses
    stats: Dict[str, int] = field(default_factory=dict)

    def _note(self, k: str) -> None:
        self.stats[k] = self.stats.get(k, 0) + 1

    def kind(self, lc, ch) -> str:
        """Forehand / backhand for the robot's (right) arm: the blade on its own side of the shoulder or across."""
        sh = np.asarray(lc.rally.gate.shoulder_table, float)
        return "fh" if ch.p_ball[1] - sh[1] <= 0.02 else "bh"  # the robot faces +x: its right is -y

    def _lp(self, lc, ch, xh, d, B, rows_v, rows_a, lim):
        """max d.Jp dq - w |E_perp Jp dq|_1 s.t. rows_v dq <= b_v, rows_a dq <= b_a (both sides), |dq| <= B, the
        blade's height. rows_*: (A (k), b (k, n)) meaning  A[k] * dq_j + b[k, j]  per joint j."""
        from scipy.optimize import linprog

        from roplay.rally.lowcap import BLADE_OFF

        r = lc.rally
        n_j = len(xh)
        Jp = lc._jac(ch.q_hit)
        E = stroke_frame(ch.p_ball, ch.land)
        perp = [e for e in E if abs(float(e @ d)) < 0.999]
        perp = np.array([e - (e @ d) * d for e in perp])
        perp = perp / np.linalg.norm(perp, axis=1, keepdims=True)
        perp = perp[:2]
        # variables: dq (n), s (2): |perp_i . Jp dq| <= s_i
        c = np.concatenate([-(d @ Jp), self.off_axis * np.ones(len(perp))])
        A, b = [], []
        for (Ak, bk), cap in ((rows_v, lim.vel * self.use), (rows_a, lim.acc * self.use)):
            for k in range(len(Ak)):
                for j in range(n_j):
                    for sg in (1.0, -1.0):
                        row = np.zeros(n_j + len(perp))
                        row[j] = sg * Ak[k]
                        A.append(row)
                        b.append(cap - sg * bk[k, j])
        for i, e in enumerate(perp):
            for sg in (1.0, -1.0):
                row = np.zeros(n_j + len(perp))
                row[:n_j] = sg * (e @ Jp)
                row[n_j + i] = -1.0
                A.append(row)
                b.append(0.0)
        blade = ch.p_ball - r.swing_lib.normals[ch.face] * BLADE_OFF - (0.0 if getattr(ch, "off", None) is None else ch.off)
        from roplay.rally import ballistics as bl

        if abs(blade[0]) < bl.TABLE_X + 0.1 and abs(blade[1]) < bl.TABLE_Y + 0.1:  # over the table: keep it up
            row = np.zeros(n_j + len(perp))
            row[:n_j] = -Jp[2]
            A.append(row)
            b.append(blade[2] - self.min_clear)
        res = linprog(c, A_ub=np.array(A), b_ub=np.array(b), bounds=[(-B, B)] * n_j + [(0, None)] * len(perp), method="highs")
        if not res.success:
            return None
        return np.asarray(res.x[:n_j])

    def _check(self, lc, x) -> bool:
        from roplay.rally.swing import SWING_BODY_GAP

        r = lc.rally
        q = dict(zip(r.names, x.tolist()))
        if not r.gate.pose(q).ok:
            self._note("gate")
            return False
        if hasattr(r, "body_gap") and r.body_gap(q) < SWING_BODY_GAP:
            self._note("body")
            return False
        return True

    def backswing(self, lc, ch, xh: np.ndarray, x1: np.ndarray, Tr: float, lim, x_pre: np.ndarray) -> Optional[np.ndarray]:
        """The rest pose the ramp (Tr) into the cruise starts from (xs = xh + dq_s)."""
        d = np.asarray(self.shapes[self.kind(lc, ch)][0], float) @ stroke_frame(ch.p_ball, ch.land)
        hp1, hv1, hp2, hv2 = _ramp_basis(Tr)
        # vel_j = hp1 (x1_j - xh_j - dq_j) + hv1 v1_j = -hp1 dq_j + [hp1 (x1 - xh) + hv1 v1]_j
        base_v = hp1[:, None] * (x1 - xh)[None] + hv1[:, None] * ch.dq[None]
        base_a = hp2[:, None] * (x1 - xh)[None] + hv2[:, None] * ch.dq[None]
        B = self.travel * float(np.abs(x_pre - xh).max())
        dq = self._lp(lc, ch, xh, d, B, (-hp1, base_v), (-hp2, base_a), lim)
        if dq is None:
            self._note("no LP")
            return None
        xs = xh + dq
        return xs if self._check(lc, xs) else None

    def follow(self, lc, ch, xh: np.ndarray, x2: np.ndarray, Ts: float, lim, x_end: np.ndarray) -> Optional[np.ndarray]:
        """The rest pose the stop (Ts) from (x2, dq) ends at (xf = xh + dq_f)."""
        d = np.asarray(self.shapes[self.kind(lc, ch)][1], float) @ stroke_frame(ch.p_ball, ch.land)
        hp1, gv1, hp2, gv2 = _stop_basis(Ts)
        base_v = hp1[:, None] * (xh - x2)[None] + gv1[:, None] * ch.dq[None]
        base_a = hp2[:, None] * (xh - x2)[None] + gv2[:, None] * ch.dq[None]
        B = self.travel * float(np.abs(x_end - xh).max())
        dq = self._lp(lc, ch, xh, d, B, (hp1, base_v), (hp2, base_a), lim)
        if dq is None:
            self._note("no LP")
            return None
        xf = xh + dq
        return xf if self._check(lc, xf) else None


def blade_dirs(lc, plan, ch, dt: float = 0.12) -> Dict[str, list]:
    """Where the blade is dt before / after contact on a plan, from the contact point, in the stroke frame (the
    human measure of scripts/analysis/stroke_shapes.py), and the angles to the human directions (deg)."""
    r = lc.rally
    E = stroke_frame(ch.p_ball, ch.land)
    out = {}
    pc = r.table.to_table(r.kin.fk(plan.at(plan.t_contact, r.names))[0])
    for key, t, which in (("back", plan.t_contact - dt, 0), ("follow", plan.t_contact + dt, 1)):
        p = r.table.to_table(r.kin.fk(plan.at(t, r.names))[0])
        v = E @ (p - pc)
        h = np.asarray(HUMAN_SHAPES["fh" if ch.p_ball[1] - float(r.gate.shoulder_table[1]) <= 0.02 else "bh"][which], float)
        nv = float(np.linalg.norm(v))
        out[key] = v.round(4).tolist()
        out[key + "_deg"] = round(float(np.degrees(np.arccos(np.clip(v @ h / max(nv, 1e-9), -1, 1)))), 1) if nv > 1e-4 else None
    return out
