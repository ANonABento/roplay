"""What a joint-speed cap allows at the paddle, and which incoming balls it can return (twin model).

Two questions, answered on the twin's arm (PaddleKin: the vendor model, the rally's mount) and the
spin-aware ball model (roplay.rally.ball_physics):

1. **Paddle speed envelope.** With every arm joint at |qdot_i| <= cap, the fastest the blade centre can
   move is max ||J s|| cap over the sign vectors s (a box maps to a zonotope; its farthest point is a
   vertex), and along a face normal n it is cap * sum_i |n . J_i|. Everything else in the stack (the
   planner's `lever`, acceleration, jerk, tracking lag) only lowers it.
2. **Returnability.** For an incoming ball, the least paddle push (m/s along the face normal) that lands
   it on the person's half, over every contact point the arm reaches along the ball's path and every
   library face; then the cap that push needs at that pose, and the cap the move from the ready pose
   needs in the time left (react: commit `commit_s` after the person's hit; preset: the paddle is
   already where the ball comes -- the zone game, the person aiming at it -- so only the push counts). A ball is returnable at cap c when both fit. Upper bound: perfect
   prediction, perfect tracking, no acceleration / jerk limit beyond `acc`.

    rep = CapStudy(rally, lib, q_ready).run(shots, caps=(0.3, 0.6, 1.0, 1.5, 2.0, 2.5))
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from roplay.rally import ball_physics as bp

PUSHES = np.round(np.arange(0.0, 3.51, 0.05), 3)


def jacobian(kin, table, q: Dict[str, float], eps: float = 1e-4) -> np.ndarray:
    """(3, n_joints) d(blade centre, table frame) / d(arm joints) at q (central differences)."""
    names = list(kin.joints) if hasattr(kin, "joints") else list(q)
    names = [j for j in names if j in q]
    J = np.zeros((3, len(names)))
    for i, j in enumerate(names):
        a, b = dict(q), dict(q)
        a[j] += eps
        b[j] -= eps
        J[:, i] = table.R @ (kin.fk(a)[0] - kin.fk(b)[0]) / (2 * eps)
    return J


_SIGNS: Dict[int, np.ndarray] = {}


def max_speed(J: np.ndarray, cap: float) -> float:
    """Fastest blade speed (m/s) in any direction with every joint under cap (a zonotope vertex)."""
    n = J.shape[1]
    if n not in _SIGNS:
        _SIGNS[n] = np.array(list(itertools.product((-1.0, 1.0), repeat=n)))
    return float(np.linalg.norm(J @ _SIGNS[n].T, axis=0).max() * cap)


def speed_along(J: np.ndarray, n: np.ndarray, cap: float) -> float:
    """Fastest blade speed along unit direction n with every joint under cap."""
    return float(cap * np.abs(np.asarray(n, float) @ J).sum())


def single_joint_speed(J: np.ndarray, cap: float) -> float:
    """Fastest blade speed moving one joint at the cap (the lever of the best joint)."""
    return float(np.linalg.norm(J, axis=0).max() * cap)


def min_push(p, v, w, normals: np.ndarray, prm: bp.BallParams, pushes=PUSHES, net_margin: float = 0.03):
    """Least push (m/s along the face normal) that lands the ball in, per face: (n_faces,) with inf where
    no push up to pushes[-1] does."""
    out = np.full(len(normals), np.inf)
    for u in pushes:
        todo = ~np.isfinite(out)
        if not todo.any():
            break
        N = normals[todo]
        V2, W2 = bp.paddle_hit(np.repeat(np.asarray(v, float)[None], len(N), 0),
                               np.repeat(np.asarray(w, float)[None], len(N), 0), N, u, prm)
        approaching = np.sum((np.asarray(v, float)[None] - u * N) * N, 1) < 0  # the face meets the ball
        ok, _ = bp.landing(np.repeat(np.asarray(p, float)[None], len(N), 0), V2, W2, prm, net_margin=net_margin)
        idx = np.flatnonzero(todo)[ok & approaching]
        out[idx] = u
    return out


def move_cap(dist_rad: float, t_avail: float, acc: float) -> float:
    """The cap a rest-to-rest move of dist_rad needs to finish in t_avail with acceleration acc (trapezoid)."""
    if dist_rad <= 1e-9:
        return 0.0
    if t_avail <= 0:
        return math.inf
    if t_avail**2 * acc < 4 * dist_rad:  # can't even make it with a triangle
        return math.inf
    # d = c t - c^2 / acc  ->  c = (acc t - sqrt(acc^2 t^2 - 4 acc d)) / 2
    return float((acc * t_avail - math.sqrt(acc**2 * t_avail**2 - 4 * acc * dist_rad)) / 2)


@dataclass
class BallVerdict:
    kind: str
    speed: float  # person's launch speed, m/s
    spin: float  # |w|, rad/s
    target_y: float
    contact_speed: float = math.nan  # ball speed at the best contact, m/s
    push: float = math.inf  # least push at the best contact, m/s
    cap_push: float = math.inf  # cap the push at the react choice needs at that pose
    cap_react: float = math.inf  # max(cap_push, cap for the move in time) reacting from the ready pose
    cap_preset: float = math.inf  # the paddle already waits where the ball comes (zone game, the person aims
    # at it): only the push's cap, at the best contact point
    reachable: bool = False
    dead_block: bool = False  # a still paddle (some face) lands it


@dataclass
class CapStudy:
    rally: object
    lib: object  # SwingLibrary (reach + arm poses over the window)
    q_ready: Dict[str, float]
    prm: bp.BallParams = field(default_factory=bp.BallParams)
    commit_s: float = 0.27  # react: arm starts this long after the person's hit (3 frames at 30 Hz + 50 ms
    # pipeline + 50 ms plan + 70 ms arm lag -- docs/research/ping_pong.md sections 8-12)
    acc: float = 25.0  # rad/s^2 (the twin's swing limit)
    sample_dt: float = 0.016

    def __post_init__(self):
        self._J: Dict[tuple, np.ndarray] = {}
        self.names = list(self.lib.names)
        self.ready_blade = self.rally.table.to_table(self.rally.kin.fk(self.q_ready)[0])

    def _jac(self, q: Dict[str, float]) -> np.ndarray:
        key = tuple(np.round([q[j] for j in self.names], 3))
        if key not in self._J:
            self._J[key] = jacobian(self.rally.kin, self.rally.table, q)
        return self._J[key]

    def envelope(self, qs: Sequence[Dict[str, float]], caps: Sequence[float]) -> Dict[str, list]:
        """Blade speed at each cap over poses: max any direction, along +x, along each pose's face normal,
        and the single best joint -- as (median, max) per cap."""
        rows = {"any": [], "x": [], "normal": [], "one_joint": []}
        for q in qs:
            J = self._jac(q)
            n = self.rally.table.R @ self.rally.kin.fk(q)[1][:, 2]
            rows["any"].append(max_speed(J, 1.0))
            rows["x"].append(speed_along(J, [1.0, 0, 0], 1.0))
            rows["normal"].append(speed_along(J, n, 1.0))
            rows["one_joint"].append(single_joint_speed(J, 1.0))
        return {k: [(c, round(float(np.median(v)) * c, 3), round(float(np.max(v)) * c, 3)) for c in caps]
                for k, v in rows.items()}

    def verdict(self, shot, kind: str) -> BallVerdict:
        prm, lib, table = self.prm, self.lib, self.rally.table
        w = np.zeros(3) if shot.spin is None else np.asarray(shot.spin, float)
        ts, ps, vs, ws, bounces = bp.fly(shot.start, shot.vel, w, 1.6, prm, max_bounces=2)
        tgt_y = float(shot.target[1]) if shot.target is not None else math.nan
        out = BallVerdict(kind, float(np.linalg.norm(shot.vel)), float(np.linalg.norm(w)), tgt_y)
        if not bounces or ps[bounces[0]][0] > 0:
            return out
        end = bounces[1] if len(bounces) > 1 else len(ts)
        step = max(1, int(round(self.sample_dt / (ts[1] - ts[0]))))
        best_react, best_push = None, None
        for i in range(bounces[0] + 1, end, step):
            p, v, wi, t = ps[i], vs[i], ws[i], float(ts[i])
            if v[0] >= 0 or p[2] < 0.10:
                continue
            fs = [f for f in range(len(lib.normals)) if lib.lookup(p, lib.normals[f]) is not None]
            if not fs:
                continue
            out.reachable = True
            need = min_push(p, v, wi, lib.normals[fs], prm)
            if np.isfinite(need).any() and np.min(need) == 0:
                out.dead_block = True
            for f, u in zip(fs, need):
                if not np.isfinite(u):
                    continue
                q = lib.lookup(p, lib.normals[f])
                J = self._jac(q)
                along = speed_along(J, lib.normals[f], 1.0)
                c_push = u / along if along > 1e-6 else math.inf
                d = max(abs(q[j] - self.q_ready[j]) for j in self.names)
                c_move = move_cap(d, t - self.commit_s, self.acc)
                c = max(c_push, c_move)
                if best_react is None or c < best_react[0]:
                    best_react = (c, u, c_push, float(np.linalg.norm(v)))
                if best_push is None or c_push < best_push:
                    best_push = c_push
        if best_react is not None:
            out.cap_react, out.push, out.cap_push, out.contact_speed = best_react
            out.cap_preset = best_push
        return out


def summarize(verdicts: List[BallVerdict], caps: Sequence[float]) -> Dict[str, dict]:
    """Share of balls returnable at each cap, overall and per shot kind (react / preset / push-only)."""
    def share(vs, attr, c):
        return round(sum(getattr(v, attr) <= c + 1e-9 for v in vs) / max(1, len(vs)), 3)

    groups = {"all": verdicts}
    for k in sorted({v.kind for v in verdicts}):
        groups[k] = [v for v in verdicts if v.kind == k]
    out = {}
    for g, vs in groups.items():
        out[g] = {"n": len(vs), "reachable": round(sum(v.reachable for v in vs) / max(1, len(vs)), 3),
                  "dead_block": round(sum(v.dead_block for v in vs) / max(1, len(vs)), 3),
                  "react": {c: share(vs, "cap_react", c) for c in caps},
                  "preset": {c: share(vs, "cap_preset", c) for c in caps},
                  "median_cap_react": round(float(np.median([v.cap_react for v in vs])), 2) if vs else None,
                  "median_push_ms": round(float(np.median([v.push for v in vs])), 2) if vs else None}
    return out
