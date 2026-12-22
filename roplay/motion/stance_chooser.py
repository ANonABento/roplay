"""The stance search (split out of stance.py, moved as it was): StanceChooser, its scoring weights, the smoothed
reach-map lookup and the wheel-footprint helpers. stance.py re-exports every name here; this module never imports
stance.py."""

from __future__ import annotations

import copy
import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import mujoco
import numpy as np

from roplay.embodiment.profile import EmbodimentProfile
from roplay.motion.reach import ReachMap, _mount_body, reference_torso
from roplay.motion.stance_common import GripOption, Stance, model_joint_names, shift_dir, shift_point


# Scoring weights (tunable; to be calibrated against the vendor's own whole-body IK, plan step 5)
W_TORSO = 0.15  # per rad of torso motion (default; profile.torso_motion_cost overrides per joint; = ik.W_TORSO_REF)
W_SHIFT = 0.5  # per m of base shift
W_TURN = 0.2  # per rad of base turn
PER_GRIP = 3  # distinct stances offered per (arm, grip) for the IK check
GOOD_ENOUGH = 0.45  # current stance at least this comfy (worst waypoint) -> don't move at all
COM_MARGIN = 0.06  # m the centre of mass must stay inside the wheel footprint (placeholder until
#                    the calibration-visit lean tests, item 9b)
MAX_SHIFT = 0.25  # m
MAX_TURN = 0.35  # rad
PAYLOAD_KG = 0.5  # assumed in the gripper when checking stability


def smooth_score_base(rm: ReachMap, T, p, approach=None, cone_deg: float = 25.0) -> float:
    """ReachMap.score_base, blended (trilinear) from the 8 cells around the point, so a grip's comfort
    changes smoothly with where the item is. The map's own lookup takes the nearest cell and jumps at
    every cell border (5 cm): robot day 12-05 looks of the same cube a few mm apart ranked another grip
    first. A cell the arm never reached counts 0. (Here, not in reach.py: that file's code keys the
    maps' cache, and a lookup change mustn't rebuild them.)"""
    pt, at = rm._to_torso(T, p, approach)
    g = (pt - rm.origin) / rm.cell
    i0 = np.floor(g).astype(int)
    f = g - i0
    bins = rm._bins(at, cone_deg)
    n = rm.score.shape[:3]
    total = 0.0
    for corner in range(8):
        o = ((corner >> 0) & 1, (corner >> 1) & 1, (corner >> 2) & 1)
        c = (i0[0] + o[0], i0[1] + o[1], i0[2] + o[2])
        w = (f[0] if o[0] else 1.0 - f[0]) * (f[1] if o[1] else 1.0 - f[1]) * (f[2] if o[2] else 1.0 - f[2])
        if w <= 0.0 or min(c) < 0 or c[0] >= n[0] or c[1] >= n[1] or c[2] >= n[2]:
            continue
        v = float(rm.score[c][bins].max())
        if v > 0.0:
            total += w * v
    return total


def _hull(pts: np.ndarray) -> np.ndarray:
    """Convex hull (counter-clockwise) of 2-D points."""
    pts = sorted(map(tuple, pts))
    if len(pts) < 3:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and cross(out[-2], out[-1], p) <= 0:
                out.pop()
            out.append(p)
        return out

    lower, upper = half(pts), half(reversed(pts))
    return np.array(lower[:-1] + upper[:-1])


def _inside_margin(poly: np.ndarray, p: np.ndarray) -> float:
    """Signed distance from p to the polygon edges (positive inside a CCW convex polygon)."""
    best = np.inf
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        e = b - a
        n = np.array([-e[1], e[0]]) / np.linalg.norm(e)  # inward normal for CCW
        best = min(best, float(np.dot(p - a, n)))
    return best


class StanceChooser:
    def __init__(self, profile: EmbodimentProfile, model: Optional[mujoco.MjModel] = None,
                 maps: Optional[Mapping[str, ReachMap]] = None, torso_joints: Optional[Sequence[str]] = None,
                 com_margin: float = COM_MARGIN, payload_kg: float = PAYLOAD_KG,
                 max_shift: float = MAX_SHIFT, max_turn: float = MAX_TURN):
        if model is None:
            from roplay.sim.g2_model import load_model

            model = load_model().compile()
        self.profile, self.m = profile, model
        self.d = mujoco.MjData(model)
        self.maps = dict(maps) if maps else {a: ReachMap.load(profile, a, model) for a in profile.arms}
        self.torso_joints = list(profile.groups.get("body", []) if torso_joints is None else torso_joints)
        self.com_margin, self.payload = com_margin, payload_kg
        self.max_shift, self.max_turn = max_shift, max_turn
        self.base = model.body(profile.base_frame).id
        self.mount = _mount_body(model, profile)
        self.ref = reference_torso(profile)
        self.wt = np.array([profile.torso_motion_cost.get(j, W_TORSO) for j in self.torso_joints])
        self.tlo = np.array([profile.safe_range(j)[0] for j in self.torso_joints]) + 1e-3
        self.thi = np.array([profile.safe_range(j)[1] for j in self.torso_joints]) - 1e-3
        self.qadr = {n: model.jnt_qposadr[model.joint(n).id] for n in model_joint_names(model)}
        self.tcp = {a: model.site(f"{profile.arms[a].end_effector}_tcp").id for a in profile.arms}
        self._set({**self.ref})
        mujoco.mj_kinematics(model, self.d)
        Rb = self.d.xmat[self.base].reshape(3, 3)
        Rm = self.d.xmat[self.mount].reshape(3, 3)
        self.offset = Rm.T @ Rb  # mount axes -> torso-frame axes
        self.support = self._support_polygon()
        self._weights: Optional[Dict[str, float]] = None  # choose(weights=...): grip name -> prior multiplier

    # --- model helpers ------------------------------------------------------------
    def _set(self, q: Mapping[str, float]):
        for n, v in q.items():
            self.d.qpos[self.qadr[n]] = v

    def _support_polygon(self) -> np.ndarray:
        """Wheel contact footprint in base_link xy: the robot's collision geoms that touch the floor."""
        m, d = self.m, self.d
        mujoco.mj_kinematics(m, d)
        Rb, tb = d.xmat[self.base].reshape(3, 3), d.xpos[self.base]
        floor = 0.0  # twin convention: the floor is world z = 0
        pts = []
        for g in range(m.ngeom):
            if not (m.geom_contype[g] or m.geom_conaffinity[g]) or m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
                continue
            if d.geom_xpos[g][2] - m.geom_rbound[g] < floor + 0.04:
                pts.append((Rb.T @ (d.geom_xpos[g] - tb))[:2])
        if len(pts) < 3:
            raise ValueError("couldn't find the robot's wheels (floor-touching collision geoms)")
        return _hull(np.array(pts))

    def torso_frame(self, torso: Mapping[str, float]):
        self._set({**self.ref, **torso})
        mujoco.mj_kinematics(self.m, self.d)
        Rb, tb = self.d.xmat[self.base].reshape(3, 3), self.d.xpos[self.base]
        Rm, tm = self.d.xmat[self.mount].reshape(3, 3), self.d.xpos[self.mount]
        return Rb.T @ (tm - tb), Rb.T @ Rm @ self.offset

    def com_margin_at(self, torso: Mapping[str, float], arm_q: Mapping[str, float], arm: Optional[str] = None,
                      payload: Optional[float] = None) -> float:
        """How far (m) the centre of mass sits inside the wheel footprint, with `payload` kg at the
        `arm`'s gripper."""
        m, d = self.m, self.d
        self._set({**self.ref, **torso, **arm_q})
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        M = m.body_subtreemass[self.base]
        com = d.subtree_com[self.base] * M
        pl = self.payload if payload is None else payload
        if arm and pl > 0:
            com = com + pl * d.site_xpos[self.tcp[arm]]
            M += pl
        com = com / M
        Rb, tb = d.xmat[self.base].reshape(3, 3), d.xpos[self.base]
        return _inside_margin(self.support, (Rb.T @ (com - tb))[:2])

    # --- scoring --------------------------------------------------------------------
    def _reach(self, T, options: Sequence[GripOption], shift, arms) -> Tuple[float, float, str, int]:
        """(worst-waypoint score, mean score, arm, option) of the best arm x option."""
        best = (-1.0, -1.0, arms[0], 0)
        wts = self._weights
        for oi, opt in enumerate(options):
            for a in ([opt.arm] if opt.arm else arms):
                rm = self.maps[a]
                s = [smooth_score_base(rm, T, shift_point(w.pos, shift), shift_dir(w.approach, shift), w.cone_deg)
                     for w in opt.waypoints]
                k = wts.get(opt.name, 1.0) if wts else 1.0  # data's grip prior: x the reach comfort (> 0)
                cand = (min(s) * k if min(s) > 0 else min(s), float(np.mean(s)) * k, a, oi)
                if cand[:2] > best[:2]:
                    best = cand
        return best

    def evaluate(self, x: np.ndarray, options, arms, torso_now: np.ndarray, arm_q: Mapping[str, float],
                 venue=None, base_pose=None) -> Tuple[float, Stance]:
        k = len(self.torso_joints)
        torso = dict(zip(self.torso_joints, map(float, x[:k]), strict=True))
        shift = (float(x[k]), float(x[k + 1]), float(x[k + 2]))
        T = self.torso_frame(torso)
        worst, mean, arm, oi = self._reach(T, options, shift, arms)
        notes = []
        cost = worst + 0.1 * mean
        cost -= float((self.wt * np.abs(x[:k] - torso_now)).sum())
        cost -= W_SHIFT * math.hypot(shift[0], shift[1]) + W_TURN * abs(shift[2])
        seed = None
        if worst > 0:
            w0 = options[oi].waypoints[0]
            seed = self.maps[arm].seed_base(T, shift_point(w0.pos, shift), shift_dir(w0.approach, shift), w0.cone_deg)
        q = {**arm_q, **(seed or {})}
        margin = self.com_margin_at(torso, q, arm)
        if margin < self.com_margin:
            cost -= 2.0 + 10 * (self.com_margin - margin)
            notes.append(f"centre of mass {margin * 100:.1f} cm inside the wheels")
        if venue is not None and base_pose is not None and (shift[0] or shift[1]):
            from roplay.sim.venue import ROBOT_RADIUS

            bx, by, byaw = base_pose
            c, s = math.cos(byaw), math.sin(byaw)
            wx, wy = bx + c * shift[0] - s * shift[1], by + s * shift[0] + c * shift[1]
            # never closer to anything than now or than the footprint allows
            here = float(venue.clearance(bx, by))
            if float(venue.clearance(wx, wy)) < min(here, ROBOT_RADIUS) - 1e-3:
                cost -= 2.0
                notes.append("base would hit something")
        st = Stance(arm=arm, torso=torso, shift=shift, option=oi, score=max(worst, 0.0), com_margin=margin,
                    cost=cost, seed=seed, notes=notes)
        return cost, st

    def choose(self, options: Sequence[GripOption], torso_now: Optional[Mapping[str, float]] = None,
               arm_q: Optional[Mapping[str, float]] = None, arms: Optional[Sequence[str]] = None,
               venue=None, base_pose=None, iters: int = 8, pop: int = 96, elite: int = 12,
               seed: int = 0, top: int = 1, allow_base: bool = True, allow_torso: bool = True,
               weights: Optional[Mapping[str, float]] = None):
        """Best stance (or the `top` best distinct ones as a list). torso_now: current torso
        joints (default upright); arm_q: current joints of both arms (for the centre of mass).
        allow_base / allow_torso False: the base / torso stay where they are (a stationary demo,
        or a backend where torso motion isn't cleared yet). weights: grip name -> multiplier (> 0) on its
        reach score from data (the grip prior: what held on the real robot); the stances' `score` and
        `cost` carry it, so it ranks the shortlist itself (not only the order within it)."""
        self._weights = dict(weights) if weights else None
        try:
            return self._choose(options, torso_now, arm_q, arms, venue, base_pose, iters, pop, elite, seed, top,
                                allow_base, allow_torso)
        finally:
            self._weights = None

    def _choose(self, options, torso_now, arm_q, arms, venue, base_pose, iters, pop, elite, seed, top,
                allow_base, allow_torso):
        arms = list(arms or self.maps)
        # readings can sag a hair outside the safe range: start from the nearest safe pose
        t_now = np.clip([(torso_now or {}).get(j, self.ref.get(j, 0.0)) for j in self.torso_joints], self.tlo, self.thi)
        arm_q = dict(arm_q or {})
        args = (options, arms, t_now, arm_q, venue, base_pose)
        k = len(self.torso_joints)
        x0 = np.concatenate([t_now, [0.0, 0.0, 0.0]])
        c0, s0 = self.evaluate(x0, *args)
        s0.moved = False
        stay = s0.score >= GOOD_ENOUGH and not s0.notes
        if stay and top <= 1:
            return s0
        lo = np.concatenate([self.tlo, [-self.max_shift] * 2, [-self.max_turn]])
        hi = np.concatenate([self.thi, [self.max_shift] * 2, [self.max_turn]])
        if not allow_base:
            lo[k:], hi[k:] = 0.0, 0.0
        if not allow_torso:
            lo[:k], hi[:k] = t_now, t_now
        rng = np.random.default_rng(seed)
        mu = x0.copy()
        sig = np.concatenate([np.minimum(0.3, (self.thi - self.tlo) / 4), [0.08, 0.08, 0.12]])
        if not allow_base:
            sig[k:] = 0.0
        if not allow_torso:
            sig[:k] = 0.0
        seen: List[Tuple[float, Stance, np.ndarray]] = [(c0, s0, x0)]
        # evaluate() is a pure function of x here: a pose sampled again (every sample, when neither the
        # base nor the torso may move -- the stationary demo: sig 0) gets the same answer, so it's
        # worked out once and handed out as a fresh copy (as a new evaluation would be)
        memo: Dict[bytes, Tuple[float, Stance]] = {}

        def evaluate(x):
            key = x.tobytes()
            if key not in memo:
                c, st = self.evaluate(x, *args)
                memo[key] = (c, copy.deepcopy(st))
                return c, st
            c, st = memo[key]
            return c, copy.deepcopy(st)

        for _ in range(iters):
            X = np.clip(mu + sig * rng.standard_normal((pop, len(mu))), lo, hi)
            X[0] = mu
            res = [evaluate(x) for x in X]
            seen += [(c, s, x) for (c, s), x in zip(res, X, strict=True)]
            order = np.argsort([-c for c, _ in res])[:elite]
            E = X[order]
            mu = E.mean(axis=0)
            sig = np.maximum(E.std(axis=0), np.where(sig > 0, 0.01, 0.0)) * (sig > 0)
        if top > 1:
            # each grip on its own too, at the pose now and at the best one found: every sample
            # rates only its best grip, so with little freedom (stationary base, fixed torso) the
            # search would otherwise offer one grip and stop when the IK check rejects it
            best_x = max(seen, key=lambda t: t[0])[2]
            for x in (x0, best_x):
                for oi, opt in enumerate(options):
                    c, st = self.evaluate(x, [opt], [opt.arm] if opt.arm else arms, *args[2:])
                    st.option = oi
                    seen.append((c, st, x))
        seen.sort(key=lambda t: -t[0])
        if top <= 1:
            return seen[0][1]
        # staying put comes first when it's good enough; then the best stance for each other
        # (arm, grip) -- the map doesn't know the table or the neighbours, so when the IK check
        # rejects one grip the next one should be genuinely different
        # First pass: the best stance per (arm, grip). Second pass: a few clearly different
        # stances for the same grips (base >= 5 cm away or torso changed), only checked if the
        # first ones fail -- the map can rate a stance well that the real IK can't quite reach.
        out, keys = ([s0], {(s0.arm, s0.option)}) if stay else ([], set())
        for c, s, x in seen:
            if s.score > 0 and (s.arm, s.option) not in keys:
                out.append(s)
                keys.add((s.arm, s.option))
            if len(out) == top:
                break
        extra: List[Stance] = []
        for c, s, x in seen:
            if len(extra) >= top or s.score <= 0 or (s.arm, s.option) not in keys:
                continue
            same = [o for o in out + extra if (o.arm, o.option) == (s.arm, s.option)]
            if len(same) >= PER_GRIP:
                continue
            if all(math.hypot(s.shift[0] - o.shift[0], s.shift[1] - o.shift[1]) > 0.05
                   or max(abs(s.torso[j] - o.torso[j]) for j in s.torso) > 0.1 for o in same):
                extra.append(s)
        return (out + extra) or [seen[0][1]]  # nothing reachable: the best try, score 0
