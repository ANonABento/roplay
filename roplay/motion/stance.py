"""Stance choice: for one grab, pick the torso pose + a small base shift that make every point of
the grab comfortable, while the robot stays stable. Then the arm does the grab with the torso
still (predictable motion).

Nothing is fixed per station: the choice comes from the reach maps (where each arm is comfy at
which angle), the robot's own mass model (centre of mass vs the wheel footprint) and the venue
(where the base may stand).

    ch = StanceChooser(profile)                         # robot-only model + both reach maps
    st = ch.choose([GripOption(waypoints=[...]), ...],  # base_link frame of where the robot is now
                   torso_now=..., arm_q=..., venue=venue, base_pose=(x, y, yaw))
    st.arm, st.torso, st.shift, st.option, st.seed, st.score, st.com_margin

`verify_in_scene()` then runs the real arm IK (collisions, other arm, items) in a twin of the
scene at that stance -- the reach maps are only the shortlist.

The search is a small cross-entropy method over (torso joints, dx, dy, dyaw): each candidate costs
two forward-kinematics passes and a few map lookups, so a few thousand candidates take ~0.3 s.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field, replace
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import mujoco
import numpy as np

from roplay.embodiment.profile import EmbodimentProfile
from roplay.motion.reach import ReachMap, _mount_body, reference_torso
from roplay.motion.shared import (FALLBACK_OPEN_MARGIN_M, GRAB_SPEED_M_S, MOUNT_BASE_XY, PICK_LIFT_M, REACH_SPEED_X,
                                  max_opening, spec_max_opening)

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


@dataclass
class Waypoint:
    pos: np.ndarray  # TCP target, base_link frame (where the robot stands now)
    approach: Optional[np.ndarray] = None  # gripper z axis, base_link frame; None = any
    cone_deg: float = 25.0


@dataclass
class GripOption:
    """One way to do the grab (e.g. tilted side pinch, top-down): the TCP points it must pass."""

    waypoints: List[Waypoint]
    name: str = ""
    arm: Optional[str] = None  # restrict to one arm
    finger: Optional[np.ndarray] = None  # finger opening direction (TCP y), base_link frame
    width: Optional[float] = None  # across the item where the fingers close (from a skill's contacts)
    # set by GrabPlanner.fit_fingers (the finger profile): the opening the plan verifies the gripper at
    # (the grab opens to exactly this: one source of truth), the reading the fingers should stall at
    # with the pads on the item, and how far the grasp point was moved back out of the hand for that
    open_m: Optional[float] = None
    stall_m: Optional[float] = None
    back_m: float = 0.0
    # the item's width spread (1 sigma, m) the fit was made with (fingers.width_spread of the eyes' pose_std):
    # the grab's stall gate widens its sigma by it (MOT-01). None: the eyes gave no spread (twin truth)
    width_std: Optional[float] = None
    # the side clearance the fit really planned with (m a side): 2 sigma, or less where 2 sigma didn't fit the
    # opening and the fit relaxed it toward side_min (MOT-05: logged with the pick, grasp_pose `side_m`)
    side_m: Optional[float] = None
    # how far short of the hold line the fit had to stay (m; fingers.Fit.out_front_m): > 0 only where the floor gap
    # kept the grasp from going deeper; the grasp search ranks it like backing out
    out_front_m: float = 0.0

    def rotation(self) -> Optional[np.ndarray]:
        """Gripper rotation (base_link frame) held through the waypoints: z = approach, y =
        finger opening. None if the approach or finger direction is open."""
        a = self.waypoints[0].approach
        if a is None or self.finger is None:
            return None
        z = np.asarray(a, float) / np.linalg.norm(a)
        y = np.asarray(self.finger, float)
        y = y - np.dot(y, z) * z
        y /= np.linalg.norm(y)
        return np.stack([np.cross(y, z), y, z], axis=1)


@dataclass
class Stance:
    arm: str
    torso: Dict[str, float]
    shift: Tuple[float, float, float]  # dx, dy, dyaw in the current base_link frame
    option: int
    score: float  # worst waypoint's reach-map comfort at this stance
    com_margin: float  # m inside the wheel footprint (with payload)
    cost: float
    seed: Optional[Dict[str, float]] = None  # arm joints from the map for the first waypoint
    moved: bool = True
    notes: List[str] = field(default_factory=list)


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


def shift_point(p, shift) -> np.ndarray:
    """A point in the old base frame, seen from the base after moving by (dx, dy, dyaw)."""
    dx, dy, dyaw = shift
    c, s = math.cos(dyaw), math.sin(dyaw)
    q = np.asarray(p, float) - np.array([dx, dy, 0.0])
    return np.array([c * q[0] + s * q[1], -s * q[0] + c * q[1], q[2]])


def shift_dir(a, shift) -> Optional[np.ndarray]:
    if a is None:
        return None
    c, s = math.cos(shift[2]), math.sin(shift[2])
    a = np.asarray(a, float)
    return np.array([c * a[0] + s * a[1], -s * a[0] + c * a[1], a[2]])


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


def model_joint_names(model) -> List[str]:
    return [model.joint(i).name for i in range(model.njnt)]


# --- checking a stance with the real IK in a scene ------------------------------------------
def world_waypoints(waypoints: Sequence[Waypoint], base_pose, base_z: float) -> List[Tuple[np.ndarray, Optional[np.ndarray]]]:
    """Waypoints from the base frame of base_pose (x, y, yaw), base_link `base_z` above the floor, to world."""
    x, y, yaw = base_pose
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    t = np.array([x, y, base_z])
    return [(R @ w.pos + t, None if w.approach is None else R @ w.approach) for w in waypoints]


def shifted_pose(base_pose, shift):
    x, y, yaw = base_pose
    c, s = math.cos(yaw), math.sin(yaw)
    return (x + c * shift[0] - s * shift[1], y + s * shift[0] + c * shift[1], yaw + shift[2])


_BODY_GEOMS: Dict[Tuple, Tuple] = {}  # (model, prefixes) -> (model, mine, world, ...): body_clearance's geoms


def body_clearance(m: mujoco.MjModel, d: mujoco.MjData, robot_prefixes: Sequence[str],
                   skip_prefixes: Sequence[str], look: float = 0.1) -> float:
    """Smallest gap between the robot's non-arm parts (torso, head, base) and the world.

    The same number as the distance query over every pair: a pair whose bounding spheres are further
    apart than the smallest gap found so far can't be closer than it (its geoms lie inside them), so
    its exact distance isn't asked for (the checks along a joint path call this thousands of times)."""
    key = (id(m), m.ngeom, tuple(robot_prefixes), tuple(skip_prefixes))
    got = _BODY_GEOMS.get(key)
    if got is None or got[0] is not m:
        name = lambda g: m.body(m.geom_bodyid[g]).name  # noqa: E731
        coll = [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g])
                and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE]
        mine = np.array([g for g in coll if name(g).startswith(tuple(robot_prefixes))], int)
        world = np.array([g for g in coll if not name(g).startswith(tuple(skip_prefixes))], int)
        if len(_BODY_GEOMS) > 16:  # a twin per rehearsal: keep only the recent models
            _BODY_GEOMS.clear()
        got = _BODY_GEOMS[key] = (m, mine, world, m.geom_rbound[mine].copy(), m.geom_rbound[world].copy())
    _, mine, world, ra, rb = got
    best, ft = look, np.zeros(6)
    if not len(mine) or not len(world):
        return float(best)
    # a lower bound on each pair's distance (centres apart less both radii; a geom with no bounding
    # sphere, rbound 0, is never skipped), in the order the pairs were always checked
    lb = np.linalg.norm(d.geom_xpos[mine][:, None, :] - d.geom_xpos[world][None, :, :], axis=2) - ra[:, None] - rb[None, :]
    lb[(ra[:, None] <= 0.0) | (rb[None, :] <= 0.0)] = -np.inf
    for i, j in zip(*np.nonzero(lb < look)):
        if lb[i, j] >= best + 1e-9:
            continue
        best = min(best, mujoco.mj_geomDistance(m, d, int(mine[i]), int(world[j]), look, ft))
    return float(best)


BASE_JOINTS = ("base_x", "base_y", "base_yaw")  # the twin's planar base joints
LEAN_SAG = 0.01  # m extra the trunk keeps from the world while it leans (it droops a little under load)
# The other arm riding a *lean* (torso only, base still): off -- in the demo-2 sweep (seeds 0-29 x 3) it
# cost more than it saved (refused or tucked stances that went fine). Kept for the shelf work. The other
# arm riding a *base shift* is always checked (2026-12-05: a left-arm pick at the drinks table turned the
# base 0.3 rad with the free right hand at the ready pose over the table; it swept soda_cup_0 off the
# table, or left the hand wedged behind it with no way to fold for the drive -- demo-2 scene).
CHECK_RIDING_ARMS = False
OTHER_ARM_SAMPLES = 12  # base / torso poses checked for the arms that ride along
OTHER_ARM_GAP = 0.01  # m they keep from everything (less only if they start closer)
ROBOT_BODY = ("body_", "head_", "base_link", "chassis")


@dataclass
class Check:
    ok: bool
    q: List[Dict[str, float]]  # arm joints per waypoint
    problems: List[str]
    body_gap: float
    quat: Optional[np.ndarray] = None  # gripper orientation (world, wxyz) held through the waypoints
    miss: Optional[np.ndarray] = None  # world: target - reached TCP at the failing waypoint
    blocked: bool = False  # the failure involved a collision / gap, not just reach
    tuck: Dict[str, Dict[str, float]] = field(default_factory=dict)  # other arms to bring in first (arm -> joints)


def turn_z_to(R: np.ndarray, a: np.ndarray) -> np.ndarray:
    """R turned by the smallest rotation that points its z axis along a."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    z = R[:, 2]
    v, c = np.cross(z, a), float(np.dot(z, a))
    if np.linalg.norm(v) < 1e-9:
        return R if c > 0 else R @ np.diag([1.0, -1.0, -1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return (np.eye(3) + K + K @ K / (1 + c)) @ R


def set_gripper(m: mujoco.MjModel, qpos: np.ndarray, profile: EmbodimentProfile, ee_name: str, width: float) -> None:
    """Put a parallel gripper at `width` in qpos, linkage included: the twin couples every finger
    joint to the driver with joint equalities (y - y0 = sum a_i (x - x0)^i)."""
    spec = profile.end_effectors[ee_name]
    drv = m.joint(spec.joint).id
    x0 = m.qpos0[m.jnt_qposadr[drv]]
    x = spec.command_for_width(width)
    qpos[m.jnt_qposadr[drv]] = x
    for e in range(m.neq):
        if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and m.eq_obj2id[e] == drv:
            j = m.eq_obj1id[e]
            a = m.eq_data[e][:5]
            dx = x - x0
            qpos[m.jnt_qposadr[j]] = m.qpos0[m.jnt_qposadr[j]] + sum(a[i] * dx**i for i in range(5))


def verify_in_scene(iks: Mapping[str, "ArmIK"], qpos: np.ndarray, stance: Stance, option: GripOption,  # noqa: F821
                    base_pose, touch: Sequence[str] = (), grip_width: "Optional[float] | str" = "max",
                    prune_reach: bool = False) -> Check:
    """Run the real arm IK through every waypoint at this stance in a twin of the scene.
    prune_reach: a waypoint provably out of the arm's reach (ArmIK.out_of_reach) fails the check without a solve;
    the failed Check then has no `miss` (callers that step the base or lean by the miss must not ask for it).

    iks: ArmIK per arm built on the scene model; qpos: the scene state now (robot at base_pose);
    touch: body-name prefixes the finger pads may touch on the grasp/lift waypoints (the item);
    grip_width: the gripper is checked open this wide (the grab opens it before the approach); "max" (default):
    the widest it can really open (shared.max_opening, the profile's gripper model); None: as it is."""
    import mink

    ik = iks[stance.arm]
    m = ik.m
    q2 = np.array(qpos, float)
    if grip_width == "max":
        from roplay.motion.shared import max_opening

        grip_width = max_opening(ik.profile, ik.profile.arms[stance.arm].end_effector)
    if grip_width is not None:
        set_gripper(m, q2, ik.profile, ik.profile.arms[stance.arm].end_effector, grip_width)
    for n, v in zip(BASE_JOINTS, shifted_pose(base_pose, stance.shift), strict=True):
        q2[m.jnt_qposadr[m.joint(n).id]] = v
    for n, v in stance.torso.items():
        q2[m.jnt_qposadr[m.joint(n).id]] = v
    ik.sync(q2)
    problems: List[str] = []
    gap = body_clearance(m, ik.cfg.data, ROBOT_BODY, ROBOT_BODY + ("arm_", "gripper_"))
    moves = [n for n in stance.torso if abs(q2[m.jnt_qposadr[m.joint(n).id]] - qpos[m.jnt_qposadr[m.joint(n).id]]) > 1e-6]
    if moves:
        gap -= LEAN_SAG  # a trunk that leans droops a little under the arm's load: keep that much more room
    if moves and gap >= 0.02:
        # and on the way there, with room for the sag: a lean can pass the chest over the table edge
        # before it settles (and the twin's torso droops a cm or two under load while it moves)
        for f in (0.25, 0.5, 0.75):
            qf = q2.copy()
            for n in moves:
                a_ = m.jnt_qposadr[m.joint(n).id]
                qf[a_] = qpos[a_] + f * (q2[a_] - qpos[a_])
            ik.sync(qf)
            gap = min(gap, body_clearance(m, ik.cfg.data, ROBOT_BODY, ROBOT_BODY + ("arm_", "gripper_")) - LEAN_SAG)
        ik.sync(q2)
    if gap < 0.02:
        problems.append(f"torso/base {gap * 1e3:.0f} mm from something")
    # the other arms ride along on the base shift and the lean, as they are: they must stay clear too
    # (a free hand at the ready pose swung into a cup beside the one being picked, twin seed 18). One
    # that wouldn't is brought in to the carry pose first (`Check.tuck`), as a person keeps the free
    # hand out of the way; if even that isn't clear, the stance is refused.
    tuck: Dict[str, Dict[str, float]] = {}
    from roplay.motion.grab import SHIFT_MIN

    # only a shift the grab really drives counts (it skips those inside the docking error): an arm
    # tucked for one it skips is only a cost
    dx_, dy_, dyaw_ = stance.shift
    shifts = math.hypot(dx_, dy_) > SHIFT_MIN or abs(dyaw_) > SHIFT_MIN
    # the grabbing arm rides a base shift as it is, before it reaches (twin 2026-12-03: a 0.3 rad turn at
    # the drinks table swept the hand hanging by the counter through the cup it was about to pick): if it
    # wouldn't stay clear it's brought in to the carry pose first, like a free arm. Checked whatever
    # CHECK_RIDING_ARMS says (that switch is about the other arm)
    if shifts and not _rides_clear(ik, qpos, stance, base_pose):
        from roplay.runtime.navigation.posture import carry_pose

        cq = {j: v for j, v in carry_pose(ik.profile).q.items() if j in ik.joints}
        if len(cq) == len(ik.joints) and _rides_clear(ik, qpos, stance, base_pose, cq):
            tuck[stance.arm] = cq
        else:
            problems.append(f"the {stance.arm} hand would pass close to something as the base shifts (even brought in)")
            return Check(ok=False, q=[], problems=problems, body_gap=gap, blocked=True)
    if shifts or (CHECK_RIDING_ARMS and moves):
        # (the base shift alone unless CHECK_RIDING_ARMS: the lean's part is that switch's -- demo-2 seed 4,
        # a 1 cm step with a crouch tucked the free arm for the crouch, and the held burger then found no
        # way in past it)
        ride = stance if CHECK_RIDING_ARMS else replace(stance, torso={})
        for other, oik in iks.items():
            if other == stance.arm:
                continue
            if _rides_clear(oik, qpos, ride, base_pose):
                continue
            if oik.held:  # a holding arm stays where its carry step put it (not swung down to the carry pose)
                problems.append(f"the {other} arm, holding {', '.join(oik.held)}, would pass close to something on the way")
                return Check(ok=False, q=[], problems=problems, body_gap=gap, blocked=True)
            from roplay.runtime.navigation.posture import carry_pose

            cq = {j: v for j, v in carry_pose(oik.profile).q.items() if j in oik.joints}
            if len(cq) == len(oik.joints) and _rides_clear(oik, qpos, ride, base_pose, cq):
                tuck[other] = cq
                continue
            problems.append(f"the {other} arm would pass close to something on the way (even brought in)")
            return Check(ok=False, q=[], problems=problems, body_gap=gap, blocked=True)
    base_z = float(ik.cfg.data.body(ik.profile.base_frame).xpos[2])
    wps = world_waypoints(option.waypoints, base_pose, base_z)
    seed = stance.seed
    quat = None
    qs: List[Dict[str, float]] = []
    Rb = option.rotation()
    if Rb is not None:
        c, s_ = math.cos(base_pose[2]), math.sin(base_pose[2])
        Rz = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])
        quat = mink.SO3.from_matrix(Rz @ Rb).wxyz
    for i, ((p, a), w) in enumerate(zip(wps, option.waypoints, strict=True)):
        if a is not None and quat is None:
            start = seed or ik.arm_q()
            saved = ik.cfg.q.copy()
            R0 = mink.SO3(ik.fk(start)[1]).as_matrix()
            ik.sync(saved)
            quat = mink.SO3.from_matrix(turn_z_to(R0, a)).wxyz
        if prune_reach and (why := ik.out_of_reach(p, quat)) is not None:
            # provably out of reach (ArmIK.out_of_reach: further than the arm stretches, torso and base as they
            # are): no solve can pass, so none is run. Only for a caller that never reads the miss (no base nudge,
            # no lean follow a failed check: GrabPlanner._verify_one), which is all the miss is for
            problems.append(f"waypoint {i}: {why}")
            return Check(ok=False, q=qs, problems=problems, body_gap=gap, quat=quat)
        # cheap rejection first: the same solve without the collision limits (most of the cost). If
        # even that can't get within FREE_MISS of the waypoint, the full one can't either
        fik = _free_ik(ik)
        fik.sync(ik.cfg.q)
        rf = fik.solve(p, quat, frame="world", seed=seed)
        r = rf if (not rf.ok and rf.pos_err > FREE_MISS) else \
            ik.solve(p, quat, frame="world", seed=seed, ignore=tuple(touch) if i else ())
        if not r.ok:
            problems.append(f"waypoint {i}: " + "; ".join(r.problems))
            ik.set_joints(r.q)
            miss = p - ik.fk()[0]
            blocked = any(("from" in pr) or ("rotated" in pr) for pr in r.problems)
            return Check(ok=False, q=qs, problems=problems, body_gap=gap, quat=quat, miss=miss, blocked=blocked)
        qs.append(r.q)
        seed = r.q
        ik.set_joints(r.q)  # next waypoint starts here (and sees the arm here)
    if qs and not problems:
        qs = same_arm_twin(ik, qs, {j: float(qpos[m.jnt_qposadr[m.joint(j).id]]) for j in ik.joints}, touch)
    return Check(ok=not problems, q=qs, problems=problems, body_gap=gap, quat=quat, tuck=tuck)


TWIN_ATOL = 1e-4  # m (and rotation-matrix entries): every link where it was = the same arm pose
TWIN_GAP = 0.02  # m: the turned links keep at least this from everything (or as much as before)
TWIN_SAMPLES = 12  # poses along the joint move from the arm now, to measure how far its links travel


def _link_travel(ik, q0: Mapping[str, float], q1: Mapping[str, float], bodies: np.ndarray) -> float:
    """How far the arm's links travel (m, summed over its bodies) on a straight joint move q0 -> q1."""
    d = ik.cfg.data
    last, total = None, 0.0
    for f in np.linspace(0.0, 1.0, TWIN_SAMPLES + 1):
        ik.set_joints({j: q0[j] + f * (q1[j] - q0[j]) for j in ik.joints})
        x = d.xpos[bodies].copy()
        if last is not None:
            total += float(np.linalg.norm(x - last, axis=1).sum())
        last = x
    return total


def same_arm_twin(ik, qs: List[Dict[str, float]], q_now: Mapping[str, float],
                  touch: Sequence[str] = ()) -> List[Dict[str, float]]:
    """The planned joint sets `qs` (pre-grasp first), on the joint "branch" the arm is on now.

    A 7-joint arm reaches the same pose with two sets of shoulder (or wrist) angles: (a, b, c) and
    (a +- pi, -b, c +- pi) when three joint axes meet -- every link exactly where it was. The IK takes
    whichever its seed (the reach map's) leads to; a joint move from the arm now onto the other one
    swings the whole arm out and round (the upper arm sweeps up through the side) although the
    hand ends in the same place, and the straight hand reach -- which keeps the arm's own branch --
    ends too far from it in joints to glide on. So: try every such twin (found by forward
    kinematics, not assumed: three neighbouring joints, within their safe ranges, every link past
    them in the same place and turned the same way for every waypoint, and the two links in between
    -- turned half a turn about their own axes -- no closer to anything) and keep the set whose
    joint move from now moves the arm's links least."""
    joints = list(ik.joints)
    m, d = ik.m, ik.cfg.data
    saved = ik.cfg.q.copy()
    try:
        root = int(m.jnt_bodyid[m.joint(joints[0]).id])

        def under_root(b: int) -> bool:
            while b > 0:
                if b == root:
                    return True
                b = int(m.body_parentid[b])
            return False

        arm_bodies = np.array([b for b in range(m.nbody) if under_root(b)], int)  # the arm and its hand

        def subtree(top: int) -> np.ndarray:
            out = []
            for b in range(m.nbody):
                x = b
                while x > 0 and x != top:
                    x = int(m.body_parentid[x])
                if x == top:
                    out.append(b)
            return np.array(out, int)

        def links(q, k):
            ik.set_joints({j: q[j] for j in joints})
            return d.xpos.copy(), d.xmat.copy(), ik.min_gap(tuple(touch) if k else ())

        ref = [links(q, k) for k, q in enumerate(qs)]
        best, best_cost = qs, _link_travel(ik, q_now, qs[0], arm_bodies)
        for i in range(len(joints) - 2):
            a, b, c = joints[i], joints[i + 1], joints[i + 2]
            past = subtree(int(m.jnt_bodyid[m.joint(c).id]))  # turned the same way (the two above: half a turn)
            for sa in (math.pi, -math.pi):
                for sc in (math.pi, -math.pi):
                    twin = []
                    for k, (q, (xp, xm, gap)) in enumerate(zip(qs, ref, strict=True)):
                        t = dict(q)
                        t[a], t[b], t[c] = q[a] + sa, -q[b], q[c] + sc
                        if not all(ik.profile.safe_range(j)[0] <= t[j] <= ik.profile.safe_range(j)[1] for j in (a, b, c)):
                            break
                        xp2, xm2, gap2 = links(t, k)
                        if not (np.allclose(xp, xp2, atol=TWIN_ATOL) and np.allclose(xm[past], xm2[past], atol=TWIN_ATOL)) \
                                or gap2 < min(gap, TWIN_GAP) - 1e-3:
                            break
                        twin.append(t)
                    else:
                        cost = _link_travel(ik, q_now, twin[0], arm_bodies)
                        if cost < best_cost - 1e-3:
                            best, best_cost = twin, cost
        return best
    finally:
        ik.cfg.update(saved)


FREE_MISS = 0.01  # m: a collision-free IK that misses a waypoint by more than this rejects it outright


def _blend(q0: Mapping[str, float], q1: Mapping[str, float], n: int = 12) -> List[Dict[str, float]]:
    """Poses along a straight joint move q0 -> q1 (the names both have), q0 excluded, q1 included."""
    names = [j for j in q1 if j in q0]
    return [{j: q0[j] + f * (q1[j] - q0[j]) for j in names} for f in np.linspace(0.0, 1.0, n + 1)[1:]]


def _free_ik(ik):
    """A collision-free twin of this arm IK (same model), made once: a cheap first try at a waypoint."""
    f = getattr(ik, "_free_twin", None)
    if f is None:
        from roplay.motion.ik import ArmIK

        f = ik._free_twin = ArmIK(ik.profile, ik.m, ik.arm, collisions=False, torso=ik.torso)
    shared = ik.__dict__.get("_solve_memo")
    if shared is not None and f.__dict__.get("_solve_memo") is not shared and getattr(ik, "_memo_shared", False):
        f._solve_memo, f._memo_shared = shared, True  # (a look's shared IK memo: its own make-up is in the key)
    return f


def _rides_clear(oik, qpos, stance: Stance, base_pose, arm_q: Optional[Dict[str, float]] = None) -> bool:
    """Does an arm that isn't grabbing stay clear (OTHER_ARM_GAP, or as close as it starts) while the
    base shifts and the torso leans under it, held at its joints now (or at `arm_q`)?"""
    m = oik.m
    saved = oik.cfg.q.copy()
    try:
        oik.sync(np.asarray(qpos, float))
        if arm_q:
            oik.set_joints(arm_q)
        start_gap = oik.min_gap()
        worst = np.inf
        for f in np.linspace(0.0, 1.0, OTHER_ARM_SAMPLES):
            qf = np.array(qpos, float)
            for n, v in zip(BASE_JOINTS, shifted_pose(base_pose, tuple(f * c for c in stance.shift)), strict=True):
                qf[m.jnt_qposadr[m.joint(n).id]] = v
            for n, v in stance.torso.items():
                a_ = m.jnt_qposadr[m.joint(n).id]
                qf[a_] = qpos[a_] + f * (v - qpos[a_])
            for n, v in (arm_q or {}).items():
                qf[m.jnt_qposadr[m.joint(n).id]] = v
            oik.sync(qf)
            worst = min(worst, oik.min_gap())
        return worst >= min(OTHER_ARM_GAP, start_gap - 0.002)
    finally:
        oik.cfg.update(saved)


BOX_FACE_MAX_DEG = 90.0  # square-on box approaches: every face that faces the arm's shoulder (off its bearing
#                          by less than this). A face's offer then only changes where it is side-on (90 deg),
#                          where no grip on it reaches anyway. Was 60 from the robot's centre: robot day 12-05
#                          a cube's face 1 deg past it in one look of the left arm's spot and inside in the next

# ==== INTERIM hand-tuned grasp heuristics (all of them, in one place) =====================================
# The rule is that grasps come from data (docs: no hand-tuned grasps); these are what the planner offers and
# prefers until that data exists. User decision 2026-12-08 (magic-number audit MOT-10 / MOT-39 / MOT-11): KEEP
# them for demo 1, marked interim, with provenance. Each says what would replace it. Bench day collects:
#   (a) per-grip outcomes of the grip families below on the demo items (grips.jsonl / item memory: grip key,
#       depth below the top, tilt, back_m, stall got-want, hold/slip at the lift probe), ~10 tries per family
#       per item kind -- feeds learn.real_grips.prior_weight, which then orders grips (it already can);
#   (b) the pad: its real length and where along the finger it starts (gauge / chalk test; gripper calib
#       pad_len_m), which fixes TOP_GRIP_DEPTH / SIDE_FROM_TOP from geometry (fingers.FingerProfile) instead;
#   (c) for the candidate grid: which tilts / azimuths ever win (a) -- prune or densify from those.
# Note: SIDE_FROM_TOP's "pads ~2 cm" contradicts the calib's pad_len_m 15 mm (an estimate): (b) settles it.
TOP_GRIP_DEPTH = 0.03  # m below the item's top for a top-down pinch: the pads hold the top part and the gripper's
#                        linkage stays above the item (OmniPicker throat is shallow). Provenance: A1 robot picks
#                        11-28..12-01 (can, cube). Replace: (b) pad geometry + (a) per-depth outcomes
SHORT_ITEM = 0.09  # m: items shorter than this also get side grips pinching their top part, because a side grip at
#                    mid-height of a short item puts the wrist and finger links in the table. Provenance: twin
#                    planning 12-01 (sock bundle, cube). Replace: generate the raised side grips for every item and
#                    let the ghost / IK refuse the ones that hit the table, (a) rank them
SIDE_FROM_TOP = (0.025, 0.03)  # m below the top: where those raised side grips hold. Not less: the pads are ~2 cm
#                              thick, and at 1.2 cm the fingers held only the very top of a sock bundle (robot
#                              2026-12-01) -- too little to stall them, so it read as a miss. Replace: (b) + (a)
FIT_BACK_PREFER = 0.01  # m: grips the finger fit backed out of the hand less than this are checked first. Provenance:
#                         twin tall cup 2026-12-03 (pinched high, tipped out). Replace: (a) outcome vs back_m
PART_PINCH = 0.01  # m: an item wider than the grip's width + this across the fingers is pinched by a part (no
#                    finger fit). Provenance: tray-rim grips (demo 2). Replace: the skill's own contact width
SHAPE_GRIP_DEEPER = 0.015  # m: shallow shape-only side grips aim this far past the centre (item deep in the hand).
#                            Provenance: A1 robot can tries 2026-12-01 (25 deg pads popped it out). Replace: (a)
SHALLOW_TILTS = (0.0, 10.0)  # deg: tried first for shape-only side grips (same provenance). Replace: (a) + (c)
PICK_TILTS_DEG = (0.0, 25.0, 50.0)  # deg downward tilts of the side grips (candidate grid, MOT-11). Replace: (c)
PICK_AZIMUTHS_DEG = (0.0, -35.0, 35.0, -65.0, 65.0)  # deg off the shoulder bearing (candidate grid). Replace: (c)
PRE_GRASP_M = 0.09  # m: the pre-grasp stands this far back along the approach (fingers ~8 cm + staging). Replace:
#                     finger length (FingerProfile) + k x pose_std, once (a) says what margin the real arm needs
GRIP_CONE_DEG = 15.0  # deg: how far a grip's approach may turn while checking it
# ==========================================================================================================


def pick_options(center_base, height: Optional[float] = None, item_yaw: Optional[float] = None,
                 footprint: Optional[Sequence[float]] = None,
                 tilts_deg: Sequence[float] = PICK_TILTS_DEG, azimuths_deg: Sequence[float] = PICK_AZIMUTHS_DEG,
                 top_down: bool = True, pre: float = PRE_GRASP_M, lift: float = PICK_LIFT_M,
                 cone_deg: float = GRIP_CONE_DEG, top_depth: float = TOP_GRIP_DEPTH, mount_base=MOUNT_BASE_XY,
                 deeper: float = 0.0, face_mount=None) -> List[GripOption]:
    """Grip options for picking an upright item centred at `center_base` (base_link frame), `height`
    tall:
    - side pinches across the middle, coming from the robot's side (bearing from the shoulders,
      turned by each azimuth so a blocked side has alternatives) at a few downward tilts; the
      fingers open horizontally; for a box (item_yaw given) also square to each face that
      faces the robot, so the fingers close straight across it -- with `footprint` (the box's
      x / y size in its own frame) those hold the near end, `top_depth` in from the face;
    - top-down near the top, fingers along the item's faces (item_yaw) or across the bearing.
    `deeper`: side grips aim this far past the item's centre along the approach, so an error short
    of it lands the item toward the palm (closing then pushes it in) instead of at the fingertips
    (where a round item wedges out). `face_mount`: the grabbing arm's shoulder (base_link xy): a box's
    faces are offered as they face it (default: from `mount_base`).
    Each: pre-grasp `pre` m back along the approach, grasp, lift `lift` m straight up. The checks
    hold each option's exact rotation, so offer several and let the chooser pick."""
    c = np.asarray(center_base, float)
    b = c[:2] - np.asarray(mount_base)
    bearing = math.atan2(b[1], b[0])
    up = np.array([0.0, 0.0, 1.0])
    grips = []
    heads = [(bearing + math.radians(az), f"@{az:+.0f}" if az else "", 0.0) for az in azimuths_deg]
    if item_yaw is not None:
        # a box only fits between the fingers across one face: also come in square to its faces
        # (the ones facing the robot), so the fingers close straight across the box. Only those:
        # a slanted pinch closes on two edges, holds loosely and turns the box as it closes.
        heads = []
        fb = c[:2] - np.asarray(face_mount if face_mount is not None else mount_base, float)[:2]
        face_bearing = math.atan2(fb[1], fb[0])
        for k in range(4):
            h = item_yaw + k * math.pi / 2
            off = (h - bearing + math.pi) % (2 * math.pi) - math.pi
            if abs((h - face_bearing + math.pi) % (2 * math.pi) - math.pi) < math.radians(BOX_FACE_MAX_DEG):
                half = footprint[k % 2] / 2 if footprint is not None else 0.0
                heads.append((bearing + off, f"@f{k}", max(0.0, half - top_depth)))
    lifts = [0.0]
    if height is not None and height < SHORT_ITEM:
        lifts += [height / 2 - d for d in SIDE_FROM_TOP if height / 2 - d > 0.003]
    from roplay.motion.grasp_search import _side_tilt_max  # (the grip trials' probe cap; unset = none)

    tilts_deg = [t for t in tilts_deg if t <= _side_tilt_max()]
    for (h, htag, back), dz, t in ((hd, dz, t) for hd in heads for dz in lifts for t in tilts_deg):
        ztag = f"^{dz * 1e3:.0f}" if dz else ""
        r = math.radians(t)
        a = np.array([math.cos(h) * math.cos(r), math.sin(h) * math.cos(r), -math.sin(r)])
        f = np.cross(up, a)
        f = f / np.linalg.norm(f)
        for sign, tag in ((1.0, ""), (-1.0, "~")):  # rolled 180 deg: wrist camera on the other side
            g = c - back * np.array([math.cos(h), math.sin(h), 0.0])  # near end of a long box
            g = g + deeper * np.array([math.cos(h), math.sin(h), 0.0]) + dz * up
            grips.append((f"side{t:.0f}" + htag + ztag + tag, a, sign * f, False, g))
    if top_down:
        # a box: fingers across one pair of faces or the other. A round item can be pinched from
        # above at any turn: also the diagonals, so a neighbour or a bin wall beside the fingers
        # still leaves a way in
        yaws = [item_yaw, item_yaw + math.pi / 2] if item_yaw is not None else \
            [bearing + math.pi / 2, bearing, bearing + math.pi / 4, bearing - math.pi / 4]
        for n, yw in enumerate(yaws):
            for sign, tag in ((1.0, ""), (-1.0, "~")):
                grips.append((f"top{'abcd'[n]}{tag}", np.array([0.0, 0.0, -1.0]),
                              sign * np.array([math.cos(yw), math.sin(yw), 0.0]), True, c))
    out = []
    for name, a, f, top, g in grips:
        g = np.array(g, float)
        if top and height is not None:
            g[2] = c[2] + max(0.0, height / 2 - top_depth)
        out.append(GripOption(name=name, finger=f, waypoints=[
            Waypoint(g - pre * a, a, cone_deg), Waypoint(g, a, cone_deg), Waypoint(g + lift * up, a, cone_deg)]))
    return out


LIFT_CUT_STEPS = 6  # halvings when a blocked lift is lowered (~1.5 mm on a 9 cm range)


def _straight_lift(opt: GripOption) -> Optional[float]:
    """The rise (m) of a grip's third waypoint straight above its grasp (a pick's lift), else None."""
    if len(opt.waypoints) != 3:
        return None
    g, up = np.asarray(opt.waypoints[1].pos, float), np.asarray(opt.waypoints[2].pos, float)
    rise = float(up[2] - g[2])
    return rise if rise > 1e-6 and np.linalg.norm(up[:2] - g[:2]) <= 1e-6 else None


def clear_options(options: Sequence[GripOption], clearance, base_pose, base_z: float,
                  item: Sequence[str] = (), ride: Sequence[str] = (), push: bool = False,
                  min_lift: Optional[float] = None, tip_back: float = 0.0) -> Tuple[List[int], List[str]]:
    """Which grips have a clear approach (ghost gripper sweep in the scene)? Returns the indices
    kept and a reason per dropped grip. Grips without a full rotation are kept unchecked.
    min_lift (a pick: PICK_LIFT_MIN, its item off what it stands on): a grip whose way in is clear
    but whose straight lift runs into something overhead (the deck above a shelf's: 12-13, every can grip's wrist
    camera came within 13-17 mm of the band above the 79 cm deck at the 12 cm lift, the gate's gap is 20) lifts
    only as high as stays clear, never under min_lift -- as a person lifts a can off a shelf just enough to slide
    it out. Sets that grip's lift waypoint. None: lifts as given (places, drops, pushes).
    tip_back (m, > 0: the clearance checks fingertips end-on, `Clearance.tips`): a grip whose fingertips would stand
    on a surface of the item ahead of them (a tray's floor inside the rim it pinches) backs out along its approach
    until they keep the touch gap, at most this far (the pads then still cover pad_min_engage of what they pinch);
    all its waypoints move with it."""
    keep, why = [], []
    c, s = math.cos(base_pose[2]), math.sin(base_pose[2])
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    for i, opt in enumerate(options):
        Rb = opt.rotation()
        if Rb is None:
            keep.append(i)
            continue
        R = Rz @ Rb
        poses = [(p, R) for p, _ in world_waypoints(opt.waypoints, base_pose, base_z)]
        v, what = clearance.sweep(poses, item, ride=ride, any_part=push)
        if v < 0 and tip_back > 0.0 and not push and str(what).endswith(" tip)"):
            moved = _tip_back(opt, clearance, base_pose, base_z, R, item, ride, tip_back)
            if moved is not None:
                opt.waypoints, poses = moved
                v, what = clearance.sweep(poses, item, ride=ride)
        rise = _straight_lift(opt) if (v < 0 and min_lift is not None and not push) else None
        if rise is not None and rise > min_lift + 1e-4:
            cut = _cut_lift(opt, clearance, poses, rise, min_lift, item, ride)
            if cut is not None:
                g = opt.waypoints[1].pos
                wp = opt.waypoints[2]
                opt.waypoints[2] = Waypoint(np.array([g[0], g[1], g[2] + cut]), wp.approach, wp.cone_deg)
                v = 0.0
        if v >= 0:
            keep.append(i)
        else:
            why.append(f"{opt.name}: gripper {(-v) * 1e3:.0f} mm too close to {what}")
    return keep, why


TIP_BACK_STEP = 0.001  # m per try when a grip backs out to keep its fingertips off the item (clear_options tip_back)


def _tip_back(opt: GripOption, clearance, base_pose, base_z: float, R, item, ride, most: float):
    """The grip backed out along its approach by the least multiple of TIP_BACK_STEP (<= `most`) after which no
    fingertip stands on the item end-on (a tip violation no longer the worst one), as (waypoints, world poses);
    None if none does."""
    a = opt.waypoints[1].approach
    if a is None:
        return None
    a = np.asarray(a, float) / max(1e-9, float(np.linalg.norm(a)))
    for k in range(1, int(round(most / TIP_BACK_STEP)) + 1):
        b = k * TIP_BACK_STEP
        wps = [Waypoint(np.asarray(wp.pos, float) - b * a, wp.approach, wp.cone_deg) for wp in opt.waypoints]
        poses = [(p, R) for p, _ in world_waypoints(wps, base_pose, base_z)]
        v, what = clearance.sweep(poses, item, ride=ride)
        if v >= 0 or not str(what).endswith(" tip)"):
            return wps, poses
    return None


def _cut_lift(opt: GripOption, clearance, poses, rise: float, min_lift: float, item, ride) -> Optional[float]:
    """The highest straight lift in [min_lift, rise) whose sweep is clear (the way in clear too), less the planners'
    slack over the gate's gap (ik.PLAN_SLACK: the arm's own check keeps COLLISION_GAP), never under min_lift; else
    None. (A lift cut to exactly the ghost's gap put the wrist camera 21 mm from the deck above, and the arm check's
    23 mm refused the grip; straight down from under a deck, each mm lower is a mm more gap.)"""
    from roplay.motion.ik import PLAN_SLACK

    z = np.array([0.0, 0.0, 1.0])

    def clear(h: float) -> bool:
        p = [poses[0], poses[1], (poses[1][0] + h * z, poses[1][1])]
        return clearance.sweep(p, item, ride=ride)[0] >= 0

    if not clear(min_lift):
        return None
    lo, hi = min_lift, rise
    for _ in range(LIFT_CUT_STEPS):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if clear(mid) else (lo, mid)
    return max(min_lift, lo - PLAN_SLACK)


# --- the whole thing for one item ---------------------------------------------------------
@dataclass
class GrabPlan:
    ok: bool
    stance: Optional[Stance]
    option: Optional[GripOption]
    check: Optional[Check]
    grip_width: float
    notes: List[str] = field(default_factory=list)
    tried: int = 0
    touch: Tuple[str, ...] = ()  # what the check let the fingers touch (GrabPlanner.recheck checks again with it)


UNSEEN_PLAN_MARGIN = 0.01  # m: a planned reach keeps this further from unseen space than the gate needs
PICK_LIFT = PICK_LIFT_M  # m: the pick's straight lift (shared.PICK_LIFT_M)
PICK_LIFT_MAX = 0.25  # m: never more (a neighbour taller than that: the carry plans around it)
LIFT_NEAR = 0.06  # m: things this close to the item count for the lift (a wall it stands by)
LIFT_CLEAR = 0.03  # m: its bottom clears their top by this
PICK_LIFT_MIN = LIFT_CLEAR  # m: the least straight lift when the usual one is blocked overhead (a shelf's deck above):
#                            the item's bottom clears what it stands on by LIFT_CLEAR; the rehearsal judges the rest

REFINE_STEPS = 3  # base nudges toward a just-out-of-reach waypoint
REFINE_MAX = 0.10  # m: misses bigger than this aren't "just" out of reach (a 10 cm box held from above missed a bin by 6.2 cm)
REACH_SAMPLES = 12  # poses checked along the dry-run reach (and along the glide after it)
REACH_GAP = 0.003  # m: closer than this to anything on the reach or the glide = a sweep into it
TORSO_REFITS = 3  # whole-body re-solves of the lean per stance (one per waypoint that falls short)
TORSO_REFIT_MAX = 0.20  # m: further than this out of reach isn't worth a lean


FIT_CHUNKS = 3  # fit_fingers' misses split this many ways (the parent + workers, rehearse_par)
FIT_PAR_MIN = 24  # fewer misses than this: all here (a fork costs ~10 ms)
FLOOR_MARGIN = 0.001  # m: the finger fit backs a grip out so the gripper clears what the item stands on by the planner's
#                       gap (floor_gap) + this (numerics: the checks compare their own MuJoCo distances with their gaps)


def floor_gap() -> float:
    """The gap (m) every planner check keeps between the gripper and what the item stands on: the stricter of the ghost
    check's (clearance.GAP: the rehearsal gate's 20 mm) and the arm IK's (ik.COLLISION_GAP: 23 mm, the gate's + the
    planners' slack; the stage-1 exact check and verify_in_scene hold it at the grasp). Read at call time: a session
    that widens a gap widens this one with it."""
    from roplay.motion import clearance, ik

    return max(float(clearance.GAP), float(ik.COLLISION_GAP))
# (FIT_BACK_PREFER / PART_PINCH / SHAPE_GRIP_DEEPER / SHALLOW_TILTS: with the interim grasp heuristics above)


def _lift_at_least(waypoints: Sequence[Waypoint], lift: float) -> List[Waypoint]:
    """A skill grip's waypoints with its lift (the third, straight up from the grasp) raised to at least `lift`
    (GrabPlanner.lift_clear: over a bin wall / tall neighbour within LIFT_NEAR). MOT-13 (audit 12-08): the skill path
    kept the skill's own lift (default PICK_LIFT) and so carried an item 5 mm over an 11.6 cm rim (12-05). A push
    (no upward lift) and grips without a lift waypoint are left as they are."""
    wps = list(waypoints)
    if len(wps) < 3:
        return wps
    g, up = np.asarray(wps[1].pos, float), np.asarray(wps[2].pos, float)
    rise = float(up[2] - g[2])
    if rise <= 1e-6 or rise >= lift or np.linalg.norm(up[:2] - g[:2]) > 1e-6:
        return wps
    wps[2] = Waypoint(np.array([up[0], up[1], g[2] + lift]), wps[2].approach, wps[2].cone_deg)
    return wps


class GrabPlanner:
    """Plan a pick for one item in a twin of the scene: grip options for every arm -> drop those
    whose approach isn't clear (ghost gripper) -> stance search over the rest -> real IK check of
    the best stance per arm x grip until one passes."""

    def __init__(self, profile: EmbodimentProfile, scene_model: mujoco.MjModel, chooser: Optional[StanceChooser] = None,
                 iks: Optional[Mapping[str, "ArmIK"]] = None, allow_base: bool = True,  # noqa: F821
                 allow_torso: bool = True, arms: Optional[Sequence[str]] = None):
        """allow_base False: never shift the base (stationary demo). allow_torso False: keep the
        torso where it is. arms: the arms it may use (default all)."""
        from roplay.motion.ik import ArmIK

        self.profile, self.m = profile, scene_model
        self.allow_base, self.allow_torso = allow_base, allow_torso
        self.arms = list(arms) if arms else None
        self.chooser = chooser or StanceChooser(profile)
        self.iks = dict(iks) if iks else {a: ArmIK(profile, scene_model, a) for a in profile.arms}
        self._ghosts: Dict[Tuple[str, float], list] = {}
        self._torso_pass = False  # inside the leaning pass of plan_with
        self._prune_reach = False  # plan_with(prune_reach=True) running: checks skip provably unreachable waypoints
        # optional grip ranking from data (Track D): anything with weight(option_name, kind) in (0, 1];
        # it only reorders the stances to check within a pass, never adds or removes grips
        self.prior = None
        self._kind: Optional[str] = None
        self._shape: Optional[str] = None  # the item's shape for the prior: "box" (a yaw) / "cylinder"
        self._roundness: Optional[Tuple[float, float]] = None  # a superquadric item's (e1, e2): the finger fit's shape
        self._near: Tuple[str, ...] = ()  # the plan's `near` (things it may come close to): the fit then keeps no floor
        self._skill_grips = False  # the plan's grips come from a skill (their width: the skill's contact width)
        self._min_lift: Optional[float] = None  # a pick's least lift (plan_with lowers a lift blocked overhead to it)
        self.keepout = None  # space the eyes didn't see (roplay.sim.keepout.KeepOut): the gate's rule, checked on the reach
        self._ko_pts: Dict[str, tuple] = {}
        self._tiks: Dict[str, "ArmIK"] = {}  # noqa: F821 -- whole-body (arm + torso) solvers, built on first use
        # optional hooks set from outside, declared here (MOT-41: a typo in a setter no longer silently disables one)
        self.leg_planner = None  # a split rehearsal's cuRobo service (roplay.sim.curobo_legs), else None
        self.fit_memo: Optional[Dict] = None  # finger fits keyed by their inputs (roplay.sim.rehearse), else None
        # the base's obstacle stop as it will see a base move from here: a callable giving the obstacles its watch sees
        # now (base frame xy, runtime.navigation.watch.ObstacleWatch.obstacles of the robot's latest sweeps), or None
        # (no LiDAR on this backend). A stance whose base move the stop would cut short is checked where it would end
        # (_fit_stop: the plan's notes say so)
        self.stop_obstacles = None
        self._stop_now = None  # (inside _verify) the obstacles for this plan's base moves
        from roplay.motion.grasp_search import attach  # (hook) shape-only picks: sampled grips, cheap filter first

        self.search = attach(self)  # None when $ROPLAY_GRASP_SEARCH=0: the hand-made grip families as before

    def _tip_back_max(self) -> float:
        """How far (m) a grip may back out to keep its fingertips off the item end-on (clear_options tip_back). A grip's
        grasp point is where its pads' root is to touch (the TCP: the pads reach pad_len ahead of it); backed out, the
        contact points it was built on move along the pads toward the tips, and stay on them up to pad_len - pad_tol
        (the finger calibration's)."""
        from roplay.motion.fingers import _calib_id, calibration

        cal = calibration(_calib_id(self.profile))
        return max(0.0, float(cal["pad_len_m"]) - float(cal["pad_tol_m"]))

    def ghost(self, arm: str, width: float, pads_only: bool = True):
        """The ghost gripper open `width`. pads_only: only the distal pads may touch the item (a grip
        the finger fit placed); False: the whole finger may (a grip pinching a part of something --
        a tray's rim -- or a held item's release, which the fit doesn't model)."""
        from roplay.motion.clearance import ghost_gripper

        key = (arm, round(width, 3), pads_only)
        if key not in self._ghosts:
            self._ghosts[key] = ghost_gripper(self.profile, self.chooser.m, arm, width,
                                              pad_len=None if pads_only else float("inf"))
        return self._ghosts[key]

    def plan(self, qpos: np.ndarray, item: str, center_world, height: float, width: float,
             item_yaw_world: Optional[float], base_pose, venue=None, torso_now=None, arm_q=None,
             arms: Optional[Sequence[str]] = None, max_checks: int = 6,
             footprint: Optional[Sequence[float]] = None, skill=None,
             extents: Optional[Sequence[float]] = None, ride: Sequence[str] = (),
             near: Sequence[str] = (), avoid: Sequence[str] = (), only: Optional[str] = None,
             kind: Optional[str] = None, pose_std: Optional[float] = None,
             roundness: Optional[Sequence[float]] = None) -> GrabPlan:
        """qpos: the scene now (robot at base_pose); item: its body name; width: across the item
        where the fingers close (cylinder diameter / box short side); footprint: a box's x / y
        size in its own frame (lets side grips hold the near end of a long box).
        skill + extents (the item's full x / y / z): grips come from the SkillPackage's grasps
        adapted to this item (`skill_grips`); otherwise from the shape alone (`pick_options`).
        ride: things that move with the item once in contact (cups on a tray being slid): avoided
        on the way in, ignored after contact (by the IK too, via ArmIK.held).
        near: things the gripper may come within the touch gap of, like the item itself (the
        table under a low rim being pinched).
        avoid: grip families (`grip_log.grip_key`) not to use: they missed this item already, or
        keep failing on its kind. only: this exact grip and no other (the real pick runs the grip
        its rehearsal passed with). kind: the item's kind (its label), for the grip prior.
        pose_std: the item's position spread (1 sigma, m) from perception: the open fingers keep
        2 sigma from it on each side (fingers.side_clearance); None = as seen (the twin's truth).
        roundness: an upright superquadric item's (e1, e2) (sim/superquadric.py; the eyes' tier between the
        primitives and a blob): the fingers fit its surface, not its bounding box's; the grip prior takes the
        primitive it is nearest (round footprint: a cylinder, else a box). None: a box / cylinder."""
        self._kind = kind
        self._near = tuple(near)
        self._skill_grips = skill is not None
        self._roundness = tuple(float(e) for e in roundness) if roundness is not None else None
        self._shape = "cylinder" if item_yaw_world is None else "box"
        size = extents if extents is not None else (footprint if footprint is not None else None)
        if self._roundness is not None and size is not None:
            from roplay.sim.superquadric import nearest_primitive

            self._shape = nearest_primitive(size, self._roundness)
        try:
            return self._plan(qpos, item, center_world, height, width, item_yaw_world, base_pose, venue, torso_now,
                              arm_q, arms, max_checks, footprint, skill, extents, ride, near, avoid, only, pose_std)
        finally:
            self._kind = self._shape = self._roundness = None
            self._near = ()
            self._skill_grips = False
            self._min_lift = None

    def _plan(self, qpos, item, center_world, height, width, item_yaw_world, base_pose, venue, torso_now, arm_q,
              arms, max_checks, footprint, skill, extents, ride, near, avoid, only, pose_std=None) -> GrabPlan:
        from roplay.motion.grip_log import grip_key

        def allowed(opts: List[GripOption]) -> List[GripOption]:
            if only is not None:  # (a name, or a rehearsed grip's geometry: grasp_search.RehearsedGrip, by its name here)
                return [o for o in opts if o.name == getattr(only, "name", only)]
            return [o for o in opts if grip_key(o.name) not in set(avoid)]

        d = mujoco.MjData(self.m)
        d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, d)
        base_z = float(d.body(self.profile.base_frame).xpos[2])
        x, y, yaw = base_pose
        c, s = math.cos(yaw), math.sin(yaw)
        w = np.asarray(center_world, float)
        pb = np.array([c * (w[0] - x) + s * (w[1] - y), -s * (w[0] - x) + c * (w[1] - y), w[2] - base_z])
        iy = None if item_yaw_world is None else item_yaw_world - yaw
        arms = list(arms or self.arms or self.profile.arms)
        widest = max_opening(self.profile, self.profile.arms[arms[0]].end_effector)
        if skill is not None:
            from roplay.motion.skill_grips import skill_grip_options

            if extents is None:
                raise ValueError("a skill-driven plan needs the item's extents")
            base_opts = skill_grip_options(skill, pb, extents, iy)
            width = max((o.width or 0.0) for o in base_opts) if base_opts else width
        grip = float(min(widest, width + FALLBACK_OPEN_MARGIN_M))  # (grips the finger fit can't place: as before)
        # the item's shape for the finger fit: a box (yaw known) or an upright round item
        if extents is not None:
            ext = tuple(float(v) for v in extents)
        elif footprint is not None:
            ext = (float(footprint[0]), float(footprint[1]), float(height or 0.0))
        else:
            ext = (float(width), float(width), float(height or 0.0))
        fit_notes: List[str] = []

        def fitted(opts: List[GripOption]) -> List[GripOption]:
            if ext[2] <= 0.0 or min(ext[:2]) <= 0.0:
                return opts  # no size to fit the fingers to
            kept, why = self.fit_fingers(opts, pb, ext, iy, pose_std, roundness=self._roundness)
            fit_notes.extend(why)
            return kept

        lift = self.lift_clear(d, item, w, height)
        self._min_lift = min(lift, PICK_LIFT_MIN)  # (a lift blocked overhead may be cut down to this, plan_with)
        if skill is None and self.search is not None:  # (hook) roplay.motion.grasp_search: two-stage search; the
            # hand-made families below only when its candidates all failed the checks (never worse than before)
            found = self.search.plan(qpos, item, w, height, width, item_yaw_world, base_pose, venue, torso_now, arm_q,
                                     arms, footprint, extents, lift, near, ride, avoid, only,
                                     lambda opts: fitted(allowed(opts)), grip, pose_std, fit_notes)
            if found.ok or not self.search.fall_back(found):
                return found
            fit_notes.clear()
        options: List[GripOption] = []
        for a in arms:
            if skill is not None:
                opts = [GripOption(_lift_at_least(o.waypoints, lift), o.name, None, o.finger, o.width) for o in base_opts]
            else:
                opts = pick_options(pb, height, iy, footprint, face_mount=self._shoulder_base(d, a, base_pose), lift=lift)
                for o in opts:
                    o.width = width
            for o in opts:
                o.arm = a
                o.name = f"{a[0]}:{o.name}"
            options += opts
        push = skill is not None and bool(skill.grasps) and all(g.kind == "push" for g in skill.grasps)
        if skill is None:
            # shape-only: shallow side grips with the item deep in the hand first. Steeper pads on a
            # smooth round item wedge it out (A1 robot tries, 2026-12-01: a can at 25 deg popped out
            # every time); fall back to the full set only when nothing shallow fits
            first: List[GripOption] = []
            for a in arms:
                for o in pick_options(pb, height, iy, footprint, tilts_deg=SHALLOW_TILTS, top_down=False,
                                      deeper=SHAPE_GRIP_DEEPER, face_mount=self._shoulder_base(d, a, base_pose),
                                      lift=lift):
                    o.arm, o.width, o.name = a, width, f"{a[0]}:{o.name}"
                    first.append(o)
            first = fitted(allowed(first))
            plan = self.plan_with(qpos, first, (item, *near), grip, w, base_pose, venue, torso_now, arm_q, max_checks,
                                  ride=ride) if first else None
            if plan is not None and plan.ok:
                return plan
        n_all = len(options)
        options = allowed(options)
        if not options:
            why = f"grip {only} isn't available" if only else f"all {n_all} grips already missed or keep failing"
            return GrabPlan(False, None, None, None, grip, [why])
        if not push:
            n_allowed = len(options)
            options = fitted(options)
            if not options:
                close = any("need a closer look" in n for n in fit_notes)
                why = (f"need a closer look: the item's position is only known to +-{pose_std * 1e3:.0f} mm, too "
                       f"loose for the fingers on every grip" if close else
                       f"none of the {n_allowed} grips fits the fingers around it")
                return GrabPlan(False, None, None, None, grip, list(dict.fromkeys(fit_notes))[-6:] + [why])
        plan = self.plan_with(qpos, options, (item, *near), grip, w, base_pose, venue, torso_now, arm_q, max_checks,
                              ride=ride, push=push)
        if fit_notes:
            plan.notes = list(dict.fromkeys(fit_notes))[-6:] + plan.notes
        return plan

    def lift_clear(self, d: mujoco.MjData, item: str, center_world, height: Optional[float]) -> float:
        """How far a pick lifts the item straight up before anything else: PICK_LIFT, or more, so its
        bottom clears by LIFT_CLEAR the top of whatever stands within LIFT_NEAR of it (a bin's wall, a
        tall neighbour) -- as a person lifts a thing out from beside a wall before moving it. Robot
        day 12-05: a cube 2 mm from the bin's 11.6 cm wall, lifted 12 cm, carried its bottom 5 mm over the
        rim and touched it on the way in (the rehearsal gate refused every grip)."""
        m = self.m
        if height is None or not height:
            return PICK_LIFT
        try:
            bid = m.body(item).id
        except KeyError:
            return PICK_LIFT
        mine = [g for g in range(m.ngeom) if m.geom_bodyid[g] == bid and (m.geom_contype[g] or m.geom_conaffinity[g])]
        if not mine:
            return PICK_LIFT
        bottom = float(center_world[2]) - float(height) / 2
        top = -np.inf
        ft = np.zeros(6)
        robot = ("arm_", "gripper_") + ROBOT_BODY
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            if b == bid or not (m.geom_contype[g] or m.geom_conaffinity[g]) or m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
                continue
            name = m.body(b).name
            if name.startswith(robot) or name.startswith("table"):  # (the name: a mesh table's rbound top would
                continue  # count it; tops from geom_aabb (MOT-14) change rehearsed lifts -- deferred to a golden review)
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                t = float(d.geom_xpos[g][2] + np.abs(d.geom_xmat[g].reshape(3, 3)[2]) @ m.geom_size[g])
            else:
                t = float(d.geom_xpos[g][2] + m.geom_rbound[g])
            if t <= bottom + 1e-3:
                continue  # what the item stands on (the table, by geometry not by name: MOT-15) or lower
            if t <= bottom + PICK_LIFT - LIFT_CLEAR:
                continue  # lower than the usual lift clears anyway
            if min(mujoco.mj_geomDistance(m, d, gi, g, LIFT_NEAR, ft) for gi in mine) < LIFT_NEAR:
                top = max(top, t)
        return float(min(PICK_LIFT_MAX, max(PICK_LIFT, top + LIFT_CLEAR - bottom)))

    def _shoulder_base(self, d: mujoco.MjData, arm: str, base_pose) -> Optional[np.ndarray]:
        """The arm's shoulder (its first joint's body), base_link xy, in the scene `d` (kinematics done)."""
        ik = self.iks.get(arm)
        if ik is None:
            return None
        p = d.body(ik.shoulder_body).xpos
        x, y, yaw = base_pose
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array([c * (p[0] - x) + s * (p[1] - y), -s * (p[0] - x) + c * (p[1] - y)])

    def fit_fingers(self, options: Sequence[GripOption], center_base, extents: Sequence[float],
                    yaw: Optional[float], pose_std: Optional[float] = None,
                    roundness: Optional[Sequence[float]] = None) -> Tuple[List[GripOption], List[str]]:
        """Fit each grip's fingers around the item (`fingers.fit_grip`, from the gripper model's finger
        faces): the opening the approach uses (each finger clears the item by the side margin at
        every depth it reaches into the hand: max(side_min, 2 sigma)), the grasp point moved back
        along the approach as little as needed for the pads (not the finger roots of a V-open
        gripper) to meet the item first, and the reading the fingers should stall at. Sets
        open_m / stall_m / back_m and shifts the waypoints; a grip that can't fit is dropped (why).
        center_base / yaw: the item in base_link (yaw None = round); extents: full x / y / z; roundness: an
        upright superquadric's (e1, e2) (its surface, turned by yaw), None: a box / cylinder."""
        from roplay.motion.fingers import item_points, side_clearance, width_spread

        pts = item_points(center_base, extents, yaw, roundness=roundness)
        side = side_clearance(self.profile, pose_std)
        wstd = width_spread(pose_std, "superquadric" if roundness is not None else ("cylinder" if yaw is None else "box"))
        side0 = side_clearance(self.profile, None)
        kept: List[GripOption] = []
        why: List[str] = []
        # an optional memo (a split rehearsal's step-4 planner keeps one per look: its tries fit the same item to
        # the same grips): the fit is a function of exactly these numbers, so a hit is the same answer
        memo = getattr(self, "fit_memo", None)
        item_key = (bool(self._near), self._skill_grips, np.asarray(center_base, float).tobytes(), tuple(float(e) for e in extents),
                    None if yaw is None else float(yaw), None if pose_std is None else float(pose_std),
                    None if roundness is None else tuple(float(e) for e in roundness))
        # each grip's fit: from the memo, else worked out (`_fit_one`, a pure function of the option and the
        # item: the misses may be worked out ahead in worker processes, roplay.sim.rehearse_par.ordered)
        res: List = [None] * len(options)
        keys: List = [None] * len(options)
        todo: List[int] = []
        for i, o in enumerate(options):
            Rb = o.rotation()
            if Rb is None or o.arm is None:
                res[i] = ("pinch",)  # (kept as it is)
                continue
            if memo is not None:
                keys[i] = (item_key, o.arm, o.name, o.width, Rb.tobytes(),
                           tuple((np.asarray(wp.pos, float).tobytes(), None if wp.approach is None else
                                  np.asarray(wp.approach, float).tobytes(), wp.cone_deg) for wp in o.waypoints))
                res[i] = memo.get(keys[i])
            if res[i] is None:
                todo.append(i)
        if todo:
            from roplay.sim.rehearse_par import ordered

            n = FIT_CHUNKS if len(todo) >= FIT_PAR_MIN else 1
            chunks = [todo[j::n] for j in range(n)]

            def fit_chunk(idx):
                return [self._fit_one(options[i], pts, extents, side, side0, pose_std) for i in idx]

            for idx, got in zip(chunks, ordered(fit_chunk, chunks, kind="fit"), strict=True):
                for i, r in zip(idx, got, strict=True):
                    res[i] = r
                    if memo is not None:
                        memo[keys[i]] = r
        for o, r in zip(options, res, strict=True):
            if r[0] == "fail":
                why.append(r[1])
            elif r[0] == "pinch":
                kept.append(o)
            else:
                o.waypoints = [Waypoint(p.copy(), None if a is None else a.copy(), c) for p, a, c in r[1]]
                o.open_m, o.stall_m, o.back_m = r[2][:3]
                o.side_m = r[2][3] if len(r[2]) > 3 else None
                o.out_front_m = r[2][4] if len(r[2]) > 4 else 0.0  # (> 0: short of the hold line, the floor's doing)
                o.width_std = wstd
                kept.append(o)
        return kept, why

    def _fit_one(self, o: GripOption, pts, extents, side: float, side0: float, pose_std) -> Tuple:
        """One grip's finger fit (fit_fingers), as the memo keeps it: ("pinch",) / ("fail", why) / ("fit", waypoints
        as (pos, approach, cone) arrays, (open_m, stall_m, back_m)). Changes nothing (o included)."""
        from roplay.motion.fingers import centre_offset, finger_profile

        Rb = o.rotation()
        fp = finger_profile(self.m, self.profile, o.arm)
        # calibration hook (unmeasured 12-08: 0, fingers.CALIB_DEFAULTS): the closing centre sits off the TCP along
        # the finger axis -> aim the TCP so that centre, not the TCP, is on the item. Read at the opening the fit
        # chooses (MOT-22): a first guess, then once more at the fit's own open_m if that moves it (> 0.5 mm)
        widest = spec_max_opening(fp.spec)
        guess = min(widest, (o.width or min(extents[:2])) + FALLBACK_OPEN_MARGIN_M)
        off = centre_offset(self.profile, guess)
        floor = None if self._near else float(np.min(pts[:, 2]))  # what the item stands on: its lowest point
        out = self._fit_at(o, Rb, fp, pts, side, side0, pose_std, off, self._floor_back(o, Rb, off, floor, guess))
        if out[0] == "fit":
            off2 = centre_offset(self.profile, out[2][0])
            b2 = self._floor_back(o, Rb, off2, floor, out[2][0])
            if abs(off2 - off) > 5e-4 or b2 > out[2][2] + 1e-9:
                # (the gripper at the fit's own opening reaches lower than at the first guess: from there)
                out = self._fit_at(o, Rb, fp, pts, side, side0, pose_std, off2, b2)
        return out

    def _floor_back(self, o: GripOption, Rb, off: float, floor: Optional[float], width: float) -> float:
        """How far (m) the grasp must back out along the approach so the open gripper's lowest point (the ghost
        gripper at `width`, turned by Rb) keeps the planner's gap (floor_gap: the ghost's and the arm IK's) from
        `floor`, the item's lowest point (what it stands on: the table, a shelf, a bin's floor). 0 when it already
        does; inf for an approach that backing out doesn't raise (level). The finger fit starts there: deeper, the
        ghost check and the arm IK refuse the grip anyway (12-11 mat: every top grip on a 36-47 mm ball / sock was
        fitted with the fingertips 6 mm over the table and refused; backed out ~20 mm they fit and pass).
        No floor (the plan may come close to something besides the item, `near`): 0, as before."""
        if floor is None:
            return 0.0
        from roplay.motion import clearance

        g = np.asarray(o.waypoints[1].pos, float) - off * Rb[:, 1]
        low = clearance.ghost_lowest(self.ghost(o.arm, float(width), pads_only=True), Rb)
        need = floor + floor_gap() + FLOOR_MARGIN - (float(g[2]) + low)
        if need <= 0.0:
            return 0.0
        rise = -float(Rb[2, 2])  # m the grasp rises per m backed out
        return need / rise if rise > 1e-3 else math.inf

    def _fit_at(self, o: GripOption, Rb, fp, pts, side: float, side0: float, pose_std, off: float,
                back_min: float = 0.0) -> Tuple:
        """_fit_one with the closing centre `off` m along the finger axis (calib centre_offset), backed out at least
        `back_min` (_floor_back)."""
        from roplay.motion.fingers import fit_grip

        wps = [Waypoint(np.asarray(wp.pos, float) - off * Rb[:, 1], wp.approach, wp.cone_deg) for wp in o.waypoints]
        P = (pts - np.asarray(wps[1].pos, float)) @ Rb
        ys = P[np.abs(P[:, 0]) <= fp.x_half, 1]
        span = float(ys.max() - ys.min()) if len(ys) else 0.0
        if o.width and span > o.width + PART_PINCH and (self._skill_grips or span + 2 * side0 > spec_max_opening(fp.spec)):
            # the fingers pinch a part of it (a tray's rim), not across it: no item-wide fit. A shape-only grip's width
            # is the item's narrow side: one closing across a box's long side that fits whole between the open fingers
            # is fitted as it is (12-11 mat: the 82 x 43 mm sock's long-side top grips were taken for a rim pinch, the
            # ghost opened at 73 mm onto the 82 mm box and refused every one)
            return ("pinch",)
        if not math.isfinite(back_min):
            return ("fail", f"{o.name}: level, the gripper can't keep {floor_gap() * 1e3:.0f} mm from what it "
                            f"stands on at this height")
        bands: Dict = {}  # the item's bands per depth, shared by the fits below (same points)
        f, w = fit_grip(fp, P, side, bands=bands, back_min=back_min)
        used = side
        if f is None and pose_std and side > side0 + 1e-9:
            # 2 sigma doesn't fit the opening: the widest side clearance that does, down to the
            # no-spread minimum (robot day 12-05: a 7.4 cm cube at sigma 14 mm needed 130 mm of the
            # 120 mm opening, and the tapered fingers clear it by ~11 mm a side at best; the 14 mm is
            # the eyes' guessed spread, the 12-04 pass had 7.5 mm a side). The pre-close pose gate and
            # the edge-grip back-off still catch a miss.
            for s_try in np.linspace(side, side0, 9)[1:]:
                f, w2 = fit_grip(fp, P, float(s_try), bands=bands, back_min=back_min)
                if f is not None:
                    used = float(s_try)  # (MOT-05: the clearance really planned with rides on the option: side_m)
                    break
        if f is None:
            if side > side0 + 1e-9 and fit_grip(fp, P, side0, bands=bands, back_min=back_min)[0] is not None:
                w = f"need a closer look (+-{side * 1e3:.0f} mm a side is too much: {w})"
            if back_min > 0.0:
                w += f" (backed out {back_min * 1e3:.0f} mm to keep {floor_gap() * 1e3:.0f} mm from what it stands on)"
            return ("fail", f"{o.name}: {w}")
        a = Rb[:, 2]
        return ("fit", tuple((np.array(np.asarray(wp.pos, float) - f.back_m * a, float),
                              None if wp.approach is None else np.array(wp.approach, float), wp.cone_deg) for wp in wps),
                (float(f.open_m), float(f.stall_m), float(f.back_m), float(used), float(f.out_front_m)))

    def plan_with(self, qpos: np.ndarray, options: Sequence[GripOption], touch: Sequence[str], grip: float,
                  center_world, base_pose, venue=None, torso_now=None, arm_q=None, max_checks: int = 6,
                  ride: Sequence[str] = (), push: bool = False, held: Sequence[str] = (),
                  prune_reach: bool = False) -> GrabPlan:
        """The search for given grip options (each with its arm set; base_link waypoints for the
        robot at base_pose): drop those whose approach isn't clear (ghost gripper open `grip`,
        `touch` may be touched), stance search over the rest, real IK check of the best stances
        until one passes. Used by plan() for picks, and directly for place / drop / push moves.
        prune_reach: a shortlisted stance with a waypoint provably out of the arm's reach (ArmIK.out_of_reach) fails
        its check without the IK's solves (and restarts), when nothing reads the failed check's miss (no base step,
        no lean after it: _verify_one). The same stances pass and fail, in the same order; only the note of such a
        failure says "out of the arm's reach" instead of the IK's miss."""
        if prune_reach != self._prune_reach:
            was, self._prune_reach = self._prune_reach, prune_reach
            try:
                return self.plan_with(qpos, options, touch, grip, center_world, base_pose, venue, torso_now, arm_q,
                                      max_checks, ride, push, held, prune_reach)
            finally:
                self._prune_reach = was
        if self.allow_torso and not self._torso_pass:
            # the crouch as it is first (what works from here keeps working, and the robot doesn't
            # lean for an item it can reach anyway); lean only for what that can't reach
            self.allow_torso = False
            try:
                still = self.plan_with(qpos, options, touch, grip, center_world, base_pose, venue, torso_now, arm_q,
                                       max_checks, ride, push, held, prune_reach)
            finally:
                self.allow_torso = True
            if still.ok:
                return still
            self._torso_pass = True
            try:
                leant = self.plan_with(qpos, options, touch, grip, center_world, base_pose, venue, torso_now, arm_q,
                                       max_checks, ride, push, held, prune_reach)
            finally:
                self._torso_pass = False
            leant.notes = still.notes + ["leaning:"] + leant.notes
            leant.tried += still.tried
            return leant
        from roplay.motion.clearance import Clearance

        d = mujoco.MjData(self.m)
        d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, d)
        base_z = float(d.body(self.profile.base_frame).xpos[2])
        w = np.asarray(center_world, float)
        notes: List[str] = []
        if self.arms:
            options = [o for o in options if o.arm in self.arms]
            if not options:
                return GrabPlan(False, None, None, None, grip, [f"no grip for arms {self.arms}"])
        kept: List[GripOption] = []
        # each grip's ghost is open as wide as the grab will open it (its finger fit, else `grip`)
        for a, gw, fit in dict.fromkeys((o.arm, round(o.open_m or grip, 4), o.open_m is not None) for o in options):
            cl = Clearance(self.m, d, self.ghost(a, gw, pads_only=fit), w)
            # a grasp (plan(): _min_lift set) the finger fit didn't place -- a part pinched, a tray's rim -- touches the
            # item with its fingers' faces, not end-on with its tips (a fitted grip's tips are already kept off the item
            # by the fit; places, drops and pushes as before)
            cl.tips = not push and not fit and self._min_lift is not None
            cl.held = tuple(held)  # (a place: the held item rides in the hand, wherever the twin has it now)
            opts = [o for o in options if o.arm == a and round(o.open_m or grip, 4) == gw and (o.open_m is not None) == fit]
            keep, why = clear_options(opts, cl, base_pose, base_z, tuple(touch), tuple(ride), push,
                                      min_lift=self._min_lift, tip_back=self._tip_back_max() if cl.tips else 0.0)
            kept += [opts[i] for i in keep]
            notes += why
        options = kept
        if not options:
            return GrabPlan(False, None, None, None, grip, notes + ["no grip has a clear approach"])
        # grips the finger fit had to back far out of the hand hold less of the item (a V-open finger pushes it toward
        # the tips: a tall cup pinched high and tilted tipped out, twin 2026-12-03): those that keep it where the grip
        # wanted it get the stance search to themselves first, the others only if none of them passes. Searched
        # together, the backed-out grips took the stance search's samples and changed the stance it found for the
        # rest (twin demo_booth fries 12-15: side grips the finger links back 10-32 mm out of the hand joined the
        # search, and the top grip's stance became a re-dock into the base's obstacle-stop margin, cut short)
        backed = [o for o in options if (o.back_m or 0.0) > FIT_BACK_PREFER]
        if backed and len(backed) < len(options):
            first = self._shortlist([o for o in options if (o.back_m or 0.0) <= FIT_BACK_PREFER], qpos, touch, grip,
                                    base_pose, venue, torso_now, arm_q, max_checks, ride, push, list(notes))
            if first.ok:
                return first
            rest = self._shortlist(backed, qpos, touch, grip, base_pose, venue, torso_now, arm_q, max_checks, ride,
                                   push, first.notes)
            rest.tried += first.tried
            return rest
        return self._shortlist(options, qpos, touch, grip, base_pose, venue, torso_now, arm_q, max_checks, ride, push,
                               notes)

    def _shortlist(self, options, qpos, touch, grip, base_pose, venue, torso_now, arm_q, max_checks, ride, push,
                   notes) -> GrabPlan:
        """plan_with's stance search over `options` (their approaches already clear) and the checks of its shortlist."""
        arms = list(dict.fromkeys(o.arm for o in options))
        weights = None
        if self.prior is not None and self._kind is not None:
            from roplay.learn.real_grips import prior_weight

            weights = {o.name: max(1e-3, prior_weight(self.prior, o.name, self._kind, self._shape)) for o in options}
            if all(abs(v - 1.0) < 1e-9 for v in weights.values()):
                weights = None
        cands = self.chooser.choose(options, torso_now=torso_now, arm_q=arm_q, venue=venue, base_pose=base_pose,
                                    top=max_checks, arms=arms, allow_base=self.allow_base,
                                    allow_torso=self.allow_torso, weights=weights)
        # the reach maps don't see the wrist roll, so a grip and its 180-deg-rolled twin always
        # tie and the chooser returns whichever comes first: when one fails, check the twin too
        by_name = {o.name: i for i, o in enumerate(options)}

        def twin(i: int) -> Optional[int]:
            n = options[i].name
            return by_name.get(n[:-1] if n.endswith("~") else n + "~")

        if isinstance(cands, Stance):
            cands = [cands]
        # (the grip prior, when there is one, is in the stances' scores: it ranked the shortlist itself)
        # the grips the fit backed far out of the hand checked last (plan_with: only when they're all such)
        cands = sorted(cands, key=lambda c: options[c.option].back_m > FIT_BACK_PREFER)
        lp = getattr(self, "leg_planner", None)  # (a split rehearsal's cuRobo service, step 4; else None: today's)
        if lp is not None and not ride and not push:
            # those cuRobo's batched IK finds out of reach checked last (a reorder only: each still checked)
            cands = lp.rank_grips(self, qpos, cands, options, base_pose, grip)
        saved_held = {a: ik.held for a, ik in self.iks.items()}
        for ik in self.iks.values():
            ik.held = tuple(ik.held) + tuple(ride) + (tuple(touch) if push else ())  # a push may use any finger part
        try:
            return self._verify(cands, options, qpos, touch, grip, base_pose, venue, torso_now, arm_q, notes, twin)
        finally:
            for a, ik in self.iks.items():
                ik.held = saved_held[a]

    def _verify(self, cands, options, qpos, touch, grip0, base_pose, venue, torso_now, arm_q, notes, twin) -> GrabPlan:
        """Check the shortlisted stances in order until one passes (`_verify_one`). Each check is a function of
        the scene and its candidate alone, so the next ones may be checked ahead in worker processes
        (roplay.sim.rehearse_par.ordered: the results are taken in this same order, the first pass wins as ever)."""
        from contextlib import closing

        from roplay.sim.rehearse_par import ordered

        tried = 0
        # The reach maps only rank (MOT-03, audit 12-08): 5 cm cells, sampled at the upright torso with the other
        # arm at 0 -- a reachable grip can sit in a cell the sampler never filled (the robot standing further back
        # than the maps' samples, 12-08). So grips the maps rate 0 are still checked with the real IK, after every
        # grip they rate above 0 (a pass among those is found first, exactly as before).
        todo = [c for c in cands if c.score > 0] + [c for c in cands if c.score <= 0]
        n_zero = sum(1 for c in cands if c.score <= 0)
        if n_zero and len(cands) > 1:
            notes.append(f"{n_zero} of {len(cands)} shortlisted grips are outside the reach maps' filled cells: "
                         f"checked with the IK anyway (the maps only rank)")

        def one(cand):
            return self._verify_one(cand, cands, options, qpos, touch, grip0, base_pose, venue, torso_now, arm_q, twin)

        # the obstacle stop's view of a base move from here, once per plan (read before any worker forks), only when a
        # base move may come up: a shortlisted stance shifts, or a base step may (REFINE_STEPS)
        was = getattr(self, "_stop_now", None)
        self._stop_now = GrabPlanner._stop_obs(self, todo)
        try:
            with closing(ordered(one, todo)) as results:
                for ok, cand, oi, chk, grip, n, add in results:
                    tried += n
                    notes.extend(add)
                    if ok:
                        return GrabPlan(True, cand, options[oi], chk, grip, notes, tried, touch=tuple(touch))
        finally:
            self._stop_now = was
        return GrabPlan(False, cands[0] if cands else None, None, None, grip0, notes, tried, touch=tuple(touch))

    def _stop_obs(self, cands) -> Optional[np.ndarray]:
        """The obstacles the base's stop sees now (self.stop_obstacles), when this plan may move the base; else None."""
        if getattr(self, "stop_obstacles", None) is None or not getattr(self, "allow_base", True):
            return None
        from roplay.motion.grab import SHIFT_MIN

        if not REFINE_STEPS and not any(math.hypot(c.shift[0], c.shift[1]) > SHIFT_MIN for c in cands):
            return None
        try:
            obs = self.stop_obstacles()
        except Exception:  # noqa: BLE001 -- no view of the stop: the executor's pose check still catches a cut move
            return None
        return None if obs is None else np.asarray(obs, float)

    def _fit_stop(self, cand: Stance) -> Tuple[Stance, Optional[str]]:
        """The stance with its base move as far as the base's obstacle stop lets it go: a move the stop would end early
        (watch.move_end) planned shorter, to END_SPARE of room past its end; and a note when that cut it short. The stop is never touched:
        a stance whose move it would end early is planned (and its reach checked) where it would end, not offered as
        reachable from a spot the base won't get to (twin 12-16, fry carton: a 7 cm re-dock planned 4 cm into the
        stop's margin ended 5 cm short; from there the line into the grasp missed by 5 mm)."""
        obs = getattr(self, "_stop_now", None)  # (getattr: test doubles built without __init__)
        from roplay.motion.grab import SHIFT_MIN

        dx, dy, dyaw = cand.shift
        if obs is None or math.hypot(dx, dy) <= SHIFT_MIN:
            return cand, None
        from roplay.runtime.navigation.watch import move_end

        f, room = move_end(obs, cand.shift)
        if f >= 1.0:
            return cand, None
        why = (f"base move {math.hypot(dx, dy) * 100:.1f} cm cut to {f * math.hypot(dx, dy) * 100:.1f} cm: the obstacle "
               f"stop would end it there ({room * 100:+.1f} cm of room past its end)")
        return replace(cand, shift=(f * dx, f * dy, dyaw), notes=list(cand.notes) + [why]), why

    def recheck(self, qpos, stance: Stance, option: GripOption, base_pose_then, moved, touch: Sequence[str] = (),
                grip: Optional[float] = None, ride: Sequence[str] = ()) -> Optional[Check]:
        """The planned grip checked again from where the base really is (the grab, after a base move that ended
        elsewhere): `moved` = the base's real move (dx, dy, dyaw) in the frame of `base_pose_then`, where the waypoints
        were written; qpos: the scene now (the base where it is). The same checks as the plan's (the IK at each
        waypoint, the reach's dry run, the straight lines; `ride` as plan_with's), no base move or lean. The new
        Check, or None (not from here). Nothing moves."""
        wps = [Waypoint(shift_point(w.pos, moved), shift_dir(w.approach, moved), w.cone_deg) for w in option.waypoints]
        opt = replace(option, waypoints=wps, finger=shift_dir(option.finger, moved))
        here = shifted_pose(base_pose_then, moved)
        cand = replace(stance, shift=(0.0, 0.0, 0.0))
        gw = float(grip if grip is not None else option.open_m or
                   max_opening(self.profile, self.profile.arms[stance.arm].end_effector))
        saved = {a: ik.held for a, ik in self.iks.items()}
        for ik in self.iks.values():
            ik.held = tuple(ik.held) + tuple(ride)
        try:
            chk = verify_in_scene(self.iks, qpos, cand, opt, here, touch=tuple(touch), grip_width=gw)
            if not chk.ok or self._reach_miss(qpos, cand, chk, opt, here, gw) is not None or \
                    self._lines(qpos, cand, chk, opt, here, touch, gw) is not None:
                return None
            return chk
        finally:
            for a, ik in self.iks.items():
                ik.held = saved[a]

    def _verify_one(self, cand, cands, options, qpos, touch, grip0, base_pose, venue, torso_now, arm_q, twin):
        """One shortlisted stance checked (_verify's loop body): (ok, stance, option index, check, grip opening,
        checks run, notes to add)."""
        tried = 1
        add: List[str] = []
        cand, cut = GrabPlanner._fit_stop(self, cand)  # (a base move the obstacle stop would cut short: checked where it ends)
        if cut:
            add.append(cut)
        oi = cand.option
        opt = options[oi]
        grip = opt.open_m or grip0  # the opening this grip's finger fit chose (verified as the grab runs it)
        # (a waypoint provably out of reach fails without the IK -- only when no base step or lean below reads the
        # failed check's miss: then the same checks pass and fail as with the IK's own miss)
        prune = self._prune_reach and not (REFINE_STEPS and self.allow_base) and \
            not (TORSO_REFITS and self.allow_torso and self.chooser.torso_joints)
        chk = verify_in_scene(self.iks, qpos, cand, opt, base_pose, touch=tuple(touch), grip_width=grip,
                              prune_reach=prune)
        t = twin(cand.option)
        if not chk.ok and t is not None and not any(c.option == t and c.arm == cand.arm for c in cands):
            c2 = replace(cand, option=t)
            g2 = options[t].open_m or grip0
            chk2 = verify_in_scene(self.iks, qpos, c2, options[t], base_pose, touch=tuple(touch), grip_width=g2,
                                   prune_reach=prune)
            tried += 1
            if chk2.ok:
                add.append(f"{opt.name}: " + "; ".join(chk.problems))
                cand, opt, chk, grip, oi = c2, options[t], chk2, g2, t
        # just out of reach (nothing in the way)? step the base by the shortfall and retry
        for _ in range(REFINE_STEPS if self.allow_base else 0):
            if chk.ok or chk.blocked or chk.miss is None or np.linalg.norm(chk.miss[:2]) > REFINE_MAX:
                break
            nudged = self._nudged(cand, chk.miss, base_pose, opt, torso_now, arm_q, venue, options)
            if nudged is None:
                break
            nudged, cut = GrabPlanner._fit_stop(self, nudged)  # (a step into the obstacle stop's margin: checked where it'd end)
            if cut:
                add.append(cut)
            cand = nudged
            tried += 1
            chk = verify_in_scene(self.iks, qpos, cand, opt, base_pose, touch=tuple(touch), grip_width=grip)
        # out of reach from this lean? solve arm + torso together at the waypoint that failed
        # and check the whole grab again with that lean (the reach maps only shortlist)
        # (after the base steps, when it can: a mobile robot steps first; a person at a table, or
        # in front of a shelf where stepping in doesn't help -- or the shortfall is height -- leans)
        for _ in range(TORSO_REFITS if self.allow_torso and self.chooser.torso_joints else 0):
            if chk.ok or chk.miss is None or float(np.linalg.norm(chk.miss)) > TORSO_REFIT_MAX:
                break
            c2 = self._leaned(cand, opt, chk, qpos, base_pose, touch, grip, arm_q)
            if c2 is None:
                break
            tried += 1
            chk2 = verify_in_scene(self.iks, qpos, c2, opt, base_pose, touch=tuple(touch), grip_width=grip)
            if not chk2.ok and len(chk2.q) <= len(chk.q) and chk2.miss is not None and \
                    float(np.linalg.norm(chk2.miss)) >= float(np.linalg.norm(chk.miss)):
                break  # no better: stop leaning further
            cand, chk = c2, chk2
        if chk.ok and (miss := self._reach_miss(qpos, cand, chk, opt, base_pose, grip)) is not None:
            chk = replace(chk, ok=False, problems=list(chk.problems) + [miss])
        if chk.ok and (bad := self._lines(qpos, cand, chk, opt, base_pose, touch, grip)) is not None:
            chk = replace(chk, ok=False, problems=list(chk.problems) + [bad])
        if chk.ok:
            return True, cand, oi, chk, grip, tried, add
        add.append(f"{opt.name}: " + "; ".join(chk.problems))
        return False, cand, oi, chk, grip, tried, add

    def _reach_miss(self, qpos, cand: Stance, chk: Check, opt: GripOption, base_pose, grip: float) -> Optional[str]:
        """Dry-run the grab's fast reach (kinematics only, nothing moves) from the arm as it is now:
        None if it ends where the grab can carry on (near the staging point, or close enough in
        joints to glide onto the plan's pre-grasp shape); else why not. A plan whose final pose is
        fine can still be unreachable this way: the streamed reach slides onto another arm shape
        (a top grip on the demo-table can from the side-reach crouch ended 182 mm off, twin
        2026-12-01). A stance with a base shift is dry-run from the shifted base (the grab shifts
        first, then reaches; the waypoints are fixed in the room)."""
        from roplay.motion import grab as G

        if not chk.q:
            return None
        import mink

        ik = self.iks[cand.arm]
        m = ik.m
        adr = lambda n: int(m.jnt_qposadr[m.joint(n).id])  # noqa: E731
        if math.hypot(cand.shift[0], cand.shift[1]) > G.SHIFT_MIN or abs(cand.shift[2]) > G.SHIFT_MIN:
            qpos = np.array(qpos, float)
            for n, v in zip(BASE_JOINTS, shifted_pose(base_pose, cand.shift), strict=True):
                qpos[adr(n)] = v
        if chk.tuck:  # arms brought in before the shift (the grabbing one too): the reach starts from there
            qpos = np.array(qpos, float)
            for q_in in chk.tuck.values():
                for n, v in q_in.items():
                    qpos[adr(n)] = v

        # the grab's first choice: straight to the pre-grasp in joint space, if that's clear all the way
        names = list(ik.joints) + list(cand.torso)
        q_from = {n: float(qpos[adr(n)]) for n in names}
        q_to = {**{j: chk.q[0][j] for j in ik.joints}, **dict(cand.torso)}
        lp = getattr(self, "leg_planner", None)  # (a split rehearsal's cuRobo service, step 4; else None: today's)
        if lp is not None and all(abs(q_to[j] - q_from[j]) < G.TORSO_HOLD for j in cand.torso):
            # cuRobo's reach first (the grab runs this same path: it asks with the same start and goal, the torso
            # held where it is as the grab holds it); it has already passed the RRT's rule and the unseen-space rule
            path = lp.reach(self.iks, cand.arm, q_from, {**q_to, **{j: q_from[j] for j in cand.torso}}, qpos, grip,
                            "reach_miss")
            if path is not None:
                return self._shut_on_the_way(cand.arm, list(path), qpos, grip) or \
                    self._unseen(cand.arm, list(chk.q), qpos, q_from)
        if all(abs(q_to[j] - q_from[j]) < G.TORSO_HOLD for j in cand.torso):  # the grab's first choice: a line
            d0 = mujoco.MjData(self.m)
            d0.qpos[:] = qpos
            mujoco.mj_kinematics(self.m, d0)
            w0 = world_waypoints(opt.waypoints, base_pose, float(d0.body(self.profile.base_frame).xpos[2]))
            appr = mink.SO3(np.asarray(chk.quat, float)).as_matrix()[:, 2]
            line = G.line_reach(ik, q_from, w0[0][0] - G.STAGING_BACK * appr, chk.quat, chk.q[0], qpos)
            if line is not None and G.joint_reach_clear(self.iks, line[-1], {j: chk.q[0][j] for j in ik.joints},
                                                        qpos, (cand.arm, grip), self.profile):
                hook = getattr(ik, "reach_unseen", None)  # (hook, grasp_search) a line through unseen space: the joint
                if hook is None or hook(list(line) + [{j: chk.q[0][j] for j in ik.joints}], qpos, q_from) is None:
                    return self._shut_on_the_way(cand.arm, list(line) + [dict(chk.q[0])], qpos, grip) or \
                        self._unseen(cand.arm, list(line) + _blend(line[-1], chk.q[0]) + list(chk.q), qpos, q_from)
                # move instead, as the grab then does (grab.grab: glide_ok off)
        if G.joint_reach_clear(self.iks, q_from, q_to, qpos, (cand.arm, grip), self.profile):
            return self._shut_on_the_way(cand.arm, [q_from, q_to], qpos, grip) or \
                self._unseen(cand.arm, _blend(q_from, q_to) + list(chk.q), qpos, q_from)
        path = G.reach_path(self.iks, q_from, q_to, qpos, self.profile, cand.arm, grip)
        if path is not None:
            legs = [q for a_, b_ in zip(path[:-1], path[1:]) for q in _blend(a_, b_)]
            return self._shut_on_the_way(cand.arm, list(path), qpos, grip) or \
                self._unseen(cand.arm, legs + list(chk.q), qpos, q_from)

        class _Dry:  # the robot as the reach sees it: reads the scene's joints, records the commands
            profile = self.profile

            def __init__(s):
                s.q = {}
                s.trace = []

            def commanded_positions(s, names):
                return [s.q.get(n, float(qpos[adr(n)])) for n in names]

            def servo(s, names, cmd):
                s.q.update(zip(names, cmd, strict=True))
                s.trace.append(dict(s.q))

            def end_servo(s):
                pass

        saved = {a: k.cfg.q.copy() for a, k in self.iks.items()}
        try:
            d = mujoco.MjData(self.m)
            d.qpos[:] = qpos
            mujoco.mj_kinematics(self.m, d)
            base_z = float(d.body(self.profile.base_frame).xpos[2])
            wps = world_waypoints(opt.waypoints, base_pose, base_z)
            approach = mink.SO3(np.asarray(chk.quat, float)).as_matrix()[:, 2]
            staging = wps[0][0] - G.STAGING_BACK * approach
            dry = _Dry()
            end = G.reach_while_leaning(dry, self.iks, cand.torso, cand.arm, staging, chk.quat,
                                        speed=round(GRAB_SPEED_M_S * REACH_SPEED_X, 6),  # (the grab's own, MOT-28)
                                        sync_qpos=qpos, grip_width=grip)[cand.arm]
            shape = max(abs(end[j] - chk.q[0][j]) for j in ik.joints)
            glide = [{**dry.q, **{j: end[j] + f * (chk.q[0][j] - end[j]) for j in ik.joints}}
                     for f in np.linspace(0.0, 1.0, REACH_SAMPLES)] if shape <= G.REHEARSED_MAX else []
            hit = self._swept(dry.trace, glide, cand.arm)
            if hit is None:
                hit = self._shut_on_the_way(cand.arm, [{n: float(qpos[adr(n)]) for n in names}]
                                            + dry.trace[::max(1, len(dry.trace) // REACH_SAMPLES)] + dry.trace[-1:]
                                            + glide, qpos, grip)
            if hit is not None:
                return hit
            if shape <= G.REHEARSED_MAX:
                return self._unseen(cand.arm, dry.trace[::max(1, len(dry.trace) // REACH_SAMPLES)] + dry.trace[-1:] + glide
                                    + list(chk.q), qpos, q_from)
            ik.set_joints(end)
            off = float(np.linalg.norm(ik.fk(frame="world")[0] - staging))
            if off <= G.REACH_TOL + G.STAGING_BACK:
                return None
            return f"the reach ends on another arm shape {off * 1e3:.0f} mm off"
        finally:
            for a, k in self.iks.items():
                k.cfg.update(saved[a])

    def _shut_on_the_way(self, arm: str, path: List[Mapping[str, float]], qpos, grip: float) -> Optional[str]:
        """The grab opens the fingers as the reach sets out, but only as wide as keeps them clear where the hand rests
        (`grab.open_here`); the rest of the opening waits for the pre-grasp. The reach's own checks are made with the
        fingers at `grip` (open): with less open fingers, this linkage's fingertips reach further forward, so the
        same reach is checked again at the opening the grab will really start with (the same rule, from the same
        state). `path`: the reach's joint waypoints (start first), each leg checked as a straight joint move.
        None when the fingers open all the way at once, or the reach keeps the arm clear at that opening (REACH_GAP,
        or where the arm starts closer than that, no closer); else why not. Nothing moves."""
        from roplay.motion import grab as G

        ik = self.iks[arm]
        m = ik.m
        spec = self.profile.end_effectors[self.profile.arms[arm].end_effector]
        now = max(0.0, float(spec.width_for_command(float(qpos[m.jnt_qposadr[m.joint(spec.joint).id]]))))
        w = G.open_here(self.iks, arm, qpos, self.profile, grip, now)
        if w is None or not path:
            return None
        saved = ik.cfg.q.copy()
        try:
            q = np.array(qpos, float)
            set_gripper(m, q, self.profile, self.profile.arms[arm].end_effector, w)
            ik.sync(q)
            ik.set_joints(dict(path[0]))
            need = min(G.REACH_GAP, ik.min_gap()) - 1e-4
            for a_, b_ in zip(path[:-1], path[1:]):
                names = [j for j in b_ if j in a_]
                span = max((abs(b_[j] - a_[j]) for j in names), default=0.0)
                for f in np.linspace(0.0, 1.0, max(2, math.ceil(span / G.REACH_STEP) + 1))[1:]:
                    ik.set_joints({j: a_[j] + f * (b_[j] - a_[j]) for j in names})
                    if (gap := ik.min_gap()) < need:
                        return (f"the reach passes {max(gap, 0.0) * 1e3:.0f} mm from something with the fingers "
                                f"{w * 1e3:.0f} mm open (where the hand rests they can't open further)")
            return None
        finally:
            ik.cfg.update(saved)

    def _unseen(self, arm: str, qs: List[Mapping[str, float]], qpos, q_from: Mapping[str, float]) -> Optional[str]:
        """The rehearsal gate's unseen-space rule on the arm's way (the joint poses `qs`: the reach the
        grab will take and the checked waypoints): every surface point of the grabbing arm and its
        gripper stays out of space the eyes didn't see (`self.keepout`, roplay.sim.keepout; UNSEEN_GAP,
        or as close as it starts, less GAP_SLACK). None if it does (or no keepout), else why not. The
        gate would refuse such a grip in the rehearsal (robot day 12-05: the top grips the planner ranked
        first took the left gripper's camera 20 mm into space beside the head's view)."""
        ko = self.keepout
        if ko is None or not qs:
            return None
        from roplay.sim.gate import GAP_SLACK, KEEPOUT_STEP, UNSEEN_GAP
        from roplay.sim.keepout import robot_surface, world_points

        if arm not in self._ko_pts:
            a = self.profile.arms[arm]
            pre = tuple(dict.fromkeys(self.m.body(self.m.jnt_bodyid[self.m.joint(j).id]).name.rsplit("_link", 1)[0] + "_"
                                      for j in a.joints))
            ee = f"gripper_{arm[0]}_"
            self._ko_pts[arm] = robot_surface(self.m, step=KEEPOUT_STEP, prefixes=pre + (ee,))
        gids, local = self._ko_pts[arm]
        if not len(gids):
            return None
        ik = self.iks[arm]
        saved = ik.cfg.q.copy()
        try:
            ik.sync(np.asarray(qpos, float))

            bodies = self.m.geom_bodyid[gids]
            ub, inv = np.unique(bodies, return_inverse=True)

            def per_body(q):  # each body's closest point to unseen space (as the gate checks it, per body)
                ik.set_joints({j: q[j] for j in ik.joints if j in q})
                c = ko.clearance(world_points(ik.cfg.data, gids, local)) - KEEPOUT_STEP / 2
                out = np.full(len(ub), np.inf)
                np.minimum.at(out, inv, c)
                return out

            # a part that starts closer (a hand parked by the view's edge) may come GAP_SLACK closer still
            # the plan keeps UNSEEN_PLAN_MARGIN more: the gate samples the moving arm every 30 ms and the
            # streamed reach lags its plan a little, so a plan that only grazes the view's edge fails there
            # (robot day 12-05 look: one sample of 8670 in the reach took link5 into an unseen cell)
            need = np.minimum(UNSEEN_GAP, per_body(q_from) - GAP_SLACK) + UNSEEN_PLAN_MARGIN
            for q in qs:
                c = per_body(q)
                bad = np.flatnonzero(c < need - 1e-6)
                if len(bad):
                    k = bad[int(np.argmin(c[bad] - need[bad]))]
                    return (f"the reach takes the {self.m.body(int(ub[k])).name} {-c[k] * 1e3:.0f} mm into space the "
                            f"eyes didn't see")
            return None
        finally:
            ik.cfg.update(saved)

    def _swept(self, trace: List[Dict[str, float]], glide: List[Dict[str, float]], arm: str) -> Optional[str]:
        """Do the arms keep clear of the world all along the dry-run reach (`trace`: the commanded
        joints every tick) and the joint glide onto the plan's shape after it? The streamed IK keeps
        its own arm clear tick by tick, but the torso moving under both arms and the unchecked glide
        can sweep a link into a neighbour (twin 2026-12-02: a wrist link onto a cube). The IKs are
        left in the last state checked. Only the reaching `arm`: the others ride along as they are and
        verify_in_scene checked them (`_rides_clear`, brought in first if need be)."""
        step = max(1, len(trace) // REACH_SAMPLES)
        iks = {arm: self.iks[arm]}
        need = {}  # an arm that starts closer than REACH_GAP (parked by the table) mustn't get closer still
        for a, ik in iks.items():
            if trace:
                ik.set_joints(trace[0])
            need[a] = min(REACH_GAP, ik.min_gap() - 0.002)
        for k, q in enumerate(trace[::step] + trace[-1:] + glide):
            for a, ik in iks.items():
                ik.set_joints(q)
                gap = ik.min_gap()
                if gap < need[a]:
                    what = "the glide onto the planned arm shape" if k > len(trace[::step]) else "the reach"
                    return f"{what} passes {gap * 1e3:.0f} mm from something ({a} arm)"
        return None

    def _lines(self, qpos, cand: Stance, chk: Check, opt: GripOption, base_pose, touch, grip: float) -> Optional[str]:
        """Rehearse the grab's straight moves between the checked waypoints (IK every cm, one arm
        shape, as `move_tcp` will run them): the waypoints alone can each be reachable while the
        line between them isn't (a push that stops 10 cm short of its end, a lift that drops the
        item). None if every line holds, else why not. Nothing moves."""
        from roplay.motion.cartesian import straight_path

        if len(chk.q) < 2 or chk.quat is None:
            return None
        ik = self.iks[cand.arm]
        m = ik.m
        q2 = np.array(qpos, float)
        set_gripper(m, q2, self.profile, self.profile.arms[cand.arm].end_effector, grip)
        for n, v in zip(BASE_JOINTS, shifted_pose(base_pose, cand.shift), strict=True):
            q2[m.jnt_qposadr[m.joint(n).id]] = v
        for n, v in cand.torso.items():
            q2[m.jnt_qposadr[m.joint(n).id]] = v
        saved = ik.cfg.q.copy()
        try:
            ik.sync(q2)
            base_z = float(ik.cfg.data.body(self.profile.base_frame).xpos[2])
            wps = world_waypoints(opt.waypoints, base_pose, base_z)
            quat = np.asarray(chk.quat, float)
            names = ("pre-grasp", "grasp", "lift")
            for i in range(1, len(chk.q)):
                ik.set_joints(chk.q[i - 1])
                p0 = ik.fk(frame="world")[0]
                path = straight_path(ik, chk.q[i - 1], p0, quat, wps[i][0], quat, "world", ignore=tuple(touch))
                if path is None:
                    return f"the straight move to the {names[min(i, 2)]} point isn't reachable in one arm shape"
            return None
        finally:
            ik.cfg.update(saved)

    def _leaned(self, cand: Stance, opt: GripOption, chk: Check, qpos, base_pose, touch, grip: float,
                arm_q) -> Optional[Stance]:
        """The same grip and base, with the torso the whole-body IK finds for the waypoint the check
        failed at (arm + torso joints free, the torso's safe ranges and collisions included), if the
        robot stays stable leaning like that."""
        from roplay.motion.ik import ArmIK

        ch = self.chooser
        if cand.arm not in self._tiks:
            self._tiks[cand.arm] = ArmIK(self.profile, self.m, cand.arm, torso=ch.torso_joints)
        tik, ik = self._tiks[cand.arm], self.iks[cand.arm]
        tik.held = ik.held
        if getattr(ik, "_memo_shared", False):  # (a look's shared IK memo: its own make-up is in the key)
            tik._solve_memo, tik._memo_shared = ik._solve_memo, True
        m = tik.m
        q2 = np.array(qpos, float)
        set_gripper(m, q2, self.profile, self.profile.arms[cand.arm].end_effector, grip)
        for n, v in zip(BASE_JOINTS, shifted_pose(base_pose, cand.shift), strict=True):
            q2[m.jnt_qposadr[m.joint(n).id]] = v
        for n, v in cand.torso.items():
            q2[m.jnt_qposadr[m.joint(n).id]] = v
        tik.sync(q2)
        d = mujoco.MjData(self.m)
        d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, d)
        base_z = float(d.body(self.profile.base_frame).xpos[2])
        wps = world_waypoints(opt.waypoints, base_pose, base_z)
        i = min(len(chk.q), len(wps) - 1)  # the waypoint that failed
        seed = dict(chk.q[-1]) if chk.q else dict(cand.seed or ik.arm_q())
        r = tik.solve(wps[i][0], chk.quat, frame="world", seed=seed, ignore=tuple(touch) if i else ())
        if not r.ok:
            return None
        torso = {j: float(r.q[j]) for j in ch.torso_joints}
        arm = {j: float(r.q[j]) for j in ik.joints}
        if max(abs(torso[j] - cand.torso[j]) for j in torso) < 1e-3:
            return None
        if ch.com_margin_at(torso, {**dict(arm_q or {}), **arm}, cand.arm) < ch.com_margin:
            return None
        return replace(cand, torso=torso, seed=arm if i == 0 else cand.seed, notes=list(cand.notes) + ["leaned by IK"])

    def _nudged(self, cand: Stance, miss_world, base_pose, opt: GripOption, torso_now, arm_q, venue,
                options) -> Optional[Stance]:
        """The same stance with the base moved by the miss (plus 1 cm), if that's allowed and stable."""
        yaw = base_pose[2] + cand.shift[2]
        c, s = math.cos(yaw), math.sin(yaw)
        mx, my = miss_world[0], miss_world[1]
        n = math.hypot(mx, my)
        if n < 1e-6:  # a pure height miss (an item too low): moving the base can't fix it
            return None
        k = (n + 0.01) / n
        dxb, dyb = k * (c * mx + s * my), k * (-s * mx + c * my)  # in the shifted base frame
        c0, s0 = math.cos(cand.shift[2]), math.sin(cand.shift[2])
        shift = (cand.shift[0] + c0 * dxb - s0 * dyb, cand.shift[1] + s0 * dxb + c0 * dyb, cand.shift[2])
        if math.hypot(shift[0], shift[1]) > self.chooser.max_shift:
            return None
        ch = self.chooser
        t_now = np.clip([(torso_now or {}).get(j, ch.ref.get(j, 0.0)) for j in ch.torso_joints], ch.tlo, ch.thi)
        x = np.concatenate([[cand.torso[j] for j in ch.torso_joints], shift])
        _, st = ch.evaluate(x, [opt], [cand.arm], t_now, dict(arm_q or {}), venue, base_pose)
        if st.notes or st.score <= 0:
            return None
        st.option = cand.option
        return st
