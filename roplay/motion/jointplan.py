"""Collision-free joint-space paths for the arms (and torso): when no straight move works.

The arm's straight TCP lines and straight joint moves cover most of a grab. Some moves have
neither: back home from a deep lean over the bin (a straight joint move swings the gripper through
the robot's own chest), or a reach past a tall neighbour. For those, a small RRT-connect over the
given joints, every pose checked with the arm IK's own collision model (all arms, the world, the
robot's body), then shortcut so the result is a few long smooth legs, not a zig-zag.

    path = plan_joint_path(iks, q_from, q_to, sync_qpos=d.qpos, profile=P)   # [q_from, ..., q_to] or None
    stream_joint_path(robot, path)                                           # one timed move through it

Deterministic for a given seed. Nothing moves while planning.
"""

from __future__ import annotations

import collections
import functools
import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from roplay.motion.shared import RULE_MARGIN_RAD

from roplay.motion.ik import COLLISION_GAP as GAP  # noqa: E402 -- m every arm part keeps from the world: the
#   rehearsal gate's REHEARSE_GAP (robot-self: ik.SELF_GAP, in min_gap's units)
GAP_MIN = 0.003  # m: never closer, even when the move starts or ends closer than GAP
EDGE_STEP = 0.015  # rad: poses checked this close along every leg (~1 cm at the hand)
GROW = 0.35  # rad: how far a tree grows toward a sample at once
ITERS = 600  # samples before giving up
SHORTCUTS = 60
# a person keeps the elbow low: samples whose elbow is higher than both ends' + ELBOW_SLACK are mostly
# redrawn, and a shortcut may not raise it past that either (the unbiased tree took the elbow up near
# head height on the way home from a drop, twin review 2026-12-03)
ELBOW_SLACK = 0.05  # m
ELBOW_REDRAW = 0.85  # chance a too-high sample is redrawn (not 1: a path that must rise can still be found)
# corners: a sharp corner reverses joint velocities within one tick; each is replaced by a quadratic
# Bezier blend (tangent at both ends: no step in velocity) when the blend is itself clear
BLEND_FRAC = 0.4  # of each adjacent leg (two blends never overlap)
BLEND_MAX = 0.25  # rad (largest joint) from the corner
BLEND_N = 8  # poses per blend
# an optional first try before the RRT search (set by roplay.sim.curobo_legs for one split rehearsal, None
# otherwise): hook(iks=, names=, a=, b=, edge=, lo=, hi=, sync_qpos=, ignore=, valid=) -> [pose arrays] or None
_HOOK = None
# the profile's coupled rules (|j6| + |j7| <= 1.92): every pose of a planned path keeps this much under each
# one (or, where an end is closer, no closer than that end; never over max - COUPLED_MIN). The samples used to
# be drawn from the per-joint box alone: a reach from a wrist parked near the rule ran 2 mrad over it and the
# twin's safety check crashed the rehearsal (twin 12-06, cube_right 1: 1.9223 > 1.92)
COUPLED_MARGIN = 0.02  # rad
COUPLED_MIN = RULE_MARGIN_RAD  # rad (the IK's own margin to the rule)


def coupled_rules(profile, names: Sequence[str], a=None, b=None):
    """[(index array, bound)] for the profile's |a| + |b| + ... <= max rules over `names`: each bound is
    max - COUPLED_MARGIN, raised to where the ends `a` / `b` are (if closer), never over max - COUPLED_MIN."""
    out = []
    for rule in getattr(getattr(profile, "safety_rules", None), "sum_abs_max", []) or []:
        if not all(j in names for j in rule.joints):
            continue
        idx = np.array([list(names).index(j) for j in rule.joints], int)
        ends = [float(np.abs(np.asarray(x, float)[idx]).sum()) for x in (a, b) if x is not None]
        out.append((idx, min(rule.max - COUPLED_MIN, max([rule.max - COUPLED_MARGIN] + ends))))
    return out


def keep_in_rules(profile, names: Sequence[str], P, ref) -> np.ndarray:
    """Joint rows P (N, len(names)) a planner built that are not blends of checked points (a line with a joint
    offset added along it: grab.turn_on_the_way), each moved the least it takes to stay RULE_MARGIN_RAD inside the
    profile's safe ranges and coupled rules -- or, where its row of `ref` (a blend of checked points: inside the
    rules) already is closer than that, no further out than `ref`. Each joint into its range, then each coupled
    |a| + |b| + ... scaled back onto its bound, as roplay.robot.safety.project_to_safe does. Rows that already keep
    to that are returned exactly as they were."""
    P = np.array(P, float)
    R = np.asarray(ref, float)
    lo = np.array([profile.safe_range(n)[0] for n in names]) + RULE_MARGIN_RAD
    hi = np.array([profile.safe_range(n)[1] for n in names]) - RULE_MARGIN_RAD
    P = np.minimum(np.maximum(P, np.minimum(lo, R)), np.maximum(hi, R))
    for rule in getattr(getattr(profile, "safety_rules", None), "sum_abs_max", []) or []:
        if not all(j in names for j in rule.joints):
            continue
        idx = np.array([list(names).index(j) for j in rule.joints], int)
        s = np.abs(P[:, idx]).sum(1)
        bound = np.minimum(rule.max, np.maximum(rule.max - RULE_MARGIN_RAD, np.abs(R[:, idx]).sum(1)))
        over = s > bound
        if over.any():
            P[np.ix_(over, idx)] *= (bound[over] / s[over])[:, None]
    return P


def set_hook(hook) -> None:
    """Install (or, None, remove) plan_joint_path's first try before its RRT search."""
    global _HOOK
    _HOOK = hook


def path_clear(iks, path: Sequence[Mapping[str, float]], sync_qpos=None, gap: float = GAP,
               valid=None, ignore: Sequence[str] = (), profile=None) -> Optional[str]:
    """Does a joint path (poses with the same names; arm and torso joints) meet plan_joint_path's own rule
    for the paths it returns: every pose EDGE_STEP apart along it keeps every arm part `need` from everything
    (`gap`, less where an end itself is closer, never under GAP_MIN; `ignore`d bodies don't count), `valid(q)`
    holds, and inside the profile's safe ranges? None if it does, else why not. The IKs are put back."""
    names = list(path[-1])
    P = np.array([[p[n] for n in names] for p in path], float)
    as_q = lambda x: dict(zip(names, map(float, x)))  # noqa: E731
    if profile is not None:
        lo = np.array([profile.safe_range(n)[0] for n in names])
        hi = np.array([profile.safe_range(n)[1] for n in names])
        if (P < lo - 1e-9).any() or (P > hi + 1e-9).any():
            return "outside a safe range"
    saved = {k: ik.cfg.q.copy() for k, ik in iks.items()}
    try:
        if sync_qpos is not None:
            for ik in iks.values():
                ik.sync(sync_qpos)
        need = max(GAP_MIN, min(gap, _gap(iks, as_q(P[0]), ignore) - 0.002, _gap(iks, as_q(P[-1]), ignore) - 0.002))
        for x, y in zip(P[:-1], P[1:]):
            n = max(1, math.ceil(float(np.abs(y - x).max()) / EDGE_STEP))
            for k in range(1, n + 1):
                q = as_q(x + (k / n) * (y - x))
                g = _gap(iks, q, ignore)
                if g < need:
                    return f"passes {g * 1e3:.0f} mm from something (needs {need * 1e3:.0f})"
                if valid is not None and not valid(q):
                    return "a pose the caller's own rule refuses"
        return None
    finally:
        for k, ik in iks.items():
            ik.cfg.update(saved[k])


def _gap(iks, q: Mapping[str, float], ignore: Sequence[str] = ()) -> float:
    best = math.inf
    for ik in iks.values():
        ik.set_joints(dict(q))
        best = min(best, ik.min_gap(tuple(ignore)))
    arm_joints = {j for ik in iks.values() for j in ik.joints}
    if any(j not in arm_joints for j in q):  # torso joints in the path: the trunk must clear too
        from roplay.motion.grab import BODY_GAP, body_gap

        best = min(best, body_gap(next(iter(iks.values()))) - (BODY_GAP - GAP))
    return best


def _clear(iks, q: Mapping[str, float], ignore: Sequence[str], need: float) -> bool:
    """_gap(iks, q, ignore) >= need, the very same answer for less work (12-12): it stops at the first arm part found
    closer than `need` (ArmIK.min_gap's `below`), and the trunk is measured only when the arms are clear. Every
    pose check sets all the arms' joints itself first, so skipping the rest after an early no leaves nothing stale."""
    ig = tuple(ignore)
    for ik in iks.values():
        ik.set_joints(dict(q))
        if ik.min_gap(ig, below=need) < need:
            return False
    arm_joints = {j for ik in iks.values() for j in ik.joints}
    if any(j not in arm_joints for j in q):  # torso joints in the path: the trunk must clear too
        from roplay.motion.grab import BODY_GAP, body_gap

        if body_gap(next(iter(iks.values()))) - (BODY_GAP - GAP) < need:
            return False
    return True


@functools.lru_cache(maxsize=256)
def _edge_order(n: int) -> Tuple[int, ...]:
    """1..n, each once, the middle first, then the middles of the halves (breadth first): a leg that passes too
    near something is usually found out a few poses in, not after walking up to it. The poses checked and the
    answer (all of them clear) are the same as in order 1..n."""
    out, todo = [], collections.deque([(1, n)])
    while todo:
        lo, hi = todo.popleft()
        if lo > hi:
            continue
        mid = (lo + hi) // 2
        out.append(mid)
        todo.append((lo, mid - 1))
        todo.append((mid + 1, hi))
    return tuple(out)


def plan_joint_path(iks: Mapping[str, "ArmIK"], q_from: Mapping[str, float], q_to: Mapping[str, float],  # noqa: F821
                    sync_qpos=None, profile=None, gap: float = GAP, iters: int = ITERS,
                    seed: int = 0, valid=None, ignore: Sequence[str] = ()) -> Optional[List[Dict[str, float]]]:
    """A joint path q_from -> q_to (same joint names: arm and torso joints of the twin) that keeps
    every arm part `gap` from everything (less where an end itself is closer, never under GAP_MIN),
    inside the profile's safe ranges, and where `valid(q)` (if given) holds. `ignore`: bodies that
    don't count (the item just let go of, as for joint_reach_clear). None if none was found."""
    names = list(q_to)
    a = np.array([q_from[n] for n in names], float)
    b = np.array([q_to[n] for n in names], float)
    if profile is not None:
        lo = np.array([profile.safe_range(n)[0] for n in names]) + RULE_MARGIN_RAD
        hi = np.array([profile.safe_range(n)[1] for n in names]) - RULE_MARGIN_RAD
    else:
        lo, hi = np.minimum(a, b) - 1.0, np.maximum(a, b) + 1.0
    still = np.abs(b - a) < 1e-9  # a joint that starts where it ends (a torso held still) stays there
    lo, hi = np.where(still, a, lo), np.where(still, a, hi)
    saved = {k: ik.cfg.q.copy() for k, ik in iks.items()}
    try:
        if sync_qpos is not None:
            for ik in iks.values():
                ik.sync(sync_qpos)
        as_q = lambda x: dict(zip(names, map(float, x)))  # noqa: E731
        need = max(GAP_MIN, min(gap, _gap(iks, as_q(a), ignore) - 0.002, _gap(iks, as_q(b), ignore) - 0.002))
        movers = [ik for ik in iks.values() if any(abs(q_to[j] - q_from[j]) > 1e-9 for j in ik.joints if j in q_to)]

        def elbow_z(x) -> float:
            q = as_q(x)
            z = -math.inf
            for ik in movers:
                ik.set_joints(q)
                z = max(z, float(ik.cfg.data.body(ik.elbow_body).xpos[2]))
            return z

        z_cap = max(elbow_z(a), elbow_z(b)) + ELBOW_SLACK if movers else math.inf

        rules = coupled_rules(profile, names, a, b) if profile is not None else []

        def inside(x) -> bool:  # the coupled rules, with their margin
            return all(float(np.abs(x[idx]).sum()) <= bound + 1e-9 for idx, bound in rules)

        def free(x) -> bool:  # `valid`: the caller's own condition too (a held item kept upright)
            if not inside(x):
                return False
            q = as_q(x)
            return _clear(iks, q, ignore, need) and (valid is None or valid(q))

        def edge(x, y) -> bool:  # (every pose k/n of the way clear: checked middle first, _edge_order)
            n = max(1, math.ceil(float(np.abs(y - x).max()) / EDGE_STEP))
            return all(free(x + (k / n) * (y - x)) for k in _edge_order(n))

        if edge(a, b):
            return [as_q(a), as_q(b)]
        if _HOOK is not None:
            # another planner first (a rehearsal's cuRobo service: roplay.sim.curobo_legs), held to exactly this
            # search's own rule (edge(): every pose EDGE_STEP apart clear by `need`, `valid`) and the safe ranges
            # (lo / hi); the RRT below only when it has no such path. No hook (the default): the RRT, as ever.
            got = _HOOK(iks=iks, names=names, a=a, b=b, edge=edge, lo=lo, hi=hi, sync_qpos=sync_qpos,
                        ignore=tuple(ignore), valid=valid)
            if got is not None:
                return [as_q(p) for p in got]
        rng = np.random.default_rng(seed)
        ta, tb = [a], [b]
        pa, pb = [-1], [-1]

        def extend(tree, par, x):
            i = int(np.argmin([float(np.abs(t - x).max()) for t in tree]))
            near = tree[i]
            d = x - near
            step = float(np.abs(d).max())
            y = x if step <= GROW else near + d * (GROW / step)
            if not edge(near, y):
                return None
            tree.append(y)
            par.append(i)
            return len(tree) - 1

        def connect(tree, par, x):
            while True:
                j = extend(tree, par, x)
                if j is None:
                    return None
                if float(np.abs(tree[j] - x).max()) < 1e-9:
                    return j

        def trace(tree, par, j):
            out = []
            while j != -1:
                out.append(tree[j])
                j = par[j]
            return out

        def sample():
            for _ in range(10):
                x = rng.uniform(lo, hi)
                for idx, bound in rules:  # into the coupled rules (scaled toward 0: still a uniform-ish draw)
                    s = float(np.abs(x[idx]).sum())
                    if s > bound and not still[idx].any():
                        x[idx] *= bound / s
                if elbow_z(x) <= z_cap or rng.random() > ELBOW_REDRAW:
                    return x
            return x

        def low(x, y) -> bool:  # a shortcut x -> y keeps the elbow under the cap (or no higher than it was)
            return all(elbow_z(x + f * (y - x)) <= z_cap for f in (0.25, 0.5, 0.75))

        swapped = False
        for _ in range(iters):
            x = sample() if rng.random() > 0.1 else (tb[0] if not swapped else ta[0])
            j = extend(ta, pa, x)
            if j is not None:
                k = connect(tb, pb, ta[j])
                if k is not None:
                    left, right = trace(ta, pa, j)[::-1], trace(tb, pb, k)
                    path = left + right[1:]
                    if swapped:
                        path = path[::-1]
                    return [as_q(p) for p in _blend(_shortcut(path, edge, rng, low), free, edge)]
            ta, tb, pa, pb = tb, ta, pb, pa
            swapped = not swapped
        return None
    finally:
        for k, ik in iks.items():
            ik.cfg.update(saved[k])


def _shortcut(path: List[np.ndarray], edge, rng, low=None) -> List[np.ndarray]:
    """Random shortcuts that stay clear (and, `low`, keep the elbow under the planner's cap)."""
    path = list(path)
    for _ in range(SHORTCUTS):
        if len(path) <= 2:
            break
        i, j = sorted(rng.choice(len(path), 2, replace=False))
        # (the elbow rule first: three poses' forward kinematics against a whole leg's clearance checks; both are
        # plain yes / no on the same two poses, so the order doesn't change the answer)
        if j - i > 1 and (low is None or low(path[i], path[j])) and edge(path[i], path[j]):
            path = path[:i + 1] + path[j:]
    return path


def _blend(path: List[np.ndarray], free, edge) -> List[np.ndarray]:
    """Each corner -> a quadratic Bezier from BLEND_FRAC back along the leg in to BLEND_FRAC along the
    leg out (capped at BLEND_MAX), sampled BLEND_N times: tangent to both legs, so the joint velocity
    turns smoothly instead of reversing within a tick. A blend that isn't clear keeps its corner."""
    if len(path) <= 2:
        return path
    out = [path[0]]
    for i in range(1, len(path) - 1):
        A, P, B = path[i - 1], path[i], path[i + 1]
        la, lb = float(np.abs(P - A).max()), float(np.abs(B - P).max())
        rho = min(BLEND_MAX, BLEND_FRAC * la, BLEND_FRAC * lb)
        if rho < 1e-3:
            out.append(P)
            continue
        Pa, Pb = P - (rho / la) * (P - A), P + (rho / lb) * (B - P)
        pts = [(1 - u) ** 2 * Pa + 2 * u * (1 - u) * P + u ** 2 * Pb for u in np.linspace(0.0, 1.0, BLEND_N)]
        if all(free(x) for x in pts) and edge(out[-1], pts[0]) and \
                all(edge(x, y) for x, y in zip(pts, pts[1:])):
            out += pts
        else:
            out.append(P)
    out.append(path[-1])
    return out


def stream_joint_path(robot, path: Sequence[Mapping[str, float]], frac_vmax: Optional[float] = None,
                      classes=None, ik=None) -> None:
    """One move through the path's poses (no stop at the corners), timed by roplay.motion.timing:
    time-optimal under the joint speed and acceleration limits, jerk-limited ends. `frac_vmax`: an
    optional lower peak speed (share of the cap) for a caller that wants one. `classes`: the speed class
    (roplay.robot.speed_policy) of every segment, or one for all (None: the profile's default class); "reach"
    with `ik` (the arm's ArmIK): transit, then approach for the hand's last speed_classes.approach_dist_m."""
    from roplay.motion import timing

    names = [n for n in path[-1] if any(abs(p[n] - path[0][n]) > 1e-12 for p in path)]  # only what moves
    if not names:
        return
    if classes == "reach":
        classes = timing.reach_classes(robot.profile, ik, path) if ik is not None else "transit"
    lim = timing.limits_for(robot)
    if frac_vmax is not None:
        from dataclasses import replace

        top = frac_vmax * lim.cap * lim.scale  # (every class, and the default, under the caller's share of the cap)
        lim = replace(lim, vel=min(lim.vel, top),
                      classes=tuple((n, min(v, top), a, r) for n, v, a, r in lim.classes))
    # a path that starts from a reading a hair outside a joint's safe range (a stiff joint sags past
    # its margin) is streamed clipped into it: never a command the safety check refuses
    timing.stream(robot, names, path, lim=lim, classes=classes)
