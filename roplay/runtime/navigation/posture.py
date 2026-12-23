"""Arm posture for driving: how far the arms stick out, a natural carry pose, and whether an arm
move is clear of the furniture.

Why the arms matter for driving: at the ready pose the hands are ~0.87 m from the base centre
(the base itself is 0.40 m), so turning on the spot sweeps a circle more than twice the base's,
and a robot driving across a room with its arms held out ahead looks wrong and is a hazard to
people. So the arms come in only when the route needs it (`trip.py` decides), and when they do
they go to a carry pose a person would use: hands low in front of the hips, pointing down,
wrists near neutral, elbows down by the body -- solved by the arm IK from those rules on the
robot model alone, so any robot gets its own (nothing here is G2-specific numbers).

    reach = arm_reach(model, profile, qpos, joints)   # m from base_link, arms as given
    carry = carry_pose(profile)                       # {joint: angle}, cached per profile
    gap = joint_path_gap(model, qpos, q_from, q_to)   # smallest arm-to-furniture gap on the way
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import mujoco
import numpy as np

from roplay.embodiment.profile import EmbodimentProfile

ARM_PREFIXES = ("arm_", "gripper_")
ROBOT_PREFIXES = ARM_PREFIXES + ("body_", "head_", "base_link", "chassis")  # the twin's robot bodies
CARRY_INSIDE = 0.0  # m inside the base footprint (the bounding-box corners already overstate the arm by 1-2 cm)
CARRY_SELF_GAP = 0.03  # m: and this far from the robot's own body / other arm (plain metres: the IK's
#   SELF_GAP went 23 -> 12 mm for table work; the pose the arms drive and tuck in keeps the stricter gap)
# where the carry pose's hand may be (base frame) and how it's turned: hands in front of the hips
# and a little apart, well below the shoulder, leaning a little forward, palms turned in a bit.
# (A hand straight down swings the elbow out past the base; leaning / turning it keeps the elbow
# in by the body, the way a person's arms hang.)
CARRY_X = (0.20, 0.28)
CARRY_Y = (0.18, 0.24)
CARRY_Z_DROP = (0.70, 0.80)  # m below the shoulder
CARRY_TILT = (0.3, 0.6)  # rad the hand leans forward from pointing straight down
CARRY_SPIN = (0.0, 0.8, -0.8, 1.57)  # rad about the vertical (mirrored for the left hand)
CARRY_VERSION = 4  # bump when the carry search changes (the cache only keys on the model + these numbers)


@dataclass(frozen=True)
class CarrySpots:
    """Where the carry pose's hand may be (base frame, m) and how it is turned (rad): the search grid."""
    x: Tuple[float, ...]
    y: Tuple[float, ...]
    z_drop: Tuple[float, ...]  # below the shoulder
    tilt: Tuple[float, ...]  # forward lean from pointing straight down (pi/2 = pointing ahead)
    spin: Tuple[float, ...]  # about the vertical, mirrored for the left hand


# "hips" (12-0x): hands low in front of the hips. "chest" (user 12-15: "elbows tucked back and the arms near the chest,
# more like a human"): hands up by the lower chest, close in, forearms near level, so at a table the hands are already
# above its top and unfold upward-free; elbows fall back along the body because the hand is close in and high.
CARRY_STYLES = {
    "hips": CarrySpots(CARRY_X, CARRY_Y, CARRY_Z_DROP, CARRY_TILT, CARRY_SPIN),
    # searched 12-15 (scratch grid, 1 536 spots per arm): with the shoulder only 7 cm off the centre line and the long
    # OmniPicker, a hand pointing down can't fold up to the chest (the IK fails) and a hand far out leaves the 0.40 m
    # footprint; the passing spots are close to the centre line, pointing ahead (tilt ~pi/2), turned in 0.8 rad.
    "chest": CarrySpots(x=(0.28, 0.34), y=(0.06, 0.12), z_drop=(0.25, 0.32), tilt=(1.57, 1.9), spin=(-0.8, -0.4)),
}
# "chest" fits only with the torso upright: in the crouch the robot rests and drives in (read 12-15: body joints
# -0.69 / 1.56 / -0.86) the lean puts the forearms past the footprint (0 of ~1 000 spots pass; carry_pose_test on the
# robot: 0.46 m > 0.45). It becomes the default when driving straightens the torso first.
CARRY_STYLE_DEFAULT = "hips"


def carry_style() -> str:
    """$ROPLAY_CARRY_STYLE (hips / chest), else the default."""
    import os

    st = os.environ.get("ROPLAY_CARRY_STYLE", CARRY_STYLE_DEFAULT)
    if st not in CARRY_STYLES:
        raise ValueError(f"ROPLAY_CARRY_STYLE={st!r}: one of {sorted(CARRY_STYLES)}")
    return st
NEUTRAL_W = 1.0  # cost per rad of wrist/forearm twist away from zero


@dataclass
class Carry:
    q: Dict[str, float]
    reach: float  # m, furthest arm part from base_link (planar)
    notes: List[str]


def _arm_geoms(m: mujoco.MjModel, prefixes: Sequence[str] = ARM_PREFIXES) -> np.ndarray:
    return np.array([g for g in range(m.ngeom)
                     if m.body(m.geom_bodyid[g]).name.startswith(tuple(prefixes))
                     and (m.geom_contype[g] or m.geom_conaffinity[g] or m.geom_group[g] < 3)], dtype=int)


def _corners(m: mujoco.MjModel, d: mujoco.MjData, geoms: np.ndarray) -> np.ndarray:
    """World corners of each geom's bounding box (8 per geom)."""
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    out = []
    for g in geoms:
        aabb = m.geom_aabb[g]  # centre (3) + half size (3), geom frame
        local = aabb[:3] + signs * aabb[3:]
        R = d.geom_xmat[g].reshape(3, 3)
        out.append(d.geom_xpos[g] + local @ R.T)
    return np.vstack(out) if out else np.zeros((0, 3))


def _with(m: mujoco.MjModel, qpos: np.ndarray, q: Mapping[str, float]) -> mujoco.MjData:
    d = mujoco.MjData(m)
    d.qpos[:] = qpos
    for j, v in q.items():
        d.qpos[m.jnt_qposadr[m.joint(j).id]] = v
    mujoco.mj_kinematics(m, d)
    return d


def _prefixes(arms: Optional[Sequence[str]]) -> Tuple[str, ...]:
    """Body-name prefixes of these arms ("right" -> arm_r_, gripper_r_, as ArmIK names them)."""
    if arms is None:
        return ARM_PREFIXES
    return tuple(f"{p}{a[0].lower()}_" for a in arms for p in ARM_PREFIXES)


def arm_points_base(m: mujoco.MjModel, profile: EmbodimentProfile, qpos: np.ndarray,
                    q: Mapping[str, float] = {}, arms: Optional[Sequence[str]] = None) -> np.ndarray:
    """Every arm / gripper bounding-box corner in base_link (x ahead, y left, z up), arms at q
    (others as in qpos); `arms`: only these arms' parts (default both)."""
    d = _with(m, qpos, q)
    pts = _corners(m, d, _arm_geoms(m, _prefixes(arms)))
    b = m.body(profile.base_frame).id
    R, p = d.xmat[b].reshape(3, 3), d.xpos[b]
    return (pts - p) @ R


def arm_reach(m: mujoco.MjModel, profile: EmbodimentProfile, qpos: np.ndarray,
              q: Mapping[str, float] = {}, below: Optional[float] = None) -> float:
    """How far (planar, from base_link) the furthest arm part is: the radius the base sweeps
    when it turns on the spot with the arms like this. `below` (m above base_link): only parts
    lower than this count -- a hand held up over table height passes over the tables."""
    pts = arm_points_base(m, profile, qpos, q)
    if below is not None:
        pts = pts[pts[:, 2] < below]
    return float(np.hypot(pts[:, 0], pts[:, 1]).max()) if len(pts) else 0.0


def footprint_radius(profile: EmbodimentProfile) -> float:
    """The base's own turning radius (front / back / side extents from the profile, if given)."""
    from roplay.sim.venue import ROBOT_RADIUS  # TODO: a footprint in the profile (robot fact)

    return ROBOT_RADIUS


def joint_path_gap(m: mujoco.MjModel, qpos: np.ndarray, q_from: Mapping[str, float],
                   q_to: Mapping[str, float], steps: int = 12, look: float = 0.15,
                   skip: Sequence[str] = (), arms: Optional[Sequence[str]] = None) -> Tuple[float, Optional[str]]:
    """Smallest gap between an arm part and anything that isn't the robot, along the straight
    joint move q_from -> q_to (all joints at once, as move_joints does). Returns (gap m, what).
    `skip`: body-name prefixes not to count; `arms`: only these arms' parts count ("right",
    "left"; default both) -- an arm that isn't moving, e.g. one holding an item, is left out."""
    mine, others = _pair_sets(m, tuple(arms) if arms else None, tuple(skip))
    best, what, ft = look, None, np.zeros(6)
    names = list(q_to)
    a = np.array([q_from.get(n, q_to[n]) for n in names])
    b = np.array([q_to[n] for n in names])
    r1, r2 = m.geom_rbound[mine], m.geom_rbound[others]
    for t in np.linspace(0.0, 1.0, steps):
        d = _with(m, qpos, dict(zip(names, a + t * (b - a), strict=True)))
        # bounding spheres first: only pairs that could be within `look` get the exact distance
        p1, p2 = d.geom_xpos[mine], d.geom_xpos[others]
        near = np.linalg.norm(p1[:, None, :] - p2[None, :, :], axis=2) - r1[:, None] - r2[None, :] < best
        for i, j in zip(*np.nonzero(near)):
            g1, g2 = int(mine[i]), int(others[j])
            dist = mujoco.mj_geomDistance(m, d, g1, g2, look, ft)
            if dist < best:
                best, what = dist, f"{m.body(m.geom_bodyid[g1]).name}|{m.body(m.geom_bodyid[g2]).name}"
    return float(best), what


_PAIRS: Dict[tuple, Tuple[mujoco.MjModel, np.ndarray, np.ndarray]] = {}  # model kept: ids get reused


def _pair_sets(m: mujoco.MjModel, arms: Optional[tuple], skip: tuple) -> Tuple[np.ndarray, np.ndarray]:
    """(arm geoms, non-robot geoms) that can collide, cached per model."""
    key = (arms, skip)
    if key not in _PAIRS or _PAIRS[key][0] is not m:
        solid = lambda g: bool(m.geom_contype[g] or m.geom_conaffinity[g])  # noqa: E731
        body = lambda g: m.body(m.geom_bodyid[g]).name  # noqa: E731
        mine = [g for g in _arm_geoms(m, _prefixes(arms)) if solid(g)]
        others = [g for g in range(m.ngeom)
                  if solid(g) and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE
                  and not body(g).startswith(ROBOT_PREFIXES + skip)]
        _PAIRS[key] = (m, np.array(mine, dtype=int), np.array(others, dtype=int))
    return _PAIRS[key][1:]


def _down_quat(tilt: float, spin: float, side: float) -> np.ndarray:
    """Hand pointing down (TCP z toward the floor), leaned `tilt` forward, turned `spin` about
    the vertical (mirrored for the left hand), as wxyz in base_link."""
    import mink

    z = np.array([math.sin(tilt), 0.0, -math.cos(tilt)])
    from roplay.motion.stance import turn_z_to

    R = turn_z_to(np.eye(3), z)
    c, s = math.cos(side * spin), math.sin(side * spin)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return mink.SO3.from_matrix(Rz @ R).wxyz


_CARRY: Dict[Tuple[str, str], Carry] = {}


def carry_pose(profile: EmbodimentProfile, style: Optional[str] = None) -> Carry:
    """The carry pose for this robot: solved once (~1 min) and cached per robot model + profile + style
    in data/reach/ (like the reach maps), then kept in memory."""
    import json

    from roplay.motion.reach import CACHE_DIR, _fingerprint
    from roplay.sim.g2_model import load_model

    style = style or carry_style()
    if (profile.embodiment_id, style) in _CARRY:
        return _CARRY[(profile.embodiment_id, style)]
    sp = CARRY_STYLES[style]
    m = load_model().compile()
    key = dict(x=sp.x, y=sp.y, z=sp.z_drop, tilt=sp.tilt, spin=sp.spin, inside=CARRY_INSIDE,
               gap=CARRY_SELF_GAP, w=NEUTRAL_W, v=CARRY_VERSION)
    tag = "" if style == "hips" else f"_{style}"  # (hips keeps its existing cache file name)
    path = CACHE_DIR / f"{profile.embodiment_id}_carry{tag}_{_fingerprint(m, profile, key)}.json"
    if path.exists():
        raw = json.loads(path.read_text())
        c = Carry(q=raw["q"], reach=raw["reach"], notes=raw["notes"])
    else:
        c = solve_carry(profile, m, spots=sp)
        if not c.notes:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(dict(q=c.q, reach=c.reach, notes=c.notes), indent=1))
    _CARRY[(profile.embodiment_id, style)] = c
    return c


def solve_carry(profile: EmbodimentProfile, model: Optional[mujoco.MjModel] = None,
                spots: Optional[CarrySpots] = None) -> Carry:
    """Search hand spots in front of the hips (leaning / turning options) with the arm IK on the
    robot alone, for each arm; keep the most relaxed pose (roll joints near neutral, far from
    limits) that keeps every arm part inside the footprint and clear of the body. Then make the
    pair symmetric: the better arm's pose mirrored onto the other (the IK can land the two arms
    on different solution branches -- one relaxed, one twisted), if the mirror passes the same
    checks."""
    from roplay.motion.ik import ArmIK
    from roplay.motion.reach import reference_torso
    from roplay.perception.lidar import base_link_height, blocks_base
    from roplay.sim.g2_model import load_model
    from roplay.sim.view import READY  # the arms start at the measured rest pose

    m = model if model is not None else load_model().compile()
    d = mujoco.MjData(m)
    for j, v in {**READY, **reference_torso(profile)}.items():  # torso upright, as when driving
        if j in profile.joints:
            d.qpos[m.jnt_qposadr[m.joint(j).id]] = v
    mujoco.mj_kinematics(m, d)
    limit = footprint_radius(profile) - CARRY_INSIDE
    base_b = m.body(profile.base_frame).id
    base_z = base_link_height(m, profile)
    iks = {arm: ArmIK(profile, m, arm) for arm in profile.arms}
    for ik in iks.values():
        ik.sync(d.qpos)

    def check(arm, q) -> Optional[float]:
        """Strain of arm pose q, or None if it sticks out of the footprint, touches the body or
        would be seen by the base's LiDAR (the robot drives in this pose: an arm part its
        obstacle filter keeps would stop the base on its own arm)."""
        pts = arm_points_base(m, profile, d.qpos, q, arms=[arm])
        if float(np.hypot(pts[:, 0], pts[:, 1]).max()) > limit:
            return None
        if profile.lidars and blocks_base(pts, base_z).any():
            return None
        ik = iks[arm]
        ik.set_joints(q)
        gap = ik.min_gap(scaled=False)
        ik.sync(d.qpos)
        return None if gap < CARRY_SELF_GAP else _strain(profile, profile.arms[arm].joints, q)

    found: Dict[str, Tuple[float, Dict[str, float]]] = {}
    cands: Dict[str, List[Tuple[float, Dict[str, float]]]] = {a: [] for a in profile.arms}  # every passing pose
    for arm in profile.arms:
        side = 1.0 if arm.startswith("l") else -1.0
        ik = iks[arm]
        sh = d.xpos[m.body(ik.shoulder_body).id] - d.xpos[base_b]
        sp = spots or CARRY_STYLES["hips"]
        for x in sp.x:
            for y in sp.y:
                for dz in sp.z_drop:
                    for tilt in sp.tilt:
                        for spin in sp.spin:
                            pos = np.array([x, side * y, sh[2] - dz])
                            res = ik.solve(pos, _down_quat(tilt, spin, side), frame="base", max_iters=150)
                            if not res.ok:
                                continue
                            st = check(arm, res.q)
                            if st is None:
                                continue
                            cost = st + 0.5 * tilt + 0.1 * abs(spin)
                            cands[arm].append((cost, res.q))
                            if arm not in found or cost < found[arm][0]:
                                found[arm] = (cost, res.q)
    notes: List[str] = []
    if len(profile.arms) == 2 and found:
        a, b = sorted(profile.arms)
        src = min(found, key=lambda k: found[k][0])
        dst = b if src == a else a
        # the best pose first, then the others in cost order: the body isn't exactly symmetric, so the best pose's
        # mirror can miss the other side's gap by a few mm where a slightly costlier one clears it (chest, 12-15)
        for cost, q_src in sorted(cands[src], key=lambda c: c[0]):
            mq = _mirror(m, profile, d, iks, src, q_src, dst)
            st = check(dst, mq) if mq else None
            if st is not None and (dst not in found or st <= found[dst][0] + 0.3):
                found[src], found[dst] = (cost, q_src), (st, mq)
                break
    out: Dict[str, float] = {}
    for arm in profile.arms:
        if arm not in found:
            notes.append(f"no carry pose found for the {arm} arm inside the footprint")
            continue
        out.update(found[arm][1])
    for j, v in out.items():
        d.qpos[m.jnt_qposadr[m.joint(j).id]] = v
    mujoco.mj_kinematics(m, d)
    if len(out) == sum(len(a.joints) for a in profile.arms.values()):
        for arm, ik in iks.items():  # the pair together: not touching each other
            ik.sync(d.qpos)
            if ik.min_gap(scaled=False) < CARRY_SELF_GAP:
                notes.append(f"the carry pose's {arm} arm comes within {CARRY_SELF_GAP * 100:.0f} cm of the body")
    reach = arm_reach(m, profile, d.qpos) if out else math.inf
    return Carry(q=out, reach=reach, notes=notes)


def _mirror(m, profile, d, iks, src: str, q_src: Mapping[str, float], dst: str) -> Optional[Dict[str, float]]:
    """dst arm's joints that mirror q_src across base_link's x-z plane: the joint sign pattern is
    found from the model (each link of dst lands on src's link mirrored), not assumed."""
    import itertools

    js, jd = profile.arms[src].joints, profile.arms[dst].joints
    if len(js) != len(jd):
        return None
    base_b = m.body(profile.base_frame).id

    def links(arm, q):
        dd = _with(m, d.qpos, q)
        R, p = dd.xmat[base_b].reshape(3, 3), dd.xpos[base_b]
        bodies = [m.jnt_bodyid[m.joint(j).id] for j in profile.arms[arm].joints]
        site = m.site(iks[arm].site).id
        pts = [dd.xpos[b] for b in bodies] + [dd.site_xpos[site]]
        return (np.array(pts) - p) @ R

    want = links(src, q_src) * np.array([1.0, -1.0, 1.0])
    best = None
    for signs in itertools.product((1.0, -1.0), repeat=len(js)):
        q = {b: sg * q_src[a] for a, b, sg in zip(js, jd, signs)}
        if position_ok(profile, q):
            err = float(np.abs(links(dst, q) - want).max())
            if best is None or err < best[0]:
                best = (err, q)
    return best[1] if best and best[0] < 0.01 else None


def position_ok(profile: EmbodimentProfile, q: Mapping[str, float]) -> bool:
    from roplay.robot.safety import position_violations

    return not position_violations(profile, dict(q))


def _strain(profile: EmbodimentProfile, joints: Sequence[str], q: Mapping[str, float]) -> float:
    """Lower = more relaxed: closeness to safe limits, plus twist in the upper-arm / forearm /
    wrist roll joints (a 7-joint arm's 3rd, 5th, 7th) away from zero -- a twisted arm is what
    makes a pose look contorted."""
    cost = 0.0
    for j in joints:
        lo, hi = profile.safe_range(j)
        margin = min(q[j] - lo, hi - q[j])
        cost += max(0.0, 0.4 - margin) * 2.0
    rolls = list(joints)[2::2]
    for j in rolls:
        cost += NEUTRAL_W * abs(q[j]) / max(1, len(rolls))
    return cost
