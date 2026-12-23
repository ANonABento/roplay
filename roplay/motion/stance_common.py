"""Stance planning's shared pieces (split out of stance.py, moved as they were): the data a plan is made of
(Waypoint, GripOption, Stance, Check, GrabPlan), the base-frame helpers, the body clearance, the gripper setter and the
constants more than one of the stance modules reads. stance.py re-exports every name here; this module never imports
stance.py."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import mujoco
import numpy as np

from roplay.embodiment.profile import EmbodimentProfile
from roplay.motion.shared import PICK_LIFT_M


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


def _blend(q0: Mapping[str, float], q1: Mapping[str, float], n: int = 12) -> List[Dict[str, float]]:
    """Poses along a straight joint move q0 -> q1 (the names both have), q0 excluded, q1 included."""
    names = [j for j in q1 if j in q0]
    return [{j: q0[j] + f * (q1[j] - q0[j]) for j in names} for f in np.linspace(0.0, 1.0, n + 1)[1:]]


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


def item_tilt_base(item_up: Optional[Sequence[float]], base_yaw: float) -> Optional[np.ndarray]:
    """The rotation (base_link) that stands an upright item along its own up `item_up` (world unit vector: the
    tilted top's normal it stands on), the shortest turn from the vertical as the twin stands it (venue.quat_z_to);
    None when there is none or it is level (then every grip is exactly as before)."""
    if item_up is None:
        return None
    n = np.asarray(item_up, float)
    n = n / np.linalg.norm(n)
    if n[2] >= 1.0 - 1e-12:
        return None
    from roplay.sim.venue import quat_z_to

    c, s = math.cos(base_yaw), math.sin(base_yaw)
    nb = np.array([c * n[0] + s * n[1], -s * n[0] + c * n[1], n[2]])  # (world -> base_link: the base's yaw)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(quat_z_to(nb), float))
    return R.reshape(3, 3)


def item_frame(gp, Rw: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[Tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """The frame of the item a planner `gp` is planning for (GrabPlanner.plan's item_up, kept as gp._tilt_b), for the
    grasp search: its tilt (base_link), that with the world's (Rw: base_link -> world) and its up in base_link, the
    lift's direction. Level (or a planner without one): None, None and straight up."""
    tilt_b = getattr(gp, "_tilt_b", None)
    if tilt_b is None:
        return None, None, np.array([0.0, 0.0, 1.0])
    return tilt_b, (tilt_b, Rw @ tilt_b @ Rw.T), tilt_b[:, 2]


def tilt_options(options: Sequence[GripOption], center_base, tilt: Optional[np.ndarray]) -> List[GripOption]:
    """Grip options made around an upright item, turned with it about its centre (base_link) onto its own frame
    (item_tilt_base): waypoints, approach and finger, its lift along its own up. tilt None: as they are."""
    if tilt is None:
        return list(options)
    c = np.asarray(center_base, float)
    for o in options:
        o.waypoints = [Waypoint(c + tilt @ (np.asarray(w.pos, float) - c),
                                None if w.approach is None else tilt @ np.asarray(w.approach, float), w.cone_deg)
                       for w in o.waypoints]
        if o.finger is not None:
            o.finger = tilt @ np.asarray(o.finger, float)
    return list(options)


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
