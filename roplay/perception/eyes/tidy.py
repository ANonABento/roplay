"""What matters on a look: the items the brain may be asked about, and the rest.

    ov = look_objects(view, seg)      # calls tidy(ov) at its end
    ov.objects                        # items: on the work table, within an arm's reach, shaped like a thing
    ov.scenery                        # [(SeenObject, why)]: seen, never offered (their points stay obstacles)

A look sees more than the table: clutter on the next tables, a cable, the wall's corner, and pieces of
one thing that the segmenter cut apart (a 2 cm sliver, a stretch of the bin's rim seen up close). Robot
day 12-05: 10-17 "objects" per look for a table holding a cube and a bin. The rules, from geometry and
support only (no names):

1. Fragments join their parent (connectivity). A fragment is small -- a speck (under PIECE_PTS points
   lying low, under LOW_OBJECT; or under SPECK_PTS at any height) or thin (under PIECE_THIN across: a
   stretch of a wall) -- and its parent has FRAGMENT_RATIO x its points. It joins the parent most of its points (FRAGMENT_SHARE) lie within
   FRAGMENT_NEAR of (touching in 3-D), or along whose outline in the image most of its mask lies
   (FRAGMENT_SHARE within OUTLINE_PX): bin rim, wall and floor pieces -> the bin. The parent takes its
   points, mask and regions and is refitted (the bin keeps its own fit: the drop target as found).
   Only small pieces: a thing of its own size next to (or inside) another stays itself (a cube dropped
   in the bin touches it everywhere and shows 85 points over the rim: 12-05 12:39; 5 cm across, 8 cm
   tall: neither a speck nor thin).
2. An item rests on the work surface (its base at the plane, within SUPPORT_TOL) inside the table the
   rehearsal gets (`on_twin_table`: an item the twin can't stand up can't be rehearsed, so it can't be
   picked), within an arm's reach (`within_reach`: the straight arm from the shoulder at the look's
   torso, plus REACH_LEAN for a lean), is no speck (a cable's bit, a label on the robot's arm, the
   box on the wall's corner: 30-100 points, 1-2 cm tall), has a thing's footprint (no sliver) that the
   hand can close on (its narrow side within the widest gripper opening: a robot fact) and isn't the
   robot's own (`robot_part`: a small region by a wrist; `on_robot`: the depth under its mask lies on the
   robot model at the look -- any link, the wrist camera, cables along them).
3. Everything else is scenery: out of `ov.objects` (find never offers it, the brain never hears of it)
   and into `ov.scenery` with the reason. Its points are not handed over as an item, so within the
   obstacle reach (obstacles.REACH_M) they become seen obstacles for the rehearsal, and past it they
   are dropped -- as any unexplained point is (and points within obstacles.ROBOT_NEAR of the robot model
   are the robot there too: of the robot's own, only what lies off the model stays an obstacle).
The drop target (label "bin") is never scenery: it is chosen by the person's words and its hollow.

Numbers that follow the look (audit 12-08, B1): the support tolerance grows with the plane's own depth noise at the
item's range (support_tol), the speck counts shrink past SPECK_RANGE_M (speck_scale), the arms come from the profile
(arm_bodies). Nothing set aside is silent: tidy ends with the self-checks (eyes/checks.py) -- S1 when something
within reach on the table plane was set aside as "past the work table", S3 with how far out of reach things are.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

FRAGMENT_NEAR = 0.02  # m: a point this close to another object's point touches it
FRAGMENT_SHARE = 0.6  # this share of a smaller object's points touching a bigger one: a piece of it
FRAGMENT_RATIO = 2.0  # the parent has at least this many times the points
FLAT_IN_SHARE = 0.8  # a footprint-only thing with this share of its mask inside a bigger object's: on that object
OUTLINE_PX = 3  # px: a piece's mask pixel this close to the parent's mask is on its outline
PIECE_PTS = 150  # fewer points than this, lying low: a speck (scene ROBOT_PART_PTS)
SPECK_PTS = 60  # fewer points than this, any height: a speck too (a 4 cm plug by the wall read 30-45; the
#                  cube half hidden in the bin still showed 85)
# Both counts were set at the 12-05 work spot, ~SPECK_RANGE_M from the head camera; a thing's points fall as 1 /
# range^2 (each pixel's footprint grows), so past that range the counts scale down with it (EYE-54: a small item
# further away -- 12-08 the robot stood 9 cm further back -- was "a speck"), never under SPECK_SCALE_MIN x; nearer,
# they stay (never more aggressive than the counts the looks were tuned on)
SPECK_RANGE_M = 1.0
SPECK_SCALE_MIN = 0.25
SPECK_BIG_M = 0.03  # m: a "speck" this big across is said (a small item, not junk: the count rule may be wrong)
from roplay.perception.eyes.obstacles import ROBOT_NEAR as ROBOT_OWN_M  # noqa: E402 -- one value (EYE-16)

ROBOT_OWN_SHARE = 0.5  # this share of an object's readings on the robot: the robot's own (cable, camera, finger)
PIECE_THIN = 0.03  # m: thinner than this across, a piece of something may be a stretch of its wall (12-05 08:49: a
#                    bin's front wall 2.2 cm thick, 27 points, read apart from the bin)
SUPPORT_TOL = 0.03  # m: an item's base this close to the work surface's plane rests on it -- or, with a noisy
#                     plane, SUPPORT_K x its noise at the item's range (whichever is more)
SUPPORT_K = 4.0
REACH_LEAN = 0.10  # m past the straight arm (shoulder -> tool point): a lean the stance adds (it refits the
#                    torso for misses up to 0.2 m; half of that is a reach worth offering)
SHOULDERS = ("arm_l_link2", "arm_r_link2")  # the arms' shoulder bodies (the G2's; another robot names its own)
TOOLS = ("left_tool_tcp", "right_tool_tcp")


def arm_bodies() -> List[Tuple[str, str]]:
    """[(shoulder body, tool site)] per arm, from the profile (EYE-56): the body the arm's second joint moves,
    and its end effector's "<name>_tcp" site; SHOULDERS / TOOLS (the G2's names) for a profile without arms."""
    from roplay.perception.eyes.scene import _Robot

    R = _Robot.get()
    out = []
    for arm in (getattr(R.P, "arms", None) or {}).values():
        try:
            out.append((R.m.body(R.m.jnt_bodyid[R.m.joint(arm.joints[1]).id]).name, f"{arm.end_effector}_tcp"))
        except (KeyError, IndexError):
            continue
    return out or list(zip(SHOULDERS, TOOLS))


def arm_reach(joints: Dict[str, float]) -> List[Tuple[np.ndarray, float]]:
    """[(shoulder position (floor frame), straight-arm length shoulder -> tool point)] per arm, the
    torso as at `joints` (arms straight: the model's zero pose gives the length). Raises when no arm's
    shoulder and tool are in the model (EYE-57: was [] -- every item then silently "out of reach")."""
    import mujoco

    from roplay.perception.eyes.scene import _Robot

    R = _Robot.get()
    m, d = R.m, R.d
    d.qpos[:] = m.qpos0
    mujoco.mj_kinematics(m, d)
    lengths = []
    names = arm_bodies()
    for sb, tool in names:
        try:
            lengths.append(float(np.linalg.norm(d.site(tool).xpos - d.body(sb).xpos)))
        except KeyError:
            lengths.append(None)
    if not any(L is not None for L in lengths):
        raise RuntimeError(f"arm reach: none of the arms' shoulder / tool names are in the robot model: {names}")
    for n, v in joints.items():
        if "_body_" not in n:  # the torso only: the arms' own joints don't move their shoulders
            continue
        try:
            d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
        except KeyError:
            pass
    mujoco.mj_kinematics(m, d)
    out = []
    for (sb, _), L in zip(names, lengths):
        if L is None:
            continue
        out.append((d.body(sb).xpos + np.array([0.0, 0.0, R.base_z]), L))
    return out


def reach_gap(p: np.ndarray, joints: Dict[str, float], lean: float = REACH_LEAN) -> float:
    """How far (m) floor-frame point p lies past the nearest arm's reach (+ `lean`) at this torso; <= 0: within."""
    p = np.asarray(p, float)
    return min(float(np.linalg.norm(p - s)) - (L + lean) for s, L in arm_reach(joints))


def within_reach(p: np.ndarray, joints: Dict[str, float], lean: float = REACH_LEAN) -> bool:
    """Is floor-frame point p (an item's centre) within an arm's reach (+ `lean`) at this torso?"""
    return reach_gap(p, joints, lean) <= 0.0


def _origin(view) -> Optional[np.ndarray]:
    from roplay.perception.eyes.obstacles import _camera_origin

    return _camera_origin(view)


def _range(view, p) -> float:
    o = _origin(view)
    return float(np.linalg.norm(np.asarray(p[:3], float) - o)) if o is not None else SPECK_RANGE_M


def support_tol(s, view, p) -> float:
    """How far an item's base may sit from the plane under it and still rest on it: SUPPORT_TOL, or SUPPORT_K x
    the plane's noise at the item's range when that is more."""
    if not hasattr(s, "sigma_at"):
        return SUPPORT_TOL
    return max(SUPPORT_TOL, SUPPORT_K * float(s.sigma_at(_range(view, p))))


def on_work_plane(ov, o) -> bool:
    """Does o's base rest on the work surface's plane (the plane under it, within support_tol)?"""
    s = ov.scene.work_surface if ov.scene is not None else None
    return s is not None and abs(o.surface_z - _plane_under(s, o.pose[:2])) <= support_tol(s, ov.scene, o.pose)


def item_or_why(ov, o) -> Optional[str]:
    """None: `o` is an item the brain may be asked about; else why it is scenery."""
    from roplay.perception.eyes.objects import _footprint_ok, on_twin_table, robot_part

    if o.label == "bin":
        return None
    s = ov.scene.work_surface if ov.scene is not None else None
    if s is None:
        return None
    if not on_work_plane(ov, o):
        return "not on the work surface"
    if not on_twin_table(ov, o):
        return "past the work table"
    if not within_reach(np.asarray(o.pose[:3]), ov.scene.frames.joints):
        return "out of reach"
    if not o.flat and _speck(o, _range(ov.scene, o.pose)):
        return "a speck"
    if not o.flat and not _footprint_ok(o.extents[:2], o.extents[2]):
        return "a sliver"
    if min(o.extents[:2]) > _widest_grip():
        return "too big to hold"
    if robot_part(ov, o) or on_robot(ov, o):
        return "the robot's own"
    return None


def on_robot(ov, o) -> bool:
    """Is `o` the robot itself? The depth read under its mask (raw: the self-filter has taken the robot's
    points out of the cloud, so a mask on the robot gets no points and is placed flat from its footprint --
    12-05 16:58: two marks on the parked right gripper sat 'on the table' beside the cube) is mostly
    (ROBOT_OWN_SHARE of the readings) within ROBOT_OWN_M of the robot model's surface at the look's joints:
    any arm or gripper link, the wrist camera, the body. Masks with no readings: the points it has."""
    from roplay.perception.eyes.obstacles import robot_tree

    view = ov.scene
    cam, fr = getattr(view, "depth_cam", None), getattr(view, "frames", None)
    P = np.zeros((0, 3))
    if cam is not None and fr is not None and o.mask is not None and o.mask.any() and hasattr(fr, "depth_median"):
        depth = np.asarray(fr.depth_median())
        if depth.shape == o.mask.shape:
            m = o.mask & (depth > 0)
            if m.any():
                pc, _ = cam.points_cam(depth, m)
                P = cam.to_floor(pc)
    if not len(P) and not o.flat:
        P = o.points
    if not len(P):
        return False
    tree = robot_tree(fr.joints if fr is not None else {})  # built once per joints (obstacles.py)
    if tree is None:
        return False
    d = tree.query(P, distance_upper_bound=ROBOT_OWN_M)[0]
    return float((d <= ROBOT_OWN_M).mean()) >= ROBOT_OWN_SHARE


def speck_scale(r: Optional[float]) -> float:
    """The speck counts' scale at range r (m) from the camera (see SPECK_RANGE_M)."""
    if r is None or r <= SPECK_RANGE_M:
        return 1.0
    return max(SPECK_SCALE_MIN, (SPECK_RANGE_M / r) ** 2)


def _speck(o, r: Optional[float] = None) -> bool:
    from roplay.perception.eyes.objects import LOW_OBJECT

    n = len(o.points)
    k = speck_scale(r)
    return n < SPECK_PTS * k or (n < PIECE_PTS * k and float(o.extents[2]) <= LOW_OBJECT)


def _widest_grip() -> float:
    from roplay.perception.eyes.scene import _Robot

    return max(e.max_width_m for e in _Robot.get().P.end_effectors.values())


def _plane_under(s, xy) -> float:
    return float(-(s.d + s.normal[0] * xy[0] + s.normal[1] * xy[1]) / s.normal[2])


def _touch_3d(view, o, par, trees: Dict) -> float:
    if par.oid not in trees:
        trees[par.oid] = cKDTree(view.cloud[par.idx])
    d = trees[par.oid].query(view.cloud[o.idx], distance_upper_bound=FRAGMENT_NEAR)[0]
    return float((d <= FRAGMENT_NEAR).mean())


def _on_outline(o, par) -> float:
    """Share of o's mask within OUTLINE_PX of par's mask."""
    from scipy import ndimage

    n = int(o.mask.sum())
    if not n or not par.mask.any():
        return 0.0
    v, u = np.nonzero(o.mask)
    v0, v1, u0, u1 = max(0, v.min() - OUTLINE_PX), v.max() + OUTLINE_PX + 1, max(0, u.min() - OUTLINE_PX), u.max() + OUTLINE_PX + 1
    near = ndimage.binary_dilation(par.mask[v0:v1, u0:u1], iterations=OUTLINE_PX)
    return float((o.mask[v0:v1, u0:u1] & near).sum() / n)


def _piece_share(view, o, par, trees: Dict) -> float:
    """How much o is a piece of par (0..1; >= FRAGMENT_SHARE: it is)."""
    if not _speck(o, _range(view, o.pose)) and min(o.extents[:2]) >= PIECE_THIN:
        return 0.0  # a thing of its own
    t = _touch_3d(view, o, par, trees)
    return t if t >= FRAGMENT_SHARE else max(t, _on_outline(o, par))


def piece_of(ov, o):
    """The object `o` is a piece of (rule 1, as merge_fragments decides it), or None. For a thing found after the
    tidy (find's promote / carve / footprint: 12-11, "the cube" -> five 2 cm "items" carved out of the cube, one per
    sticker). A thing placed from its footprint alone (no depth points): a piece of the object whose mask holds
    FLAT_IN_SHARE of its mask and is FRAGMENT_RATIO x bigger (it is seen on that object, not on the table)."""
    from roplay.perception.eyes.objects import _contains

    if o.idx is None or not len(o.idx) or o.flat:
        n = int(o.mask.sum()) if o.mask is not None else 0
        hosts = [p for p in ov.objects if p is not o and p.label != "bin" and p.mask is not None and n
                 and p.mask.sum() >= FRAGMENT_RATIO * n and _contains(p.mask, o.mask) >= FLAT_IN_SHARE]
        return max(hosts, key=lambda p: _contains(p.mask, o.mask)) if hosts else None
    best, share, trees = None, 0.0, {}
    for par in ov.objects:
        if par is o or par.label == "bin" or par.idx is None or par.flat or len(par.idx) < FRAGMENT_RATIO * len(o.idx):
            continue
        sh = _piece_share(ov.scene, o, par, trees)
        if sh > share:
            best, share = par, sh
    return best if share >= FRAGMENT_SHARE else None


def merge_fragments(ov) -> List[Tuple[str, str]]:
    """Rule 1: pieces join their parent. Returns [(piece oid, parent oid)]."""
    from roplay.perception.eyes.objects import BOX_EDGE_PX, EDGE_PX, _depth_fx, fit_shape

    view = ov.scene
    merged: List[Tuple[str, str]] = []
    objs = sorted([o for o in ov.objects if o.idx is not None and len(o.idx) and not o.flat], key=lambda o: -len(o.idx))
    trees: Dict[str, cKDTree] = {}
    gone: set = set()
    for o in reversed(objs):  # smallest first: a piece of a piece ends in the biggest
        if o.label == "bin" or o.oid in gone:
            continue
        best, share = None, 0.0
        for par in objs:
            if par is o or par.oid in gone or len(par.idx) < FRAGMENT_RATIO * len(o.idx):
                continue
            sh = _piece_share(view, o, par, trees)
            if sh > share:
                best, share = par, sh
        if best is None or share < FRAGMENT_SHARE:
            continue
        best.idx = np.union1d(best.idx, o.idx)
        best.points = view.cloud[best.idx]
        best.mask = best.mask | o.mask
        best.regions = sorted(set(best.regions) | set(o.regions))
        trees.pop(best.oid, None)
        if best.label != "bin":  # the bin is the drop target as found: its own fit (a rim piece adds nothing to it)
            f = fit_shape(best.points, best.surface_z, view.T_color[:3, 3], edge_px=EDGE_PX, depth_fx=_depth_fx(),
                          box_edge_px=BOX_EDGE_PX, superquadric=False)
            best.set_fit(f)
        gone.add(o.oid)
        merged.append((o.oid, best.oid))
    ov.objects = [o for o in ov.objects if o.oid not in gone]
    return merged


def tidy(ov) -> Dict:
    """Rules 1-3 on a look's objects (in place). Returns a note: merged pieces, scenery with reasons."""
    merged = merge_fragments(ov)
    keep, scenery = [], list(getattr(ov, "scenery", None) or [])
    for o in ov.objects:
        why = item_or_why(ov, o)
        if why is None:
            keep.append(o)
        else:
            scenery.append((o, why))
    ov.objects, ov.scenery = keep, scenery
    explained = {r for o in ov.objects for r in o.regions}
    ov.unexplained = [r.rid for r in ov.scene.regions if r.rid not in explained]
    from roplay.perception.eyes.objects import shape_tiers

    sq = shape_tiers(ov)  # the superquadric tier, on the items only (not on scenery or the bin: ~40 ms each)
    # the self-checks (eyes/checks.py: S1 items on the plane but off the table, S2 the table rect, S3 the surface
    # and the bin): logged loudly once, kept on the look (look.json `checks`, the scene's obstacle_note)
    from roplay.perception.eyes.checks import look_checks

    ov.checks = look_checks(ov)
    return {"merged": merged, "scenery": [(o.oid, why) for o, why in scenery], "items": [o.oid for o in keep],
            **({"superquadric": sq} if sq else {})}


def describe_scenery(scenery: Sequence) -> List[Dict]:
    return [dict(oid=o.oid, why=why, pose=[round(float(v), 4) for v in o.pose],
                 extents=[round(float(v), 4) for v in o.extents], n_points=len(o.points), flat=bool(o.flat))
            for o, why in scenery]


__all__ = ["arm_reach", "arm_bodies", "reach_gap", "within_reach", "on_work_plane", "support_tol", "speck_scale",
           "item_or_why", "merge_fragments", "tidy", "describe_scenery"]
