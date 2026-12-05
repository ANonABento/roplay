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
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

FRAGMENT_NEAR = 0.02  # m: a point this close to another object's point touches it
FRAGMENT_SHARE = 0.6  # this share of a smaller object's points touching a bigger one: a piece of it
FRAGMENT_RATIO = 2.0  # the parent has at least this many times the points
OUTLINE_PX = 3  # px: a piece's mask pixel this close to the parent's mask is on its outline
PIECE_PTS = 150  # fewer points than this, lying low: a speck (scene ROBOT_PART_PTS)
SPECK_PTS = 60  # fewer points than this, any height: a speck too (a 4 cm plug by the wall read 30-45; the
#                  cube half hidden in the bin still showed 85)
ROBOT_OWN_M = 0.04  # m: a reading this close to the robot model at the look is the robot (obstacles.ROBOT_NEAR)
ROBOT_OWN_SHARE = 0.5  # this share of an object's readings on the robot: the robot's own (cable, camera, finger)
PIECE_THIN = 0.03  # m: thinner than this across, a piece of something may be a stretch of its wall (12-05 08:49: a
#                    bin's front wall 2.2 cm thick, 27 points, read apart from the bin)
SUPPORT_TOL = 0.03  # m: an item's base this close to the work surface's plane rests on it
REACH_LEAN = 0.10  # m past the straight arm (shoulder -> tool point): a lean the stance adds (it refits the
#                    torso for misses up to 0.2 m; half of that is a reach worth offering)
SHOULDERS = ("arm_l_link2", "arm_r_link2")  # the arms' shoulder bodies (the G2's; another robot names its own)
TOOLS = ("left_tool_tcp", "right_tool_tcp")


def arm_reach(joints: Dict[str, float]) -> List[Tuple[np.ndarray, float]]:
    """[(shoulder position (floor frame), straight-arm length shoulder -> tool point)] per arm, the
    torso as at `joints` (arms straight: the model's zero pose gives the length)."""
    import mujoco

    from roplay.perception.eyes.scene import _Robot

    R = _Robot.get()
    m, d = R.m, R.d
    d.qpos[:] = m.qpos0
    mujoco.mj_kinematics(m, d)
    lengths = []
    for sb, tool in zip(SHOULDERS, TOOLS):
        try:
            lengths.append(float(np.linalg.norm(d.site(tool).xpos - d.body(sb).xpos)))
        except KeyError:
            lengths.append(None)
    for n, v in joints.items():
        if "_body_" not in n:  # the torso only: the arms' own joints don't move their shoulders
            continue
        try:
            d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
        except KeyError:
            pass
    mujoco.mj_kinematics(m, d)
    out = []
    for sb, L in zip(SHOULDERS, lengths):
        if L is None:
            continue
        out.append((d.body(sb).xpos + np.array([0.0, 0.0, R.base_z]), L))
    return out


def within_reach(p: np.ndarray, joints: Dict[str, float], lean: float = REACH_LEAN) -> bool:
    """Is floor-frame point p (an item's centre) within an arm's reach (+ `lean`) at this torso?"""
    p = np.asarray(p, float)
    return any(float(np.linalg.norm(p - s)) <= L + lean for s, L in arm_reach(joints))


def item_or_why(ov, o) -> Optional[str]:
    """None: `o` is an item the brain may be asked about; else why it is scenery."""
    from roplay.perception.eyes.objects import _footprint_ok, on_twin_table, robot_part

    if o.label == "bin":
        return None
    s = ov.scene.work_surface if ov.scene is not None else None
    if s is None:
        return None
    if abs(o.surface_z - _plane_under(s, o.pose[:2])) > SUPPORT_TOL:
        return "not on the work surface"
    if not on_twin_table(ov, o):
        return "past the work table"
    if not within_reach(np.asarray(o.pose[:3]), ov.scene.frames.joints):
        return "out of reach"
    if not o.flat and _speck(o):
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
    from roplay.perception.eyes.obstacles import robot_points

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
    key = tuple(sorted((k, round(float(v), 4)) for k, v in fr.joints.items())) if fr is not None else ()
    cache = getattr(ov, "_robot_tree", None)
    if cache is None or cache[0] != key:
        rp = robot_points(fr.joints if fr is not None else {})
        cache = (key, cKDTree(rp) if len(rp) else None)
        ov._robot_tree = cache
    if cache[1] is None:
        return False
    d = cache[1].query(P, distance_upper_bound=ROBOT_OWN_M)[0]
    return float((d <= ROBOT_OWN_M).mean()) >= ROBOT_OWN_SHARE


def _speck(o) -> bool:
    from roplay.perception.eyes.objects import LOW_OBJECT

    n = len(o.points)
    return n < SPECK_PTS or (n < PIECE_PTS and float(o.extents[2]) <= LOW_OBJECT)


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
    if not _speck(o) and min(o.extents[:2]) >= PIECE_THIN:
        return 0.0  # a thing of its own
    t = _touch_3d(view, o, par, trees)
    return t if t >= FRAGMENT_SHARE else max(t, _on_outline(o, par))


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
    return {"merged": merged, "scenery": [(o.oid, why) for o, why in scenery], "items": [o.oid for o in keep],
            **({"superquadric": sq} if sq else {})}


def describe_scenery(scenery: Sequence) -> List[Dict]:
    return [dict(oid=o.oid, why=why, pose=[round(float(v), 4) for v in o.pose],
                 extents=[round(float(v), 4) for v in o.extents], n_points=len(o.points), flat=bool(o.flat))
            for o, why in scenery]


__all__ = ["arm_reach", "within_reach", "item_or_why", "merge_fragments", "tidy", "describe_scenery"]
