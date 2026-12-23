"""The work plane and the hand-over to the rehearsal: the table's tilt, the frame things on it are fitted in, the
twin's table rectangle, and to_tabletop (moved from roplay/perception/eyes/objects.py, which still offers every name).
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.perception.eyes.objects_common import NoWorkSurface, ObjectView, SeenObject
from roplay.perception.eyes.objects_tub import BIN_RIM_SLACK, bin_meas, in_bin_rim
from roplay.perception.eyes.scene import SceneView


# --- hand-over to the rehearsal ------------------------------------------------------------------------
TILT_MIN_POINTS = 2000  # the table plane's inliers below this: its tilt isn't trusted, the twin's top goes in level
TILT_MAX_RESIDUAL_M = 0.006  # m: the plane's robust residual above this (a cloth's folds, a warped top): level
TILT_MAX_DEG = 8.0  # deg: a fitted tilt past this is a bad fit, not a table things stand on: level (said)


def table_tilt(s) -> Tuple[float, float, Dict[str, Any]]:
    """The work plane's tilt for the twin's table (TableMeas.pitch / roll, rad, robot frame) and how it was got:
    the fitted plane's normal when the fit is trusted (points, residual, tilt within the limits above), else level
    (0, 0) with the reason. The twin models what was measured: any table, tilted or not, no scene rule."""
    from roplay.sim.venue import tilt_from_normal

    n = getattr(s, "normal", None)
    if n is None:
        return 0.0, 0.0, {"why": "level: no fitted table plane"}
    n = np.asarray(n, float)
    npts, res = int(getattr(s, "n_points", 0) or 0), float(getattr(s, "residual_m", 0.0) or 0.0)
    tilt = float(np.degrees(np.arccos(min(1.0, abs(float(n[2]) / max(1e-9, float(np.linalg.norm(n))))))))
    fit = dict(points=npts, residual_mm=round(res * 1e3, 2), fitted_tilt_deg=round(tilt, 2))
    why = None
    if npts < TILT_MIN_POINTS:
        why = f"{npts} plane points (< {TILT_MIN_POINTS})"
    elif res > TILT_MAX_RESIDUAL_M:
        why = f"plane residual {res * 1e3:.1f} mm (> {TILT_MAX_RESIDUAL_M * 1e3:.0f} mm)"
    elif tilt > TILT_MAX_DEG:
        why = f"fitted tilt {tilt:.1f} deg (> {TILT_MAX_DEG:.0f} deg: a bad fit)"
    if why is not None:
        return 0.0, 0.0, {"why": f"level: the plane fit isn't trusted ({why})", **fit}
    pitch, roll = tilt_from_normal(n)
    return pitch, roll, {"how": "the eyes' fitted table plane", **fit}


def _table_frame(view: SceneView, p: np.ndarray, surface_z: float) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """(R, o) for fitting points standing on the work plane in its frame: R turns +z to the plane's normal as the
    twin builds it (table_tilt: the trusted fit, else level), o the foot under the points' middle. (None, None): a
    level plane, or the points stand on something else (another surface's height under them)."""
    s = view.work_surface
    if s is None or not len(p):
        return None, None
    pitch, roll, _ = table_tilt(s)
    if not (pitch or roll):
        return None, None
    cxy = np.median(p[:, :2], axis=0)
    if abs(float(s.height_at(cxy)) - float(surface_z)) > TABLE_FRAME_Z_M:
        return None, None
    from roplay.sim.venue import quat_z_to, tilt_normal

    w, x, y, z = quat_z_to(tilt_normal(pitch, roll))  # (the twin's own turn of its tilted items)
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return R, np.array([cxy[0], cxy[1], float(s.height_at(cxy))])


TABLE_FRAME_Z_M = 0.01  # m: the surface under an item this close to the work plane's height there: it stands on it


def twin_table_rect(ov: ObjectView) -> Optional[Dict[str, Any]]:
    """The table rectangle `to_tabletop` hands the rehearsal (obstacles.handed_rect of obstacles.table_rect: its
    keys, the table frame turned by `yaw`), or None (no work surface). The one rule for tidy, find and the
    hand-over (EYE-52: the duplicate fallback that rebuilt an unclipped rectangle is gone)."""
    from roplay.perception.eyes.obstacles import handed_rect

    s = ov.scene.work_surface if ov.scene is not None else None
    return None if s is None else handed_rect(ov.scene)


def on_twin_table(ov: ObjectView, o: SeenObject) -> bool:
    """Standing on the table the rehearsal gets: its base on the plane under it (tidy.on_work_plane: the
    plane at the item, not the table's centre height -- EYE-36) and its centre inside the handed rectangle
    (what `to_tabletop` keeps). No table known (no scene): True."""
    from roplay.perception.eyes.obstacles import rect_contains
    from roplay.perception.eyes.tidy import on_work_plane

    r = twin_table_rect(ov)
    if r is None:
        return True
    return on_work_plane(ov, o) and rect_contains(r, float(o.pose[0]), float(o.pose[1]))


def to_tabletop(ov: ObjectView, named: Optional[Dict[str, str]] = None, side: Sequence[SceneView] = (),
                timings: Optional[Dict[str, float]] = None):
    """The scene the rehearsal and RealG2's mirror build from (`sim/tabletop.py`): cylinders, boxes and
    upright superquadrics (dims its full size, `roundness` its exponents; the twin collides with its
    convex mesh); a `points` object goes in as its extruded box (too big, never too small). The bin:
    the tub fitted to its points (bin_meas).
    Each item's mass / friction come with a spread and their source (eyes/physics.py: catalogue by
    name, the VLM's guess, or the default); `named` = {oid: the person's words} for the item they named.

    The table is clipped to what was seen of it (eyes/obstacles.table_rect: not over a wall or past
    its edge); everything else seen within reach -- walls, things on the floor, items off the table or
    past it, the part of the table left out -- goes in as static boxes (`obstacles`), and the head view
    goes in `views` so the rehearsal keeps out of the space it didn't see (sim/keepout.py).

    side: looks of the same scene with the head turned (eyes/sweep.py, same torso and arms): what they
    see joins the obstacles and their cameras join `views` -- always both (a view without its obstacles
    would call space free that holds something).

    timings: a dict to fill with this step's stage times (items, obstacles, keepout views), or None."""
    from roplay.perception.eyes.obstacles import head_view, scene_obstacles, table_rect
    from roplay.perception.eyes.sweep import view_source
    from roplay.perception.eyes.physics import item_physics, pose_std
    from roplay.sim.tabletop import BinMeas, ItemMeas, TableMeas, TabletopMeas
    from roplay.storage.item_memory import ItemMemory, signature

    memory = ItemMemory.default()  # None: off, or nothing remembered yet (then every item as before)

    from roplay.perception.eyes.checks import look_checks
    from roplay.perception.eyes.obstacles import handed_rect, rect_contains, table_meas_args, twin_has_yaw
    from roplay.perception.eyes.tidy import on_work_plane

    t = timings if timings is not None else {}
    t0 = time.perf_counter()
    # a look from a camera pose the head calibration never saw: every item's position spread widens
    # (physics.OUTSIDE_CALIB_XY; scene.look_health, the same test checks.py warns on)
    outside_calib = bool((getattr(ov.scene, "health", None) or {}).get("calib_outside"))
    s = ov.scene.work_surface
    if s is None:  # (EYE-38: was a TypeError on rect["near_x"]) -- an honest answer, checks and all
        ov.checks = look_checks(ov)
        raise NoWorkSurface(ov.checks)
    rect = table_rect(ov.scene)
    hand = handed_rect(ov.scene, rect)  # what the twin gets: the yawed table, or square until TableMeas.yaw (B2)
    args = table_meas_args(hand)
    if not twin_has_yaw():
        args.pop("yaw", None)
    table = TableMeas(height=s.height, near_edge_seen=rect["near_edge_seen"], **args)
    pitch, roll, tilt_fit = table_tilt(s)  # the top tilted as the eyes measured it (12-15), else level and why
    table = table.model_copy(update=dict(pitch=pitch, roll=roll, tilt_fit=tilt_fit,
                                         **({"height": s.height_at(table.centre())} if pitch or roll else {})))
    b = ov.bin
    if b is not None:
        bin_ = bin_meas(b, ov.scene.T_color[:3, 3])
    else:  # none seen: a 1 cm placeholder out of the way (the format needs a bin), marked absent (EYE-39) -- never a
        # drop target: the drop check says "unchecked", the brain / rehearsal must say "I can't see the bin" (B2/B4)
        bin_ = BinMeas(x=0.0, y=-1.5, size=(0.01, 0.01, 0.01),
                       fit={"absent": True, "how": "no bin seen: a placeholder out of the way, not a drop target"})
    items, handed = [], []  # handed: cloud indices of what goes in as an item or the bin (not obstacles)
    in_bin: List[str] = []
    dropped: List[Dict[str, Any]] = []  # (EYE-37) every object not handed over as an item, and why
    for o in ov.objects:
        if o is b:
            continue
        if not on_work_plane(ov, o):  # things on the floor (the format puts items on the table: they'd float);
            # the plane under the item, not the table's centre height (EYE-36)
            dropped.append(dict(oid=o.oid, why="not on the work plane", at=[round(float(v), 3) for v in o.pose[:2]],
                                base_off_m=round(float(o.surface_z - s.height_at(o.pose[:2])), 3)))
            continue
        if b is not None and in_bin_rim(bin_, o.pose[0], o.pose[1]):
            # inside the bin's rim: in the bin, not on the table (a bin standing on the table has its floor at the
            # table's height, so what lies in it passed the test above: twin 12-06, the can just dropped was seen as
            # a "thing" on the table, standing in the bin, and the next rehearsal put it there twice). Not an item
            # to pick; what of it rises over the rim (BIN_RIM_SLACK) stays an obstacle
            in_bin.append(o.oid)
            if o.idx is not None and o.surface_z + float(o.extents[2]) <= bin_.z + bin_.size[2] + BIN_RIM_SLACK:
                handed.append(o.idx)
            continue
        if not rect_contains(hand, float(o.pose[0]), float(o.pose[1])):
            # past the table we hand over (the next table, same height): it would float there. Said, not silent
            # (EYE-37): checks.py S1 counts it when it stands on the plane inside the plane's outline
            dropped.append(dict(oid=o.oid, why="outside the twin table", at=[round(float(v), 3) for v in o.pose[:2]],
                                **({"yaw_dropped_deg": hand["yaw_dropped"]} if "yaw_dropped" in hand else {})))
            continue
        rgba = [c / 255 for c in o.colour] + [1.0]
        cyl = o.shape == "cylinder"
        sq = o.shape == "superquadric" and o.roundness is not None
        shape, dims = ("cylinder", [o.extents[0] / 2, o.extents[2]]) if cyl else ("box", list(o.extents))
        about = o.about or {}
        # a superquadric's physics as its bounding box's (the default tier's mass: the heavy side); an item the
        # robot has handled before: what it measured (item memory, matched by these names and the look)
        names = [o.label, (named or {}).get(o.oid, ""), about.get("name", "")]
        ph = item_physics(names, about, shape, dims, memory=memory, sig=signature(shape, dims, rgba))
        items.append(ItemMeas(name=o.oid, kind=o.label or "thing", shape="superquadric" if sq else shape, dims=dims,
                              roundness=list(o.roundness) if sq else None, x=o.pose[0], y=o.pose[1],
                              yaw=0.0 if cyl else o.pose[3], rgba=rgba, mass=ph.mass, friction=ph.friction,
                              mass_std=ph.mass_std, friction_std=ph.friction_std,
                              pose_std=pose_std(o.shape, o.fit_rms, bool(o.occluded_by), o.flat, outside_calib),
                              physics_source=ph.source, physics_note=ph.note,
                              aka=[n for n in dict.fromkeys(names) if n and n != "thing"] or None,
                              memory_id=ph.memory_id))
        if o.idx is not None:
            handed.append(o.idx)
    meas = TabletopMeas(table=table, bin=bin_, items=items)
    if b is not None and b.idx is not None:
        handed.append(b.idx)
    t["items"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    boxes, note = scene_obstacles(ov.scene, meas, explained=np.concatenate(handed) if handed else None, more=side)
    note["table_clipped"] = rect["clipped"]
    note["table_rect"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rect.items()
                          if k in ("near_x", "far_x", "y0", "y1", "yaw", "coverage", "rule", "extended_m")}
    if "yaw_dropped" in hand:
        note["table_handed"] = {k: round(float(hand[k]), 4) for k in ("near_x", "far_x", "y0", "y1")}
        note["table_handed"]["why"] = f"the table is turned {hand['yaw_dropped']:+.1f} deg; the twin takes no yaw yet (B2): square"
    if in_bin:
        note["in_bin"] = in_bin  # seen inside the bin's rim: not items on the table
    if dropped:
        note["dropped"] = dropped
    if b is None:
        note["absent"] = ["bin"]
    meas.obstacles, meas.obstacle_note = boxes, note
    ov.checks = look_checks(ov, meas)  # (S1 with the hand-over's drops, S2, S3) into the scene file too
    note["checks"] = ov.checks
    t["obstacles"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    meas.views = [head_view(ov.scene)] + [head_view(v, view_source(v.frames)) for v in side]
    t["keepout_views"] = time.perf_counter() - t0
    return meas
