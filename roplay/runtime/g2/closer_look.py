"""A closer look at the chosen item before a pick, when the eyes' position spread is more than the grip can take.

Why (docs/research/grasp_search_1208.md, open item 1): the finger fit keeps each open finger `sigma_k` (2) x the
item's position spread (1 sigma, the eyes' `pose_std`) clear of it. At the 12-08 cans' 15-18 mm that is 31-36 mm
a side: the fingers open past what the can leaves room for and the grasp is backed out of the hand to the fingertips,
and the can slips. At ~8-9 mm both cans pass. A second look at that one item, with more depth frames (the per-pixel
median: HeadFrames.depth_median) and, where allowed, the head pitched / turned at it, measures it again; the item's
new position, size and spread replace the first look's when it reads the same shape and is surer (everything else
stays the first look's: table, bin, obstacles, views).

The wrist cameras would be closer, but ours send no depth (configs/robots/agibot_g2_omnipicker.yaml) and the eyes'
fit is depth-only, so the head camera is the one the code can re-fit from.

When (`need`): the item's spread is over what the grip can take -- `spread_tolerance`, from the finger fit itself
(no new threshold): the largest spread at which a level side grip across the item's middle (the most forgiving
side grip) still fits at the full `sigma_k` x spread clearance with the item backed out of the hand no more than
`FIT_BACK_PREFER` beyond where it sits with no spread at all (the planner's own "deep enough" rule). And only when a
look can get there: the eyes never give less than their floor (perception/eyes/physics.pose_std of a clean fit of
that shape, 8 mm), so a tolerance under the floor asks for no look (the planner does what it did before).

How long: bounded (`budget_s`: SLOW_LOOK_X x the look time measured this session -- the first look's own when
nothing else is measured -- plus the head's travel there and back at its speed cap); the look is cut at the bound
and the first look stands. Timed and logged; the session says a short line if it runs past the first look's time.

The look itself is the eyes' own (`eyes.look(phrase, aim=..., frames=...)`): eyes_scene.py on the robot (the
capture: capture_view.py --aim / --frames), TwinEyes in the twin. Nothing new fits the item.
Head aim on the real robot: only with $ROPLAY_CLOSER_AIM=1 (the head moving by itself in a session is new: a
robot-day check first); without it the closer look is the same head pose with more depth frames (moves nothing).
$ROPLAY_CLOSER_LOOK=0 turns the whole step off.
"""

from __future__ import annotations

import logging
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

log = logging.getLogger("roplay.voice")

ENABLED = os.environ.get("ROPLAY_CLOSER_LOOK", "1") != "0"
AIM_REAL = os.environ.get("ROPLAY_CLOSER_AIM", "0") == "1"  # the real head may turn / pitch at the item
# Depth frames in the closer look (per-pixel median, HeadFrames.depth_median). Provenance: twin study 12-08 on the
# 12-08 79 cm can (scene noise 2 / 5 / 8 mm at 1 m): the eyes' fit term (2 x fit_rms) fell 1.6 -> 1.2 / 3.4 -> 1.7 /
# 5.6 -> 2.5 mm going 1 -> 9 frames (the spread 9.6 -> 9.2 / 11.4 -> 9.7 / 13.6 -> 10.5 mm), most of it by 5; the
# head aimed at it added ~0.3 mm. 9 frames at the camera's 30 Hz = 0.3 s. Replace: robot-day closer looks (the log
# has both spreads).
FRAMES = 9
HEAD = ("idx11_head_joint1", "idx13_head_joint3")  # (turn: + left, pitch: + down): the joints the aim moves
# the head's MEAN speed over a move, for the time budget: its peak is held at the 0.3 rad/s rule (capture_view sends
# g2math.head_command_vel), and the vendor's profile averages ~half the peak (measured 12-10: mean/peak 0.47-0.54)
HEAD_VEL_RAD_S = 0.14
HEAD_SETTLE_S = 0.5  # capture_view.HEAD_SETTLE_S: still after a move before the shot
TOL_RES_M = 1e-4  # the tolerance is found to the eyes' own resolution (pose_std is rounded to 0.1 mm)
CLOSER_LINE = "Taking a closer look."


# --- when -------------------------------------------------------------------------------------------------------
def _extents(it) -> Tuple[Tuple[float, float, float], Optional[float], Optional[list]]:
    """(full extents with the narrower footprint across the fingers, yaw for item_points, roundness)."""
    if it.shape == "cylinder":
        r, h = float(it.dims[0]), float(it.dims[1])
        return (2 * r, 2 * r, h), None, None
    x, y, z = (float(v) for v in it.dims[:3])
    return (max(x, y), min(x, y), z), 0.0, (list(it.roundness) if it.roundness else None)


def _level_rotation() -> np.ndarray:
    """TCP frame (x, y = closing, z = approach) of a level side grip coming along +x."""
    z = np.array([1.0, 0.0, 0.0])
    y = np.array([0.0, 1.0, 0.0])
    return np.c_[np.cross(y, z), y, z]


def spread_tolerance(model, profile, it, arm: str = "right") -> Optional[float]:
    """The largest position spread (1 sigma, m) the grip can take for this item (module doc), or None: no level
    side grip across its middle fits even with no spread (a closer look won't help: too wide, a part pinch)."""
    from roplay.motion.fingers import finger_profile, fit_grip, item_points, side_clearance
    from roplay.motion.stance import FIT_BACK_PREFER

    fp = finger_profile(model, profile, arm)
    ext, yaw, rnd = _extents(it)
    pts = item_points((0.0, 0.0, 0.0), ext, yaw, roundness=rnd) @ _level_rotation()
    bands: Dict = {}
    f0, _ = fit_grip(fp, pts, side_clearance(profile, None), bands=bands)
    if f0 is None:
        return None

    def ok(s: float) -> bool:
        f, _ = fit_grip(fp, pts, side_clearance(profile, s), bands=bands)
        return f is not None and f.back_m <= f0.back_m + FIT_BACK_PREFER + 1e-9

    lo, hi = 0.0, 0.05  # 0.05: the eyes' cap on a spread (physics.pose_std)
    if ok(hi):
        return hi
    while hi - lo > TOL_RES_M:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


def eyes_floor(shape: str) -> float:
    """The smallest spread the eyes ever give for this shape (a clean fit, nothing hidden)."""
    from roplay.perception.eyes.physics import pose_std

    return float(pose_std("cylinder" if shape == "cylinder" else ("superquadric" if shape == "superquadric" else "box"))[0])


def need(meas, item: str, model, profile, arm: str = "right") -> Dict[str, Any]:
    """{need, spread, tol, floor, why}: does the chosen item want a closer look before the pick?"""
    try:
        it = meas.item(item)
    except StopIteration:
        return {"need": False, "why": f"{item} not in the look"}
    spread = float(it.pose_std[0]) if it.pose_std else None
    out: Dict[str, Any] = {"need": False, "item": item, "spread": spread}
    if not spread:
        return {**out, "why": "the eyes gave no spread"}
    tol = spread_tolerance(model, profile, it, arm)
    floor = eyes_floor(it.shape)
    out.update(tol=None if tol is None else round(tol, 4), floor=floor)
    if tol is None:
        return {**out, "why": "no level side grip fits it at all: a closer look can't help"}
    if spread <= tol:
        return {**out, "why": f"spread {spread * 1e3:.1f} mm is within the grip's {tol * 1e3:.1f} mm"}
    if tol < floor:
        return {**out, "why": f"the grip takes {tol * 1e3:.1f} mm, under the eyes' best ({floor * 1e3:.1f} mm): "
                              f"a closer look can't get there"}
    return {**out, "need": True, "why": f"spread {spread * 1e3:.1f} mm is over the grip's {tol * 1e3:.1f} mm"}


# --- where to look ---------------------------------------------------------------------------------------------
def item_centre(meas, it) -> np.ndarray:
    h = float(it.dims[1] if it.shape == "cylinder" else it.dims[2])
    return np.array([float(it.x), float(it.y), float(meas.table.height) + h / 2])


def head_aim(joints: Dict[str, float], target, profile_name: Optional[str] = None) -> Dict[str, Any]:
    """Head turn + pitch (HEAD) that put `target` (robot floor frame, m) at the head colour camera's centre, from
    the look's joints (the rest held), within the profile's safe ranges. {yaw, pitch, off_deg (left after the
    clamp), move_rad (largest head joint change)}."""
    from roplay.perception.eyes.scene import PROFILE, _Robot

    R = _Robot.get(profile_name or PROFILE)
    tgt = np.asarray(target, float)
    lims = [R.P.safe_range(j) for j in HEAD]
    q0 = np.array([float(joints.get(j, 0.0)) for j in HEAD])

    def err(q):
        j = dict(joints)
        j.update({n: float(v) for n, v in zip(HEAD, q)})
        T = R.to_floor(R.geo.pose("head_color", j))
        dc = T[:3, :3].T @ (tgt - T[:3, 3])
        return np.array([dc[0] / dc[2], dc[1] / dc[2]]) if dc[2] > 1e-6 else np.array([9.0, 9.0])

    q = q0.copy()
    for _ in range(8):  # Gauss-Newton on the image offset, finite-difference Jacobian
        e = err(q)
        if np.abs(e).max() < 1e-4:
            break
        J = np.zeros((2, 2))
        for i in range(2):
            dq = np.zeros(2)
            dq[i] = 1e-4
            J[:, i] = (err(q + dq) - e) / 1e-4
        step = np.linalg.lstsq(J, -e, rcond=None)[0]
        q = np.array([min(max(v, lo), hi) for v, (lo, hi) in zip(q + step, lims)])
    e = err(q)
    return {"yaw": round(float(q[0]), 4), "pitch": round(float(q[1]), 4),
            "off_deg": round(math.degrees(math.atan(float(np.hypot(*e)))), 1),
            "move_rad": round(float(np.abs(q - q0).max()), 4)}


# --- folding it in ---------------------------------------------------------------------------------------------
def merge(first, closer, item: str, chosen: Optional[str] = None) -> Tuple[Any, Dict[str, Any]]:
    """The first look with `item`'s geometry from the closer look (`chosen` there, else its item nearest the first
    centre) when that one is within the first look's own reach of it (sigma_k x the larger spread, plus the
    item's radius) and its spread is smaller. Returns (meas, {matched, moved_mm, spread_before, spread_after}); the
    first look unchanged when nothing matches."""
    from roplay.motion.fingers import calibration

    it0 = first.item(item)
    s0 = float(it0.pose_std[0]) if it0.pose_std else 0.0
    k = float(calibration()["sigma_k"])
    radius = float(it0.dims[0]) if it0.shape == "cylinder" else 0.5 * float(min(it0.dims[:2]))

    def dist(c):
        return math.hypot(c.x - it0.x, c.y - it0.y)

    cands = [c for c in closer.items if c.name == chosen] or sorted(closer.items, key=dist)[:1]
    rep: Dict[str, Any] = {"matched": None, "spread_before": s0}
    if not cands:
        return first, {**rep, "why": "the closer look found nothing"}
    c = cands[0]
    sc = float(c.pose_std[0]) if c.pose_std else s0
    reach = k * max(s0, sc) + radius
    rep.update(matched=c.name, moved_mm=round(dist(c) * 1e3, 1), spread_after=sc)
    if dist(c) > reach:
        return first, {**rep, "matched": None, "why": f"its nearest item is {dist(c) * 1e3:.0f} mm off (> {reach * 1e3:.0f})"}
    if c.shape != it0.shape:  # two looks that disagree on what it is: the first (the one it was chosen on) stands
        return first, {**rep, "why": f"the closer look reads a {c.shape}, the first a {it0.shape}: the first stands"}
    if sc >= s0:
        return first, {**rep, "why": "the closer look is no surer"}
    out = first.model_copy(deep=True)
    for i, x in enumerate(out.items):
        if x.name == item:
            out.items[i] = x.model_copy(update=dict(shape=c.shape, dims=list(c.dims), roundness=c.roundness, x=c.x,
                                                    y=c.y, yaw=c.yaw, pose_std=list(c.pose_std) if c.pose_std else None))
    return out, {**rep, "why": "merged"}


def budget_s(look_s: float, aim: Optional[Dict[str, Any]]) -> float:
    """How long the closer look may take: SLOW_LOOK_X x a look's measured time, plus the head there and back."""
    from roplay.voice.table_live import SLOW_LOOK_X

    head = 2 * (aim["move_rad"] / HEAD_VEL_RAD_S + HEAD_SETTLE_S) if aim and aim.get("move_rad") else 0.0
    return SLOW_LOOK_X * float(look_s) + head


def take(eyes, scene_path: str, item: str, phrase: str, model, profile, arm: str = "right", look_s: float = 10.0,
         aim_ok: bool = True, say=None, out_name: str = "scene_closer.yaml") -> Dict[str, Any]:
    """The closer look for `item` of the look at `scene_path` (module doc). Returns {took, need, why, secs,
    budget_s, aim, merge, scene}: `scene` is the scene to plan on (the merged one beside the first look --
    same folder: its capture time stays the first look's, the older one -- or `scene_path` unchanged)."""
    import yaml

    from roplay.sim.tabletop import load

    t0 = time.monotonic()
    first = load(scene_path)
    rep: Dict[str, Any] = {"took": False, "scene": scene_path}
    nd = need(first, item, model, profile, arm)
    rep["need"] = nd
    if not ENABLED or not nd.get("need"):
        rep["why"] = nd.get("why") if ENABLED else "off ($ROPLAY_CLOSER_LOOK=0)"
        return rep
    aim = None
    if aim_ok and first.views and first.views[0].joints:
        aim = head_aim(dict(first.views[0].joints), item_centre(first, first.item(item)))
    rep.update(aim=aim, budget_s=round(budget_s(look_s, aim), 1))
    timer = None
    if say is not None:  # a pause the person didn't ask for: a short line once it runs past a look's usual time
        import threading

        timer = threading.Timer(float(look_s), say, (CLOSER_LINE,))
        timer.daemon = True
        timer.start()
    try:
        # no side sweep of its own (12-11: with the head aim off it swept again, ~16 s, seconds after the first look's,
        # and could run past the budget and take the warm worker down): the merge keeps the first look's obstacles
        # and views -- its side shots included -- so the unseen space the rehearsal keeps out of is the first look's
        res = eyes.look(phrase, aim=(aim["yaw"], aim["pitch"]) if aim else None, frames=FRAMES,
                        timeout_s=rep["budget_s"], sweep=False)
    except Exception as e:  # noqa: BLE001 -- the closer look failing leaves the first look
        log.exception("[voice] eyes    closer look failed")
        res = None
        rep["why"] = f"{type(e).__name__}: {e}"
    finally:
        if timer is not None:
            timer.cancel()
    rep["secs"] = round(time.monotonic() - t0, 2)
    rep["took"] = True
    if res is None or not getattr(res, "scene", None) or getattr(res, "kind", "") == "error":
        rep["why"] = rep.get("why") or f"the closer look failed: {getattr(res, 'why', '')}"
        log.warning("[voice] eyes    closer look at %s: %s (%.1f s): picking on the first look", item, rep["why"],
                    rep["secs"])
        return rep
    merged, m = merge(first, load(res.scene), item, getattr(res, "chosen", None))
    rep["merge"] = m
    rep["closer_scene"] = res.scene
    if m.get("why") == "merged":
        p = Path(scene_path).parent / out_name
        p.write_text(f"# {Path(scene_path).name} with {item} from the closer look {res.scene}\n"
                     + yaml.safe_dump(merged.model_dump(), sort_keys=False))
        rep["scene"] = str(p)
    rep["why"] = m.get("why")
    log.info("[voice] eyes    closer look at %s in %.1f s (budget %.0f s, aim %s): spread %.1f -> %s mm, %s",
             item, rep["secs"], rep["budget_s"], aim, (m.get("spread_before") or 0) * 1e3,
             f"{m['spread_after'] * 1e3:.1f}" if m.get("spread_after") is not None else "?", m.get("why"))
    return rep
