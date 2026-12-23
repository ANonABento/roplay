"""go_to, second version (nav-goto2, 12-18): the speed limited by clearance, and go_to's drive by our own planner.

**Why** (docs/research/nav_simbench.md §4, failure modes 1 and 2). In 16 generated rooms go_to reached 31 %: 16 contacts
came after our watch cancelled the vendor's 0.7 m/s normal_navi and the base rolled 0.42-0.56 m at the 0.5 m/s^2 a
cancelled drive is assumed to brake at, and 22 of 38 drives ended `blocked` because go_to holds, resends three times and
never goes round. normal_navi has no speed input, so a speed limit by clearance can only be ours where we own the
twist: our velocity mode.

**1. The clearance speed law** (`clear_speed`, `stop_band`; on by default, `ROPLAY_NAV_CLEAR=0` = the old numbers).
The base must stop inside the gap it sees ahead, counting the command latency:

    gap - margin >= v * LAT + v^2 / (2 A)    ->    v <= -A LAT + sqrt((A LAT)^2 + 2 A (gap - margin))

with A = 0.5 m/s^2 and LAT = 0.15 s, the conservative case the brief asks for (the velocity mode's measured 0.48-0.57
m/s^2 and 0.15 s: smooth.A_MEAS / LAT_CMD; a cancelled normal_navi's braking is UNMEASURED). It replaces
`Limits.v_for_room` (VENDOR_BRAKE 1.0 m/s^2, no latency) wherever our loops cap the speed by what is ahead (path_follow,
the replanning loop), and the watch's stop band gets the latency term (watch.stopping_distance had DECEL 0.5 and no
latency: at 0.7 m/s the 0.105 m the base covers before it brakes was missing). Strictly slower / earlier: never faster.

**2. Round blockers, and the arc watch** (`ROPLAY_NAV_GOTO2=1`, off by default: it changes what the robot does).
- normal_navi still drives (the vendor's planner, its 0.7 m/s). With ROPLAY_NAV_ARC=1 too, our watch sweeps the
  footprint along the ARC the base is measured to drive (`arc_distance`: its curvature from the last ARC_WINDOW_S of
  map poses) instead of the straight strip (tried for the contacts after cancels; the bench showed no gain: §8).
- When it ends `blocked` (our LiDAR watch, a low box in the floor watch, the vendor's collision wait) go_to backs off
  ROUND_BACK_M if the blocker is just ahead (room to turn; the thing back in the head camera's view), then goes ROUND
  it by the replanning core (real_nav.go_around: replan.ReplanCore over costmap.LiveCostmap -- the LiDARs, the floor
  watch's low points, the blocker marked -- in the smart velocity mode at our 0.3 m/s ceiling, the clearance law above,
  smooth's taper and wz filter, the turn guard, the squeeze on for the doors, and the core's ladder: wait 2 s, mark and
  plan round twice, back up, ask; only then blocked). The route prefers PREFER clearance (the smart mode's envelope:
  0.51 m) and caps the speed by that envelope's gap ahead (`envelope_cap`: never ask the vendor for more than it lets
  through -- no stall, no dither).
- The way round ends at a **lead-in** (`lead_in`), not the stand-off: in the smart mode the vendor holds a forward
  command ~0.35-0.40 m short of a face, so the core can't reach a stand-off 0.29 m from it. The lead-in is the final
  pose backed along its heading until the face is HOLD_GAP + LEAD_SPARE ahead of the bumper; our final approach (plain
  mode, our watch) does the rest, as it does from the vendor's stand-off. Held within LEAD_REACH of the lead-in and
  facing the place, the approach goes on from there.
`ROPLAY_NAV_GOTO2=planned`: the whole drive by the core (no normal_navi): the bench's first try, kept for A/B (slower,
more held: see docs/research/nav_simbench.md §8).
"""

from __future__ import annotations

import math
import os
from typing import Optional

from roplay.runtime.navigation.places import Pose

GOTO2_ENV = "ROPLAY_NAV_GOTO2"  # "1": the arc watch + round blockers; "planned": the whole drive by our planner
CLEAR_ENV = "ROPLAY_NAV_CLEAR"  # "0": the old speed caps (Limits.v_for_room) and stop band (no latency term)
CLEAR_A = 0.5  # m/s^2: the braking assumed (the brief: the conservative case; velocity mode measured 0.48-0.57)
CLEAR_LAT = 0.15  # s: command -> wheels braking (smooth.LAT_CMD, fitted to both robot stops we have)
CLEAR_MARGIN = 0.05  # m kept on top (watch.STOP_MARGIN, path_follow.ROOM_MARGIN)
LEAD_SPARE = 0.10  # m: the lead-in leaves the face this far beyond smooth.HOLD_GAP (pose noise, the face fit, the place 3-8 cm off)
LEAD_REACH = 0.30  # m: a drive held this near its lead-in, facing the place (LEAD_YAW), goes on with the final approach
LEAD_YAW = math.radians(20)  # rad (12-18 bench: from further / at an angle the approach's heading trim swung a corner in)
ROUND_BACK_NEAR = 0.35  # m bumper -> the blocker under which go_to backs off before going round
ROUND_BACK_M = 0.30  # m backed off (real_nav.back_off: straight back, the rear watch)
ARC_WINDOW_S = 0.4  # s of map poses the curvature is measured over (4 polls)
ARC_MIN_DS = 0.05  # m: moved less than this in the window: no curvature (straight strip)


def goto2_mode(env=None) -> str:
    """"" (off), "1" (normal_navi with the arc watch, round blockers by our planner) or "planned" (the whole drive by
    our planner in the velocity mode)."""
    v = (os.environ if env is None else env).get(GOTO2_ENV, "").strip().lower()
    return v if v in ("1", "planned") else ""


def arc_on(env=None) -> bool:
    """ROPLAY_NAV_ARC=1: the arc watch under GOTO2=1 (off: the 12-18 bench showed no fewer contacts with it -- the
    cancel-roll contacts were low boxes the floor watch saw only 0.44-0.62 m ahead, on the arc or not)."""
    return (os.environ if env is None else env).get("ROPLAY_NAV_ARC", "") == "1"


def goto2_on(env=None) -> bool:
    return goto2_mode(env) != ""


def clear_on(env=None) -> bool:
    return (os.environ if env is None else env).get(CLEAR_ENV, "1") != "0"


def clear_speed(gap: float, a: float = CLEAR_A, lat: float = CLEAR_LAT, margin: float = CLEAR_MARGIN) -> float:
    """The fastest speed that still stops `margin` short of something `gap` m ahead, braking at `a` after `lat` s.
    inf for no gap (nothing seen)."""
    if gap is None or not math.isfinite(gap):
        return math.inf
    room = gap - margin
    if room <= 0.0:
        return 0.0
    return -a * lat + math.sqrt((a * lat) ** 2 + 2.0 * a * room)


def stop_distance(v: float, a: float = CLEAR_A, lat: float = CLEAR_LAT) -> float:
    """What the base covers from `v` until it stands: the latency's travel and the braking."""
    v = max(0.0, v)
    return v * lat + v * v / (2.0 * a)


def room_speed(lim, room: float) -> float:
    """The speed our loops allow with `room` m free ahead (margin already taken off, as Limits.v_for_room): the
    clearance law, or with ROPLAY_NAV_CLEAR=0 the old `lim.v_for_room` (VENDOR_BRAKE, no latency)."""
    if not clear_on():
        return lim.v_for_room(room)
    return clear_speed(room, margin=0.0)


def lead_in(goal: Pose, place, target: Pose) -> Pose:
    """Where go_to's planned drive ends for `goal` (module doc): for a seen table's spot (an anchor: the face
    places.STANDOFF ahead of the goal), the goal backed along its heading until the face is smooth.HOLD_GAP +
    LEAD_SPARE ahead of the bumper; else the target (the stand-off or the place itself) as it is."""
    from roplay.runtime.navigation import smooth
    from roplay.runtime.navigation.places import STANDOFF
    from roplay.runtime.navigation.watch import FOOTPRINT

    if place is None or not getattr(place, "anchor", None):
        return target
    back = FOOTPRINT[0] + smooth.HOLD_GAP + LEAD_SPARE - STANDOFF
    if back <= 0.0:
        return goal
    c, s = math.cos(goal[2]), math.sin(goal[2])
    return (goal[0] - back * c, goal[1] - back * s, goal[2])


# --- the smart mode's envelope (go_to's planned drive): never ask the vendor for more than it lets through ----------------
# The smart mode slows a forward command by the gap its own envelope has ahead -- our footprint VENDOR_SIDE (0.15 m) wider
# a side -- and holds it ~0.35-0.40 m short (smooth's module doc; fake_vendor.SMART_SLOW_K 0.8 / SMART_HOLD_D). smooth's
# taper uses our bare footprint's gap, narrower than the vendor's envelope: past a box beside the way the vendor held us
# while we asked for 0.2-0.3 m/s -- a stall every few seconds (simbench goto proc 4 / procthor 1, 12-18). So go_to's
# planned drive caps the speed by the envelope's gap with the vendor's own slope, and holds (the ladder: plan round) where
# the envelope would hold.
ENV_HOLD = 0.40  # m: the envelope's gap where the vendor holds (smooth.VENDOR_HOLD)
if abs(__import__("roplay.runtime.navigation.vendor_pad", fromlist=["x"]).base_inflation() - 0.16) > 1e-9:
    from roplay.runtime.navigation import vendor_pad as _vp  # nav-goto3: the vendor's padding as configured

    ENV_HOLD = _vp.vendor_hold(_vp.base_inflation())
ENV_K = 0.8  # 1/s: the vendor's slope (smooth.HOLD_K)
ENV_MIN_V = 0.04  # m/s (smooth.MIN_V)
ALONGSIDE_MIN = 3  # points beside the footprint inside the envelope = held (smooth.Squeeze.vendor_narrow's count)


def envelope_gap(pts, direction=(1.0, 0.0)) -> float:
    """The smart mode's envelope gap ahead (m, base frame points: the body band), robust (smooth._robust_min); inf: none."""
    from roplay.runtime.navigation import smooth

    if smooth.alongside(pts, smooth.VENDOR_SIDE) >= ALONGSIDE_MIN:
        return 0.0  # (something beside the base inside the envelope: the vendor holds every forward command)
    return smooth._robust_min(smooth._contact(pts, direction, smooth.VENDOR_SIDE))


def envelope_cap(gap: float) -> float:
    """The forward speed the smart mode lets through with `gap` (inf: no cap; 0 inside ENV_HOLD)."""
    if gap is None or not math.isfinite(gap):
        return math.inf
    if gap <= ENV_HOLD:
        return 0.0
    return max(ENV_MIN_V, ENV_K * (gap - ENV_HOLD))


__all__ = ["LEAD_REACH", "CLEAR_A", "CLEAR_LAT", "ENV_HOLD", "clear_on", "clear_speed", "envelope_cap",
           "envelope_gap", "goto2_on", "lead_in", "room_speed", "stop_distance"]


# --- the arc watch (go_to's normal_navi under ROPLAY_NAV_GOTO2=1) ---------------------------------------------------------
# The 12-18 bench's contacts (failure mode 1) came after our watch cancelled the vendor's 0.7 m/s drive for something
# 0.44-0.60 m ahead in its STRAIGHT strip while the vendor's route was curving past it (its planner keeps 0.62 m from what
# it knows): the cancel made the base roll straight on, into it. The watch now sweeps the footprint along the arc the base
# is measured to drive (its speed and yaw rate): furniture the route curves round isn't "ahead", a thing on the curve is.
ARC_MIN_K = 0.05  # 1/m: straighter than this is the straight strip
ARC_STEP = 0.04  # m between the footprint poses swept along the arc
ARC_REACH = 2.5  # m swept at most (beyond the 0.7 m/s band: 0.79 m)
ARC_MAX_K = 2.0  # 1/m: the curvature used at most (tighter turns: the base slows; the arc saturates)


def arc_distance(points, direction, side_margin: float, k: float, reach: float = ARC_REACH,
                 step: float = ARC_STEP) -> Optional[float]:
    """How far (along the arc) the footprint, `side_margin` wider a side, can drive at curvature `k` (1/m, + left) from
    the base frame before MIN_POINTS of `points` are inside it (the watch's robust count); None: nothing in reach.
    Points already beside / inside the widened footprint at the start don't count (as travel_to_contact)."""
    import numpy as np

    from roplay.runtime.navigation.watch import FOOTPRINT, MIN_POINTS, strip_distance

    k = max(-ARC_MAX_K, min(ARC_MAX_K, k))
    if abs(k) < ARC_MIN_K:
        return strip_distance(points, direction, side_margin=side_margin)
    p = np.asarray(points, float).reshape(-1, 2)
    if len(p) < MIN_POINTS:
        return None
    f, b, sd = FOOTPRINT
    hw = sd + side_margin
    start_in = (p[:, 0] < f) & (p[:, 0] > -b) & (np.abs(p[:, 1]) < hw)
    r = np.hypot(p[:, 0], p[:, 1])
    p = p[~start_in & (r < reach + f + hw)]
    if len(p) < MIN_POINTS:
        return None
    for s_ in np.arange(step, reach + 1e-9, step):
        th = k * s_
        x, y = math.sin(th) / k, (1.0 - math.cos(th)) / k
        c, sn = math.cos(th), math.sin(th)
        qx = c * (p[:, 0] - x) + sn * (p[:, 1] - y)
        qy = -sn * (p[:, 0] - x) + c * (p[:, 1] - y)
        if int(np.sum((qx < f) & (qx > -b) & (np.abs(qy) < hw))) >= MIN_POINTS:
            return float(s_ - step)
    return None


def arc_fn(curvature):
    """A watch.ObstacleWatch.distance_fn sweeping along `curvature()` (1/m) when driving forward."""
    def fn(points, direction, side_margin):
        from roplay.runtime.navigation.watch import strip_distance

        if direction[0] <= 0.8 * math.hypot(direction[0], direction[1]):
            return strip_distance(points, direction, side_margin=side_margin)
        return arc_distance(points, direction, side_margin, curvature())
    return fn


PLACE_NEAR = 0.80  # m from the place's spot: a drive held this near, by the place itself, goes on with the approach
PLACE_FACING = math.radians(30)  # rad: and facing it within this (the approach's heading trim is short)
PLACE_BOX_TOL = 0.15  # m round the place's box (its anchor) a blocker counts as the place itself


def held_by_the_place(pose, goal, place, blocker) -> bool:
    """A drive held near a seen table's spot by that table itself (the blocker in its box + PLACE_BOX_TOL, or no
    blocker point -- the vendor's own wait -- that near), facing it: the final approach can go on from here."""
    if place is None or not getattr(place, "anchor", None) or pose is None:
        return False
    if math.dist(pose[:2], goal[:2]) > PLACE_NEAR:
        return False
    from roplay.runtime.navigation.places import wrap

    if abs(wrap(goal[2] - pose[2])) > PLACE_FACING:
        return False
    if blocker is None:
        return True
    t = place.table()
    c, s_ = math.cos(t.yaw), math.sin(t.yaw)
    dx, dy = blocker[0] - t.x, blocker[1] - t.y
    u, v = c * dx + s_ * dy, -s_ * dx + c * dy
    return abs(u) <= t.depth / 2 + PLACE_BOX_TOL and abs(v) <= t.length / 2 + PLACE_BOX_TOL


SPOT_SHIFTS = (0.0, 0.35, -0.35, 0.70, -0.70)  # m along a seen table's face a go_to's spot may move when blocked near it
SPOT_END_KEEP = 0.25  # m: a shifted spot keeps this far inside the face's ends
SPOT_SHIFT_COST = 0.3  # m of blocker distance one metre of shift is worth (the place's own spot first, all else equal)
VENDOR_WAIT_AHEAD = 0.25  # m past the bumper where the vendor's own collision wait saw something (fake_vendor.VENDOR_STOP)


def spot_away_from(goal, place, target, blocker):
    """(goal, lead-in) for going round a block near a seen table: the place's spot, or one shifted along its face
    (SPOT_SHIFTS, inside its ends) whose lead-in is farthest from `blocker` (map xy; None: the place's own) -- a low box
    or a chair in front of the spot otherwise held the way round at the same thing every time (12-18 bench). Without
    an anchor: (goal, lead_in) as they are."""
    if place is None or not getattr(place, "anchor", None) or blocker is None:
        return goal, lead_in(goal, place, target)
    from roplay.runtime.navigation.places import EDGE, FAR_SIDE

    t = place.table()
    spot = place.anchor.get("spot", EDGE)
    length = t.length if spot in (EDGE, FAR_SIDE) else t.depth
    lim = max(0.0, length / 2 - SPOT_END_KEEP)
    tx, ty = -math.sin(goal[2]), math.cos(goal[2])  # along the face (the goal faces it)
    best = None
    for a in SPOT_SHIFTS:
        if abs(a) > lim + 1e-9:
            continue
        g = (goal[0] + a * tx, goal[1] + a * ty, goal[2])
        li = lead_in(g, place, target)
        score = math.dist(li[:2], blocker) - SPOT_SHIFT_COST * abs(a)
        if best is None or score > best[0]:
            best = (score, g, li)
    return best[1], best[2]


def _prefer():
    from roplay.runtime.navigation import smooth
    from roplay.runtime.navigation.watch import FOOTPRINT

    return (FOOTPRINT[2] + smooth.VENDOR_SIDE + PREFER_SPARE, PREFER_COST)


PREFER_SPARE = 0.03  # m beyond the smart mode's side envelope the planned route keeps where it can
PREFER_COST = 8.0  # extra cost per metre under that clearance (a 1 m door ~ 8 m of detour)
PREFER = _prefer()  # (0.51 m, 8.0): replan.RoutePlanner.prefer for go_to's planned drive
