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

**2. go_to by our planner** (`ROPLAY_NAV_GOTO2=1`, off by default: it changes what the robot does). go_to's drive to
the place is the replanning core (replan.ReplanCore over costmap.LiveCostmap: the LiDARs, the floor watch's low
points, marks where something held it) in the vendor's smart velocity mode at our 0.3 m/s ceiling, under every rule of
`real_nav.go_around` (the gate, the dead-man, the watchdog, our watches, the turn guard), the speed capped by the law
above, smooth's taper and wz filter (no wiggle), and the core's recovery ladder instead of giving up: wait 2 s, mark
what held it and plan round (twice), back up 0.3 m, ask; only then blocked. What held it may be our LiDAR watch, a
low box in the floor watch, or the vendor's own smart-mode check (a stall).
- The drive ends at a **lead-in** (`lead_in`), not at the vendor's stand-off: in the smart mode the vendor holds a
  forward command ~0.35-0.40 m short of a face (smooth.HOLD_GAP 0.45 keeps us out of it), so the core cannot reach a
  stand-off 0.29 m from the face. The lead-in is the final pose backed along its heading until the face is HOLD_GAP +
  LEAD_SPARE ahead of the bumper; our final approach (plain mode, our watch) does the rest, as it already does from
  the vendor's stand-off.
- A drive held near the end (within APPROACH_REACH of the place, the straight leg clear) goes on with the final
  approach instead of ending blocked.
"""

from __future__ import annotations

import math
import os
from typing import Optional

from roplay.runtime.navigation.places import Pose

GOTO2_ENV = "ROPLAY_NAV_GOTO2"  # "1": go_to's drive by our planner in the velocity mode (default off)
CLEAR_ENV = "ROPLAY_NAV_CLEAR"  # "0": the old speed caps (Limits.v_for_room) and stop band (no latency term)
CLEAR_A = 0.5  # m/s^2: the braking assumed (the brief: the conservative case; velocity mode measured 0.48-0.57)
CLEAR_LAT = 0.15  # s: command -> wheels braking (smooth.LAT_CMD, fitted to both robot stops we have)
CLEAR_MARGIN = 0.05  # m kept on top (watch.STOP_MARGIN, path_follow.ROOM_MARGIN)
LEAD_SPARE = 0.04  # m: the lead-in leaves the face this far beyond smooth.HOLD_GAP (pose noise, the face's quantile)
APPROACH_REACH = 0.95  # m: a planned drive held this near the place goes on with the final approach (< APPROACH_MAX)


def goto2_on(env=None) -> bool:
    return (os.environ if env is None else env).get(GOTO2_ENV, "") == "1"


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


__all__ = ["APPROACH_REACH", "CLEAR_A", "CLEAR_LAT", "ENV_HOLD", "clear_on", "clear_speed", "envelope_cap",
           "envelope_gap", "goto2_on", "lead_in", "room_speed", "stop_distance"]


def _prefer():
    from roplay.runtime.navigation import smooth
    from roplay.runtime.navigation.watch import FOOTPRINT

    return (FOOTPRINT[2] + smooth.VENDOR_SIDE + PREFER_SPARE, PREFER_COST)


PREFER_SPARE = 0.03  # m beyond the smart mode's side envelope the planned route keeps where it can
PREFER_COST = 8.0  # extra cost per metre under that clearance (a 1 m door ~ 8 m of detour)
PREFER = _prefer()  # (0.51 m, 8.0): replan.RoutePlanner.prefer for go_to's planned drive
