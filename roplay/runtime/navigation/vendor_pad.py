"""The vendor's collision padding, in one place (nav-goto3, 12-18): what our code assumes about it, and the knobs the
sim bench turns to model it lower ("theirs seems really high and we need that accuracy; run our own tests for that in
sim", user 12-18).

**Where the padding comes from** (read-only copy of the Thor's nav params, docs/research/nav_doorway.md §2): one number
does most of it, `g02/robot_node.yaml` `sphere_decomposition.link_to_inflation_radius.base_link: 0.16` (plus the
global `sphere_decomposition.inflation_radius: 0.02`). Every vendor collision check reads that sphere model:

- the smart velocity mode (request_chassis_control(2), `remote_controller_smart.yaml` enable_collision_check / enable_3d):
  its envelope beyond our footprint a side, `smart_side` = 0.15 m today (chassis half width 0.318 + 0.16 - our 0.33),
  and the hold ahead (0.35-0.40 m measured; `vendor_hold`);
- normal_navi's goals and paths: the goal is refused inside `goal_clear` = circumscribed 0.46 + 0.16 = 0.62 m of
  furniture (robot 12-15 refused 0.57; arrive.VENDOR_GOAL_CLEAR), and in a passage the body needs `door_side` =
  0.318 + 0.16 + 0.02 = 0.50 m a side of its centre line (no 0.75-0.90 m door passes);
- the costmaps' `inflation_layer.inflation_radius` (0.85, cost_scaling 10) only shapes costs (MPPI slow-down, navfn's
  preference for the middle): no hard limit, not modelled here.

**What the code reads.** `ROPLAY_VENDOR_BASE_INFLATION` (default 0.16 = the vendor's config today): set it to the value
the robot's robot_node.yaml really has after a change, and arrive (the stand-off margin), smooth (the smart envelope,
the hold) and goto2 (the route's preference) follow. The default gives today's numbers bit for bit.

`ROPLAY_NAV_PLAIN=1`: our velocity loops (drive_path, go_around, back_off, follow) run in the vendor's plain mode (0:
no vendor check) instead of the smart one (2); our watch is the only stop and looks at the whole body height
(BODY_BAND, not the base band), the squeeze is off (nothing to squeeze past), and our hold gap is our own. Off by
default. normal_navi is not affected (it has no mode: its check is the planner's).
"""

from __future__ import annotations

import os
from typing import Dict, Optional

INFL_ENV = "ROPLAY_VENDOR_BASE_INFLATION"
PLAIN_ENV = "ROPLAY_NAV_PLAIN"
TODAY = 0.16  # m: robot_node.yaml link_to_inflation_radius.base_link on robot 1 (12-17 copy)
SPHERE_INFL = 0.02  # m: robot_node.yaml sphere_decomposition.inflation_radius (every link)
CHASSIS_HALF = 0.318  # m: the chassis' half width in the sphere model (nav_doorway §6, R2)
CIRCUMSCRIBED = 0.460  # m: the chassis octagon's circumscribed radius (agibot_self_answers_1208 §C2)
SMART_SIDE_TODAY = 0.15  # m (smooth.VENDOR_SIDE, fake_vendor.SMART_SIDE_GUESS)
HOLD_TODAY = 0.40  # m ahead (our strip distance) where the smart mode holds today (smooth.VENDOR_HOLD)
FAKE_HOLD_TODAY = 0.35  # m (fake_vendor.SMART_HOLD_D: its footprint-contact distance)
NAVI_STOP_TODAY = 0.25  # m (fake_vendor.VENDOR_STOP: normal_navi's own stop ahead, GUESS)


def base_inflation(env=None) -> float:
    v = (os.environ if env is None else env).get(INFL_ENV, "").strip()
    try:
        return max(0.0, float(v)) if v else TODAY
    except ValueError:
        return TODAY


def plain_on(env=None) -> bool:
    return (os.environ if env is None else env).get(PLAIN_ENV, "") == "1"


def less(infl: float) -> float:
    """How much smaller the inflation is than today's (m, >= 0 for a reduction)."""
    return TODAY - infl


def goal_clear(infl: float) -> float:
    """normal_navi refuses a goal nearer furniture than this (m, centre to the nearest thing)."""
    return CIRCUMSCRIBED + infl


def smart_side(infl: float) -> float:
    """The smart mode's envelope beyond our footprint a side (m)."""
    return max(0.0, SMART_SIDE_TODAY - less(infl))


def vendor_hold(infl: float) -> float:
    """Where the smart mode holds a forward command (m ahead, our strip distance). GUESS beyond today's measurement:
    the hold shrinks with the base sphere's inflation (the front sphere's reach is the inflation's)."""
    return max(0.0, HOLD_TODAY - less(infl))


def door_side(infl: float) -> float:
    """The half width (m, centre line to a jamb) the vendor's planner needs in a passage it drives straight through."""
    return CHASSIS_HALF + infl + SPHERE_INFL


def apply(infl: float) -> Dict[str, float]:
    """Set our modules' vendor numbers for an inflation `infl` (the bench's worker process; the robot reads the env at
    import). Returns what was there before (`restore`)."""
    from roplay.runtime.navigation import arrive, goto2, smooth

    before = {"arrive.VENDOR_BASE_INFLATION": arrive.VENDOR_BASE_INFLATION, "arrive.VENDOR_GOAL_CLEAR": arrive.VENDOR_GOAL_CLEAR,
              "arrive.STANDOFF_CLEAR": arrive.STANDOFF_CLEAR, "smooth.VENDOR_SIDE": smooth.VENDOR_SIDE,
              "smooth.VENDOR_HOLD": smooth.VENDOR_HOLD, "smooth.HOLD_GAP": smooth.HOLD_GAP, "goto2.PREFER": goto2.PREFER,
              "goto2.ENV_HOLD": goto2.ENV_HOLD}
    arrive.VENDOR_BASE_INFLATION = infl
    arrive.VENDOR_GOAL_CLEAR = goal_clear(infl)
    arrive.STANDOFF_CLEAR = arrive.VENDOR_GOAL_CLEAR + arrive.STANDOFF_MARGIN
    smooth.VENDOR_SIDE = smart_side(infl)
    smooth.VENDOR_HOLD = vendor_hold(infl)
    smooth.HOLD_GAP = smooth.VENDOR_HOLD + HOLD_SPARE
    goto2.PREFER = goto2._prefer()
    goto2.ENV_HOLD = smooth.VENDOR_HOLD
    return before


def restore(before: Dict) -> None:
    from roplay.runtime.navigation import arrive, goto2, smooth

    mods = {"arrive": arrive, "smooth": smooth, "goto2": goto2}
    for k, v in before.items():
        m, name = k.split(".")
        setattr(mods[m], name, v)


HOLD_SPARE = 0.05  # m: smooth.HOLD_GAP = VENDOR_HOLD + this (we stop before the vendor has to hold us)


def describe(infl: Optional[float] = None, plain: Optional[bool] = None) -> Dict:
    infl = base_inflation() if infl is None else infl
    return {"base_inflation": infl, "plain": plain_on() if plain is None else plain, "goal_clear": goal_clear(infl),
            "smart_side": smart_side(infl), "vendor_hold": vendor_hold(infl), "door_side": door_side(infl)}


__all__ = ["CHASSIS_HALF", "CIRCUMSCRIBED", "INFL_ENV", "PLAIN_ENV", "TODAY", "apply", "base_inflation", "describe",
           "door_side", "goal_clear", "plain_on", "restore", "smart_side", "vendor_hold"]
