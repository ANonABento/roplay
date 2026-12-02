"""go_to a station: leave where the robot is, drive, arrive and dock -- one sequence for any robot
that offers the calls below (the twin today; RealG2 once it drives).

The arms follow the route, not a fixed rule:
- **Keep them as they are** when the robot is at the ready pose, the trip is short (SHORT_TRIP)
  and the whole route -- turns included -- is clear for the radius the arms sweep.
- **Otherwise bring them to the carry pose** (`posture.carry_pose`: hands low in front of the
  hips, wrists neutral). Before that, back away from the table only as far as the fold needs
  (measured on the planning copy, not a fixed distance), and where the robot can move arms and
  base together, fold *while* backing away (checked for clearance all along the way); if that
  isn't clear, back away first, then fold.
- **Arriving at a table**: stop short by as much as the unfold needs, unfold on the last roll in
  (together if clear, else stop then unfold), then dock by LiDAR. Stations without a table
  (the bin) are left in the carry pose: the skill that uses them moves the arm itself.
- An arm that holds something (`keep`) is left where it is (the caller put it in its carry spot).

Every arm move is checked against the furniture on the planning copy before it runs. When there
is no safe way (no room to fold, no room to unfold) the robot doesn't move the arm: it raises
PathBlocked with the reason, and go_to reports "stopped" with it.

The robot must offer: base_pose(), move_base_to(x, y, yaw), move_joints(), commanded_positions(),
creep(dist, arms=None) (straight along its heading, arms blended with the base's progress when
`moves_arms_while_driving`), dock_at(station), planning_state(base_pose) -> (model, qpos), venue,
profile, _upright_torso(), _record(); move_base_to(..., radius=) when the arms stay out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np

from roplay.robot.interface import PathBlocked
from roplay.runtime.navigation.posture import arm_reach, carry_pose, joint_path_gap

SHORT_TRIP = 1.0  # m: arms held out at the ready pose only on routes this short (and clear)
ARM_GAP = 0.03  # m kept between an arm and the furniture while it folds / unfolds
BACK_STEP = 0.02  # m: back-off search step
MAX_BACK = 0.60  # m: furthest the robot backs away from a table to fold its arms
ROLL_IN = 0.15  # m: the last roll before docking, unfolding on the way when that's clear
LEAVE_MORE = 0.10  # m the base keeps backing while the arms fold (from where the fold is clear)
AT_POSE = 0.05  # rad: arm joints this close count as "in that pose"
APPROACH = 0.30  # m: the last stretch to a spot without a table is driven straight, facing the way it'll stand


@dataclass
class TripReport:
    station: str
    posture: str = ""  # "kept" (arms out the whole way) | "carry"
    back_m: float = 0.0  # backed away from where it stood before folding
    fold_while_moving: bool = False
    unfold_while_moving: bool = False
    notes: List[str] = field(default_factory=list)


def _ahead(pose, dist: float) -> Tuple[float, float, float]:
    x, y, yaw = pose
    return (x + dist * math.cos(yaw), y + dist * math.sin(yaw), yaw)


def _arm_joints(r, keep: Optional[str]) -> List[str]:
    kept = set(r.profile.arms[keep].joints) if keep else set()
    return [j for a in r.profile.arms.values() for j in a.joints if j not in kept]


def _now(r, names) -> Dict[str, float]:
    return dict(zip(names, r.commanded_positions(names), strict=True))


def _at(q_now: Mapping[str, float], q: Mapping[str, float]) -> bool:
    return all(abs(q_now[j] - v) < AT_POSE for j, v in q.items() if j in q_now)


def _moving_arms(r, names) -> Optional[List[str]]:
    """Arms that move when these joints do (None = all: a torso joint moves both)."""
    names = set(names)
    arm_joints = {j for a in r.profile.arms.values() for j in a.joints}
    if names - arm_joints:
        return None
    return [a for a, spec in r.profile.arms.items() if names & set(spec.joints)]


def _gap(r, pose, q_from, q_to, keep_items=(), steps: int = 12) -> float:
    m, qpos = r.planning_state(pose)
    return joint_path_gap(m, qpos, q_from, q_to, steps=steps, skip=keep_items, arms=_moving_arms(r, q_to))[0]


def _route_ok_with_arms(r, goal, reach: float) -> Optional[float]:
    """Length of a route to goal that's clear for a robot this wide all the way (it turns on the
    spot at every waypoint), or None."""
    from roplay.sim.robot import plan_path

    x, y, _ = r.base_pose()
    v = r.venue
    if float(v.clearance(x, y)) < reach or float(v.clearance(goal[0], goal[1])) < reach:
        return None
    path = plan_path(v, (x, y), goal[:2], radius=reach)
    if path is None:
        return None
    return float(sum(math.dist(a, b) for a, b in zip(path, path[1:])))


def _unfold_spot(r, station, q_from, q_to, keep_items=()) -> Optional[Tuple[float, float, float]]:
    """Where to stand before unfolding at a table: the stand spot backed off just enough that
    the unfold clears the table (the dock rolls in from there)."""
    st = r.venue.stations[station]
    stand = (st.stand.x, st.stand.y, st.stand.yaw)
    room = r.venue.room_behind(st.stand, want=MAX_BACK)
    for back in np.arange(0.0, room + 1e-9, BACK_STEP):
        spot = _ahead(stand, -back)
        if _gap(r, spot, q_from, q_to, keep_items) >= ARM_GAP:
            return spot
    return None


def go_to_station(r, name: str, keep: Optional[str] = None, held_items: Tuple[str, ...] = ()) -> TripReport:
    st = r.venue.stations[name]
    rep = TripReport(station=name)
    arms = _arm_joints(r, keep)
    upright = r._upright_torso()
    torso = list(upright)
    from roplay.sim.view import READY  # the ready pose (the real robot's measured rest)

    carry = carry_pose(r.profile)
    if carry.notes:
        rep.notes += carry.notes
    carry_q = {j: carry.q[j] for j in arms if j in carry.q}
    ready_q = {j: READY[j] for j in arms if j in READY}
    q_now = _now(r, arms + torso)
    bent = not _at(q_now, upright)
    if keep and bent:
        raise PathBlocked(f"torso still bent while the {keep} arm carries something")

    # 1) the arms: keep them out for a short trip that's clear for the width they sweep, else carry
    goal = (st.stand.x, st.stand.y, st.stand.yaw)
    keep_out, width, target = False, 0.0, goal
    if not bent and not keep and _at(q_now, ready_q):
        m, qpos = r.planning_state(r.base_pose())
        width = arm_reach(m, r.profile, qpos) + ARM_GAP
        if st.table is not None:  # stop where the hands are just short of the table; the dock rolls in
            target = _ahead(goal, -(width - r.venue.standoff))
        length = _route_ok_with_arms(r, target, width)
        keep_out = length is not None and length <= SHORT_TRIP
    if keep_out:
        rep.posture = "kept"
    else:
        rep.posture = "carry"
        fold_to = {**upright, **carry_q}
        q_from = {j: q_now[j] for j in fold_to}
        if not _at(q_now, fold_to):
            _leave_and_fold(r, rep, q_from, fold_to, held_items)

    # 2) drive -- as wide as the arms really are: a holding arm whose carry step left it out
    #    front (or anything else sticking out) widens the route, or there's no trip
    if rep.posture == "carry":
        m, qpos = r.planning_state(r.base_pose())
        reach = arm_reach(m, r.profile, qpos)
        width = reach + ARM_GAP if reach > _base_radius() else _base_radius()
        if width > _base_radius() + 1e-9:
            rep.notes.append(f"an arm reaches {width:.2f} m from the base: routed for that width")
            if _route_ok_with_arms(r, goal if st.table is None else _ahead(goal, -(width - r.venue.standoff)),
                                   width) is None:
                raise PathBlocked(f"an arm sticks out {width - _base_radius():.2f} m past the base "
                                  f"and there's no route that wide to the {name}")
    if st.table is None:
        _approach_straight(r, goal, width if width > 0 else _base_radius())
        r._record("trip", **rep.__dict__)
        return rep
    if rep.posture == "kept":
        _approach_straight(r, target, width)
        r._record("trip", **rep.__dict__)
        r.dock_at(name)
        return rep
    q_c = _now(r, list(ready_q))
    spot = _unfold_spot(r, name, q_c, ready_q, held_items)
    if spot is None:
        raise PathBlocked(f"no room in front of the {name} table to bring the arms out")
    far = _ahead(spot, -ROLL_IN)
    if r.moves_arms_while_driving and float(r.venue.clearance(far[0], far[1])) >= _base_radius():
        # roll in to the unfold spot unfolding on the way: every point short of it is clear for
        # the whole unfold (further from the table), and the roll never goes past it
        _approach_straight(r, far, max(width, _base_radius()))
        here = r.base_pose()  # navigation stops a few cm off: plan the roll from where it really is
        roll = (spot[0] - here[0]) * math.cos(here[2]) + (spot[1] - here[1]) * math.sin(here[2])
        if roll > 0.0 and _gap(r, here, q_c, ready_q, held_items) >= ARM_GAP:
            r.creep(roll, arms=ready_q)
            rep.unfold_while_moving = True
    else:
        _approach_straight(r, spot, max(width, _base_radius()))
    if not rep.unfold_while_moving:
        _unfold_standing(r, name, q_c, ready_q, held_items)
    r._record("trip", **rep.__dict__)
    r.dock_at(name)
    return rep


def _approach_straight(r, goal, radius: float) -> None:
    """Arrive facing the way the robot will stand: navigate to a spot APPROACH short of the goal
    on its heading, then roll straight in (the base is a rectangle: arriving at an angle and
    turning at the end swings its front corners into whatever stands beside the spot)."""
    pre = _ahead(goal, -APPROACH)
    kw = {} if radius <= _base_radius() + 1e-9 else {"radius": radius}
    if float(r.venue.clearance(pre[0], pre[1])) < radius:
        r.move_base_to(*goal, **kw)
        return
    r.move_base_to(*pre, **kw)
    here = r.base_pose()
    roll = (goal[0] - here[0]) * math.cos(here[2]) + (goal[1] - here[1]) * math.sin(here[2])
    if roll > 0.01:
        r.creep(roll)


def _unfold_standing(r, name, q_c, ready_q, held_items) -> None:
    """Unfold where the base stands, backing off first if that isn't clear (checked from the
    real pose)."""
    here = r.base_pose()
    if _gap(r, here, q_c, ready_q, held_items) < ARM_GAP:
        room = r.venue.room_behind(_pose2d(here), want=MAX_BACK)
        for b in np.arange(BACK_STEP, room + 1e-9, BACK_STEP):
            if _gap(r, _ahead(here, -b), q_c, ready_q, held_items) >= ARM_GAP:
                r.creep(-float(b))
                break
        else:
            raise PathBlocked(f"no room in front of the {name} table to bring the arms out")
    r.move_joints(list(ready_q), list(ready_q.values()), _arm_vel(r))


def _leave_and_fold(r, rep: TripReport, q_from, fold_to, held_items) -> None:
    """Back away only as far as the fold needs, folding on the way when that's clear."""
    here = r.base_pose()
    room = r.venue.room_behind(_pose2d(here), want=MAX_BACK)
    need = None
    for back in np.arange(0.0, room + 1e-9, BACK_STEP):
        if _gap(r, _ahead(here, -back), q_from, fold_to, held_items) >= ARM_GAP:
            need = float(back)
            break
    if need is None:
        raise PathBlocked("no room to bring the arms in here")
    rep.back_m = round(need, 3)
    # fold while backing: from `need` on the whole fold is clear (and backing further only adds
    # room), so the arms start there and fold at their own pace while the base backs a little more
    more = min(LEAVE_MORE, room - need)
    if need > 0 and r.moves_arms_while_driving and more > 0.02 \
            and _gap(r, _ahead(here, -(need + more)), q_from, fold_to, held_items) >= ARM_GAP:
        r.creep(-(need + more), arms=fold_to, arms_from=need / (need + more))
        rep.back_m, rep.fold_while_moving = round(need + more, 3), True
        return
    if need > 0:
        r.creep(-need)
    r.move_joints(list(fold_to), list(fold_to.values()), _arm_vel(r))


def _arm_vel(r) -> float:
    return min(0.3, r.profile.control.max_joint_vel_rad_s)


def _base_radius() -> float:
    from roplay.runtime.navigation.posture import footprint_radius

    return footprint_radius(None)


def _pose2d(p):
    from roplay.sim.venue import Pose2D

    return Pose2D(x=p[0], y=p[1], yaw=p[2])
