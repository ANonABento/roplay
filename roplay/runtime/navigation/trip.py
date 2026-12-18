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
MIN_GAP = 0.005  # m: never closer than this, even for a hand that starts right next to something
CLOSE_SLACK = 0.005  # m a hand that starts closer than ARM_GAP may pass closer than it started
BACK_STEP = 0.02  # m: back-off search step
MAX_BACK = 0.60  # m: furthest the robot backs away from a table to fold its arms
ROLL_IN = 0.15  # m: the last roll before docking, unfolding on the way when that's clear
LEAVE_MORE = 0.10  # m the base keeps backing while the arms fold (from where the fold is clear)
AT_POSE = 0.05  # rad: arm joints this close count as "in that pose"
OVERHANG_OK = 0.05  # m an arm may reach past the base circle unwidened (the boxes overstate parts by 1-2 cm)
ITEM_HEADROOM = 0.20  # m over the tallest table: what stands on tables; arm parts above pass over them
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


NEAR_ROUTE = 1.0  # m: furniture this close to the straight line between two spots counts for the arms' height


def furniture_top(venue, a_xy, b_xy, near: float = NEAR_ROUTE) -> float:
    """The highest table / shelf top within `near` of the segment a -> b (its footprint, not its
    centre): arm parts above it pass over everything on the way. Not the booth's tallest piece: a
    1.5 m shelf across the room would make every carried hand count as sticking out."""
    a, b = np.asarray(a_xy, float), np.asarray(b_xy, float)
    best = 0.0
    for t in venue.tables.values():
        c, s_ = math.cos(t.pose.yaw), math.sin(t.pose.yaw)
        # sample the segment and measure to the table's footprint rectangle (in its own frame)
        for f in np.linspace(0.0, 1.0, 11):
            p = a + f * (b - a)
            dx, dy = p[0] - t.pose.x, p[1] - t.pose.y
            u, v = c * dx + s_ * dy, -s_ * dx + c * dy
            out = math.hypot(max(0.0, abs(u) - t.size[0] / 2), max(0.0, abs(v) - t.size[1] / 2))
            if out <= near:
                best = max(best, t.height)
                break
    return best


DOCK_PAST = 0.06  # m the dock may roll past the stand spot (its overshoot)
ROLL_STEP = 0.03  # m between the base poses checked on the roll-in


def _ready_roll_clear(r, station, ready_q, keep_items=()) -> bool:
    """Would the arms at the ready pose stay ARM_GAP clear of everything while the base rolls the
    last ROLL_IN to the stand spot and on to where the dock may stop?"""
    st = r.venue.stations[station]
    stand = (st.stand.x, st.stand.y, st.stand.yaw)
    for d in np.arange(-ROLL_IN, DOCK_PAST + 1e-9, ROLL_STEP):
        if _gap(r, _ahead(stand, float(d)), ready_q, ready_q, keep_items, steps=1) < ARM_GAP:
            return False
    return True


def _unfold_spot(r, station, q_from, q_to, keep_items=()) -> Optional[Tuple[float, float, float]]:
    """Where to stand before unfolding at a table: the stand spot backed off just enough that
    the unfold clears the table (the dock rolls in from there)."""
    st = r.venue.stations[station]
    stand = (st.stand.x, st.stand.y, st.stand.yaw)
    room = _room_back(r, stand)
    for back in np.arange(0.0, room + 1e-9, BACK_STEP):
        spot = _ahead(stand, -back)
        if _gap(r, spot, q_from, q_to, keep_items) >= ARM_GAP:
            return spot
    return None


def _held_by(r, keep: Optional[str]) -> Tuple[str, ...]:
    """What the holding arm's hand is touching now (the item it carries): left out of the
    clearance checks, which would otherwise always find that hand touching something."""
    if not keep or not hasattr(r, "bumps"):
        return ()
    s = keep[0].lower()
    return tuple(sorted({b.split("|")[1] for b in r.bumps()
                         if b.split("|")[0].startswith((f"gripper_{s}_", f"arm_{s}_"))}))


def go_to_station(r, name: str, keep: Optional[str] = None, held_items: Tuple[str, ...] = ()) -> TripReport:
    st = r.venue.stations[name]
    rep = TripReport(station=name)
    held_items = tuple(held_items) + _held_by(r, keep)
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
            _leave_and_fold(r, rep, q_from, fold_to, held_items, ready_q)

    # 2) drive -- as wide as the arms really are: a holding arm whose carry step left it out
    #    front (or anything else sticking out) widens the route, or there's no trip
    if rep.posture == "carry":
        m, qpos = r.planning_state(r.base_pose())
        # only parts low enough to hit something count: below the tallest table + what stands on it
        top = furniture_top(r.venue, r.base_pose()[:2], goal[:2]) + ITEM_HEADROOM
        reach = arm_reach(m, r.profile, qpos, below=top - getattr(r, "base_z", 0.0))
        width = reach + ARM_GAP if reach > _base_radius() + OVERHANG_OK else _base_radius()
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
    if ready_q and not _ready_roll_clear(r, name, ready_q, held_items):
        # at the ready pose the hands would run into what's on (or in) the furniture while the base
        # rolls in to dock (cups by the table edge, the decks of a shelf): dock with the arms in,
        # and the skills reach from there (twin seed 18: a free hand grazed a soda at drinks)
        rep.notes.append("docked with the arms in: at the ready pose the hands would touch something on the roll-in")
        _approach_straight(r, _ahead(goal, -ROLL_IN), max(width, _base_radius()))
        r._record("trip", **rep.__dict__)
        r.dock_at(name)
        return rep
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
        room = _room_back(r, here)
        for b in np.arange(BACK_STEP, room + 1e-9, BACK_STEP):
            if _gap(r, _ahead(here, -b), q_c, ready_q, held_items) >= ARM_GAP:
                r.creep(-float(b))
                break
        else:
            raise PathBlocked(f"no room in front of the {name} table to bring the arms out")
    r.move_joints(list(ready_q), list(ready_q.values()), _arm_vel(r))


def _leave_and_fold(r, rep: TripReport, q_from, fold_to, held_items, ready_q=None) -> None:
    """Back away only as far as the fold needs, folding on the way when that's clear.

    Ways out, tried in order, each checked on the planning copy for the whole sweep -- the base
    backing with the arms as they are (a hand hanging low drags a tall cup off the table) as well
    as the fold at the end of it:
    1) fold straight from here;
    2) first lift the hands straight up (clears whatever stands on the table under them);
    3) first go to the ready pose (made to sit over tables), then fold from there."""
    here = r.base_pose()
    room = _room_back(r, here)
    free = [a for a, spec in r.profile.arms.items() if all(j in q_from for j in spec.joints)]
    g_start, what = _gap_what(r, here, q_from, held_items, arms=free) if free else (ARM_GAP, None)
    if g_start < ARM_GAP:
        # a hand that starts closer than ARM_GAP to something (a free hand a lean left resting on the table edge,
        # 12-16): lift it clear first, a few cm straight up, then back off and fold under the usual rule below
        got = _lift_clear(r, here, q_from)
        if got is None:
            raise PathBlocked(f"no room to bring the arms in here: a hand rests {max(g_start, 0.0) * 1e3:.0f} mm from "
                              f"{_thing(what)} and can't be lifted clear of it")
        up, rise = got
        t_up = r.now() if hasattr(r, "now") else None
        for wp in up:
            r.move_joints(list(wp), list(wp.values()), _arm_vel(r))
        q_from = {**q_from, **up[-1]}
        took = f" ({r.now() - t_up:.1f} s)" if t_up is not None else ""
        rep.notes.append(f"arms: a hand lifted {rise * 100:.0f} cm clear of {_thing(what)} first{took}")
    ways: List[Tuple[str, Optional[List[Dict[str, float]]]]] = [("direct", None)]
    lifted = _lifted(r, here, q_from, held_items)
    if lifted:
        ways.append(("lift", lifted))
    if ready_q and not _at(q_from, ready_q):
        ways.append(("ready", [{**q_from, **ready_q}]))
    # already closer than ARM_GAP to something (a cup right by the fingers): a first move may start
    # there and pass a little closer on the way (a finger rising past a cup's rim), but never
    # more than CLOSE_SLACK closer than it started, nor under MIN_GAP
    g0 = _gap(r, here, q_from, q_from, held_items, steps=1)
    near_ok = min(ARM_GAP, max(MIN_GAP, g0 - CLOSE_SLACK))
    for way, first in ways:
        q0 = q_from
        if first is not None:
            prev, ok = q_from, True
            for wp in first:
                if _gap(r, here, prev, wp, held_items, steps=4) < near_ok:
                    ok = False
                    break
                prev = wp
            if not ok or _gap(r, here, first[-1], first[-1], held_items, steps=1) < ARM_GAP:
                continue
            q0 = first[-1]
        need = None
        for back in np.arange(0.0, room + 1e-9, BACK_STEP):
            spot = _ahead(here, -back)
            if back > 0 and _gap(r, spot, q0, q0, held_items, steps=1) < ARM_GAP:
                break  # backing this far with the arms like this hits something
            if _gap(r, spot, q0, fold_to, held_items) >= ARM_GAP:
                need = float(back)
                break
        if need is None:
            continue
        if first is not None:
            for wp in first:
                r.move_joints(list(wp), list(wp.values()), _arm_vel(r))
            rep.notes.append(f"arms: {way} first")
        _back_and_fold(r, rep, here, room, need, q0, fold_to, held_items)
        return
    raise PathBlocked("no room to bring the arms in here")


def _back_and_fold(r, rep, here, room, need, q0, fold_to, held_items) -> None:
    rep.back_m = round(need, 3)
    # fold while backing: from `need` on the whole fold is clear (and backing further only adds
    # room), so the arms start there and fold at their own pace while the base backs a little more
    more = min(LEAVE_MORE, room - need)
    if need > 0 and r.moves_arms_while_driving and more > 0.02 \
            and _gap(r, _ahead(here, -(need + more)), q0, fold_to, held_items) >= ARM_GAP:
        r.creep(-(need + more), arms=fold_to, arms_from=need / (need + more))
        rep.back_m, rep.fold_while_moving = round(need + more, 3), True
        return
    if need > 0:
        r.creep(-need)
    r.move_joints(list(fold_to), list(fold_to.values()), _arm_vel(r))


LIFT = 0.12  # m the hands rise straight up before backing away, when that's what clears the table
_IKS: Dict[str, tuple] = {}  # arm -> (model, ArmIK); compared by identity, not id() (ids get reused)


def _lifted(r, pose, q_from, held_items, steps: int = 8) -> Optional[List[Dict[str, float]]]:
    """Waypoints (joint targets, every LIFT/steps) that raise each moving arm's hand straight up
    by LIFT, same rotation (arm IK with collisions on the planning copy): a straight line in
    joint space between two IK solutions can dip the fingers into what's under them. None if any
    arm can't."""
    from roplay.motion.ik import ArmIK

    m, qpos = r.planning_state(pose)
    way = [dict(q_from) for _ in range(steps)]
    moved = False
    for arm, spec in r.profile.arms.items():
        if not all(j in q_from for j in spec.joints):
            continue  # a holding arm: not ours to move
        hit = _IKS.get(arm)
        if hit is None or hit[0] is not m:  # one solver per arm, for the model it was made from
            _IKS[arm] = hit = (m, ArmIK(r.profile, m, arm))
        ik = hit[1]
        ik.sync(qpos)
        ik.set_joints({j: q_from[j] for j in spec.joints})
        p, q = ik.fk(frame="world")
        seed = {j: q_from[j] for j in spec.joints}
        for k in range(steps):
            res = ik.solve(np.asarray(p) + np.array([0.0, 0.0, LIFT * (k + 1) / steps]), q, frame="world",
                           seed=seed, max_iters=150)
            if not res.ok:
                return None
            way[k].update(res.q)
            seed = res.q
        moved = True
    return way if moved else None


LIFT_CLEAR_STEP = 0.02  # m between the poses checked as a resting hand is lifted clear
LIFT_CLEAR_MAX = 0.20  # m: lifted no higher than this (a hand resting beside a cup slides up its side, then clears)


def _gap_what(r, pose, q, skip=(), arms=None) -> Tuple[float, Optional[str]]:
    """(gap, 'arm part|thing') of the arms at q (`arms`, default those q moves), held items counting as things
    unless skipped."""
    from roplay.runtime.navigation.posture import joint_path_gap

    m, qpos = r.planning_state(pose)
    return joint_path_gap(m, qpos, q, q, steps=1, skip=tuple(skip), arms=arms or _moving_arms(r, q))


def _thing(what: Optional[str]) -> str:
    """'gripper_r_outer_link4|table_drinks' -> 'table_drinks' (what a hand is near, for the reason)."""
    return what.split("|", 1)[1] if what and "|" in what else "something"


def _lift_clear(r, pose, q_from) -> Optional[Tuple[List[Dict[str, float]], float]]:
    """A hand that starts closer than ARM_GAP to something: the free arms' hands lifted straight up (same rotation;
    arm IK on the planning copy, without its collision limits -- from a hand that touches they refuse the first step),
    checked every LIFT_CLEAR_STEP, until they are ARM_GAP clear of everything, held items included -- coming no closer
    to anything on the way (every pose at least as clear as the one before, until ARM_GAP), no higher than
    LIFT_CLEAR_MAX. Returns (joint waypoints, rise m) or None. Nothing moves."""
    from roplay.motion.ik import ArmIK
    from roplay.motion.stance import _free_ik

    m, qpos = r.planning_state(pose)
    arms = [a for a, spec in r.profile.arms.items() if all(j in q_from for j in spec.joints)]
    if not arms:
        return None
    starts = {}
    for arm in arms:
        hit = _IKS.get(arm)
        if hit is None or hit[0] is not m:
            _IKS[arm] = hit = (m, ArmIK(r.profile, m, arm))
        ik = hit[1]
        ik.sync(qpos)
        ik.set_joints({j: q_from[j] for j in r.profile.arms[arm].joints})
        starts[arm] = (ik, *ik.fk(frame="world"))
    way: List[Dict[str, float]] = []
    prev = _gap_what(r, pose, q_from, arms=arms)[0]
    for k in range(1, int(round(LIFT_CLEAR_MAX / LIFT_CLEAR_STEP)) + 1):
        wp = dict(way[-1]) if way else dict(q_from)
        for arm in arms:
            ik, p, q = starts[arm]
            fik = _free_ik(ik)
            fik.sync(ik.cfg.q)
            # (the hand's position only, from the last pose, no elbow pull: an empty free hand lifted off what it rests
            # on with the least arm motion -- holding its rotation swung a joint 2.2 rad over a 14 cm lift, 7 s)
            res = fik.solve(np.asarray(p) + np.array([0.0, 0.0, k * LIFT_CLEAR_STEP]), None, frame="world",
                            seed={j: wp[j] for j in r.profile.arms[arm].joints}, natural=False)
            if not res.ok:
                return None
            wp.update({j: float(res.q[j]) for j in r.profile.arms[arm].joints})
        g = _gap_what(r, pose, wp, arms=arms)[0]
        if g < min(ARM_GAP, prev) - 1e-4:
            return None  # it would come closer to something on the way up
        way.append({j: v for j, v in wp.items() if j in q_from})
        prev = g
        if g >= ARM_GAP:
            return _one_move(r, pose, q_from, way, arms), k * LIFT_CLEAR_STEP
    return None


def _one_move(r, pose, q_from, way, arms) -> List[Dict[str, float]]:
    """The lift as one joint move to its end when that straight joint line passes the same check (never closer to
    anything, ARM_GAP at the end; poses every half LIFT_CLEAR_STEP): each separate small move costs its own start and
    stop (7 of them took 8 s in the twin). Else the checked waypoints."""
    end = way[-1]
    prev = _gap_what(r, pose, q_from, arms=arms)[0]
    n = 2 * len(way)
    for k in range(1, n + 1):
        q = {j: q_from[j] + (k / n) * (end[j] - q_from[j]) for j in end}
        g = _gap_what(r, pose, q, arms=arms)[0]
        if g < min(ARM_GAP, prev) - 1e-4:
            return way
        prev = g
    return [end]


def _arm_vel(r) -> float:
    from roplay.robot import speed_policy

    return speed_policy.near_cap(r.profile)  # (the arms fold for a drive at the NEAR cap)


def _base_radius() -> float:
    from roplay.runtime.navigation.posture import footprint_radius

    return footprint_radius(None)


def _room_back(r, pose) -> float:
    """How far (up to MAX_BACK) the base can reverse straight back from pose. Docked at a table
    the base already stands closer to it than its radius (the dock rolls in past the stand
    spot), so a step counts while it fits or at least doesn't get any closer to anything --
    venue.room_behind refuses from the first step there, and every way out looked blocked."""
    x, y, yaw = pose
    t = np.append(np.arange(0.0, MAX_BACK, BACK_STEP), MAX_BACK)
    cl = np.asarray(r.venue.clearance(x - t * math.cos(yaw), y - t * math.sin(yaw)), float)
    rad = _base_radius() - 1e-6
    room = 0.0
    for i in range(1, len(t)):
        if cl[i] < rad and cl[i] < cl[i - 1] - 1e-6:
            break
        room = float(t[i])
    return room
