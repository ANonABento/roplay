"""The stance planner respects the base's obstacle stop, and the grab notices a base move that ended elsewhere.

12-16 (grasp-finger-link2, fry carton): the stance search picked a 7 cm re-dock ending inside the obstacle stop's
margin; the stop cut it 5 cm short, and from there the line into the grasp missed by 5 mm (landed_short 90 mm). These
tests force the same gap without that branch's finger geometry: a person standing beside the robot, in the way of a
sideways re-dock.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from roplay.embodiment import load_profile
from roplay.runtime.navigation.watch import END_SPARE, FOOTPRINT, SIDE_MARGIN, move_end, move_room

P = load_profile("agibot_g2_omnipicker")
ITEM = "soda_cup_0"  # picked from where the robot docks, no base move (its plan verified at shift 0; the grab holds it)
SIDE_STEP = 0.08  # m: the forced sideways re-dock (to the right: STEP below)
STEP = (0.0, -SIDE_STEP, 0.0)  # base frame
# the person's legs this far past the stop's widened side: the re-dock would end 4 cm into them, so the stop cuts it
# short near its end (as the fry carton's: the twin drives up to its margin and calls it there, no 5 s wait)
LEGS_AT = SIDE_STEP - 0.04
# the base's drive speed setting for these runs (m/s; the twin's default 0.3 covers an 8 cm step in ~3 LiDAR sweeps, and
# the stop wants CONFIRM sweeps in a row ahead of it: at a slower drive it sees the legs in time every run, as it did
# the fry carton's 0.35 rad + 7 cm re-dock). A drive setting, not the stop's: its margins are untouched
DRIVE_SPEED = 0.1


# --- the prediction alone ---------------------------------------------------------------------------------------------
def _wall(x: float, n: int = 200) -> np.ndarray:
    """A flat face across the robot's way, x m ahead of base_link (base frame xy points)."""
    return np.stack([np.full(n, x), np.linspace(-1.0, 1.0, n)], axis=1)


def test_a_move_with_room_to_spare_is_planned_whole():
    wall = _wall(FOOTPRINT[0] + 0.10)  # the front 10 cm from it
    f, room = move_end(wall, (0.05, 0.0, 0.0))
    assert f == 1.0 and room == pytest.approx(0.05, abs=0.005)
    assert move_end(wall, (0.0, 0.0, 0.3)) == (1.0, math.inf)  # a turn on the spot: the stop has no direction
    assert move_end(wall, (0.0, 0.10, 0.0))[0] == 1.0  # along the face, not toward it
    assert move_end(np.zeros((0, 2)), (0.1, 0.0, 0.0))[0] == 1.0  # nothing seen


def test_a_move_into_the_stop_margin_is_planned_short_with_room_to_spare():
    wall = _wall(FOOTPRINT[0] + 0.07)
    assert move_end(wall, (0.06, 0.0, 0.0))[0] == 1.0  # ends 1 cm clear of it: the stop lets it end, left as planned
    for dx in (0.075, 0.09):  # ends inside the stop's strip (the stop would cut it): planned to END_SPARE short of it
        f, room = move_end(wall, (dx, 0.0, 0.0))
        assert room < 0
        assert f < 1.0 and move_room(wall, (f * dx, 0.0, 0.0)) >= END_SPARE - 1e-3
        assert f * dx == pytest.approx(0.07 - END_SPARE, abs=0.002)  # as far as leaves the spare: no further
        # turning on the way: the turned footprint's corner comes nearer too, so it steps in less (here not at all)
        f2, _ = move_end(wall, (dx, 0.0, 0.1))
        assert f2 * dx <= f * dx
    f, _ = move_end(_wall(FOOTPRINT[0] + 0.015), (0.05, 0.0, 0.0))
    assert f == 0.0  # already closer than the margin: no step toward it at all


# --- in the twin --------------------------------------------------------------------------------------------------------
def _scene():
    """A robot docked at an item it can pick without moving its base (the plan verified at shift 0), and a person
    standing at its right, in the way of a sideways re-dock."""
    from roplay.motion.stance import GrabPlanner
    from roplay.sim.robot import SimRobot
    from roplay.sim.scene import item_extents
    from roplay.sim.skills import stop_view
    from roplay.skills import load_library
    from roplay.skills.adapt import retrieve

    r = SimRobot(0, "demo_booth", start="counter")
    gp = GrabPlanner(P, r.m, allow_base=False)
    it = next(i for i in r.scene.items if i.name == ITEM)
    r.go_to_station(it.station)
    bp = r.base_pose()
    arm_q = {j: v for a in P.arms for j, v in zip(P.arms[a].joints, r.joint_positions(P.arms[a].joints), strict=True)}
    plan = gp.plan(r.d.qpos.copy(), it.name, r.d.body(it.name).xpos.copy(), 0.0, 0.0, it.yaw, bp, r.venue,
                   arm_q=arm_q, skill=retrieve(load_library(), it.kind), extents=item_extents(it))
    assert plan.ok, plan.notes
    x, y, yaw = bp
    side = FOOTPRINT[2] + SIDE_MARGIN + 0.18 + LEGS_AT  # the legs (r 0.18) past the stop's widened side
    r.place_visitor((x + math.sin(yaw) * side, y - math.cos(yaw) * side))
    r.advance(0.3)  # (a fresh LiDAR sweep with the person in it)
    r.base_speed = DRIVE_SPEED
    gp.allow_base = True
    gp.stop_obstacles = stop_view(r)
    return r, gp, it, plan, bp, arm_q


@pytest.fixture(scope="module")
def scene():
    return _scene()


def test_planner_never_offers_a_redock_the_stop_would_cut(scene):
    r, gp, it, plan, bp, arm_q = scene
    forced = replace(plan.stance, shift=STEP, option=0)  # into the person's legs
    obs = gp.stop_obstacles()
    assert move_room(obs, forced.shift) < 0  # the stop would end it before its end
    out = gp._verify([forced], [plan.option], r.d.qpos.copy(), plan.touch, plan.grip_width, bp, r.venue, None, arm_q,
                     [], lambda i: None)
    # planned to where the stop lets it end, and rated from there (it passes or not from that spot) -- never offered
    # as reachable from the spot the base won't get to
    assert any("obstacle stop would end it there" in n for n in out.notes), out.notes
    if out.ok:
        assert move_room(obs, out.stance.shift) >= END_SPARE - 1e-3
    # without the stop's view the same stance is checked at the spot the base won't reach
    gp.stop_obstacles, view = None, gp.stop_obstacles
    try:
        blind = gp._verify([forced], [plan.option], r.d.qpos.copy(), plan.touch, plan.grip_width, bp, r.venue, None,
                           arm_q, [], lambda i: None)
    finally:
        gp.stop_obstacles = view
    assert not any("obstacle stop" in n for n in blind.notes)
    assert blind.stance is None or blind.stance.shift[1] == pytest.approx(STEP[1]) or not blind.ok


def _grab(r, gp, it, plan, bp, stance, recheck):
    from roplay.motion.grab import grab

    return grab(r, gp.iks, stance, plan.option, plan.check, bp, float(r.d.body(P.base_frame).xpos[2]), plan.option.width,
                item=(it.name,), gripper_open_m=plan.grip_width, sync=lambda: r.d.qpos, stall_m=plan.option.stall_m,
                recheck=recheck)


def _fresh():
    r, gp, it, plan, bp, arm_q = _scene()
    gp.stop_obstacles = None  # the planner didn't see the person: only the executor can notice
    return r, gp, it, plan, bp


def test_a_cut_short_redock_is_noticed_and_the_reach_planned_again_from_where_the_base_stopped():
    r, gp, it, plan, bp = _fresh()
    stance = replace(plan.stance, shift=STEP)  # a plan for a spot 8 cm right (the person is there)
    calls = []

    def recheck(moved):
        calls.append(moved)
        return gp.recheck(r.d.qpos.copy(), stance, plan.option, bp, moved, plan.touch, plan.grip_width)

    z0 = float(r.d.body(it.name).xpos[2])
    out = _grab(r, gp, it, plan, bp, stance, recheck)
    assert r.entries("obstacle_stop")  # the stop cut the move (unchanged: it did its job)
    chk = r.entries("base_check")[-1].data
    assert not chk["ok"] and chk["replanned"] and chk["off_m"] > 0.03 and calls
    assert math.hypot(*calls[0][:2]) < SIDE_STEP - 0.03  # it really stopped short of the planned move
    assert out["holding"] and out.get("landed_short", 0.0) < 0.004 and "base_off" not in out, (out, chk)
    r.advance(1.0)
    assert float(r.d.body(it.name).xpos[2]) - z0 > 0.05
    assert not r.health() and not r.entries("bump")


def test_a_cut_short_redock_that_doesnt_hold_from_there_stops_before_the_arm_reaches():
    r, gp, it, plan, bp = _fresh()
    stance = replace(plan.stance, shift=STEP)
    arm = P.arms[plan.stance.arm].joints
    q0 = np.array(r.joint_positions(arm))
    for recheck in (None, lambda moved: None):  # no recheck given; it doesn't hold from there
        out = _grab(r, gp, it, plan, bp, stance, recheck)
        assert out["aborted"] and out["base_off"] > 0.03 and not out["holding"]
        assert "pre" not in out and "grasp" not in out  # nothing went near the item
        assert not r.entries("base_check")[-1].data["ok"]
        if not plan.check.tuck:
            assert np.abs(np.array(r.joint_positions(arm)) - q0).max() < 0.02  # the arm never reached
        stance = replace(stance, shift=STEP)


def test_a_normal_redock_is_only_a_pose_read():
    from roplay.motion.grab import BASE_OFF_TOL, after_base_move

    r, gp, it, plan, bp = _fresh()
    r.place_visitor(None)
    stance = replace(plan.stance, shift=(0.0, 0.02, 0.0))
    r.shift_base(*stance.shift)
    st, chk, off = after_base_move(r, stance, plan.option, plan.check, bp, recheck=lambda m: pytest.fail("rechecked"))
    assert chk is plan.check and off <= BASE_OFF_TOL
    data = r.entries("base_check")[-1].data
    assert data["ok"] and data["ms"] < 2.0  # the pose read and the arithmetic: well under the budget


def test_a_pick_receipt_says_where_the_base_ended():
    from roplay.sim.skills import SimSkills

    r, gp, it, plan, bp = _fresh()
    sk = SimSkills(r)
    sk.gp.stop_obstacles = None  # (as above: only the executor sees the person)
    real_plan = sk.gp.plan

    def plan_right(*a, **k):  # the planner's pick for a spot 8 cm right, as a stance search could have given it
        p = real_plan(*a, **k)
        if p.ok and p.stance.arm == plan.stance.arm and not any(abs(v) > 1e-6 for v in p.stance.shift):
            p.stance = replace(p.stance, shift=STEP)
        return p

    sk.gp.plan = plan_right
    sk.gp.allow_base = False
    sk.at = it.station
    obj = next(o for o in sk.perceive(it.station) if o.object_id == it.name)
    rc = sk.pick(obj)
    bc = rc.data.get("base_check")
    # the receipt says where the base ended and that the reach was checked again from there; the pick went on from
    # there (whatever the grip did after: not this test's business), never stopped for the base or blind
    assert bc and not bc["ok"] and bc["replanned"] and bc["off_m"] > 0.03, rc.data
    assert rc.stage not in ("reach", "grasp") and "base_off_m" not in rc.data, rc.say
