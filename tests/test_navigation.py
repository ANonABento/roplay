"""LiDAR docking and the obstacle stop: geometry, noise handling, and in the twin."""

import math

import numpy as np
import pytest

from roplay.embodiment import load_profile
from roplay.robot import FakeRobot, LidarScan, PathBlocked
from roplay.runtime.navigation import (ObstacleWatch, fit_edge, scan_dock, stopping_distance, strip_distance,
                                       travel_to_contact)
from roplay.runtime.navigation import trip
from roplay.runtime.navigation.watch import CONFIRM, MIN_POINTS

P = load_profile("agibot_g2_omnipicker")


# --------------------------------------------------------------------------- geometry --

def test_travel_to_contact_box_geometry():
    pts = np.array([[1.0, 0.0],   # straight ahead: 0.6 past the 0.40 front
                    [1.0, 0.5],   # ahead but beside the strip (0.33 + 0.05 margin)
                    [-1.0, 0.0],  # behind
                    [0.0, 0.36],  # alongside, inside the side margin: doesn't count
                    [1.0, 0.36]])  # ahead within the side margin
    t = travel_to_contact(pts, (1.0, 0.0))
    assert t[0] == pytest.approx(0.6) and np.isinf(t[1]) and np.isinf(t[2]) and np.isinf(t[3])
    assert t[4] == pytest.approx(0.6)
    # diagonal: a face parallel to the front, 0.1 m away, is reached after 0.1 / cos(phi)
    face = np.c_[np.full(50, 0.5), np.linspace(-0.3, 0.3, 50)]
    phi = math.radians(15)
    t = travel_to_contact(face, (math.cos(phi), math.sin(phi)))
    assert t[np.isfinite(t)].min() == pytest.approx(0.1 / math.cos(phi), abs=1e-6)
    assert travel_to_contact(face, (-1.0, 0.0)).tolist() == [math.inf] * 50  # reversing away


def test_a_few_noisy_points_dont_stop_the_base():
    stray = np.array([[0.6, 0.0]] * (MIN_POINTS - 1))
    assert strip_distance(stray, (1.0, 0.0)) is None
    wall = np.c_[np.full(200, 0.9) + np.random.default_rng(0).normal(0, 0.02, 200), np.linspace(-0.3, 0.3, 200)]
    d = strip_distance(wall, (1.0, 0.0))
    assert 0.45 < d < 0.5  # low quantile: a bit nearer than the 0.5 mean, never the single nearest


def _scan_of(points_base, name="lidar_front"):
    """Fake sweep of base-frame points, as the unit sees them (its own frame)."""
    from roplay.perception.camera import quat_xyzw_to_mat

    mt = P.lidars[name].mount
    R = quat_xyzw_to_mat(mt.q)
    return LidarScan(name, 0.0, ((np.asarray(points_base) - np.array(mt.t)) @ R).astype(np.float32))


def test_watch_needs_confirming_sweeps_and_ignores_the_dock_target():
    base_z = 0.067
    person = np.c_[np.full(60, 0.55), np.linspace(-0.15, 0.15, 60), np.full(60, 0.3 - base_z)]
    w = ObstacleWatch(P, base_z)
    assert not w.update([_scan_of(person)], (1, 0), 0.0, 2.0).stop  # 0.15 m ahead, standing still: fine
    assert stopping_distance(0.3) > 0.15
    assert not w.update([_scan_of(person)], (1, 0), 0.3, 2.0).stop  # first sighting
    for _ in range(CONFIRM - 1):
        v = w.update([_scan_of(person)], (1, 0), 0.3, 2.0)
    assert v.stop and v.distance == pytest.approx(0.15, abs=0.01)
    for _ in range(CONFIRM):
        v = w.update([_scan_of(np.zeros((0, 3)))], (1, 0), 0.0, 2.0)
    assert not v.stop  # cleared
    # the table being docked at lies just past where the leg ends: no stop
    table = np.c_[np.full(300, 0.46), np.linspace(-0.5, 0.5, 300), np.full(300, 0.3 - base_z)]
    w = ObstacleWatch(P, base_z)
    for _ in range(3):
        v = w.update([_scan_of(table)], (1, 0), 0.1, 0.03)
    assert not v.stop


# ------------------------------------------------------------------------------- dock --

def _face(rng, dist, length, centre=0.0, angle=0.0, n=3000, noise=0.02):
    s = rng.uniform(-length / 2, length / 2, n) + centre
    r = dist + rng.normal(0, noise, n)
    nrm = np.array([math.cos(angle), math.sin(angle)])
    t = np.array([-nrm[1], nrm[0]])
    return r[:, None] * nrm + s[:, None] * t


def test_fit_edge_finds_the_table_next_to_a_bin():
    rng = np.random.default_rng(1)
    table = _face(rng, 0.8, 1.0, centre=0.05, angle=math.radians(2))
    binface = _face(rng, 0.825, 0.35, centre=0.05 + 0.5 + 0.175, angle=math.radians(2), n=1000)  # set back 2.5 cm
    f = fit_edge(np.vstack([table, binface]), table_length=1.0)
    assert f.distance == pytest.approx(0.8, abs=0.004)
    assert math.degrees(f.angle) == pytest.approx(2.0, abs=0.3)
    assert f.centre == pytest.approx(0.05, abs=0.03)  # flush neighbour: ends known to a bin
    alone = fit_edge(table, table_length=1.0)
    assert alone.centre == pytest.approx(0.05, abs=0.01) and alone.length == pytest.approx(1.0, abs=0.03)
    assert fit_edge(rng.uniform(-1, 1, (50, 2))) is None  # nothing straight there


def test_fit_edge_ignores_a_wall_behind_a_wire_shelf():
    """A wire shelf's front (thin truss bands: ~1500 points in 3 sweeps) with a solid wall 36 cm behind it (5x more):
    told where the face should be, the fit takes the shelf, and a face far from that is no face."""
    rng = np.random.default_rng(2)
    shelf = _face(rng, 0.46, 0.9, centre=0.0, angle=math.radians(1), n=1500)
    wall = _face(rng, 0.82, 1.9, centre=0.1, angle=math.radians(1), n=8000)
    pts = np.vstack([shelf, wall])
    assert fit_edge(pts, table_length=0.9).distance == pytest.approx(0.82, abs=0.01)  # unguided: the wall
    f = fit_edge(pts, table_length=0.9, expect_distance=0.50)
    assert f.distance == pytest.approx(0.46, abs=0.005) and f.centre == pytest.approx(0.0, abs=0.03)
    assert fit_edge(wall, table_length=0.9, expect_distance=0.50) is None


def test_dock_falls_back_to_navigation_when_it_sees_no_table():
    r = FakeRobot(P)
    res = scan_dock(r, 0.067, 0.46, 1.0, fallback=(0.4, 0.02, 0.01))
    assert not res.ok and "not seen" in res.notes[0] and "navigation" in res.notes[1]
    assert r.base == pytest.approx((0.4, 0.02, 0.01))


# ------------------------------------------------------------------------------- twin --

mujoco = pytest.importorskip("mujoco")
from roplay.sim.g2_model import G2_SRC  # noqa: E402

twin = pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")


def _robot(seed=0, start="counter"):
    from roplay.sim.robot import SimRobot

    return SimRobot(seed, "demo_booth", start=start)


@twin
@pytest.mark.parametrize("seed", [0, 4])
def test_scan_dock_lines_up_on_the_real_table(seed):
    """The booth's furniture is nudged a few cm / degrees from the venue file; docking by LiDAR
    lines up on where each table really is."""
    from roplay.sim.venue import stand_in_front

    r = _robot(seed)
    for st in ("drinks", "fries", "counter"):
        r.go_to_station(st)
        want = stand_in_front(r.venue.tables[r.venue.stations[st].table], r.venue.standoff)
        x, y, yaw = r.base_pose()
        c, s = math.cos(want.yaw), math.sin(want.yaw)
        normal, side = c * (x - want.x) + s * (y - want.y), -s * (x - want.x) + c * (y - want.y)
        assert abs(normal) < 0.012 and abs(side) < 0.04, (st, normal, side)
        assert abs(math.remainder(yaw - want.yaw, 2 * math.pi)) < math.radians(1.0), st
        assert r.entries("dock")[-1].data["ok"]
    assert not r.entries("bump") and not r.entries("obstacle_stop") and not r.health()


def _turned_round(r):
    """Back away from the counter, tuck, turn to face into the booth. Returns where a person
    0.75 m ahead would stand (a straight 0.45 m drive from here would run into them; the burgers
    table is ~0.55 m past the robot's front)."""
    from roplay.sim.view import TRAVEL

    r._creep(-r.venue.room_behind(r.venue.stations["counter"].stand))  # back away, then tuck
    r.move_joints(list(TRAVEL), list(TRAVEL.values()), vel=0.3)
    for _ in range(8):  # shifts turn at most 0.5 rad
        r.shift_base(0.0, 0.0, math.pi / 8)
    x, y, yaw = r.base_pose()
    return (x + 0.75 * math.cos(yaw), y + 0.75 * math.sin(yaw))


@twin
def test_base_stops_for_a_person_and_gives_up_if_they_stay():
    r = _robot()
    person = _turned_round(r)
    r.place_visitor(person)
    with pytest.raises(PathBlocked):
        r._creep(0.45)
    x, y, _ = r.base_pose()
    gap = math.dist((x, y), person) - 0.40 - 0.18  # robot front to the person's legs
    assert 0.02 < gap < 0.3, gap
    assert r.entries("obstacle_stop") and r.entries("blocked")
    assert not r.entries("bump") and not r.health()  # stopped, not faulted


@twin
def test_base_waits_for_a_person_to_step_aside_then_carries_on():
    r = _robot()
    person = _turned_round(r)
    start = r.base_pose()
    r.place_visitor(person, until=r.now() + 2.5)
    r._creep(0.45)
    assert r.entries("obstacle_stop") and not r.entries("blocked")
    assert math.dist(r.base_pose()[:2], start[:2]) == pytest.approx(0.45, abs=0.02)
    assert not r.entries("bump") and not r.health()


@twin
def test_a_goal_that_ends_in_a_table_stops_just_short_of_it():
    """Navigation goals can put the front edge right at a table (the planner sees a 0.40 m circle)
    and the stop error then pushes it in: the base drives up to it, keeps the margin, and stops."""
    r = _robot()
    _turned_round(r)
    x, y, yaw = start = r.base_pose()
    ts = np.arange(0.0, 2.0, 0.002)  # where the table starts straight ahead (venue geometry)
    face = ts[np.argmax(r.venue.clearance(x + ts * math.cos(yaw), y + ts * math.sin(yaw)) <= 0)]
    r._creep(face - 0.40 + 0.03)  # the front edge would end 3 cm inside the table
    assert r.entries("stopped_short") and not r.entries("blocked") and not r.entries("bump")
    moved = math.dist(r.base_pose()[:2], start[:2])
    assert face - 0.40 - 0.09 < moved < face - 0.40 - 0.02, (face, moved)
    assert not r.health()


# ----------------------------------------------------------------- arm posture for driving --

def test_carry_pose_is_relaxed_symmetric_and_inside_the_base():
    """Hands low in front of the hips, inside the 0.40 m base circle (so turning on the spot is
    safe), roll joints not wound up, the two arms mirror images, clear of the body."""
    from roplay.embodiment.profile import load_profile
    from roplay.runtime.navigation.posture import carry_pose
    from roplay.sim.venue import ROBOT_RADIUS

    p = load_profile("agibot_g2_omnipicker")
    c = carry_pose(p)
    assert not c.notes and c.reach <= ROBOT_RADIUS
    r, l_ = p.arms["right"].joints, p.arms["left"].joints
    for a in (r, l_):
        assert all(abs(c.q[j]) < 1.5 for j in a[2::2])  # roll joints (3rd, 5th, 7th)
    # mirror: same magnitudes joint by joint
    assert [round(abs(c.q[j]), 3) for j in r] == [round(abs(c.q[j]), 3) for j in l_]


def test_carry_pose_keeps_out_of_the_lidar_and_its_own_body_gap():
    """The pose the arms drive and tuck in: no arm part where the base's LiDAR obstacle filter
    would keep it (the base would stop on its own arm), and CARRY_SELF_GAP from the body in plain
    metres -- not the IK's scaled self gap, which loosens when ik.SELF_GAP does (23 -> 12 mm)."""
    import mujoco

    from roplay.motion.ik import ArmIK
    from roplay.motion.reach import reference_torso
    from roplay.perception.lidar import base_link_height, blocks_base
    from roplay.runtime.navigation.posture import CARRY_SELF_GAP, arm_points_base, carry_pose
    from roplay.sim.g2_model import load_model
    from roplay.sim.view import READY

    c = carry_pose(P)
    m = load_model().compile()
    d = mujoco.MjData(m)
    for j, v in {**READY, **reference_torso(P), **c.q}.items():
        if j in P.joints:
            d.qpos[m.jnt_qposadr[m.joint(j).id]] = v
    mujoco.mj_kinematics(m, d)
    assert not blocks_base(arm_points_base(m, P, d.qpos), base_link_height(m, P)).any()
    for arm in P.arms:
        ik = ArmIK(P, m, arm)
        ik.sync(d.qpos)
        assert ik.min_gap(scaled=False) >= CARRY_SELF_GAP


@twin
@pytest.mark.parametrize("seed", [0, 3])
def test_trips_fold_and_unfold_on_the_move_and_touch_nothing(seed):
    """Every station in turn: the arms come in while the base backs away (from where the fold is
    clear), go out while it rolls in to the table, and nothing is touched; the back-off is what
    the fold needs, not a fixed distance."""
    r = _robot(seed)
    reps = [r.go_to_station(st) for st in ("drinks", "fries", "trash", "counter", "burgers")]
    assert not r.entries("bump") and not r.health()
    tables = [rp for rp in reps if r.venue.stations[rp.station].table]
    assert all(rp.unfold_while_moving for rp in tables)
    folded = [rp for rp in reps if rp.back_m > 0]
    assert folded and all(rp.fold_while_moving for rp in folded)
    assert all(rp.back_m <= 0.5 for rp in reps)
    assert all(e.data["ok"] for e in r.entries("dock"))


@twin
def test_no_room_to_fold_is_refused_without_moving_the_arms(monkeypatch):
    """Backed against something with the hands over the table: the fold isn't clear anywhere it
    can back to, so nothing moves and go_to gets PathBlocked with the reason."""
    r = _robot()
    r.go_to_station("drinks")
    monkeypatch.setattr(trip, "_room_back", lambda r, pose: 0.0)  # a wall behind
    before = r.commanded_positions(r.profile.joints)
    with pytest.raises(PathBlocked, match="no room to bring the arms in"):
        r.go_to_station("fries")
    assert r.commanded_positions(r.profile.joints) == before and not r.health()


@twin
def test_arms_stay_out_for_a_short_clear_trip():
    """At the ready pose in open floor, a short trip with nothing within the arms' sweep keeps the
    arms where they are (no fold / unfold)."""
    from roplay.runtime.navigation import trip
    from roplay.runtime.navigation.posture import arm_reach
    from roplay.sim.view import READY
    from roplay.sim.venue import Pose2D

    from roplay.sim.robot import SimRobot
    from roplay.sim.venue import load_venue

    big = load_venue("demo_booth").model_copy(update={"size": (6.0, 6.0)})  # the booth in a bigger room
    r = SimRobot(0, big, start="counter")
    m, qpos = r.planning_state(r.base_pose())
    w = arm_reach(m, r.profile, qpos, READY) + trip.ARM_GAP
    v = r.venue
    pts = [(px, py) for px in np.arange(-v.size[0] / 2, v.size[0] / 2, 0.1)
           for py in np.arange(-v.size[1] / 2, v.size[1] / 2, 0.1)]
    open_ = [p for p in pts if float(v.clearance(*p)) >= w + 0.02]
    pair = next(((a, b) for a in open_ for b in open_ if 0.4 < math.dist(a, b) < 0.8), None)
    if pair is None:
        pytest.skip("no open floor wide enough for the arms in this booth")
    a, b = pair
    r.go_to_station("trash")  # arms in the carry pose
    yaw = math.atan2(b[1] - a[1], b[0] - a[0])
    r.move_base_to(a[0], a[1], yaw)
    r.move_joints(list(READY), list(READY.values()), 0.3)  # open floor: unfold here
    st = v.stations["trash"]
    v.stations["trash"] = st.model_copy(update={"stand": Pose2D(x=b[0], y=b[1], yaw=yaw)})
    n = len(r.entries("move_joints"))
    rep = r.go_to_station("trash")
    assert rep.posture == "kept" and len(r.entries("move_joints")) == n  # the arms never moved
    assert math.dist(r.base_pose()[:2], b) < 0.1 and not r.entries("bump") and not r.health()


@twin
def test_leaving_lifts_the_hand_over_a_tall_cup_instead_of_dragging_it():
    """A cup stands just behind the free hand (roplay-06's case: a 14.5 cm soda dragged off its
    feet as the base backed away with the hand at the ready pose). The backing sweep is checked
    too, so the hand goes straight up first, then the base backs away; the cup doesn't move."""
    import mujoco

    r = _robot(1)
    r.go_to_station("drinks")
    c = "soda_cup_0"
    tip = r.d.site("gripper_l_tip_inner_site").xpos.copy()
    _, _, yaw = r.base_pose()
    a = r.m.jnt_qposadr[r.m.body(c).jntadr[0]]
    z = float(r.d.body(c).xpos[2])
    r.d.qpos[a:a + 2] = tip[:2] - 0.13 * np.array([math.cos(yaw), math.sin(yaw)])  # between hand and robot
    r.d.qpos[a + 2] = z
    r.d.qvel[:] = 0
    mujoco.mj_forward(r.m, r.d)
    r.advance(0.5)
    p0 = r.d.body(c).xpos.copy()
    rep = r.go_to_station("fries")
    assert "arms: lift first" in rep.notes
    assert np.linalg.norm(r.d.body(c).xpos - p0) < 0.002 and not r.entries("bump") and not r.health()


@twin
def test_room_to_back_away_counts_from_a_docked_pose():
    """A pick's stance can step the base in past the stand spot, closer to the table than its
    radius (seed 23: 5 cm). Backing away from there still has room -- venue.room_behind says 0
    from such a pose, and every way out was refused ('no room to bring the arms in')."""
    from roplay.sim.venue import Pose2D

    r = _robot()
    st = r.venue.stations["burgers"].stand
    here = trip._ahead((st.x, st.y, st.yaw), 0.06)
    assert float(r.venue.clearance(here[0], here[1])) < trip._base_radius()
    assert r.venue.room_behind(Pose2D(x=here[0], y=here[1], yaw=here[2])) == 0.0
    assert trip._room_back(r, here) >= 0.3
