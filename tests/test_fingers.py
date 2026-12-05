"""The finger fit (roplay/motion/fingers.py): the OmniPicker's fingers splay into a V when open, so the
opening and how deep an item goes between them are chosen together from the model's finger faces.
Review 2026-12-03: an "item + 15 mm" pre-shape at the plan's 30 mm-deep top grip put a finger root on
a cube's top edge (real 12:59: hand 8 mm high, 92.7 mm stall on a 75 mm cube)."""

import math

import mujoco
import numpy as np
import pytest

from roplay.embodiment import make_end_effector
from roplay.embodiment.profile import load_profile
from roplay.robot.fake import FakeRobot

PROFILE = load_profile("agibot_g2_omnipicker")
CUBE = 0.0805  # m: the eyes' 12:43 cube (really 75 mm)
TOP_DOWN = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])  # TCP axes (columns): z down


@pytest.fixture(scope="module")
def twin():
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import BinMeas, ItemMeas, TableMeas, TabletopMeas, to_scene

    meas = TabletopMeas(table=TableMeas(near_x=0.46, height=0.76), bin=BinMeas(x=0.66, y=-0.55, size=(0.25, 0.2, 0.15), z=0.76),
                        items=[ItemMeas(name="cube_0", kind="thing", shape="box", dims=[CUBE, CUBE, 0.0746], x=0.64,
                                        y=-0.12, yaw=0.0, mass=0.1)])
    return SimRobot(scene=to_scene(meas), sensor_noise=False)


@pytest.fixture(scope="module")
def fp(twin):
    from roplay.motion.fingers import finger_profile

    return finger_profile(twin.m, twin.profile, "right")


def _cube_pts(depth_below_top: float, width: float = CUBE, h: float = 0.0746):
    from roplay.motion.fingers import item_points

    g = np.array([0.0, 0.0, h / 2 - depth_below_top])  # the TCP target, top-down, this far below the top
    return (item_points(np.zeros(3), (width, width, h), 0.0) - g) @ TOP_DOWN


def test_the_open_fingers_are_a_v_as_the_review_measured(fp):
    # 95 mm reading: tip gap ~103, 20 mm in ~87, 30 mm in ~80 (= the cube) -- and nearly parallel when narrow
    assert fp.gap(0.095, 0.003) == pytest.approx(0.100, abs=0.005)  # (3 mm in: both tips there)
    assert fp.gap(0.095, 0.020) == pytest.approx(0.087, abs=0.003)
    assert fp.gap(0.095, 0.030) == pytest.approx(0.081, abs=0.003)
    assert fp.gap(0.060, 0.003) - fp.gap(0.060, 0.030) < fp.gap(0.095, 0.003) - fp.gap(0.095, 0.030) - 0.008


def test_fit_never_lands_a_finger_root_on_the_cube_edge(fp):
    from roplay.motion.fingers import fit_grip

    side = 0.005
    pts = _cube_pts(0.0295)  # the 12:43 plan: top grip 29.5 mm below the top
    f, why = fit_grip(fp, pts, side)
    assert f is not None, why
    # backed out of the hand until the pads (not the roots) meet the cube first, and still on it
    assert f.back_m > 0.0
    assert f.engage_m >= 0.008
    assert fp.tip_z(f.stall_m) - fp.pad_len - 0.002 <= f.contact_z <= fp.tip_z(f.stall_m)
    # every finger face clears the cube by the side margin at the opening, at every depth it reaches
    from roplay.motion.fingers import _item_bands

    ip, ineg = _item_bands(fp, pts + np.array([0.0, 0.0, f.back_m]))
    p, n = fp.faces(f.open_m)
    there = np.isfinite(ip) & np.isfinite(p) & np.isfinite(n)
    assert (p[there] - ip[there]).min() >= side - 1e-6 and (n[there] - ineg[there]).min() >= side - 1e-6
    # the old opening (item + 15 mm) at the old depth: the faces 30 mm in are inside the cube
    pp, nn = fp.faces(CUBE + 0.015)
    k = int(np.argmin(np.abs(fp.z + 0.0295)))
    assert pp[k] + nn[k] < CUBE


def test_a_looser_position_needs_a_wider_opening_or_a_closer_look(fp):
    from roplay.motion.fingers import fit_grip, side_clearance

    pts = _cube_pts(0.0295)
    tight, _ = fit_grip(fp, pts, side_clearance(PROFILE, None))
    loose, _ = fit_grip(fp, pts, side_clearance(PROFILE, 0.005))
    assert side_clearance(PROFILE, 0.008) == pytest.approx(0.016)
    assert loose is not None and loose.open_m > tight.open_m
    none, why = fit_grip(fp, _cube_pts(0.0295, width=0.11), side_clearance(PROFILE, 0.008))
    assert none is None, why  # a 110 mm box can't have 16 mm a side in a 120 mm gripper


def test_planner_drops_or_moves_grips_by_the_fit_and_says_need_a_closer_look(twin):
    from roplay.motion.stance import GrabPlanner, pick_options

    gp = GrabPlanner(twin.profile, twin.m, allow_base=False, allow_torso=False, arms=["right"])
    c = np.array([0.55, -0.12, 0.10])
    opts = pick_options(c, 0.0746, 0.0, (CUBE, CUBE))
    for o in opts:
        o.arm, o.width = "right", CUBE
    before = {o.name: np.asarray(o.waypoints[1].pos, float).copy() for o in opts}
    kept, why = gp.fit_fingers(opts, c, (CUBE, CUBE, 0.0746), 0.0)
    assert kept and all(o.open_m is not None and o.stall_m is not None for o in kept)
    for o in kept:  # moved back along the approach by exactly back_m, nothing else
        a = o.rotation()[:, 2]
        assert np.allclose(before[o.name] - o.back_m * a, o.waypoints[1].pos, atol=1e-9)
    # 3 cm sigma: no grip can keep 6 cm a side off an 80 mm cube; the widest fit that does is taken
    opts2 = pick_options(c, 0.0746, 0.0, (CUBE, CUBE))
    for o in opts2:
        o.arm, o.width = "right", CUBE
    kept2, why2 = gp.fit_fingers(opts2, c, (CUBE, CUBE, 0.0746), 0.0, 0.03)
    assert kept2, why2
    # 14 mm sigma (robot day 12-05, a good box fit): 2 sigma doesn't fit the 120 mm opening; the widest that does is used
    opts3 = pick_options(c, 0.0746, 0.0, (CUBE, CUBE))
    for o in opts3:
        o.arm, o.width = "right", CUBE
    kept3, why3 = gp.fit_fingers(opts3, c, (CUBE, CUBE, 0.0746), 0.0, 0.0141)
    assert kept3, why3
    assert all(o.open_m is not None for o in kept3)


def test_ghost_finger_roots_keep_the_touch_gap(twin):
    from roplay.motion.clearance import ghost_gripper

    parts = ghost_gripper(twin.profile, twin.m, "right", 0.10)
    roots = [p for p in parts if p.name.endswith(":root")]
    pads = [p for p in parts if p.pad]
    assert len(roots) == 2 and len(pads) == 2
    for p in pads:  # the pads are the distal 15 mm only
        z = (p.vert @ p.rot.T + p.pos)[:, 2]
        assert np.ptp(z) == pytest.approx(0.015, abs=0.002)


def test_step_close_starts_just_inside_the_predicted_stall():
    r = FakeRobot(PROFILE)
    g = make_end_effector(r, "right_tool")
    g.open_to(0.11)
    r.place_object_between_fingers("right_tool", 0.060)
    g.grasp(0.066, expect_m=0.061)  # the reading the pads stall at is narrower than the item's width
    assert g.steps[0][0] == pytest.approx(0.059)
    assert g.is_holding()
    g.open_to(0.11)
    g.grasp(0.066, width_std=0.006)  # floor: width - max(12 mm, 3 sigma)
    r.place_object_between_fingers("right_tool", None)
    g.open_to(0.11)
    g.grasp(0.066, width_std=0.006)
    assert g.steps[-1][0] == pytest.approx(0.066 - 0.018)


def test_pre_shape_goes_to_the_verified_opening():
    r = FakeRobot(PROFILE)
    g = make_end_effector(r, "right_tool")
    g.open_to(0.118)
    g.pre_shape(0.0805, open_m=0.1025)
    assert g.width() == pytest.approx(0.1025, abs=1e-4)
    g.pre_shape(0.0805, open_m=0.11)  # never widens
    assert g.width() == pytest.approx(0.1025, abs=1e-4)


def test_centre_offset_hook_defaults_to_zero():
    from roplay.motion.fingers import centre_offset, reading_offset

    assert centre_offset(PROFILE, 0.095) == 0.0
    assert reading_offset(PROFILE, real=False) == 0.0
    assert not math.isnan(reading_offset(PROFILE, real=True))


def test_seen_voxels_the_robot_reaches_into_are_the_robot():
    from roplay.perception.eyes.obstacles import _seen_boxes

    rng = np.random.default_rng(0)
    wall = np.c_[np.full(400, 1.0), rng.uniform(-0.2, 0.2, 400), rng.uniform(0.8, 1.2, 400)]
    near_hand = np.c_[rng.uniform(0.74, 0.82, 60), rng.uniform(0.33, 0.41, 60), rng.uniform(0.93, 1.01, 60)]
    hand = np.c_[rng.uniform(0.70, 0.78, 200), rng.uniform(0.30, 0.36, 200), rng.uniform(0.94, 0.98, 200)]
    Q = np.r_[wall, near_hand]
    def covers(boxes, p):
        return any(np.all(np.abs(np.array(p) - [b.x, b.y, b.z]) <= np.array(b.size) / 2 + 1e-9) for b in boxes)
    before = _seen_boxes(Q, 3)  # 3 voxels to a block: 9 cm
    after = _seen_boxes(Q, 3, robot=hand)
    assert covers(before, (0.76, 0.34, 0.96)) and not covers(after, (0.76, 0.34, 0.96))
    assert covers(after, (1.0, 0.0, 1.0))  # the wall stays
