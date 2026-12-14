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
    before = _seen_boxes(Q, 0.08)
    after = _seen_boxes(Q, 0.08, robot=hand)
    assert covers(before, (0.76, 0.34, 0.96)) and not covers(after, (0.76, 0.34, 0.96))
    assert covers(after, (1.0, 0.0, 1.0))  # the wall stays


def test_seen_boxes_robot_cut_by_tree_and_by_parts_is_the_same_cut():
    """12-11: the robot cut finds the robot's points by a filled cell with ball queries on each look's kept tree
    (and takes the looks' robots as a list, not stacked): the same boxes as the pass over every point."""
    from scipy.spatial import cKDTree

    from roplay.perception.eyes.obstacles import _seen_boxes

    rng = np.random.default_rng(1)
    for trial in range(6):
        blobs = rng.uniform([0.4, -0.4, 0.8], [0.9, 0.4, 1.1], (6, 3))
        Q = np.concatenate([b + rng.uniform(-0.06, 0.06, (800, 3)) for b in blobs])  # six dense things
        robots = [np.concatenate([blobs[k % 6] + [0.07, 0, 0] + rng.uniform(-0.04, 0.04, (3000, 3)),  # by one of them
                                  rng.uniform([0.0, -0.8, 0.5], [1.2, 0.8, 1.5], (20000, 3))])  # and all over
                  for k in range(3)]
        for res, plane in ((0.03, 0.78), (0.03 * 1.4 ** 3, None), (0.05, 0.9)):
            stacked = _seen_boxes(Q, res, plane=plane, robot=np.concatenate(robots))
            parts = _seen_boxes(Q, res, plane=plane, robot=robots)
            treed = _seen_boxes(Q, res, plane=plane, robot=robots, trees=[cKDTree(r) for r in robots])
            mixed = _seen_boxes(Q, res, plane=plane, robot=robots, trees=[None, cKDTree(robots[1])])
            none = _seen_boxes(Q, res, plane=plane)
            dump = lambda bs: [b.model_dump() for b in bs]  # noqa: E731
            assert dump(stacked) == dump(parts) == dump(treed) == dump(mixed) and dump(none) != dump(stacked)


# --- the fast scan is the old one-reading-at-a-time scan, to the last bit (rehearsal speed 12-05) ------
def _old_bands(fp, pts_tcp, centre_off=0.0):
    from roplay.motion.fingers import DILATE, Z_STEP

    P = pts_tcp[np.abs(pts_tcp[:, 0]) <= fp.x_half + 0.002]
    k = np.round((P[:, 2] - fp.z[0]) / Z_STEP).astype(int)
    ok = (k >= 0) & (k < len(fp.z))
    ip = np.full(len(fp.z), -np.inf)
    ineg = np.full(len(fp.z), -np.inf)
    np.maximum.at(ip, k[ok], P[ok, 1] - centre_off)
    np.maximum.at(ineg, k[ok], -(P[ok, 1] - centre_off))
    beyond = P[:, 2] > fp.z[-1]
    if beyond.any():
        ip[-1] = max(ip[-1], float((P[beyond, 1] - centre_off).max()))
        ineg[-1] = max(ineg[-1], float((-(P[beyond, 1] - centre_off)).max()))
    d = DILATE
    ip = np.max(np.stack([np.roll(np.pad(ip, d, constant_values=-np.inf), s)[d:-d] for s in range(-d, d + 1)]), axis=0)
    ineg = np.max(np.stack([np.roll(np.pad(ineg, d, constant_values=-np.inf), s)[d:-d] for s in range(-d, d + 1)]), axis=0)
    return ip, ineg


def _old_fit_at(fp, ip, ineg, side, max_open):
    from roplay.motion.fingers import EDGE_ZONE, WIDE_TOL, Z_STEP

    present = np.isfinite(ip) & np.isfinite(ineg)
    if not present.any():
        return None, "the item isn't between the fingers"
    opening, best_slack = None, -np.inf
    for r in fp.readings:
        if r > max_open + 1e-9:
            break
        p, n = fp.faces(r)
        sp = np.where(present & np.isfinite(p), p - ip, np.inf)
        sn = np.where(present & np.isfinite(n), n - ineg, np.inf)
        slack = float(min(sp.min(), sn.min()))
        best_slack = max(best_slack, slack)
        if slack >= side:
            opening = float(r)
            break
    if opening is None:
        return None, f"no opening up to {max_open * 1e3:.0f} mm clears it by {side * 1e3:.0f} mm a side (best {best_slack * 1e3:.1f} mm)"
    tip0 = fp.tip_z(opening)
    straddle = float((present & (fp.z >= tip0 - fp.pad_len) & (fp.z <= tip0 + Z_STEP)).sum() * Z_STEP)
    if straddle < fp.pad_min_engage - 1e-9:
        return None, f"open {opening * 1e3:.0f} mm, only {straddle * 1e3:.0f} mm of pad beside it"
    prev = None
    for r in np.arange(opening, -1e-9, -0.0005):
        p, n = fp.faces(r)
        both = present & np.isfinite(p) & np.isfinite(n)
        if not both.any():
            continue
        s = np.where(both, (p + n) - (ip + ineg), np.inf)
        if float(s.min()) <= 0.0:
            r_c = float(r) if prev is None else float(r + 0.0005 * (-s.min()) / max(1e-9, prev - s.min()))
            k = int(np.argmin(s))
            tip = fp.tip_z(r_c)
            pad = (fp.z >= tip - fp.pad_len) & (fp.z <= tip + Z_STEP)
            pad_s = float(np.where(pad, s, np.inf).min())
            engage = float((pad & present).sum() * Z_STEP)
            on_pad = pad_s <= float(s.min()) + fp.pad_tol
            z_near = float(fp.z[np.argmax(present)])
            edge = float(fp.z[k]) <= z_near + EDGE_ZONE
            w = np.where(present, ip + ineg, -np.inf)
            narrow = float(w[k]) < float(w.max()) - WIDE_TOL
            return dict(open_m=opening, stall_m=r_c, contact_z=float(fp.z[k]), engage_m=engage,
                        slack_m=None, on_pad=on_pad, edge=edge, narrow=narrow), ""
        prev = float(s.min())
    return None, "the fingers would close without touching it"


def test_fast_fit_is_bit_identical_to_the_one_reading_at_a_time_scan(fp):
    from roplay.motion.fingers import BACK_MAX, BACK_STEP, _fit_at, _item_bands, fit_grip, item_points

    rng = np.random.default_rng(5)
    n_fit = 0
    for case in range(60):
        w, h = rng.uniform(0.02, 0.12), rng.uniform(0.02, 0.2)
        yaw = None if case % 4 == 0 else float(rng.uniform(-np.pi, np.pi))
        depth = rng.uniform(0.0, 0.06)
        R = TOP_DOWN if case % 2 else np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # top / side
        ctr = np.array([rng.normal(0, 0.004), rng.normal(0, 0.004), h / 2 - depth])
        pts = (item_points(np.zeros(3), (w, w * rng.uniform(0.6, 1.4), h), yaw) - ctr) @ R
        side = float(rng.uniform(0.003, 0.02))
        max_open = None if case % 3 else float(rng.uniform(0.05, 0.12))
        mo = fp.spec.max_width_m if max_open is None else max_open
        bands = {}
        for back in np.arange(0.0, BACK_MAX + 1e-9, BACK_STEP):
            a = _old_bands(fp, pts + np.array([0.0, 0.0, back]))
            b = _item_bands(fp, pts, 0.0, back)
            assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
            assert _old_fit_at(fp, *a, side, mo) == _fit_at(fp, *b, side, mo)
        for s in (side, 0.005):
            f, why = fit_grip(fp, pts, s, max_open, bands=bands)
            g, why2 = fit_grip(fp, pts, s, max_open)
            assert (f, why) == (g, why2)
            n_fit += f is not None
    assert n_fit > 10  # the cases do reach fits (not only refusals)


# --- the hold line: a round item is never planned with its widest in front of the fingertips (twin 12-11) ------
SIDE_IN = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # TCP axes: approach along world +x


def _can_side(r=0.0355, h=0.119, tilt_deg=10.0, up=0.034):
    """Points of the 12-11 can (the eyes' 71 mm) in the TCP frame of a side grip `up` m above its centre, the hand
    tilted down tilt_deg: the planner's l:side10@-20^34, the grip that held its centre 23 mm in front of the tips."""
    from roplay.motion.fingers import item_points

    t = math.radians(tilt_deg)
    a = np.array([math.cos(t), 0.0, -math.sin(t)])  # approach
    f = np.array([0.0, 1.0, 0.0])
    R = np.stack([np.cross(f, a), f, a], axis=1)
    return (item_points(np.zeros(3), (2 * r, 2 * r, h), None) - np.array([0.0, 0.0, up])) @ R


def _widest_behind_tips(fp, pts, f):
    s = pts[np.abs(pts[:, 0]) <= 0.004]
    zc = float(np.median(s[np.abs(s[:, 1]) > np.abs(s[:, 1]).max() - 0.001][:, 2]))
    return fp.tip_z(f.stall_m) - (zc + f.back_m)


def test_a_round_item_is_never_held_in_front_of_the_fingertips(fp):
    """Twin 12-11: the eyes' +-18 mm on a can asked 29 mm of side clearance, the fit backed the can 30 mm out of the
    hand to find it, and the fingers closed on its near half with its centre 23 mm in front of the tips (contact
    normals 28-35 deg off the closing axis against a 23 deg friction cone): every side grip "slipped out at the
    lift". The hold line refuses that and takes the item deeper with less clearance instead."""
    from roplay.motion.fingers import fit_grip

    pts = _can_side()
    hold, fp.hold_depth = fp.hold_depth, 0.0
    try:
        old, _ = fit_grip(fp, pts, 0.0287)  # (before 12-11: what the rehearsal ran)
    finally:
        fp.hold_depth = hold
    assert old is not None and _widest_behind_tips(fp, pts, old) < -0.015  # widest ~20 mm in front of the tips
    assert hold == pytest.approx(0.025)
    f, why = fit_grip(fp, pts, 0.0287)
    assert f is None and "in front of where the fingers hold" in why
    bands = {}
    for side in np.linspace(0.0287, 0.005, 7):  # the planner's relaxation (stance._fit_at)
        f, why = fit_grip(fp, pts, float(side), bands=bands)
        if f is not None:
            break
    assert f is not None, why
    assert f.back_m < 0.0  # pushed into the hand, not backed out
    assert _widest_behind_tips(fp, pts, f) >= hold - 0.007  # the centre on the pads' hold line (d - sqrt(r x 1 mm))


def test_the_hold_line_leaves_flat_faces_alone(fp):
    """Boxes face-on are as wide on the hold line as in front of it: every fit is the one before the hold line."""
    from roplay.motion.fingers import fit_grip, item_points

    rng = np.random.default_rng(3)
    hold = fp.hold_depth
    try:
        for case in range(40):
            w, h = rng.uniform(0.03, 0.10), rng.uniform(0.03, 0.2)
            R = TOP_DOWN if case % 2 else SIDE_IN
            ctr = np.array([rng.normal(0, 0.004), rng.normal(0, 0.004), h / 2 - rng.uniform(0.0, 0.06)])
            pts = (item_points(np.zeros(3), (w, w * rng.uniform(0.6, 1.4), h), 0.0) - ctr) @ R
            side = float(rng.uniform(0.005, 0.03))
            fp.hold_depth = 0.0
            a = fit_grip(fp, pts, side)
            fp.hold_depth = hold
            assert fit_grip(fp, pts, side) == a
    finally:
        fp.hold_depth = hold


def test_a_grasp_the_floor_holds_back_keeps_its_hold_line_shortfall(fp):
    """12-12 scorecard: a 40-46 mm ball on the table. The gripper's gap to the table backs every grasp 18-34 mm out
    (back_min), so no depth puts the ball's widest 25 mm behind the tips; the hold line refused every side and top
    grip and the ball (11/18 before) went to 5/18. Such a grasp is kept at the deepest the floor allows, with its
    shortfall (out_front_m, ranked like backing out); with no floor in the way the hold line is as before."""
    from roplay.motion.fingers import fit_grip, item_points

    d = 0.046
    pts = item_points(np.zeros(3), (d, d, d), 0.0, roundness=(1.0, 1.0)) @ TOP_DOWN  # a ball, top grip at its centre
    hold = fp.hold_depth
    assert hold > 0.0
    f, why = fit_grip(fp, pts, 0.005, back_min=0.018)
    assert f is not None, why
    assert f.back_m >= 0.018 - 1e-9 and f.out_front_m > 0.001  # short of the line, and says by how much
    fp.hold_depth = 0.0
    try:
        f0, _ = fit_grip(fp, pts, 0.005, back_min=0.018)
    finally:
        fp.hold_depth = hold
    assert f0 is not None and f0.back_m == f.back_m and f0.out_front_m == 0.0  # the same depth as with no hold line
    # no floor in the way: a grasp that misses the line is never kept short of it (pushed in, or refused)
    g, _ = fit_grip(fp, pts, 0.005)
    assert g is None or g.out_front_m == 0.0
