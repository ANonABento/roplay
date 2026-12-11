"""Scene layer (docs/vision_plan.md step 1): support surfaces and raised regions from one head look.

Real looks are checked against the tape-measured answer key (data/robot/snap_1130/truth.yaml; the
scene code never reads it). Twin looks check generality: random tables (height, distance, items),
rendered with the sensors' flaws, nothing about them given to the scene layer.
"""

import json
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
from roplay.sim.g2_model import G2_SRC  # noqa: E402

pytestmark = pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")

from roplay.perception.eyes.scene import HeadFrames, build_scene, load_head_frames  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data" / "robot"
# can's front face past the table's near edge, by tape (truth.yaml depth_vs_distance)
TAPE_FRONT = {"snap_1130": 0.08, "snap_1130_d30": 0.30, "snap_1130_d50": 0.50}
TAPE_TABLE = 0.76  # tape on carpet; the robot's floor is where its wheels sit (A0: depth said 0.775 read as the
#                   raw depth sensor; 0.767-0.768 read registered to colour, the profile's reading since 12-04)
CAN_W = 0.066


def _can(view):
    """The region that is the soda can (one can-sized thing on each snapshot table)."""
    c = [r for r in view.regions if 0.03 < r.size[0] < 0.09 and 0.05 < r.size[1] < 0.09
         and 0.10 < r.height < 0.14 and not r.structure]
    assert len(c) == 1, [(r.rid, r.size, r.height) for r in view.regions[:8]]
    return c[0]


def _front(view, r):
    """Front face: 5th percentile of x in the middle of the item's height (edge pixels drop out)."""
    h = view.work_surface.above(r.points)
    band = r.points[(h > 0.2 * r.height) & (h < 0.8 * r.height)]
    return float(np.percentile(band[:, 0], 5))


@pytest.fixture(scope="module")
def snaps():
    return {n: build_scene(load_head_frames(DATA / n)) for n in TAPE_FRONT if (DATA / n).exists()}


def test_table_height_and_level_against_tape(snaps):
    assert snaps
    for n, v in snaps.items():
        s = v.work_surface
        assert s is not None and s.label == "surface"
        assert s.height == pytest.approx(TAPE_TABLE, abs=0.012), n  # carpet: ~1.5 cm
        assert np.degrees(np.arccos(s.normal[2])) < 1.0, n
        assert v.reading["registered"] and not v.reading["twin"], v.reading


def test_near_edge_is_the_same_from_every_snapshot(snaps):
    edges = [v.work_surface.near_x for v in snaps.values()]
    assert max(edges) - min(edges) < 0.01  # the robot didn't move between them


def test_can_front_face_and_width_against_tape(snaps):
    for n, v in snaps.items():
        r = _can(v)
        assert _front(v, r) - v.work_surface.near_x == pytest.approx(TAPE_FRONT[n], abs=0.01), n
        assert r.size[1] == pytest.approx(CAN_W, abs=0.01), n
        assert r.box2d[2] > r.box2d[0] and r.box2d[3] > r.box2d[1]  # a prompt box for the segmenter


def test_no_tall_thin_region_at_the_hands(snaps):
    """The hands rest on the table in these looks with no finger reading saved: the swept fingers
    must not come out as raised regions (they did with the twin render: ~23 cm tall slivers)."""
    from roplay.perception.eyes.scene import _Robot

    R = _Robot.get()
    for v in snaps.values():
        sf = R.self_filter
        assert set(sf.unknown_joints(v.frames.joints)) == {"idx31_gripper_l_inner_joint1", "idx71_gripper_r_inner_joint1"}
        sf.mask(np.zeros((1, 3)), v.frames.joints)  # FK at the look's joints
        tips = [sf.d.xpos[R.m.body(f"gripper_{s}_base_link").id].copy() for s in "lr"]
        for r in v.regions:
            if r.touches_robot >= 0.5:
                continue
            for tp in tips:
                assert np.hypot(*(r.centre[:2] - tp[:2])) > 0.06 or r.height < 0.05, (v.frames.name, r.rid, r.centre)


EYES = ["cube_20261204_100515", "cube_20261204_100739"]  # 12-04 looks the eyes saved on the robot


@pytest.mark.parametrize("look", EYES)
def test_robot_parts_are_never_candidates(look):
    """12-04: a ~10 cm tall sliver by the right wrist camera's bracket (6-7 cm from the URDF's camera link)
    and a 0.9 x 0.8 x 14.9 cm one by the left wrist passed the touches-robot test and became 'the
    smallest / tallest / nearest one'. Small regions by a wrist or gripper are the robot's own now."""
    if not (DATA / "eyes" / look).exists():
        pytest.skip("look not here")
    v = build_scene(load_head_frames(DATA / "eyes" / look))
    for r in v.regions:
        if r.candidate and len(r.points) < 150:
            assert r.robot_dist >= 0.08, (r.rid, r.centre, r.size, r.robot_dist)
        if np.hypot(r.centre[0] - 0.75, r.centre[1] + 0.35) < 0.04 and r.height > 0.08:  # the bracket's spot
            assert not r.candidate or r.touches_robot >= 0.5, (r.rid, r.centre, r.height, r.robot_dist)


@pytest.mark.parametrize("look", EYES)
def test_prompt_boxes_hug_their_region(look):
    """A region's prompt box is its points' 1-99 % box in the colour image, and one region is one
    piece in 3-D: 3 bracket points 26 cm over the cube made its box 2.6x the cube (12-04)."""
    from roplay.perception.camera import project
    from roplay.perception.eyes.scene import _Robot

    if not (DATA / "eyes" / look).exists():
        pytest.skip("look not here")
    v = build_scene(load_head_frames(DATA / "eyes" / look))
    cc = _Robot.get().P.cameras["head_color"]
    for r in v.regions:
        if r.structure or len(r.points) < 200:
            continue
        uv = project(r.points, v.T_color, cc.intrinsics, cc.distortion)[0]
        a, b = np.percentile(uv, [2, 98], axis=0)
        robust = (b[0] - a[0] + 1) * (b[1] - a[1] + 1)
        box = (r.box2d[2] - r.box2d[0] + 1) * (r.box2d[3] - r.box2d[1] + 1)
        assert box < 1.3 * robust, (r.rid, r.box2d, a, b)
        assert np.ptp(r.points[:, 2]) < r.height + 0.03, (r.rid, np.ptp(r.points[:, 2]), r.height)


def test_self_filter_any_end_effector_from_the_model():
    """A made-up robot: one driven finger joint with a mimic follower (a URDF <mimic>), no reading.
    Points on the follower finger at any opening are robot; a point beside the fingers is not."""
    from roplay.perception.eyes.self_filter import SelfFilter

    xml = """<mujoco><compiler angle="radian"/><worldbody><body name="hand" pos="0 0 1">
      <geom type="box" size="0.03 0.03 0.02"/>
      <body name="f1" pos="0 0.02 -0.02"><joint name="drive" type="hinge" axis="1 0 0" range="0 0.8"/>
        <geom type="box" size="0.005 0.005 0.05" pos="0 0 -0.05"/></body>
      <body name="f2" pos="0 -0.02 -0.02"><joint name="mimic" type="hinge" axis="1 0 0" range="-0.8 0"/>
        <geom type="box" size="0.005 0.005 0.05" pos="0 0 -0.05"/></body>
    </body></worldbody>
    <equality><joint joint1="mimic" joint2="drive" polycoef="0 -1 0 0 0"/></equality>
    <actuator><position joint="drive"/></actuator></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    sf = SelfFilter(m)
    assert sf.unknown_joints({}) == ["drive"]
    for a in (0.0, 0.4, 0.8):  # the follower finger's tip, opened by a (mirror of the driver)
        tip = np.array([0, -0.02 - 0.09 * np.sin(a), 1 - 0.02 - 0.09 * np.cos(a)])
        assert sf.mask(tip[None], {})[0], a
    assert not sf.mask(np.array([[0.0, 0.0, 0.80]]), {})[0]  # below the fingers: not robot
    # with a reading it's exact: the closed finger's tip is robot, the open one's place is not
    closed_tip = np.array([[0, -0.02, 1 - 0.11]])
    open_tip = np.array([[0, -0.02 - 0.09 * np.sin(0.8), 1 - 0.02 - 0.09 * np.cos(0.8)]])
    assert sf.mask(closed_tip, {"drive": 0.0})[0] and not sf.mask(open_tip, {"drive": 0.0})[0]


def test_twin_open_fingers_with_no_reading_are_cut_out():
    """Twin: the hands over an empty table, fingers really opened by the gripper (physics), and the
    look given no finger reading. Nothing at the hands may come out as a raised region."""
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import BinMeas, TableMeas, TabletopMeas, to_scene

    joints = json.loads((DATA / "snap_1130" / "pose_tf.json").read_text())["joints"]
    start = {k: v for k, v in joints.items() if "_arm_" in k or "_body_" in k or "_head_" in k}
    meas = TabletopMeas(table=TableMeas(near_x=0.70, height=0.76, depth=0.8, length=1.6),
                        bin=BinMeas(x=1.2, y=-0.5, size=(0.3, 0.2, 0.1), z=0.76))
    r = SimRobot(scene=to_scene(meas), start_joints=start, sensor_noise=True)
    for ee in r.profile.end_effectors:
        r.command_end_effector(ee, [r.profile.end_effectors[ee].open_command * 0.8])
    r.wait(1.0)
    names = [n for n in r.profile.joints if "gripper" not in n]
    allj = dict(zip(names, r.joint_positions(names), strict=True))
    v = build_scene(HeadFrames(r.camera_frame("head_color").image, [r.camera_frame("head_depth").image], allj, "open"))
    things = [x for x in v.regions if not x.structure and x.height > 0.03 and abs(x.centre[1] - (-0.5)) > 0.2]
    assert not things, [(x.rid, x.centre, x.size, x.height) for x in things]


def test_the_wall_beside_the_table_is_structure_not_a_candidate(snaps):
    v = snaps["snap_1130"]
    big = v.regions[0]
    assert big.structure and big.height > 0.4


def test_scene_map_marks_the_can_filled_and_air_empty(snaps):
    v = snaps["snap_1130"]
    r = _can(v)
    assert v.map.is_occupied(r.points[:50]).mean() > 0.9
    air = r.centre + np.array([0, 0, 0.30])
    assert not v.map.is_occupied(air[None])[0]
    boxes = v.map.obstacles_for_twin(explained=r.points)
    assert boxes and all(np.all(h > 0) for _, h in boxes)


# --- twin: random tables, nothing about them given ------------------------------------------------
def _twin_look(seed):
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import random_tabletop, to_scene
    from roplay.sim.view import TRAVEL

    joints = json.loads((DATA / "snap_1130" / "pose_tf.json").read_text())["joints"]
    # the look pose: the real torso and head, arms tucked (hands out of the work area; the
    # snapshot's own arms lie where these random tables are and would knock items over)
    start = {k: v for k, v in joints.items() if "_body_" in k or "_head_" in k}
    start.update({k: v for k, v in TRAVEL.items() if "_arm_" in k})
    meas = random_tabletop(seed)
    r = SimRobot(scene=to_scene(meas, seed), start_joints=start, sensor_noise=True)
    c, d = r.camera_frame("head_color"), r.camera_frame("head_depth")
    names = list(r.profile.joints)
    allj = dict(zip(names, r.joint_positions(names), strict=True))
    return meas, HeadFrames(c.image, [d.image], allj, f"twin_{seed}")


@pytest.mark.parametrize("seed", range(8))
def test_twin_random_table_items_are_regions_and_nothing_else(seed):
    meas, frames = _twin_look(seed)
    v = build_scene(frames)
    s = v.work_surface
    assert s.height == pytest.approx(meas.table.height, abs=0.01)
    cands = [r for r in v.regions if not r.structure and r.touches_robot < 0.5]
    # every item lies inside a region (the look pose keeps the hands clear of the table)
    for it in meas.items:
        hit = [r for r in cands if r.lo[0] - 0.02 <= it.x <= r.hi[0] + 0.03 and r.lo[1] - 0.02 <= it.y <= r.hi[1] + 0.02]
        assert hit, (it.name, it.x, it.y)
    # every candidate is an item or the bin (no phantoms)
    b = meas.bin
    for r in cands:
        c = r.centre
        near_item = any(np.hypot(c[0] - it.x, c[1] - it.y) < 0.08 for it in meas.items)
        in_bin = abs(c[0] - b.x) < b.size[0] / 2 + 0.05 and abs(c[1] - b.y) < b.size[1] / 2 + 0.05
        assert near_item or in_bin, (r.rid, c, r.size, r.height)


def test_a_side_looks_geometry_only_scene_keeps_what_the_obstacles_use():
    """12-11: a side look's scene (eyes/sweep.py) skips regions, the work surface and the voxel map (about a third
    of it) -- the cloud, its pixels, the surfaces (the floor plane: _above_floor) and the camera stay the same."""
    fr = load_head_frames(DATA / "snap_1130")
    full, geo = build_scene(fr), build_scene(fr, geometry_only=True)
    assert np.array_equal(full.cloud, geo.cloud) and np.array_equal(full.pixels, geo.pixels)
    assert [(s.label, round(s.height, 6)) for s in full.surfaces] == [(s.label, round(s.height, 6)) for s in geo.surfaces]
    assert np.allclose(np.asarray(full.depth_cam.T), np.asarray(geo.depth_cam.T))
    assert full.regions and geo.regions == [] and "regions" not in geo.timings and geo.work is None
