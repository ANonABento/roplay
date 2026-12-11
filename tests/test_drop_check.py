"""The drop check: two head depth frames of the twin (before the pick, after the drop) say where the item went."""

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from roplay.perception.drop_check import DropCheck, Frame

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "data" / "robot" / "a4" / "demo_table.yaml"
START = ROOT / "data" / "robot" / "a4" / "voice_1533" / "start_joints.json"


@pytest.fixture(scope="module")
def twin():
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import load, to_scene

    meas = load(SCENE)
    joints = json.loads(START.read_text())
    return meas, joints, SimRobot, to_scene


def _frame(r) -> Frame:
    names = list(r.profile.joints)
    return Frame(np.asarray(r.camera_frame("head_depth").image).copy(), dict(zip(names, r.joint_positions(names))))


def _move(r, item: str, xyz):
    """Put the item somewhere (a free body: its qpos) and let it settle."""
    j = next(k for k in range(r.m.njnt) if r.m.jnt_bodyid[k] == r.m.body(item).id)
    a = int(r.m.jnt_qposadr[j])
    r.d.qpos[a:a + 3] = xyz
    r.d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
    r.d.qvel[int(r.m.jnt_dofadr[j]):int(r.m.jnt_dofadr[j]) + 6] = 0
    mujoco.mj_forward(r.m, r.d)
    r.advance(1.0)


@pytest.mark.parametrize("where", ["bin", "spot", "table", "floor"])
def test_two_frames_say_where_the_item_went(twin, where):
    meas, joints, SimRobot, to_scene = twin
    r = SimRobot(scene=to_scene(meas), start_joints=joints, sensor_noise=False)
    dc = DropCheck(r.profile)
    item = "can_0"
    spot = r.d.body(item).xpos[:2].copy()
    before = _frame(r)
    b, t = meas.bin, meas.table
    if where == "bin":
        _move(r, item, [b.x, b.y, b.z + 0.08])
    elif where == "table":
        _move(r, item, [t.near_x + 0.30, 0.02, t.height + 0.07])
    elif where == "floor":
        _move(r, item, [0.3, -0.6, 0.07])
    after = _frame(r)
    v = dc.check(before, after, meas, spot_xy=spot, radius=0.045)
    # the floor beside the table is out of view: gone from the table and the hand reads as "gone" (should be in the
    # bin, not seen) -- the check can't tell the floor from behind the bin's wall (module doc)
    want = {"bin": "bin", "spot": "spot", "table": "table", "floor": "gone"}[where]
    assert v.where == want, v.to_dict()
    if where == "bin":
        assert v.counts["bin_x_mm"] / 1000 == pytest.approx(b.x, abs=0.04)
        assert v.counts["bin_y_mm"] / 1000 == pytest.approx(b.y, abs=0.04)
    else:
        assert "bin_x_mm" not in v.counts and "bin_y_mm" not in v.counts


def test_the_arm_moving_between_the_frames_is_not_something_new(twin):
    """Before: the arm at the start pose; after: elsewhere over the table. Its own pixels never count."""
    meas, joints, SimRobot, to_scene = twin
    r = SimRobot(scene=to_scene(meas), start_joints=joints, sensor_noise=False)
    dc = DropCheck(r.profile)
    before = _frame(r)
    moved = dict(joints)
    moved.update({"idx61_arm_r_joint1": joints["idx61_arm_r_joint1"] + 0.5,
                  "idx64_arm_r_joint4": joints["idx64_arm_r_joint4"] + 0.4})
    names = list(moved)
    r.move_joints(names, [moved[n] for n in names], vel=0.3)
    after = _frame(r)
    c = dc.compare(before, after, meas)
    assert c["new_bin"] < 20 and c["new_table"] < 20, c


def test_an_item_standing_on_what_is_in_the_bin_is_perched_not_in(twin):
    """Twin 12-06: the sock roll landed standing on the can already in the bin, sticking out above the rim. It
    is not in the bin, and nothing is in the hand: "perched" (the check used to say "under the hand")."""
    meas, joints, SimRobot, to_scene = twin
    r = SimRobot(scene=to_scene(meas), start_joints=joints, sensor_noise=False)
    dc = DropCheck(r.profile)
    b = meas.bin
    _move(r, "can_0", [b.x - 0.08, b.y, b.z + 0.065])  # the can, dropped earlier, stands in the bin
    spot = r.d.body("sock_roll_0").xpos[:2].copy()
    before = _frame(r)
    _move(r, "sock_roll_0", [b.x - 0.08, b.y, b.z + 0.13 + 0.045])  # stands on the can
    after = _frame(r)
    v = dc.check(before, after, meas, spot_xy=spot, radius=0.04, hand=("right", [0.056, 0.056, 0.079]))
    assert v.where == "perched", v.to_dict()


def test_what_stood_under_the_hand_before_the_pick_is_not_held(twin):
    """The in-hand column under the waiting hand counts only what is new there: an item that already stood
    below it before the pick is not the dropped one stuck in the fingers."""
    meas, joints, SimRobot, to_scene = twin
    r = SimRobot(scene=to_scene(meas), start_joints=joints, sensor_noise=False)
    dc = DropCheck(r.profile)
    dc.ih._set(joints)
    tcp = dc.ih.tcp_base("right") + [0.0, 0.0, dc.ih.hb]
    _move(r, "can_0", [tcp[0], tcp[1], meas.table.height + 0.062])  # stands right under the hand all along
    spot = r.d.body("sock_roll_0").xpos[:2].copy()
    before = _frame(r)
    _move(r, "sock_roll_0", [0.3, -0.6, 0.07])  # let go and gone (the floor, out of view)
    after = _frame(r)
    hand = ("right", [0.056, 0.056, 0.079])
    c = dc.compare(before, after, meas, spot_xy=spot, radius=0.04, hand=hand)
    old = dc.ih.check(after.depth_mm, after.joints, "right", hand[1], table_height=meas.table.height)
    assert old["held"], old  # the in-hand column alone sees the can there
    assert c["under_hand"] < 25, c
    assert dc.judge(c).where == "gone", c
