"""Ghost gripper: catches the table and neighbours, lets the pads hold the item, and cares about roll."""

import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
from roplay.sim.g2_model import G2_SRC  # noqa: E402

pytestmark = pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")

from roplay.embodiment import load_profile  # noqa: E402
from roplay.motion.clearance import Clearance, ghost_gripper  # noqa: E402

P = load_profile("agibot_g2_omnipicker")
DOWN = np.diag([1.0, -1.0, -1.0])  # TCP z pointing down


@pytest.fixture(scope="module")
def world():
    from roplay.sim.g2_model import load_model
    from roplay.sim.scene import build

    scene, m, d = build(0, "demo_booth", start="counter")
    mujoco.mj_forward(m, d)
    ghost = ghost_gripper(P, load_model().compile(), "right", 0.11)
    return scene, m, d, ghost


def test_ghost_has_pads_and_the_open_width(world):
    *_, ghost = world
    pads = [g for g in ghost if g.pad]
    assert len(pads) == 2 and len(ghost) > 6
    assert abs(pads[0].pos[1] - pads[1].pos[1]) > 0.08  # opened ~11 cm apart (pads' own frames)


def test_table_top_is_caught_and_open_air_is_clear(world):
    scene, m, d, ghost = world
    top = d.site("table_fries_top").xpos.copy()
    cl = Clearance(m, d, ghost, top)
    assert cl.at(top, DOWN)[0] < 0
    assert cl.at(top + np.array([0, 0, 0.35]), DOWN)[0] >= 0


def test_pads_may_hold_the_item_but_the_palm_may_not(world):
    scene, m, d, ghost = world
    it = next(i for i in scene.items if i.name == "fry_carton_0")
    c = d.body(it.name).xpos.copy()
    cl = Clearance(m, d, ghost, c)
    yaw = it.yaw
    R = DOWN @ np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    for depth in (0.005, 0.03):
        grasp = c + np.array([0, 0, it.dims[2] / 2 - depth])
        v = [cl.at(grasp, Rr, (it.name,)) for Rr in (R, R @ np.diag([-1, -1, 1.0]))]
        if depth == 0.005:
            # fingers straddling the carton's thin side, the pads on its top 5 mm: fine for the item ...
            assert max(x[0] for x in v) >= 0
        else:
            # ... 3 cm in, the open fingers' V puts a finger root (not a pad) by it: only the distal
            # pads may touch (review 2026-12-03: a root on a cube's edge)
            assert all(x[0] < 0 and ":root" in x[1] for x in v)
    # ... pushed 6 cm deeper, the palm would be in it
    v_deep = cl.at(c + np.array([0, 0, it.dims[2] / 2 - 0.07]), R, (it.name,))[0]
    assert 0 > v_deep


def test_roll_matters_for_a_level_side_grip(world):
    """Level side pinch on a cup: one roll puts the wrist camera (below the hand) into the table, the
    other keeps it up: the two rolls clear the table by clearly different amounts. (It used to assert
    the signs -- one touching, one clear -- but with the drinks table and cups as built now both rolls of
    a pinch at the cup's exact middle come within the 1 cm gap; the roll still decides by ~5 cm.)"""
    scene, m, d, ghost = world
    it = next(i for i in scene.items if i.name == "soda_cup_3")
    c = d.body(it.name).xpos.copy()
    cl = Clearance(m, d, ghost, c)
    a = np.array([0.0, 1.0, 0.0])  # approach along +y (towards the drinks table from its stand)
    up = np.array([0, 0, 1.0])
    vals = []
    for sign in (1, -1):
        y = sign * np.cross(up, a)
        vals.append(cl.at(c, np.stack([np.cross(y, a), y, a], axis=1), (it.name,))[0])
    assert min(vals) < 0 and max(vals) - min(vals) > 0.03, vals


def test_a_part_pinch_keeps_its_fingertips_off_the_item_end_on(world):
    """12-13 shelf drink: the tray's rim pinch put the fingertips on the tray's floor inside the rim (the whole finger
    may touch a part it pinches); pushed, the hand pressed the tray onto the counter, it stuck, slipped at ~0.5 m/s and
    tipped the can riding on it. With `tips` a free part keeps TOUCH_GAP from the item end-on (a contact whose normal
    is along the approach) -- the faces it closes on are still free; backed out along the approach it clears."""
    scene, m, d, _ = world
    ghost = ghost_gripper(P, __import__("roplay.sim.g2_model", fromlist=["load_model"]).load_model().compile(), "right",
                          0.03, pad_len=float("inf"))  # a part pinch's ghost (GrabPlanner.ghost pads_only=False)
    it = next(i for i in scene.items if i.name.startswith("tray"))
    Rt = d.body(it.name).xmat.reshape(3, 3)
    yaw = math.atan2(Rt[1, 0], Rt[0, 0])
    th = yaw + math.pi / 2  # the fingers close along the tray's x, across its near rim
    R = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]]) @ DOWN
    rim_top = d.body(it.name).xpos + Rt @ np.array([-0.14345, 0.0, 0.02])
    touch = (it.name, "table_counter")
    cl = Clearance(m, d, ghost, rim_top)
    deep = rim_top - np.array([0.0, 0.0, 0.002])  # the pads' root 2 mm under the rim's top: the tips on the floor
    assert cl.at(deep, R, touch)[0] >= 0  # the fingers may touch what they pinch ...
    cl.tips = True
    v, what = cl.at(deep, R, touch)
    assert v < 0 and what.endswith(" tip)") and what.startswith(it.name)  # ... but not stand on it
    up = deep + np.array([0.0, 0.0, 0.0135])  # backed out by pad_len - pad_tol: tips off the floor (TIP_GAP), pads on the rim
    assert cl.at(up, R, touch)[0] >= 0


def test_clear_options_backs_a_grip_out_until_its_tips_are_off_the_item():
    """clear_options(tip_back=): a grip whose only trouble is a fingertip on the item end-on backs out along its
    approach (all its waypoints) by the least 1 mm step that clears, at most tip_back; otherwise it is dropped as
    before."""
    from roplay.motion.stance import clear_options, pick_options

    class Floor:  # a stand-in ghost world: the fingertips stand on the item below z_floor
        def __init__(self, z_floor):
            self.z_floor = z_floor

        def sweep(self, poses, item=(), ride=(), any_part=False, **_):
            worst = min(float(p[2]) - self.z_floor for p, _ in poses)
            return (1.0, None) if worst >= 0 else (worst, "tray_0 (gripper_r_outer_link4 tip)")

    def opts():
        return [o for o in pick_options(np.array([0.45, 0.0, 0.0]), 0.12, top_down=True)
                if o.rotation() is not None and o.name.startswith("top")]

    o = opts()
    g0 = [np.array(x.waypoints[1].pos) for x in o]
    keep, why = clear_options(o, Floor(g0[0][2] + 0.0045), (0.0, 0.0, 0.0), 0.0, tip_back=0.0135)
    assert keep == list(range(len(o))) and not why
    for x, g in zip(o, g0):
        assert np.allclose(np.array(x.waypoints[1].pos) - g, [0.0, 0.0, 0.005])  # 5 mm up: the least step that clears
    assert clear_options(opts(), Floor(g0[0][2] + 0.0045), (0.0, 0.0, 0.0), 0.0)[0] == []  # no tip_back: as before
    assert clear_options(opts(), Floor(g0[0][2] + 0.02), (0.0, 0.0, 0.0), 0.0, tip_back=0.0135)[0] == []
