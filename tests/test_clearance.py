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
