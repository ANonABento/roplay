"""Stance choice: picks a lean / base shift only when needed, stays stable, and the real IK agrees."""

import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mink")
from roplay.sim.g2_model import G2_SRC  # noqa: E402

pytestmark = pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")

from roplay.embodiment import load_profile  # noqa: E402
from roplay.motion.stance import (  # noqa: E402
    BASE_JOINTS, GripOption, StanceChooser, Waypoint, pick_options, shift_point, verify_in_scene)

P = load_profile("agibot_g2_omnipicker")


@pytest.fixture(scope="module")
def chooser():
    from roplay.sim.g2_model import load_model

    m = load_model().compile()
    return StanceChooser(P, m)  # the full cached maps (built once, ~2.5 min, in data/reach/)


def _ready():
    from roplay.sim.view import READY

    return READY


def test_wheel_footprint_and_upright_balance(chooser):
    poly = chooser.support
    assert len(poly) == 4  # four wheels
    assert poly[:, 0].min() < 0 < poly[:, 0].max() and poly[:, 1].min() < 0 < poly[:, 1].max()
    assert chooser.com_margin_at({}, _ready()) > 0.10


def test_leaning_and_payload_eat_into_the_balance(chooser):
    up = chooser.com_margin_at({}, _ready(), "right", payload=0.0)
    lean = chooser.com_margin_at({P.groups["body"][1]: 0.5}, _ready(), "right", payload=0.0)
    heavy = chooser.com_margin_at({P.groups["body"][1]: 0.5}, _ready(), "right", payload=5.0)
    assert lean < up and heavy < lean


def test_easy_target_keeps_the_current_stance(chooser):
    opts = [GripOption([Waypoint(np.array([0.5, -0.25, 0.75]), None)])]
    st = chooser.choose(opts, arm_q=_ready())
    assert not st.moved and st.shift == (0.0, 0.0, 0.0) and st.score > 0.45


def test_far_target_gets_a_lean_or_shift_and_stays_stable(chooser):
    far = np.array([0.88, -0.25, 0.72])  # past the upright reach
    up = StanceChooser(P, chooser.m, maps=chooser.maps, torso_joints=[])
    opts = pick_options(far)
    assert up.choose(opts, arm_q=_ready(), allow_base=False).score == 0.0
    st = chooser.choose(opts, arm_q=_ready())
    assert st.moved and st.score > 0.45
    assert st.com_margin >= chooser.com_margin
    lo_hi = [P.safe_range(j) for j in st.torso]
    assert all(lo <= v <= hi for v, (lo, hi) in zip(st.torso.values(), lo_hi, strict=True))


def test_unstable_stances_are_refused(chooser):
    strict = StanceChooser(P, chooser.m, maps=chooser.maps, com_margin=0.5)  # nothing can be that safe
    st = strict.choose(pick_options(np.array([0.85, -0.2, 0.72])), arm_q=_ready(), iters=3)
    assert st.notes and "centre of mass" in st.notes[0]


def test_base_shift_respects_the_venue(chooser):
    from roplay.sim.venue import load_venue

    v = load_venue("demo_booth")
    stand = v.stations["fries"].stand
    st = chooser.choose(pick_options(np.array([0.9, -0.45, 0.72])), arm_q=_ready(), venue=v,
                        base_pose=(stand.x, stand.y, stand.yaw))
    c, s = math.cos(stand.yaw), math.sin(stand.yaw)
    wx, wy = stand.x + c * st.shift[0] - s * st.shift[1], stand.y + s * st.shift[0] + c * st.shift[1]
    assert float(v.clearance(wx, wy)) >= min(float(v.clearance(stand.x, stand.y)), 0.40) - 1e-3


def test_shift_point_round_trip():
    p = np.array([0.7, -0.2, 0.8])
    q = shift_point(p, (0.1, -0.05, 0.3))
    c, s = math.cos(0.3), math.sin(0.3)
    back = np.array([c * q[0] - s * q[1] + 0.1, s * q[0] + c * q[1] - 0.05, q[2]])
    assert np.allclose(back, p)


def test_demo_booth_far_items_the_ik_agrees(chooser):
    """On the twin: items upright can't reach; chooser + real IK (table, neighbours, only the
    finger pads may touch the item, gripper open) find a working stance for some of them. Far
    items sit near the edge of what's possible, so this asks for 1 of 3, not all."""
    from roplay.motion import ArmIK
    from roplay.sim.scene import build as build_scene

    scene, m, d = build_scene(0, "demo_booth", start="counter")
    mujoco.mj_forward(m, d)
    iks = {a: ArmIK(P, m, a) for a in P.arms}
    passed = []
    for item in ("fry_carton_0", "soda_cup_3", "soda_cup_0"):
        it = next(i for i in scene.items if i.name == item)
        st = scene.venue.stations[it.station]
        bp = (st.stand.x, st.stand.y, st.stand.yaw)
        q = d.qpos.copy()
        for n, v in zip(BASE_JOINTS, bp, strict=True):
            q[m.jnt_qposadr[m.joint(n).id]] = v
        for n, v in _ready().items():
            q[m.jnt_qposadr[m.joint(n).id]] = v
        w = d.body(item).xpos
        c, s = math.cos(bp[2]), math.sin(bp[2])
        pb = np.array([c * (w[0] - bp[0]) + s * (w[1] - bp[1]), -s * (w[0] - bp[0]) + c * (w[1] - bp[1]),
                       w[2] - d.body(P.base_frame).xpos[2]])
        opts = pick_options(pb, it.dims[1] if it.shape == "cylinder" else it.dims[2])
        for cand in chooser.choose(opts, arm_q=_ready(), venue=scene.venue, base_pose=bp, top=8):
            chk = verify_in_scene(iks, q, cand, opts[cand.option], bp, touch=(item,))
            if chk.ok:
                assert cand.moved and len(chk.q) == 3 and chk.body_gap >= 0.02
                passed.append(item)
                break
        if passed:
            break
    assert passed, "no far item got a stance that passed the IK check"


def test_lean_keeps_both_hands_still_and_touches_nothing():
    from roplay.motion import ArmIK
    from roplay.motion.grab import lean_holding_hands
    from roplay.sim.robot import SimRobot

    r = SimRobot(0, "demo_booth", start="counter")
    r.go_to_station("drinks")
    iks = {a: ArmIK(P, r.m, a) for a in P.arms}
    before = {}
    for a, ik in iks.items():
        ik.sync(r.d.qpos)
        before[a] = ik.fk()[0]
    hip = P.groups["body"][1]
    lean_holding_hands(r, iks, {hip: 0.4}, sync_qpos=r.d.qpos)
    r.advance(0.5)
    assert r._q(hip) == pytest.approx(0.4, abs=0.01)
    for a, ik in iks.items():
        ik.sync(r.d.qpos)
        assert np.linalg.norm(ik.fk()[0] - before[a]) < 0.015, a
    assert not r.health() and not r.bumps() and not r.entries("bump")


def test_shift_base_is_a_small_redock():
    from roplay.robot import SafetyViolation
    from roplay.sim.robot import SimRobot

    r = SimRobot(0, "demo_booth", start="counter")
    r.go_to_station("drinks")
    x0, y0, yaw0 = r.base_pose()
    r.shift_base(0.0, 0.05, 0.0)  # 5 cm to the robot's left
    x1, y1, _ = r.base_pose()
    left = (-math.sin(yaw0) * (x1 - x0) + math.cos(yaw0) * (y1 - y0))
    assert left == pytest.approx(0.05, abs=0.03)
    with pytest.raises(SafetyViolation):
        r.shift_base(0.5, 0.0, 0.0)
