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


def test_grab_planner_on_the_demo_booth(chooser):
    """Grips from each item's SkillPackage, adapted to its size: ghost-gripper prefilter +
    stance + real IK find plans for most items in the booth."""
    from roplay.motion.stance import GrabPlanner
    from roplay.sim.scene import build as build_scene, item_extents
    from roplay.skills import load_library

    lib = load_library()

    scene, m, d = build_scene(0, "demo_booth", start="counter")
    mujoco.mj_forward(m, d)
    gp = GrabPlanner(P, m, chooser)
    ok = 0
    items = [i for i in scene.items if i.graspable]
    for it in items:
        st = scene.venue.stations[it.station]
        bp = (st.stand.x, st.stand.y, st.stand.yaw)
        q = d.qpos.copy()
        for n, v in zip(BASE_JOINTS, bp, strict=True):
            q[m.jnt_qposadr[m.joint(n).id]] = v
        for n, v in _ready().items():
            q[m.jnt_qposadr[m.joint(n).id]] = v
        cyl = it.shape == "cylinder"
        r = gp.plan(q, it.name, d.body(it.name).xpos.copy(), 0.0, 0.0, None if cyl else it.yaw, bp, scene.venue,
                    arm_q=_ready(), skill=lib[it.skill], extents=item_extents(it))
        if r.ok:
            ok += 1
            assert r.stance.com_margin >= chooser.com_margin and len(r.check.q) == 3
            assert r.option.width <= r.grip_width - 0.02  # fingers open wider than the item
    assert ok >= len(items) - 2, f"{ok}/{len(items)}"


def test_sim_robot_picks_up_a_far_item():
    """End to end in SimRobot from where it really docked: plan, shift, lean, reach, grasp, lift."""
    from roplay.motion.grab import grab
    from roplay.motion.stance import GrabPlanner
    from roplay.sim.robot import SimRobot
    from roplay.sim.scene import item_extents
    from roplay.skills import load_library
    from roplay.skills.adapt import retrieve

    r = SimRobot(0, "demo_booth", start="counter")
    it = next(i for i in r.scene.items if i.name == "fry_carton_0")
    start = {i.name: r.d.body(i.name).xpos.copy() for i in r.scene.items}
    r.go_to_station(it.station)
    bp = r.base_pose()
    arm_q = {j: v for a in P.arms for j, v in zip(P.arms[a].joints, r.joint_positions(P.arms[a].joints), strict=True)}
    gp = GrabPlanner(P, r.m)
    skill = retrieve(load_library(), it.kind)  # looked up by the item's label, not wired by name
    assert skill.skill_id == "pick_fry_carton"
    plan = gp.plan(r.d.qpos.copy(), it.name, r.d.body(it.name).xpos.copy(), 0.0, 0.0, it.yaw,
                   bp, r.venue, arm_q=arm_q, skill=skill, extents=item_extents(it))
    assert plan.ok, plan.notes
    z0 = r.d.body(it.name).xpos[2]
    out = grab(r, gp.iks, plan.stance, plan.option, plan.check, bp, float(r.d.body(P.base_frame).xpos[2]),
               plan.option.width, item=(it.name,), gripper_open_m=plan.grip_width, sync=lambda: r.d.qpos)
    r.advance(1.0)
    assert out["holding"] and r.d.body(it.name).xpos[2] - z0 > 0.08
    assert not [n for n, p in start.items() if n != it.name and np.linalg.norm(r.d.body(n).xpos - p) > 0.01]
    assert not r.health() and not r.entries("bump")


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
        r.shift_base(0.8, 0.0, 0.0)
