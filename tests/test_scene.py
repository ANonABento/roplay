"""Procedural fast-food scenes (Phase 2): the automatable part of Check B."""

import math

import numpy as np
import pytest

from roplay.sim.scene import (
    FRICTION_DR, ITEM_SKILLS, MASS_DR, ROBOT_FRONT_X, SIZE_DR, Scene, generate,
)
from roplay.skills import load_library

SEEDS = range(12)


def test_same_seed_same_scene_different_seed_different_scene():
    assert generate(7).model_dump() == generate(7).model_dump()
    assert generate(7).model_dump() != generate(8).model_dump()


def test_scene_round_trips_through_json():
    s = generate(3)
    assert Scene.model_validate_json(s.model_dump_json()) == s


@pytest.mark.parametrize("seed", SEEDS)
def test_items_follow_the_skills_within_the_dr_ranges(seed):
    skills = load_library()
    s = generate(seed)
    kinds = {it.kind for it in s.items if it.graspable}
    assert kinds == set(ITEM_SKILLS), "every scene has a cup, a burger box and fries"
    for it in s.items:
        if not it.graspable:
            continue
        sk = skills[it.skill].object_abstraction
        dm = sk.dimensions_m
        nominal = [dm["radius"], dm["height"]] if it.shape == "cylinder" else [dm["x"], dm["y"], dm["z"]]
        for got, nom in zip(it.dims, nominal, strict=True):
            assert abs(got / nom - 1) <= SIZE_DR + 1e-3
        assert abs(it.mass / sk.physical_priors.estimated_mass_kg - 1) <= MASS_DR + 1e-3
        assert abs(it.friction / sk.physical_priors.friction_coeff - 1) <= FRICTION_DR + 1e-2


@pytest.mark.parametrize("seed", SEEDS)
def test_items_fit_the_gripper_and_leave_room_for_the_fingers(seed):
    s = generate(seed)
    for it in s.items:
        if it.graspable:
            grip = 2 * it.dims[0] if it.shape == "cylinder" else min(it.dims[0], it.dims[1])
            # fully open the twin's fingertips are ~118 mm apart: keep >= 4 mm spare per side
            assert grip <= 0.118 - 0.008, f"{it.name} too wide for the OmniPicker"
    on_prep = [it for it in s.items if it.name != "tray_service"]
    for i, a in enumerate(on_prep):
        for b in on_prep[i + 1:]:
            ra = a.dims[0] if a.shape == "cylinder" else 0.5 * math.hypot(a.dims[0], a.dims[1])
            rb = b.dims[0] if b.shape == "cylinder" else 0.5 * math.hypot(b.dims[0], b.dims[1])
            assert math.dist(a.pos[:2], b.pos[:2]) >= ra + rb + 0.03


@pytest.mark.parametrize("seed", SEEDS)
def test_layout_leaves_the_robot_room(seed):
    s = generate(seed)
    # prep counter front edge is in front of the robot's base, not inside it
    fx, fy = s.prep.to_world(0, 0)
    assert math.hypot(fx, fy) > ROBOT_FRONT_X
    # the robot's footprint fits at every station without touching a counter or the bin
    for name, st in s.stations.items():
        for ctr in (s.prep, s.service):
            assert _dist_to_rect(st.x, st.y, ctr.pose, ctr.size) > ROBOT_FRONT_X, f"{name} vs {ctr.name}"
        assert _dist_to_rect(st.x, st.y, s.bin.pose, s.bin.size[:2]) > ROBOT_FRONT_X, f"{name} vs bin"
    assert math.dist((s.stations["prep"].x, s.stations["prep"].y),
                     (s.stations["service"].x, s.stations["service"].y)) > 1.2, "service needs driving"


def _dist_to_rect(x, y, pose, size):
    """Distance from a point to a rectangle (centre pose, size = extent along its x, y)."""
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    lx, ly = c * (x - pose.x) + s * (y - pose.y), -s * (x - pose.x) + c * (y - pose.y)
    dx, dy = max(abs(lx) - size[0] / 2, 0), max(abs(ly) - size[1] / 2, 0)
    return math.hypot(dx, dy)


mujoco = pytest.importorskip("mujoco")
from roplay.sim.g2_model import G2_SRC  # noqa: E402


@pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")
@pytest.mark.parametrize("seed", SEEDS)
def test_scene_settles_nothing_floats_falls_or_touches_the_robot(seed):
    from roplay.sim.scene import build

    scene, m, d = build(seed)
    for _ in range(int(1.5 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    for it in scene.items:
        b = d.body(it.name)
        assert np.linalg.norm(b.xpos - np.array(it.pos)) < 0.005, f"{it.name} moved"
        assert b.xmat.reshape(3, 3)[2, 2] > math.cos(math.radians(5)), f"{it.name} tipped over"
    robot = ("arm_", "gripper_", "body_", "head_", "base_link", "wheel")
    for i in range(d.ncon):
        c = d.contact[i]
        names = m.body(m.geom_bodyid[c.geom1]).name + m.body(m.geom_bodyid[c.geom2]).name
        assert not any(k in names for k in robot), f"robot touches something at the ready pose: {names}"
    # the head camera sees the prep counter (its top-centre projects inside the image)
    cam = d.cam("head_color")
    p = d.site("counter_prep_top").xpos - cam.xpos
    p_cam = (cam.xmat.reshape(3, 3) @ np.diag([1, -1, -1])).T @ p
    assert p_cam[2] > 0
    from roplay.embodiment import load_profile

    hc = load_profile("agibot_g2_omnipicker").cameras["head_color"]
    fx, fy, cx, cy = hc.intrinsics
    u, v = fx * p_cam[0] / p_cam[2] + cx, fy * p_cam[1] / p_cam[2] + cy
    assert 0 < u < hc.size[0] and 0 < v < hc.size[1]
