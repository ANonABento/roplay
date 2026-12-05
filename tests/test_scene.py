"""Procedural fast-food booths (Phase 2): the automatable part of Check B."""

import math

import numpy as np
import pytest

from roplay.sim.scene import FRICTION_DR, ITEM_SKILLS, MASS_DR, SIZE_DR, Scene, generate
from roplay.sim.venue import load_roles
from roplay.skills import load_library

SEEDS = range(8)
VENUES = [None, "demo_booth", "demo_booth_shelf"]  # made-up booths, our booth


def test_same_seed_same_scene_different_seed_different_scene():
    for v in VENUES:
        assert generate(7, v).model_dump() == generate(7, v).model_dump()
        assert generate(7, v).model_dump() != generate(8, v).model_dump()


def test_scene_round_trips_through_json():
    s = generate(3, "demo_booth")
    assert Scene.model_validate_json(s.model_dump_json()) == s


@pytest.mark.parametrize("venue", VENUES)
@pytest.mark.parametrize("seed", SEEDS)
def test_every_station_gets_its_props(seed, venue):
    s = generate(seed, venue)
    roles = load_roles()
    for st in s.venue.stations.values():
        mine = [it for it in s.items if it.station == st.name]
        role = roles.get(st.role) or {}
        for kind, (lo, hi) in (role.get("items") or {}).items():
            n = sum(it.kind == kind for it in mine)
            assert lo <= n <= hi, f"{st.name}: {n} x {kind}"
        assert sum(it.kind == "tray" for it in mine) == (1 if role.get("tray") else 0)
    # the counter job's food has pick skills; the shelf's cans are picked from their shape alone
    assert {it.kind for it in s.items if it.graspable and it.skill} == set(ITEM_SKILLS)


@pytest.mark.parametrize("venue", VENUES)
@pytest.mark.parametrize("seed", SEEDS)
def test_items_follow_the_skills_within_the_dr_ranges(seed, venue):
    skills = load_library()
    for it in generate(seed, venue).items:
        if not it.graspable or not it.skill:
            continue
        sk = skills[it.skill].object_abstraction
        dm = sk.dimensions_m
        nominal = [dm["radius"], dm["height"]] if it.shape == "cylinder" else [dm["x"], dm["y"], dm["z"]]
        for got, nom in zip(it.dims, nominal, strict=True):
            assert abs(got / nom - 1) <= SIZE_DR + 1e-3
        assert abs(it.mass / sk.physical_priors.estimated_mass_kg - 1) <= MASS_DR + 1e-3
        assert abs(it.friction / sk.physical_priors.friction_coeff - 1) <= FRICTION_DR + 1e-2


@pytest.mark.parametrize("venue", VENUES)
@pytest.mark.parametrize("seed", SEEDS)
def test_items_fit_the_gripper_and_leave_room_for_the_fingers(seed, venue):
    s = generate(seed, venue)
    for it in s.items:
        if it.graspable:
            grip = 2 * it.dims[0] if it.shape == "cylinder" else min(it.dims[0], it.dims[1])
            # fully open the twin's fingertips are ~118 mm apart: keep >= 4 mm spare per side
            assert grip <= 0.118 - 0.008, f"{it.name} too wide for the OmniPicker"

    def r(it):
        return it.dims[0] if it.shape == "cylinder" else 0.5 * math.hypot(it.dims[0], it.dims[1])

    for i, a in enumerate(s.items):
        for b in s.items[i + 1:]:
            if a.station == b.station and abs(a.pos[2] - b.pos[2]) < 0.1:  # (a shelf's decks are apart)
                assert math.dist(a.pos[:2], b.pos[:2]) >= r(a) + r(b) + 0.03


@pytest.mark.parametrize("venue", VENUES)
@pytest.mark.parametrize("seed", SEEDS)
def test_venue_is_usable_robot_fits_and_reaches_every_station(seed, venue):
    assert generate(seed, venue).venue.check() == []


mujoco = pytest.importorskip("mujoco")
from roplay.sim.g2_model import G2_SRC  # noqa: E402

ROBOT_PARTS = ("arm_", "gripper_", "body_", "head_", "base_link", "wheel")


def _robot_contacts(m, d):
    out = []
    for i in range(d.ncon):
        c = d.contact[i]
        names = m.body(m.geom_bodyid[c.geom1]).name + "|" + m.body(m.geom_bodyid[c.geom2]).name
        if any(k in names for k in ROBOT_PARTS):
            out.append(names)
    return out


@pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")
@pytest.mark.parametrize("venue", VENUES)
@pytest.mark.parametrize("seed", range(4))
def test_scene_settles_nothing_floats_falls_or_touches_the_robot(seed, venue):
    from roplay.sim.scene import build

    scene, m, d = build(seed, venue)
    for _ in range(int(1.5 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    for it in scene.items:
        b = d.body(it.name)
        assert np.linalg.norm(b.xpos - np.array(it.pos)) < 0.005, f"{it.name} moved"
        assert b.xmat.reshape(3, 3)[2, 2] > math.cos(math.radians(5)), f"{it.name} tipped over"
    assert not _robot_contacts(m, d)


@pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")
@pytest.mark.parametrize("station", ["counter", "drinks", "fries", "burgers"])
def test_robot_at_each_station_sees_its_table_and_touches_nothing(station):
    from roplay.embodiment import load_profile
    from roplay.sim.scene import build

    scene, m, d = build(0, "demo_booth", start=station)
    for _ in range(int(0.5 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    assert not _robot_contacts(m, d), station
    cam = d.cam("head_color")
    p = d.site(f"table_{scene.stations[station].table}_top").xpos - cam.xpos
    p_cam = (cam.xmat.reshape(3, 3) @ np.diag([1, -1, -1])).T @ p
    hc = load_profile("agibot_g2_omnipicker").cameras["head_color"]
    fx, fy, cx, cy = hc.intrinsics
    assert p_cam[2] > 0
    u, v = fx * p_cam[0] / p_cam[2] + cx, fy * p_cam[1] / p_cam[2] + cy
    assert 0 < u < hc.size[0] and 0 < v < hc.size[1], f"table not in view: ({u:.0f}, {v:.0f})"
