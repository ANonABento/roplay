"""The demo-2 wire shelf: venue, stocking, physics, and the shelf-drink scenario's pieces."""

import math

import numpy as np
import pytest

from roplay.sim.scene import generate, load_props
from roplay.sim.venue import load_venue


def test_venue_has_a_shelf_station():
    v = load_venue("demo_booth_shelf")
    assert v.check() == []
    t = v.tables["shelf"]
    assert t.is_shelf and t.surfaces() == sorted(t.surfaces()) and t.height == max(t.levels)
    assert t.surface_under(0.85) == pytest.approx(0.79)
    assert t.headroom(0.79) == pytest.approx(0.36)
    # a can on the 79 cm deck is held by the shelf; one floating above the top isn't
    can = (*t.to_world(0.06, 0.0), 0.79 + 0.061)
    assert t.holds(can)
    assert not t.holds((*t.to_world(0.06, 0.0), 2.2))
    assert v.stations["shelf"].role == "shelf"
    assert "shelf" not in load_venue("demo_booth").stations  # the default booth stays as it was (other sweeps)


def test_shelf_leaves_the_other_draws_alone():
    """Adding the shelf doesn't re-draw anything else in a seed (it has its own random stream)."""
    v = load_venue("demo_booth_shelf")
    bare = v.model_copy(deep=True)
    del bare.tables["shelf"]
    del bare.stations["shelf"]
    for seed in (0, 1, 2):
        a, b = generate(seed, v), generate(seed, bare)
        rest = lambda sc: [(i.name, i.pos, i.dims) for i in sc.items if i.station != "shelf"]  # noqa: E731
        assert rest(a) == rest(b)
        assert a.events == b.events and a.noise == b.noise


def test_stocking_every_brand_spacing_and_posts():
    brands = load_props()["drink_can"]["brands"]
    for seed in range(8):
        sc = generate(seed, "demo_booth_shelf", shelf={"levels": [0.79, 1.15], "per_level": [4, 6], "gap": [0.03, 0.05],
                                                 "back_row": 0.0})
        t = sc.venue.tables["shelf"]
        cans = [i for i in sc.items if i.station == "shelf"]
        assert len(cans) >= 8
        assert {i.kind.replace("_", " ") for i in cans} == set(brands)  # every look-alike at least once
        c, s = math.cos(t.pose.yaw), math.sin(t.pose.yaw)
        for deck in (t.surface_under(0.85), t.surface_under(1.2)):
            row = sorted([i for i in cans if abs(i.pos[2] - i.dims[1] / 2 - deck) < 0.01],
                         key=lambda i: -s * (i.pos[0] - t.pose.x) + c * (i.pos[1] - t.pose.y))
            assert row
            for a, b in zip(row, row[1:]):
                gap = math.hypot(a.pos[0] - b.pos[0], a.pos[1] - b.pos[1]) - a.dims[0] - b.dims[0]
                assert 0.03 - 1e-3 <= gap <= 0.05 + 1e-3
            for i in row:  # clear of the corner posts
                v = -s * (i.pos[0] - t.pose.x) + c * (i.pos[1] - t.pose.y)
                assert abs(v) + i.dims[0] < t.size[1] / 2 - 0.025


def test_cans_stand_on_the_wires():
    """Built and settled: every can upright, on its deck, the shelf's collision kept small."""
    import mujoco

    from roplay.sim.scene import build_scene

    sc = generate(4, "demo_booth_shelf", start="counter", shelf={"levels": [0.44, 0.79, 1.15], "back_row": 1.0})
    m, d = build_scene(sc)
    shelf = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == "table_shelf"]
    assert len([g for g in shelf if m.geom_contype[g]]) <= 4 + 5 * len(sc.venue.tables["shelf"].levels)
    assert len(shelf) > 200  # but it still looks like a wire shelf
    for _ in range(500):
        mujoco.mj_step(m, d)
    t = sc.venue.tables["shelf"]
    for i in (i for i in sc.items if i.station == "shelf"):
        p = d.body(i.name).xpos
        assert d.body(i.name).xmat.reshape(3, 3)[2, 2] > 0.99, i.name
        assert abs(p[2] - i.dims[1] / 2 - t.surface_under(float(p[2]))) < 0.006, i.name
        assert np.linalg.norm(p[:2] - np.array(i.pos[:2])) < 0.005, i.name


def test_shelf_drink_plan_and_expectations():
    from roplay.sim.shelf_drink import change_at, customer, expect, plan

    assert {change_at(s) for s in range(4)} == {"pick:reach", "pick:lift"}
    for seed in (0, 1):
        assert customer(seed)[0][1].lower().startswith("a ginger ale")
        for persona in ("hothead", "rookie", "burnout"):
            tools = [d.tool for d in plan(persona, seed) if d.tool]
            assert tools[:2] == ["order", "fetch"] and tools[-1] == "hand_over"
            ex = expect(persona, seed)
            assert "sparkling water" in ex.served
            if change_at(seed) == "pick:reach":
                assert ex.served == {"sparkling water"} and not ex.on_shelf
    assert expect("rookie", 1).on_shelf == {"ginger ale"}
    assert expect("hothead", 1).served == {"ginger ale", "sparkling water"}


def test_shelf_skills_see_every_deck():
    from roplay.sim.robot import SimRobot
    from roplay.sim.shelf_drink import ShelfSkills

    sc = generate(2, "demo_booth_shelf", start="shelf", shelf={"levels": [0.79, 1.15], "back_row": 0.0})
    r = SimRobot(2, scene=sc, sensor_noise=False)
    sk = ShelfSkills(r)
    seen = sk.perceive("shelf")
    cans = [i for i in sc.items if i.station == "shelf"]
    # every can on both decks, by its label (what the order's name is matched to)
    standing = [i.name for i in cans if r.d.body(i.name).xmat.reshape(3, 3)[2, 2] > 0.9]
    assert {o.object_id for o in seen} >= set(standing) - {None}
    assert {o.label for o in seen} <= {i.kind.replace("_", " ") for i in cans}


@pytest.mark.parametrize("seed", [1, 2, 7])
def test_lidar_dock_at_the_wire_shelf_finds_the_shelf_not_the_wall(seed):
    """Docking at the shelf by LiDAR (no stand-in): it lines up on the shelf's front, not the wall,
    and centred on it (seeds 2 and 7 ended 37 / 47 mm sideways before the face's line counted
    each piece of it once and turns below the fit's own angle noise were skipped)."""
    from roplay.sim.robot import SimRobot
    from roplay.sim.venue import stand_in_front

    sc = generate(seed, "demo_booth_shelf", shelf={"levels": [0.79, 1.15]})
    r = SimRobot(seed, scene=sc)
    from roplay.sim.shelf_drink import dock_tucked

    dock_tucked(r, "shelf")
    r.go_to_station("shelf")
    t = r.venue.tables["shelf"]
    want = stand_in_front(t, r.venue.standoff)
    x, y, yaw = r.base_pose()
    c, s = math.cos(want.yaw), math.sin(want.yaw)
    normal, side = c * (x - want.x) + s * (y - want.y), -s * (x - want.x) + c * (y - want.y)
    assert abs(normal) < 0.015, normal
    assert abs(side) < 0.025, side
    assert abs(math.remainder(yaw - want.yaw, 2 * math.pi)) < math.radians(1.5)
    assert not r.health()


def test_lidar_dock_with_cans_on_the_44cm_deck_never_crashes():
    """Cans standing on the 44 cm deck are inside the LiDAR's obstacle band (5-60 cm), behind the
    deck's band: the per-piece line could fall between the two and leave no points on it
    (IndexError in 9 of 20 sweep runs, 2026-12-02). It docks, by LiDAR or on the stand spot."""
    from roplay.sim.robot import SimRobot
    from roplay.sim.shelf_drink import dock_tucked

    sc = generate(0, "demo_booth_shelf", shelf={"levels": [0.44], "per_level": [3, 4], "back_row": 0.0})
    r = SimRobot(0, scene=sc)
    dock_tucked(r, "shelf")
    r.go_to_station("shelf")
    assert r.entries("dock") and not r.health()


def test_end_cans_keep_the_can_gap_from_the_posts_and_the_ordered_drinks_are_on_the_shelf():
    """12-13: an end-of-row can stood 2-3 cm from a corner post (the 3 cm was measured from the post's centre), too
    close for a finger at the gate's 20 mm. A can keeps from a post's surface the least gap it keeps from a neighbour;
    a deck then holds fewer cans than there are brands, so a scenario's ordered drinks are stocked on purpose (`must`),
    without re-drawing anything else."""
    from roplay.sim.scene import table_post_r
    from roplay.sim.venue import load_roles

    g_lo = load_roles()["shelf"]["cans"]["gap"][0]
    must = ["ginger ale", "sparkling water"]
    for seed in range(10):
        sc = generate(seed, "demo_booth_shelf", shelf={"must": must})
        plain = generate(seed, "demo_booth_shelf")
        t = sc.venue.tables["shelf"]
        c, s = math.cos(t.pose.yaw), math.sin(t.pose.yaw)
        post_face = t.size[1] / 2 - 2 * table_post_r(t)  # (post centres at L/2 - r)
        cans = [i for i in sc.items if i.station == "shelf"]
        for i in cans:
            v = -s * (i.pos[0] - t.pose.x) + c * (i.pos[1] - t.pose.y)
            assert post_face - (abs(v) + i.dims[0]) >= g_lo - 1e-3, (seed, i.name)
        assert {"ginger_ale", "sparkling_water"} <= {i.kind for i in cans}, seed
        # the same cans in the same places: only labels may differ
        assert [(i.pos, i.dims) for i in cans] == [(i.pos, i.dims) for i in plain.items if i.station == "shelf"]
