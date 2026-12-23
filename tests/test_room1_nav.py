"""Room-1 semantic navigation (nav-find-rehearse): the pieces the room-1 twin rehearsal found broken or added. The end to
end rehearsal itself (MuJoCo, ~1 min) is `python -m roplay.runtime.navigation.room1_twin`."""

from __future__ import annotations

import math
import types

import numpy as np

from roplay.runtime.navigation.places import PlaceMap, TableBox


def test_resolve_plainest_name_wins():
    pm = PlaceMap("x")
    pm.add_table("conveyor belt", TableBox(1.5, 3.1, math.pi / 2, 0.6, 3.0))
    pm.add_table("table", TableBox(2.2, -0.6, 0.0, 0.8, 1.2))
    assert pm.resolve("conveyor").name == "conveyor belt"  # (was None: 4 places contain 'conveyor')
    assert pm.resolve("the conveyor belt").name == "conveyor belt"
    assert pm.resolve("conveyor left end").name == "conveyor belt left end"
    assert pm.resolve("table").name == "table"
    pm.teach("side table", (0.0, 0.0, 0.0))
    pm.teach("dining table", (1.0, 0.0, 0.0))
    assert pm.resolve("table").name == "table"
    pm.forget("table")
    assert pm.resolve("table") is None or pm.resolve("table").name.startswith("table ")  # never a guess between two


def test_conveyor_is_a_landmark_things_sit_on():
    from roplay.runtime.navigation.detect import LANDMARKS, kind_of
    from roplay.runtime.navigation.find import SEARCH_LABELS
    from roplay.runtime.navigation.landmarks import TABLE_LIKE

    assert "conveyor belt" in LANDMARKS and kind_of("conveyor belt") == "landmark"
    assert "conveyor belt" in TABLE_LIKE and "conveyor belt" in SEARCH_LABELS


def test_object_memory_look_is_saved(tmp_path):
    from roplay.runtime.navigation.landmarks import Sighting
    from roplay.runtime.navigation.object_memory import ObjectMemory

    m = ObjectMemory("4", tmp_path)
    s = Sighting("soda can", np.zeros((1, 2), int), 0.8, 0.9, 10.0, (0.0, 0.0), "item", (1.5, -0.5, 0.8))
    m.add_look([s], None, (0.0, 0.0, 0.0), 10.0)
    again = ObjectMemory("4", tmp_path)  # (a new process: the session after the look stage)
    r = again.recall("soda can", 20.0)
    assert r and math.dist(r[0].pose[:2], (1.5, -0.5)) < 1e-6


def test_standable_from_points():
    from roplay.runtime.navigation.look_around import STAND_CLEAR, standable_from

    wall = np.c_[np.full(50, 2.0), np.linspace(-2, 2, 50)]
    ok = standable_from(wall)
    assert ok((0.0, 0.0, 0.0)) and not ok((2.0 - STAND_CLEAR + 0.05, 0.0, 0.0))
    assert standable_from(np.zeros((0, 2)))((5.0, 5.0, 0.0))


def test_accept_without_console(tmp_path):
    from roplay.runtime.navigation import look_around as la
    from roplay.runtime.navigation.landmarks import Suggestion

    sugg = [Suggestion(0, "table", 2.2, -0.6, 0.0, 0.8, 1.2, (1.34, -0.6, 0.0), 3, 0, 0.75),
            Suggestion(1, "conveyor belt", 1.5, 3.15, math.pi / 2, 0.6, 3.0, (1.5, 2.39, math.pi / 2), 3, 0, 0.85)]
    items = la.persist(la.LookAround(suggestions=sugg), "4", tmp_path)
    assert [o["status"] for o in items] == ["suggested", "suggested"]
    pm = PlaceMap("4", tmp_path)
    said = la.accept("4", tmp_path, pm, which=["lm2"], names={"lm2": "belt"})
    assert len(said) == 1 and ": done:" in said[0]
    assert pm.resolve("belt") is not None and pm.resolve("table") is None
    la.accept("4", tmp_path, pm)
    assert pm.resolve("table") is not None
    p = pm.resolve("belt")
    assert abs(p.pose[1] - (3.15 - 0.3 - 0.46)) < 1e-6 and abs(p.pose[2] - math.pi / 2) < 1e-3  # faces the belt


def test_near_face_ignores_underside_and_legs():
    from roplay.runtime.navigation.arrive import near_face

    rng = np.random.default_rng(0)
    th = math.radians(4.0)
    n, t = np.array([math.cos(th), math.sin(th)]), np.array([-math.sin(th), math.cos(th)])
    s = rng.uniform(-0.5, 0.5, 600)
    face = 0.70 * n + s[:, None] * t + rng.normal(0, 0.01, 600)[:, None] * n  # the top's edge
    under = (0.70 + rng.uniform(0.0, 0.15, 400))[:, None] * n + rng.uniform(-0.5, 0.5, 400)[:, None] * t  # its underside
    legs = np.vstack([(0.76 * n + y * t) + rng.normal(0, 0.01, (40, 2)) for y in (-0.54, 0.54)])
    got = near_face(np.vstack([face, under, legs]), 0.72, 0.15, -0.4, 0.4)
    assert got is not None
    d, a, bins = got
    assert abs(d - 0.70) < 0.02 and abs(a - th) < math.radians(1.5) and bins >= 6


def test_fake_planner_goes_round_the_table():
    from roplay.runtime.navigation.fake_vendor import PLAN_CLEAR, FakeWorld
    from roplay.runtime.navigation.room1_twin import OLD_TABLE as TABLE, room1

    w = FakeWorld()
    house = room1(old=True)  # (nav-goto2: the assumed room this test was written against; room1() is map 4's now)
    w.scene = types.SimpleNamespace(house=house)
    w.true = (TABLE["x"] - TABLE["depth"] / 2 - 0.70, TABLE["y"], 0.0)  # the table's stand-off, west of it
    goal = (TABLE["x"] + TABLE["depth"] / 2 + 0.70, TABLE["y"], math.pi)  # the far side's
    route, nopath = w._plan(goal)
    assert not nopath and len(route) >= 2 and math.dist(route[-1], goal[:2]) < 1e-6
    pts = [w.true[:2]] + route
    for a, b in zip(pts, pts[1:]):  # every leg keeps clear of the table (sampled)
        for f in np.linspace(0, 1, 30):
            x, y = a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])
            assert house.clearance(np.array([x]), np.array([y]))[0] > PLAN_CLEAR - 0.06
    inside = (TABLE["x"] - TABLE["depth"] / 2 - 0.46, TABLE["y"], 0.0)  # a pick stance: inside the margin
    route, nopath = w._plan(inside)
    assert nopath and route  # driven to the margin, then "No valid path" (12-15)
