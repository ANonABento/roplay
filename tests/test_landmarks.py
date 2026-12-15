"""Landmarks (navigation 3): lifting a mask by depth and pose, merging across looks, the miss rule that drops a
detector's confusions, stand spots, and the operator's accept / rename / reject into places."""

import math

import numpy as np
import pytest

from roplay.runtime.navigation.detect import Detection, TwinDetector, budget_words
from roplay.runtime.navigation.landmarks import (MIN_HITS, LandmarkMap, LandmarkStore, LookScheduler, Suggestion,
                                                 grade, lift, stand_spot)
from roplay.runtime.navigation.places import PlaceMap


@pytest.fixture(scope="module")
def sim():
    pytest.importorskip("mujoco")
    from roplay.runtime.navigation.house_twin import HouseSim
    from roplay.sim import gl

    if not gl.available(30.0):
        pytest.skip(f"no offscreen rendering: {gl.why()}")
    s = HouseSim(seed=0)
    yield s
    s.close()


def _mask(view, sim, label):
    return view.seg == sim.labels.index(label)


def test_lift_puts_the_ping_pong_table_where_it_is(sim):
    pose = (0.5, 0.3, -0.2)
    view = sim.look(pose, 0.0, -0.1)
    s = lift(view, Detection("ping pong table", _mask(view, sim, "ping pong table"), 0.9), pose)
    assert s is not None
    xy = (s.cells + 0.5) * 0.05
    assert xy[:, 0].min() > 1.0 - 0.1 and xy[:, 0].max() < 3.77 + 0.1  # inside the true footprint (+ a cell)
    assert xy[:, 1].min() > -1.96 - 0.1 and xy[:, 1].max() < -0.44 + 0.1


def test_looks_merge_into_one_suggestion_near_the_truth(sim):
    lm = LandmarkMap()
    for pose in ((0.5, 0.3, -0.3), (1.5, 0.6, -0.6), (3.5, 0.5, -1.2)):
        view = sim.look(pose, 0.0, -0.1)
        s = lift(view, Detection("ping pong table", _mask(view, sim, "ping pong table"), 0.9), pose)
        lm.add_look(view, [s], pose)
    sugg = lm.suggestions()
    assert len(sugg) == 1
    assert math.dist((sugg[0].x, sugg[0].y), (2.4, -1.2)) < 0.2
    assert sugg[0].hits == 3


def test_a_confusion_seen_once_with_misses_is_not_suggested(sim):
    """A cabinet called a counter in one look, then not in the looks that should see it: never offered."""
    lm = LandmarkMap()
    pose = (6.6, -0.4, -1.5)
    view = sim.look(pose, 0.0, -0.1)
    s = lift(view, Detection("counter", _mask(view, sim, "cabinet"), 0.6), pose)
    lm.add_look(view, [s], pose)
    lm.add_look(view, [s], pose)  # two hits ...
    for _ in range(3):
        lm.add_look(view, [], pose)  # ... and three looks that saw the spot and no counter
    assert lm.entries[0].hits == MIN_HITS and lm.entries[0].misses == 3
    assert lm.suggestions() == []


def test_twin_detector_finds_near_things_and_misses_far_small_ones(sim):
    det = TwinDetector(sim.labels, seed=1, perfect=True)
    sim.place_item("soda can", (2.0, -0.6, 0.76))
    try:
        near = sim.look((1.6, 0.2, -0.9), 0.0, 0.2)
        assert "soda can" in {d.label for d in det.detect(near, ["soda can"])}
        far = sim.look((-0.9, 2.2, -0.75), 0.0, 0.0)  # ~4 m: past the range a detector finds a can at
        real = TwinDetector(sim.labels, seed=1)
        can = _mask(far, sim, "item:soda can")
        assert can.any()  # in view ...
        for _ in range(5):  # ... and never found (a stray false item elsewhere doesn't count)
            assert not any(d.label == "soda can" and (d.mask & can).any() for d in real.detect(far, ["soda can"]))
    finally:
        sim.place_item("soda can", None)


def test_stand_spot_faces_the_table_from_the_side_it_was_seen():
    p = stand_spot("table", (0.0, 0.0, 0.0, 0.8, 1.2), [(-2.0, 0.0)])
    assert p[0] < -0.4 and abs(p[1]) < 1e-6 and abs(p[2]) < 1e-6  # the near face, facing +x
    d = stand_spot("door", (5.0, 1.0, 0.0, 0.2, 1.2), [(3.0, 1.0)])
    assert d == pytest.approx((5.0 - 0.8, 1.0, 0.0))


def test_scheduler_looks_every_metre_and_after_a_turn():
    s = LookScheduler(every_m=1.0, turn=math.radians(60))
    assert s.due((0.0, 0.0, 0.0))
    s.took((0.0, 0.0, 0.0))
    assert not s.due((0.5, 0.0, 0.0))
    assert s.due((1.05, 0.0, 0.0))
    s.took((1.05, 0.0, 0.0))
    assert s.due((1.05, 0.0, math.radians(70)))


def _sugg(label="table", x=1.0, y=2.0, eid=0):
    return Suggestion(eid, label, x, y, 0.0, 0.8, 1.2, (x - 0.86, y, 0.0), 5, 0, 0.75)


def test_store_accept_makes_table_places_and_rename_reject(tmp_path):
    st = LandmarkStore("m1", tmp_path)
    items = st.update([_sugg(), _sugg("door", 5.0, 1.0)])
    assert [o["status"] for o in items] == ["suggested", "suggested"]
    pm = PlaceMap("m1")
    o = st.accept(items[0]["id"], pm, name="Dining Table")
    assert o["status"] == "accepted" and o["name"] == "dining table"
    assert pm.resolve("dining table") is not None and pm.resolve("dining table").anchor is not None
    assert pm.resolve("dining table left end") is not None
    st.rename(items[1]["id"], "kitchen door")
    st.reject(items[1]["id"])
    again = LandmarkStore("m1", tmp_path)  # persisted
    assert again.get(items[1]["id"])["status"] == "rejected" and again.get(items[1]["id"])["name"] == "kitchen door"
    again.update([_sugg("door", 5.05, 1.02)])  # seen again where it was rejected: stays rejected, no new one
    assert len(again.items) == 2 and again.get(items[1]["id"])["status"] == "rejected"
    assert st.accept(items[1]["id"], pm) is None  # a rejected one can't be driven to


def test_grade_counts_found_and_false():
    from roplay.runtime.navigation.house_twin import Landmark

    truth = [Landmark("table", 1.0, 2.0, 0.0, 0.8, 1.2), Landmark("bin", 4.0, 0.0, 0.0, 0.4, 0.4)]
    g = grade([_sugg(x=1.1), _sugg("bin", 0.0, 0.0, eid=1)], truth)
    assert g["found"] == ["table"] and g["n_false"] == 1


def test_budget_words():
    assert budget_words(["a"] * 11, 0.1, 0.8, 8.0, 0.25) == 11
    assert budget_words(["a"] * 11, 0.1, 0.8, 5.0, 0.25) == 4


def test_landmark_cmd_through_the_lane_makes_places(tmp_path):
    """The console's accept / rename / reject through the nav lane's inbox (nav_link.Lane), the store beside places.json."""
    from roplay.runtime.navigation import nav_link
    from roplay.runtime.navigation.landmarks import landmark_cmd, semantic_layer
    from roplay.runtime.navigation.nav_tools import NavTools

    pm = PlaceMap("m2", tmp_path)
    pm.save()
    LandmarkStore("m2", tmp_path).update([_sugg(), _sugg("door", 5.0, 1.0, eid=1)])

    class Driver:
        def pose(self):
            return (0.0, 0.0, 0.0)
    tools = NavTools(pm, Driver())
    status, inbox = tmp_path / "status.json", tmp_path / "inbox.json"
    lane = nav_link.Lane(tools, "m2", str(status), str(inbox), gate=lambda: None)
    nav_link.post(inbox, "landmark", op="accept", id="lm1", name="kitchen table")
    nav_link.post(inbox, "landmark", op="reject", id="lm2")
    nav_link.post(inbox, "landmark", op="accept", id="lm2")
    lane.tick()
    acks = [(a["args"]["op"], a["status"]) for a in lane.acks]
    assert acks == [("accept", "done"), ("reject", "done"), ("accept", "refused")]
    assert pm.resolve("kitchen table") is not None
    layer = semantic_layer(tmp_path, "m2")
    assert {o["id"]: o["status"] for o in layer["landmarks"]} == {"lm1": "accepted", "lm2": "rejected"}
    assert landmark_cmd(None, pm, "accept", "lm1")[0] == "refused"  # no map folder: never answered


def test_accepted_table_place_is_the_reachable_face():
    """A shelf against a wall: its suggestion stands on the room side; the accepted place 'shelf' is that spot."""
    st = LandmarkStore("m3")
    s = Suggestion(0, "shelf", 7.0, 2.25, -math.pi / 2, 0.4, 1.2, (7.0, 2.25 - 0.2 - 0.46, math.pi / 2), 9, 0, 1.2)
    o = st.update([s])[0]
    pm = PlaceMap("m3")
    st.accept(o["id"], pm)
    p = pm.resolve("shelf")
    assert p.pose == pytest.approx((7.0, 1.59, math.pi / 2), abs=1e-3)  # (the store keeps mm / 1e-4 rad)
    assert p.table().depth == pytest.approx(0.4) and p.table().length == pytest.approx(1.2)
