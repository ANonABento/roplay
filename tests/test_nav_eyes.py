"""Checkpoint 2, N5 / N6 in the twin (docs/research/navigation_plan_1212.md §9): places from what the head camera sees
("the edge of the table", "that end of the ping pong table" with the speaker found by the head), the trip and the
LiDAR dock to the spot; the person tracker (head camera + LiDAR torso points) on a walking twin person."""

from __future__ import annotations

import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
from roplay.sim.g2_model import G2_SRC  # noqa: E402

pytestmark = pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")

from roplay.runtime.navigation import n5_twin  # noqa: E402
from roplay.runtime.navigation.person_tracker import GATE0, WALK_MAX, PersonTracker, lidar_people  # noqa: E402
from roplay.runtime.navigation.places import LEFT_END, RIGHT_END, PlaceMap, tidy  # noqa: E402


def test_place_names_are_kept_as_said_and_matched_loosely():
    pm = PlaceMap("m")
    pm.teach("The Fries", (0, 0, 0))
    assert pm.names() == ["fries"] and tidy("The Fries!") == "fries"
    assert pm.resolve("FRIES").name == "fries" and pm.resolve("the fries").name == "fries" and pm.resolve("fry") is None
    pm.teach("the frie", (1, 0, 0))  # the same place said another way: moved, not doubled
    assert pm.names() == ["frie"] and pm.resolve("fries").pose[0] == 1.0


def test_the_dock_at_a_tables_end_uses_the_end_faces_length():
    from roplay.sim.robot import face_length
    from roplay.sim.venue import Pose2D, Table

    t = Table(name="t", pose=Pose2D(x=0, y=0, yaw=0.3), size=(0.6, 1.4), height=0.76)
    assert face_length(t, 0.3) == 1.4 and face_length(t, 0.3 + math.pi) == 1.4  # front, back: its length
    assert face_length(t, 0.3 + math.pi / 2) == 0.6 and face_length(t, 0.3 - math.pi / 2) == 0.6  # an end: its depth


@pytest.mark.parametrize("seed", [0, 1, 3])
def test_the_eyes_table_gives_the_spot_the_words_mean(seed):
    t = n5_twin.table_trial(seed, drive=False)
    assert t.right, (t.got, t.spot_off, t.notes)


@pytest.mark.parametrize("seed", [0, 1])
def test_that_end_of_the_ping_pong_table_is_the_speakers_end(seed):
    t = n5_twin.pingpong_trial(seed, drive=False)
    assert t.want == (LEFT_END if seed % 2 == 0 else RIGHT_END)
    assert t.right and math.dist(t.person_seen, t.person_true) < 0.3, (t.got, t.person_seen, t.person_true, t.notes)


def test_the_trip_and_the_lidar_dock_land_at_the_spoken_spot():
    t = n5_twin.table_trial(1)  # "the left end of the table"
    assert t.right and t.dock_ok and abs(t.dock[0]) <= n5_twin.DOCK_POS and abs(t.dock[2]) < math.radians(1.0), t


# --- the person tracker ------------------------------------------------------------------------------------------------
def test_the_tracker_keeps_its_person_and_refuses_one_outside_the_gate():
    tr = PersonTracker(use_lidar=False)
    assert tr.start(0.0, [(2.0, 0.0), (2.0, 1.5)], (2.0, 0.1))
    o = tr.update(0.0, (0, 0, 0), [(2.0, 0.0)])  # the enrolment frame again: nothing folded in, no speed made up
    assert o.xy == pytest.approx((2.0, 0.0)) and tr.track.vx == 0.0
    for k in range(1, 6):  # walking along +y at 0.5 m/s; someone else stands 1.2 m off
        o = tr.update(0.1 * k, (0, 0, 0), [(2.0, 0.05 * k), (3.2, 0.05 * k)])
        assert o.seen and o.xy[1] == pytest.approx(0.05 * k, abs=0.03)
    o = tr.update(0.6, (0, 0, 0), [(3.2, 0.3)])  # ours hidden this frame: the other is outside the gate
    assert not o.seen and o.source == "predicted" and o.xy[0] == pytest.approx(2.0, abs=0.05)
    assert tr.gate(0.6 + 1.0) == pytest.approx(min(2.0, GATE0 + WALK_MAX * 1.1))
    assert o.head_yaw == pytest.approx(math.atan2(o.xy[1], o.xy[0]))


def test_lidar_torso_clumps_are_people_and_walls_are_not():
    rng = np.random.default_rng(0)
    torso = np.c_[rng.normal(2.0, 0.02, 200), rng.uniform(-0.2, 0.2, 200), rng.uniform(0.8, 1.3, 200)]
    wall = np.c_[np.full(400, 3.5), rng.uniform(-2, 2, 400), rng.uniform(0.8, 1.3, 400)]
    got = lidar_people(np.vstack([torso, wall]), 0.0, (0.0, 0.0, 0.0))
    assert len(got) == 1 and got[0][0] == pytest.approx(2.0 + 0.15, abs=0.03) and abs(got[0][1]) < 0.05


def test_the_tracker_keeps_a_walking_twin_person_within_10_cm():
    from roplay.runtime.navigation.n6_twin import RANGE_BAR, run

    r = run(seed=0, seconds=12.0, cross=False)
    s = r["summary"]["head+lidar"]
    assert s["kept"] and s["range_err_m"]["p95"] <= RANGE_BAR and s["lidar_share"] > 0.9, s
