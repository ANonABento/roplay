"""Venue files and made-up booths: the robot fits everywhere and can drive to every station."""

import math

import numpy as np
import pytest

from roplay.sim.venue import ROBOT_RADIUS, Pose2D, jitter, load_venue, random_booth


def test_demo_booth_loads_and_is_usable():
    v = load_venue("demo_booth")
    assert set(v.stations) == {"counter", "drinks", "fries", "burgers", "trash"}
    assert v.check() == []
    # stand spots: robot faces its table, front edge `standoff` ahead
    for st in v.stations.values():
        if st.table:
            t = v.tables[st.table]
            fx, fy = t.to_world(0, 0)
            assert math.dist((st.stand.x, st.stand.y), (fx, fy)) == pytest.approx(v.standoff)
            assert st.stand.yaw == pytest.approx(t.pose.yaw)


def test_check_catches_a_blocked_station_and_an_unreachable_one():
    v = load_venue("demo_booth")
    bad = v.model_copy(deep=True)
    bad.stations["trash"].stand = Pose2D(x=1.25, y=-1.1, yaw=0)  # inside the bin
    assert any("trash" in p for p in bad.check())
    walled = v.model_copy(deep=True)
    walled.tables["counter"].size = (0.6, 3.0)  # counter spans the booth...
    walled.tables["counter"].pose.x = 0.3  # ...and cuts it in half
    assert walled.check()


@pytest.mark.parametrize("seed", range(30))
def test_jittered_demo_booth_stays_usable(seed):
    v = jitter(load_venue("demo_booth"), np.random.default_rng(seed))
    assert v.check() == []


@pytest.mark.parametrize("seed", range(30))
def test_random_booths_are_usable(seed):
    v = random_booth(np.random.default_rng(seed))
    assert v.check() == []
    assert 2.6 <= v.size[0] <= 3.6 and 2.6 <= v.size[1] <= 3.6
    for st in v.stations.values():
        assert float(v.clearance(st.stand.x, st.stand.y)) >= ROBOT_RADIUS
