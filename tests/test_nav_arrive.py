"""Arriving near furniture (nav4 step `arrive`: roplay.runtime.navigation.arrive + real_nav.arrive_at): the stand-off
pose the vendor will plan to, the place keeping it, and the 12-15 case (home 0.57 m from a table edge: the vendor said
"No valid path") replayed on the fake vendor: refused before, arrived within 3 cm now."""

from __future__ import annotations

import math
import threading

import numpy as np
import pytest

from roplay.runtime.navigation import arrive as ar
from roplay.runtime.navigation.fake_vendor import Box, fake_driver
from roplay.runtime.navigation.places import PlaceMap, TableBox

EDGE_1215 = 0.57  # m, home -> the table edge on the robot (12-15)


def _table_ahead(gap: float = EDGE_1215) -> TableBox:
    return TableBox(gap + 0.4, 0.0, 0.0, 0.8, 1.2)  # depth 0.8 along +x, its near edge `gap` ahead of the origin


def test_the_vendor_margin_is_derived_and_the_robot_point_agrees():
    assert ar.VENDOR_GOAL_CLEAR == pytest.approx(0.62)
    assert ar.VENDOR_GOAL_CLEAR > EDGE_1215  # refused on the robot at 0.57: consistent
    assert ar.STANDOFF_CLEAR > ar.VENDOR_GOAL_CLEAR


def test_standoff_backs_off_along_the_facing_until_clear_and_keeps_the_heading():
    outline = ar.box_outline(_table_ahead())
    so = ar.standoff_pose((0.0, 0.0, 0.0), outline)
    assert so is not None and so[1] == pytest.approx(0.0) and so[2] == 0.0 and so[0] < 0.0
    assert ar.clearance(so[:2], outline) >= ar.STANDOFF_CLEAR
    assert ar.clearance((so[0] + ar.STANDOFF_STEP, 0.0), outline) < ar.STANDOFF_CLEAR  # the nearest clear one


def test_a_clear_place_is_its_own_standoff_and_a_boxed_in_one_has_none():
    assert ar.standoff_pose((0.0, 0.0, 0.3), ar.box_outline(_table_ahead(1.5))) == (0.0, 0.0, 0.3)
    ring = np.array([[0.5 * math.cos(a), 0.5 * math.sin(a)] for a in np.linspace(0, 2 * math.pi, 200)])
    assert ar.standoff_pose((0.0, 0.0, 0.0), ring, max_back=0.1) is None


def test_furniture_behind_the_facing_backs_off_another_way():
    # the table behind the spot (the robot faces away from it): straight back is blocked, forward clears
    t = TableBox(-(EDGE_1215 + 0.4), 0.0, 0.0, 0.8, 1.2)
    so = ar.standoff_pose((0.0, 0.0, 0.0), ar.box_outline(t))
    assert so is not None and so[0] > 0.0 and ar.clearance(so[:2], ar.box_outline(t)) >= ar.STANDOFF_CLEAR


def test_arrive_mode_defaults_to_standoff():
    assert ar.arrive_mode({}) == ar.STANDOFF and ar.arrive_mode({ar.ARRIVE_ENV: "direct"}) == ar.DIRECT


def test_table_places_store_their_standoff_and_it_survives_a_reload(tmp_path):
    pm = PlaceMap("m", tmp_path)
    places = pm.add_table("counter", _table_ahead(1.0))
    assert all(p.standoff is not None for p in places)
    edge = pm.places["counter"]
    assert math.dist(edge.standoff[:2], edge.pose[:2]) > 0.1  # 0.46 m from a face is inside the vendor's margin
    again = PlaceMap("m", tmp_path)
    assert again.places["counter"].standoff == pytest.approx(edge.standoff)


@pytest.fixture
def replay_1215(monkeypatch):
    """The fake vendor with a table 0.57 m ahead of home (the map origin), the base 2 m back from it."""
    made = []

    def make(mode: str):
        monkeypatch.setenv(ar.ARRIVE_ENV, mode)
        d, w, g = fake_driver(speedup=10.0)
        made.append((d, w))
        t = _table_ahead()
        w.obstacles = [Box(t.x, t.y, t.depth / 2, t.length / 2, 0.75)]
        w.put((-2.0, 0.5, 0.2))
        w.wait(threading.Event(), 1.2)  # (the speed windows must not span the jump)
        return d, w, PlaceMap("m").teach("home", (0.0, 0.0, 0.0))
    yield make
    for d, w in made:
        d.close()
        w.close()


def test_the_1215_home_was_refused_by_the_vendor_before_nav4(replay_1215):
    d, w, home = replay_1215(ar.DIRECT)
    r = d.go_to(home.pose, threading.Event(), place=home)
    assert r.status != "done" and ar.NO_PATH in r.why, r.why


def test_the_1215_home_is_reached_by_standoff_and_final_approach(replay_1215):
    d, w, home = replay_1215(ar.STANDOFF)
    r = d.go_to(home.pose, threading.Event(), place=home)
    assert r.status == "done", (r.why, r.events)
    assert math.dist(w.true[:2], (0.0, 0.0)) <= ar.ARRIVE_FINE_POS
    assert home.standoff is not None and ar.clearance(home.standoff[:2], ar.box_outline(_table_ahead())) >= \
        ar.STANDOFF_CLEAR - ar.LIDAR_RANGE_NOISE * 3  # worked out from the LiDAR on the way, kept on the place
    assert any(n == "request_chassis_control" for _, n in w.calls)  # the final leg by our velocity loop


# --- review nav4 ------------------------------------------------------------------------------------------------------
def test_a_place_in_the_open_keeps_the_go_to_bar_under_standoff(monkeypatch):
    """Review nav4: a place with no stand-off and no table (open floor) needs no final approach: the vendor's own
    arrival is judged by the go_to bar (ARRIVE_POS 5 cm), not the stand-off bar (3 cm). 12-15: the vendor arrived 1.4-3.6
    cm off; a 4 cm parking roll was 'failed' under the standoff default before the fix."""
    from roplay.runtime.navigation.base_limits import ARRIVE_POS

    monkeypatch.setenv(ar.ARRIVE_ENV, ar.STANDOFF)
    d, w, _ = fake_driver(speedup=10.0)
    try:
        w.park_roll = 0.04  # between the two bars
        assert ar.ARRIVE_FINE_POS < w.park_roll < ARRIVE_POS
        spot = PlaceMap("m").teach("shelf", (1.0, 0.0, 0.0))
        r = d.go_to(spot.pose, threading.Event(), place=spot)
        assert r.status == "done", (r.why, r.events)
        assert not any(n == "request_chassis_control" for _, n in w.calls)  # no final approach in the open
    finally:
        d.close()
        w.close()
