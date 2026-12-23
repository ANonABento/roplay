"""Checkpoint 2 prototype (docs/research/navigation_plan_1212.md §8): named places, go_to in the kinematic twin, the
follow-me controller on a scripted walker, and the voice tools with a stop word. Pure python, a few seconds."""

from __future__ import annotations

import math
import time

import pytest

from roplay.runtime.navigation.base_limits import ARRIVE_POS, ARRIVE_YAW, PED_STOP, Limits
from roplay.runtime.navigation.follow import LOST_LINE
from roplay.runtime.navigation.nav_tools import NavTools, TwinDriver, nav_specs
from roplay.runtime.navigation.places import (EDGE, LEFT_END, RIGHT_END, STANDOFF, PlaceMap, TableBox, nearest_end,
                                              normalise, table_from_eyes, table_spots)
from roplay.runtime.navigation.twin_drive import KinematicBase, Walker, follow, go_to
from roplay.sim.venue import ROBOT_RADIUS, load_venue
from roplay.voice.loop import is_stop, job_interrupt

VENUE = "demo_booth_shelf"  # demo 2's booth with the wire shelf (the shelf drink is demo 2's first action)


@pytest.fixture(scope="module")
def venue():
    return load_venue(VENUE)


def home(v):
    return (v.home.x, v.home.y, v.home.yaw)


# --- places ----------------------------------------------------------------------------------------------------------
def test_names_are_matched_loosely_but_never_guessed(tmp_path):
    pm = PlaceMap("map3", tmp_path)
    pm.teach("The Drink Shelf", (1.0, 2.0, 0.5), aliases=["soda shelf"])
    pm.teach("burrito station", (0.0, -1.0, 0.0))
    assert normalise("the drink-shelf!") == "drink shelf"
    assert pm.resolve("drink shelf").name == "drink shelf"
    assert pm.resolve("the drinks shelf").name == "drink shelf"
    assert pm.resolve("soda shelf").name == "drink shelf"
    assert pm.resolve("burrito").name == "burrito station"
    assert pm.resolve("kitchen") is None
    again = PlaceMap("map3", tmp_path)  # persisted per map id
    assert again.names() == ["burrito station", "drink shelf"] and again.resolve("drink shelf").pose == (1.0, 2.0, 0.5)
    assert PlaceMap("map4", tmp_path).names() == []


def test_table_spots_face_each_side_at_the_standoff():
    t = TableBox(2.0, 0.0, 0.0, depth=1.525, length=2.74)  # a ping pong table, its long side toward the robot
    s = table_spots(t)
    assert s[EDGE][:2] == pytest.approx((2.0 - 1.525 / 2 - STANDOFF, 0.0)) and s[EDGE][2] == pytest.approx(0.0)
    assert s[LEFT_END][:2] == pytest.approx((2.0, 2.74 / 2 + STANDOFF)) and s[LEFT_END][2] == pytest.approx(-math.pi / 2)
    assert s[RIGHT_END][2] == pytest.approx(math.pi / 2)
    assert nearest_end(t, (2.5, 3.0)) == LEFT_END and nearest_end(t, (1.0, -2.0)) == RIGHT_END


def test_a_table_the_eyes_saw_gives_named_spots_and_that_end():
    rect = dict(near_x=0.6, far_x=1.4, y0=-0.5, y1=0.7, yaw=0.0)  # obstacles.table_rect keys, robot frame
    t = table_from_eyes(rect, (1.0, 1.0, math.pi / 2))  # robot at (1, 1) facing +y
    assert (t.x, t.y) == pytest.approx((1.0 - 0.1, 2.0)) and t.yaw == pytest.approx(math.pi / 2)
    assert (t.depth, t.length) == pytest.approx((0.8, 1.2))
    pm = PlaceMap("m")
    pm.add_table("ping pong table", t)
    assert pm.resolve("the edge of the ping pong table").name == "ping pong table"
    assert pm.resolve("ping pong table left end").anchor["spot"] == LEFT_END
    left = pm.resolve("ping pong table left end").pose
    assert pm.resolve_end("ping pong table", (left[0] - 0.5, left[1])).name == "ping pong table left end"
    assert pm.resolve_end("ping pong table right end", (left[0] - 0.5, left[1])).name == "ping pong table left end"


# --- go_to in the twin -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("lim", [Limits.ceiling(), Limits.vendor()], ids=["ceiling", "vendor"])
def test_go_to_every_station_arrives_within_the_bar_and_keeps_the_footprint_clear(venue, lim):
    for name, st in venue.stations.items():
        b = KinematicBase(pose=home(venue), lim=lim)
        r = go_to(b, venue, (st.stand.x, st.stand.y, st.stand.yaw))
        assert r.status == "done", (name, r.why)
        assert r.off[0] <= ARRIVE_POS and r.off[1] <= ARRIVE_YAW
        assert r.min_clear > ROBOT_RADIUS - 0.01, (name, r.min_clear)  # the route's own footprint margin


def test_a_cancel_brakes_within_the_vendor_braking_distance(venue):
    st = venue.stations["shelf"].stand
    lim = Limits.vendor()
    b = KinematicBase(pose=home(venue), lim=lim)
    ticks = iter(range(10_000))
    r = go_to(b, venue, (st.x, st.y, st.yaw), cancel=lambda: next(ticks) >= 60)  # 3 s in: at speed
    assert r.status == "stopped"
    assert 0 < r.brake_m <= lim.stop_distance(lim.vx) + lim.vx * 0.05 + 1e-6


def test_a_person_in_the_way_holds_then_resumes_or_gives_up(venue):
    st = venue.stations["fries"].stand
    goal = (st.x, st.y, st.yaw)
    b0 = KinematicBase(pose=home(venue))
    free = go_to(b0, venue, goal)
    b = KinematicBase(pose=home(venue))
    r = go_to(b, venue, goal, people=lambda t: [(-0.2, -0.9)] if t < 3.0 else [])  # stands on the route for a while
    assert r.status == "done" and r.held_s > 0 and r.t > free.t
    b = KinematicBase(pose=home(venue))
    r = go_to(b, venue, goal, people=lambda t: [(-0.2, -0.9)])  # never moves
    assert r.status == "blocked" and "person" in r.why


# --- follow-me -----------------------------------------------------------------------------------------------------
def walk():  # 1.5 m ahead, walks 3.5 m, turns left 3 m, stops for good
    return Walker([(1.5, 0.0), (5.0, 0.0), (5.0, 3.0)], speed=1.0)


@pytest.mark.parametrize("lim", [Limits.ceiling(), Limits.vendor()], ids=["ceiling", "vendor"])
def test_follow_never_closer_than_the_stop_gap_and_settles_at_it(lim):
    r = follow(KinematicBase(lim=lim), walk(), 30.0)
    assert min(r.gap) >= PED_STOP - 0.02
    assert r.gap[-1] == pytest.approx(PED_STOP, abs=0.3)  # caught up and holding at the gap
    assert r.state[-1] == "holding" and abs(r.v[-1]) < 1e-6 and not r.said


def test_follow_waits_out_a_short_occlusion_and_says_when_it_lost_the_person():
    w = walk()
    w.hidden = [(3.0, 4.0)]  # behind a pillar for a second
    r = follow(KinematicBase(lim=Limits.vendor()), w, 30.0)
    assert "searching" in r.state and r.state[-1] == "holding" and not r.said
    w = walk()
    w.hidden = [(3.0, 60.0)]  # gone
    r = follow(KinematicBase(lim=Limits.vendor()), w, 20.0)
    assert r.state[-1] == "lost" and r.said == [LOST_LINE] and abs(r.v[-1]) < 1e-6


def test_follow_keeps_its_person_when_someone_else_is_in_view():
    w = walk()
    w.hidden = [(2.0, 4.0)]
    other = Walker([(3.5, -3.0), (3.5, 3.0)], speed=1.0, start_s=0.0)  # crosses ~2 m off while ours is hidden
    r = follow(KinematicBase(lim=Limits.vendor()), w, 30.0, others=[other])
    assert r.gap[-1] == pytest.approx(PED_STOP, abs=0.3)


def test_a_stop_word_brakes_follow_within_the_braking_distance():
    lim = Limits.vendor()
    r = follow(KinematicBase(lim=lim), walk(), 12.0, stop_at=4.0)
    assert r.state[-1] == "stopped" and abs(r.v[-1]) < 1e-6
    assert r.brake_m <= lim.stop_distance(lim.vx) + lim.vx * 0.05 + 1e-6


# --- the voice tools ---------------------------------------------------------------------------------------------------
def test_tools_refuse_unknown_places_with_the_list(venue):
    pm = PlaceMap(VENUE)
    tools = NavTools(pm, TwinDriver(KinematicBase(pose=home(venue)), venue))
    r = tools.call("go_to", {"place": "the moon"})
    assert r.status == "refused" and "don't know any places" in r.say
    pm.teach("drink shelf", (0, 0, 0))
    r = tools.call("go_to", {"place": "the moon"})
    assert r.status == "refused" and "I know: drink shelf." in r.say
    assert "drink shelf" in nav_specs(pm)["go_to"].desc


def test_go_to_runs_off_the_turn_and_a_stop_word_stops_the_base(venue):
    pm = PlaceMap(VENUE)
    for name, st in venue.stations.items():
        pm.teach(name, (st.stand.x, st.stand.y, st.stand.yaw))
    said = []
    base = KinematicBase(pose=home(venue), lim=Limits.vendor())
    tools = NavTools(pm, TwinDriver(base, venue, speedup=10.0), on_done=said.append)
    t0 = time.monotonic()
    r = tools.call("go_to", {"place": "the shelf"})
    assert r.status == "done" and r.say == "On my way to the shelf." and time.monotonic() - t0 < 0.05  # never waits
    time.sleep(0.15)
    assert tools.job() == "go_to:shelf"
    heard = "stop"
    assert is_stop(heard) and job_interrupt("stop following me") == "stop word"
    assert tools.stop(f"stop word: {heard!r}")
    res = tools.wait(5.0)
    assert res.status == "stopped" and abs(base.v) < 1e-6 and tools.job() is None and not said
    r = tools.call("go_to", {"place": "counter"})
    tools.wait(10.0)
    assert said == ["I'm at the counter."]


def test_remember_place_teaches_where_it_stands(venue):
    pm = PlaceMap(VENUE)
    base = KinematicBase(pose=(0.3, -0.2, 1.0))
    tools = NavTools(pm, TwinDriver(base, venue))
    r = tools.call("remember_place", {"name": "the burrito station"})
    assert r.status == "done" and pm.resolve("burrito station").pose == pytest.approx((0.3, -0.2, 1.0))
    assert tools.call("remember_place", {"name": "the"}).status == "refused"


def test_follow_tool_ends_on_stop_and_says_lost_otherwise(venue):
    w = walk()
    w.hidden = [(1.0, 600.0)]
    said = []
    tools = NavTools(PlaceMap(VENUE), TwinDriver(KinematicBase(lim=Limits.vendor()), venue, w, speedup=50.0),
                     on_done=said.append)
    assert tools.call("follow").say == "Following you."
    assert tools.wait(10.0).status == "failed" and said == [LOST_LINE]
    tools = NavTools(PlaceMap(VENUE), TwinDriver(KinematicBase(lim=Limits.vendor()), venue, walk(), speedup=20.0),
                     on_done=said.append)
    tools.call("follow")
    time.sleep(0.2)
    assert tools.job() == "follow" and tools.stop("stop word")
    assert tools.wait(5.0).status == "stopped" and said == [LOST_LINE]
