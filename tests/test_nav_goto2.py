"""nav-goto2: the clearance speed law, the latency in the watch's band, go_to's lead-in and the smart mode's envelope
cap, the stall-started squeeze that stays plain until through, place_words in go_to (asks on a tie), the seek's memory
step, room1 from map 4 with the old room behind a flag. Pure / fast: the bench is scripts/nav_simbench.py."""

from __future__ import annotations

import math

import numpy as np
import pytest

from roplay.runtime.navigation import goto2, smooth
from roplay.runtime.navigation.base_limits import Limits
from roplay.runtime.navigation.watch import FOOTPRINT, stopping_distance


def test_clear_speed_stops_inside_the_gap_with_latency():
    for gap in (0.06, 0.1, 0.2, 0.4, 0.8, 1.5):
        v = goto2.clear_speed(gap)
        assert goto2.stop_distance(v) + goto2.CLEAR_MARGIN <= gap + 1e-9
        assert goto2.stop_distance(v + 0.01) + goto2.CLEAR_MARGIN > gap  # (the fastest such)
    assert goto2.clear_speed(0.04) == 0.0 and goto2.clear_speed(math.inf) == math.inf


def test_room_speed_is_never_faster_than_before(monkeypatch):
    lim = Limits.ceiling()
    for room in np.linspace(0.0, 2.0, 41):
        assert goto2.room_speed(lim, room) <= lim.v_for_room(room) + 1e-12
    monkeypatch.setenv(goto2.CLEAR_ENV, "0")
    assert goto2.room_speed(lim, 0.3) == lim.v_for_room(0.3)


def test_the_stop_band_counts_the_command_latency(monkeypatch):
    from roplay.runtime.navigation.watch import ObstacleWatch
    from roplay.runtime.navigation.fake_vendor import BASE_Z, FakeWorld

    w = ObstacleWatch(FakeWorld().profile(), BASE_Z)
    d = stopping_distance(0.7) + 0.7 * 0.15 - 0.02  # inside the band only with the latency term
    pts = _wall(FOOTPRINT[0] + d, -0.3, 0.3)

    def stops(n=2):
        w.reset()
        v = None
        for _ in range(n):
            v = w.update([], (1.0, 0.0), 0.7, 9.0, extra=pts)
        return v.stop
    assert stops()
    monkeypatch.setenv(goto2.CLEAR_ENV, "0")
    assert not stops()
    assert stopping_distance(0.7) == pytest.approx(0.49 + 0.05 + 0.14)  # (the function itself unchanged)


def test_flags_off_by_default(monkeypatch):
    for k in (goto2.GOTO2_ENV, "ROPLAY_NAV_SEEK", "ROPLAY_PLACE_WORDS", "ROPLAY_ROOM1_OLD"):
        monkeypatch.delenv(k, raising=False)
    from roplay.runtime.navigation import nav_tools, seek

    # 12-18 user: place words on by default (ROPLAY_PLACE_WORDS=0 for the old resolver)
    assert not goto2.goto2_on() and not seek.seek_on() and nav_tools.place_words_on() and goto2.clear_on()


def test_lead_in_leaves_the_face_beyond_the_hold_gap():
    from roplay.runtime.navigation.places import STANDOFF, Place

    goal = (1.0, 2.0, math.pi / 2)
    p = Place("table", goal, "table", anchor={"x": 1.0, "y": 2.8, "yaw": 0.0, "depth": 0.6, "length": 1.2})
    li = goto2.lead_in(goal, p, (1.0, 1.7, math.pi / 2))
    face = STANDOFF + math.dist(li[:2], goal[:2])  # the face ahead of the lead-in
    assert face - FOOTPRINT[0] == pytest.approx(smooth.HOLD_GAP + goto2.LEAD_SPARE)
    assert li[2] == goal[2] and li[1] < goal[1]
    plain = Place("home", (0.0, 0.0, 0.0))
    assert goto2.lead_in((0.0, 0.0, 0.0), plain, (0.0, 0.0, 0.0)) == (0.0, 0.0, 0.0)


def _wall(x, y0, y1, step=0.02):
    ys = np.arange(y0, y1, step)
    return np.c_[np.full(len(ys), x), ys]


def test_envelope_cap_follows_the_vendor_slope_and_holds_beside():
    beside_out = np.c_[np.linspace(-0.3, 0.3, 30), np.full(30, FOOTPRINT[2] + smooth.VENDOR_SIDE + 0.05)]
    assert goto2.envelope_gap(beside_out) == math.inf  # (outside the envelope: no cap)
    beside_in = np.c_[np.linspace(-0.3, 0.3, 30), np.full(30, FOOTPRINT[2] + smooth.VENDOR_SIDE - 0.05)]
    assert goto2.envelope_gap(beside_in) == 0.0 and goto2.envelope_cap(0.0) == 0.0
    ahead = _wall(FOOTPRINT[0] + 0.7, -0.3, 0.3)
    g = goto2.envelope_gap(ahead)
    assert g == pytest.approx(0.7, abs=0.01)
    assert goto2.envelope_cap(g) == pytest.approx(goto2.ENV_K * (g - goto2.ENV_HOLD))


def test_a_stall_started_squeeze_stays_plain_until_through():
    jambs = np.vstack([np.c_[np.full(5, 0.5), np.full(5, 0.40)], np.c_[np.full(5, 0.5), np.full(5, -0.40)]])  # few pts
    sq = smooth.Squeeze(True)
    sq.update(0.0, jambs, 3.0, stalled=True, xy=(0.0, 0.0))
    assert sq.want_plain and sq.stall_from == (0.0, 0.0)
    sq.switched(True)
    clear = np.zeros((0, 2))
    t = 0.1
    for x in np.arange(0.0, smooth.STALL_THROUGH_M - 0.05, 0.1):  # crawling: not through yet -> stays plain
        assert sq.update(t, clear, 3.0, xy=(x, 0.0)).want_plain
        t += smooth.SQUEEZE_EXIT_S
    sq.update(t, clear, 3.0, xy=(smooth.STALL_THROUGH_M + 0.01, 0.0))
    assert sq.stall_from is None
    assert not sq.update(t + smooth.SQUEEZE_EXIT_S + 0.01, clear, 3.0, xy=(smooth.STALL_THROUGH_M + 0.1, 0.0)).want_plain


def test_place_words_in_go_to_asks_on_a_tie(monkeypatch):
    from roplay.runtime.navigation.nav_tools import NavTools
    from roplay.runtime.navigation.places import PlaceMap

    class D:
        def pose(self):
            return (0.0, 0.0, 0.0)

        def go_to(self, goal, cancel):
            return type("R", (), {"status": "done", "why": ""})()

    pm = PlaceMap("t", None)
    pm.teach("table", (1.0, 0.0, 0.0), kind="station")
    pm.teach("table 2", (4.0, 0.0, 0.0), kind="station")
    pm.teach("conveyor belt", (0.0, 3.0, 1.57), kind="station")
    tools = NavTools(pm, D())
    monkeypatch.setenv("ROPLAY_PLACE_WORDS", "1")
    r = tools.go_to("go to the table")
    assert r.status == "refused" and r.say.startswith("Which table") and r.data["ask"]
    r = tools.go_to("take me to the assembly line")
    assert r.status == "done" and "conveyor belt" in r.say
    tools.stop("test")
    monkeypatch.setenv("ROPLAY_PLACE_WORDS", "0")
    assert tools.go_to("take me to the assembly line").status == "refused"  # (the old resolver: not a known name)


def test_seek_takes_the_landmark_memory_first(tmp_path):
    from roplay.runtime.navigation import seek
    from roplay.runtime.navigation.landmarks import LandmarkStore
    from roplay.runtime.navigation.places import PlaceMap

    st = LandmarkStore("m", tmp_path)
    st.items = [{"id": "l1", "label": "shelf", "name": "shelf", "x": 3.0, "y": 0.0, "status": "suggested",
                 "stand": [2.3, 0.0, 0.0], "depth": 0.4, "length": 1.0, "yaw": 0.0, "hits": 3, "misses": 0}]
    st.save()

    class NoDrive:
        def pose(self):
            raise AssertionError("the memory step drives nowhere")
    r = seek.seek(NoDrive(), None, "shelf", "m", tmp_path, PlaceMap("m", tmp_path), lambda: [], None, 0.0)
    assert r.status == "found" and r.how == "memory"


def test_room1_is_map4_and_the_old_room_stays_behind_a_flag(monkeypatch):
    from roplay.runtime.navigation import room1_twin as rt
    from roplay.runtime.navigation.simbench_room1 import MAP_DIR

    old = rt.room1(old=True)
    assert old.rooms == [rt.OLD_ROOM]
    monkeypatch.setenv(rt.OLD_ENV, "1")
    assert rt.room1().rooms == [rt.OLD_ROOM]
    monkeypatch.delenv(rt.OLD_ENV)
    if not (MAP_DIR / "map.pcd").exists():
        pytest.skip("map 4's files are not here (data/ is never committed)")
    h = rt.room1()
    assert h.rooms == [rt.ROOM] and {lm.label for lm in h.landmarks} == {"table", "conveyor belt", "shelf"}
    assert rt.TABLE["confirmed"] is False  # (the 0.87 m top may be the conveyor)
    assert not any(s.kind in ("person", "clutter", "clutter_low") for s in h.solids)


def test_a_blocked_spot_moves_along_the_face_away_from_the_blocker():
    from roplay.runtime.navigation.places import Place

    goal = (0.0, 0.0, 0.0)  # facing +x: the face 0.46 m ahead, running along y
    p = Place("conveyor belt", goal, "table", anchor={"x": 0.76, "y": 0.0, "yaw": 0.0, "depth": 0.6, "length": 3.0,
                                                     "spot": "edge"})
    g, li = goto2.spot_away_from(goal, p, goal, (0.3, 0.1))  # something just ahead, a little to the left
    assert g[1] < -0.3 and g[0] == pytest.approx(0.0) and g[2] == 0.0  # moved right along the face
    assert li[1] == pytest.approx(g[1]) and li[0] < g[0]
    assert goto2.spot_away_from(goal, p, goal, None)[0] == goal
    short = Place("shelf", goal, "table", anchor={"x": 0.6, "y": 0.0, "yaw": 0.0, "depth": 0.3, "length": 0.6})
    assert goto2.spot_away_from(goal, short, goal, (0.3, 0.1))[0] == goal  # (no room along a short face)
