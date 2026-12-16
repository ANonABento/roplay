"""Console v2 M10 (plan console_redesign_1213 f4; user Q35 voice + hold-to-go, Q36 places by voice and by the map, Q37 the
step pad kept): the nav lane <-> console link (roplay.runtime.navigation.nav_link) and the console's nav desk
(console/navdesk.py). The twin nav lane is the real one (NavTools on the twin's kinematic base on the session's venue);
no robot, no voice process."""

import asyncio
import json
import time

import pytest

pytest.importorskip("aiohttp")
from test_console_server import console  # noqa: E402,F401

from roplay.runtime.g2.console import events, navdesk  # noqa: E402
from roplay.runtime.navigation import nav_link  # noqa: E402
from roplay.runtime.navigation.nav_tools import NavTools  # noqa: E402
from roplay.social import nav_lane  # noqa: E402

SPEEDUP = 40.0  # the twin's clock: a drive across the booth in well under a second


def twin_tools(tmp_path, root=None):
    cfg = {"nav": dict(navdesk.nav_cfg(), speedup=SPEEDUP)}
    driver, venue = nav_lane.twin_driver(cfg)
    places = nav_lane.venue_places(venue, cfg["nav"].get("place_aliases"))
    nav_link.load_taught(places, root)
    return NavTools(places, driver), venue


def lane_of(tmp_path, gate=lambda: None, root=None, clock=time.time):
    tools, venue = twin_tools(tmp_path, root)
    st, ib = str(tmp_path / "nav_live.json"), str(tmp_path / "nav_inbox.json")
    return nav_link.Lane(tools, venue.venue_id, st, ib, gate=gate, clock=clock), st, ib


def until(cond, lane, secs=5.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < secs:
        lane.tick()
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_a_go_from_the_console_drives_the_twin_base_and_the_status_follows(tmp_path):
    lane, st, ib = lane_of(tmp_path)
    lane.tick()
    s = nav_link.read_json(st)
    assert s["job"] is None and s["driver"] == "twin" and nav_link.fresh(s)
    assert {"shelf", "drinks"} <= {p["name"] for p in s["places"]}
    seq = nav_link.post(ib, "go_to", place="drink shelf")  # an alias, matched as the voice's would be
    assert until(lambda: lane.job_name == "go_to:shelf", lane)
    s = nav_link.read_json(st)
    assert s["target"]["name"] == "shelf" and s["start_dist"] > 0.1
    assert s["acks"][-1] == {**s["acks"][-1], "seq": seq, "cmd": "go_to", "status": "done"}
    assert until(lambda: lane.job_name is None, lane, 20)
    lane.write()
    s = nav_link.read_json(st)
    assert s["last"]["job"] == "go_to:shelf" and s["last"]["status"] == "done"
    shelf = next(p for p in s["places"] if p["name"] == "shelf")["pose"]
    assert abs(s["pose"][0] - shelf[0]) < 0.1 and abs(s["pose"][1] - shelf[1]) < 0.1


def test_a_closed_gate_stops_the_base_and_says_so(tmp_path):
    g = [None]
    lane, st, ib = lane_of(tmp_path, gate=lambda: g[0])
    lane.tools.driver.speedup = 1.0  # real time: the gate closes mid-drive
    nav_link.post(ib, "go_to", place="trash")
    assert until(lambda: lane.job_name is not None, lane)
    g[0] = ("pause", "console PAUSE")
    assert until(lambda: lane.job_name is None, lane)
    lane.write()
    last = nav_link.read_json(st)["last"]
    assert last["status"] == "stopped" and "PAUSE" in last["why"]


def test_commands_from_before_the_lane_and_late_ones_never_run(tmp_path):
    ib = str(tmp_path / "nav_inbox.json")
    nav_link.post(ib, "go_to", place="shelf")  # before the lane: history
    lane, st, _ = lane_of(tmp_path)
    lane.tick()
    assert lane.job_name is None and lane.acks == []
    nav_link.post(ib, "go_to", place="shelf", clock=lambda: time.time() - nav_link.CMD_MAX_AGE_S - 1)
    lane.tick()
    assert lane.job_name is None and lane.acks[-1]["status"] == "stale"


def test_unknown_place_is_the_lanes_own_refusal(tmp_path):
    lane, st, ib = lane_of(tmp_path)
    nav_link.post(ib, "go_to", place="moon")
    lane.tick()
    a = lane.acks[-1]
    assert a["status"] == "refused" and "don't know a place called" in a["say"] and "shelf" in a["say"]
    assert navdesk.lane_fix(a["say"])["page"] == "places"


def test_places_taught_by_the_console_persist_for_the_next_session(tmp_path):
    root = tmp_path / "places"
    lane, st, ib = lane_of(tmp_path, root=root)
    changed = []
    lane.on_places = lambda: changed.append(1)
    nav_link.post(ib, "teach", name="The Window", pose=[1.0, 1.5, 0.0])
    lane.tick()
    assert lane.acks[-1]["status"] == "done" and changed
    nav_link.post(ib, "teach", name="here spot")  # no pose: where the base stands (remember_place)
    nav_link.post(ib, "forget", name="shelf")  # a venue station: refused
    lane.tick()
    assert [a["status"] for a in lane.acks[-2:]] == ["done", "refused"]
    f = nav_link.places_file(root, lane.map_id)
    saved = {p["name"] for p in json.loads(f.read_text())["places"] if p["kind"] != "station"}
    assert saved == {"window", "here spot"}
    tools2, _ = twin_tools(tmp_path, root)  # the next session's lane
    assert tools2.places.resolve("window").pose == (1.0, 1.5, 0.0)
    assert tools2.places.resolve("shelf").kind == "station"


def test_go_block_matrix():
    ok = dict(lane_live=True, offered=True, real=False, scenario="social", gate=None, homing=None,
              places=["shelf"], place="shelf")
    assert navdesk.go_block(**ok) is None
    assert navdesk.go_block(**{**ok, "real": True})[1] == "real"
    assert navdesk.go_block(**{**ok, "lane_live": False})[1] == "no_lane"
    assert "this session is cleanup" in navdesk.go_block(**{**ok, "lane_live": False, "scenario": "cleanup"})[0]
    assert navdesk.go_block(**{**ok, "gate": ("pause", "x")})[0].startswith("PAUSED")
    assert "GO first" in navdesk.go_block(**{**ok, "gate": ("start", "x")})[0]
    assert navdesk.go_block(**{**ok, "homing": "driving the base"})[1] == "gate"
    assert navdesk.go_block(**{**ok, "place": "moon"})[1] == "place"
    assert navdesk.go_block(**{**ok, "place": None}) is None  # follow: no place


def _desk(c, tmp_path):
    env = {nav_link.STATUS_ENV: str(tmp_path / "nav_live.json"), nav_link.INBOX_ENV: str(tmp_path / "nav_inbox.json")}
    d = c.navdesk = navdesk.NavDesk(c, env=env)
    return d, env


def _refusals(ws, source="nav"):
    return [m for m in ws.sent if m.get("t") == "event" and m.get("kind") == "refusal" and m.get("source") == source]


def test_go_with_no_nav_session_is_refused_to_every_page_with_its_fix(console, tmp_path):
    c, ws, gate, run = console
    d, _ = _desk(c, tmp_path)
    other = type(ws)()
    c.clients.add(other)
    run({"cmd": "nav_go", "place": "shelf"})
    for page in (ws, other):
        r = _refusals(page)
        assert len(r) == 1 and r[0]["cmd"] == "nav_go" and "no nav lane" in r[0]["why"]
        assert r[0]["fix"]["page"] == "robot/settings/nav"


def test_the_console_go_reaches_the_lane_and_the_lanes_no_comes_back(console, tmp_path):
    c, ws, gate, run = console
    d, env = _desk(c, tmp_path)
    lane = nav_link.Lane(twin_tools(tmp_path)[0], "demo_booth_shelf", env[nav_link.STATUS_ENV], env[nav_link.INBOX_ENV])
    lane.tick()
    c.session = {"scenario": "social", "arm": "twin"}
    gate.start("test")  # START: GO first
    run({"cmd": "nav_go", "place": "shelf"})
    assert "GO first" in _refusals(ws)[-1]["why"]
    gate.rearm()
    gate.heartbeat()  # open (a session after GO)
    run({"cmd": "nav_go", "place": "moon"})  # the console's own check: not a place on this map
    assert _refusals(ws)[-1]["fix"]["page"] == "places"
    asyncio.run(d.tick())  # (the first read is history)
    run({"cmd": "nav_go", "place": "shelf"})
    assert nav_link.read_json(env[nav_link.INBOX_ENV])["cmds"][-1]["args"] == {"place": "shelf"}
    lane.tick()
    assert lane.job_name == "go_to:shelf"
    asyncio.run(d.tick())
    assert c.navdesk.job() == "go_to:shelf"
    run({"cmd": "place_forget", "name": "shelf"})  # the console passes it on; the lane owns the answer
    lane.tick()
    asyncio.run(d.tick())
    r = _refusals(ws)[-1]
    assert r["why"] == "the base said no: 'shelf' is a venue station (it comes from the venue file)"
    assert r["cmd"] == "place_forget" and r["fix"]["page"] == "places"
    assert any(m.get("t") == "nav" and m.get("live") and m.get("job") == "go_to:shelf" for m in ws.sent)
    run({"cmd": "nav_stop"})  # any page; the base brakes, then the job ends
    assert until(lambda: lane.job_name is None, lane)
    assert lane.last["status"] in ("stopped", "done")


def test_nav_go_needs_the_lease_and_stop_does_not():
    assert "nav_go" in events.LEASED_CMDS and "nav_follow" in events.LEASED_CMDS and "nav_stop" in events.FREE_CMDS
    lease = events.Lease()
    lease.take("p1")
    assert lease.check("p2", "nav_go") and lease.check("p2", "nav_stop") is None
    assert events.owner_of(None, None, True, True, nav_job="go_to:shelf") == {"kind": "nav", "label": "nav: go to shelf"}


def test_places_taught_on_the_map_with_no_session(console, tmp_path):
    c, ws, gate, run = console
    d, _ = _desk(c, tmp_path)
    run({"cmd": "place_teach", "name": "Window", "x": 1.2, "y": 0.8, "yaw": 1.57})
    names = {p["name"]: p for p in d.places()}
    assert names["window"]["kind"] == "taught" and names["shelf"]["kind"] == "station"
    assert "drink shelf" in names["shelf"]["aliases"]
    run({"cmd": "place_teach", "name": "here"})  # no pose and no lane: refused with why
    assert "click the map" in _refusals(ws)[-1]["why"]
    run({"cmd": "place_teach", "name": "shelf", "x": 1, "y": 1})
    assert "venue station" in _refusals(ws)[-1]["why"]
    run({"cmd": "place_teach", "name": "far", "x": 99, "y": 1})
    assert "off the map" in _refusals(ws)[-1]["why"]
    run({"cmd": "place_forget", "name": "window"})
    assert "window" not in {p["name"] for p in d.places()}


def test_the_map_is_the_session_venue():
    m = navdesk.venue_map(navdesk.nav_cfg()["venue"])
    assert m["map_id"] == "demo_booth_shelf" and m["size"][0] > 1 and m["tables"] and m["stations"]
    assert "relocalisation" in m["source"]


def test_session_env_turns_the_lane_and_its_link_on(console):
    c, ws, gate, run = console
    env = c.session_env()
    assert env["ROPLAY_NAV"] == "0" and env[nav_link.LINK_ENV] == "1" and env[nav_link.PLACES_ENV].endswith("places")
    run({"cmd": "set", "key": "nav", "value": "on"})
    assert c.session_env()["ROPLAY_NAV"] == "1"
    run({"cmd": "set", "key": "nav", "value": "maybe"})
    assert any("nav is one of" in m.get("why", "") for m in ws.sent if m.get("kind") == "refusal")


def test_a_places_stand_off_and_final_spots_pass_through_tolerantly():
    """nav4: the arrive step adds a stand-off (where the vendor's planner stops, clear of the furniture) and a final spot
    (the dock's stance); the console passes them on as they come (Places reads them tolerantly, navmap placeSpots)."""
    import types

    m = {"stations": [{"name": "shelf", "pose": [0, 0, 0], "kind": "station"}]}
    taught = {"places": [{"name": "table", "pose": [1, 0, 0], "kind": "table", "standoff": [0.4, 0, 0], "final": [1, 0, 0]},
                         {"name": "window", "pose": [2, 0, 0], "kind": "taught"}]}
    got = {p["name"]: p for p in navdesk.merged_places(m, taught, {})}
    assert got["table"]["standoff"] == [0.4, 0, 0] and got["table"]["final"] == [1, 0, 0]
    assert "standoff" not in got["window"] and "standoff" not in got["shelf"]
    p = types.SimpleNamespace(name="table", pose=(1, 0, 0), kind="table", aliases=[], anchor={"approach": (0.5, 0, 0)})
    assert nav_link.place_dict(p)["approach"] == [0.5, 0.0, 0.0]
    q = types.SimpleNamespace(name="w", pose=(1, 0, 0), kind="taught", aliases=[], anchor=None)
    assert set(nav_link.place_dict(q)) == {"name", "pose", "kind", "aliases"}  # today's places: unchanged
