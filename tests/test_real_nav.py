"""The robot's base driver (roplay.runtime.navigation.real_nav) on the fake vendor GDK (fake_vendor): go_to by
normal_navi under the gate and the dead-man, the stop word, PAUSE / RESUME, the vendor's and our watch's blocks,
localisation, the speed rule, follow by velocity mode (and its fallback), the twist watchdog, places on the robot's
map, and the wiring into NavTools, the console link and the session (12-14). The fake runs 10-20x faster than the
wall clock; no robot, no GDK."""

from __future__ import annotations

import math
import threading
import time
import types

import numpy as np
import pytest

from roplay.runtime.navigation import real_nav
from roplay.runtime.navigation.base_limits import ARRIVE_POS, PED_STOP, Limits
from roplay.runtime.navigation.fake_vendor import Box, FakeWorld, fake_driver
from roplay.runtime.navigation.follow import LOST_LINE
from roplay.runtime.navigation.vendor_nav import VendorNav, cloud_bytes, decode_cloud, loc_of, pose_of


@pytest.fixture
def made():
    out = []

    def make(**kw):
        d, w, g = fake_driver(**kw)
        out.append((d, w))
        return d, w, g
    yield make
    for d, w in out:
        d.close()
        w.close()


def _run(fn, *a):
    """Run fn(*a, ev) on a thread; returns (thread, ev, box) with box["r"] the result."""
    ev, box = threading.Event(), {}
    t = threading.Thread(target=lambda: box.__setitem__("r", fn(*a, ev)), daemon=True)
    t.start()
    return t, ev, box


def _until(w, cond, sim_s=30.0):
    t0 = w.clock()
    while not cond():
        if w.clock() - t0 > sim_s:
            return False
        time.sleep(0.002)
    return True


# --- the vendor adapter ----------------------------------------------------------------------------------------------
def test_vendor_parsers_take_the_shapes_the_gdk_may_return():
    ns = types.SimpleNamespace
    q = ns(x=0.0, y=0.0, z=math.sin(0.4), w=math.cos(0.4))
    assert pose_of(ns(position=ns(x=1.0, y=2.0, z=0.0), orientation=q)) == pytest.approx((1.0, 2.0, 0.8))
    assert pose_of(ns(pose=ns(position=ns(x=1.0, y=2.0), orientation=q))) == pytest.approx((1.0, 2.0, 0.8))
    assert pose_of({"position": {"x": 1, "y": 2}, "orientation": {"x": 0, "y": 0, "z": 0, "w": 1}}) == (1.0, 2.0, 0.0)
    assert pose_of([0.5, 0.25, 0.1]) == (0.5, 0.25, 0.1) and pose_of(None) is None and pose_of(ns(a=1)) is None
    assert loc_of(ns(loc_state=0, loc_confidence=72)) == (0, 72.0) and loc_of({"loc_state": 1}) == (1, None)
    pts = np.array([[1.0, 2.0, 0.3], [0.0, 0.0, 0.0], [3.0, -1.0, 0.2]], np.float32)
    got = decode_cloud(ns(point_step=22, data=cloud_bytes(pts)))
    assert got.shape == (2, 3) and np.allclose(got, pts[[0, 2]])  # the all-zero point is dropped (no return)
    assert decode_cloud(ns(point_step=16, data=b"")) is None


# --- go_to ---------------------------------------------------------------------------------------------------------
def test_go_to_one_metre_arrives_within_the_bar_and_measures_the_vendor_speed(made):
    d, w, g = made()
    r = d.go_to((1.0, 0.0, 0.0), threading.Event())
    assert r.status == "done" and r.off[0] <= ARRIVE_POS and r.off[1] <= math.radians(3.0), r.why
    assert 0.6 < r.max_speed < 0.8  # normal_navi drives at the vendor's 0.7 m/s: measured from the map pose
    b = d.budget.summary()
    assert b["pose_poll_ms"]["n"] > 10 and b["watch_ms"]["n"] > 5
    assert g.owner is None and g.actives > 0  # the one-mover lock given back; MOVING written each tick


@pytest.mark.parametrize("setup, words", [
    (lambda w, g: setattr(w, "charger", 1), "charger"),
    (lambda w, g: setattr(w, "chassis_error", 3), "chassis_error 3"),
    (lambda w, g: setattr(w, "localised", False), "not sure where I am"),
    (lambda w, g: setattr(g, "deadman", False), "no dead-man"),
])
def test_go_to_is_refused_before_anything_is_sent(made, setup, words):
    d, w, g = made()
    setup(w, g)
    d.poses.poll()
    r = d.go_to((1.0, 0.0, 0.0), threading.Event())
    assert r.status in ("refused", "stopped") and words in r.why, r.why
    assert not any(n == "normal_navi" for _, n in w.calls)


def test_the_ceiling_refuses_normal_navi_unless_supervised_and_the_arms_must_be_in_carry(made):
    d, w, g = made(supervised=False)
    r = d.go_to((1.0, 0.0, 0.0), threading.Event())
    assert r.status == "refused" and "0.7 m/s" in r.why and real_nav.SUPERVISED_ENV in r.why
    d2, w2, _ = made(lim=Limits.vendor(), supervised=False)  # after N4 the user may pick the vendor's speed
    assert d2.go_to((0.5, 0.0, 0.0), threading.Event()).status == "done"
    d3, w3, _ = made(arms_ok=lambda: "the right hand is 0.7 m out")
    r = d3.go_to((1.0, 0.0, 0.0), threading.Event())
    assert r.status == "refused" and "carry pose" in r.why


def test_no_lidar_no_motion(made):
    d, w, g = made()
    d.guard = None
    r = d.go_to((1.0, 0.0, 0.0), threading.Event())
    assert r.status == "refused" and "obstacle watch" in r.why


def test_a_stop_word_cancels_at_once_and_the_base_brakes(made):
    d, w, g = made()
    th, ev, box = _run(d.go_to, (2.5, 0.0, 0.0))
    assert _until(w, lambda: d.poses.speed() > 0.5)
    ev.set()
    th.join(10)
    r = box["r"]
    assert r.status == "stopped" and r.stop_ms < 50  # stop word -> cancel_task sent (the GDK call itself included)
    assert 0.1 < r.brake_m < 0.45  # 0.7 m/s at 1.0 m/s^2: 0.245 m + a call and a tick
    assert w.task.state == 7 and d.poses.speed() < 0.05


def test_pause_pauses_the_task_and_resume_finishes_it(made):
    d, w, g = made()
    th, ev, box = _run(d.go_to, (2.0, 0.0, 0.0))
    assert _until(w, lambda: d.poses.speed() > 0.4)
    g.pause("operator")
    assert _until(w, lambda: w.task.state == 4)
    x_paused = w.map_pose()[0]
    t0 = w.clock()
    while w.clock() - t0 < 1.0:
        time.sleep(0.005)
    assert abs(w.map_pose()[0] - x_paused) < 0.01  # held
    g.resume()
    th.join(20)
    r = box["r"]
    assert r.status == "done" and any("paused" in e for e in r.events) and any("resumed" in e for e in r.events)


def test_pause_without_a_vendor_pause_cancels_and_resume_sends_the_goal_again(made):
    d, w, g = made()
    w.pause_ok = False
    th, ev, box = _run(d.go_to, (2.0, 0.0, 0.0))
    assert _until(w, lambda: d.poses.speed() > 0.4)
    g.pause("operator")
    assert _until(w, lambda: w.task.state == 7)
    g.resume()
    th.join(20)
    r = box["r"]
    assert r.status == "done" and any("sent again" in e for e in r.events)
    assert sum(n == "normal_navi" for _, n in w.calls) == 2


def test_stop_on_the_gate_cancels_for_good(made):
    d, w, g = made()
    th, ev, box = _run(d.go_to, (2.0, 0.0, 0.0))
    assert _until(w, lambda: d.poses.speed() > 0.3)
    g.stop("heartbeat lost (0.6 s)")
    th.join(10)
    assert box["r"].status == "stopped" and "heartbeat" in box["r"].why and w.task.state == 7


def test_the_vendors_collision_wait_is_blocked_never_retried(made):
    d, w, g = made()
    th, ev, box = _run(d.go_to, (2.0, 0.0, 0.0))
    assert _until(w, lambda: w.task.state == 2)
    w.force_collision = True
    th.join(30)
    r = box["r"]
    assert r.status in ("blocked", "failed") and ("collision" in r.why), r.why
    assert sum(n == "normal_navi" for _, n in w.calls) == 1


def test_our_watch_cancels_on_a_box_and_drives_on_once_it_is_gone(made):
    d, w, g = made()
    w.obstacles.append(Box(1.4, 0.0))
    th, ev, box = _run(d.go_to, (2.5, 0.0, 0.0))
    assert _until(w, lambda: any("LiDAR watch" in e for e in d.events), 20)
    gap = 1.4 - 0.15 - (w.map_pose()[0] + 0.40)
    assert gap > 0.05  # stopped short of the box (front of the footprint 0.40 m ahead of base_link)
    w.obstacles.clear()
    th.join(30)
    assert box["r"].status == "done" and any("cleared" in e for e in box["r"].events)


def test_a_box_that_stays_ends_the_drive_blocked(made):
    d, w, g = made()
    w.obstacles.append(Box(1.4, 0.0))
    r = d.go_to((2.5, 0.0, 0.0), threading.Event())
    assert r.status == "blocked" and "stayed in the way" in r.why
    gap = 1.4 - 0.15 - (w.map_pose()[0] + 0.40)
    assert gap > 0.15, gap  # never touched: the watch assumes the vendor's 0.7 m/s while moving (~0.3 m left)


def test_lost_localisation_while_driving_cancels(made):
    d, w, g = made()
    w.lose_loc_at = w.clock() + 1.5
    r = d.go_to((3.0, 0.0, 0.0), threading.Event())
    assert r.status == "failed" and "lost localisation" in r.why and w.task.state == 7


def test_a_robot_error_while_driving_stops_the_gate(made):
    bad = []
    d, w, g = made(health=lambda: list(bad))
    th, ev, box = _run(d.go_to, (2.0, 0.0, 0.0))
    assert _until(w, lambda: d.poses.speed() > 0.3)
    bad.append("left_arm_error=7")
    th.join(10)
    assert box["r"].status == "failed" and box["r"].fatal and g.closed and g.closed[0] == "stop"


def test_an_arrival_off_the_bar_is_reported_not_hidden(made):
    d, w, g = made()
    w.park_roll = 0.09  # a parking roll like relative_move's 11-28 4-6 cm overshoot, and then some
    r = d.go_to((1.0, 0.0, 0.0), threading.Event())
    assert r.status == "failed" and "off the goal" in r.why


# --- follow --------------------------------------------------------------------------------------------------------
class WalkerSource:
    """A scripted person for follow, in the driver's follow frame (odometry): walks +x from 2 m ahead, then stops."""

    def __init__(self, w: FakeWorld, d, speed=0.25, walk_s=8.0, hide_from=None):
        self.w, self.speed, self.walk_s, self.hide_from = w, speed, walk_s, hide_from
        self.head = None
        p = d._follow_pose()
        self.o, self.t0 = p, w.clock()
        self.seen_t = -math.inf

    def at(self):
        s = min(self.w.clock() - self.t0, self.walk_s)
        x, y, th = self.o
        a = 2.0 + self.speed * s
        return x + a * math.cos(th), y + a * math.sin(th)

    def start(self, t, pose):
        return True

    def where(self):
        return self.at()

    def last_seen(self):
        return self.seen_t

    def update(self, t, pose):
        if self.hide_from is not None and self.w.clock() - self.t0 > self.hide_from:
            return None
        self.seen_t = t
        return self.at()


def test_follow_keeps_the_gap_under_the_ceiling_and_a_stop_word_ends_it(made):
    d, w, g = made(speedup=10)
    d.person = WalkerSource(w, d)
    gaps = []
    th, ev, box = _run(d.follow)
    t0 = w.clock()
    while w.clock() - t0 < 12.0:
        gaps.append(math.dist(d._follow_pose()[:2], d.person.at()))
        time.sleep(0.005)
    ev.set()
    th.join(10)
    r = box["r"]
    assert r.status == "stopped" and r.stop_ms < 50
    assert min(gaps) > PED_STOP - 0.05 and gaps[-1] < 1.6  # kept 1.2-1.5 m once they stopped
    assert r.max_speed <= 0.3 + 1e-9  # our ceiling: we own the twist here
    assert w.twists > 100 and w.task.state in (0, 7)  # the remote-control task ended after


def test_follow_says_lost_when_the_person_is_gone(made):
    d, w, g = made(speedup=20)
    d.person = WalkerSource(w, d, hide_from=1.0)
    r = d.follow(threading.Event())
    assert r.status == "failed" and r.why == LOST_LINE


def test_follow_falls_back_to_resent_goals_without_the_velocity_mode(made):
    d, w, g = made(speedup=10)
    w.smart_ok = False
    d.person = WalkerSource(w, d, walk_s=2.0)
    th, ev, box = _run(d.follow)
    assert _until(w, lambda: sum(n == "normal_navi" for _, n in w.calls) >= 1, 10)
    assert d.mode == "resend"
    ev.set()
    th.join(10)
    assert box["r"].status == "stopped"


def test_the_twist_watchdog_zeroes_a_stalled_loop():
    w = FakeWorld(speedup=10).start()
    try:
        v = VendorNav.from_gdk(w.g)
        w.g.Pnc().request_chassis_control(2)
        link = real_nav.TwistLink(v, w.clock, wait=w.wait)
        link.send(0.3, 0.0, 0.0)  # ... and then our loop stalls
        assert _until(w, lambda: link.stalls >= 1, 2.0)
        assert link.last_cmd == (0.0, 0.0, 0.0) and w.cmd == (0.0, 0.0, 0.0)
        stalled_at = w.clock()
        assert stalled_at - w.cmd_t < real_nav.WATCHDOG_STALL_S + 0.1
        link.close()
    finally:
        w.close()


# --- places, NavTools, the console link, the session -----------------------------------------------------------------
def test_places_on_the_robot_map_survive_a_restart_and_home_is_the_origin(tmp_path):
    pm = real_nav.robot_places("4", tmp_path)
    assert real_nav.home_pose(pm) == real_nav.HOME_POSE
    pm.teach("drink shelf", (2.0, 1.0, 0.5))
    pm.teach("home", (0.1, 0.0, 0.0), kind="home")
    again = real_nav.robot_places("4", tmp_path)
    assert again.resolve("the drink shelf").pose == pytest.approx((2.0, 1.0, 0.5))
    assert real_nav.home_pose(again) == pytest.approx((0.1, 0.0, 0.0))
    assert (tmp_path / "4" / "places.json").exists() and real_nav.robot_places("5", tmp_path).names() == []


def test_navtools_drive_the_robot_driver_by_place_and_remember_needs_localisation(made, tmp_path):
    from roplay.runtime.navigation.nav_tools import NavTools

    d, w, g = made()
    said = []
    tools = NavTools(real_nav.robot_places("3", tmp_path), d, on_done=said.append)
    r = tools.remember_place("window")
    assert r.status == "done" and tools.places.resolve("window")
    tools.places.teach("door", (1.0, 0.5, 0.0))
    t0 = time.monotonic()
    r = tools.go_to("the door")
    assert r.status == "done" and time.monotonic() - t0 < 0.05 and tools.job() == "go_to:door"
    tools.wait(20)
    assert said == ["I'm at the door."]
    w.localised = False
    d.poses.poll()
    r = tools.remember_place("nowhere")
    assert r.status == "refused" and "not sure where I am" in r.say


def test_the_console_link_shows_the_robot_driver_and_its_map(made, tmp_path):
    from roplay.runtime.navigation import nav_link
    from roplay.runtime.navigation.nav_tools import NavTools

    d, w, g = made()
    tools = NavTools(real_nav.robot_places("3", tmp_path), d)
    grid = d.v.grid()
    lane = nav_link.Lane(tools, "3", str(tmp_path / "s.json"), str(tmp_path / "i.json"), driver_kind=d.kind, map_info=grid)
    snap = lane.snapshot(time.time())
    assert snap["driver"] == "robot" and snap["pose"] is not None and snap["robot"]["localised"]
    assert snap["map"]["resolution"] == pytest.approx(0.05)
    w.localised = False
    d.poses.poll()
    assert lane.snapshot(time.time())["robot"]["localised"] is False


def test_the_console_draws_the_robot_map_and_lets_its_lane_drive():
    pytest.importorskip("aiohttp")
    from roplay.runtime.g2.console.navdesk import go_block, robot_map

    grid = {"map_id": "3", "origin": [-10.0, -10.0], "resolution": 0.05, "width": 400, "height": 400}
    m = robot_map(grid, "3")
    assert m["bounds"] == pytest.approx([-10.0, -10.0, 10.0, 10.0]) and m["tables"] == []
    kw = dict(lane_live=True, offered=True, real=True, scenario="social", gate=None, homing=None, places=["door"],
              place="door")
    assert go_block(**kw)[1] == "real"  # a twin lane on the real arm: refused as before
    assert go_block(**kw, robot_lane=True) is None  # the robot's own lane: the console drives it


def test_the_twin_lane_runs_the_robot_driver_on_the_fake(monkeypatch):
    from roplay.orchestrator.decider import Decision
    from roplay.social import nav_lane
    from roplay.voice.table_live import LiveReflex
    from tests.test_social_session import CFG, brain_with

    monkeypatch.setenv(nav_lane.DRIVER_ENV, "fake")
    b = brain_with(lambda m: Decision(""))

    class S:
        brain, reflex, real, out = b, LiveReflex(), False, {}
        on_system = staticmethod(lambda what: None)
    s = S()
    cfg = {**CFG, "nav": {**CFG["nav"], "default": True, "speedup": 20.0}}
    tools = nav_lane.attach(s, cfg)
    try:
        assert s.out["nav"]["driver"] == "robot" and "shelf" in tools.places.names()
        r = tools.go_to("drinks")
        assert r.status == "done"
        tools.wait(30)
        res = tools.current().result
        assert res.status == "done", res.why
    finally:
        tools.driver.close()


def test_the_real_arm_offers_the_robot_driver_only_behind_its_flag(monkeypatch):
    from roplay.orchestrator.decider import Decision
    from roplay.social import nav_lane
    from roplay.voice.table_live import LiveReflex
    from tests.test_social_session import CFG, brain_with

    monkeypatch.delenv(nav_lane.REAL_ENV, raising=False)

    class S:
        brain, reflex, real, out = brain_with(lambda m: Decision("")), LiveReflex(), True, {}
        on_system = staticmethod(lambda what: None)
    cfg = {**CFG, "nav": {**CFG["nav"], "default": True}}
    s = S()
    assert nav_lane.attach(s, cfg) is None and nav_lane.REAL_ENV in s.out["nav"]["why"]
    monkeypatch.setenv(nav_lane.REAL_ENV, "1")
    s2 = S()
    s2.out = {}
    s2.robot = object()  # no GDK here: the driver can't start, and the session goes on without the base
    assert nav_lane.attach(s2, cfg) is None and "robot driver" in s2.out["nav"]["why"]


def test_real_g2_refuses_arm_motion_while_the_base_drives():
    from roplay.runtime.g2.real_g2 import RealG2

    class Refused(Exception):
        pass

    def refuse(why):
        raise Refused(why)
    stub = types.SimpleNamespace(motion=True, base_busy=lambda: "go_to:door", _refuse=refuse)
    with pytest.raises(Refused, match="arms and wheels take turns"):
        RealG2._need_motion(stub)


# --- the robot runbook, rehearsed on the fake -------------------------------------------------------------------------
@pytest.mark.parametrize("argv, rc", [
    (["status"], 0), (["map-start", "--yes"], 0), (["map-start"], 1), (["reloc", "--tries", "2"], 0),
    (["repeat", "--marks", "2", "--visits", "2"], 0), (["goto", "--dist", "1.0", "--supervised"], 0),
    (["goto", "--dist", "1.0"], 1), (["goto", "--dist", "2", "--supervised", "--stop-test"], 0),
    (["places", "teach", "shelf"], 0), (["velmode", "--speed", "0.2"], 0), (["brake", "--speed", "0.3"], 0),
    (["track", "--secs", "4"], 0), (["follow", "--secs", "8"], 0), (["person-view"], 1),
    (["pp-spot", "--pproom", "3", "--supervised"], 0), (["pp-spot", "--pproom", "0", "--supervised", "--end", "near"], 0),
    (["pp-spot"], 1),
])
def test_every_runbook_stage_rehearses_on_the_fake(tmp_path, argv, rc):
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, ROPLAY_DATA=str(tmp_path))
    p = subprocess.run([sys.executable, str(root / "scripts" / "nav_robot.py"), *argv, "--fake", "--yes-all"],
                       env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == rc, p.stdout[-2000:] + p.stderr[-2000:]
    runs = sorted((tmp_path / "nav").glob(f"*_{argv[0]}_fake*/summary.json"))
    assert runs and json.loads(runs[-1].read_text())["passed"] is (rc == 0)


def test_tether_box_drops_only_the_cable_and_only_when_on():
    """ROPLAY_NAV_TETHER=1: the measured cable points (12-15) are ignored; a point beside them still counts."""
    import numpy as np
    from roplay.runtime.navigation.watch import drop_tether, tether_on

    base_z = 0.0
    cable = np.array([[-0.41, -0.29, 0.45], [-0.45, -0.32, 0.44], [-0.49, -0.36, 0.46]])
    beside = np.array([[-0.45, -0.10, 0.45], [-0.45, -0.32, 0.10]])  # a box behind-centre; a low thing at the corner
    kept = drop_tether(np.vstack([cable, beside]), base_z)
    assert len(kept) == 2 and np.allclose(kept, beside)
    assert tether_on({"ROPLAY_NAV_TETHER": "1"}) and not tether_on({})


def test_the_voice_lane_drives_with_the_floor_watch_too(monkeypatch):
    """Review nav4 (the arrive step's proposal): the voice lane's robot driver gets the head depth floor watch like the
    runbook's stages (before: only with follow on was a head feed even made, and never for the watch)."""
    from roplay.runtime.g2 import head_feed
    from roplay.runtime.navigation import floor_watch, real_nav
    from roplay.runtime.navigation.fake_vendor import fake_driver
    from roplay.social import nav_lane

    d, w, _ = fake_driver()
    made = []
    monkeypatch.setattr(real_nav, "robot_driver", lambda *a, **k: made.append(1) or d)
    monkeypatch.setattr(head_feed, "depth_feed", lambda r: (lambda: None))  # 12-17: the depth-only feed
    d.v.map_id = lambda: "3"
    d.v.grid = lambda m: {"map_id": m}
    robot = types.SimpleNamespace(g2=types.SimpleNamespace(g=None, health=lambda r: []), gate=None, profile=w.profile())
    session = types.SimpleNamespace(robot=robot)
    monkeypatch.delenv(nav_lane.FOLLOW_ENV, raising=False)
    monkeypatch.delenv(floor_watch.FLOOR_ENV, raising=False)
    try:
        got, _, _ = nav_lane.robot_driver(session, {"nav": {}})
        assert made and got is d and isinstance(d.guard.floor, floor_watch.FloorWatch) and d.person is None
        d.guard.floor = None
        monkeypatch.setenv(nav_lane.FOLLOW_ENV, "1")
        monkeypatch.setenv(floor_watch.FLOOR_ENV, "0")
        nav_lane.robot_driver(session, {"nav": {}})
        assert d.guard.floor is None and d.person is not None  # follow's tracker on the same feed; the watch off
    finally:
        d.close()
        w.close()


def test_a_stop_while_waiting_for_the_way_to_clear_is_a_stop_not_blocked(made):
    """Review nav4 (dogfood): "stop" while go_to waited for a box to clear ended "blocked: something stayed in the
    way" -- and a blocked end line now asks "Should I wait, or go around?", wrong after a STOP."""
    d, w, g = made()
    w.obstacles.append(Box(1.4, 0.0))
    cancel = threading.Event()
    out = {}
    th = threading.Thread(target=lambda: out.setdefault("r", d.go_to((2.5, 0.0, 0.0), cancel)))
    th.start()
    t0 = time.monotonic()
    while not any("our LiDAR watch" in e for e in list(d.events)) and time.monotonic() - t0 < 20:
        time.sleep(0.01)
    cancel.set()
    th.join(20)
    r = out["r"]
    assert r.status == "stopped" and r.why == "cancelled", (r.status, r.why)
