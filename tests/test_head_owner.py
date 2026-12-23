"""Who owns the head (roplay.social.head_owner) and the sight lane on it; the real robot's head frames
(roplay.runtime.g2.head_feed) on a fake GDK camera. Fast: fake frames, fake joints, fake head-busy records."""

import json
import logging
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from roplay.orchestrator.decider import Decision
from roplay.orchestrator.sight import SightLane
from roplay.social.glance import load_policy
from roplay.social.head_owner import (IN_USE, MOVED, MOVING, SETTLING, HeadArbiter, HeadOwner, StillConfig,
                                      load_head_config, lock_source, motion_gate_source)
from roplay.social.near_gate import DepthFrame
from tests.test_sight import _brain, _scene

HEAD = ("idx11_head_joint1", "idx13_head_joint3")


def _still(**kw) -> StillConfig:
    base = dict(joints=HEAD, max_speed_rad_s=0.05, max_drift_rad=0.005, settle_s=0.5)
    base.update(kw)
    return StillConfig(**base)


# --- the owner ----------------------------------------------------------------------------------------------------------
def test_owner_holds_who_and_since_and_releases():
    clock = {"t": 1.0}
    owner = HeadOwner(lambda: clock["t"])
    assert owner.holder() is None
    with owner.holding("closer look") as h:
        assert h.who == "closer look" and h.since == 1.0
        clock["t"] = 2.0
        tok = owner.claim("gesture nod")
        assert [x.who for x in owner.holders()] == ["closer look", "gesture nod"]  # longest first
        owner.release(tok)
    assert owner.holder() is None


def test_sources_keep_their_since_while_the_countdown_runs():
    clock = {"t": 0.0}
    rec = {"line": None}
    cut = load_head_config()["still"]["busy_who_cut"]
    owner = HeadOwner(lambda: clock["t"], [motion_gate_source(lambda: rec["line"], cut)])
    rec["line"] = "capture_view look aim pid 42, back in ~3 s"  # motion_gate.head_busy()'s words
    clock["t"] = 5.0
    assert owner.holder().who == "capture_view look aim pid 42" and owner.holder().since == 5.0
    rec["line"], clock["t"] = "capture_view look aim pid 42, back in ~1 s", 7.0
    assert owner.holder().since == 5.0  # the same holder: held since it was first seen
    rec["line"] = None
    assert owner.holder() is None
    lock = threading.Lock()
    owner.add_source(lock_source(lock, "the eyes' look"))
    with lock:
        assert owner.holder().who == "the eyes' look"


def test_still_limits_from_the_grid_geometry():
    """Half a near-gate grid pixel (head.yaml): f_grid = 305.44 x 160 / 640 = 76.4 px/rad."""
    cfg = StillConfig.from_config(load_head_config(), HEAD, load_policy().near)
    assert cfg.max_drift_rad == pytest.approx(0.5 / (305.44 * 160 / 640), rel=1e-6)  # 0.0065 rad
    assert cfg.max_speed_rad_s == pytest.approx(cfg.max_drift_rad * 10.0, rel=1e-6)  # per 0.1 s frame: 0.065 rad/s
    assert cfg.settle_s == 0.5


def test_arbiter_free_only_when_unheld_still_and_settled():
    clock = {"t": 0.0}
    q = {"idx11_head_joint1": 0.0, "idx13_head_joint3": 0.5}
    owner = HeadOwner(lambda: clock["t"])
    arb = HeadArbiter(owner, _still(), lambda: dict(q))

    def at(t):
        clock["t"] = t
        return arb.step(t)
    assert at(0.0).why == SETTLING and at(0.4).why == SETTLING and at(0.5).free
    tok = owner.claim("pick look")  # claimed at 0.5
    s = at(0.6)
    assert not s.free and s.why == IN_USE + "pick look" and s.hold.since == 0.5
    owner.release(tok)
    assert at(0.7).why == SETTLING and at(1.2).free  # released: settle again
    q["idx11_head_joint1"] = 0.02  # 0.2 rad/s
    s = at(1.3)
    assert s.why == MOVING and s.speed == pytest.approx(0.2)
    assert at(1.4).why == SETTLING and at(1.9).free
    whys = []
    for i in range(1, 4):  # a slow drift (0.03 rad/s, under the speed limit) past max_drift
        q["idx11_head_joint1"] = 0.02 + 0.003 * i
        whys.append(at(round(1.9 + 0.1 * i, 2)).why)
    assert whys == ["", MOVED, SETTLING]  # free, then 6 mrad from the reference: moved, a new reference, settle
    assert arb.joints is not None and HeadArbiter(owner, _still(), None).step(5.0).free  # no joints: holders only


# --- the lane on it ----------------------------------------------------------------------------------------------------
def _lines(caplog):
    return [json.loads(r.getMessage().split("sight   ", 1)[1]) for r in caplog.records
            if "[voice] sight   {" in r.getMessage()]


def test_a_task_holding_the_head_stops_glances_until_released(caplog, tmp_path):
    """A person moving near the robot the whole time; an eyes look holds the head 3-7 s (another process's
    motion_gate record): no glance then, "head in use: ..." logged with its holder; glances resume after."""
    b, dec, _ = _brain([Decision("nothing")] * 20)
    clock = {"t": 0.0}
    rec = {"line": None}
    owner = HeadOwner(lambda: clock["t"], [motion_gate_source(lambda: rec["line"], ", back in")])
    q = {n: 0.0 for n in HEAD}
    lane = SightLane(b, lambda: (clock["t"], _scene(col())[0]), lambda: DepthFrame(clock["t"], _scene(col())[1]),
                     out=tmp_path, wall=lambda: 1e9 + clock["t"], head=HeadArbiter(owner, _still(), lambda: dict(q)))

    def col():
        return 100 + int(clock["t"] * 10) % 2 * 120  # the near person steps back and forth every 0.1 s
    caplog.set_level(logging.INFO, logger="roplay.voice")
    for i in range(120):
        clock["t"] = round(i * 0.1, 2)
        rec["line"] = "eyes_scene look aim pid 7, back in ~2 s" if 3.0 <= clock["t"] < 7.0 else None
        lane.tick(clock["t"])
    glances = [r.t for r in lane.log if r.kind == "glance"]
    assert glances and not any(3.0 <= t < 7.0 for t in glances)
    assert any(t < 3.0 for t in glances) and any(t >= 7.0 for t in glances)  # before, and resumed after
    after = min(t for t in glances if t >= 7.0)
    assert after >= 7.0 + 0.5 + 0.75 - 1e-9  # settle, then a strip of fresh frames (sight.yaml min_strip_s)
    held = [x for x in _lines(caplog) if x["kind"] == "skip" and x["why"].startswith(IN_USE)]
    assert held and held[0]["why"] == "head in use: eyes_scene look aim pid 7" and held[0]["holder"] == "eyes_scene look aim pid 7"
    assert held[0]["held_s"] == 0.0 and held[0]["t"] == 3.0
    run = [r for r in lane.log if r.kind == "skip" and r.why.startswith(IN_USE)]
    assert len(run) == 1 and run[0].data["n"] == 40 and run[0].data["held_s"] == pytest.approx(3.9)


def test_head_moving_resets_the_reference_no_false_change(tmp_path):
    """A person standing still near the robot; the head turns (the whole view slides), then stops. Without the
    arbiter the turn reads as a near change and the robot glances; with it: no glance, the gate starts again from
    the first still view."""
    def run(with_head: bool):
        b, dec, _ = _brain([Decision("nothing")] * 20)
        clock = {"t": 0.0}
        q = {n: 0.0 for n in HEAD}

        def view():
            shift = int(round(q["idx11_head_joint1"] * 76.4 * 4))  # head yaw -> image shift (full-size pixels)
            rgb, z = _scene(200)
            return np.roll(rgb, shift, axis=1), np.roll(z, shift, axis=1)
        arb = HeadArbiter(HeadOwner(lambda: clock["t"]), _still(), lambda: dict(q)) if with_head else None
        lane = SightLane(b, lambda: (clock["t"], view()[0]), lambda: DepthFrame(clock["t"], view()[1]),
                         out=tmp_path, head=arb)
        for i in range(100):
            clock["t"] = round(i * 0.1, 2)
            if 3.0 <= clock["t"] < 4.0:  # a 0.3 rad/s turn for 1 s
                q["idx11_head_joint1"] = round(q["idx11_head_joint1"] + 0.03, 4)
            lane.tick(clock["t"])
        return lane, dec
    blind, _ = run(False)
    assert [r for r in blind.log if r.kind == "glance"]  # the control: the turn itself looks like a change
    lane, dec = run(True)
    assert not [r for r in lane.log if r.kind == "glance"] and dec.seen == []
    whys = [r.why for r in lane.log if r.kind == "skip"]
    assert MOVING in whys and SETTLING in whys and whys[-1] == "nothing changed nearby"
    assert lane.sched.gate.ref is not None and lane.sched.gate.ref.t > 4.0  # the reference is a still view after the turn


def test_frames_seen_while_the_arms_moved_never_count(tmp_path):
    """blind_when_arms_move: the frames kept while a pick moved are dropped, the gate starts again after."""
    b, dec, _ = _brain([Decision("nothing")] * 20)
    clock = {"t": 0.0}
    lane = SightLane(b, lambda: (clock["t"], _scene(col())[0]), lambda: DepthFrame(clock["t"], _scene(col())[1]),
                     arms_moving=lambda: 3.0 <= clock["t"] < 5.0, out=tmp_path)

    def col():  # something near moves only while the arms move (an item carried, the arm's own shadow), then stays
        return 100 if clock["t"] < 3.0 else (100 + int((clock["t"] - 3.0) * 100) if clock["t"] < 5.0 else 300)
    for i in range(100):
        clock["t"] = round(i * 0.1, 2)
        lane.tick(clock["t"])
    assert not [r for r in lane.log if r.kind == "glance"]
    assert "busy: own arms moving" in [r.why for r in lane.log if r.kind == "skip"]


# --- the real robot's head frames on a fake GDK camera -----------------------------------------------------------------
class FakeImage(SimpleNamespace):
    pass


class FakeCamera:
    """get_latest_image / get_nearest_image as the GDK's Camera answers them (raw RGB or JPEG colour, Z16 depth)."""

    def __init__(self, jpeg=False, skew_ns=0):
        self.stamp, self.jpeg, self.skew, self.calls = 1_000_000_000, jpeg, skew_ns, []

    def _color(self):
        rgb, _ = _scene(200)
        if self.jpeg:
            import cv2

            data = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1].tobytes()
        else:
            data = rgb.tobytes()
        return FakeImage(data=data, height=400, width=640, timestamp_ns=self.stamp)

    def get_latest_image(self, kind, wait_ms):
        self.calls.append(("latest", kind, wait_ms))
        if self.stamp is None:
            raise RuntimeError("Failed to get latest image")
        return self._color()

    def get_nearest_image(self, kind, stamp, wait_ms):
        self.calls.append(("nearest", kind, stamp, wait_ms))
        _, z = _scene(200)
        return FakeImage(data=(z * 1000).astype("<u2").tobytes(), height=400, width=640,
                         timestamp_ns=stamp + self.skew)


def _feed(cam, clock):
    from roplay.runtime.g2.head_feed import FeedConfig, HeadFeed

    cfg = FeedConfig.from_config(load_head_config()["feed"], 30.0, 0.001)
    return HeadFeed(cam, ("color", "depth"), lambda: {"idx11_head_joint1": 0.1, "idx13_head_joint3": 0.5}, cfg,
                    clock=lambda: clock["t"], wall=lambda: 2.0 + 0.05)


@pytest.mark.parametrize("jpeg", [False, True])
def test_head_feed_pairs_colour_depth_and_joints(jpeg):
    clock = {"t": 10.0}
    cam = FakeCamera(jpeg=jpeg)
    feed = _feed(cam, clock)
    t, rgb = feed.frames()
    d = feed.depth()
    assert t == 10.0 and rgb.shape == (400, 640, 3) and rgb.dtype == np.uint8
    assert abs(int(rgb[300, 220, 0]) - 200) <= 3 and abs(int(rgb[10, 10, 0]) - 90) <= 3
    assert d.t == 10.0 and d.raw.dtype == np.uint16 and d.z[300, 220] == pytest.approx(1.8) and d.z[10, 10] == pytest.approx(5.0)
    assert d.joints == {"idx11_head_joint1": 0.1, "idx13_head_joint3": 0.5}
    assert cam.calls[0] == ("latest", "color", 0.0) and cam.calls[1][:3] == ("nearest", "depth", cam.stamp)
    assert cam.calls[1][3] == pytest.approx(1000 / 30)  # one depth frame period
    assert feed.frames() is None and feed.depth() is None  # the same colour frame again: nothing new
    assert feed.stats.frames == 1 and feed.stats.same == 1 and feed.stats.age_ms == [pytest.approx(1050.0)]


def test_head_feed_drops_a_skewed_pair_and_survives_no_frame(caplog):
    clock = {"t": 0.0}
    feed = _feed(FakeCamera(skew_ns=int(0.05e9)), clock)  # depth 50 ms off: over one 33 ms frame period
    assert feed.frames() is None and feed.stats.skewed == 1
    cam = FakeCamera()
    cam.stamp = None
    feed = _feed(cam, clock)
    assert feed.frames() is None and feed.stats.no_color == 1
    caplog.set_level(logging.INFO, logger="roplay.voice")
    clock["t"] = 61.0
    feed.frames()  # past stats_every_s: one plain-text feed line (not a JSON sight record)
    lines = [r.getMessage() for r in caplog.records if "sight   feed:" in r.getMessage()]
    assert len(lines) == 1 and "frames/s" in lines[0] and "{" not in lines[0].split("sight   ", 1)[1][:1]


def test_live_attach_on_a_real_arm_uses_the_shared_head_camera(monkeypatch):
    """$ROPLAY_SIGHT=1 on the real arm: the lane starts on RealG2.head_camera (one Camera, the in-hand check's),
    its holders are the motion gate's record and the eyes' look, and the table gets the owner tasks claim."""
    from roplay.voice import sight_live

    monkeypatch.setenv("ROPLAY_SIGHT", "1")
    cam = FakeCamera()
    opened = []
    from roplay.embodiment.profile import load_profile

    prof = load_profile("agibot_g2_omnipicker")
    names = list(prof.groups["head"]) + list(prof.groups["body"])
    robot = SimpleNamespace(
        profile=prof, gate=SimpleNamespace(head_busy=lambda: "capture_view look sweep pid 9, back in ~4 s"),
        g2=SimpleNamespace(g=SimpleNamespace(CameraType=SimpleNamespace(kHeadColor="color", kHeadDepth="depth")),
                           joints=lambda r: {n: {"position": 0.0} for n in names}),
        robot=None, joint_positions=lambda ns: [0.0] * len(ns))
    robot.head_camera = lambda: opened.append(1) or cam
    b, _, sk = _brain([])
    table = SimpleNamespace(robot=robot, brain=b, skills=sk, _eyes_lock=threading.Lock())
    monkeypatch.setattr(sight_live.SightLive, "start", lambda self: None)  # no thread here: tick by hand
    live = sight_live.attach(table, "real")
    try:
        assert live is not None and opened == [1] and table.head_owner is live.lane.head.owner
        assert table.head_owner.holder().who == "capture_view look sweep pid 9"
        live.lane.tick(0.0)
        assert live.lane.log[-1].why == "head in use: capture_view look sweep pid 9" and not live.lane.buf
        assert cam.calls == []  # no frame is read while someone else holds the head
    finally:
        live.stop()


def test_live_attach_stays_off_by_default(monkeypatch):
    from roplay.voice import sight_live

    monkeypatch.delenv("ROPLAY_SIGHT", raising=False)
    assert sight_live.attach(SimpleNamespace(), "real") is None
