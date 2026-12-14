"""Teleop capture, the parts that need no twin: the device-independent input (pose.py), the clutch-time
calibration (controller.Anchor), the WebXR decoder and its server (webxr.py), and the rig switch."""

import json
import math
import time

import numpy as np
import pytest

from roplay.teleop import pose as P
from roplay.teleop.controller import Anchor


def _sample(t, pos=(0, 0, 0), clutch=False, trigger=0.0, signals=(), seq=0, head=None):
    return P.PoseSample(t, {"right": P.ControllerState(P.Pose.of(pos), clutch, trigger)}, head, tuple(signals), seq)


# --- pose.py ------------------------------------------------------------------------------------------------------
def test_quaternion_helpers():
    q = P.quat_yaw(math.pi / 2)
    assert np.allclose(P.quat_rotate(q, [1, 0, 0]), [0, 1, 0], atol=1e-12)
    assert P.heading(q) == pytest.approx(math.pi / 2)
    assert P.quat_angle(P.IDENTITY, q) == pytest.approx(math.pi / 2)
    half = P.quat_slerp(P.IDENTITY, q, 0.5)
    assert P.heading(half) == pytest.approx(math.pi / 4)
    assert np.allclose(P.quat_mul(q, P.quat_conj(q)), P.IDENTITY, atol=1e-12)
    with pytest.raises(ValueError):
        P.quat_unit([0, 0, 0, 0])


def test_scripted_source_ends_by_going_stale():
    def program():
        now = yield None
        now = yield _sample(now, signals=(P.START,))
        now = yield None  # the device is silent for one read
        yield _sample(now, clutch=True)

    src = P.ScriptedSource(program())
    assert src.read(1.0).signals == (P.START,)
    assert src.read(1.01) is None
    last = src.read(1.02)
    assert last.t == 1.02 and last.controllers["right"].clutch and not src.done
    again = src.read(5.0)  # the program is over: the last sample, at its own time (stale), no signals
    assert src.done and again.t == 1.02 and again.signals == ()


def test_pose_log_replays_by_time_and_delivers_each_signal_once(tmp_path):
    log = P.PoseLog(tmp_path / "poses.jsonl", device="a test")
    head = P.Pose.of((0, 0, 1.6), P.quat_yaw(0.3))
    for k in range(10):
        s = _sample(100.0 + 0.1 * k, pos=(0.01 * k, 0, 1), clutch=k >= 3, seq=k, head=head,
                    signals=(P.START,) if k == 2 else (P.OK,) if k == 6 else ())
        log.write(s)
        log.write(s.with_signals(()))  # read again on a later tick: not logged twice
    log.close()
    assert len((tmp_path / "poses.jsonl").read_text().splitlines()) == 11
    src = P.ReplaySource(tmp_path / "poses.jsonl")
    assert "a test" in src.device
    first = src.read(50.0)  # the log's first sample at the first read, on the reader's clock
    assert first.seq == 0 and first.t == pytest.approx(50.0) and first.head.quat == head.quat
    assert src.read(50.05).seq == 0
    s = src.read(50.45)  # samples 1..4 passed: the latest, with every signal in between
    assert s.seq == 4 and s.signals == (P.START,) and s.controllers["right"].clutch
    assert s.t == pytest.approx(50.4)
    assert src.read(50.46).signals == ()
    assert src.read(60.0).signals == (P.OK,) and src.done
    assert src.read(61.0).t == pytest.approx(50.9)  # the stream ended: its last sample goes stale


def test_samples_are_checked_when_read_back():
    d = P.sample_to_dict(_sample(1.0))
    with pytest.raises(ValueError, match="unknown signal"):
        P.sample_from_dict({**d, "signals": ["go"]})
    with pytest.raises(ValueError, match="unknown hand"):
        P.sample_from_dict({**d, "controllers": {"third": d["controllers"]["right"]}})
    with pytest.raises(ValueError, match="not a pose log"):
        P.ReplaySource(__file__)


# --- the clutch-time calibration ---------------------------------------------------------------------------------
def test_anchor_maps_hand_motion_into_the_robots_frame():
    tcp_p, tcp_q = np.array([0.6, -0.2, 0.9]), P.quat_yaw(0.4)
    hand0 = P.Pose.of((1.0, 2.0, 1.1), P.quat_yaw(-1.0))
    # no head pose: the device frame's x is the operator's forward
    a = Anchor.at(hand0, None, tcp_p, tcp_q)
    p, q = a.target(hand0)
    assert np.allclose(p, tcp_p) and np.allclose(q, tcp_q)  # no hand motion, no arm motion
    p, _ = a.target(P.Pose.of((1.1, 2.0, 1.15), hand0.quat))
    assert np.allclose(p, tcp_p + [0.1, 0.0, 0.05])
    p, _ = a.target(P.Pose.of((1.1, 2.0, 1.15), hand0.quat), scale=0.5)
    assert np.allclose(p, tcp_p + [0.05, 0.0, 0.025])
    # the operator stands turned by 90 deg in the device frame: "forward" for them is the device's +y
    head = P.Pose.of((0, 0, 1.6), P.quat_yaw(math.pi / 2))
    a = Anchor.at(hand0, head, tcp_p, tcp_q)
    p, _ = a.target(P.Pose.of((1.0, 2.1, 1.1), hand0.quat))
    assert np.allclose(p, tcp_p + [0.1, 0.0, 0.0], atol=1e-12)
    # ... and facing the robot (operator_yaw pi): their forward is the robot's backward, their left its right
    a = Anchor.at(hand0, head, tcp_p, tcp_q, operator_yaw_rad=math.pi)
    p, _ = a.target(P.Pose.of((1.0, 2.1, 1.1), hand0.quat))
    assert np.allclose(p, tcp_p + [-0.1, 0.0, 0.0], atol=1e-12)


def test_anchor_turns_the_gripper_as_the_hand_turned():
    tcp_q = P.quat_yaw(0.4)
    hand0 = P.Pose.of((0, 0, 1), P.quat_yaw(-1.0))
    head = P.Pose.of((0, 0, 1.6), P.quat_yaw(0.7))
    a = Anchor.at(hand0, head, [0.6, -0.2, 0.9], tcp_q)
    turned = P.Pose.of((0, 0, 1), P.quat_mul(P.quat_yaw(0.25), hand0.quat))  # the hand yaws 0.25 rad (about up)
    _, q = a.target(turned)
    assert P.heading(q) == pytest.approx(0.4 + 0.25)  # up is up for both: a yaw is a yaw whatever the heading
    roll = [math.cos(0.1), math.sin(0.1), 0, 0]  # 0.2 rad about the DEVICE's x
    _, q = a.target(P.Pose.of((0, 0, 1), P.quat_mul(roll, hand0.quat)))
    axis = P.quat_mul(q, P.quat_conj(tcp_q))[1:]
    assert np.allclose(axis / np.linalg.norm(axis), [math.cos(-0.7), math.sin(-0.7), 0], atol=1e-9)
    _, q = a.target(turned, orientation=False)
    assert np.allclose(q, tcp_q)


# --- the WebXR decoder ----------------------------------------------------------------------------------------------
def _xr(pos=(0, 0, 0), quat=(0, 0, 0, 1), **down):
    b = [[0, 0.0] for _ in range(6)]
    for name, v in down.items():
        from roplay.teleop.webxr import BUTTON

        b[BUTTON[name]] = [1 if v else 0, float(v)]
    return {"pose": [*pos, *quat], "buttons": b}


def test_webxr_frame_becomes_the_operator_frame():
    from roplay.teleop.webxr import BadMessage, xr_pose

    # WebXR: x right, y up, -z forward. 0.3 m forward, 0.1 m to the right, 1.2 m up:
    p = xr_pose([0.1, 1.2, -0.3, 0, 0, 0, 1])
    assert p.pos == pytest.approx((0.3, -0.1, 1.2)) and p.quat == pytest.approx(P.IDENTITY)
    # a turn to the left about WebXR's up (y) is a yaw about the operator frame's up (z)
    p = xr_pose([0, 0, 0, 0, math.sin(0.2), 0, math.cos(0.2)])
    assert P.heading(p.quat) == pytest.approx(0.4)
    for bad in ([0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, float("nan")], [0, 0, 0, 0, 0, 0, "1"]):
        with pytest.raises(BadMessage):
            xr_pose(bad)


def test_webxr_decoder_clutch_hysteresis_and_signals_once():
    from roplay.teleop.webxr import CLUTCH_OFF, CLUTCH_ON, BadMessage, Decoder

    d = Decoder()
    mid = (CLUTCH_ON + CLUTCH_OFF) / 2

    def held(v, **kw):
        return d.decode({"type": "pose", "controllers": {"right": _xr(squeeze=v, **kw)}}, 0.0).controllers["right"].clutch

    assert not held(mid) and held(CLUTCH_ON) and held(mid) and not held(CLUTCH_OFF) and not held(mid)
    s = d.decode({"type": "pose", "seq": 7, "head": [0, 1.6, 0, 0, 0, 0, 1],
                  "controllers": {"right": _xr(a=1, trigger=0.8), "left": _xr(b=1)}}, 3.5)
    assert s.t == 3.5 and s.seq == 7 and set(s.signals) == {P.START, P.NOT_OK}
    assert s.controllers["right"].trigger == pytest.approx(0.8) and s.head.pos == pytest.approx((0, 0, 1.6))
    s = d.decode({"type": "pose", "controllers": {"right": _xr(a=1), "left": _xr(a=1)}}, 3.6)
    assert s.signals == (P.OK,)  # A is still down: no second start; the left B was released, X is new
    # a hand that drops out of tracking is released, and its clutch does not come back by hysteresis
    assert held(CLUTCH_ON)
    assert "right" not in d.decode({"type": "pose", "controllers": {}}, 0.0).controllers
    assert not held(mid)
    with pytest.raises(BadMessage):
        d.decode({"type": "pose", "controllers": {"right": {"pose": [0, 0, 0], "buttons": []}}}, 0.0)


def test_webxr_source_serves_the_page_and_reads_a_client():
    aiohttp = pytest.importorskip("aiohttp")
    import asyncio
    import socket

    from roplay.teleop.webxr import WebXRSource

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    src = WebXRSource(host="127.0.0.1", port=port)  # plain http: localhost is a secure context
    got = {}

    async def client():
        async with aiohttp.ClientSession() as http:
            async with http.get(f"http://127.0.0.1:{port}/") as r:
                got["page"] = await r.text()
            async with http.get(f"http://127.0.0.1:{port}/static/teleop.js") as r:
                got["js"] = r.status
            async with http.ws_connect(f"http://127.0.0.1:{port}/ws") as ws:
                await ws.send_str(json.dumps({"type": "hello", "agent": "a test client"}))
                await ws.send_str("not json")
                await ws.send_str(json.dumps({"type": "pose", "seq": 1, "controllers": {"right": _xr(a=1)}}))
                await ws.send_str(json.dumps({"type": "pose", "seq": 2, "controllers": {"right": _xr((0.1, 1.2, -0.3), squeeze=1)}}))
                await ws.send_str(json.dumps({"type": "ping", "t": 42}))
                got["pong"] = json.loads((await ws.receive()).data)
                src.feedback({"state": "idle"}, b"\xff\xd8jpeg")
                got["status"] = json.loads((await ws.receive()).data)
                got["view"] = (await ws.receive()).data

    try:
        t0 = time.monotonic()
        assert src.read(t0) is None
        asyncio.run(client())
        s = src.read(time.monotonic())
        assert s.seq == 2 and s.signals == (P.START,) and t0 <= s.t <= time.monotonic()  # the signal of sample 1 kept
        assert s.controllers["right"].clutch and s.controllers["right"].pose.pos == pytest.approx((0.3, -0.1, 1.2))
        assert src.read(time.monotonic()).signals == ()
        assert src.bad == 1 and src.received == 2 and "a test client" in src.device
        assert "teleop.js" in got["page"] and got["js"] == 200 and got["pong"] == {"type": "pong", "t": 42}
        assert got["status"] == {"type": "status", "state": "idle"} and got["view"] == b"\xff\xd8jpeg"
    finally:
        src.close()
    with pytest.raises(ValueError):
        WebXRSource(port=port, cert="only-a-cert.pem")


def test_the_real_robot_is_one_setting_away_and_refuses():
    from roplay.teleop.rig import RealRigNotReady, make_rig

    with pytest.raises(RealRigNotReady, match="camera_frame"):
        make_rig("real")
    with pytest.raises(ValueError):
        make_rig("moon")
