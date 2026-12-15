"""Robot data feed (feed.py --fake, no GDK) and the console's side of it (feedlink.py)."""

import asyncio
import json
import os
import struct
import subprocess
import sys
import time

import pytest

from roplay.runtime.g2.console import feed as feedmod

FEED = os.path.join(os.path.dirname(feedmod.__file__), "feed.py")
SNAP = os.path.join(os.path.dirname(__file__), "..", "data", "robot", "g2_2026-11-28")


def read_msgs(out, seconds):
    """(kind, payload) messages from a feed's stdout for `seconds`."""
    import select

    msgs, buf, t0 = [], b"", time.time()
    fd = out.fileno()
    while time.time() - t0 < seconds:
        r, _, _ = select.select([fd], [], [], 0.1)
        if r:
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            buf += chunk
        while len(buf) >= 5:
            n, kind = struct.unpack_from("<IB", buf)
            if len(buf) < 4 + n:
                break
            msgs.append((kind, buf[5:4 + n]))
            buf = buf[4 + n:]
    return msgs


def test_fake_feed_protocol():
    p = subprocess.Popen([sys.executable, "-u", FEED, "--fake"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        first = read_msgs(p.stdout, 1.0)
        assert not [m for m in first if m[0] == 3]  # nothing asked for: no frames
        assert json.loads(first[0][1])["msg"] == "ready"
        p.stdin.write(json.dumps({"hz": 20, "cams": {"head": 10, "left": 0, "stereo_r": 5}, "depth": 5}).encode() + b"\n")
        p.stdin.flush()
        msgs = read_msgs(p.stdout, 1.5)
        frames = [m[1] for m in msgs if m[0] == 3]
        cams = [f[0] for f in frames]
        assert cams.count(3) >= 4 and 1 not in cams  # depth; no wrist (not asked for)
        if os.path.exists(os.path.join(SNAP, "head_color.jpg")):  # snapshot JPEGs live on the Mac only
            assert cams.count(0) >= 8 and cams.count(5) >= 4 and 4 not in cams  # stereo R only
            head = next(f for f in frames if f[0] == 0)
            cam, ts, rd, w, h, enc = struct.unpack_from("<BQQHHB", head)
            assert (w, h, enc) == (640, 400, 0) and head[22:24] == b"\xff\xd8"  # the JPEG as is
        depth = next(f for f in frames if f[0] == 3)
        _, _, _, w, h, enc = struct.unpack_from("<BQQHHB", depth)
        assert (w, h, enc) == (320, 200, 1) and len(depth) == 22 + w * h * 2
        qs = [json.loads(m[1]) for m in msgs if m[0] == 1]
        assert len(qs) >= 20 and len(qs[0]["q"]) == (24 if os.path.exists(os.path.join(SNAP, "pose_tf.json")) else 2)
        others = [json.loads(m[1])["t"] for m in msgs if m[0] == 2]
        assert "health" in others
        p.stdin.close()  # console gone -> the feed exits (keep reading: it may be mid-frame)
        read_msgs(p.stdout, 3.0)
        assert p.wait(1) == 0
    finally:
        p.kill()


aiohttp = pytest.importorskip("aiohttp")


class _WS:
    def __init__(self, queued=0):
        self.got, self.q = [], queued

        class _T:
            def get_write_buffer_size(s):
                return self.q

        class _W:
            transport = _T()

        self._writer = _W()

    async def send_bytes(self, b):
        self.got.append(("b", b))

    async def send_str(self, s):
        self.got.append(("s", s))


def test_wants_merge_and_routing():
    from roplay.runtime.g2.console.feedlink import Client, FeedLink

    async def go():
        fl = FeedLink("true")
        a, b, slow = Client(_WS()), Client(_WS()), Client(_WS(queued=5 << 20))
        fl.clients |= {a, b, slow}
        await fl.set_want(a, {"hz": 30, "cams": {"head": 15}, "odom": True})
        await fl.set_want(b, {"cams": {"head": 5, "right": 5}, "depth": 5})
        await fl.set_want(slow, {"cams": {"head": 30}})
        m = fl.merged()
        assert m == {"hz": 30.0, "cams": {"head": 30.0, "right": 5.0}, "depth": 5.0, "odom": True}
        frame = lambda cam: struct.pack("<IB", 1 + 22 + 3, 3) + struct.pack("<BQQHHB", cam, 1, 2, 640, 400, 0) + b"abc"
        q = json.dumps({"t": "q", "q": [0.1]}).encode()
        data = frame(0) + frame(2) + struct.pack("<IB", 1 + len(q), 1) + q
        r = asyncio.StreamReader()
        r.feed_data(data)
        r.feed_eof()
        with pytest.raises(asyncio.IncompleteReadError):
            await fl.read(r)
        kinds = lambda c: [(k, x[0] if k == "b" else json.loads(x)["t"]) for k, x in c.ws.got]
        assert kinds(a) == [("b", 0), ("s", "q")]  # head only; joint states (it asked for hz)
        assert kinds(b) == [("b", 0), ("b", 2)]  # head and right wrist, no joint states
        assert slow.ws.got == [] and slow.skipped == 1  # 5 MB queued: frames skipped, not queued
        assert a.ws.got[0][1] == data[5:5 + 25]  # forwarded byte for byte

    asyncio.run(go())


def test_lifecycle_with_fake_feed(tmp_path):
    """Starts with the first page, lingers, stops when none is left; restarts after a crash."""
    from roplay.runtime.g2.console import feedlink
    from roplay.runtime.g2.console.feedlink import FeedLink, fake_cmd

    async def go():
        fl = FeedLink(fake_cmd(), cwd=str(tmp_path))
        await fl.tick()
        assert fl.proc is None  # no page: nothing runs
        fl.pages = 1
        await fl.tick()
        for _ in range(40):
            await asyncio.sleep(0.05)
            if fl.state == "running":
                break
        assert fl.state == "running"
        await asyncio.sleep(0.6)
        assert fl.summary()["health"]["errors"] == [] and fl.summary()["power"]["soc"] > 0
        fl.proc.kill()  # a crash
        for _ in range(40):
            await asyncio.sleep(0.05)
            if fl.state == "down":
                break
        assert fl.state == "down" and fl.fails == 1
        fl.last_msg = 0  # skip the backoff wait
        await fl.tick()
        for _ in range(40):
            await asyncio.sleep(0.05)
            if fl.state == "running":
                break
        assert fl.state == "running" and fl.fails == 0
        fl.pages = 0
        feedlink_linger, feedlink.LINGER_S = feedlink.LINGER_S, 0.0
        try:
            await fl.tick()
            await fl.tick()
        finally:
            feedlink.LINGER_S = feedlink_linger
        await asyncio.sleep(0.2)
        assert fl.proc is None and fl.state == "off"

    asyncio.run(go())


def test_garbled_stream_ends_the_read():
    """Stray text in the stream (a library printing to stdout) must not be read as a 1.2 GB message."""
    from roplay.runtime.g2.console.feedlink import FeedLink

    async def go():
        fl = FeedLink("true")
        r = asyncio.StreamReader()
        r.feed_data(b"Init glog with processor name:python3.12\n")
        await asyncio.wait_for(fl.read(r), 1.0)
        assert "garbled" in fl.why

    asyncio.run(go())


def test_odometry_off_restarts_the_feed(monkeypatch):
    """TF can't be closed in-process: with odometry unwanted the feed asks for a fresh process."""
    monkeypatch.setenv("ROPLAY_FEED_IDLE_S", "0.3")
    p = subprocess.Popen([sys.executable, "-u", FEED, "--fake"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        p.stdin.write(b'{"hz": 5, "odom": true}\n')
        p.stdin.flush()
        msgs = read_msgs(p.stdout, 0.6)
        assert any(json.loads(m[1]).get("t") == "odom" for m in msgs if m[0] == 2)
        p.stdin.write(b'{"hz": 5, "odom": false}\n')
        p.stdin.flush()
        msgs = read_msgs(p.stdout, 2.0)
        st = [json.loads(m[1]) for m in msgs if m[0] == 2 and json.loads(m[1])["t"] == "status"]
        assert st and st[-1]["msg"] == "restart"
        assert p.wait(2) == 0
    finally:
        p.kill()


def test_lidar_frames_and_wants():
    """LiDAR: every stride-th point's xyz (a strided copy); the console merges rate (max) and stride (min)."""
    import numpy as np

    from roplay.runtime.g2.console.feed import lidar_frame

    pts = np.zeros((10, 22), np.uint8)
    pts[:, :12] = np.arange(30, dtype="<f4").reshape(10, 3).view(np.uint8)
    ts, n, stride, enc, xyz = lidar_frame(7, pts.reshape(-1), 3)
    assert (n, stride, enc) == (4, 3, 2) and np.frombuffer(xyz.tobytes(), "<f4").reshape(-1, 3)[1].tolist() == [9, 10, 11]

    if os.path.exists(os.path.join(SNAP, "lidar_static.npz")):
        p = subprocess.Popen([sys.executable, "-u", FEED, "--fake"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            p.stdin.write(b'{"hz": 0, "lidar": {"hz": 5, "stride": 4}}\n')
            p.stdin.flush()
            frames = [m[1] for m in read_msgs(p.stdout, 1.5) if m[0] == 3]
            cams = [f[0] for f in frames]
            assert cams.count(6) >= 4 and cams.count(7) >= 4
            cam, _, _, w, h, enc = struct.unpack_from("<BQQHHB", frames[0])
            assert enc == 2 and h == 4 and len(frames[0]) == 22 + 12 * w and 4000 < w < 6000
        finally:
            p.kill()

    from roplay.runtime.g2.console.feedlink import Client, FeedLink

    async def go():
        fl = FeedLink("true")
        a, b = Client(_WS()), Client(_WS())
        fl.clients |= {a, b}
        await fl.set_want(a, {"lidar": {"hz": 2, "stride": 4}})
        await fl.set_want(b, {"lidar": {"hz": 10, "stride": 1}, "cams": {"head": 5}})
        assert fl.merged()["lidar"] == {"hz": 10.0, "stride": 1}
        assert a.want["cams_on"] == {"lidar_f", "lidar_b"}
        await fl.set_want(b, {})
        assert fl.merged()["lidar"] == {"hz": 2.0, "stride": 4}
        await fl.set_want(a, {})
        assert "lidar" not in fl.merged()

    asyncio.run(go())


def test_lidar_as_mm16_for_a_page_that_asks():
    """r3 speed: a page that asks (want lidar.mm16) gets the LiDAR as int16 mm (enc 4, half the bytes), made once per
    frame on the console; another page still gets feed.py's float32 frame byte for byte; far / bad points -> 0 0 0."""
    import numpy as np

    from roplay.runtime.g2.console.feedlink import Client, FeedLink, LIDAR_MM16, lidar_mm16

    xyz = np.array([[1.2344, -0.5, 0.25], [40.0, 0, 0], [np.nan, 1, 1], [-3.0, 2.0, 1.9]], "<f4")
    body = struct.pack("<BQQHHB", 6, 11, 12, 4, 2, 2) + xyz.tobytes()
    mm = lidar_mm16(body)
    cam, ts, rd, n, stride, enc = struct.unpack_from("<BQQHHB", mm)
    assert (cam, ts, rd, n, stride, enc) == (6, 11, 12, 4, 2, LIDAR_MM16)
    got = np.frombuffer(mm, "<i2", offset=22).reshape(-1, 3)
    assert got.tolist() == [[1234, -500, 250], [0, 0, 0], [0, 0, 0], [-3000, 2000, 1900]]
    assert len(mm) - 22 == (len(body) - 22) // 2

    async def go():
        fl = FeedLink("true")
        a, b = Client(_WS()), Client(_WS())
        fl.clients |= {a, b}
        await fl.set_want(a, {"lidar": {"hz": 5, "stride": 2, "mm16": True}})
        await fl.set_want(b, {"lidar": {"hz": 5, "stride": 2}})
        assert fl.merged()["lidar"] == {"hz": 5.0, "stride": 2}  # (the robot's feed is asked the same: unchanged)
        r = asyncio.StreamReader()
        r.feed_data(struct.pack("<IB", 1 + len(body), 3) + body)
        r.feed_eof()
        with pytest.raises(asyncio.IncompleteReadError):
            await fl.read(r)
        assert a.ws.got == [("b", mm)] and b.ws.got == [("b", body)]

    asyncio.run(go())


def test_a_page_that_acks_gets_frames_only_while_few_bytes_are_in_flight():
    """r3 speed: the socket's own buffer can't see a slow link behind the ssh tunnel; a page that acks gets a camera
    frame only while fewer than MAX_INFLIGHT bytes are unacked. A page that never acked keeps the old rule."""
    from roplay.runtime.g2.console.feedlink import MAX_INFLIGHT, Client, FeedLink

    payload = b"x" * (100 << 10)
    frame = struct.pack("<IB", 1 + 22 + len(payload), 3) + struct.pack("<BQQHHB", 0, 1, 2, 640, 400, 0) + payload

    async def push(fl, k):
        r = asyncio.StreamReader()
        r.feed_data(frame * k)
        r.feed_eof()
        with pytest.raises(asyncio.IncompleteReadError):
            await fl.read(r)

    async def go():
        fl = FeedLink("true")
        acks, old = Client(_WS()), Client(_WS())
        fl.clients |= {acks, old}
        for c in (acks, old):
            await fl.set_want(c, {"cams": {"head": 10}})
        acks.ack(0)  # it acks (nothing received yet)
        await push(fl, 5)
        n_in_flight = MAX_INFLIGHT // len(frame[5:]) + 1
        assert len(acks.ws.got) == n_in_flight and acks.skipped == 5 - n_in_flight
        assert len(old.ws.got) == 5  # (never acked: only its socket's buffer counts)
        acks.ack(acks.bytes_out)  # the page caught up: frames flow again
        await push(fl, 1)
        assert len(acks.ws.got) == n_in_flight + 1
        acks.ack("garbage")  # ignored
        assert acks.acked == acks.bytes_out - len(frame[5:])

    asyncio.run(go())
