"""nav4 step `arrive`, items 2-5: the head depth floor watch fused into the LiDAR watch (floor_watch.py), speed truth
(speed_truth.py: three witnesses of a drive, the twist gain), the landmark looks' GPU modes (landmarks.LookScheduler),
and the runbook's new stages (scripts/nav_robot.py check / speed / arrive on the fake)."""

from __future__ import annotations

import math
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from roplay.runtime.navigation import floor_watch as fw
from roplay.runtime.navigation import speed_truth as st
from roplay.runtime.navigation.landmarks import (DENSE, LOOK_GPU_SHARE_MAX, ON_REQUEST, SPARSE, LookScheduler, look_gpu_s,
                                                 looks_mode, sparse_gap_s)
from roplay.runtime.navigation.watch import ObstacleWatch, stopping_distance


def _floor(x0=0.4, x1=2.0, side=0.6, step=0.02) -> np.ndarray:
    xs, ys = np.meshgrid(np.arange(x0, x1, step), np.arange(-side, side, step))
    return np.c_[xs.ravel(), ys.ravel(), np.zeros(xs.size)]


def _box(x, y=0.0, h=0.15, half=0.1, step=0.02) -> np.ndarray:
    """The faces a camera above and behind sees: the near face and the top."""
    ys, zs = np.meshgrid(np.arange(y - half, y + half, step), np.arange(0.0, h, step))
    near = np.c_[np.full(ys.size, x), ys.ravel(), zs.ravel()]
    xs, ys2 = np.meshgrid(np.arange(x, x + 2 * half, step), np.arange(y - half, y + half, step))
    top = np.c_[xs.ravel(), ys2.ravel(), np.full(xs.size, h)]
    return np.vstack([near, top])


# --- the floor watch ---------------------------------------------------------------------------------------------------
def test_floor_split_keeps_low_boxes_drops_the_floor_and_specks_and_measures_the_near_edge():
    rng = np.random.default_rng(0)
    floor = _floor() + np.c_[np.zeros((len(_floor()), 2)), rng.normal(0, 0.008, len(_floor()))]
    specks = np.array([[1.0, 0.1, 0.2], [1.5, -0.2, 0.3]])  # flying pixels: one per cell
    obs, near = fw.floor_split(np.vstack([floor, specks]))
    assert len(obs) == 0 and near == pytest.approx(0.4, abs=0.05)
    obs, _ = fw.floor_split(np.vstack([floor, _box(1.0)]))
    assert len(obs) > 20 and obs[:, 0].min() == pytest.approx(1.0, abs=0.03)


def test_the_fused_watch_stops_for_a_box_the_lidar_misses():
    w = ObstacleWatch(profile=None, base_z=0.067)
    w.obstacles = lambda scans: np.zeros((0, 2))  # the LiDARs see nothing low (12-15: 7 points, under MIN_POINTS)
    obs, _ = fw.floor_split(np.vstack([_floor(), _box(0.40 + stopping_distance(0.3) - 0.05)]))
    v = None
    for _ in range(3):
        v = w.update([], (1.0, 0.0), 0.3, 5.0, extra=obs)
    assert v.stop and v.distance < stopping_distance(0.3)
    w.reset()
    for _ in range(3):
        v = w.update([], (1.0, 0.0), 0.3, 5.0, extra=np.zeros((0, 2)))
    assert not v.stop


def test_a_box_in_the_blind_zone_is_remembered_and_forgotten_once_seen_gone():
    clock, odom = [0.0], [(0.0, 0.0, 0.0)]
    frame = {"pts": np.vstack([_floor(0.9), _box(1.0)])}  # seen ahead, the view starting 0.9 m out
    W = fw.FloorWatch(lambda: (clock[0], frame["pts"]), odom=lambda: odom[0], clock=lambda: clock[0])
    assert len(W.obstacles((1.0, 0.0), 0.0)) == 0  # one frame's blob isn't handed on (the floor watch confirms)
    clock[0], frame["pts"] = 0.1, frame["pts"].copy()  # a second frame sees it at the same spot
    assert len(W.obstacles((1.0, 0.0), 0.0))
    odom[0] = (0.5, 0.0, 0.0)  # drove 0.5 m: the box is 0.5 m ahead, under the view's near edge (0.9 m)
    clock[0], frame["pts"] = 1.0, _floor(0.9)
    got = W.obstacles((1.0, 0.0), 0.0)
    assert len(got) and got[:, 0].min() == pytest.approx(0.5, abs=0.03)
    clock[0] = 1.0 + fw.FLOOR_MEMORY_S + 0.1
    assert len(W.obstacles((1.0, 0.0), 0.0)) == 0  # old enough: forgotten
    W2 = fw.FloorWatch(lambda: (clock[0], frame["pts"]), odom=lambda: odom[0], clock=lambda: clock[0])
    frame["pts"] = np.vstack([_floor(0.4), _box(1.0)])
    W2.obstacles((1.0, 0.0), 0.0)
    clock[0], frame["pts"] = clock[0] + 0.1, frame["pts"].copy()
    assert len(W2.obstacles((1.0, 0.0), 0.0))
    clock[0] += 0.1
    frame["pts"] = _floor(0.4)  # the view reaches past it now and it's gone (someone moved it)
    assert len(W2.obstacles((1.0, 0.0), 0.0)) == 0


def test_a_stale_frame_is_not_used_and_the_drive_pitch_covers_the_stopping_zone():
    W = fw.FloorWatch(lambda: (0.0, _box(1.0)), clock=lambda: 1.0)
    assert len(W.obstacles()) == 0 and W.stats.stale == 1
    from roplay.runtime.navigation.floor_watch_twin import coverage

    c = coverage()
    assert c["least_pitch_rad"] <= fw.DRIVE_HEAD_PITCH and c["by_pitch"][str(fw.DRIVE_HEAD_PITCH)]["ok"]


def test_attach_puts_it_on_the_guard_unless_switched_off(monkeypatch):
    from roplay.runtime.navigation.fake_vendor import fake_driver

    d, w, _ = fake_driver(speedup=10.0)
    try:
        monkeypatch.setenv(fw.FLOOR_ENV, "0")
        assert fw.attach(d, lambda: None) is None and d.guard.floor is None
        monkeypatch.delenv(fw.FLOOR_ENV)
        assert fw.attach(d, lambda: None) is d.guard.floor is not None
        d.guard.check((1.0, 0.0), 0.0, 1.0)  # no frame: the LiDAR watch alone, no error
        assert d.guard.floor.stats.stale == 1 and "floor_watch_ms" in d.budget.summary()
    finally:
        d.close()
        w.close()


def test_the_speck_filter_and_the_strided_lift_give_the_old_answers():
    """12-17 watch cost: the 1-D cell keys keep exactly the points np.unique(axis=0) kept, and DepthReading.points on
    the strided grid gives the points (and order) of the full-size mask it replaced."""
    from roplay.perception.camera import DepthReading

    rng = np.random.default_rng(1)
    xy = np.vstack([rng.uniform([0, -0.6], [1.6, 0.6], (3000, 2)), rng.uniform([-50, -50], [50, 50], (50, 2))])
    for pts in (xy[:3000], xy, xy * 400):  # bincount and (huge spans) unique paths
        ij = np.floor(pts / fw.FLOOR_CELL).astype(np.int64)
        _, inv, counts = np.unique(ij, axis=0, return_inverse=True, return_counts=True)
        assert np.array_equal(fw.speck_filter(pts), pts[counts[inv.ravel()] >= fw.FLOOR_CELL_MIN])
    depth = rng.integers(0, 5000, (400, 640)).astype(np.uint16)
    T = np.eye(4)
    T[:3, 3] = (0.1, 0.0, 1.2)
    rd = DepthReading(T, (380.0, 380.0, 320.0, 200.0), (0.01, -0.02, 0.0, 0.0, 0.0), 0.001)
    for stride, mask in ((4, None), (1, None), (3, rng.random((400, 640)) > 0.3)):
        full = np.zeros(depth.shape, bool)
        full[::stride, ::stride] = True if mask is None else mask[::stride, ::stride]
        full &= (depth > 0) & (depth * 0.001 < 3.6)
        pc, uv = rd.points_cam(depth, full)
        p, uv2 = rd.points(depth, mask, stride=stride, max_range=3.6)
        assert np.array_equal(uv, uv2) and np.allclose(p, rd.to_frame(pc), atol=1e-12)


class _Cam:
    """A GDK Camera with one depth stream: frame k has stamp k (tests advance it)."""

    def __init__(self):
        self.k, self.reads = 1, 0

    def get_latest_image(self, kind, wait_ms):
        import types

        self.reads += 1
        assert kind == "depth"  # never the colour stream
        raw = np.full((4, 6), 1000 + self.k % 1000, np.uint16)
        return types.SimpleNamespace(data=raw.tobytes(), height=4, width=6, timestamp_ns=self.k)


def test_the_depth_feed_decodes_each_new_frame_once_and_hands_back_the_same_one():
    from roplay.runtime.g2.head_feed import DepthFeed

    cam, joints = _Cam(), []
    feed = DepthFeed(cam, "depth", lambda: joints.append(1) or {"j": 0.1})
    a = feed()
    assert a.color is None and a.depths[0].dtype == np.uint16 and a.depths[0][0, 0] == 1001 and a.joints == {"j": 0.1}
    assert feed() is a and feed.decoded == 1  # the same frame: no decode
    assert len(joints) == 2 and len(feed.jlog.t) == 0  # (each read reads the joints: no head joints in them to log)
    once = feed.new_only()
    assert once() is a and once() is None  # follow's tracker: each frame once (HeadFeed's old semantics)
    cam.k = 2
    b = feed()
    assert b is not a and b.depths[0][0, 0] == 1002 and feed.decoded == 2 and once() is b


def _tilted(p: np.ndarray, slope_x: float, slope_y: float = 0.0, off: float = 0.0) -> np.ndarray:
    """Points as a head model off by a small rotation (about the camera) / height reads them: the floor then reads
    z ~ off + sx x + sy y."""
    c = np.array(fw.CAM_PIVOT)
    a, b = math.atan(slope_x), math.atan(slope_y)
    Ry = np.array([[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]])  # x up by sx per m
    Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    return (p - c) @ (Rx @ Ry).T + c + [0.0, 0.0, off]


def test_the_floor_fit_takes_out_a_head_model_error_and_keeps_the_boxes():
    """nav-floor-scorecard: a 5 deg pitch / 2 deg roll / 3 cm height error read the flat floor up to 14 cm 'high' at
    1.6 m (12-17: 2-9 cm at 1-1.6 m with the head moving): the frame's own floor plane takes it out; a 6 cm box stays."""
    rng = np.random.default_rng(3)
    floor = _floor(0.5, 3.0, 1.5, 0.03)
    floor[:, 2] += rng.normal(0, 0.006, len(floor))
    for sx, sy, off in ((0.087, 0.035, 0.03), (-0.087, -0.035, -0.03), (0.0, 0.0, 0.0)):
        obs, _ = fw.floor_split(_tilted(floor, sx, sy, off))
        assert len(obs) == 0, (sx, sy, off)
        fit = fw.fit_floor(_tilted(floor, sx, sy, off))
        assert fit.ok and fit.bx == pytest.approx(sx, abs=0.01) and fit.by == pytest.approx(sy, abs=0.01)
        obs, _ = fw.floor_split(_tilted(np.vstack([floor, _box(1.0, h=0.06)]), sx, sy, off))
        assert len(obs) > 10 and obs[:, 0].min() == pytest.approx(1.0, abs=0.03)


def test_a_sliver_of_floor_beside_a_person_cant_tilt_the_floor_into_the_band():
    """12-18 run 140957 (replayed by floor_card): a person 1.0 m ahead fills the view, the floor shows only at
    1.3-1.5 m, 3 cm low; 048ae91's line fit tilted through the shoes and lifted that floor 8-9 cm into the band."""
    person = np.vstack([np.c_[np.full(400, 1.0) + np.random.default_rng(1).uniform(0, 0.2, 400),
                              np.random.default_rng(2).uniform(-0.25, 0.25, 400),
                              np.random.default_rng(3).uniform(0.0, 1.6, 400)]])
    sliver = _floor(1.3, 1.55, 0.6, 0.03)
    sliver[:, 2] -= 0.033
    obs, _ = fw.floor_split(np.vstack([person, sliver]))
    assert len(obs) and obs[:, 0].max() < 1.25  # the person's legs only, nothing on the floor behind them


def test_a_remembered_box_face_stays_when_the_frame_sees_only_its_top():
    """The memory keeps what no later frame contradicts: driving up to a box, its near face goes under the view while
    the top is still seen; the floor watch's distance stays at the face (the old 'replace where seen' rule lost it and
    read the box 7-14 cm farther in the sim card)."""
    clock, odom = [0.0], [(0.0, 0.0, 0.0)]
    frame = {"pts": np.vstack([_floor(0.6), _box(1.0, h=0.15)])}
    W = fw.FloorWatch(lambda: (clock[0], frame["pts"]), odom=lambda: odom[0], clock=lambda: clock[0])
    W.obstacles((1.0, 0.0), 0.0)
    clock[0], frame["pts"] = 0.1, frame["pts"].copy()  # a second frame
    assert W.obstacles((1.0, 0.0), 0.0)[:, 0].min() == pytest.approx(1.0, abs=0.03)
    odom[0], clock[0] = (0.5, 0.0, 0.0), 0.5  # 0.5 m on: the face is 0.5 m ahead, the view sees the top from 0.57 m
    b = _box(0.5, h=0.15)
    frame["pts"] = np.vstack([_floor(0.75), b[(b[:, 2] >= 0.149) & (b[:, 0] >= 0.57)]])
    got = W.obstacles((1.0, 0.0), 0.0)
    from roplay.runtime.navigation.watch import strip_distance

    assert strip_distance(got, (1.0, 0.0)) == pytest.approx(0.10, abs=0.03)  # face 0.5 m - the bumper 0.4 m


def test_the_depth_feed_hands_the_joints_at_the_frames_exposure():
    """12-17: the joints read with a head frame are ~0.14 s newer than its exposure; the feed logs the head's joints at
    every read and gives each new frame `exposure_joints` (and `head_rate`), which the floor watch lifts with."""
    from roplay.runtime.g2.head_feed import DepthFeed

    cam, now = _Cam(), [10.0]
    pitch = lambda t: 0.6 * (t - 10.0)  # a head pitching down at 0.6 rad/s  # noqa: E731
    feed = DepthFeed(cam, "depth", lambda: {fw.HEAD_PITCH_J: pitch(now[0]), fw.HEAD_YAW_J: 0.0}, clock=lambda: now[0])
    for k in range(30):  # 30 Hz reads, each a new frame stamped at its arrival (camera clock = ours + 5 s)
        now[0] = 10.0 + k / 30
        cam.k = int((now[0] + 5.0) * 1e9)
        f = feed()
    assert f.joints[fw.HEAD_PITCH_J] == pytest.approx(pitch(now[0]))
    assert f.exposure_joints[fw.HEAD_PITCH_J] == pytest.approx(pitch(now[0] - fw.HEAD_LAG_S), abs=1e-3)
    assert f.head_rate == pytest.approx(0.6, abs=0.01)
    fe, fixed = fw.exposure_frames(f)
    assert fixed and fe.joints[fw.HEAD_PITCH_J] == f.exposure_joints[fw.HEAD_PITCH_J]


def test_the_lift_worker_hands_the_newest_lift_and_never_a_stale_one():
    clock = [0.0]
    reads = []

    def read():
        reads.append(clock[0])
        return (clock[0], _box(1.0), fw.floor_split(np.vstack([_floor(), _box(1.0)])))

    w = fw.LiftWorker(read, clock=lambda: clock[0], period=0.01, idle_s=0.2)
    try:
        got = w()  # the first read: inline (nothing lifted yet), as the old path
        assert got[0] == 0.0 and w.inline == 1
        W = fw.FloorWatch(w, clock=lambda: clock[0])
        assert len(W.obstacles()) > 20  # the split the source gave is used
        clock[0] = 10.0  # the thread's result is now far older than FRAME_MAX_AGE on the driver's clock ...
        import time

        deadline = time.monotonic() + 2.0
        while (w._latest is None or w._latest[0] < 10.0) and time.monotonic() < deadline:
            time.sleep(0.005)  # ... until the thread lifts again
        assert w._latest[0] == 10.0 and w()[0] == 10.0
        w._latest = (0.0,) + w._latest[1:]  # a starved thread: the tick lifts inline, never uses the stale one
        n = w.inline
        assert w()[0] == 10.0 and w.inline == n + 1
        time.sleep(0.4)  # no reads for idle_s: the thread stops (no CPU while parked)
        assert w._thread is None
        k = len(reads)
        time.sleep(0.05)
        assert len(reads) == k
    finally:
        w.stop()


# --- speed truth -------------------------------------------------------------------------------------------------------
def test_icp_recovers_a_straight_drive():
    rng = np.random.default_rng(1)
    walls = np.vstack([np.c_[np.linspace(-3, 5, 400), np.full(400, 2.0)], np.c_[np.linspace(-3, 5, 400), np.full(400, -2.5)],
                       np.c_[np.full(300, 5.0), np.linspace(-2.5, 2, 300)], np.c_[np.full(80, 1.5), np.linspace(0.8, 1.2, 80)]])
    after = walls - [2.0, 0.0] + rng.normal(0, 0.01, walls.shape)
    x, y, th, n = st.icp_shift(walls, after, guess=(1.9, 0.05, 0.0))
    assert x == pytest.approx(2.0, abs=0.02) and abs(y) < 0.02 and abs(th) < 0.01 and n > 100


def test_verdict_tells_the_reading_from_the_base():
    jitter = {"map": {"median": 0.30, "max": 0.33}, "map_read": {"median": 0.30, "max": 0.37}, "odom": {"median": 0.30, "max": 0.30}}
    v = st.verdict(0.3, jitter, {"map": 2.0, "odom": 2.01, "lidar_icp": 2.0})
    assert abs(v["base_gain"] - 1.0) < 0.01 and "jitter" in v["why"]
    fast = {"map": {"median": 0.36, "max": 0.38}, "odom": {"median": 0.36, "max": 0.36}}
    v = st.verdict(0.3, fast, {"map": 2.0, "odom": 2.0})
    assert v["base_gain"] == pytest.approx(1.2) and "ROPLAY_NAV_TWIST_GAIN=1.20" in v["why"]


def test_the_twist_gain_holds_the_ceiling_on_an_overshooting_base():
    over = st.fake_drive(twist_gain=1.2)
    assert over["base_gain"] == pytest.approx(1.2, abs=0.03)
    held = st.fake_drive(twist_gain=1.2, cmd_gain=1.2)  # (12-17: base_gain is the base's own; vs_command what we meant)
    assert held["vs_command"] == pytest.approx(1.0, abs=0.03) and held["dist_spread_m"] <= st.AGREE_M
    assert held["base_gain"] == pytest.approx(1.2, abs=0.04) and held["set_twist_gain"] is None


# --- landmark look modes ------------------------------------------------------------------------------------------------
def test_look_modes():
    assert looks_mode({}) == SPARSE and looks_mode({"ROPLAY_NAV_LOOKS": "dense"}) == DENSE
    assert looks_mode({"ROPLAY_NAV_LOOKS": "bogus"}) == SPARSE
    assert not LookScheduler(mode=ON_REQUEST).due((0.0, 0.0, 0.0), 0.0)
    dense = LookScheduler(every_m=1.5, mode=DENSE)
    s = LookScheduler(mode=SPARSE)
    looks = {"dense": 0, "sparse": 0}
    t = 0.0
    for k in range(60):  # 3 m straight at 0.3 m/s (10 Hz), then standing 2 s, then a 90 deg turn on the spot
        t += 0.1
        if k < 30:
            p = (0.03 * (k + 1) * 3.33, 0.0, 0.0)
        elif k < 50:
            p = (3.0, 0.0, 0.0)
        else:
            p = (3.0, 0.0, (k - 49) * math.radians(9))
        for name, sc in (("dense", dense), ("sparse", s)):
            if sc.due(p, t):
                sc.took(p, t)
                looks[name] += 1
    assert looks["dense"] >= 3  # the start, every 1.5 m, the turn
    assert 1 <= looks["sparse"] < looks["dense"]  # the stop (the turn comes within the gap)
    assert look_gpu_s(11) / sparse_gap_s(11) == pytest.approx(LOOK_GPU_SHARE_MAX)  # the share cap by construction


# --- the runbook's new stages on the fake --------------------------------------------------------------------------------
@pytest.fixture
def nav_robot(tmp_path, monkeypatch):
    monkeypatch.setenv("ROPLAY_DATA", str(tmp_path))
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts"))
    import importlib

    import nav_robot as nr

    nr = importlib.reload(nr)
    yield nr


@pytest.mark.parametrize("argv", [["check", "--fake"], ["speed", "--fake", "--dist", "2.0"],
                                  ["arrive", "--fake", "--supervised"]])
def test_nav4_stages_pass_on_the_fake_and_say_what_next(nav_robot, capsys, argv):
    assert nav_robot.main(argv) == 0
    out = capsys.readouterr().out
    assert "next:" in out
    if argv[0] in ("check", "speed"):
        assert "VERDICT" in out


def test_a_block_by_a_low_box_is_said_as_such_and_asks_the_person():
    """User 12-15: when the floor watch (or the LiDAR watch) blocks a drive, the robot says what it sees and asks."""
    import types

    from roplay.runtime.navigation.nav_tools import BLOCKED_ASK, stopped_line

    w = ObstacleWatch(profile=None, base_z=0.067)
    w.obstacles = lambda scans: np.zeros((0, 2))
    obs, _ = fw.floor_split(np.vstack([_floor(), _box(0.8)]))
    v = w.update([], (1.0, 0.0), 0.3, 5.0, extra=obs)
    assert v.low  # the nearest thing came from the head depth alone
    w.obstacles = lambda scans: np.array([[0.5 + i * 0.001, 0.0] for i in range(20)])  # the LiDAR sees something nearer
    assert not w.update([], (1.0, 0.0), 0.3, 5.0, extra=obs).low
    line = stopped_line("the shelf", types.SimpleNamespace(status="blocked", why="something low stayed in the way"))
    assert line == f"I stopped on the way to the shelf: something low stayed in the way. {BLOCKED_ASK}"
    assert BLOCKED_ASK not in stopped_line("the shelf", types.SimpleNamespace(status="stopped", why="cancelled"))
    assert stopped_line("the shelf", types.SimpleNamespace(status="refused", why="no LiDAR")) == \
        "I couldn't set off to the shelf: I can't watch for obstacles right now."  # (never "stopped on the way" when
    #   it never set off; nav5: the reason in plain words, spoken.plain)


def test_real_nav_names_a_low_block_when_the_floor_watch_held_it():
    """real_nav's blocked reason says 'something low' when the floor watch alone saw it (fake vendor: a box the
    LiDARs miss, put in the floor watch's frame)."""
    from roplay.runtime.navigation.fake_vendor import fake_driver

    d, w, _ = fake_driver(speedup=10.0)
    try:
        box = np.vstack([_floor(), _box(0.45)])  # 5 cm off the bumper: inside the approach's stopping distance
        d.guard.floor = fw.FloorWatch(lambda: (w.clock(), box), odom=d.base.pose, clock=w.clock)
        r = d.approach((1.0, 0.0, 0.0), threading.Event())  # a leg straight at it (the box stays ahead)
        assert r.status == "blocked" and r.why.startswith("something low stayed in the way"), (r.status, r.why)
    finally:
        d.close()
        w.close()
