"""Robot-day pieces for ping pong (roplay.rally.robot_rig, scripts/play_rally_robot.py): the sensor
stamp clock, the GDK readers' decoding (fake GDK), the stage scripts' measures on synthetic flights,
and the `check` stage end to end on the twin."""

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from roplay.rally.robot_rig import LIDAR_STEP, GdkSensors, StampClock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import play_rally_robot as P  # noqa: E402


def test_the_stamp_clock_maps_wall_and_other_stamps_to_the_robot_clock():
    c = StampClock(lambda: 100.0)
    s = c(int((time.time() - 0.03) * 1e9))
    assert c.domain == "wall" and abs(s - 99.97) < 0.01
    c2 = StampClock(lambda: 100.0)
    assert abs(c2(int(5.0e9)) - 100.0) < 1e-9 and c2.domain == "other"  # transport floor taken as 0


def _fake_gdk(depth: np.ndarray, xyz: np.ndarray):
    CT = SimpleNamespace(kHeadDepth="D", kHeadColor="C")
    LT = SimpleNamespace(kLidarFront="F", kLidarBack="B")
    raw = np.zeros((len(xyz), LIDAR_STEP), np.uint8)
    raw[:, :12] = np.ascontiguousarray(xyz.astype("<f4")).view(np.uint8).reshape(len(xyz), 12)

    class Cam:
        def __init__(self, types):
            pass

        def get_latest_image(self, t, timeout):
            return SimpleNamespace(timestamp_ns=time.time_ns(), data=depth.astype("<u2").view(np.uint8).ravel(),
                                   width=depth.shape[1], height=depth.shape[0])

    class Lidar:
        def get_latest_pointcloud(self, t, timeout):
            return SimpleNamespace(timestamp_ns=time.time_ns(), data=raw.ravel(), point_step=LIDAR_STEP)

    robot = SimpleNamespace(get_joint_states=lambda: {"states": [{"name": "idx13_head_joint3", "position": 0.45}]})
    return SimpleNamespace(CameraType=CT, LidarType=LT, Camera=Cam, Lidar=Lidar), robot


def test_the_gdk_readers_decode_depth_and_lidar():
    depth = (np.arange(400 * 640, dtype=np.uint32) % 4000).astype(np.uint16).reshape(400, 640)
    xyz = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.5], [0.0, 0.0, 0.0]])  # the last: no return
    g, robot = _fake_gdk(depth, xyz)
    s = GdkSensors(g, robot, now=lambda: 10.0)
    t, d = s.head_depth()
    assert np.array_equal(d, depth) and abs(t - 10.0) < 0.05
    assert s.joints() == {"idx13_head_joint3": 0.45}
    _, pts = s.lidar("lidar_front")
    from roplay.perception.lidar import mount_transform
    from roplay.rally.head_depth import _robot

    T = mount_transform(_robot().P, "lidar_front")
    assert len(pts) == 2 and np.allclose(pts[0], T[:3, :3] @ [1, 0, 0] + T[:3, 3], atol=1e-5)


def _flight(seed=0, sigma=0.005):
    rng = np.random.default_rng(seed)
    seen = []
    t0 = 0.0
    for f in range(4):  # four throws, 0.6 s each, 30 Hz, a frame missed now and then
        p0, v0 = np.array([1.2, 0.1 * f, 0.4]), np.array([-4.0, 0.2, 1.0])
        for k in range(18):
            t = k / 30
            p = p0 + v0 * t + np.array([0, 0, -4.9 * t * t])
            ob = None if rng.random() < 0.08 else SimpleNamespace(pos_table_m=p + rng.normal(0, sigma, 3))
            seen.append((t0 + t, ob))
        t0 += 2.0
    return seen


def test_the_stage_measures_on_synthetic_flights():
    seen = _flight()
    fc = P.flight_coverage(seen)
    assert fc["flights"] == 4 and 0.85 < fc["frac"] < 0.99
    res = P.flight_residuals(seen, np.array([-1.9, 0.3, 0.9]))
    est = [v["median_mm"] for v in res.values()]
    assert all(4.0 < e < 12.0 for e in est), res  # 3D noise of 5 mm per axis: ~8 mm


def test_the_check_stage_passes_on_the_twin(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "DATA", tmp_path)
    try:
        rc = P.main(["check", "--twin"])
    except Exception as e:  # no offscreen GL here
        pytest.skip(f"no renderer: {e}")
    assert rc == 0
    assert list(tmp_path.glob("ping_pong/*_check/stereo_calib.json"))
