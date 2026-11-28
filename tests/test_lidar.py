"""Sim LiDARs: sweeps at the profile rate, points land on the furniture, the robot is filtered out."""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
from roplay.sim.g2_model import G2_SRC  # noqa: E402

pytestmark = pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")

from roplay.embodiment import load_profile  # noqa: E402
from roplay.perception import base_to_map, drop_self, obstacles_2d, scan_to_base  # noqa: E402
from roplay.robot import FakeRobot  # noqa: E402

P = load_profile("agibot_g2_omnipicker")


def _robot(noise=True, station="fries", seed=0):
    from roplay.sim.robot import SimRobot

    return SimRobot(seed, "demo_booth", start=station, sensor_noise=noise)


def _obstacles_map(r, name):
    sc = r.lidar_scan(name)
    base_z = float(r.d.body(P.base_frame).xpos[2])
    o = obstacles_2d(scan_to_base(sc, P), base_z)
    return base_to_map(np.c_[o, np.zeros(len(o))], sc.base_pose)[:, :2]


def test_profile_lists_two_checked_lidars():
    assert set(P.lidars) == {"lidar_front", "lidar_rear"}
    assert all(s.verified for s in P.lidars.values())  # model, rate, points, mounts read on the robot


def test_fake_robot_scan_is_empty():
    sc = FakeRobot(P).lidar_scan("lidar_front")
    assert sc.points.shape == (0, 3)


def test_sweeps_come_at_the_profile_rate():
    r = _robot()
    a = r.lidar_scan("lidar_front")
    assert r.lidar_scan("lidar_front") is a
    r.advance(0.1)
    b = r.lidar_scan("lidar_front")
    assert b.stamp == pytest.approx(a.stamp + 0.1) and b.points.dtype == np.float32
    rng = np.linalg.norm(b.points, axis=1)
    sigma = P.lidars["lidar_front"].range_sigma_m  # cut at 0.1 m by true range, then noise
    assert len(b.points) > 5000 and rng.min() >= 0.1 - 5 * sigma and rng.max() <= 40.0 + 5 * sigma
    assert not np.array_equal(a.points[:100], b.points[:100])  # new directions every sweep


@pytest.mark.parametrize("noise,tol,frac", [(False, 0.005, 0.995), (True, 0.06, 0.97)])
def test_low_points_land_on_the_furniture(noise, tol, frac):
    for seed, station in ((0, "fries"), (1, "drinks"), (2, "counter")):
        r = _robot(noise, station, seed)
        for name in P.lidars:
            o = _obstacles_map(r, name)
            assert len(o) > 1000, (seed, name)
            gap = r.venue.clearance(o[:, 0], o[:, 1])
            assert (gap < tol).mean() > frac, (seed, station, name, float(np.percentile(gap, 99)))
            assert gap.max() < 0.15, (seed, station, name, float(gap.max()))  # no phantom obstacles


def test_the_robot_itself_is_filtered_out():
    r = _robot(False)
    pts = np.vstack([scan_to_base(r.lidar_scan(n), P) for n in P.lidars])
    raw_self = (np.abs(pts[:, 0]) < 0.40) & (np.abs(pts[:, 1]) < 0.34)
    assert raw_self.sum() > 200  # torso and wheels are in the raw sweep, as on the robot
    assert not ((np.abs(drop_self(pts)[:, :2]) < (0.40, 0.34)).all(axis=1)).any()


def test_front_and_rear_together_see_all_around():
    r = _robot(False, "counter")
    base_z = float(r.d.body(P.base_frame).xpos[2])
    o = np.vstack([obstacles_2d(scan_to_base(r.lidar_scan(n), P), base_z) for n in P.lidars])
    az = np.degrees(np.arctan2(o[:, 1], o[:, 0]))
    hist, _ = np.histogram(az, bins=36, range=(-180, 180))
    assert (hist > 0).mean() > 0.9  # walls / tables seen in nearly every 10-degree sector
