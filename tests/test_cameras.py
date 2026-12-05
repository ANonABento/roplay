"""Sim cameras: real sizes and rates, realistic flaws, and our FK + depth puts things where they are."""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
from roplay.sim.g2_model import G2_SRC  # noqa: E402

pytestmark = pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")

from roplay.embodiment import load_profile  # noqa: E402
from roplay.perception import CameraGeometry, depth_in_color, depth_points, project  # noqa: E402
from roplay.perception.camera import depth_reading, mount_transform  # noqa: E402
from roplay.robot import FakeRobot  # noqa: E402
from roplay.sim.scene import SensorNoise  # noqa: E402
from roplay.sim.sensors import noisy_depth  # noqa: E402

P = load_profile("agibot_g2_omnipicker")


@pytest.fixture(scope="module")
def geo():
    return CameraGeometry(P)


def _robot(noise=True, station="fries", seed=0):
    from roplay.sim.robot import SimRobot

    return SimRobot(seed, "demo_booth", start=station, sensor_noise=noise)


def _T_world_base(r):
    b = r.d.body(P.base_frame)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = b.xmat.reshape(3, 3), b.xpos
    return T


def test_fake_robot_gives_blank_frames_of_the_right_kind():
    r = FakeRobot(P)
    c, d = r.camera_frame("head_color"), r.camera_frame("head_depth")
    assert c.image.shape == (400, 640, 3) and c.image.dtype == np.uint8 and not c.is_depth
    assert d.image.shape == (400, 640) and d.image.dtype == np.uint16 and d.is_depth and not d.image.any()


def test_sim_frames_sizes_stamps_and_rate():
    r = _robot()
    c, d = r.camera_frame("head_color"), r.camera_frame("head_depth")
    assert c.image.shape == (400, 640, 3) and d.image.dtype == np.uint16
    assert c.stamp == d.stamp and c.intrinsics == P.cameras["head_color"].intrinsics
    assert r.camera_frame("head_depth") is d  # same frame within one period
    assert set(P.groups["head"]) <= set(c.joints) and c.base_pose == r.base_pose()
    r.advance(1 / 30)
    assert r.camera_frame("head_depth").stamp > d.stamp
    w = r.camera_frame("right_wrist_color")  # wrist cameras: full size, through their lens
    assert w.image.shape == (1056, 1280, 3) and w.distortion == P.cameras["right_wrist_color"].distortion


def _item_errors(r, geo, station="fries"):
    """Back-project the depth at each visible item's top centre; error vs where it really is."""
    d = r.camera_frame("head_depth")
    rd = depth_reading(P, geo, "head_depth", d.joints)  # registered: the colour camera's grid and lens
    T_base_world = np.linalg.inv(_T_world_base(r))
    errs = []
    for it in r.scene.items:
        if it.station != station:
            continue
        top = r.d.body(it.name).xpos.copy()
        top[2] += (it.dims[1] if it.shape == "cylinder" else it.dims[2]) / 2
        p = T_base_world[:3, :3] @ top + T_base_world[:3, 3]
        uv, zs = rd.project(p)
        u, v, z = int(round(uv[0, 0])), int(round(uv[0, 1])), zs[0]
        if not (3 <= u < 637 and 3 <= v < 397):
            continue
        patch = d.image[v - 2:v + 3, u - 2:u + 3].astype(float) * d.depth_scale_m
        patch = patch[patch > 0]
        if patch.size < 5 or abs(np.median(patch) - z) > 0.05:  # hidden behind something
            continue
        zz = np.median(patch)
        q = rd.to_frame(rd.rays([u], [v]) * zz)[0]
        errs.append(float(np.linalg.norm(q - p)))
    return errs


def test_depth_puts_items_where_they_are(geo):
    clean, noisy = [], []
    for seed in range(3):
        for st in ("fries", "drinks", "burgers"):
            clean += _item_errors(_robot(False, st, seed), geo, st)
            noisy += _item_errors(_robot(True, st, seed), geo, st)
    assert len(clean) >= 8 and len(noisy) >= 6, (len(clean), len(noisy))
    assert max(clean) < 0.006  # pixel rounding only
    assert max(noisy) < 0.02  # + mount error, depth noise


def test_table_top_from_depth(geo):
    r = _robot(noise=True)
    d = r.camera_frame("head_depth")
    pts = depth_reading(P, geo, "head_depth", d.joints).points(d.image)[0]
    table = r.venue.tables[r.venue.stations["fries"].table]
    top_z_world = table.height
    base_z = r.d.body(P.base_frame).xpos[2]
    near = pts[np.abs(pts[:, 2] - (top_z_world - base_z)) < 0.03]
    assert len(near) > 5000
    assert np.median(near[:, 2]) + base_z == pytest.approx(top_z_world, abs=0.01)


def test_twin_camera_is_off_by_the_scene_mount_error(geo):
    r = _robot(noise=True)
    d = r.camera_frame("head_color")
    T_fk = _T_world_base(r) @ geo.pose("head_color", d.joints)
    cam = r.d.cam("head_color")
    err = np.linalg.norm(cam.xpos - T_fk[:3, 3])
    assert err == pytest.approx(np.linalg.norm(r.scene.noise.cam_pos_err), abs=0.002)
    clean = _robot(noise=False)
    T0 = _T_world_base(clean) @ geo.pose("head_color", clean.camera_frame("head_color").joints)
    assert np.linalg.norm(clean.d.cam("head_color").xpos - T0[:3, 3]) < 1e-4
    R_mj = clean.d.cam("head_color").xmat.reshape(3, 3) @ np.diag([1, -1, -1])
    assert np.allclose(R_mj, T0[:3, :3], atol=1e-4)


def test_depth_noise_and_holes():
    rng = np.random.default_rng(0)
    z = np.full((400, 640), 1.5)
    n = SensorNoise(depth_sigma_at_1m=0.003, depth_hole_frac=0.05, rgb_gain=1.0,
                    cam_pos_err=(0, 0, 0), cam_rot_err=(0, 0, 0))
    img = noisy_depth(z, n, rng, 0.001)
    ok = img > 0
    assert 1 - ok.mean() == pytest.approx(0.05, abs=0.01)
    assert (img[ok] * 0.001).std() == pytest.approx(0.003 * 1.5 ** 2, rel=0.1)
    z[:, 320:] = 3.0  # a depth jump loses readings along it
    edge = noisy_depth(z, n.model_copy(update={"depth_hole_frac": 0.0}), rng, 0.001)
    assert (edge[:, 319:321] == 0).mean() > 0.4 and (edge[:, 100:300] == 0).mean() == 0
    z[:10] = 0.05  # too close
    assert not noisy_depth(z, n, rng, 0.001)[:10].any()


def test_head_depth_is_registered_to_color(geo):
    """The profile says the head depth arrives on the colour camera's pixel grid (the robot's driver
    registers it): the twin's head depth is the colour camera's depth view through its lens."""
    assert P.cameras["head_depth"].registered_to_color
    r = _robot(noise=False)
    d = r.camera_frame("head_depth")
    W, H = (int(x) for x in r.m.cam_resolution[r.m.camera("head_color").id])
    rr = mujoco.Renderer(r.m, H, W)
    rr.enable_depth_rendering()
    rr.update_scene(r.d, camera="head_color")
    truth = r.cameras._lens["head_color"](rr.render(), nearest=True)
    z = d.image * d.depth_scale_m
    both = (z > 0) & (truth < 6)
    assert both.mean() > 0.8
    assert np.median(np.abs(z[both] - truth[both])) < 0.001
    rd = depth_reading(P, geo, "head_depth", d.joints)
    assert rd.registered and rd.intrinsics == tuple(P.cameras["head_color"].intrinsics)
    assert np.allclose(rd.T, geo.pose("head_color", d.joints))


def test_twin_head_depth_frames_are_labelled_with_the_colour_grid(geo):
    """The twin's head depth frame carries the colour camera's intrinsics and lens (the grid it is on),
    not the depth sensor's own (314.64, pinhole): a reader of the frame alone gets the same points as
    depth_reading."""
    hc = P.cameras["head_color"]
    assert tuple(P.cameras["head_depth"].intrinsics) != tuple(hc.intrinsics)
    r = _robot(noise=False)
    d = r.camera_frame("head_depth")
    assert tuple(d.intrinsics) == tuple(hc.intrinsics) and d.distortion == hc.distortion and d.distortion
    assert d.depth_scale_m == P.cameras["head_depth"].depth_scale_m
    rd = depth_reading(P, geo, "head_depth", d.joints)
    assert np.allclose(depth_points(d, rd.T, stride=8), rd.points(d.image, stride=8)[0])


def test_depth_in_color_for_an_unregistered_depth_camera(geo):
    """depth_in_color (for a depth camera that is NOT registered): a pinhole depth image rendered
    from the depth sensor's own mount + intrinsics, moved into the colour image, matches the
    colour camera's depth view."""
    r = _robot(noise=False)
    r.camera_frame("head_color")  # the sim cameras set up (the colour camera renders wider, for its lens)
    cd, hc = P.cameras["head_depth"], P.cameras["head_color"]
    m = r.m
    cid = m.camera("head_depth").id
    w, h = cd.size
    rr = mujoco.Renderer(m, h, w)
    rr.enable_depth_rendering()
    rr.update_scene(r.d, camera="head_depth")  # the model's head_depth camera: the sensor's own mount + intrinsics
    assert tuple(int(x) for x in m.cam_resolution[cid]) == (w, h)
    z = rr.render()
    from roplay.robot.interface import CameraFrame

    d = CameraFrame("head_depth", 0.0, np.round(z * 1000).astype(np.uint16), tuple(cd.intrinsics), 0.001)
    link, T_link_color = mount_transform(P, "head_color")
    _, T_link_depth = mount_transform(P, "head_depth")
    T_color_depth = np.linalg.inv(T_link_color) @ T_link_depth
    zc = depth_in_color(d, hc.size, hc.intrinsics, T_color_depth, hc.distortion)
    W, H = (int(x) for x in m.cam_resolution[m.camera("head_color").id])
    rr = mujoco.Renderer(m, H, W)
    rr.enable_depth_rendering()
    rr.update_scene(r.d, camera="head_color")
    truth = r.cameras._lens["head_color"](rr.render())
    both = (zc > 0) & (truth < 6)
    assert both.mean() > 0.8
    assert np.median(np.abs(zc[both] - truth[both])) < 0.003
