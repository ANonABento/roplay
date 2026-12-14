"""The ready pose's head-camera view check (roplay.motion.ready.ViewCheck): rays, no rendering.

It replaced two segmentation renders per pose (12-08): a real run must not need GL for it, and it is ~50x
quicker (a few ms a pose). The counts are the render's but at the edges (the render-vs-rays test below)."""

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from roplay.embodiment.profile import load_profile
from roplay.motion import ready
from roplay.motion.ready import READY_HIDDEN_SLACK, ViewCheck, hidden_px, ready_pose
from roplay.sim import gl

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "data" / "robot" / "a4" / "demo_table.yaml"
START = ROOT / "data" / "robot" / "a4" / "voice_1533" / "start_joints.json"
PROFILE = load_profile("agibot_g2_omnipicker")


@pytest.fixture(scope="module")
def twin():
    from roplay.motion import ik as IK
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import load, to_scene

    home = json.loads(START.read_text())
    r = SimRobot(scene=to_scene(load(SCENE), 0), start_joints=home, sensor_noise=False)
    ik = IK.ArmIK(PROFILE, r.m, "right")
    ik.sync(r.d.qpos)
    return r, ik, {j: float(home[j]) for j in ik.joints}


@pytest.fixture
def no_gl(monkeypatch):
    """Any renderer -- roplay.sim.gl's or mujoco's own -- raises (and is counted)."""
    made = []

    def refuse(*a, **k):
        made.append(a)
        raise gl.RenderUnavailable("no rendering in this test")

    class Refused:
        def __init__(self, *a, **k):
            refuse(*a)

    monkeypatch.setattr(gl, "renderer", refuse)
    monkeypatch.setattr(mujoco, "Renderer", Refused)
    return made


def test_an_arm_between_the_camera_and_an_item_hides_it(twin, no_gl):
    r, ik, home = twin
    v = ViewCheck(r, ik.joints)
    assert v.rays()["can_0"] >= 30 and v.rays()["bin"] >= 100  # every item and the bin are sampled
    cam, can = np.array(r.d.cam_xpos[r.m.camera("head_color").id]), np.array(r.d.body("can_0").xpos)
    res = ik.solve(cam + 0.6 * (can - cam), None, frame="world", seed=home, natural=False)  # the hand on the line of sight
    assert res is not None and res.ok
    q = {j: float(res.q[j]) for j in ik.joints}
    h, h_home = v.hidden(q, per_body=True), v.hidden(home, per_body=True)
    seen = v.rays()["can_0"] * v.keep_stride ** 2
    assert h["bodies"]["can_0"] > 0.3 * seen, (h, seen)  # much of the can is behind the hand ...
    assert h_home["bodies"]["can_0"] == 0  # ... which the start pose leaves in view
    assert h["keep"] > h_home["keep"] + READY_HIDDEN_SLACK  # so it is no ready pose
    assert hidden_px(r, q)["keep"] == h["keep"]  # the one-pose call says the same
    assert no_gl == []


def test_a_clear_view_hides_nothing(twin, no_gl):
    from roplay.sim.view import TRAVEL

    r, ik, home = twin
    v = ViewCheck(r, ik.joints)
    folded = v.hidden({j: TRAVEL[j] for j in ik.joints}, per_body=True)
    assert folded["keep"] == 0 and folded["table"] == 0, folded  # the arm folded away: nothing hidden
    h = v.hidden(home, per_body=True)  # the start pose: the hand over the table's corner, the items in view
    assert h["bodies"]["can_0"] == 0 and h["bodies"]["sock_roll_0"] == 0, h
    assert h["keep"] < 2000, h  # (a corner of the bin's rim; the render said 769 px)
    assert 0 < v.rays_cast < len(v.uv)  # only the rays where an arm may be are cast
    assert no_gl == []


def test_the_rays_are_the_pinhole_mujoco_renders(twin):
    """The ray through each image corner is on the edge of mujoco's own frustum for the camera (mjv_updateScene:
    no GL), and pixel -> ray -> pixel comes back."""
    r, ik, _ = twin
    v = ViewCheck(r, ik.joints)
    m, d = r.m, v.d
    cam = mujoco.MjvCamera()
    cam.type, cam.fixedcamid = mujoco.mjtCamera.mjCAMERA_FIXED, v.cid
    scn = mujoco.MjvScene(m, 2000)
    mujoco.mjv_updateScene(m, d, mujoco.MjvOption(), None, cam, int(mujoco.mjtCatBit.mjCAT_ALL), scn)
    c = scn.camera[0]
    corners = np.array([[0.0, 0.0], [v.W, v.H]])
    x = (v.dirs_of(corners) @ v.rot)  # camera frame
    x = x / -x[:, 2:3] * c.frustum_near
    assert np.allclose(x[0, :2], [c.frustum_center - c.frustum_width, c.frustum_top], atol=1e-6)
    assert np.allclose(x[1, :2], [c.frustum_center + c.frustum_width, c.frustum_bottom], atol=1e-6)
    uv = np.array([[10.5, 20.5], [320.0, 200.0], [600.5, 380.5]])
    assert np.allclose(v._project(v.pos + 2.0 * v.dirs_of(uv)), uv, atol=1e-6)


def test_the_ready_pose_is_chosen_without_a_renderer(twin, no_gl):
    """ready_pose from the start pose's own arm (the 12-05 drop's way back): a pose is chosen, and no
    renderer was asked for."""
    from types import SimpleNamespace

    r, ik, home = twin
    now = dict(home, **{"idx64_arm_r_joint4": home["idx64_arm_r_joint4"] + 0.6})  # (the elbow off a little)
    skills = SimpleNamespace(r=r, gp=SimpleNamespace(iks={"right": ik}))
    why = {}
    q = ready_pose(skills, "right", now, home, why)
    assert "home_hidden" in why and "no view check" not in why.get("no", ""), why
    if q is not None:
        assert why["chose"]["keep"] <= why["home_hidden"]["keep"] + READY_HIDDEN_SLACK
    assert no_gl == []


@pytest.mark.skipif(not gl.available(), reason="no rendering here")
def test_the_rays_count_what_the_render_counted(twin, monkeypatch):
    """Ray per pixel, the old two-render count (the arm there; the arm folded away) and the rays agree to a few
    pixels: the edges, where the render's multisampling and the rays split a pixel differently."""
    from roplay.sim.view import TRAVEL

    r, ik, home = twin
    m = r.m
    cid = m.camera("head_color").id
    w, h = (int(x) for x in m.cam_resolution[cid])
    rd = gl.renderer(m, h, w)
    try:
        rd.enable_segmentation_rendering()

        def body_img(q):
            d = mujoco.MjData(m)
            d.qpos[:] = r.d.qpos
            for j, val in q.items():
                d.qpos[int(m.joint(j).qposadr[0])] = val
            mujoco.mj_forward(m, d)
            rd.update_scene(d, camera="head_color")
            s = rd.render()
            g = np.where(s[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), s[..., 0], -1)
            return np.where(g >= 0, m.geom_bodyid[np.clip(g, 0, None)], -1)

        under = body_img({j: TRAVEL[j] for j in ik.joints})
        arm = np.isin(body_img(home), ready._arm_bodies(m))
    finally:
        rd.close()
    keep = ready._bodies(m, r.scene, False)
    rendered = int((np.isin(under, keep) & arm).sum())
    monkeypatch.setattr(ready, "KEEP_RAYS_MAX", 10 ** 9)
    rays = ViewCheck(r, ik.joints, keep_stride=1, table_stride=1).hidden(home)["keep"]
    assert rendered > 300 and abs(rays - rendered) <= max(10, 0.02 * rendered), (rays, rendered)
