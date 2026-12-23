"""Digital twin of the G2 (Phase 2): the automatable part of Check A."""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from roplay.embodiment import load_profile  # noqa: E402
from roplay.sim.g2_model import (  # noqa: E402
    G2_SRC, OBJECT_CONAFF, OBJECT_CONTYPE, OBJECT_SOLREF, fingertip_gap, load_model,
)
from roplay.sim.view import add_stage, ready_ctrl, settle  # noqa: E402

pytestmark = pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")
P = load_profile("agibot_g2_omnipicker")
GRIP = P.end_effectors["right_tool"]


def _model(extra=None):
    spec = load_model()
    add_stage(spec)
    if extra:
        extra(spec)
    m = spec.compile()
    return m, mujoco.MjData(m)


def test_joints_and_limits_come_from_the_profile():
    m, _ = _model()
    for name, (lo, hi) in P.joints.items():
        j = m.joint(name)
        assert j.range == pytest.approx([lo, hi])
        a = m.actuator(name)
        assert a.ctrlrange == pytest.approx(P.safe_range(name))
    assert m.body_subtreemass[0] == pytest.approx(165, abs=10)


def test_ready_pose_matches_measured_rest_flanges_and_is_safe():
    from roplay.robot.safety import position_violations
    from roplay.sim.view import READY

    assert not position_violations(P, READY)
    m, d = _model()
    settle(m, d, ready_ctrl(m, P))
    base = d.body("base_link").xpos
    # probe 2026-11-26, right/left flange at rest in base_link
    assert d.body("arm_r_end_link").xpos - base == pytest.approx([0.637, -0.248, 0.899], abs=0.01)
    assert d.body("arm_l_end_link").xpos - base == pytest.approx([0.656, 0.235, 0.947], abs=0.01)


@pytest.mark.parametrize("width", [0.0, 0.03, 0.06, 0.09, 0.1178])
def test_official_gripper_opens_like_the_ruler_says(width):
    """Robot command in, fingertip gap out; the ruler (2026-11-26) gave 150 mm/rad.

    The official model reads ~6-8 mm wider from 60 mm up (measured 5 mm behind the tips, where the
    fingers fan out); where exactly the ruler sat is a calibration-visit item."""
    m, d = _model()
    c = ready_ctrl(m, P)
    c[m.actuator(GRIP.joint).id] = GRIP.command_for_width(width)  # sim ctrl == robot command
    settle(m, d, c, secs=1.0)
    assert fingertip_gap(m, d, "r") == pytest.approx(width, abs=0.009)


@pytest.mark.parametrize("cname", ["head_color", "head_depth"])  # depth: cx 3.25 px off-centre
def test_head_camera_matches_measured_intrinsics(cname):
    """A marker projected with the real K lands on the same pixel in the rendered image."""
    m, d = _model(lambda s: _add_marker(s))
    settle(m, d, ready_ctrl(m, P), secs=0.2)
    cam = d.cam(cname)
    R_mj = cam.xmat.reshape(3, 3)
    R_cv = R_mj @ np.diag([1, -1, -1])  # MuJoCo camera -> OpenCV optical axes
    p_cam = R_cv.T @ (d.body("marker").xpos - cam.xpos)
    fx, fy, cx, cy = P.cameras[cname].intrinsics
    u_exp, v_exp = fx * p_cam[0] / p_cam[2] + cx, fy * p_cam[1] / p_cam[2] + cy
    w, h = P.cameras[cname].size
    r = mujoco.Renderer(m, h, w)
    r.update_scene(d, camera=cname)
    img = r.render().astype(int)
    red = (img[..., 0] > 180) & (img[..., 1] < 60) & (img[..., 2] < 60)
    assert red.sum() > 10, "marker not visible"
    vs, us = np.nonzero(red)
    assert us.mean() == pytest.approx(u_exp, abs=1.0)
    assert vs.mean() == pytest.approx(v_exp, abs=1.0)


def _add_marker(spec):
    b = spec.worldbody.add_body()
    b.name = "marker"
    b.pos = [1.3, -0.25, 0.75]  # in front of and below the head, off-centre
    g = b.add_geom()
    g.type, g.size, g.rgba = mujoco.mjtGeom.mjGEOM_SPHERE, [0.02, 0, 0], [1, 0, 0, 1]
    g.contype = g.conaffinity = 0


def test_gripper_holds_a_soda_cup():
    """Cup (88 mm, 0.35 kg) at the TCP, gripper closed to 10 mm under its width: it must stay put."""
    width, mass = 0.088, 0.35

    def add_cup(spec):
        b = spec.worldbody.add_body()
        b.name = "cup"
        b.add_freejoint()
        g = b.add_geom()
        g.type, g.size = mujoco.mjtGeom.mjGEOM_CYLINDER, [width / 2, 0.0725, 0]
        g.mass, g.friction, g.condim = mass, [0.55, 0.01, 0.001], 4
        g.solref = list(OBJECT_SOLREF)
        g.contype, g.conaffinity = OBJECT_CONTYPE, OBJECT_CONAFF

    m, d = _model(add_cup)
    c = ready_ctrl(m, P)
    gi = m.actuator(GRIP.joint).id
    c[gi] = GRIP.command_for_width(width + 0.02)  # open a bit wider than the cup
    settle(m, d, c, secs=0.5)
    tcp = d.site("right_tool_tcp")
    qadr = m.jnt_qposadr[m.body("cup").jntadr[0]]
    d.qpos[qadr:qadr + 3] = tcp.xpos
    R = tcp.xmat.reshape(3, 3)
    # cylinder axis (local z) along the gripper's x axis: perpendicular to approach and finger motion
    Rc = np.column_stack([R[:, 1], R[:, 2], R[:, 0]])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, Rc.flatten())
    d.qpos[qadr + 3:qadr + 7] = q
    d.qvel[:] = 0
    d.ctrl[gi] = GRIP.command_for_width(width - 0.010)  # squeeze like ParallelGripper.grasp
    mujoco.mj_forward(m, d)
    z0 = d.body("cup").xpos[2]
    for _ in range(int(1.0 / m.opt.timestep)):  # fingers close (the cup falls until they touch)
        mujoco.mj_step(m, d)
    z1 = d.body("cup").xpos[2]
    assert z0 - z1 < 0.012, "cup dropped while closing"
    for _ in range(int(4.0 / m.opt.timestep)):  # then hold
        mujoco.mj_step(m, d)
    assert z1 - d.body("cup").xpos[2] < 0.001, "cup creeps out of the grip"
    rel = d.body("cup").xpos - d.site("right_tool_tcp").xpos
    assert np.linalg.norm(rel) < 0.015, "cup ended up far from the TCP"
    width_cmd = GRIP.width_for_command(d.qpos[m.jnt_qposadr[m.joint(GRIP.joint).id]])
    assert width_cmd > width - 0.004, "fingers closed past the cup"
