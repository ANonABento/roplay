"""Head camera self-check with the arms as the ruler (roplay/perception/eyes/selfcal.py)."""

from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
from roplay.sim.g2_model import G2_SRC  # noqa: E402

pytestmark = pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")

from roplay.perception.eyes import selfcal as S  # noqa: E402
from roplay.perception.eyes.scene import _Robot, build_scene, load_head_frames  # noqa: E402

LOOK = Path(__file__).resolve().parents[1] / "data" / "robot" / "snap_1130"


def test_default_reading_is_the_profiles_plus_the_robots_calibration(monkeypatch):
    """No calibration given = the profile's reading (registered to colour: its flag) + the robot's own
    small corrections (configs/robots/<profile>_head_calib.json); twin frames never get those."""
    import dataclasses

    monkeypatch.delenv("ROPLAY_HEAD_CALIB", raising=False)
    f = load_head_frames(LOOK)
    a = build_scene(f)
    robot, src = S.HeadCalib.for_robot("agibot_g2_omnipicker")
    assert src == "file" and robot.depth_registered is None
    b = build_scene(f, calib=robot)
    assert np.array_equal(a.cloud, b.cloud) and a.reading["given_by"] == "file" and a.reading["registered"]
    assert a.reading["depth_r_deg"] == list(robot.depth_r_deg)
    plain = build_scene(f, calib=S.HeadCalib())  # the profile alone
    reg = build_scene(f, calib=S.HeadCalib(depth_registered=True))
    assert S.HeadCalib().identity and not S.HeadCalib(depth_registered=True).identity
    assert np.array_equal(plain.cloud, reg.cloud) and plain.reading["source"] == "profile"
    assert np.allclose(plain.depth_cam.T, plain.T_color)  # registered: read from the colour camera
    tw = build_scene(dataclasses.replace(f, twin=True))
    assert np.array_equal(tw.cloud, plain.cloud) and tw.reading["twin"]
    d = build_scene(f, calib=S.HeadCalib(depth_registered=False))  # the old reading, for A/B
    assert not d.reading["registered"] and not np.allclose(d.depth_cam.T, d.T_color)


def test_registered_reading_is_the_colour_camera():
    """Registered: a floor point projects to the same pixel in both cameras, and unprojecting it
    gives the point back; placement_error is zero when truth and reading agree."""
    R = _Robot.get()
    j = load_head_frames(LOOK).joints
    c = S.HeadCalib(depth_registered=True)
    dcam, T_c = S.head_cameras(R, j, c)
    assert np.allclose(dcam.T, T_c)
    X = np.array([[0.64, -0.13, 0.81], [0.9, 0.2, 0.78]])
    assert np.abs(S.placement_error(X, j, c, c)).max() < 1e-6
    assert np.abs(S.placement_error(X, j, c, None)).max() < 1e-6  # the profile's chain is the registered one
    e = S.placement_error(X, j, c, S.HeadCalib(depth_registered=False))  # the old chain reading a registered image: cm off
    assert 0.01 < np.linalg.norm(e, axis=1).min() < 0.06


def test_fit_recovers_a_known_camera_error():
    """Synthetic: depth points sampled on the visible arm model, seen by a camera that is really off
    by a known small pose; the ICP gets the pose back."""
    R = _Robot.get()
    j = load_head_frames(LOOK).joints
    dcam, _ = S.head_cameras(R, j, None)
    q, nq, bq = S.arm_model(R.m).surface(j)
    vis = S.visible(q, nq, dcam.T, dcam.intrinsics, (640, 400))
    q, nq, bq = q[vis], nq[vis], bq[vis]
    true = S.correction([4.0, -3.0, 5.0], [0.3, -0.2, 0.1])  # the camera really is at T @ true
    Tt = dcam.T @ true
    Ti = np.linalg.inv(Tt)
    pc = q[::3] @ Ti[:3, :3].T + Ti[:3, 3]  # what the real camera measures
    f = S.fit_depth(pc, dcam.T, (q, nq, bq), dof="6")
    assert np.allclose(f.t_mm, [4.0, -3.0, 5.0], atol=1.0)
    assert np.allclose(f.r_deg, [0.3, -0.2, 0.1], atol=0.1)
    assert f.rms_after_mm < 1.5


def test_verdict_with_one_arm_out_of_view():
    """12-11 reach check: only the left arm was in the head view -> shift_right is None; the verdict
    printed it with ['mean'] and crashed (TypeError). It now shows '-' for the missing arm."""
    import importlib.util

    p = Path(__file__).resolve().parents[1] / "scripts" / "eyes_selfcal.py"
    spec = importlib.util.spec_from_file_location("eyes_selfcal_script", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    one = dict(misfit_mm=13.0, shift_left=dict(mean=[1.0, 2.0, 3.0]), shift_right=None, raw_px=None)
    lines = m.verdict(dict(sensor=one, reg=dict(one, shift_left=None)))
    assert any("right arm   -  " in ln for ln in lines) and any("left arm   -  " in ln for ln in lines)


def test_arm_with_no_depth_points_gets_no_fit():
    """The ICP stops before any step when < 50 points land on the model; that's 'no fit', not a zero
    shift (12-11: the right arm's model was in view, no depth on it -> 'shift needed R (+0,+0,+0)')."""
    R = _Robot.get()
    j = load_head_frames(LOOK).joints
    dcam, _ = S.head_cameras(R, j, None)
    q, nq, bq = S.arm_model(R.m).surface(j)
    f = S.fit_depth(np.zeros((10, 3)) + [0, 0, 5.0], dcam.T, (q, nq, bq), dof="3")
    assert f.n == 0  # check_look keys its per-arm skip on this
