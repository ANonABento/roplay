"""12-17 (pp8): motion-blurred balls in the head stereo -- the streak from a blob's second moments, and the pair match
along the streaks for a tracked ball whose left / right exposures cover different stretches of its blur."""

import numpy as np

from roplay.rally import stereo as S
from roplay.rally.stereo_sim import sim_rig


def test_streak_length_and_direction_from_the_blob():
    m = np.zeros((80, 120), bool)
    yy, xx = np.mgrid[:80, :120]
    for t in np.linspace(0, 1, 40):  # a disc of radius 3 smeared 20 px along (0.8, 0.6)
        m |= (xx - (40 + 16 * t)) ** 2 + (yy - (30 + 12 * t)) ** 2 <= 9
    b = S.blobs_in_mask(m, 2)[0]
    assert abs(abs(b.ax[0] * 0.8 + b.ax[1] * 0.6) - 1) < 0.02
    assert 15 < 2 * b.half_len / 2 < 25  # ~20 decoded px (half_len is in full-res px, scale 2)
    disc = np.zeros((80, 120), bool)
    disc[(xx - 50) ** 2 + (yy - 40) ** 2 <= 16] = True
    assert S.blobs_in_mask(disc, 2)[0].half_len == 0.0


def _setup():
    rig = sim_rig()
    tr = S.StereoTracker(rig, np.eye(4), gpu=False)
    tr.T_cam_table = np.eye(4)  # table frame = left camera frame: the test speaks in camera coordinates
    return rig, tr


def _blob(cam, T_cam, p0, p1, r=10.0):
    """A blob smeared from p0 to p1 (camera of `cam` at T_cam in the left frame): centre, streak half length, axis."""
    uv = []
    for p in (p0, p1):
        q = np.linalg.inv(T_cam) @ np.append(p, 1.0)
        uv.append(cam.project(q[:3])[0])
    c, d = 0.5 * (uv[0] + uv[1]), uv[1] - uv[0]
    L = float(np.linalg.norm(d))
    return S.Blob(float(c[0]), float(c[1]), r, 1 + L / (2 * r), tuple(d / L), 0.5 * L)


def test_a_fast_tracked_ball_pairs_along_its_streaks_and_a_still_streak_does_not():
    rig, tr = _setup()
    p, v = np.array([0.1, 0.05, 1.5]), np.array([0.0, 3.0, -6.0])  # 1.5 m ahead, fast, toward the camera
    tr.last = (0.0, p - v / 30.0, v)
    tr._frame_dt = 1 / 30.0
    exp = 0.010  # each exposure 10 ms; the right one 6 ms later than the left
    bl = _blob(rig.left, np.eye(4), p - v * exp / 2, p + v * exp / 2)
    br = _blob(rig.right, rig.T_lr, p + v * (0.006 - exp / 2), p + v * (0.006 + exp / 2))
    pred = p.copy()
    rb = lambda b: S.Blob(b.u, b.v, b.r_px, b.elong)
    assert tr._pair([rb(bl)], [rb(br)], pred) is None  # the centres' rays miss each other
    best = tr._pair([bl], [br], pred)
    assert best is not None and np.linalg.norm(best[1] - p) < 0.06
    # a streak across the predicted motion is not this ball's blur
    across = S.Blob(br.u, br.v, br.r_px, br.elong, (-br.ax[1], br.ax[0]), br.half_len)
    assert tr._pair([rb(bl)], [across], pred) is None
    # no track: no streak match (the streak rule needs the track's motion)
    tr.last = None
    assert tr._image_velocity(None) is None


def test_the_rational_lens_keeps_all_eight_terms_and_inverts():
    """12-17 (pp8): the GDK's head stereo lens is OpenCV's 8-term rational model; cut to 5 terms it doesn't invert."""
    import json
    from pathlib import Path

    ex = json.loads((Path(__file__).resolve().parents[1] / "data/robot/g2_2026-11-28/sensor_extrinsics.json").read_text())
    d8 = [4.14, 1.67, 1e-4, 3e-5, 0.057, 4.5, 2.6, 0.25]  # k1 k2 p1 p2 k3 k4 k5 k6 (shape of the GDK's numbers)
    K = {"intrinsic": [1014.0, 1014.0, 959.5, 767.5], "distortion": d8, "size": [1920, 1536]}
    rig = S.StereoRig.from_robot({"left": K, "right": K}, ex)
    assert len(rig.left.dist) == 8 and rig.left.dist[7] == 0.25
    for uv in ((960.0, 768.0), (1500.0, 1200.0), (200.0, 200.0)):
        d = rig.left.ray(uv)
        assert np.allclose(rig.left.project(d[None] / d[2])[0], uv, atol=0.05)
        assert np.allclose(S._rays(rig.left, np.array([uv]))[0], d, atol=1e-6)
    K5 = dict(K, distortion=[0.0, 0.0, 0.0, 0.0, 0.0])  # a 5-term lens still reads (k4-k6 = 0)
    assert len(S.StereoRig.from_robot({"left": K5, "right": K5}, ex).left.dist) == 8
