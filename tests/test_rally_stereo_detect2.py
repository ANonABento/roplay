"""The opt-in pp-detect2 tracker options (roplay.rally.stereo.detect2_options, 12-18): off unless asked for, parsed
from ROPLAY_BALL_DETECT2, and the pieces that need no recording (sight line, StaticMap pre-load, depth fusion)."""

import numpy as np
import pytest

from roplay.rally import stereo as S
from roplay.rally.stereo_sim import sim_rig


def _head():
    T = np.eye(4)
    T[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)  # camera z along table +x, image down = -z
    T[:3, 3] = [-2.2, 0.0, 0.6]
    return T


def test_off_by_default_and_parsed_from_the_env(monkeypatch):
    monkeypatch.delenv("ROPLAY_BALL_DETECT2", raising=False)
    assert S.detect2_options() == {}
    tr = S.StereoTracker(sim_rig(), _head(), gpu=False)
    assert tr.d2 == {} and tr.max_range == 4.5 and tr._search_cap == 4 * S.MAX_SEARCH_BLOBS
    monkeypatch.setenv("ROPLAY_BALL_DETECT2", "1")
    assert S.detect2_options() == S.DETECT2_ON == {"verifier": "default", "loose_search": True, "verify_window": True,
                                                   "gpu": True}
    tr = S.StereoTracker(sim_rig(), _head(), gpu=False)
    assert tr.verifier is not None and tr.gpu is None and tr._search_cap == 96
    monkeypatch.setenv("ROPLAY_BALL_DETECT2", "1,gpu=0")  # (pp-detect2's CPU-only detect2)
    assert S.detect2_options()["gpu"] is False
    assert S.StereoTracker(sim_rig(), _head(), gpu=None).gpu is None
    monkeypatch.setenv("ROPLAY_BALL_DETECT2", "size_lo=0.3,sight_line,loose_far")
    assert S.detect2_options() == {"size_lo": 0.3, "sight_line": True, "loose_far": 2.3}
    monkeypatch.setenv("ROPLAY_BALL_DETECT2", "nonsense")
    with pytest.raises(ValueError):
        S.detect2_options()
    tr = S.StereoTracker(sim_rig(), _head(), gpu=False, detect2={"max_range": 6.0})
    assert tr.max_range == 6.0


def _flight_jpegs(n=8):
    """JPEG pairs of a ball-coloured disc moving across a textured scene (left / right offset), and an orange edge."""
    import cv2

    rng = np.random.default_rng(3)
    base = rng.integers(30, 90, (1536, 1920, 3)).astype(np.uint8)
    base[300:320, 200:400] = (60, 120, 200)  # BGR: an orange edge
    out = []
    for k in range(n):
        pair = []
        for dx in (0, -40):
            im = base.copy()
            cv2.circle(im, (700 + 30 * k + dx, 600 + 10 * k), 9, (40, 120, 200), -1)  # BGR: the ball, moving
            pair.append(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
        out.append(pair)
    return out


def test_the_gpu_pass_detect2_half_finds_what_the_cpu_path_finds():
    """(pp-detect3) StereoTracker._locate_points with the detect2 half, fed the CPU path's own pixels
    (stereo_gpu.CpuPoints(d2=True)): the same sightings as the CPU detect2 path, frame by frame."""
    from roplay.rally.ball_verify import BallVerifier
    from roplay.rally.stereo_gpu import CpuPoints

    rig = sim_rig()
    T = _head() @ np.linalg.inv(rig.left.T_head)
    v = BallVerifier()
    d2 = dict(S.DETECT2_ON, verifier=v)
    a = S.StereoTracker(rig, T, gpu=False, detect2=d2, sync_s=0.0)
    b = S.StereoTracker(rig, T, gpu=CpuPoints(2, d2=True, verifier=v), detect2=d2, sync_s=0.0)
    assert b.gpu is not None and a.gpu is None
    found = 0
    for k, (l, r) in enumerate(_flight_jpegs()):
        oa, ob = a.submit(k / 30.0, l, r), b.submit(k / 30.0, l, r)
        assert (oa is None) == (ob is None)
        if oa is not None:
            found += 1
            assert np.allclose(oa.pos_table_m, ob.pos_table_m)
    assert found >= 4


def test_the_torch_verifier_is_the_numpy_one():
    torch = pytest.importorskip("torch")
    from roplay.rally.ball_verify import BallVerifier, patches
    from roplay.rally.stereo_gpu import TorchVerifier

    v = BallVerifier()
    rng = np.random.default_rng(0)
    L = rng.integers(0, 256, (768, 960, 3)).astype(np.uint8)
    Lp = rng.integers(0, 256, (768, 960, 3)).astype(np.uint8)
    uv = np.array([[5.0, 7.0], [900.0, 700.0], [1915.0, 1530.0], [1001.3, 333.7]])
    want = 1 / (1 + np.exp(-v.forward(patches(L, Lp, uv, 2, v.size))))
    tv = TorchVerifier(v, "cpu")
    t = lambda a: torch.as_tensor(a.transpose(2, 0, 1).astype(np.int16))  # noqa: E731
    got = tv.scores(t(L), t(Lp), uv, 2)
    assert np.allclose(got, want, atol=1e-4)


def test_the_one_pass_masks_are_the_two_rules():
    rgb = np.random.default_rng(1).integers(0, 256, (97, 131, 3)).astype(np.uint8)
    a, b = S.masks_strict_loose(rgb)
    assert (a == S._hue_mask_np(rgb, S.BALL_VAL_MIN, S.BALL_SAT_MIN, S.BALL_HUE)).all()
    assert (b == S._hue_mask_np(rgb, S.TRACK_VAL_MIN, S.TRACK_SAT_MIN, S.TRACK_HUE)).all()
    assert a.sum() > 0 and b.sum() > a.sum()


def test_a_ball_just_past_the_near_edge_and_below_the_top_is_in_view():
    tr = S.StereoTracker(sim_rig(), np.eye(4) @ _head() @ np.linalg.inv(sim_rig().left.T_head), gpu=False,
                         detect2={"sight_line": True})
    p = np.array([-1.25, 0.1, -0.4])  # under the top's footprint, but the camera sees it past the near edge
    assert not S.StereoTracker.in_play_volume(p) and tr._in_view_volume(p)
    q = np.array([0.2, 0.1, -0.3])  # under the middle of the table: hidden
    assert not tr._in_view_volume(q)
    assert tr._in_view_volume(np.array([0.5, 0.1, 0.3])) and not tr._in_view_volume(np.array([0.5, 0.1, -1.5]))


def test_prewarm_marks_steady_colour_as_scenery_only():
    tr = S.StereoTracker(sim_rig(), _head(), gpu=False)
    frames = []
    for k in range(10):  # full-resolution RGB frames (the tracker decodes them at 1/2)
        im = np.zeros((1536, 1920, 3), np.uint8)
        im[200:220, 400:520] = (200, 120, 40)  # a steady orange edge
        im[800 + 40 * k:812 + 40 * k, 1000:1012] = (200, 120, 40)  # something moving
        frames.append(im)
    n = tr.prewarm_static(frames)
    assert n > 0
    assert tr.static.still(S.Blob(460.0, 210.0, 4.0, 1.0), 2)
    assert not tr.static.still(S.Blob(1006.0, 1000.0, 4.0, 1.0), 2)


def test_depth_fusion_smooths_the_depth_of_mid_and_far_fixes():
    """Ballistic flights toward the head, stereo noise along the ray (FUSE_DISP_PX) and across it (1 px): the fused
    fixes at 1.5-3.5 m beat the raw ones (p50 and p90)."""
    rig = sim_rig()
    T = _head() @ np.linalg.inv(rig.left.T_head)
    raw, fused = [], []
    for seed in range(30):
        rng = np.random.default_rng(seed)
        tr = S.StereoTracker(rig, T, gpu=False, detect2={"fuse_depth": True})
        Rt, o = tr.T_cam_table[:3, :3], tr.T_cam_table[:3, 3]
        p0, v0 = np.array([1.6, rng.uniform(-0.4, 0.4), 0.4]), np.array([-5.0, rng.uniform(-0.5, 0.5), 1.5])
        for k in range(24):
            t = k / 30.0
            p = p0 + v0 * t + 0.5 * S.G_TABLE * t * t
            ray = (p - o) / np.linalg.norm(p - o)
            z = float((Rt.T @ (p - o))[2])
            lat = rng.normal(size=3)
            lat -= (lat @ ray) * ray
            meas = p + ray * rng.normal() * z * z / (rig.left.fx * rig.baseline) * S.FUSE_DISP_PX + lat * z / rig.left.fx
            out, C = tr._fuse_step(t, meas, Rt.T @ (meas - o), Rt, reset=k == 0)
            assert C.shape == (3, 3)
            if 1.5 <= z < 3.5:
                raw.append(np.linalg.norm(meas - p))
                fused.append(np.linalg.norm(out - p))
    assert np.median(fused) < 0.85 * np.median(raw) and np.percentile(fused, 90) < 0.9 * np.percentile(raw, 90)
