"""pp7: the ball tracker's pixel work on the GPU (roplay.rally.stereo_gpu). The labelling from set pixels and the
GPU path's track logic are checked against the CPU path exactly (on the CPU path's own pixels: stereo_gpu.CpuPoints);
the CUDA half only where CUDA is (the desktop / the Thor), against the same integer rules."""

import json
from pathlib import Path

import numpy as np
import pytest

from roplay.rally import stereo, stereo_gpu
from roplay.rally.stereo import StaticMap, StereoTracker, blobs_in_mask, blobs_in_points

REC = Path(__file__).resolve().parents[1] / "data/robot/pp_1215/20261216_154420_sensors"


def test_blobs_from_set_pixels_are_the_mask_blobs_bit_for_bit():
    rng = np.random.default_rng(0)
    for t in range(200):
        m = rng.random((50, 70)) < rng.uniform(0.02, 0.6)
        roi = None if t % 2 else (int(rng.integers(0, 30)), int(rng.integers(0, 20)), int(rng.integers(35, 71)),
                                  int(rng.integers(25, 51)))
        crop = m if roi is None else m[roi[1]:roi[3], roi[0]:roi[2]]
        u0, v0 = (0, 0) if roi is None else roi[:2]
        for min_area, max_blobs in ((3, 6), (2, 24), (1, 100)):
            assert blobs_in_points(np.flatnonzero(m), 70, 2, roi, min_area, max_blobs) == \
                blobs_in_mask(crop, 2, u0, v0, min_area, max_blobs)
    assert blobs_in_points(np.zeros(0, np.int64), 70, 2) == []
    # a row-end pixel and the next row's first are not neighbours
    m = np.zeros((4, 5), bool)
    m[1, 4] = m[2, 0] = True
    assert len(blobs_in_points(np.flatnonzero(m), 5, 1, min_area=1)) == 2


def test_the_still_scenery_map_from_set_pixels_is_the_mask_one():
    rng = np.random.default_rng(1)
    a, b = StaticMap(), StaticMap()
    for _ in range(10):
        m = rng.random((101, 123)) < 0.01  # sizes not a multiple of the block: the edge rows / columns are cut
        a.update(m)
        b.update_points(np.flatnonzero(m), m.shape)
    assert np.array_equal(a.m, b.m)


def _jpeg_pair(rig, T, p_table, extra=None):
    import cv2

    out = []
    for cam in (rig.left, rig.right):
        w, h = cam.size
        img = np.full((h, w, 3), 40, np.uint8)
        img[200:230, 100:400] = (30, 110, 200)  # a still orange edge (BGR) off the table: the scenery map's
        if p_table is not None:
            Tc = T @ cam.T_head
            pc = Tc[:3, :3].T @ (np.asarray(p_table) - Tc[:3, 3])
            u, v = cam.project(pc)[0]
            cv2.circle(img, (int(round(u)), int(round(v))), 12, (22, 112, 200), -1)
        out.append(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
    return out


@pytest.fixture
def rig_T():
    from roplay.rally.stereo import pose
    from roplay.rally.stereo_sim import sim_rig

    c, s = np.cos(0.3), np.sin(0.3)
    return sim_rig(), pose(np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]), [-2.0, 0.0, 0.6])


def _seen(tr):
    return [(s, None if o is None else np.asarray(o.pos_table_m).tolist()) for s, o in tr.seen]


def test_the_gpu_paths_logic_gives_the_cpu_paths_sightings(rig_T):
    rig, T = rig_T
    frames = [_jpeg_pair(rig, T, None) for _ in range(8)]  # the edge alone: learned as scenery
    for k in range(14):  # a ball flying toward the robot, a gap (hidden), then on
        t = k / 30
        p = None if k in (6, 7) else (1.2 - 4.0 * t, 0.1, 0.3 + 1.5 * t - 4.9 * t * t)
        frames.append(_jpeg_pair(rig, T, p))
    cpu = StereoTracker(rig, T, gpu=False)
    pts = StereoTracker(rig, T, gpu=stereo_gpu.CpuPoints(2))
    assert cpu.gpu is None and pts.gpu is not None
    for k, (lb, rb) in enumerate(frames):
        cpu.submit(k / 30, lb, rb)
        pts.submit(k / 30, lb, rb)
    assert _seen(cpu) == _seen(pts)
    assert cpu.found >= 8 and pts.gpu.frames == len(frames)


@pytest.mark.skipif(not (REC / "stereo" / "index.jsonl").exists(), reason="the 12-16 recording isn't here")
def test_on_the_real_recording_the_gpu_paths_logic_gives_the_cpu_paths_sightings():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import ball_replay_eval as bre
    from roplay.rally.stereo_robot import recorded_pairs

    a, _ = bre.make_tracker(REC, None, False, gpu=False)
    b, _ = bre.make_tracker(REC, None, False, gpu="points")
    for k, (s, lb, rb) in enumerate(recorded_pairs(str(REC / "stereo"))):
        if k < 1200:  # a serve sequence (tracks, windows, the scenery map)
            continue
        if k >= 1350:
            break
        a.submit(s, lb, rb)
        b.submit(s, lb, rb)
    assert a.found > 20 and _seen(a) == _seen(b)


def test_the_cpu_path_is_chosen_by_env_without_cuda_for_arrays_and_for_other_modes(monkeypatch, rig_T):
    rig, T = rig_T
    monkeypatch.setenv(stereo_gpu.ENV, "0")
    assert stereo_gpu.make(2) is None
    assert StereoTracker(rig, T).gpu is None
    monkeypatch.delenv(stereo_gpu.ENV)
    if not stereo_gpu.available():
        assert StereoTracker(rig, T).gpu is None
        with pytest.raises(RuntimeError):
            StereoTracker(rig, T, gpu=True)
    ref = stereo_gpu.CpuPoints(2)
    for kw in (dict(colour="1215"), dict(lazy_right=False), dict(refine=True), stereo.LEGACY_1215):
        assert StereoTracker(rig, T, gpu=ref, **kw).gpu is None
    tr = StereoTracker(rig, T, gpu=ref)
    img = np.full((768, 960, 3), 40, np.uint8)
    tr.submit(0.0, img, img)  # RGB arrays (the twin): the CPU path
    assert ref.frames == 0 and tr.frames == 1


def test_a_failing_gpu_pair_goes_through_the_cpu_path_and_repeated_failures_turn_it_off(rig_T):
    rig, T = rig_T

    class Broken(stereo_gpu.CpuPoints):
        def frame(self, *a, **k):
            raise RuntimeError("nvjpeg: bad stream")

    lb, rb = _jpeg_pair(rig, T, (0.5, 0.1, 0.4))
    tr = StereoTracker(rig, T, gpu=Broken(2))
    ref = StereoTracker(rig, T, gpu=False)
    for k in range(stereo_gpu.GPU_MAX_ERRORS + 2):
        assert (tr.submit(k / 30, lb, rb) is None) == (ref.submit(k / 30, lb, rb) is None)
    assert tr.gpu is None and _seen(tr) == _seen(ref)


cuda = pytest.mark.skipif(not stereo_gpu.available(), reason="no CUDA torch")


@cuda
def test_the_fused_colour_kernel_is_the_integer_rule():
    import torch

    g = stereo_gpu.GpuColour(2)
    x = torch.randint(0, 256, (3, 1 << 16), dtype=torch.int16, device="cuda")
    code = g._code(x[0], x[1], x[2]).cpu().numpy()
    rgb = x.cpu().numpy().T.astype(np.uint8)[None]
    strict = stereo._hue_mask_np(rgb, stereo.BALL_VAL_MIN, stereo.BALL_SAT_MIN, stereo.BALL_HUE)[0]
    near = stereo._hue_mask_np(rgb, stereo.TRACK_VAL_MIN, stereo.TRACK_SAT_MIN, stereo.TRACK_HUE)[0]
    assert np.array_equal(code & 1 > 0, strict) and np.array_equal(code & 2 > 0, near)


@cuda
def test_the_gpu_pass_returns_the_rule_on_its_own_decoded_pixels(rig_T):
    import torch
    from torchvision.io import decode_jpeg

    rig, T = rig_T
    lb, rb = _jpeg_pair(rig, T, (0.5, 0.1, 0.4))
    g = stereo_gpu.GpuColour(2)
    roi = (300, 200, 700, 500)
    p = g.frame(lb, rb, lambda shape: roi)
    for jb, got, near in ((lb, p.left, None), (rb, p.right, p.near)):
        im = decode_jpeg(torch.frombuffer(bytearray(jb), dtype=torch.uint8), device="cuda").to(torch.int32)
        h, w = p.shape
        x = ((im[:, :2 * h, :2 * w].reshape(3, h, 2, w, 2).sum((2, 4)) + 2) // 4).permute(1, 2, 0).cpu().numpy()
        assert np.array_equal(got, np.flatnonzero(stereo.orange_mask(x.astype(np.uint8))))
        if near is not None:
            m = np.zeros((h, w), bool)
            m[roi[1]:roi[3], roi[0]:roi[2]] = stereo.orange_mask_near(x[roi[1]:roi[3], roi[0]:roi[2]].astype(np.uint8))
            assert np.array_equal(near, np.flatnonzero(m))
    assert len(p.left) > 100 and g.overflows == 0
