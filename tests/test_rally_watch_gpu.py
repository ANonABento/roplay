"""pp7 (12-16): the person watch's GPU path (roplay.rally.watch_gpu) keeps exactly the numpy path's points and clumps,
and falls back to numpy without CUDA, by env var, and after a GPU error. The torch tests run the GPU code on torch's
CPU device (ROPLAY_WATCH_GPU=torch-cpu) and skip without torch; on a CUDA machine set ROPLAY_WATCH_GPU_TEST=cuda to
run them on the GPU."""

import math
import os

import numpy as np
import pytest

from roplay.rally import head_depth as hd
from roplay.rally import watch_gpu
from roplay.rally.geometry import TableFrame
from roplay.rally.head_depth import PersonWatch, _robot

from pathlib import Path

PP = Path(os.environ.get("ROPLAY_PP1215", "/Users/bentomac/roplay/data/robot/pp_1215"))
EMPTY = PP / "20261216_151856_watchrec_empty"
WALK = PP / "20261216_152723_watchrec_walk"
APPROACH = PP / "20261216_153749_watchrec_approach"
needs_data = pytest.mark.skipif(not (EMPTY / "meta.json").exists(), reason="12-15 robot recordings not on this machine")


def _table():
    return TableFrame(np.eye(3), np.array([-1.9, 0.0, -0.76 + 0.0]))


@pytest.fixture
def eng(monkeypatch):
    pytest.importorskip("torch")
    m = os.environ.get("ROPLAY_WATCH_GPU_TEST", "torch-cpu")
    monkeypatch.setenv(watch_gpu.ENV, m)
    watch_gpu._ENGINE.pop(m, None)
    e = watch_gpu.engine()
    assert e is not None
    return e


def _joints():
    import json

    if (EMPTY / "meta.json").exists():
        return json.load(open(EMPTY / "meta.json"))["joints"]
    return {}


def test_numpy_by_env_and_without_torch_or_cuda(monkeypatch):
    monkeypatch.setenv(watch_gpu.ENV, "0")
    assert watch_gpu.engine() is None
    w = PersonWatch(np.zeros(3), _table())
    assert w.backend == "numpy"
    assert PersonWatch(np.zeros(3), _table(), gpu=False)._engine() is None
    monkeypatch.setenv(watch_gpu.ENV, "auto")
    watch_gpu._ENGINE.pop("auto", None)
    try:
        import torch

        if not torch.cuda.is_available():
            assert watch_gpu.engine() is None
    except ImportError:
        assert watch_gpu.engine() is None


def test_a_gpu_error_falls_back_to_numpy_for_the_process(monkeypatch):
    class Broken:
        dev = type("D", (), {"type": "cuda"})()

        def find_source(self, *a, **k):
            raise RuntimeError("CUDA error: an illegal memory access")

        residual = find_source

    monkeypatch.setenv(watch_gpu.ENV, "1")
    monkeypatch.setitem(watch_gpu._ENGINE, "1", Broken())
    sh = np.array([-1.4, 0.0, 0.5])
    w = PersonWatch(sh, _table(), robot_mask=False, sources=("lidar_front",))
    rng = np.random.default_rng(0)
    blob = w.table.to_base(sh + [0.6, 0.0, 0.0]) + rng.normal(0, 0.06, (200, 3))  # a person-sized blob 0.6 m away
    pts = w.find_source("lidar_front", blob, {})
    ref = w.find_source_np("lidar_front", blob, {})
    assert pts and [p.pos_table_m.tolist() for p in pts] == [p.pos_table_m.tolist() for p in ref]
    assert watch_gpu._ENGINE["1"] is None and w.backend == "numpy"


def _self_filter_gpu(eng, fl, j, window, bound):
    torch = eng.torch
    n = len(fl)
    ws = eng._ws("lidar", n)
    bz = torch.tensor([0.0, 0.0, _robot().base_z], dtype=torch.float64, device=eng.dev)
    ws.pb.zero_()
    ws.pb[:n] = torch.from_numpy(fl).to(eng.dev) - bz
    ws.keep.zero_()
    ws.keep[:n] = True
    ws.over.zero_()
    P = eng._poses(j, window, hd.finger_play())
    for i in range(0, len(P), watch_gpu.POSE_CHUNK):
        ch = P[i:i + watch_gpu.POSE_CHUNK]
        buf = np.zeros((len(ch), watch_gpu.POSE_LEN))
        buf[:, :16], buf[:, 16] = ch, 1.0
        eng._stage_b(ws, torch.from_numpy(buf).to(eng.dev), bound, bz, _robot().self_filter.res)
    return (~ws.keep[:n]).cpu().numpy(), bool(ws.over.item())


def test_the_self_filter_masks_exactly_what_the_numpy_one_does(eng):
    sf = _robot().self_filter
    j = _joints()
    rng = np.random.default_rng(1)
    # points around the robot's bodies (posed at j): the surface region, where membership is decided
    import mujoco

    names = {sf.m.joint(i).name for i in range(sf.m.njnt)}
    sf.d.qpos[:] = sf.m.qpos0
    sf._set({sf.m.joint(n).id: v for n, v in j.items() if n in names})
    mujoco.mj_kinematics(sf.m, sf.d)
    cen = np.array([sf.d.xpos[b.bid] for b in sf.bodies])
    fl = cen[rng.integers(0, len(cen), 40000)] + rng.normal(0, 0.12, (40000, 3))
    window = [dict(j, **{k: v + 0.02 * i for k, v in list(j.items())[:4]}) for i in range(1, 4)] if j else []
    want = sf.mask(fl, j, hd.finger_play())
    for q in sf.thin(window, j):
        want[~want] = sf.mask(fl[~want], q, hd.finger_play())
    assert want.sum() > 1000 and (~want).sum() > 1000
    got, _ = _self_filter_gpu(eng, fl, j, window, None)  # exact pair list (eager)
    assert np.array_equal(got, want)
    n = len(fl)
    got, over = _self_filter_gpu(eng, fl, j, window, -(-n // 2048) * 2048 * watch_gpu.PAIRS_PER_POINT)  # the bound
    assert not over and np.array_equal(got, want)
    got, over = _self_filter_gpu(eng, fl, j, window, 1000)  # a bound too small: flagged (the frame is redone)
    assert over and not (got & ~want).any()  # and what it did mask is robot: it can only leave robot unmasked


def test_clumps_from_cells_equal_the_numpy_clumps(eng):
    torch = eng.torch
    sh = np.array([-1.4, 0.0, 0.5])
    w = PersonWatch(sh, _table())
    consts = eng._consts(w)
    rng = np.random.default_rng(2)
    for trial in range(15):
        parts = [sh + rng.uniform(-2, 2, 3) + rng.normal(0, rng.uniform(0.01, 0.3), (int(rng.integers(5, 800)), 3))
                 for _ in range(int(rng.integers(1, 6)))]
        p = np.concatenate(parts)
        n = len(p)
        ws = eng._ws("lidar", n)
        ws.p.zero_()
        ws.p[:n] = torch.from_numpy(p).to(eng.dev)
        ws.keep.zero_()
        ws.keep[:n] = True
        ws.over.zero_()
        eng._stage_c(ws, consts)
        kept, V, _ = ws.meta.cpu().numpy()
        assert kept == n
        for mp, me in ((hd.CLUMP_MIN, hd.CLUMP_MIN_M), (8, hd.LIDAR_CLUMP_MIN_M)):
            want = w.clumps(p, 1.0, mp, me)
            got = watch_gpu.clumps_from_rows(ws.rows[:V].cpu().numpy(), 1.0, mp, me)
            assert len(got) == len(want)
            assert all(np.array_equal(a.pos_table_m, b.pos_table_m) for a, b in zip(got, want))


@needs_data
def test_real_frames_give_the_same_points_and_clumps(eng):
    """Every 8th frame of each 12-15 recording (all three sources), the empty run's mask learned by the numpy path:
    the GPU path keeps the same residual points (from the same base_link points) and returns the same clumps."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import watch_replay as WR

    from roplay.rally.scene_mask import learn_from_frames
    from roplay.rally.watch_replay import load_recording

    meta, learn = load_recording(str(EMPTY), t_max=5.0)
    w, paddle = WR.build_watch(meta)
    w.gpu = False
    mask, why = learn_from_frames(w, learn, paddle)
    assert mask is not None, why
    w.scene_mask = mask
    w.gpu = True
    n_clumps = 0
    for run in (EMPTY, WALK, APPROACH):
        _, frames = load_recording(str(run), stride=8, t_min=5.0, t_max=25.0)
        for fr in frames:
            p, R = paddle(fr.joints)
            pb = w.frame_points(fr.source, fr.data, fr.joints)
            a = w.residual_np(fr.source, pb, fr.joints, p, R)[1]
            b = eng.residual(w, fr.source, pb, fr.joints, p, R)[1]
            assert np.array_equal(a, b), (run.name, fr.source)
            want = w.find_source_np(fr.source, fr.data, fr.joints, p, R)
            got = eng.find_source(w, fr.source, fr.data, fr.joints, p, R)
            # the same clumps; positions to float64 rounding (the GPU sums the 3x3 transforms in its own order)
            assert len(got) == len(want) and all(np.allclose(x.pos_table_m, y.pos_table_m, rtol=0, atol=1e-9)
                                                 for x, y in zip(got, want)), (run.name, fr.source)
            n_clumps += len(want)
    assert n_clumps > 50  # the walk and approach runs have people in them


def test_head_depth_points_match(eng):
    j = _joints()
    rng = np.random.default_rng(4)
    depth = rng.integers(0, 3500, (400, 640)).astype(np.uint16)
    depth[rng.random(depth.shape) < 0.1] = 0
    want = hd.head_depth_points(depth, j, stride=hd.WATCH_STRIDE)
    w = PersonWatch(np.array([-1.4, 0.0, 0.5]), _table())
    s = hd.WATCH_STRIDE
    sub = depth[::s, ::s].astype(float) * 0.001
    ok = ((sub > 0) & (sub < hd.MAX_RANGE)).ravel()
    ws = eng._ws("head_depth", ok.size)
    rays = eng._fill(ws, depth, j, None, None)
    eng._stage_a(ws, eng._consts(w), None, 0.0, rays)
    got = ws.pb.cpu().numpy()[ok]
    assert got.shape == want.shape and np.allclose(got, want, rtol=0, atol=1e-12)
