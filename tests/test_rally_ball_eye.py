"""The robot-side ball eye (12-05 overnight stage 1): synthetic footage geometry, the net's target
encoding, the StereoTracker detector hook, and (when torch + the trained weights are there) the net
finding a ball on a held-out real background."""

import numpy as np
import pytest

from roplay.rally import ball_synth as bs
from roplay.rally.stereo import Blob, PinholeCam, StereoTracker, pose
from roplay.rally.stereo_sim import sim_rig


def test_ball_drawn_where_the_camera_projects_it():
    K = bs.K_HALF
    cam = PinholeCam(*K, size=(bs.W, bs.H), T_head=np.eye(4))
    img = np.zeros((bs.H, bs.W, 3), np.float32)
    p = np.array([0.31, -0.12, 2.4])
    vis, uv, r = bs.draw_ball(img, None, K, p[None], bs.ORANGE, np.array([0, -0.5, 0.8]), 1.0, 0.0, 0.0)  # flat shading
    assert vis == pytest.approx(1.0, abs=0.03)
    assert np.allclose(uv, cam.project(p)[0], atol=1e-6)
    assert r == pytest.approx(K[0] * bs.BALL_R / p[2])
    m = img.sum(2)
    vv, uu = np.nonzero(m > 0)
    w = m[vv, uu]
    assert np.hypot((uu * w).sum() / w.sum() - uv[0], (vv * w).sum() / w.sum() - uv[1]) < 0.05  # coverage centroid


def test_ball_hidden_behind_nearer_surface_and_blur_keeps_centre():
    K = bs.K_HALF
    img = np.zeros((bs.H, bs.W, 3), np.float32)
    dep = np.full((bs.H, bs.W), 1.0, np.float32)  # a wall at 1 m
    vis, _, _ = bs.draw_ball(img, dep, K, np.array([[0.0, 0.0, 2.0]]), bs.ORANGE, np.array([0, 0, 1.0]), 0.4, 0.6, 0)
    assert vis == 0.0 and img.max() == 0.0
    # a streak: sub-frames along x, the label is their mean (the mid-exposure centre)
    P = np.array([[x, 0.0, 2.0] for x in np.linspace(-0.04, 0.04, 9)])
    vis, uv, _ = bs.draw_ball(img, None, K, P, bs.WHITE, np.array([0, 0, 1.0]), 0.4, 0.6, 0)
    assert vis == pytest.approx(1.0, abs=0.05) and uv[0] == pytest.approx(K[2], abs=1e-6)


def test_make_pair_labels_and_targets_round_trip():
    pytest.importorskip("cv2")
    from roplay.rally.ball_net import STRIDE, encode_targets

    rng = np.random.default_rng(3)
    bg = bs.Background(np.full((384, 384, 3), 90, np.uint8), None, (550.0, 550.0, 191.5, 191.5), "flat")
    prev, cur, labels = bs.make_pair(bg, rng, n_balls=1, distractors=0, crop=(384, 384), exposure_ms=1.0)
    assert prev.shape == cur.shape == (384, 384, 3) and len(labels) == 1
    lb = labels[0]
    hm, wt, reg, rm = encode_targets(labels, 384, 384)
    if lb.vis >= 0.35 and 0 <= lb.u < 384 and 0 <= lb.v < 384:
        i, j = np.argwhere(rm > 0)[0]
        assert hm[i, j] == 1.0
        assert (j + reg[0, i, j]) * STRIDE == pytest.approx(lb.u, abs=1e-4)
        assert (i + reg[1, i, j]) * STRIDE == pytest.approx(lb.v, abs=1e-4)


class _TruthDetector:
    """Returns the exact projections of a known ball: tests the hook, pairing and triangulation."""

    def __init__(self, rig, p_left):
        self.rig, self.p = rig, p_left

    def find(self, L, R, Lp, Rp, scale):
        pl = self.p
        pr = (np.linalg.inv(self.rig.T_lr) @ np.append(pl, 1))[:3]
        ul, ur = self.rig.left.project(pl)[0], self.rig.right.project(pr)[0]
        r = self.rig.left.fx * 0.02 / pl[2]
        return [Blob(ul[0], ul[1], r, 1.0)], [Blob(ur[0], ur[1], r, 1.0)]


def test_stereo_tracker_detector_hook_triangulates_the_ball():
    rig = sim_rig()
    T = pose(np.array([[0.892, 0, 0.453], [0, 1, 0], [-0.453, 0, 0.892]]) @ np.diag([1.0, 1.0, 1.0]), [-1.73, 0.3, 0.88])
    T_cam = T @ rig.left.T_head
    p_table = np.array([0.2, 0.1, 0.3])
    p_left = (np.linalg.inv(T_cam) @ np.append(p_table, 1))[:3]
    tr = StereoTracker(rig, T, detector=_TruthDetector(rig, p_left))
    blank = np.zeros((768, 960, 3), np.uint8)
    obs = tr.submit(0.0, blank, blank)
    assert obs is not None
    assert np.linalg.norm(obs.pos_table_m - p_table) < 1e-6


class _BlindNet:
    """A net that finds nothing (the still-ball / far-ball failure)."""

    def find(self, L, R, Lp, Rp, scale):
        return [], []

    def find_roi(self, L, R, Lp, Rp, scale, ol, orr, size):
        return [], []

    def detect(self, curs, prevs):
        return [[] for _ in curs]


class _CropOnlyNet(_BlindNet):
    """Blind at 1/2 decode, finds the orange ball in full-resolution crops (stands in for the net seeing a
    far ball once it has 2x the pixels): tests the far crop's boxes and its offsets back to the frame."""

    def detect(self, curs, prevs):
        from roplay.rally.stereo import find_blobs

        return [[(b.u, b.v, b.r_px, 1.0) for b in find_blobs(c, 1)] for c in curs]


def _scene_with_ball(p_table):
    rig = sim_rig()
    T = pose(np.array([[0.892, 0, 0.453], [0, 1, 0], [-0.453, 0, 0.892]]), [-1.73, 0.3, 0.88])
    T_cam = T @ rig.left.T_head
    p_left = (np.linalg.inv(T_cam) @ np.append(p_table, 1))[:3]
    imgs = []
    for cam, Tc in ((rig.left, np.eye(4)), (rig.right, rig.T_lr)):
        p = (np.linalg.inv(Tc) @ np.append(p_left, 1))[:3]
        w, h = cam.size
        img = np.full((h, w, 3), 60, np.uint8)
        u, v = cam.project(p)[0]
        r = cam.fx * 0.02 / p[2]
        vv, uu = np.mgrid[0:h, 0:w]
        img[(uu - u) ** 2 + (vv - v) ** 2 <= r * r] = (230, 130, 30)  # orange (stereo.orange_mask)
        imgs.append(img)
    return rig, T, imgs


def test_robust_eye_colour_fallback_finds_a_still_ball_the_net_misses():
    from roplay.rally.ball_eye import RobustBallDetector

    p_table = np.array([-0.6, 0.1, 0.3])  # near (~1.3 m): no far crop involved
    rig, T, (L, R) = _scene_with_ball(p_table)
    plain = StereoTracker(rig, T, detector=RobustBallDetector(_BlindNet(), far=False, colour=None))
    assert plain.submit(0.0, L, R) is None
    det = RobustBallDetector(_BlindNet(), far=False, colour="fallback")
    tr = StereoTracker(rig, T, detector=det)
    obs = tr.submit(0.0, L, R)
    assert obs is not None and np.linalg.norm(obs.pos_table_m - p_table) < 0.03
    assert det.stats["fallback_calls"] == 1 and det.stats["colour_added"] >= 2


def test_robust_eye_far_crop_maps_full_resolution_finds_back_to_the_frame():
    from roplay.rally.ball_eye import RobustBallDetector

    p_table = np.array([1.0, 0.1, 0.25])  # the far half (~2.8 m from the head)
    rig, T, (L, R) = _scene_with_ball(p_table)
    assert StereoTracker(rig, T, detector=RobustBallDetector(_CropOnlyNet(), far=False, colour=None)).submit(0.0, L, R) is None
    det = RobustBallDetector(_CropOnlyNet(), far=True, colour=None)
    tr = StereoTracker(rig, T, detector=det)
    obs = tr.submit(0.0, L, R)
    assert obs is not None and np.linalg.norm(obs.pos_table_m - p_table) < 0.03
    assert det.stats["far_crop"] == 1
    # tracking: the next pair's window around the prediction is cut from the full-resolution frame too
    obs2 = tr.submit(1 / 30, L, R)
    assert obs2 is not None and det.stats["far_win"] == 1


def test_trained_net_finds_a_ball_on_a_held_out_real_frame():
    torch = pytest.importorskip("torch")
    from roplay.rally.ball_net import DEFAULT_WEIGHTS, NetBallDetector

    if not DEFAULT_WEIGHTS.exists():
        pytest.skip("no trained weights")
    det = NetBallDetector(device="cuda" if torch.cuda.is_available() else "cpu")
    bg = bs.load_real(bs.real_paths("test")[0])
    bg = bs.Background(bg.rgb, None, bg.K, bg.name)  # no occlusion: every ball in view
    rng = np.random.default_rng(11)
    found = 0
    for _ in range(10):
        p = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.3, 0.2), rng.uniform(1.0, 2.5)])
        prev, cur, labels = bs.make_pair(bg, rng, n_balls=1, distractors=0, exposure_ms=2.0, white_p=0.0,
                                         ball=(p, np.array([-5.0, 0, 0])))
        dets = det.detect([cur], [prev])[0]
        lb = labels[0]
        found += any(np.hypot(d[0] - lb.u, d[1] - lb.v) < max(4, lb.r) for d in dets)
    assert found >= 8
