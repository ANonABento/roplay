"""roplay.factory.assets.clip: one estimate per item from several frames, frame selection, scale anchors.
Frames are the ray-cast can / carton of test_factory_assets.py with per-frame depth noise."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("trimesh")
pytest.importorskip("rtree")

from roplay.factory.assets import clip as CL  # noqa: E402
from roplay.factory.assets import metrics as M  # noqa: E402
from tests.test_factory_assets import K, can, carton, render  # noqa: E402

CLIP_TOL_MM = 5.0  # the single-frame tolerance with noise is 5.5 mm; a median over frames must not be worse


@pytest.fixture(scope="module")
def can_frames():
    """Five frames of the standing can with independent 1 mm depth noise, and an empty hand mask (a detector ran
    and found no hand)."""
    frames = []
    for seed in range(5):
        pts, mask = render(can(), noise_m=0.001, seed=seed)
        frames.append(CL.FrameObservation(f"f{seed}", pts, mask, None, np.zeros_like(mask)))
    return frames


def _hand_at_outline(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    hand = np.zeros_like(mask)
    hand[ys.min():ys.max(), xs.max() + 1:xs.max() + 30] = True  # a hand against the item's right side
    return hand


def test_frame_quality_numbers(can_frames):
    f = can_frames[0]
    sr = CL.solid_angle_sr(f.points_map, f.mask)
    assert sr == pytest.approx(f.mask.sum() / K[0] ** 2, rel=0.1)  # px / f^2 near the image centre
    assert CL.hand_contact(f.mask, None) is None
    assert CL.hand_contact(f.mask, np.zeros_like(f.mask)) == 0.0
    assert CL.hand_contact(f.mask, _hand_at_outline(f.mask)) > 0.2
    assert not CL.touches_border(f.mask)
    edge = f.mask.copy()
    edge[:, :2] = edge[:, 10:12]
    assert CL.touches_border(edge) or not edge[:, :2].any()


def test_clip_estimate_of_a_can(can_frames):
    truth = M.truth_dims_m(can())
    est = CL.estimate_item_from_clip(can_frames)
    assert est.ok and est.shape_class == "round" and est.class_share == 1.0
    assert max(M.dimension_errors_mm(est.dims_m, truth)) < CLIP_TOL_MM
    assert len(est.frames_used) == 5 and not est.frames_rejected
    assert max(est.dims_spread_m) < 0.003  # 1 mm noise: the frames agree to a few mm, and the spread says so
    assert est.cylinder_size_m[0] == pytest.approx(0.066, abs=0.003) and est.box_size_m is not None


def test_bad_frames_are_left_out_and_named(can_frames):
    handled = [CL.FrameObservation(f"h{i}", f.points_map * 1.4, f.mask, None, _hand_at_outline(f.mask)) for i, f in enumerate(can_frames[:2])]
    unknown = CL.FrameObservation("u0", can_frames[0].points_map * 1.4, can_frames[0].mask, None, None)
    est = CL.estimate_item_from_clip(list(can_frames) + handled + [unknown])
    assert est.ok and set(est.frames_used) == {f"f{i}" for i in range(5)}
    assert "hand on the item" in est.frames_rejected["h0"][0]
    assert est.frames_rejected["u0"] == ("no hand information",)
    assert max(M.dimension_errors_mm(est.dims_m, M.truth_dims_m(can()))) < CLIP_TOL_MM  # the 40 % too large frames did not count


def test_not_enough_good_frames_is_said_not_guessed(can_frames):
    handled = [CL.FrameObservation(f"h{i}", f.points_map, f.mask, None, _hand_at_outline(f.mask)) for i, f in enumerate(can_frames)]
    est = CL.estimate_item_from_clip(handled + list(can_frames[:2]))
    assert not est.ok and est.dims_m is None and "not enough good frames: 2 of 7" in est.reason
    assert len(est.frames_rejected) == 5


def test_reject_reasons_are_all_measured_things():
    assert CL.FrameFit("fine", solid_angle_sr=0.2, hand_contact=0.0).reject_reasons() == ()  # large in the image is fine
    assert CL.FrameFit("edge", hand_contact=0.0, touches_border=True).reject_reasons() == ("cut off by the image edge",)
    assert CL.FrameFit("none", hand_contact=0.0, error="only 12 usable pixels").reject_reasons() == ("no fit: only 12 usable pixels",)


def test_class_is_a_hint_and_mixed_votes_say_irregular():
    def fit(i, cls):
        return CL.FrameFit(f"f{i}", hand_contact=0.0, solid_angle_sr=0.01, shape_class=cls, dims_round_m=(0.1, 0.08, 0.08),
                           dims_boxy_m=(0.1, 0.07, 0.04), box_size_m=(0.1, 0.07, 0.04), cylinder_size_m=(0.08, 0.1))
    est = CL.estimate_from_fits([fit(0, "round"), fit(1, "boxy"), fit(2, "irregular"), fit(3, "round")])
    assert est.shape_class == "irregular" and est.class_share == 0.5 and est.dims_m == pytest.approx((0.1, 0.07, 0.04))
    mostly_round = CL.estimate_from_fits([fit(0, "round"), fit(1, "round"), fit(2, "boxy")])
    assert mostly_round.shape_class == "round" and mostly_round.class_share == pytest.approx(2 / 3)
    assert mostly_round.dims_m == pytest.approx((0.1, 0.07, 0.04))  # a 2-in-3 vote is not enough to add a hidden half
    assert mostly_round.cylinder_size_m == pytest.approx((0.08, 0.1)) and mostly_round.box_size_m == pytest.approx((0.1, 0.07, 0.04))
    all_round = CL.estimate_from_fits([fit(i, "round") for i in range(5)])
    assert all_round.dims_m == pytest.approx((0.1, 0.08, 0.08))


def test_plane_height_anchor_removes_a_scale_error(can_frames):
    assert all(f.resting for f in map(CL.observe_frame, can_frames))  # the anchor uses frames with the item on the plane
    wrong = 1.2  # a depth model that puts everything 20 % too far makes everything 20 % too large
    fits = [CL.observe_frame(CL.FrameObservation(f.frame_id, f.points_map * wrong, f.mask, None, f.hand)) for f in can_frames]
    true_height = CL.observe_frame(can_frames[0]).plane_distance_m
    anchor = CL.anchor_from_plane_height(fits, true_height)
    assert anchor.kind == "plane_height" and anchor.scale == pytest.approx(1 / wrong, rel=0.01) and anchor.n == 5
    truth = M.truth_dims_m(can())
    assert max(M.dimension_errors_mm(CL.estimate_from_fits(fits).dims_m, truth)) > 10.0
    fixed = CL.estimate_from_fits(fits, anchor)
    assert max(M.dimension_errors_mm(fixed.dims_m, truth)) < CLIP_TOL_MM and fixed.anchor == "plane_height"
    assert fixed.scale_applied == pytest.approx(1 / wrong, rel=0.01)


def test_known_item_anchor():
    a = CL.anchor_from_known_item((0.132, 0.11, 0.055), (0.12, 0.10, 0.05))
    assert a.scale == pytest.approx(1 / 1.1, rel=1e-6) and a.n == 3 and a.spread == pytest.approx(0.0, abs=1e-9)
