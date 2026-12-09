"""One size + shape estimate per item from a clip (several frames), instead of from one frame.

    observe_frame(FrameObservation)            -> FrameFit   the per-frame fit plus what says how far to trust it
    estimate_from_fits([FrameFit], scale)      -> ClipEstimate   frame selection + robust aggregation
    estimate_item_from_clip([FrameObservation]) -> ClipEstimate  both in one call: what a factory stage calls

A frame is trusted when the item is not being handled (no hand at its outline) and is whole in the image. When
too few frames qualify the result says so (`ok=False`, no dimensions) rather than giving a number from bad
frames. The spread across the frames used is returned with the size; it is frame-to-frame agreement only, so
`dims_sigma_m` adds what the frames share: the depth-scale error left with the anchor used, and the side no frame
saw (more when the viewpoint never changed: `single_view`).

Evidence for the thresholds: docs/research/asset_bench.md ("Frame selection"); the numbers quoted next to each
constant are from the single-frame run of 2026-12-08 (results/asset_bench/2026-12-08, HOT3D + DexYCB, MoGe-2)
and the clip run of 2026-12-09 (results/asset_bench/2026-12-09).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Sequence

import numpy as np
from scipy import ndimage

from roplay.factory.assets import shape as S

BORDER_PX = 4  # a mask this close to the image edge is cut off by it: its extent is a lower bound, not a size
HAND_RING_PX = 6  # the band around the item's outline in which a hand counts as touching it (the same band the
#                   support-plane ring starts after: closer than this is the outline's own blur)
MAX_HAND_CONTACT = 0.15  # share of that band covered by hand: over 15 % the item is being handled or partly hidden.
#                          Clip run (tuning half, MoGe-2 single frames), at or under 15 % vs over: HOT3D dimension error
#                          median 11.2 mm (n 918) vs 22.7 mm (n 537), depth scale off by 10 % vs 18 %; DexYCB 13.8 mm
#                          (n 1531) vs 21.8 mm (n 337). Below 15 % the error does not depend on the share.
# No "too close" rule: in the 2026-12-08 run large items in the image (> 0.03 sr) looked bad (depth scale off by > 60 %
# in 10 % of frames), but only when handled. Still, hand-free items had the same scale error at every angular size
# (median 7-9 % off, P90 17-21 %, n 562), so the hand test below is the one that carries; `solid_angle_sr` is kept
# as a recorded number only.
MIN_GOOD_FRAMES = 3  # the fewest frames for which a median and a spread mean anything; not tuned
SPREAD_FROM_MAD = 1.4826  # median absolute deviation -> standard deviation, for normally spread values
ROUND_DIMS_SHARE = 0.8  # the cylinder completion is used for the size only if over 80 % of the frames used say "round".
#                         Clip run, dimension error median / P90 mm, [round if a plain majority] vs [round if > 80 %] vs
#                         [always the box]: HOT3D 10.1 / 32.0, 9.4 / 30.9, 9.4 / 30.9 (n 195); DexYCB 12.7 / 43.8,
#                         12.7 / 43.5, 12.8 / 43.8 (n 325); HOT3D onboarding 16.7 / 42.8, 15.8 / 41.1, 13.4 / 39.7 (n 33);
#                         on truth depth DexYCB 5.0 / 25.0, 5.0 / 25.0, 5.2 / 28.3. Always the cylinder: 5-9 mm worse.
# What is left of the depth model's scale error, as |measured / true - 1| (median, P90) on good frames, by anchor.
# Clip run 2026-12-09, still hand-free frames, HOT3D / DexYCB: no anchor 0.088 / 0.217 and 0.096 / 0.187; plane
# height (one scale per clip) 0.040 / 0.106 and 0.032 / 0.161; known item (measured through the same fit) 0.063 /
# 0.170 and 0.058 / 0.202. Rounded to the worse of the two sets.
SCALE_BUDGET = {"none": (0.09, 0.20), "plane_height": (0.04, 0.16), "known_item": (0.06, 0.20)}
# What one viewpoint cannot see. The frame spread only shows disagreement between frames; when every frame looks at
# the item from the same side (a fixed camera, a still head) they agree on a size that misses the hidden part (an
# L-shaped drill seen along its plane came out 75 mm short with a spread of 9 mm). View change = how far the item's
# seen centroid moves in the camera frame across the frames used, over its distance (~ radians).
# Clip run 2026-12-09, share of dimension errors within 1 sigma (68 % wanted) without / with the term:
# view change under 0.05 (n 352 clip-items, mostly DexYCB's fixed cameras): 32-46 % without, 69-71 % with 0.20;
# view change of 0.05 or more (n 201, HOT3D's moving glasses): 55 % without, 68 % with 0.10.
MIN_VIEW_CHANGE = 0.05
UNSEEN_REL = {"single_view": 0.20, "moving": 0.10}  # added to sigma, as a share of each dimension
MIN_CLASS_SHARE = 0.5  # the clip's class is the frames' majority class if over half agree, else "irregular"


@dataclass(frozen=True)
class FrameObservation:
    """One frame's view of the item. points_map: H x W x 3 metric camera-frame points from the depth model (nan =
    none). mask: the item. others: every other segmented item (kept out of the table ring). hand: hand pixels
    from any hand detector / segmenter (None = not known: such a frame is never counted as hand-free)."""

    frame_id: str
    points_map: np.ndarray
    mask: np.ndarray
    others: np.ndarray | None = None
    hand: np.ndarray | None = None


@dataclass(frozen=True)
class FrameFit:
    """Plain numbers from one frame (no arrays: cheap to store, log and re-aggregate)."""

    frame_id: str
    error: str | None = None  # why there is no fit (too few points, ...)
    solid_angle_sr: float = 0.0  # the mask's angular size
    hand_contact: float | None = None  # share of the band around the outline covered by hand; None = no hand info
    touches_border: bool = False
    resting: bool = False  # the item reaches a seen support plane
    n_points: int = 0
    shape_class: str = "irregular"
    dims_m: tuple[float, float, float] = (0.0, 0.0, 0.0)  # with the frame's own class
    dims_round_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    dims_boxy_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rel_residual_cylinder: float = 0.0
    rel_residual_box: float = 0.0
    cylinder_size_m: tuple[float, float] = (0.0, 0.0)  # diameter, height
    box_size_m: tuple[float, float, float] = (0.0, 0.0, 0.0)  # sorted
    distance_m: float = 0.0  # camera to the item's seen points (their centroid)
    centroid_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    plane_distance_m: float | None = None  # camera to the support plane

    def reject_reasons(self) -> tuple[str, ...]:
        """Why this frame is not a good one (empty = good). Every test is on something measured in the frame."""
        r = []
        if self.error:
            r.append(f"no fit: {self.error}")
        if self.touches_border:
            r.append("cut off by the image edge")
        if self.hand_contact is None:
            r.append("no hand information")
        elif self.hand_contact > MAX_HAND_CONTACT:
            r.append(f"hand on the item ({self.hand_contact:.0%} of its outline band)")
        return tuple(r)


@dataclass(frozen=True)
class ScaleAnchor:
    """A correction of the depth model's metric scale: multiply its lengths by `scale`."""

    kind: str  # "plane_height" | "known_item"
    scale: float
    n: int  # measurements behind it
    spread: float  # their relative spread (robust standard deviation / median); 0 for a single one


@dataclass(frozen=True)
class ClipEstimate:
    ok: bool
    reason: str  # "" when ok, else why there is no estimate
    dims_m: tuple[float, float, float] | None = None  # sorted, largest first
    dims_spread_m: tuple[float, float, float] | None = None  # robust standard deviation across the frames used
    shape_class: str | None = None  # majority of the frames used: a hint for which primitive to build
    class_share: float = 0.0  # share of the frames used that voted for it
    cylinder_size_m: tuple[float, float] | None = None  # diameter, height: both primitives are kept, with their
    box_size_m: tuple[float, float, float] | None = None  # residuals, so a later stage can choose or test both
    rel_residual_cylinder: float = 0.0
    rel_residual_box: float = 0.0
    hidden_side: str | None = None  # "cylinder" | "box": whose unseen half dims_m includes (see ROUND_DIMS_SHARE)
    scale_applied: float = 1.0
    anchor: str = "none"
    scale_off_median: float = 0.0  # the scale error still to expect, relative (SCALE_BUDGET for this anchor)
    scale_off_p90: float = 0.0
    dims_sigma_m: tuple[float, float, float] | None = None  # per dimension: frame spread, the median scale error left,
    #                                                         and what the views cannot see (UNSEEN_REL), together
    view_change: float = 0.0  # how much the viewpoint changed across the frames used (see MIN_VIEW_CHANGE)
    single_view: bool = False  # True: every frame saw the same side; hidden parts are not in the size (flag for later stages)
    unseen_rel: float = 0.0  # the share of each dimension added to sigma for that
    frames_used: tuple[str, ...] = ()
    frames_rejected: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


# --- per frame -------------------------------------------------------------------------------------------------
def solid_angle_sr(points_map: np.ndarray, mask: np.ndarray) -> float:
    """The mask's angular size, from the point map's own ray directions (no intrinsics needed)."""
    z = points_map[..., 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        x, y = points_map[..., 0] / z, points_map[..., 1] / z
    step_x, step_y = np.abs(np.diff(x, axis=1)), np.abs(np.diff(y, axis=0))
    if not np.isfinite(step_x).any() or not np.isfinite(step_y).any():
        return 0.0
    pixel = float(np.nanmedian(step_x) * np.nanmedian(step_y))  # one pixel at the image centre, in tan-angle units
    m = mask.astype(bool) & np.isfinite(z)
    return float((pixel / (1.0 + x[m] ** 2 + y[m] ** 2) ** 1.5).sum())


def hand_contact(mask: np.ndarray, hand: np.ndarray | None) -> float | None:
    """Share of the band just outside the item's outline that is hand."""
    if hand is None:
        return None
    mask = mask.astype(bool)
    band = ndimage.binary_dilation(mask, iterations=HAND_RING_PX) & ~mask
    return float((band & hand.astype(bool)).sum() / max(1, band.sum()))


def touches_border(mask: np.ndarray) -> bool:
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return False
    h, w = mask.shape
    return bool(ys.min() < BORDER_PX or xs.min() < BORDER_PX or ys.max() >= h - BORDER_PX or xs.max() >= w - BORDER_PX)


def observe_frame(obs: FrameObservation) -> FrameFit:
    """Fit one frame and measure how far to trust it."""
    base = dict(frame_id=obs.frame_id, solid_angle_sr=solid_angle_sr(obs.points_map, obs.mask),
                hand_contact=hand_contact(obs.mask, obs.hand), touches_border=touches_border(obs.mask))
    try:
        est = S.estimate_from_frame(obs.points_map, obs.mask, use_plane=True, exclude=obs.others)
    except ValueError as e:
        return FrameFit(error=str(e), **base)
    return FrameFit(resting=est.resting, n_points=est.n_points, shape_class=est.shape_class, dims_m=est.dims_m,
                    dims_round_m=est.dims_round_m, dims_boxy_m=est.dims_boxy_m, rel_residual_cylinder=est.rel_residual_cylinder,
                    rel_residual_box=est.rel_residual_box, cylinder_size_m=(est.cylinder.size_m[0], est.cylinder.size_m[2]),
                    box_size_m=est.box.dims_m, distance_m=float(np.linalg.norm(est.centroid_m)), centroid_m=est.centroid_m,
                    plane_distance_m=est.plane_distance_m, **base)


# --- per clip --------------------------------------------------------------------------------------------------
def _robust(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    med = np.median(values, axis=0)
    return med, SPREAD_FROM_MAD * np.median(np.abs(values - med), axis=0)


def select_frames(fits: Sequence[FrameFit]) -> tuple[list[FrameFit], dict[str, tuple[str, ...]]]:
    """Good frames, and for every other frame the reasons it was left out. (Preferring frames where the item rests
    on a seen plane was tried and changed nothing: clip run, 10.3 vs 10.1 mm on HOT3D, 13.0 vs 12.7 mm on DexYCB.)"""
    return [f for f in fits if not f.reject_reasons()], {f.frame_id: f.reject_reasons() for f in fits if f.reject_reasons()}


def estimate_from_fits(fits: Sequence[FrameFit], anchor: ScaleAnchor | None = None,
                       frame_scales: dict[str, float] | None = None, min_frames: int = MIN_GOOD_FRAMES) -> ClipEstimate:
    """Select frames and aggregate. anchor: one scale correction for the whole clip. frame_scales: a correction per
    frame id, for an anchor measured frame by frame; frames without one use the anchor (or 1). min_frames: good
    frames needed (video: MIN_GOOD_FRAMES; a depth camera's looks need fewer, see robot_look.py)."""
    good, rejected = select_frames(fits)
    if len(good) < min_frames:
        return ClipEstimate(ok=False, reason=f"not enough good frames: {len(good)} of {len(fits)} (need {min_frames})",
                            frames_rejected=rejected)
    base = anchor.scale if anchor else 1.0
    scales = np.array([(frame_scales or {}).get(f.frame_id, base) for f in good])
    # The hidden side: the box completion (seen points + outline + the plane's shadow) unless nearly every frame
    # says "round", then the cylinder's. A wrongly used cylinder adds a hidden half that is not there; a wrongly
    # used box only loses part of a curved back.
    classes = [f.shape_class for f in good]
    top = max(sorted(set(classes)), key=classes.count)
    share = classes.count(top) / len(classes)
    shape = top if share > MIN_CLASS_SHARE else "irregular"
    use_round = classes.count("round") / len(classes) > ROUND_DIMS_SHARE
    dims, sd = _robust(np.array([f.dims_round_m if use_round else f.dims_boxy_m for f in good]) * scales[:, None])
    order = np.argsort(-dims)
    kind = anchor.kind if anchor else ("per_frame" if frame_scales else "none")
    off_med, off_p90 = SCALE_BUDGET.get(kind, SCALE_BUDGET["none"])
    cen = np.array([f.centroid_m for f in good])
    dist = float(np.median(np.linalg.norm(cen, axis=1)))
    view_change = float(np.median(np.linalg.norm(cen - np.median(cen, axis=0), axis=1)) / dist) if dist > 0 else 0.0
    single_view = view_change < MIN_VIEW_CHANGE
    unseen = UNSEEN_REL["single_view" if single_view else "moving"]
    sigma = np.sqrt(sd ** 2 + (off_med * dims) ** 2 + (unseen * dims) ** 2)
    cyl = np.median(np.array([f.cylinder_size_m for f in good]) * scales[:, None], axis=0)
    box = np.median(np.array([f.box_size_m for f in good]) * scales[:, None], axis=0)
    return ClipEstimate(ok=True, reason="", dims_m=tuple(float(x) for x in dims[order]),
                        dims_spread_m=tuple(float(x) for x in sd[order]), shape_class=shape, class_share=share,
                        cylinder_size_m=(float(cyl[0]), float(cyl[1])), box_size_m=tuple(float(x) for x in box),
                        rel_residual_cylinder=float(np.median([f.rel_residual_cylinder for f in good])),
                        rel_residual_box=float(np.median([f.rel_residual_box for f in good])),
                        hidden_side="cylinder" if use_round else "box", scale_applied=float(np.median(scales)), anchor=kind,
                        scale_off_median=off_med, scale_off_p90=off_p90, dims_sigma_m=tuple(float(x) for x in sigma[order]),
                        view_change=view_change, single_view=single_view, unseen_rel=unseen,
                        frames_used=tuple(f.frame_id for f in good), frames_rejected=rejected)


def estimate_item_from_clip(observations: Sequence[FrameObservation], anchor: ScaleAnchor | None = None) -> ClipEstimate:
    """Frames + masks (+ hand masks, + an optional scale anchor) -> dimensions, their uncertainty, shape, and the
    frames used. The stage-level entry point; see docs/research/asset_bench.md for how to wire it."""
    return estimate_from_fits([observe_frame(o) for o in observations], anchor)


# --- scale anchors ---------------------------------------------------------------------------------------------
# Kept: the two that cut the depth-scale error on HOT3D and DexYCB (docs/research/asset_bench.md, "Scale anchors").
# Tried and not kept (they made the scale worse; the code is in scripts/factory/asset_clip_score.py): the hand as a
# ruler through the depth model's own points, and scale from known camera poses.
def _anchor(kind: str, ratios: Sequence[float]) -> ScaleAnchor | None:
    r = np.array([x for x in ratios if np.isfinite(x) and x > 0])
    if len(r) == 0:
        return None
    med = float(np.median(r))
    return ScaleAnchor(kind, med, len(r), float(SPREAD_FROM_MAD * np.median(np.abs(r - med)) / med) if len(r) > 1 else 0.0)


def anchor_from_plane_height(fits: Sequence[FrameFit], true_height_m: float | dict[str, float]) -> ScaleAnchor | None:
    """The camera's true height above the support plane is known (one number for a fixed camera, or one per frame
    id for a moving one): scale = true / measured, over the good frames in which the item rests on the plane (so
    the plane measured is the one under the item, not a wall or the floor)."""
    good, _ = select_frames(fits)
    heights = true_height_m if isinstance(true_height_m, dict) else {f.frame_id: true_height_m for f in good}
    return _anchor("plane_height", [heights[f.frame_id] / f.plane_distance_m for f in good
                                    if f.resting and f.plane_distance_m and f.frame_id in heights])


def anchor_from_known_item(measured_dims_m: Sequence[float], true_dims_m: Sequence[float]) -> ScaleAnchor | None:
    """Another item in the clip whose real size is already in the item memory: scale = true / measured, over its
    three dimensions (both sorted largest first)."""
    m, t = np.sort(np.asarray(measured_dims_m, dtype=float))[::-1], np.sort(np.asarray(true_dims_m, dtype=float))[::-1]
    return _anchor("known_item", list(t / np.maximum(m, 1e-9)))
