"""An item's size from the robot's own depth camera: the clip estimator's fit on real depth, one or more looks.

    obs = look_observation(depth_m, K, mask, others, hand, "look_3")      # a saved look -> what the estimator takes
    size = size_from_looks([obs, ...])                                     # -> {"ok", "dims_m", "sigma_m", "source": "robot_depth", ...}

This is the top-ranked size source (`roplay.storage.item_memory.SIZE_SOURCES`): a depth camera has no scale to
guess, so what is left is the fit and the side a look cannot see. One good look is enough (the video path needs
three: there a single frame's scale can be anything).

Uncertainty: the spread across the looks used, and DEPTH_CAMERA_REL of each side. That share is the measured
single-look error of this same fit on a real depth camera (DexYCB's RealSense, still items with no hand on them,
n 310 frame-items: 68 % of dimensions within 12.4 %, median 6.7 %; docs/research/asset_bench.md). It was measured
at 0.6-1.2 m from fixed cameras, not on the robot's head camera: there the truth sizes are not known yet.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from roplay.factory.assets import clip as CL
from roplay.factory.assets.shape import depth_to_points
from roplay.storage.item_memory import SIZE_SOURCES

SOURCE = "robot_depth"
DEPTH_CAMERA_REL = SIZE_SOURCES[SOURCE]["rel_sigma"]  # one table for the number: the size-source ranking's
MIN_LOOKS = 1  # a depth camera's single look is a measurement (no scale to guess); more looks narrow the spread


def look_observation(depth_m: np.ndarray, K: Sequence[float], mask: np.ndarray, others: np.ndarray | None = None,
                     hand: np.ndarray | None = None, frame_id: str = "look") -> CL.FrameObservation:
    """A look as the estimator takes it. depth_m: H x W metres along the optical axis (0 / nan = no reading),
    registered to the image the masks are in; K: fx, fy, cx, cy of that image. hand: a hand mask, or all-False when
    the caller knows no hand is in the look (None = unknown: the look is then never used)."""
    return CL.FrameObservation(frame_id, depth_to_points(np.asarray(depth_m, dtype=np.float64), tuple(K)), mask, others, hand)


def size_from_looks(observations: Sequence[CL.FrameObservation]) -> dict[str, Any]:
    """The item's size from robot looks: the same per-look fit and look selection as the video path (no hand on
    the item, whole in the image), the median over the good looks. Returns a plain dict:
    ok, reason, dims_m (sorted), sigma_m, source, looks_used, looks_rejected, and the estimate's other fields."""
    fits = [CL.observe_frame(o) for o in observations]
    est = CL.estimate_from_fits(fits, min_frames=MIN_LOOKS)
    out: dict[str, Any] = {"ok": est.ok, "reason": est.reason, "source": SOURCE, "looks": len(fits),
                           "looks_used": list(est.frames_used), "looks_rejected": dict(est.frames_rejected)}
    if not est.ok:
        return out
    dims, spread = np.array(est.dims_m), np.array(est.dims_spread_m)
    sigma = np.sqrt(spread ** 2 + (DEPTH_CAMERA_REL * dims) ** 2)
    out.update({"dims_m": [float(x) for x in dims], "sigma_m": [float(x) for x in sigma], "spread_m": [float(x) for x in spread],
                "shape_class": est.shape_class, "class_share": est.class_share, "hidden_side": est.hidden_side,
                "cylinder_size_m": list(est.cylinder_size_m), "box_size_m": list(est.box_size_m),
                "single_view": est.single_view})
    return out
