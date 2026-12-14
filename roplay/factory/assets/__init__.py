"""Item assets for the twin: size and coarse shape of an item from one frame, and how far that is from truth.

    shape.py    frame points + mask -> support plane, cylinder fit, box fit, shape class, three dimensions
    metrics.py  estimate vs a truth mesh: dimension errors (mm), shape class, Chamfer / F-score, volume ratios

scripts/factory/asset_bench.py runs both against open datasets with ground-truth meshes and poses.
"""

from roplay.factory.assets.shape import (ItemEstimate, Plane, PrimitiveFit, depth_edges, depth_to_points, estimate_from_frame,
                                         estimate_item, fit_support_plane, item_points, primitive_surface, rim_points)

__all__ = ["ItemEstimate", "Plane", "PrimitiveFit", "depth_edges", "depth_to_points", "estimate_from_frame", "estimate_item",
           "fit_support_plane", "item_points", "primitive_surface", "rim_points"]
