"""Upright superquadrics: the item shape between the primitives (box, cylinder) and the extruded points
blob (docs/research/landscape/detection_to_twin.md, recommendation 2).

In the item's own frame (origin at its centre, z up, yaw about z), half sizes a = (ax, ay, az) and
roundness e1 (the vertical profile) and e2 (the footprint):

    F(p) = ((|x|/ax)^(2/e2) + (|y|/ay)^(2/e2))^(e2/e1) + (|z|/az)^(2/e1)      F < 1 inside, = 1 on it

e -> 0 is square (e1 = e2 = 0.1: a box with ~1 mm rounded edges), e = 1 round (e1 0.1, e2 1: an upright
cylinder; e1 = e2 = 1: an ellipsoid), e = 2 a diamond (flat faces between the axes' tips). Every
superquadric with both exponents in (0, 2] is convex; above 2 it pinches in (a star) and is not. The
eyes fit within E_MIN..E_MAX (<= 2), so the twin's mesh -- the convex hull of points sampled on the
surface (MuJoCo collides a mesh as its convex hull anyway) -- is the superquadric itself, not a hull
round a non-convex one. Only upright ones (z up): what stands on a table, as the eyes see it.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Sequence, Tuple

import numpy as np

E_MIN, E_MAX = 0.1, 1.0  # the roundness the eyes fit within: square .. round. Convex throughout (any e <= 2 is);
#                          above 1 a turned square fits as well as a diamond (e2 2 at yaw + 45 deg) and the fit
#                          took that (a synthetic cube read 107 x 99 mm for 74): so not past round
E_CONVEX = 2.0  # every exponent up to this is convex
MESH_SAG = 0.0006  # m: the twin's mesh (surface_points' defaults) lies at most this inside the smooth surface
#                    (measured: 0.06-0.54 mm over boxes, cans, blocks and ellipsoids of 4-20 cm)


def _spow(v: np.ndarray, e: float) -> np.ndarray:
    return np.sign(v) * np.abs(v) ** e


def inside_outside(p: np.ndarray, half: Sequence[float], e1: float, e2: float) -> np.ndarray:
    """F of points p (N, 3) in the item frame (< 1 inside, 1 on the surface, > 1 outside)."""
    ax, ay, az = (max(1e-6, float(h)) for h in half)
    x, y, z = np.abs(p[:, 0]) / ax, np.abs(p[:, 1]) / ay, np.abs(p[:, 2]) / az
    xy = (x ** (2.0 / e2) + y ** (2.0 / e2))
    return xy ** (e2 / e1) + z ** (2.0 / e1)


def radial_distance(p: np.ndarray, half: Sequence[float], e1: float, e2: float) -> np.ndarray:
    """Signed distance of each point to the surface along the ray from the centre (Solina's radial
    Euclidean distance: |p| (1 - F^(-e1/2)); > 0 outside). Close to the true distance near the surface."""
    F = np.maximum(inside_outside(p, half, e1, e2), 1e-12)
    return np.linalg.norm(p, axis=1) * (1.0 - F ** (-e1 / 2.0))


def footprint(ax: float, ay: float, e2: float, n: int = 32) -> np.ndarray:
    """The footprint's outline (n, 2) at its widest: points every 2 pi / n of direction from the centre
    (the axes' tips included), so the flats and the corners of a squarish one both get points (the
    textbook |cos|^e parametrisation piles them up at the corners)."""
    th = np.linspace(-math.pi, math.pi, n, endpoint=False)
    c, s = np.abs(np.cos(th)), np.abs(np.sin(th))
    rho = ((c / ax) ** (2.0 / e2) + (s / ay) ** (2.0 / e2)) ** (-e2 / 2.0)
    return np.c_[rho * np.cos(th), rho * np.sin(th)]


def surface_points(half: Sequence[float], e1: float, e2: float, n_eta: int = 33, n_omega: int = 64) -> np.ndarray:
    """Points on the surface (item frame), in horizontal slices: at height z = az t the outline is the
    footprint's scaled by (1 - |t|^(2/e1))^(e1/2). The slices at t = sin(eta)^e1 (eta even: they crowd
    toward the top and bottom as a squarish one turns its edge there), a few more within 5 % of either
    end; both poles included. At the defaults the hull of these lies within MESH_SAG of the surface."""
    ax, ay, az = (float(h) for h in half)
    ring = footprint(ax, ay, e2, n_omega)
    eta = np.linspace(-math.pi / 2, math.pi / 2, n_eta)
    g = np.geomspace(1e-4, 0.05, 4)
    t = np.unique(np.r_[_spow(np.sin(eta), e1), -(1 - g), 1 - g])
    r = (1 - np.abs(t) ** (2.0 / e1)) ** (e1 / 2.0)
    side = np.c_[np.repeat(r, len(ring))[:, None] * np.tile(ring, (len(t), 1)), np.repeat(az * t, len(ring))]
    return np.vstack([side, [[0.0, 0.0, -az], [0.0, 0.0, az]]])


@lru_cache(maxsize=256)
def _hull(half: Tuple[float, float, float], e1: float, e2: float) -> Tuple[np.ndarray, np.ndarray]:
    from scipy.spatial import ConvexHull

    pts = surface_points(half, e1, e2)
    h = ConvexHull(pts)
    v = pts[h.vertices]
    remap = {int(k): i for i, k in enumerate(h.vertices)}
    f = np.array([[remap[int(k)] for k in s] for s in h.simplices], int)
    # outward winding (MuJoCo wants counter-clockwise seen from outside)
    c = v.mean(0)
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    flip = np.einsum("ij,ij->i", n, v[f[:, 0]] - c) < 0
    f[flip] = f[flip][:, ::-1]
    return v, f


def mesh(half: Sequence[float], e1: float, e2: float) -> Tuple[np.ndarray, np.ndarray]:
    """Vertices (K, 3) and triangles (M, 3) of the twin's collision mesh: the convex hull of surface
    points. Convex for e1, e2 <= 2 (the hull IS the superquadric, up to the sampling, whose facets lie
    a little inside the true surface -- the fit's inflation, eyes/superquadric.py, covers the seen
    points with the mesh itself, not the smooth surface). Exponents above 2 (none the eyes fit) would
    give the hull round a non-convex shape: it is clipped to 2 here and the shape is said convex."""
    e1, e2 = float(np.clip(e1, E_MIN, E_CONVEX)), float(np.clip(e2, E_MIN, E_CONVEX))
    return _hull(tuple(round(float(h), 5) for h in half), round(e1, 4), round(e2, 4))


ROUND_E2 = 0.6  # footprint roundness from which a superquadric counts as round (a cylinder) for the grip prior
ROUND_ASPECT = 0.15  # ... when its footprint's sides also differ by less than this share


def nearest_primitive(dims: Sequence[float], roundness: Sequence[float]) -> str:
    """"cylinder" for a round footprint (e2 >= ROUND_E2, sides within ROUND_ASPECT), else "box": the
    primitive the grip prior (learned on boxes and cans) treats it as."""
    a, b = float(dims[0]), float(dims[1])
    round_ = float(roundness[1]) >= ROUND_E2 and abs(a - b) <= ROUND_ASPECT * max(a, b, 1e-9)
    return "cylinder" if round_ else "box"


def surface_grid(half: Sequence[float], e1: float, e2: float, step: float = 0.002) -> np.ndarray:
    """Surface points about `step` apart (item frame): what the finger fit wraps (fingers.item_points)."""
    ax, ay, az = (float(h) for h in half)
    n_om = max(32, int(math.ceil(2 * math.pi * max(ax, ay) / step)))
    n_eta = max(9, int(math.ceil(math.pi * az / step)) + 1)
    return surface_points(half, e1, e2, n_eta=n_eta, n_omega=n_om)


def item_frame(p: np.ndarray, centre: Sequence[float], yaw: float) -> np.ndarray:
    """World (or base) points into the item's frame (centre, yaw about z)."""
    c, s = math.cos(yaw), math.sin(yaw)
    d = np.asarray(p, float) - np.asarray(centre, float)
    return np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]]
