"""How far an estimated item (dimensions, a primitive, or a generated mesh) is from a truth mesh.

    dimension_errors_mm   per-dimension |estimate - truth|, both sorted largest first (pose-free)
    truth_shape           the truth mesh's own class, by the same cylinder / box fit run on its whole surface
    surface_distance      symmetric Chamfer distance and F-score after the best rigid alignment (no scaling:
                          size is what is being tested)
    volume_ratios         convex-hull volume and box volume, estimate / truth

Units: metres in, millimetres out for anything named *_mm.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import permutations, product

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from roplay.factory.assets.shape import ItemEstimate, PrimitiveFit, ShapeClass, estimate_item

SURFACE_SAMPLES = 4000  # points sampled on each surface: Chamfer changes by < 0.1 mm beyond this on 10 cm items
FSCORE_TIGHT_MM = 5.0  # about the pad compliance of the gripper: a surface this close grasps the same in the twin
FSCORE_LOOSE_MM = 10.0  # a centimetre: still the right item for collision checks, wrong for a precise pinch
ICP_ITERS = 20  # point-to-point steps per start; converged (< 0.01 mm change) by ~15 on these shapes
ICP_STARTS = 6  # of the 24 axis-aligned starts, refine the best few: symmetric shapes repeat the same optimum
TRUTH_SAMPLE_SEED = 0  # seeded sampling: the same mesh gives the same numbers


@dataclass(frozen=True)
class SurfaceDistance:
    chamfer_mm: float  # mean of (mean nearest distance estimate->truth, mean nearest distance truth->estimate)
    fscore_tight: float  # at FSCORE_TIGHT_MM
    fscore_loose: float  # at FSCORE_LOOSE_MM

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def sample_surface(mesh: trimesh.Trimesh, n: int = SURFACE_SAMPLES, seed: int = TRUTH_SAMPLE_SEED) -> np.ndarray:
    pts, _ = trimesh.sample.sample_surface(mesh, n, seed=seed)
    return np.asarray(pts, dtype=np.float64)


def truth_dims_m(mesh: trimesh.Trimesh) -> tuple[float, float, float]:
    """The mesh's tightest oriented box, sides sorted largest first."""
    ext = np.sort(np.asarray(mesh.bounding_box_oriented.primitive.extents, dtype=np.float64))[::-1]
    return float(ext[0]), float(ext[1]), float(ext[2])


def dimension_errors_mm(est_dims_m, truth_dims_m_) -> tuple[float, float, float]:
    e = np.sort(np.asarray(est_dims_m, dtype=np.float64))[::-1]
    t = np.sort(np.asarray(truth_dims_m_, dtype=np.float64))[::-1]
    d = np.abs(e - t) * 1000.0
    return float(d[0]), float(d[1]), float(d[2])


def truth_estimate(mesh: trimesh.Trimesh) -> ItemEstimate:
    """The cylinder / box fit on the truth mesh's whole surface (its box axes offered as candidate directions)."""
    axes = np.asarray(mesh.bounding_box_oriented.primitive.transform)[:3, :3].T
    return estimate_item(sample_surface(mesh), extra_axes=axes, full_surface=True)


def truth_shape(mesh: trimesh.Trimesh) -> ShapeClass:
    return truth_estimate(mesh).shape_class


def primitive_mesh(fit: PrimitiveFit) -> trimesh.Trimesh:
    """The fitted primitive as a mesh in the camera frame."""
    if fit.kind == "cylinder":
        m = trimesh.creation.cylinder(radius=fit.size_m[0] / 2, height=fit.size_m[2], sections=48)
    else:
        m = trimesh.creation.box(extents=fit.size_m)
    m.apply_transform(fit.pose)
    return m


def _cube_rotations() -> list[np.ndarray]:
    out = []
    for perm in permutations(range(3)):
        for signs in product((1.0, -1.0), repeat=3):
            R = np.zeros((3, 3))
            for i, (p, s) in enumerate(zip(perm, signs)):
                R[i, p] = s
            if np.linalg.det(R) > 0:
                out.append(R)
    return out


_CUBE_ROTATIONS = _cube_rotations()


def _principal_frame(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = pts.mean(axis=0)
    F = np.linalg.svd(pts - c, full_matrices=False)[2].T
    if np.linalg.det(F) < 0:
        F[:, 2] *= -1
    return c, F


def _chamfer(a: np.ndarray, b: np.ndarray, tree_b: cKDTree) -> tuple[float, np.ndarray, np.ndarray]:
    d_ab = tree_b.query(a)[0]
    d_ba = cKDTree(a).query(b)[0]
    return 0.5 * (float(d_ab.mean()) + float(d_ba.mean())), d_ab, d_ba


def _kabsch(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    U, _, Vt = np.linalg.svd((src - cs).T @ (dst - cd))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cd - R @ cs


def surface_distance(est_pts: np.ndarray, truth_pts: np.ndarray, align: bool = True) -> SurfaceDistance:
    """Chamfer / F-score between two surface samples (metres). align=True first finds the best rigid motion of the
    estimate: 24 axis-aligned starts between the two principal frames, the best few refined by ICP. align=False
    compares them where they are (use when both are in the camera frame: pose error then counts too)."""
    est, truth = np.asarray(est_pts, dtype=np.float64), np.asarray(truth_pts, dtype=np.float64)
    tree = cKDTree(truth)
    if align:
        ce, Fe = _principal_frame(est)
        ct, Ft = _principal_frame(truth)
        starts = []
        for S in _CUBE_ROTATIONS:
            R = Ft @ S @ Fe.T
            moved = (est - ce) @ R.T + ct
            starts.append((_chamfer(moved, truth, tree)[0], moved))
        starts.sort(key=lambda s: s[0])
        best, best_c = None, np.inf
        for _, moved in starts[:ICP_STARTS]:
            for _ in range(ICP_ITERS):
                R, t = _kabsch(moved, truth[tree.query(moved)[1]])
                moved = moved @ R.T + t
            c = _chamfer(moved, truth, tree)[0]
            if c < best_c:
                best, best_c = moved, c
        est = best
    c, d_et, d_te = _chamfer(est, truth, tree)

    def f(tau_mm: float) -> float:
        p, r = float((d_et * 1000 < tau_mm).mean()), float((d_te * 1000 < tau_mm).mean())
        return 0.0 if p + r == 0 else 2 * p * r / (p + r)

    return SurfaceDistance(chamfer_mm=c * 1000.0, fscore_tight=f(FSCORE_TIGHT_MM), fscore_loose=f(FSCORE_LOOSE_MM))


def volume_ratios(est: trimesh.Trimesh, truth: trimesh.Trimesh) -> dict[str, float]:
    """estimate / truth for the convex-hull volume (works for meshes that are not watertight) and for the
    oriented-box volume."""
    return {"hull_volume_ratio": float(est.convex_hull.volume / truth.convex_hull.volume),
            "box_volume_ratio": float(np.prod(truth_dims_m(est)) / np.prod(truth_dims_m(truth)))}


def truth_solidity(mesh: trimesh.Trimesh) -> dict[str, float]:
    """How box-like and how convex the truth is: hull volume / box volume (1 for a box, pi/4 for a cylinder) and,
    when the mesh is watertight, volume / hull volume."""
    hull = mesh.convex_hull
    out = {"hull_over_box": float(hull.volume / np.prod(truth_dims_m(mesh)))}
    if mesh.is_watertight:
        out["volume_over_hull"] = float(abs(mesh.volume) / hull.volume)
    return out


def scale_to_dims(mesh: trimesh.Trimesh, dims_m) -> tuple[trimesh.Trimesh, float]:
    """A generated mesh has no real size: scale it uniformly so its sorted box sides match `dims_m` in the
    least-squares sense. Returns the scaled copy and the scale."""
    m = np.asarray(truth_dims_m(mesh))
    e = np.sort(np.asarray(dims_m, dtype=np.float64))[::-1]
    s = float((m @ e) / (m @ m))
    out = mesh.copy()
    out.apply_scale(s)
    return out, s
