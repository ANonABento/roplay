"""roplay.factory.assets on synthetic shapes of known size: a cylinder, a box and a mug are ray-cast into a depth
image from a head-height camera looking down at a table, and must come back within tolerance."""

from __future__ import annotations

import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")
pytest.importorskip("rtree")

from roplay.factory.assets import metrics as M  # noqa: E402
from roplay.factory.assets import shape as S  # noqa: E402

W, H, FOCAL = 200, 160, 300.0  # a small image keeps the pure-python ray cast to a few seconds
K = (FOCAL, FOCAL, (W - 1) / 2, (H - 1) / 2)
CAM_DISTANCE_M, CAM_DOWN_DEG = 0.45, 40.0  # glasses looking down at a table at arm's length
LOOK_AT = np.array([0.0, 0.0, 0.06])  # mid-height of a hand-sized item, so the whole item is in the image
SIZE_TOL_MM = 4.5  # clean synthetic depth: the outline's last 3 px (~1.5 mm each here) have only a guessed depth
NOISE_M = 0.001
NOISY_TOL_MM = 5.5  # with 1 mm depth noise on top


def _camera_from_world() -> np.ndarray:
    """Camera at CAM_DISTANCE_M from LOOK_AT, CAM_DOWN_DEG above the table (world z up), looking at LOOK_AT.
    Camera axes: x right, y down, z forward."""
    a = np.deg2rad(CAM_DOWN_DEG)
    pos = LOOK_AT + CAM_DISTANCE_M * np.array([0.0, -np.cos(a), np.sin(a)])
    z = (LOOK_AT - pos) / CAM_DISTANCE_M
    x = np.cross(z, np.array([0.0, 0.0, 1.0]))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])  # rows: camera axes in world
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, -R @ pos
    return T


def render(item: trimesh.Trimesh, with_table: bool = True, noise_m: float = 0.0, seed: int = 0):
    """Ray-cast the item (standing on z = 0, world frame) and a table into (points_map, mask)."""
    Tcw = _camera_from_world()
    item_c = item.copy()
    item_c.apply_transform(Tcw)
    meshes = [item_c]
    if with_table:
        table = trimesh.creation.box(extents=(1.2, 1.2, 0.02))
        table.apply_translation((0, 0, -0.01))
        table.apply_transform(Tcw)
        meshes.append(table)
    scene = trimesh.util.concatenate(meshes)
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    dirs = np.stack([(u - K[2]) / K[0], (v - K[3]) / K[1], np.ones_like(u, dtype=float)], axis=-1).reshape(-1, 3)
    loc, ray, tri = scene.ray.intersects_location(np.zeros_like(dirs), dirs, multiple_hits=True)
    order = np.argsort(-loc[:, 2])  # farthest first, so the nearest hit of each ray is written last
    depth = np.zeros(W * H)
    depth[ray[order]] = loc[order, 2]
    is_item = np.zeros(W * H, dtype=bool)
    is_item[ray[order]] = tri[order] < len(item_c.faces)
    depth = depth.reshape(H, W)
    if noise_m:
        depth = depth + np.random.default_rng(seed).normal(0, noise_m, depth.shape) * (depth > 0)
    return S.depth_to_points(depth, K), is_item.reshape(H, W)


def standing(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    m = mesh.copy()
    m.apply_translation((0, 0, -m.bounds[0, 2]))
    return m


def can(d=0.066, h=0.122) -> trimesh.Trimesh:
    return standing(trimesh.creation.cylinder(radius=d / 2, height=h, sections=64))


def carton(x=0.06, y=0.09, z=0.15, yaw_deg=25.0) -> trimesh.Trimesh:
    m = trimesh.creation.box(extents=(x, y, z))
    m.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(yaw_deg), (0, 0, 1)))
    return standing(m)


def mug(d=0.08, h=0.095, handle_out=0.03) -> trimesh.Trimesh:
    """A cylinder body with a ring handle sticking out `handle_out` to the camera's right."""
    body = trimesh.creation.cylinder(radius=d / 2, height=h, sections=64)
    ring_r, tube_r = 0.025, 0.005
    handle = trimesh.creation.torus(major_radius=ring_r, minor_radius=tube_r)
    handle.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (1, 0, 0)))  # ring in the x-z plane
    handle.apply_translation((d / 2 + handle_out - ring_r - tube_r, 0, 0))
    return standing(trimesh.util.concatenate([body, handle]))


def test_depth_to_points_roundtrip():
    depth = np.full((H, W), 0.5)
    depth[0, 0] = 0.0
    pts = S.depth_to_points(depth, K)
    assert np.isnan(pts[0, 0]).all()
    assert pts[H // 2, W // 2] == pytest.approx([0.5 * (W // 2 - K[2]) / FOCAL, 0.5 * (H // 2 - K[3]) / FOCAL, 0.5])


def test_distance_functions():
    p = np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.0, 0.07], [0.02, 0.0, 0.0]])
    d = S.closed_cylinder_distance(p, radius=0.03, z_lo=-0.05, z_hi=0.05)
    assert d == pytest.approx([0.03, 0.02, 0.02, 0.01])
    b = S.box_distance(np.array([[0.0, 0.0, 0.0], [0.03, 0.0, 0.0], [0.0, 0.009, 0.0]]), -np.array([0.01, 0.01, 0.01]),
                       np.array([0.01, 0.01, 0.01]))
    assert b == pytest.approx([0.01, 0.02, 0.001])


def test_support_plane_found_and_item_resting():
    pts, mask = render(can(), noise_m=NOISE_M)
    plane = S.fit_support_plane(pts, mask)
    assert plane is not None and plane.inlier_fraction > 0.9
    cam_height = LOOK_AT[2] + CAM_DISTANCE_M * np.sin(np.deg2rad(CAM_DOWN_DEG))
    assert plane.d == pytest.approx(cam_height, abs=0.003)
    assert S.estimate_from_frame(pts, mask).resting


@pytest.mark.parametrize("noise_m,tol_mm", [(0.0, SIZE_TOL_MM), (NOISE_M, NOISY_TOL_MM)])
def test_cylinder_on_table_comes_back(noise_m, tol_mm):
    truth = can()
    pts, mask = render(truth, noise_m=noise_m)
    est = S.estimate_from_frame(pts, mask)
    assert est.shape_class == "round"
    assert max(M.dimension_errors_mm(est.dims_m, M.truth_dims_m(truth))) < tol_mm
    assert est.cylinder.residual_m < 0.002


@pytest.mark.parametrize("noise_m,tol_mm", [(0.0, SIZE_TOL_MM), (NOISE_M, NOISY_TOL_MM)])
def test_box_on_table_comes_back(noise_m, tol_mm):
    truth = carton()
    pts, mask = render(truth, noise_m=noise_m)
    est = S.estimate_from_frame(pts, mask)
    assert est.shape_class == "boxy"
    assert max(M.dimension_errors_mm(est.dims_m, M.truth_dims_m(truth))) < tol_mm


def test_cylinder_held_in_air_diameter_from_the_fit():
    """No table: the far half is unseen, so the diameter must come from the cylinder fit, not from the points."""
    truth = can()
    pts, mask = render(truth, with_table=False)
    est = S.estimate_from_frame(pts, mask)
    assert est.shape_class == "round" and not est.resting
    assert max(M.dimension_errors_mm(est.dims_m, M.truth_dims_m(truth))) < SIZE_TOL_MM


def test_mug_keeps_its_handle_in_the_size():
    truth = mug()
    pts, mask = render(truth)
    est = S.estimate_from_frame(pts, mask)
    t = M.truth_dims_m(truth)
    assert t[0] > 0.098 and t[2] == pytest.approx(0.08, abs=0.001)  # the handle adds to the 95 x 80 x 80 mm body
    assert max(M.dimension_errors_mm(est.dims_m, t)) < 2 * SIZE_TOL_MM  # the thin handle is ~5 px wide here
    assert est.cylinder.size_m[0] == pytest.approx(0.08, abs=0.004)  # the body's diameter, handle ignored


def test_truth_classes():
    assert M.truth_shape(can()) == "round"
    assert M.truth_shape(carton()) == "boxy"
    spiky = trimesh.util.concatenate([trimesh.creation.box(extents=(0.1, 0.02, 0.02)),
                                      trimesh.creation.box(extents=(0.02, 0.1, 0.02)),
                                      trimesh.creation.box(extents=(0.02, 0.02, 0.1))])
    assert M.truth_shape(spiky) == "irregular"


def test_surface_distance_identity_and_offset():
    a = M.sample_surface(can(), seed=1)
    moved = can()
    moved.apply_transform(trimesh.transformations.rotation_matrix(1.1, (0.3, 1.0, 0.2), point=(0.01, 0.02, 0.03)))
    moved.apply_translation((0.2, -0.1, 0.4))
    sd = M.surface_distance(M.sample_surface(moved, seed=2), a)
    assert sd.chamfer_mm < 2.5 and sd.fscore_tight > 0.97  # two independent 4000-point samples are ~2 mm apart
    fat = M.surface_distance(M.sample_surface(can(d=0.086), seed=2), a)  # 10 mm more radius
    assert 5.0 < fat.chamfer_mm < 12.0 and fat.fscore_tight < 0.5
    unaligned = M.surface_distance(M.sample_surface(moved, seed=2), a, align=False)
    assert unaligned.chamfer_mm > 100.0


def test_volume_ratios_and_scaling():
    truth, half = can(), can()
    half.apply_scale(0.5)
    r = M.volume_ratios(half, truth)
    assert r["hull_volume_ratio"] == pytest.approx(0.125, rel=0.01)
    back, s = M.scale_to_dims(half, M.truth_dims_m(truth))
    assert s == pytest.approx(2.0, rel=1e-3)
    assert M.dimension_errors_mm(M.truth_dims_m(back), M.truth_dims_m(truth)) == pytest.approx((0, 0, 0), abs=0.1)
    assert M.truth_solidity(truth)["hull_over_box"] == pytest.approx(np.pi / 4, rel=0.02)
    assert M.truth_solidity(carton())["hull_over_box"] == pytest.approx(1.0, rel=0.01)


def test_primitive_mesh_matches_fit():
    pts, mask = render(can())
    est = S.estimate_from_frame(pts, mask)
    prim = M.primitive_mesh(est.primitive)
    assert M.truth_dims_m(prim) == pytest.approx(est.primitive.dims_m, abs=0.001)
    truth_cam = can()
    truth_cam.apply_transform(_camera_from_world())
    in_place = M.surface_distance(M.sample_surface(prim), M.sample_surface(truth_cam), align=False)
    assert in_place.chamfer_mm < 4.0  # same place in the camera frame, not just the same shape


def test_too_few_points_raises():
    with pytest.raises(ValueError):
        S.estimate_item(np.zeros((10, 3)))


def test_depth_edges_flag_a_jump_not_a_slope():
    depth = np.full((40, 60), 0.5)
    depth[:, 30:] = 0.9  # a jump between two surfaces
    depth += np.linspace(0, 0.05, 60)[None, :]  # on a gentle slope (about 45 deg at this pixel size)
    edges = S.depth_edges(S.depth_to_points(depth, K))
    assert edges[:, 29:31].all() and not edges[:, :28].any() and not edges[:, 32:].any()


def test_bleeding_depth_does_not_inflate_the_item():
    """A depth model smears the item's outline into the background. With a wall 0.5 m behind a can held in the
    air and the depth blurred, the smear must not be taken for the item: a light blur (1 px) still gives the size;
    a heavy one (2 px on a 44 px wide can) rounds the can off, so it may come out smaller but never larger."""
    from scipy import ndimage

    truth = can()
    t = np.array(M.truth_dims_m(truth))
    pts, mask = render(truth, with_table=False)
    depth = np.where(np.isfinite(pts[..., 2]), pts[..., 2], pts[mask][:, 2].mean() + 0.5)  # wall where nothing was hit
    light = S.estimate_from_frame(S.depth_to_points(ndimage.gaussian_filter(depth, sigma=1.0), K), mask)
    assert max(M.dimension_errors_mm(light.dims_m, t)) < 6.0
    heavy = S.estimate_from_frame(S.depth_to_points(ndimage.gaussian_filter(depth, sigma=2.0), K), mask)
    assert (np.array(heavy.dims_m) < t + 0.003).all()
    raw = ndimage.gaussian_filter(depth, sigma=2.0)[mask]  # what taking every masked pixel at face value would give
    assert raw.max() - raw.min() > 0.2


def test_background_showing_through_the_mask_is_dropped():
    """A sloppy mask that also covers a patch of wall 0.6 m behind the can: the patch is a separate piece at a
    depth the can cannot reach, so the size stays the can's."""
    truth = can()
    pts, mask = render(truth, with_table=False)
    depth = np.where(np.isfinite(pts[..., 2]), pts[..., 2], pts[mask][:, 2].mean() + 0.6)
    ys, xs = np.nonzero(mask)
    sloppy = mask.copy()
    sloppy[ys.min():ys.min() + 12, xs.max() + 4:xs.max() + 16] = True  # 12 x 12 px of wall beside the can's top
    est = S.estimate_from_frame(S.depth_to_points(depth, K), sloppy)
    assert max(M.dimension_errors_mm(est.dims_m, M.truth_dims_m(truth))) < 25.0  # the patch widens the outline only
    assert est.cylinder.size_m[0] == pytest.approx(0.066, abs=0.003)  # and the fit itself is untouched


def test_too_small_in_the_image_is_an_error_not_a_guess():
    pts, mask = render(can())
    tiny = np.zeros_like(mask)
    ys, xs = np.nonzero(mask)
    tiny[ys.min():ys.min() + 6, xs.min():xs.min() + 6] = True
    with pytest.raises(ValueError):
        S.estimate_from_frame(pts, tiny & mask)
