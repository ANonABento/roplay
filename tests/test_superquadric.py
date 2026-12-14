"""The superquadric shape tier (sim/superquadric.py, eyes/superquadric.py): the item shape between the
primitives and the extruded points blob, carried through the eyes' hand-over, the twin, the finger fit
and the grip prior.

- geometry: the twin's mesh is convex, exactly its dims, on the surface;
- the fit from one view (mirror completion) on made-up points: an irregular rounded item becomes a
  superquadric near its true size, never smaller than what was seen; boxes and cans stay primitives;
- the format: old scene files load and dump as they were; a superquadric item builds and settles.
"""

import math

import numpy as np
import pytest

from roplay.perception.eyes.objects import fit_shape
from roplay.perception.eyes.physics import pose_std
from roplay.perception.eyes.superquadric import GROW_SLACK, fit_superquadric, mirror_complete
from roplay.sim.superquadric import inside_outside, item_frame, mesh, nearest_primitive, surface_points

EYE = np.array([0.0, 0.0, 1.45])  # roughly the head camera
TABLE = 0.76


def _seen(half, e1, e2, cx, cy, yaw, noise=0.0015, seed=0):
    """What one view sees of an upright superquadric standing on the table: the surface facing the eye."""
    rng = np.random.default_rng(seed)
    d = rng.uniform(-1, 1, (40000, 3)) * half  # random rays from the centre, onto the surface (F is homogeneous)
    s = d * inside_outside(d, half, e1, e2)[:, None] ** (-e1 / 2)
    c, sn = math.cos(yaw), math.sin(yaw)
    centre = np.array([cx, cy, TABLE + half[2]])
    w = np.c_[c * s[:, 0] - sn * s[:, 1], sn * s[:, 0] + c * s[:, 1], s[:, 2]] + centre
    nrm = s / np.maximum(np.asarray(half), 1e-9) ** 2  # rough outward normal (exact for an ellipsoid)
    nrm = np.c_[c * nrm[:, 0] - sn * nrm[:, 1], sn * nrm[:, 0] + c * nrm[:, 1], nrm[:, 2]]
    vis = (np.einsum("ij,ij->i", nrm, EYE - w) > 0) & (w[:, 2] > TABLE + 0.004)
    return w[vis] + rng.normal(0, noise, (int(vis.sum()), 3))


def test_mesh_is_convex_its_dims_and_on_the_surface():
    from scipy.spatial import ConvexHull

    for half, e1, e2 in (((0.04, 0.03, 0.02), 0.1, 0.1), ((0.03, 0.03, 0.06), 0.1, 1.0), ((0.06, 0.03, 0.025), 1.0, 1.0),
                         ((0.05, 0.04, 0.03), 0.5, 0.3)):
        v, f = mesh(half, e1, e2)
        assert np.allclose(v.min(0), -np.array(half), atol=1e-6) and np.allclose(v.max(0), half, atol=1e-6)
        eq = ConvexHull(v).equations
        assert np.abs((v @ eq[:, :3].T + eq[:, 3]).max(1)).max() < 1e-7  # every vertex on its hull: convex
        assert np.allclose(inside_outside(v, half, e1, e2), 1.0, atol=1e-6)
        # faces wound outward
        n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        assert (np.einsum("ij,ij->i", n, v[f[:, 0]]) > -1e-12).all()


def test_nearest_primitive_for_the_grip_prior():
    assert nearest_primitive((0.06, 0.06, 0.1), (0.3, 0.9)) == "cylinder"
    assert nearest_primitive((0.10, 0.06, 0.1), (0.3, 0.9)) == "box"  # oval: its long and short side differ
    assert nearest_primitive((0.06, 0.06, 0.1), (0.3, 0.2)) == "box"


def test_mirror_completion_is_the_half_turn_about_the_centre():
    p = np.array([[1.0, 0.0, 0.8], [1.0, 0.1, 0.9], [1.02, 0.05, 0.85]])
    q = mirror_complete(p, EYE, centre=np.array([1.05, 0.05]))
    assert np.allclose(q[3:, :2], [[1.1, 0.1], [1.1, 0.0], [1.08, 0.05]]) and np.allclose(q[3:, 2], p[:, 2])


@pytest.mark.parametrize("half,e1,e2,yaw", [((0.06, 0.035, 0.025), 0.5, 0.5, 0.4),  # a rounded block lying
                                             ((0.05, 0.04, 0.03), 0.8, 0.9, -0.7),  # an egg-ish lump
                                             ((0.07, 0.03, 0.02), 0.3, 0.6, 1.2)])  # a bar of soap
def test_irregular_item_is_a_superquadric_near_its_size_never_smaller(half, e1, e2, yaw):
    cx, cy = 0.75, -0.1
    p = _seen(half, e1, e2, cx, cy, yaw)
    f = fit_shape(p, TABLE, EYE)
    assert f["shape"] == "superquadric", f["fits"]
    assert f["rms"] > 0 and "roundness" in f
    true = np.array(sorted([2 * half[0], 2 * half[1]]))
    got = np.array(sorted(f["extents"][:2]))
    assert (got > true - 0.008).all() and (got < true * 1.35 + 0.01).all(), (got, true)
    assert math.hypot(f["pose"][0] - cx, f["pose"][1] - cy) < 0.015
    # never smaller than the seen points: every one (but the trim) in the twin's mesh, to the depth noise
    from scipy.spatial import ConvexHull

    v, _ = mesh(np.array(f["extents"]) / 2, *f["roundness"])
    eq = ConvexHull(v).equations
    loc = item_frame(p, f["pose"][:3], f["pose"][3])
    loc = loc[np.abs(loc[:, 2]) < f["extents"][2] / 2 + GROW_SLACK]  # above the top face: noise (as for a box)
    out = (loc @ eq[:, :3].T + eq[:, 3]).max(1)
    assert np.percentile(out, 99) <= GROW_SLACK + 1e-4


def test_box_and_can_stay_primitives():
    p = _seen((0.037, 0.037, 0.0365), 0.1, 0.1, 0.7, 0.05, 0.3)
    assert fit_shape(p, TABLE, EYE)["shape"] == "box"
    p = _seen((0.033, 0.033, 0.061), 0.1, 1.0, 0.8, -0.1, 0.0)
    assert fit_shape(p, TABLE, EYE)["shape"] == "cylinder"


def test_fit_says_none_for_too_little():
    assert fit_superquadric(np.zeros((5, 3)) + [0.8, 0, TABLE + 0.01], TABLE, 0.02, EYE) is None


def test_pose_spread_between_box_and_blob():
    b, s, p = pose_std("box", 0.002), pose_std("superquadric", 0.002), pose_std("points", 0.0)
    assert b[0] <= s[0] < p[0] and b[1] < s[1] < p[1]  # (xy: as a box's on the 12-11 mat, n 12)


def test_old_scene_files_dump_unchanged_and_roundness_required():
    import yaml

    from roplay.sim.tabletop import ItemMeas, load

    for path in ("data/robot/a1/cube_1205/scene.yaml", "data/robot/a1/cube_left_1305/scene_mirror_1446.yaml"):
        raw = yaml.safe_load(open(path))
        d = load(path).model_dump()
        assert [set(i) - set(r) for i, r in zip(d["items"], raw["items"])] == [set()] * len(raw["items"])
    with pytest.raises(ValueError):
        ItemMeas(name="x", kind="thing", shape="superquadric", dims=[0.1, 0.05, 0.04], x=0.6, y=0.0)
    it = ItemMeas(name="x", kind="thing", shape="superquadric", dims=[0.1, 0.05, 0.04], roundness=[0.5, 0.5], x=0.6, y=0.0)
    assert ItemMeas.model_validate(it.model_dump()).roundness == [0.5, 0.5]


def test_item_points_follow_the_superquadric():
    from roplay.motion.fingers import item_points

    c = np.array([0.5, 0.1, 0.2])
    pts = item_points(c, (0.10, 0.06, 0.04), 0.0, roundness=(0.5, 0.8))
    assert np.allclose(pts.min(0), c - [0.05, 0.03, 0.02], atol=1e-6) and np.allclose(pts.max(0), c + [0.05, 0.03, 0.02], atol=1e-6)
    turned = item_points(c, (0.10, 0.06, 0.04), math.pi / 2, roundness=(0.5, 0.8))
    assert np.ptp(turned[:, 1]) == pytest.approx(0.10, abs=1e-6)
    box = item_points(c, (0.10, 0.06, 0.04), 0.0)
    assert len(box) and np.ptp(box[:, 0]) == pytest.approx(0.10, abs=1e-6)  # the box as before


def test_superquadric_item_builds_and_settles_in_the_twin():
    mujoco = pytest.importorskip("mujoco")
    from roplay.sim.g2_model import G2_SRC

    if not G2_SRC.exists():
        pytest.skip("third_party/genie_sim_robot_model not cloned")
    from roplay.sim.scene import build_scene
    from roplay.sim.tabletop import ItemMeas, load, to_scene

    meas = load("data/robot/a1/cube_1205/scene.yaml")
    it = meas.items[0]
    meas.items.append(ItemMeas(name="sq_0", kind="thing", shape="superquadric", dims=[0.12, 0.07, 0.05],
                               roundness=[0.4, 0.7], x=it.x, y=it.y + 0.15, yaw=0.3))
    m, d = build_scene(to_scene(meas))
    b = m.body("sq_0").id
    g = [k for k in range(m.ngeom) if m.geom_bodyid[k] == b]
    assert len(g) == 1 and m.geom_type[g[0]] == mujoco.mjtGeom.mjGEOM_MESH
    z0 = float(d.body("sq_0").xpos[2])
    for _ in range(500):
        mujoco.mj_step(m, d)
    assert abs(float(d.body("sq_0").xpos[2]) - (meas.table.height + 0.025)) < 0.003 and abs(float(d.body("sq_0").xpos[2]) - z0) < 0.003


def test_criterion_keeps_a_primitive_that_is_one_and_needs_a_clear_gain():
    from roplay.perception.eyes.objects import SQ_GAIN, choose_superquadric

    sq = dict(fit_rms=0.002, roundness=(0.6, 0.4))
    assert choose_superquadric(sq, None, 0.007)  # nothing else fits
    assert not choose_superquadric(dict(sq, fit_rms=0.008), None, 0.007)  # over the limit: the blob stays
    assert choose_superquadric(sq, 0.002 / SQ_GAIN + 1e-4, 0.007)  # clearly better than the box
    assert not choose_superquadric(sq, 0.0022, 0.007)  # about as good: the primitive stays
    assert not choose_superquadric(dict(sq, roundness=(0.1, 0.1)), 0.004, 0.007)  # it is a box
    assert not choose_superquadric(dict(sq, roundness=(0.3, 0.95)), 0.004, 0.007)  # it is a can (soft edges)
