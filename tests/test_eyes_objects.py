"""Object layer (docs/vision_plan.md steps 3-5): masks lifted into the scene, shapes, find(phrase),
the hand-over to the rehearsal.

- shapes and the hollow check on made-up points (exact answers);
- the twin: random tables, masks from the region's own points (no model), every item found with
  the right shape, place and size, and the hand-over builds the rehearsal's scene;
- real looks with SAM 3 (MLX; skipped without mlx-vlm): "red can" against the tape, the bin.
"""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
from roplay.sim.g2_model import G2_SRC  # noqa: E402

pytestmark = pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")

from roplay.perception.eyes.objects import SeenObject, find, fit_shape, hollow, look_objects, to_tabletop  # noqa: E402
from roplay.perception.eyes.scene import build_scene, load_head_frames  # noqa: E402
from roplay.perception.eyes.segment import ProjectionSegmenter  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data" / "robot"
EYE = np.array([0.0, 0.0, 1.45])  # roughly the head camera
TABLE = 0.76
RNG = np.random.default_rng(0)


def _cyl_front(cx, cy, r, h, noise=0.003, n=600):
    """What one view sees of an upright cylinder: the half facing the eye, plus its top rim."""
    view = math.atan2(cy - EYE[1], cx - EYE[0]) + math.pi
    a = view + RNG.uniform(-math.pi / 2, math.pi / 2, n)
    z = TABLE + RNG.uniform(0.005, h, n)
    p = np.c_[cx + r * np.cos(a), cy + r * np.sin(a), z]
    return p + RNG.normal(0, noise, p.shape)


def _box_seen(cx, cy, sx, sy, h, yaw, noise=0.002, n=900):
    """Top face + the two faces toward the eye."""
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    top = np.c_[RNG.uniform(-sx / 2, sx / 2, n), RNG.uniform(-sy / 2, sy / 2, n)]
    pts = [np.c_[top @ R.T + [cx, cy], np.full(n, TABLE + h)]]
    for ax, sgn in ((0, -1), (1, -1 if cy > 0 else 1)):
        u = RNG.uniform(-0.5, 0.5, n)
        face = np.zeros((n, 2))
        face[:, ax] = sgn * (sx if ax == 0 else sy) / 2
        face[:, 1 - ax] = u * (sy if ax == 0 else sx)
        pts.append(np.c_[face @ R.T + [cx, cy], TABLE + RNG.uniform(0.005, h, n)])
    p = np.concatenate(pts)
    return p + RNG.normal(0, noise, p.shape)


def test_cylinder_from_its_front_half():
    for cx, cy, r, h in ((0.85, -0.05, 0.033, 0.122), (1.1, 0.2, 0.04, 0.095), (0.7, -0.25, 0.02, 0.2)):
        f = fit_shape(_cyl_front(cx, cy, r, h), TABLE, EYE)
        assert f["shape"] == "cylinder", f
        assert math.hypot(f["pose"][0] - cx, f["pose"][1] - cy) < 0.006
        assert f["extents"][0] / 2 == pytest.approx(r, abs=0.004)
        assert f["extents"][2] == pytest.approx(h, abs=0.006)


def test_box_from_top_and_two_faces():
    for cx, cy, sx, sy, h, yaw in ((0.9, 0.1, 0.055, 0.055, 0.055, 0.3), (1.0, -0.2, 0.10, 0.06, 0.04, -0.5)):
        f = fit_shape(_box_seen(cx, cy, sx, sy, h, yaw), TABLE, EYE)
        assert f["shape"] == "box", f
        assert math.hypot(f["pose"][0] - cx, f["pose"][1] - cy) < 0.008
        assert sorted(f["extents"][:2]) == pytest.approx(sorted((sx, sy)), abs=0.008)


def test_odd_shape_stays_points_and_reaches_the_table():
    a = RNG.uniform(0, 2 * math.pi, 800)  # a lumpy thing: a torus-ish ring lying flat, with a spike
    p = np.c_[0.9 + 0.05 * np.cos(a), 0.05 * np.sin(a), TABLE + 0.03 + 0.01 * np.sin(5 * a)]
    p = np.r_[p, np.c_[np.full(100, 0.9), np.zeros(100), TABLE + np.linspace(0.02, 0.15, 100)]]
    f = fit_shape(p, TABLE, EYE)
    assert f["shape"] == "points"
    assert f["hull"] is not None and f["hull"][:, 2].min() == pytest.approx(TABLE)


def test_hollow_bin_vs_solid_cube():
    def obj(p):
        return SeenObject("o", p, np.zeros((2, 2), bool), [], "points", (0, 0, 0, 0),
                          tuple(np.ptp(p, axis=0)), 0, 1, TABLE)

    # an open bin from above: four walls 11 cm, its floor 1 cm up
    walls = []
    for x in np.linspace(-0.18, 0.18, 40):
        for z in np.linspace(0.01, 0.11, 10):
            walls += [(1.0 + x, -0.125, TABLE + z), (1.0 + x, 0.125, TABLE + z)]
    for y in np.linspace(-0.125, 0.125, 30):
        for z in np.linspace(0.01, 0.11, 10):
            walls += [(0.82, y, TABLE + z), (1.18, y, TABLE + z)]
    floor = np.c_[RNG.uniform(0.84, 1.16, 400), RNG.uniform(-0.11, 0.11, 400), np.full(400, TABLE + 0.01)]
    assert hollow(obj(np.r_[np.array(walls), floor]))
    assert not hollow(obj(_box_seen(1.0, 0.0, 0.1, 0.1, 0.1, 0.0)))


def test_find_geometry_words_and_ties_without_a_model():
    class NoText:
        def text(self, enc, phrase, threshold=0.3):
            return []

    def o(oid, x, y, h, w=0.06):
        return SeenObject(oid, np.zeros((1, 3)), np.zeros((2, 2), bool), [], "cylinder", (x, y, TABLE + h / 2, 0),
                          (w, w, h), 0.0, 1.0, TABLE)

    from roplay.perception.eyes.objects import ObjectView

    ov = ObjectView(scene=None, objects=[o("a", 0.8, 0.1, 0.12), o("b", 0.9, -0.1, 0.20), o("c", 0.7, 0.0, 0.05),
                                         o("wide", 1.0, 0.3, 0.30, w=0.4)], enc=None, unexplained=[])
    assert [h.oid for h in find(ov, NoText(), "the tallest one")] == ["b"]  # "wide" is too wide to hold
    assert [h.oid for h in find(ov, NoText(), "the smallest one")] == ["c"]
    assert [h.oid for h in find(ov, NoText(), "the leftmost one")] == ["a"]
    ov.objects.append(o("b2", 0.95, 0.0, 0.20))
    assert {h.oid for h in find(ov, NoText(), "the tallest one")} == {"b", "b2"}  # a tie: ask
    assert find(ov, NoText(), "the one left of the cup")[0].oid == ""  # relations: the VLM's job


# --- twin ----------------------------------------------------------------------------------------------
def _twin(seed):
    from test_eyes_scene import _twin_look

    return _twin_look(seed)


@pytest.mark.parametrize("seed", range(6))
def test_twin_items_found_with_shape_place_and_size(seed):
    meas, frames = _twin(seed)
    view = build_scene(frames)
    ov = look_objects(view, ProjectionSegmenter(view), bin_words=())
    for it in meas.items:
        near = [o for o in ov.objects if math.hypot(o.pose[0] - it.x, o.pose[1] - it.y) < 0.03]
        assert near, (it.name, it.x, it.y, [(o.oid, o.pose[:2]) for o in ov.objects])
        o = near[0]
        h = it.dims[1] if it.shape == "cylinder" else it.dims[2]
        assert o.extents[2] == pytest.approx(h, abs=0.012), (it.name, o.extents)
        if o.shape == "cylinder":
            assert math.hypot(o.pose[0] - it.x, o.pose[1] - it.y) < 0.012, (it.name, o.pose)
        if it.shape == "cylinder" and o.shape == "cylinder":
            assert o.extents[0] / 2 == pytest.approx(it.dims[0], abs=0.008), (it.name, o.extents)
    # the hand-over: the rehearsal's scene builds from what was seen
    from roplay.sim.scene import build_scene as build_mj
    from roplay.sim.tabletop import to_scene

    tm = to_tabletop(ov)
    assert tm.table.height == pytest.approx(meas.table.height, abs=0.01)
    if view.work_surface.near_edge_seen:
        assert tm.table.near_x == pytest.approx(meas.table.near_x, abs=0.015)
    else:  # the edge is out of view: the hand-over assumes the table may reach the robot
        assert tm.table.near_x <= meas.table.near_x
    build_mj(to_scene(tm))


# --- real looks, SAM 3 on the Mac ---------------------------------------------------------------------------
needs_mlx = pytest.mark.skipif(importlib.util.find_spec("mlx_vlm") is None, reason="mlx-vlm not installed (eyes venv)")


@pytest.fixture(scope="module")
def sam3():
    from roplay.perception.eyes.segment import MlxSam3

    return MlxSam3()


@needs_mlx
@pytest.mark.parametrize("look,tape", [("snap_1130", 0.08), ("snap_1130_d30", 0.30), ("snap_1130_d50", 0.50)])
def test_real_red_can_by_name_against_tape(sam3, look, tape):
    view = build_scene(load_head_frames(DATA / look))
    ov = look_objects(view, sam3, bin_words=())
    hits = find(ov, sam3, "red can")
    assert len(hits) == 1 and hits[0].score > 0.8
    o = ov.get(hits[0].oid)
    assert o.shape == "cylinder"
    front = o.pose[0] - o.extents[0] / 2 - view.work_surface.near_x
    assert front == pytest.approx(tape, abs=0.01)
    assert o.extents[0] == pytest.approx(0.066, abs=0.008)
    assert o.extents[2] == pytest.approx(0.122, abs=0.01)


@needs_mlx
def test_real_bin_found_by_name_and_shape(sam3):
    view = build_scene(load_head_frames(DATA / "a1" / "live2"))
    ov = look_objects(view, sam3)
    b = ov.bin
    assert b is not None
    assert (b.pose[0], b.pose[1]) == pytest.approx((1.05, -0.35), abs=0.03)  # see_table's measure of it
    assert sorted(b.extents[:2]) == pytest.approx(sorted((0.36, 0.25)), abs=0.04)
    tm = to_tabletop(ov)
    assert tm.bin.size[0] > 0.2 and abs(tm.bin.z - view.work_surface.height) < 1e-6
