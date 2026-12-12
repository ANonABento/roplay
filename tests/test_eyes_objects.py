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

from roplay.perception.eyes.objects import (BOX_EDGE_PX, EDGE_PX, SeenObject, _cloud_uv, _depth_fx, _top_face, _top_outline,  # noqa: E402
                                           find, fit_shape, hollow, lift, look_objects, to_tabletop)
from roplay.perception.eyes.scene import build_scene, load_head_frames  # noqa: E402
from roplay.perception.eyes.segment import ProjectionSegmenter  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data" / "robot"
EYE = np.array([0.0, 0.0, 1.45])  # roughly the head camera
TABLE = 0.76
RNG = np.random.default_rng(0)


def _cyl_front(cx, cy, r, h, noise=0.003, n=600):
    """What one view sees of an upright cylinder: the half facing the eye, plus its top rim. Depth's noise is along
    its rays (range); across them a point is a pixel, so the silhouette's edge stays sharp (0.5 mm)."""
    view = math.atan2(cy - EYE[1], cx - EYE[0]) + math.pi
    a = view + RNG.uniform(-math.pi / 2, math.pi / 2, n)
    z = TABLE + RNG.uniform(0.005, h, n)
    p = np.c_[cx + r * np.cos(a), cy + r * np.sin(a), z]
    ray = p - EYE
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    return p + RNG.normal(0, noise, (len(p), 1)) * ray + RNG.normal(0, 0.0005, p.shape)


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


def test_a_can_whose_top_reads_as_a_rectangle_is_still_a_cylinder(monkeypatch):
    """The top outline's call is marginal on a shiny or sparse top (12-09: blue / gold cans were boxes in half their
    frames): a rectangle top no longer rules the cylinder out when the side fits a circle far better than the box
    fits. A cube under the same call stays a box."""
    from roplay.perception.eyes import objects as O

    monkeypatch.setattr(O, "_top_outline", lambda T, cell=0.005: ("box", 0.0))
    cx, cy, r, h = 0.95, -0.25, 0.033, 0.122
    a, rr = RNG.uniform(0, 2 * math.pi, 200), r * np.sqrt(RNG.uniform(0, 1, 200))
    top = np.c_[cx + rr * np.cos(a), cy + rr * np.sin(a), np.full(200, TABLE + h)] + RNG.normal(0, 0.002, (200, 3))
    f = fit_shape(np.r_[_cyl_front(cx, cy, r, h), top], TABLE, EYE)
    assert f["shape"] == "cylinder" and f["extents"][0] / 2 == pytest.approx(r, abs=0.005), f
    for yaw in (0.0, 0.4, 0.785):
        f = fit_shape(_box_seen(0.9, -0.1, 0.073, 0.073, 0.073, yaw), TABLE, EYE)
        assert f["shape"] == "box", (yaw, f)


def test_box_from_top_and_two_faces():
    for cx, cy, sx, sy, h, yaw in ((0.9, 0.1, 0.055, 0.055, 0.055, 0.3), (1.0, -0.2, 0.10, 0.06, 0.04, -0.5)):
        f = fit_shape(_box_seen(cx, cy, sx, sy, h, yaw), TABLE, EYE)
        assert f["shape"] == "box", f
        assert math.hypot(f["pose"][0] - cx, f["pose"][1] - cy) < 0.008
        assert sorted(f["extents"][:2]) == pytest.approx(sorted((sx, sy)), abs=0.008)


def _top_seen(kind, cx, cy, size, h, yaw=0.0, noise=0.003, n=600):
    """An item as the head sees it: its top (a disc or a square) + the side facing the eye."""
    if kind == "can":
        r = size / 2
        rr, t = r * np.sqrt(RNG.uniform(0, 1, n // 2)), RNG.uniform(0, 2 * math.pi, n // 2)
        top = np.c_[cx + rr * np.cos(t), cy + rr * np.sin(t), np.full(n // 2, TABLE + h)]
        return np.r_[_cyl_front(cx, cy, r, h, noise, n), top + RNG.normal(0, noise, top.shape)]
    return _box_seen(cx, cy, size, size, h, yaw, noise, n)


def test_top_outline_disc_square_and_rim():
    def disc(r, n=400):
        rr, t = r * np.sqrt(RNG.uniform(0, 1, n)), RNG.uniform(0, 2 * math.pi, n)
        return np.c_[0.8 + rr * np.cos(t), rr * np.sin(t)] + RNG.normal(0, 0.002, (n, 2))

    def square(s, yaw, n=400):
        c, si = math.cos(yaw), math.sin(yaw)
        return RNG.uniform(-s / 2, s / 2, (n, 2)) @ np.array([[c, si], [-si, c]]) + [0.8, 0.0] + RNG.normal(0, 0.002, (n, 2))

    for r in (0.025, 0.033, 0.045):
        assert _top_outline(disc(r))[0] == "round"
    for s, yaw in ((0.055, 0.0), (0.075, 0.6), (0.06, -0.3)):
        assert _top_outline(square(s, yaw))[0] == "box"
    a = RNG.uniform(math.pi / 2, 3 * math.pi / 2, 200)  # a can's front rim, its lid not seen: no face
    assert _top_outline(np.c_[0.8 + 0.033 * np.cos(a), 0.033 * np.sin(a)])[0] is None


def test_height_is_the_top_face_not_the_noise_above_it():
    """The 98th percentile rode the depth noise over a flat top (+5 mm on a 7.5 cm cube, +3 on cans)."""
    for kind, size, h in (("can", 0.066, 0.122), ("cube", 0.075, 0.075), ("cube", 0.057, 0.057)):
        p = _top_seen(kind, 0.75, -0.1, size, h, yaw=0.4)
        top, _ = _top_face(p, TABLE)
        assert top == pytest.approx(h, abs=0.0035), (kind, top)
        f = fit_shape(p, TABLE, EYE)
        assert f["shape"] == ("cylinder" if kind == "can" else "box"), (kind, f)
        assert f["extents"][2] == pytest.approx(h, abs=0.0035), (kind, f["extents"])


def test_box_yaw_from_its_top_face():
    for yaw in (0.1, 0.45, -0.6, 0.785):
        f = fit_shape(_box_seen(0.75, -0.12, 0.075, 0.075, 0.075, yaw), TABLE, EYE)
        assert f["shape"] == "box"
        d = (f["pose"][3] - yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4  # a square turns the same every 90 deg
        assert abs(d) < math.radians(6), (yaw, f["pose"][3])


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
    assert tm.items and all(i.physics_source in ("catalogue", "vlm", "default") and i.mass_std > 0 and i.pose_std
                            for i in tm.items)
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
    assert len(hits) == 1
    if tape > 0.2:  # 30 and 50 cm in from the edge is past the arms' reach: named and measured, not offered
        assert hits[0].oid == "" and hits[0].far and hits[0].past_m > 0
        o = next(x for x, _ in ov.scenery if x.oid == hits[0].far)
    else:
        assert hits[0].score > 0.8
        o = ov.get(hits[0].oid)
    assert o.shape == "cylinder"
    front = o.pose[0] - o.extents[0] / 2 - view.work_surface.near_x
    assert front == pytest.approx(tape, abs=0.015 if tape > 0.4 else 0.01)  # tape is +-1 cm; d50 (1.24 m) reads 12 mm long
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
    s = view.work_surface  # the bin stands on the table plane under it (the table is tilted ~0.6 deg)
    assert tm.bin.size[0] > 0.2 and abs(tm.bin.z - (-(s.d + s.normal[0] * b.pose[0] + s.normal[1] * b.pose[1]) / s.normal[2])) < 0.003


# --- real looks, saved masks (no model): the 7.5 cm white cube the robot's SAM 3 called a can -------------
@pytest.mark.parametrize("look,yaw_deg", [("cube_20261204_100739", 0.0), ("cube_20261204_100515", None)])
def test_real_cube_is_a_box_with_its_size_and_yaw(look, yaw_deg):
    """12-04, eyes on the Thor (TorchSam3): obj_2 = the 7.5 cm white cube read `cylinder 5.8 x 5.8 x 8.0`
    (the twin made it a can: no yaw, the side grip closed across its corners). Its top face has corners."""
    from roplay.perception.eyes.record import load_look

    d = DATA / "eyes" / look
    if not (d / "masks.npz").exists():
        pytest.skip(f"{d} not here")
    frames, saved = load_look(d)
    view = build_scene(frames)
    uv, mask = _cloud_uv(view), saved["masks"]["obj_2"]
    H, W = mask.shape

    def inside(r):
        q = uv[r.idx]
        ok = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
        return ok.any() and mask[q[ok, 1], q[ok, 0]].mean() > 0.5

    # the regions the mask covers, as look_objects joins them (this mask, made from a prompt box a stray
    # point had stretched, also covers 50 points of the bin behind the cube: that region isn't joined)
    member = np.concatenate([r.idx for r in view.regions if r.candidate and inside(r)])
    idx = np.intersect1d(lift(view, uv, mask, grow=2), member)  # as look_objects does
    f = fit_shape(view.cloud[idx], view.work_surface.height, view.T_color[:3, 3], edge_px=EDGE_PX, depth_fx=_depth_fx(),
                  box_edge_px=BOX_EDGE_PX)
    assert f["shape"] == "box", f
    assert f["extents"][0] == pytest.approx(0.075, abs=0.008), f["extents"]
    assert f["extents"][1] == pytest.approx(0.075, abs=0.014), f["extents"]  # the far side loses a few mm
    assert f["extents"][2] == pytest.approx(0.075, abs=0.006), f["extents"]
    if yaw_deg is not None:  # this one stood square to the robot (the Mac's SAM 3 reads -2 deg)
        d_ = (f["pose"][3] - math.radians(yaw_deg) + math.pi / 4) % (math.pi / 2) - math.pi / 4
        assert abs(d_) < math.radians(8), f["pose"]


# where the items are (data/robot/a1/live*/scene.yaml put them with see_table reading the head depth as the
# raw sensor; read registered to colour, the profile's reading since 12-04, every one moves the same way,
# (-3..-15, -14..-23) mm: that reading's correction, so the positions here are the registered ones)
TRUTH_ITEMS = [("live2", 0.830, -0.032, "cylinder"), ("live3", 0.833, -0.028, "cylinder"), ("live4", 0.802, -0.004, "cylinder"),
               ("live5", 0.771, -0.017, "cylinder"), ("live6", 0.858, 0.026, "cylinder"), ("live7", 0.719, -0.035, "cylinder"),
               ("live9", 0.772, 0.008, "cylinder"), ("live16", 0.779, -0.042, "cylinder"), ("live17", 0.818, -0.005, "cylinder"),
               ("live18", 0.876, 0.050, "cylinder"), ("live10", 0.685, -0.008, "box"), ("live11", 0.729, -0.070, "box")]


@needs_mlx
@pytest.mark.parametrize("look,x,y,shape", TRUTH_ITEMS)
def test_real_cans_stay_cylinders_and_cubes_are_boxes(sam3, look, x, y, shape):
    """The truth scenes (data/robot/a1/live*/scene.yaml): red cans 6.6 x 12.2 cm, the 7.5 cm white cube."""
    import yaml

    view = build_scene(load_head_frames(DATA / "a1" / look))
    ov = look_objects(view, sam3, bin_words=())
    o = min(ov.objects, key=lambda o: math.hypot(o.pose[0] - x, o.pose[1] - y))
    assert math.hypot(o.pose[0] - x, o.pose[1] - y) < 0.012
    assert o.shape == shape, (o.oid, o.shape, o.extents)
    truth = min(yaml.safe_load((DATA / "a1" / look / "scene.yaml").read_text())["items"],
                key=lambda it: math.hypot(it["x"] - x, it["y"] - y))
    h = truth["dims"][1] if shape == "cylinder" else truth["dims"][2]
    assert o.extents[2] == pytest.approx(h, abs=0.006)
    if shape == "box":
        assert sorted(o.extents[:2]) == pytest.approx(sorted(truth["dims"][:2]), abs=0.008)
        d = (o.pose[3] - truth["yaw"] + math.pi / 4) % (math.pi / 2) - math.pi / 4
        assert abs(d) < math.radians(8), (o.pose[3], truth["yaw"])
