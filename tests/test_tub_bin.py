"""The bin as the tub it is (robot day 12-05): the eyes fit its rim (turned as seen) and its walls' slope,
the twin builds slanted walls from the bottom up to the rim, items beside it are checked against its
outline at their own height, and old scene files (no slope) keep the box."""

import math
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from roplay.perception.eyes.objects import fit_tub  # noqa: E402
from roplay.sim.scene import bin_geoms  # noqa: E402
from roplay.sim.tabletop import BinMeas, ItemMeas, TableMeas, TabletopMeas, bin_outline, load, resolve_overlaps  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LOOKS = ROOT / "data" / "robot" / "eyes" / "looks_1205"
TABLE_Z = 0.766


def _tub_points(rim=(0.375, 0.275), bottom=(0.33, 0.23), h=0.11, yaw=0.5, centre=(0.97, -0.04), seen=("+x", "-y"),
                wall=0.003, rng=None):
    """A tub's depth points as the head sees one off to its front-left: the inside of the far walls
    (`seen`), the rim band, some floor; 1 mm noise."""
    rng = rng or np.random.default_rng(0)
    pts = []
    for zz in np.arange(0.009, h, 0.004):
        f = zz / h
        hx, hy = bottom[0] / 2 + (rim[0] - bottom[0]) / 2 * f, bottom[1] / 2 + (rim[1] - bottom[1]) / 2 * f
        for name in seen:  # inner faces
            k, sg = (0, 1) if name[1] == "x" else (1, 1)
            sg = 1 if name[0] == "+" else -1
            along = rng.uniform(-1, 1, 30) * ((hy if k == 0 else hx) - 0.01)
            off = (hx if k == 0 else hy) - wall
            u, v = (np.full(30, sg * off), along) if k == 0 else (along, np.full(30, sg * off))
            pts.append(np.c_[u, v, np.full(30, zz)])
    for _ in range(4):  # the rim all round, 1 cm wide, at the top
        a = rng.uniform(-1, 1, 400)
        side = rng.integers(0, 4, 400)
        d = rng.uniform(0, 0.01, 400)
        u = np.where(side == 0, rim[0] / 2 - d, np.where(side == 1, -rim[0] / 2 + d, a * rim[0] / 2))
        v = np.where(side == 2, rim[1] / 2 - d, np.where(side == 3, -rim[1] / 2 + d, a * rim[1] / 2))
        pts.append(np.c_[u, v, h - rng.uniform(0, 0.01, 400)])
    p = np.concatenate(pts)
    p[:, :3] += rng.normal(0, 0.001, p.shape)
    c, s = math.cos(yaw), math.sin(yaw)
    xy = np.c_[centre[0] + c * p[:, 0] - s * p[:, 1], centre[1] + s * p[:, 0] + c * p[:, 1]]
    return np.c_[xy, TABLE_Z + p[:, 2]]


def test_fit_tub_finds_the_rim_turned_and_the_bottom_from_the_far_walls():
    eye = np.array([0.29, 0.03, 1.49])
    f = fit_tub(_tub_points(), TABLE_Z, eye, height=0.11, wall=0.003)
    assert f is not None and f["bottom"] is not None, f
    assert abs(f["yaw"] - 0.5) < 0.03
    assert np.allclose(f["rim"], (0.375, 0.275), atol=0.006)
    assert np.allclose(f["centre"], (0.97, -0.04), atol=0.005)
    # the walls the camera sees the inside of (the far ones) give the slope; the others too few points
    assert f["walls"]["+x"]["face"] == "inner" and f["walls"]["+x"]["used"]
    assert f["walls"]["-x"]["face"] == "outer" and not f["walls"]["-x"]["used"]
    assert np.allclose(f["bottom"], (0.33, 0.23), atol=0.008), f["bottom"]


def test_fit_tub_without_walls_is_a_box_under_the_rim():
    eye = np.array([0.29, 0.03, 1.49])
    f = fit_tub(_tub_points(seen=()), TABLE_Z, eye, height=0.11)
    assert f is not None and f["bottom"] is None and np.allclose(f["rim"], (0.375, 0.275), atol=0.006)


def test_box_bin_geoms_are_as_before_and_tub_walls_meet_bottom_and_rim():
    size, wt = (0.30, 0.20, 0.12), 0.008
    g = {n: (pos, half, q) for n, pos, half, q in bin_geoms(size, None, wt)}
    assert np.allclose(g["bin_wall1"][0], [0.15 - wt / 2, 0, 0.06]) and np.allclose(g["bin_wall1"][1], [wt / 2, 0.10, 0.06])
    assert np.allclose(g["bin_wall3"][1], [0.15, wt / 2, 0.06]) and np.allclose(g["bin_wall3"][2], [1, 0, 0, 0])
    bottom = (0.26, 0.17)
    for name, pos, half, q in bin_geoms(size, bottom, wt)[1:]:
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, np.asarray(q, float))
        R = R.reshape(3, 3)
        k = 0 if half[0] == wt / 2 else 1  # its thickness axis: the wall's normal
        n = R[:, k] * np.sign(pos[k])  # outward
        # the outer face's bottom edge on the bottom footprint, its top edge on the rim
        for zsign, want in ((-1, bottom[k] / 2), (1, size[k] / 2)):
            p = np.asarray(pos) + n * wt / 2 + R[:, 2] * zsign * half[2]
            assert abs(abs(p[k]) - want) < 1e-9 and abs(p[2] - (0.0 if zsign < 0 else size[2])) < 1e-9, name


def test_an_item_beside_a_tub_is_checked_at_its_own_height():
    """A cube against a tub's near wall: inside the rim's box (the 12-05 shoot-out), clear of the tub
    at the cube's height -- nothing moves, the guard doesn't fire. The same bin as a box: it does."""
    t = TableMeas(near_x=0.45, height=TABLE_Z)
    tub = BinMeas(x=1.0, y=0.0, size=(0.375, 0.275, 0.11), z=TABLE_Z, bottom=(0.33, 0.23))
    cube = ItemMeas(name="obj_2", kind="cube", shape="box", dims=[0.074, 0.074, 0.074], x=1.0 - 0.1875 - 0.037 + 0.005,
                    y=0.0)
    m = TabletopMeas(table=t, bin=tub, items=[cube])
    hx, _ = tub.half_at(0.074)
    assert cube.x + 0.037 < 1.0 - hx  # clear of the wall at the cube's top
    out, said = resolve_overlaps(m)
    assert out.bin == tub and not said
    box = m.model_copy(deep=True)
    box.bin.bottom = None
    out, said = resolve_overlaps(box)
    assert any(s_.startswith("bin:") for s_ in said) and out.bin.size[0] < 0.375


def test_old_scene_files_keep_the_box():
    meas = load(ROOT / "data" / "robot" / "a1" / "cube_left_1305" / "scene.yaml")
    assert meas.bin.bottom is None
    hx, hy = meas.bin.half_at(np.array([0.0, 0.05, 0.2]))
    assert np.allclose(hx, meas.bin.size[0] / 2) and np.allclose(hy, meas.bin.size[1] / 2)
    poly = bin_outline(meas.bin, 0.0)
    assert np.allclose(np.ptp(poly, axis=0), meas.bin.size[:2])


@pytest.mark.parametrize("stamp,yaw_deg", [("20261205_143820", 30), ("20261205_144618", -4), ("20261205_165715", -1)])
def test_real_look_bin_is_a_turned_tapered_tub(stamp, yaw_deg):
    """12-05's purple tub: a 37.5 x 27.5 cm rim turned as it stood (13:05-14:38 ~30 deg: the old box was 42 x 39 at yaw 0), walls
    leaning in ~1-2 cm to the bottom (the far walls' insides), every point of it within the tub."""
    from roplay.perception.eyes.objects import bin_meas
    from roplay.perception.eyes.record import replay_look
    from roplay.sim.g2_model import G2_SRC

    if not G2_SRC.exists():
        pytest.skip("third_party/genie_sim_robot_model not cloned")
    ov, look = replay_look(LOOKS / stamp)
    b = bin_meas(ov.bin, ov.scene.T_color[:3, 3])
    assert b.bottom is not None, b.fit
    assert 0.35 < b.size[0] < 0.40 and 0.25 < b.size[1] < 0.30 and abs(math.degrees(b.yaw) - yaw_deg) < 4
    ins = [(r - f) / 2 for r, f in zip(b.size[:2], b.bottom)]
    assert all(0.008 < v < 0.035 for v in ins), (ins, b.fit)
    # every bin point within a few mm of the tub's outline at its height (never too small)
    p = ov.bin.points
    c, s = math.cos(b.yaw), math.sin(b.yaw)
    u, v = c * (p[:, 0] - b.x) + s * (p[:, 1] - b.y), -s * (p[:, 0] - b.x) + c * (p[:, 1] - b.y)
    hx, hy = b.half_at(p[:, 2] - b.z)
    out = np.maximum(np.abs(u) - hx, np.abs(v) - hy)
    assert np.mean(out > 0.005) < 0.01
