"""A thing found after the tidy (find's promote / carve / footprint) that is a piece of an object already there
joins that object instead of becoming an item (12-11: "the cube" -> five 2 cm "items" carved out of the cube, one
per sticker). A thing of its own beside another stays its own."""

from types import SimpleNamespace

import numpy as np

from roplay.perception.eyes.objects import SeenObject
from roplay.perception.eyes.tidy import piece_of

H, W = 60, 80


def _mask(u0, u1, v0, v1):
    m = np.zeros((H, W), bool)
    m[v0:v1, u0:u1] = True
    return m


def _grid(c, size, step=0.004):
    ax = [np.arange(-s / 2, s / 2 + 1e-9, step) for s in size]
    g = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    return g + np.asarray(c)


def _ov(clouds):
    cloud = np.concatenate(clouds)
    T = np.eye(4)
    T[:3, 3] = (0.0, 0.0, 1.5)
    return SimpleNamespace(scene=SimpleNamespace(cloud=cloud, T_color=T, frames=SimpleNamespace(joints={})), objects=[])


def _obj(oid, idx, cloud, mask, size, label=""):
    p = cloud[idx]
    c = p.mean(0)
    return SeenObject(oid, p, mask, [0], "box", (c[0], c[1], c[2], 0.0), tuple(size), 0.001, 0.9, 0.78,
                      idx=idx, label=label)


def test_a_sticker_on_the_cube_is_a_piece_of_it():
    cube = _grid((0.6, 0.24, 0.81), (0.056, 0.056, 0.054))
    sticker = _grid((0.6, 0.24 + 0.028, 0.81), (0.02, 0.004, 0.02))  # on its face
    ov = _ov([cube, sticker])
    cl = ov.scene.cloud
    c = _obj("obj_6", np.arange(len(cube)), cl, _mask(30, 50, 20, 40), (0.056, 0.056, 0.054))
    s = _obj("obj_7", np.arange(len(cube), len(cl)), cl, _mask(38, 44, 26, 32), (0.02, 0.004, 0.02))
    ov.objects = [c]
    assert piece_of(ov, s) is c


def test_a_footprint_only_mark_inside_the_cube_is_on_it():
    cube = _grid((0.6, 0.24, 0.81), (0.056, 0.056, 0.054))
    ov = _ov([cube])
    c = _obj("obj_6", np.arange(len(cube)), ov.scene.cloud, _mask(30, 50, 20, 40), (0.056, 0.056, 0.054))
    flat = SeenObject("obj_7", np.zeros((0, 3)), _mask(38, 44, 26, 32), [], "box", (0.6, 0.24, 0.78, 0.0),
                      (0.02, 0.02, 0.0), 0.0, 0.6, 0.78, flat=True)
    ov.objects = [c]
    assert piece_of(ov, flat) is c


def test_a_can_beside_the_cube_is_its_own_thing():
    cube = _grid((0.6, 0.24, 0.81), (0.056, 0.056, 0.054))
    can = _grid((0.6, 0.24 + 0.028 + 0.034, 0.84), (0.066, 0.066, 0.12))  # touching it
    ov = _ov([cube, can])
    cl = ov.scene.cloud
    c = _obj("obj_6", np.arange(len(cube)), cl, _mask(30, 50, 20, 40), (0.056, 0.056, 0.054))
    k = _obj("obj_7", np.arange(len(cube), len(cl)), cl, _mask(50, 70, 10, 40), (0.066, 0.066, 0.12))
    ov.objects = [c]
    assert piece_of(ov, k) is None
