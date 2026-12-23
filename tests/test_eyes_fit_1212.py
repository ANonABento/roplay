"""The 12-12 eyes fit fixes on made-up points (docs/research/eyes_fit_1212.md):

- the silhouette's trim gives its bias back (sil_width), so a can reads its own width with no pixel give-back;
- an open top's height is its rim's edge, not the inner wall under it;
- one mask over two things standing together is split when each part fits a primitive (split_merged);
- a mask that reaches far past the thing's top (a shadow behind it) is no measure of its width (MASK_OVER_TOP).
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage

from roplay.perception.eyes import objects as O
from roplay.perception.eyes.objects import SeenObject, fit_shape, sil_width, split_merged

EYE = np.array([0.0, 0.0, 1.45])
TABLE = 0.76
FX = 305.5
RNG = np.random.default_rng(12)
K = np.array([[FX, 0, 320], [0, FX, 240], [0, 0, 1.0]])
# camera: z along the floor's x tilted 50 deg down, image u to the robot's right, v down
_T = math.radians(50)
RCW = np.array([[0, -1, 0], [-math.sin(_T), 0, -math.cos(_T)], [math.cos(_T), 0, -math.sin(_T)]])


def _uv(p):
    c = (np.asarray(p) - EYE) @ RCW.T
    q = c @ K.T
    return np.round(np.c_[q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]]).astype(int)


def _rays(uv):
    xy = (np.asarray(uv, float) - K[:2, 2]) / FX
    d = np.c_[xy, np.ones(len(xy))] @ RCW
    return EYE.copy(), d / np.linalg.norm(d, axis=1, keepdims=True)


def _view():
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = RCW.T, EYE
    return SimpleNamespace(T_color=T, color_uv=_uv, pixel_rays=_rays, work_surface=None)  # None: a level table


def _mask(p, shape=(480, 640), grow=1):
    m = np.zeros(shape, bool)
    q = _uv(p)
    m[q[:, 1], q[:, 0]] = True
    m = ndimage.binary_closing(m, iterations=2)
    return ndimage.binary_dilation(m, iterations=grow) if grow > 0 else m  # (iterations=0: until nothing changes)


def _cyl_front(cx, cy, r, h, n=900, noise=0.002):
    """An upright cylinder's front half as depth gives it: evenly across the line of sight (a pixel each), the noise
    along the rays; and its top."""
    view = math.atan2(cy - EYE[1], cx - EYE[0]) + math.pi
    a = view + np.arcsin(RNG.uniform(-1, 1, n))
    side = np.c_[cx + r * np.cos(a), cy + r * np.sin(a), TABLE + RNG.uniform(0.005, h, n)]
    rr, t = r * np.sqrt(RNG.uniform(0, 1, n // 2)), RNG.uniform(0, 2 * math.pi, n // 2)
    top = np.c_[cx + rr * np.cos(t), cy + rr * np.sin(t), np.full(n // 2, TABLE + h)]
    p = np.r_[side, top]
    ray = (p - EYE) / np.linalg.norm(p - EYE, axis=1, keepdims=True)
    return p + RNG.normal(0, noise, (len(p), 1)) * ray


def _box_seen(cx, cy, s, h, n=700, noise=0.002):
    pts = [np.c_[RNG.uniform(-s / 2, s / 2, (n, 2)) + [cx, cy], np.full(n, TABLE + h)]]
    for nrm in ([-1.0, 0.0], [0.0, 1.0 if cy > 0 else -1.0]):  # the faces toward the eye (nearer x, the middle's side)
        nrm = -np.array(nrm) if np.array(nrm) @ (EYE[:2] - [cx, cy]) < 0 else np.array(nrm)
        u = RNG.uniform(-s / 2, s / 2, n)
        face = nrm * s / 2 + np.outer(u, [-nrm[1], nrm[0]])
        pts.append(np.c_[face + [cx, cy], TABLE + RNG.uniform(0.005, h, n)])
    p = np.concatenate(pts)
    return p + RNG.normal(0, noise, p.shape)


def test_sil_width_gives_the_trims_bias_back():
    for w in (0.04, 0.066, 0.09):
        s = RNG.uniform(-w / 2, w / 2, 4000)
        lo, hi = np.percentile(s, [O.SIL_TRIM, 100 - O.SIL_TRIM])
        assert hi - lo < w - 0.02 * w  # the trimmed span is short of the width ...
        assert sil_width(lo, hi) == pytest.approx(w, abs=0.001)  # ... and given back


def test_a_can_reads_its_own_width():
    """12-11 mat: the 6.6 cm can read 69-75 mm with the old one-pixel give-back on top of the trim."""
    for cx, cy in ((0.68, -0.2), (0.85, 0.05), (0.9, 0.2)):
        f = fit_shape(_cyl_front(cx, cy, 0.033, 0.122), TABLE, EYE, edge_px=O.EDGE_PX, depth_fx=FX)
        assert f["shape"] == "cylinder", f["fits"]
        assert f["extents"][0] == pytest.approx(0.066, abs=0.003), f["extents"]


def _open_cup(cx, cy, r_lip, r_base, h, n=800, noise=0.002):
    view = math.atan2(cy - EYE[1], cx - EYE[0])
    a = view + RNG.uniform(-math.pi / 2, math.pi / 2, n)
    z = RNG.uniform(0.01, h, n)
    r = r_base + (r_lip - r_base) * z / h
    wall = np.c_[cx + r * np.cos(a), cy + r * np.sin(a), TABLE + z]
    a2 = view + RNG.uniform(-math.pi / 2, math.pi / 2, n // 6)
    rim = np.c_[cx + r_lip * np.cos(a2), cy + r_lip * np.sin(a2), np.full(n // 6, TABLE + h)]
    p = np.r_[wall, rim]
    return p + RNG.normal(0, noise, p.shape)


def test_an_open_tops_height_is_its_rims():
    """12-11 mat: the 11.0 cm paper cup read 10.2-10.5 (the top band's 75th percentile sits on the wall under the rim)."""
    for cx, cy in ((0.62, 0.14), (0.75, -0.1)):
        f = fit_shape(_open_cup(cx, cy, 0.0455, 0.0305, 0.11), TABLE, EYE, edge_px=O.EDGE_PX, depth_fx=FX,
                      rim_edge_px=O.RIM_EDGE_PX, superquadric=False)
        assert f["open_top"] and f["shape"] == "cylinder"
        assert f["extents"][2] == pytest.approx(0.11, abs=0.004), f["extents"]


def test_one_mask_over_a_can_and_a_cube_is_split():
    """12-11 mat L06: one SAM mask held the can and the cube pushed against it, fitted as 'points' 15 cm wide."""
    can = _cyl_front(0.85, -0.03, 0.033, 0.122)
    cube = _box_seen(0.85, 0.035, 0.056, 0.056)  # its near side against the can
    p = np.r_[can, cube]
    view = _view()
    whole = fit_shape(p, TABLE, EYE, depth_fx=FX, superquadric=False)
    assert whole["shape"] == "points"
    o = SeenObject("obj_0", p, _mask(p), [0], "points", whole["pose"], whole["extents"], 0.0, 0.9, TABLE)
    objs = [o]
    assert split_merged(view, objs) == ["obj_1"]
    shapes = sorted((x.shape, round(max(x.extents[:2]), 3)) for x in objs)
    assert [s for s, _ in shapes] == ["box", "cylinder"], shapes
    for x in objs:
        want = 0.066 if x.shape == "cylinder" else 0.056
        assert max(x.extents[:2]) == pytest.approx(want, abs=0.008), (x.shape, x.extents)
        assert x.mask.any() and not (x.mask & [y for y in objs if y is not x][0].mask).any()


def test_one_thing_is_not_split():
    view = _view()
    for p in (_cyl_front(0.8, 0.0, 0.033, 0.122), _box_seen(0.8, 0.1, 0.056, 0.056)):
        f = fit_shape(p, TABLE, EYE, depth_fx=FX, superquadric=False)
        o = SeenObject("obj_0", p, _mask(p), [0], "points", f["pose"], f["extents"], 0.0, 0.9, TABLE)
        assert split_merged(view, [o]) == []  # (as 'points', the worst case: it still holds one thing)


def test_a_mask_reaching_past_the_top_is_no_width():
    """12-04 11:58: the cube's mask took in a dark shadow behind it (depth covered 0.45 of it) and the cube read as a
    9.7 cm cylinder from the mask; its box fitted at 2.7 mm. A clear bottle's mask (its body) stays the measure."""
    view = _view()
    cube = _box_seen(0.65, -0.05, 0.075, 0.073)
    behind = np.c_[RNG.uniform(0.70, 0.90, 4000), RNG.uniform(-0.09, 0.0, 4000), np.full(4000, TABLE)]  # 2x the cube
    sil = view.pixel_rays(np.argwhere(_mask(np.r_[cube, behind]))[:, ::-1])
    f = fit_shape(cube, TABLE, EYE, depth_fx=FX, superquadric=False, sil=sil, cover=0.45)
    assert f["shape"] == "box" and "colour" not in f, f
    assert max(f["extents"][:2]) < 0.085
    # a clear body under a cap: the mask is the bottle, the colour width is taken
    cap = _cyl_front(0.65, -0.14, 0.019, 0.025)
    cap[:, 2] += 0.125
    body = _cyl_front(0.65, -0.14, 0.0305, 0.15, n=4000, noise=0.0)
    sil = view.pixel_rays(np.argwhere(_mask(body, grow=0))[:, ::-1])
    f = fit_shape(cap, TABLE, EYE, depth_fx=FX, superquadric=False, sil=sil, cover=0.3)
    assert "colour" in f and f["extents"][0] == pytest.approx(0.061, abs=0.006), f
