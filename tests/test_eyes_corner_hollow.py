"""The 12-11 mat's two shape problems on made-up points (docs/research/capture_1211.md P3 / P5):

- P3: a box seen corner-on is no cylinder (the silhouette is its diagonal); a box that fits better is a box even
  under a round-looking top; cans stay cylinders.
- P5: an open top (depth sees down inside it) is placed by its rim, not one radius behind its far wall; a thing depth
  sees only the top of (a clear bottle's cap) takes its width from the colour mask.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from roplay.perception.eyes import objects as O
from roplay.perception.eyes.objects import colour_width, fit_shape, seen_through_top

EYE = np.array([0.0, 0.0, 1.45])  # roughly the head camera
TABLE = 0.76
FX = 305.5
RNG = np.random.default_rng(3)


def _fit(p, **kw):
    return fit_shape(p, TABLE, EYE, edge_px=O.EDGE_PX, depth_fx=FX, box_edge_px=0.0, superquadric=False,
                     rim_edge_px=O.RIM_EDGE_PX, **kw)


def _cyl_front(cx, cy, r, h, noise=0.002, n=600):
    view = math.atan2(cy - EYE[1], cx - EYE[0]) + math.pi
    a = view + RNG.uniform(-math.pi / 2, math.pi / 2, n)
    p = np.c_[cx + r * np.cos(a), cy + r * np.sin(a), TABLE + RNG.uniform(0.005, h, n)]
    rr, t = r * np.sqrt(RNG.uniform(0, 1, n // 2)), RNG.uniform(0, 2 * math.pi, n // 2)
    top = np.c_[cx + rr * np.cos(t), cy + rr * np.sin(t), np.full(n // 2, TABLE + h)]
    return np.r_[p, top] + RNG.normal(0, noise, (len(p) + len(top), 3))


def _box_seen(cx, cy, s, h, yaw, noise=0.002, n=700):
    """A square box: its top + the faces toward the eye (each face's points where its outward normal looks at it)."""
    c, si = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -si], [si, c]])
    pts = [np.c_[RNG.uniform(-s / 2, s / 2, (n, 2)) @ R.T + [cx, cy], np.full(n, TABLE + h)]]
    for k in range(4):
        nrm = R @ np.array([[1, 0], [0, 1], [-1, 0], [0, -1]][k], float)
        if nrm @ (EYE[:2] - [cx, cy]) <= 0:
            continue
        u = RNG.uniform(-s / 2, s / 2, n)
        face = nrm * s / 2 + np.outer(u, [-nrm[1], nrm[0]])
        pts.append(np.c_[face + [cx, cy], TABLE + RNG.uniform(0.005, h, n)])
    p = np.concatenate(pts)
    return p + RNG.normal(0, noise, p.shape)


def _corner_on_yaw(cx, cy):
    """The yaw that turns a square's corner to the eye."""
    return math.atan2(cy - EYE[1], cx - EYE[0]) + math.pi / 4


def test_corner_on_box_is_no_cylinder_even_under_a_round_top(monkeypatch):
    """L09b: the 5.6 cm cube at 0.94 m turned 45 deg was a 7.9-8.3 cm cylinder in 8 of 8 views: its top read round
    (too few depth pixels for the corners) and its V of two faces passed the curvature test."""
    monkeypatch.setattr(O, "_top_outline", lambda T, cell=0.005: ("round", -0.07))
    for cx, cy in ((0.85, -0.2), (0.9, 0.15), (0.65, -0.05)):
        f = _fit(_box_seen(cx, cy, 0.056, 0.056, _corner_on_yaw(cx, cy)))
        assert f["shape"] == "box", (cx, cy, f["shape"], f["fits"], f["tried"])
        assert sorted(f["extents"][:2]) == pytest.approx([0.056, 0.056], abs=0.008)
        assert math.hypot(f["pose"][0] - cx, f["pose"][1] - cy) < 0.008


def test_cylinder_wider_than_the_box_footprint_is_dropped():
    """The geometry of the diagonal veto on its own: a cylinder candidate DIAGONAL x wider than the box's longer side."""
    p = _box_seen(0.85, -0.2, 0.056, 0.056, _corner_on_yaw(0.85, -0.2))
    f = _fit(p)
    if "cylinder" in f["tried"] and "box" in f["tried"]:
        wide = f["tried"]["cylinder"]["extents"][0] > O.DIAGONAL * max(f["tried"]["box"]["extents"][:2])
        assert not wide or "cylinder" not in f["fits"], f


def test_cans_stay_cylinders_round_top_or_not(monkeypatch):
    for outline in (None, ("round", -0.1)):
        if outline is not None:
            monkeypatch.setattr(O, "_top_outline", lambda T, cell=0.005, o=outline: o)
        for cx, cy, r, h in ((0.85, -0.05, 0.033, 0.122), (0.95, 0.2, 0.033, 0.122), (0.7, -0.25, 0.02, 0.1)):
            f = _fit(_cyl_front(cx, cy, r, h))
            assert f["shape"] == "cylinder", (outline, cx, f["fits"])
            assert math.hypot(f["pose"][0] - cx, f["pose"][1] - cy) < 0.007


def _open_cup(cx, cy, r_lip, r_base, h, noise=0.002, n=800):
    """What depth sees of a thin open cup from above-front when the near wall reads through: the far wall's inside
    (a frustum's), its rim's far half, nothing of the near wall."""
    view = math.atan2(cy - EYE[1], cx - EYE[0])  # toward the far side
    a = view + RNG.uniform(-math.pi / 2, math.pi / 2, n)
    z = RNG.uniform(0.01, h, n)
    r = r_base + (r_lip - r_base) * z / h
    wall = np.c_[cx + r * np.cos(a), cy + r * np.sin(a), TABLE + z]
    a2 = view + RNG.uniform(-math.pi / 2, math.pi / 2, n // 3)
    rim = np.c_[cx + r_lip * np.cos(a2), cy + r_lip * np.sin(a2), np.full(n // 3, TABLE + h)]
    p = np.r_[wall, rim]
    return p + RNG.normal(0, noise, p.shape)


def test_open_top_is_placed_by_its_rim():
    """The paper cup: 'points' in 19 of 32 frames, its centre +14..+25 mm toward its far wall."""
    for cx, cy in ((0.62, 0.14), (0.75, -0.1)):
        p = _open_cup(cx, cy, 0.0455, 0.0305, 0.11)
        h = p[:, 2] - TABLE
        assert seen_through_top(p, h, 0.11) > O.HOLLOW_SHARE
        f = _fit(p)
        assert f["open_top"] and f["shape"] == "cylinder", f
        assert math.hypot(f["pose"][0] - cx, f["pose"][1] - cy) < 0.008, f["pose"]
        assert 0.088 < f["extents"][0] < 0.102  # the lip's 9.1 cm (the 12-11 cup read 8.1-9.3), never much under


def test_solids_are_not_open_tops():
    for p, top in ((_cyl_front(0.85, -0.05, 0.033, 0.122), 0.122), (_box_seen(0.9, 0.1, 0.056, 0.056, 0.4), 0.056)):
        assert seen_through_top(p, p[:, 2] - TABLE, top) < O.HOLLOW_SHARE


def test_a_can_seen_without_its_lid_is_no_open_top():
    """Its top band is the front arc of its top edge (no face) and its front lies inside that arc's hull, like a cup's
    inside: the arc faces the camera (its middle nearest), a cup's rim is its far half."""
    for cx, cy, r, h in ((0.85, -0.05, 0.033, 0.122), (0.7, -0.25, 0.02, 0.2)):
        view = math.atan2(cy - EYE[1], cx - EYE[0]) + math.pi
        a = view + RNG.uniform(-math.pi / 2, math.pi / 2, 600)
        p = np.c_[cx + r * np.cos(a), cy + r * np.sin(a), TABLE + RNG.uniform(0.005, h, 600)] + RNG.normal(0, 0.003, (600, 3))
        f = _fit(p)
        assert not f["open_top"] and f["shape"] == "cylinder", f["fits"]


def _rays_to(points):
    """A pinhole at the eye looking at `points` (a mask's pixels, as the rays through them)."""
    d = points - EYE
    return EYE.copy(), d / np.linalg.norm(d, axis=1, keepdims=True)


def _cyl_silhouette(cx, cy, r, h, n=3000):
    """Points filling an upright cylinder's silhouette from the eye: its front half's surface, its top."""
    view = math.atan2(cy - EYE[1], cx - EYE[0]) + math.pi
    a = view + RNG.uniform(-math.pi / 2, math.pi / 2, n)
    side = np.c_[cx + r * np.cos(a), cy + r * np.sin(a), TABLE + RNG.uniform(0, h, n)]
    rr, t = r * np.sqrt(RNG.uniform(0, 1, n)), RNG.uniform(0, 2 * math.pi, n)
    return np.r_[side, np.c_[cx + rr * np.cos(t), cy + rr * np.sin(t), np.full(n, TABLE + h)]]


def test_colour_width_of_a_cylinder_silhouette():
    for cx, cy, r in ((0.65, -0.14, 0.0305), (0.88, 0.2, 0.02)):
        sil = _rays_to(_cyl_silhouette(cx, cy, r, 0.15))
        w, off = colour_width(sil, np.array([cx, cy]), EYE, TABLE, TABLE + 0.15)
        assert w == pytest.approx(2 * r, abs=0.003) and abs(off) < 0.003


def test_clear_body_under_a_cap_takes_the_masks_width():
    """The clear bottle: depth saw its 3.8 cm cap (and the base through the body), read 3.9 cm wide; the mask (the
    whole bottle) is 6.1 cm wide. Low cover -> the width from the mask, the centre under the cap."""
    cx, cy = 0.65, -0.14
    cap = _cyl_front(cx, cy, 0.019, 0.025)
    cap[:, 2] += 0.125  # 12.5..15 cm up
    sil = _rays_to(_cyl_silhouette(cx, cy, 0.0305, 0.15))
    f = _fit(cap, sil=sil, cover=0.3)
    assert f["extents"][0] == pytest.approx(0.061, abs=0.004), f
    assert f["extents"][2] == pytest.approx(0.15, abs=0.004)
    assert math.hypot(f["pose"][0] - cx, f["pose"][1] - cy) < 0.006
    f = _fit(cap, sil=sil, cover=0.9)  # depth covers the mask: the mask isn't asked
    assert f["extents"][0] < 0.045


def test_column_box_reaches_the_table_unless_something_is_in_front():
    """A region seen only from 12 cm up: its prompt box reaches down to where its column meets the table, unless
    another raised thing (not under it) fills the added part."""
    K = np.array([[FX, 0, 320], [0, FX, 200], [0, 0, 1.0]])
    Rcw = np.array([[0, -1, 0], [-0.7, 0, -0.7], [0.7, 0, -0.7]])  # x ahead/down 45 deg: image v grows nearer

    def uv(p):
        c = (p - EYE) @ Rcw.T
        q = c @ K.T
        return np.c_[q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]].round().astype(int)

    surf = SimpleNamespace(normal=np.array([0, 0, 1.0]), d=-TABLE, above=lambda p: p[:, 2] - TABLE)
    cap = np.c_[RNG.uniform(0.63, 0.67, 200), RNG.uniform(-0.02, 0.02, 200), TABLE + RNG.uniform(0.12, 0.15, 200)]
    front = np.c_[RNG.uniform(0.57, 0.61, 300), RNG.uniform(-0.02, 0.02, 300), TABLE + RNG.uniform(0.01, 0.10, 300)]
    cloud = np.r_[cap, front]
    reg = lambda rid, idx: SimpleNamespace(rid=rid, surface=0, points=cloud[idx], idx=idx)  # noqa: E731
    r0 = reg(0, np.arange(200))
    q = uv(cap)
    box = (q[:, 0].min() - 3, q[:, 1].min() - 3, q[:, 0].max() + 3, q[:, 1].max() + 3)
    view = SimpleNamespace(surfaces=[surf], color_uv=uv, frames=SimpleNamespace(color=np.zeros((400, 640, 3))),
                           regions=[r0], cloud=cloud)
    col = O._column_box(view, r0, box, uv(cloud))
    assert col[3] > box[3] + 10, (box, col)  # reaches further down the image (nearer the table)
    view.regions = [r0, reg(1, np.arange(200, 500))]  # something standing right in front of it
    assert O._column_box(view, r0, box, uv(cloud)) == box


def _sq_stub(extents, rms=0.0015, roundness=(0.28, 0.42)):
    def fit_superquadric(p, surface_z, top, eye, yaw0=None):
        return dict(pose=(float(p[:, 0].mean()), float(p[:, 1].mean()), surface_z + top / 2, 0.0), extents=extents,
                    fit_rms=rms, rms=rms, roundness=roundness)
    return fit_superquadric


def test_a_superquadric_longer_than_the_box_footprint_is_the_corner_on_box(monkeypatch):
    """12-13 (eyes_naming_1213.md): L03's far cube, 5.6 cm, was a 5.7 x 7.2 superquadric fitting better than the box:
    the mirror completion took the diagonal for a side. Past DIAGONAL x the box's longer side, it is vetoed."""
    import roplay.perception.eyes.superquadric as SQ

    cx, cy = 0.88, -0.2
    state = RNG.bit_generator.state  # the module's points generator: the other tests' points stay what they were
    p = _box_seen(cx, cy, 0.056, 0.056, 0.2)
    RNG.bit_generator.state = state
    monkeypatch.setattr(SQ, "fit_superquadric", _sq_stub((0.057, 0.072, 0.055)))
    f = fit_shape(p, TABLE, EYE, edge_px=O.EDGE_PX, depth_fx=FX, box_edge_px=0.0, superquadric=True,
                  rim_edge_px=O.RIM_EDGE_PX)
    assert f["shape"] == "box" and "superquadric_vetoed" in f["fits"], (f["shape"], f["fits"])
    # a rounded shape within the points' footprint still competes on its fit, as before
    monkeypatch.setattr(SQ, "fit_superquadric", _sq_stub((0.058, 0.058, 0.055)))
    f = fit_shape(p, TABLE, EYE, edge_px=O.EDGE_PX, depth_fx=FX, box_edge_px=0.0, superquadric=True,
                  rim_edge_px=O.RIM_EDGE_PX)
    assert f["shape"] == "superquadric" and "superquadric_vetoed" not in f["fits"], (f["shape"], f["fits"])
