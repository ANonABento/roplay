"""Grip ranking that holds still between looks (robot day 12-05, A3): items the eyes put into the bin's wall
are moved out geometrically (not shot out by the twin's contact solver), box faces are offered as they face
the grabbing arm, and the real robot's own grip outcomes rank families up / down."""

import json
import math
from pathlib import Path

import numpy as np

from roplay.learn.real_grips import PSEUDO_TRIES, W_MAX, W_MIN, Priors, RealGripPrior, geo_family
from roplay.motion.stance import pick_options
from roplay.sim.tabletop import _footprint, _push_out, load, resolve_overlaps

D = Path(__file__).resolve().parents[1] / "data" / "robot" / "a1" / "cube_left_1305"


def _cube(meas, name):
    return next(i for i in meas.items if i.name == name)


def test_a_cube_seen_in_the_bin_wall_is_moved_out_the_same_way_in_both_looks():
    a, said_a = resolve_overlaps(load(D / "scene.yaml"))
    b, said_b = resolve_overlaps(load(D / "scene_1409_no_grip.yaml"))
    ca, cb = _cube(a, "obj_2"), _cube(b, "obj_3")
    for meas, it, said in ((a, ca, said_a), (b, cb, said_b)):
        bn = meas.bin
        assert _push_out(_footprint(it.x, it.y, it.yaw, it.shape, it.dims), _footprint(bn.x, bn.y, bn.yaw, "box", bn.size)) is None
        assert any(s.startswith(it.name) and "moved" in s for s in said)
    # the two looks (1 deg / 0.4 mm apart as seen; the bin's edge 5 mm apart) end within a few mm, not
    # 6 cm vs 25 cm as the twin's physics shot them
    assert math.hypot(ca.x - cb.x, ca.y - cb.y) < 0.008
    assert abs(ca.yaw - _cube(load(D / "scene.yaml"), "obj_2").yaw) < 1e-9  # turned: never
    # the look where the cube stood clear of the bin: nothing moved
    m = load(D / "scene_mirror_1446.yaml")
    r, _ = resolve_overlaps(m)
    assert (_cube(r, "obj_4").x, _cube(r, "obj_4").y) == (_cube(m, "obj_4").x, _cube(m, "obj_4").y)


def test_the_push_out_is_continuous_in_the_seen_position():
    meas = load(D / "scene.yaml")
    xs = []
    for dx in np.arange(0.0, 0.02, 0.001):
        m = meas.model_copy(deep=True)
        _cube(m, "obj_2").x += float(dx)
        xs.append(_cube(resolve_overlaps(m)[0], "obj_2").x)
    assert max(abs(np.diff(xs))) < 0.0015  # 1 mm further in -> at most ~1 mm different out


def test_an_item_in_the_bin_stays_in_the_bin():
    meas = load(D / "scene.yaml")
    bn = meas.bin
    m = meas.model_copy(deep=True)
    it = _cube(m, "obj_2")
    it.x, it.y = bn.x, bn.y
    out, said = resolve_overlaps(m)
    assert (_cube(out, "obj_2").x, _cube(out, "obj_2").y) == (bn.x, bn.y)


def test_box_faces_are_offered_as_they_face_the_grabbing_arm():
    # the 13:05 / 14:09 cube in base_link, yaw as seen (-53 / -52 deg), the left shoulder ~20 cm to the left:
    # face f0 (yaw) faces the left shoulder in both looks (it was 1 deg past the old 60-deg cut from the
    # robot's centre in one of them)
    for yaw in (-0.925, -0.9076):
        names = {o.name for o in pick_options([0.737, 0.144, 0.04], 0.074, yaw, (0.073, 0.069),
                                              face_mount=(0.0, 0.2))}
        assert any("@f0" in n for n in names) and any("@f1" in n for n in names)


def test_geometry_families_ignore_per_look_labels():
    assert geo_family("r:side25@f1^12~") == geo_family("l:side25@f3^7") == "side25^"
    assert geo_family("r:topa") == geo_family("l:topb~") == "top"
    assert geo_family("r:side0@+35") == "side0@+35"
    assert geo_family("r:side50@f2") == "side50"


def _rec(grip, result, shape="box", kind="cube"):
    return {"grip": grip, "result": result, "shape": shape, "kind": kind, "source": "robot"}


def test_real_outcomes_rank_held_families_up_and_slipped_down_within_bounds():
    p = RealGripPrior([_rec("r:topa", "held"), _rec("r:side25@f1^12~", "slipped"), _rec("r:side10@f0", "no_reach")])
    held, slipped = p.weight("l:topb~", "white cube", shape="box"), p.weight("r:side25@f3^7", "", shape="box")
    assert 1.0 < held <= W_MAX and W_MIN <= slipped < 1.0
    assert p.weight("r:side50@f0", "cube", shape="box") == 1.0  # no data: no say
    assert p.weight("r:topa", "can", shape="cylinder") == 1.0  # another shape's outcomes don't count
    # small data: one try moves a family a little; many tries move it to the band's edge
    many = RealGripPrior([_rec("r:topa", "held")] * 20 + [_rec("r:side25^12", "slipped")] * 20)
    assert many.weight("r:topa", "", shape="box") == W_MAX and many.weight("r:side25^12", "", shape="box") == W_MIN
    assert PSEUDO_TRIES >= 1
    # combined with another prior: the product
    class Half:
        def weight(self, name, kind):
            return 0.5

    assert abs(Priors(p, Half()).weight("r:topa", "cube", shape="box") - 0.5 * held) < 1e-9


def test_real_prior_loads_the_robot_log_and_is_none_without_outcomes(tmp_path):
    f = tmp_path / "grips.jsonl"
    assert RealGripPrior.load(f) is None
    f.write_text("\n".join(json.dumps(r) for r in [_rec("r:topa", "held"), {**_rec("r:topa", "held"), "source": "twin"}]))
    p = RealGripPrior.load(f)
    assert p is not None and len(p.records) == 1  # the twin's own records never mix in
