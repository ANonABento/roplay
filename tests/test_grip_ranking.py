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


def test_a_cube_seen_in_the_bin_wall_stays_put_and_the_bins_box_gives_way():
    for scene, name in (("scene.yaml", "obj_2"), ("scene_1409_no_grip.yaml", "obj_3")):
        seen = load(D / scene)
        out, said = resolve_overlaps(seen)
        it, it0 = _cube(out, name), _cube(seen, name)
        assert (it.x, it.y, it.yaw) == (it0.x, it0.y, it0.yaw)  # the item stays where the eyes saw it
        bn, b0 = out.bin, seen.bin
        assert _push_out(_footprint(it.x, it.y, it.yaw, it.shape, it.dims), _footprint(bn.x, bn.y, bn.yaw, "box", bn.size)) is None
        # the near face moved back (by the overlap + 2 mm), the far side stayed
        assert 0.02 < b0.size[0] - bn.size[0] < 0.04
        assert abs((bn.x + bn.size[0] / 2) - (b0.x + b0.size[0] / 2)) < 1e-9
        assert (bn.y, bn.size[1]) == (b0.y, b0.size[1])
        assert any(s_.startswith("bin:") and name in s_ for s_ in said)
    # the look where the cube stood clear of the bin: nothing changed
    m = load(D / "scene_mirror_1446.yaml")
    r, _ = resolve_overlaps(m)
    assert r.bin == m.bin and (_cube(r, "obj_4").x, _cube(r, "obj_4").y) == (_cube(m, "obj_4").x, _cube(m, "obj_4").y)


def test_the_bins_face_moves_continuously_with_the_seen_position():
    meas = load(D / "scene.yaml")
    near = []
    for dx in np.arange(0.0, 0.02, 0.001):
        m = meas.model_copy(deep=True)
        _cube(m, "obj_2").x += float(dx)
        b = resolve_overlaps(m)[0].bin
        near.append(b.x - b.size[0] / 2)
    assert max(abs(np.diff(near))) < 0.0015  # 1 mm further in -> the face ~1 mm further back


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
    assert geo_family("r:side25@f1^12~") == geo_family("l:side25@f3^14") == "side25^10"
    assert geo_family("l:side25@f3^7") == geo_family("r:side25") == "side25"  # under one band: as at the middle
    assert geo_family("r:side25^35") == "side25^30" and geo_family("r:side25^95") == "side25^40"  # top band
    assert geo_family("r:topa") == geo_family("l:topb~") == "top"
    assert geo_family("r:side0@+35") == "side0@+35"
    assert geo_family("r:side50@f2") == "side50"
    # the search's sampled names round to the families it asks by (grasp_search._legacy), 12-15
    from roplay.motion.grasp_search import _legacy
    for n in ("r:side10@+50^23~", "r:side20@+35^35", "r:side25@-35~", "r:side30@+80^12~", "r:side50@+35^5~", "r:side10@+65"):
        assert geo_family(n) == geo_family("r:" + _legacy(n)), n
    assert geo_family("r:side10@+50^23~") == "side0@+35^20"
    # the depth past the middle (dNN) is its own family, and the search asks with it (12-15: a d15 can grip slipped;
    # before, a d-tagged name matched no ask)
    for n in ("r:side10@+20^23d15~", "r:side10@+20d15~", "r:side25@f1^12d15~"):
        assert geo_family(n) == geo_family("r:" + _legacy(n)), n
    assert geo_family("r:side10@+20^23d15~") == "side0@+35^20d15" != geo_family("r:side10@+20^23~")


def test_a_deep_grip_s_slip_counts_against_deep_grips_only():
    p = RealGripPrior([_rec("r:side10@+20^23d15~", "slipped", shape="cylinder", kind="can")])
    assert p.weight("l:side0@+35^27d15", "can", shape="cylinder") < 1.0
    assert p.weight("l:side0@+35^27", "can", shape="cylinder") == 1.0  # the grip at the middle depth: no data


def _rec(grip, result, shape="box", kind="cube"):
    return {"grip": grip, "result": result, "shape": shape, "kind": kind, "source": "robot"}


def test_real_outcomes_rank_held_families_up_and_slipped_down_within_bounds():
    p = RealGripPrior([_rec("r:topa", "held"), _rec("r:side25@f1^12~", "slipped"), _rec("r:side10@f0", "no_reach")])
    held, slipped = p.weight("l:topb~", "white cube", shape="box"), p.weight("r:side25@f3^14", "", shape="box")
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


def test_the_grasp_height_counts_12_15():
    """Real robot 12-14/15: cans and bottles held 10/10 gripped 23-35 mm above the middle, 1/6 at 0-17 mm. The height
    band is part of the family, so the prior ranks a high grip above a middle one from those outcomes."""
    recs = ([{"grip": f"r:side25@+35^{h}~", "result": "held", "shape": "cylinder", "kind": "thing"} for h in (23, 25, 34, 35)]
            + [{"grip": f"r:side25@+35^{h}", "result": "slipped", "shape": "cylinder", "kind": "thing"} for h in (11, 12, 17)])
    p = RealGripPrior(recs)
    hi, mid = p.weight("r:side25@+35^30", "thing", shape="cylinder"), p.weight("r:side25@+35^12", "thing", shape="cylinder")
    assert hi > 1.0 > mid
