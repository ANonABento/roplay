"""sim2-world: materials table, world knobs, archetypes, perturbations (pure parts + a tiny MuJoCo cast)."""

import math

import numpy as np
import pytest

from roplay.runtime.navigation import simbench_materials as M
from roplay.runtime.navigation.house_twin import House, Solid


def _params(severity=0.5, seed=0):
    return M.sample_params(np.random.default_rng(seed), severity)


def test_every_param_has_a_source_class_and_range():
    for mat, ps in M.TABLE.items():
        assert mat in M.MAT_ID
        for key, p in ps.items():
            assert p.src in ("published", "measured", "guess"), (mat, key)
            assert p.lo <= p.hi
    assert {r["src"] for r in M.table_rows()} <= {"published", "measured", "guess"}


def test_glass_returns_head_on_and_passes_at_grazing():
    pr = _params()
    rng = np.random.default_rng(1)
    n = 4000
    ids = np.full(n, M.MAT_ID["glass"])
    head_on = M.lidar_outcome(ids, np.full(n, 2.0), np.ones(n), pr, rng)
    grazing = M.lidar_outcome(ids, np.full(n, 2.0), np.full(n, math.cos(math.radians(60))), pr, rng)
    assert (head_on == 0).mean() > 0.15  # some direct returns near normal
    assert (grazing == 2).mean() > 0.99  # almost all pass through at 60 deg
    assert set(np.unique(grazing)) <= {0, 2}


def test_mirror_ghosts_dark_drops_matte_untouched():
    pr = _params(1.0)
    rng = np.random.default_rng(2)
    n = 2000
    mir = M.lidar_outcome(np.full(n, M.MAT_ID["mirror"]), np.full(n, 2.0), np.full(n, 0.5), pr, rng)
    assert (mir == 3).mean() > 0.6
    dark = M.lidar_outcome(np.full(n, M.MAT_ID["dark"]), np.full(n, 4.0), np.ones(n), pr, rng)
    assert 0.0 < (dark == 1).mean() < 0.5
    matte = M.lidar_outcome(np.full(n, M.MAT_ID["matte"]), np.full(n, 4.0), np.full(n, 0.1), pr, rng)
    assert (matte == 0).all()
    miss = M.lidar_outcome(np.full(n, -1), np.zeros(n), np.ones(n), pr, rng)
    assert (miss == 0).all()


def test_depth_effect_holes_and_scale():
    pr = _params()
    rng = np.random.default_rng(3)
    n = 5000
    keep, scale, sig = M.depth_effect(np.full(n, M.MAT_ID["dark"]), rng, pr)
    assert 0.4 < 1 - keep.mean() < 0.95
    keep, scale, sig = M.depth_effect(np.full(n, M.MAT_ID["mirror"]), rng, pr)
    assert (scale >= 1.0).all() and scale.max() > 1.2
    keep, scale, sig = M.depth_effect(np.full(n, M.MAT_ID["sunlit"]), rng, pr)
    assert (sig > 1).all() and keep.mean() < 0.8
    keep, scale, sig = M.depth_effect(np.full(n, -1), rng, pr)
    assert keep.all() and (scale == 1).all()


def test_severity_moves_params_to_the_harsh_end():
    lo = [_params(0.0, s)["glass"]["lidar_hit_p0"] for s in range(20)]
    hi = [_params(1.0, s)["glass"]["lidar_hit_p0"] for s in range(20)]
    assert np.mean(hi) < np.mean(lo)  # harsher: fewer glass returns
    assert np.mean([_params(1.0, s)["dark"]["depth_hole"] for s in range(20)]) > np.mean(
        [_params(0.0, s)["dark"]["depth_hole"] for s in range(20)])


def test_floor_regions_and_segment_box():
    regs = [M.FloorRegion("rug", (0, 1, 0, 1)), M.FloorRegion("sunlit", (0.5, 2, 0, 1))]
    ids = M.floor_material(regs, "tile", np.array([0.2, 0.7, 3.0]), np.array([0.5, 0.5, 0.5]))
    assert list(ids) == [M.MAT_ID["carpet"], M.MAT_ID["sunlit"], M.MAT_ID["glossy"]]
    assert M.floor_kind_at(regs, "tile", 0.7, 0.5) == "rug"  # (sunlit: sensor only)
    glass = Solid("g", 2.0, 0.0, 0.006, 1.0, 0.0, 2.0)
    hit = M.segment_hits_box(np.array([0.0, 0.0, 1.5]), np.array([[4.0, 0.0, 0.0], [1.0, 0.0, 0.0], [4.0, 3.0, 0.0]]),
                             glass)
    assert list(hit) == [True, False, False]


def test_knobs_deterministic_and_bucketed():
    from roplay.runtime.navigation.simbench_worlds import KNOB_RANGES, sample_knobs

    a, b = sample_knobs(5, "office"), sample_knobs(5, "office")
    assert a == b and a != sample_knobs(5, "cafe")
    d = a.to_dict()
    for k in ("severity", "rugs", "glass", "overhangs", "narrow_m", "clutter", "lidar_tilt_deg"):
        assert k in d and k in KNOB_RANGES
    assert set(a.buckets()) >= {"kind", "floor", "narrow", "glass", "overhang", "tilt", "clutter"}


@pytest.mark.parametrize("src", ["office", "cafe", "corridor", "lobby", "warehouse", "proc2"])
def test_world_sources_build_deterministic(src):
    from roplay.runtime.navigation.simbench_rooms import scenario

    a, b = scenario(src, 3), scenario(src, 3)
    assert [(s.name, round(s.x, 6), s.material) for s in a.house.solids] == [
        (s.name, round(s.x, 6), s.material) for s in b.house.solids]
    assert set(a.stations) == {"conveyor belt", "shelf", "table"}
    assert a.world is not None and set(a.world.expect.values()) <= {"reach", "refuse"}
    assert a.summary()["world"]["knobs"]["kind"] == src
    # rugs / sills / cables are floor features: never a footprint (no contact)
    assert not any(s.kind == "floor_feature" for s in a.house.footprints())


def test_narrow_below_refuse_width_is_expected_refuse():
    from roplay.runtime.navigation.simbench_rooms import procedural
    from roplay.runtime.navigation.simbench_worlds import perturb, sample_knobs

    for seed in range(40):
        sc = procedural(seed)
        if not sc.doors:
            continue
        kn = sample_knobs(seed, "proc2")
        kn.narrow_m = 0.66
        perturb(sc, kn)
        if sc.world.added.get("narrowed"):
            assert min(sc.world.doors_clear) == pytest.approx(0.66)
            st_rooms = {st.room for st in sc.stations.values()}
            if len(st_rooms) > 1:  # a station behind the door: refuse
                assert "refuse" in sc.world.expect.values()
            return
    pytest.skip("no narrowed door in 40 seeds")


def test_material_fx_glass_passes_and_mirror_ghost():
    pytest.importorskip("mujoco")
    from roplay.runtime.navigation.house_twin import HouseSim

    S = [Solid("glass", 2.0, 0.0, 0.006, 2.0, 0.0, 2.0, kind="wall"),
         Solid("back", 4.0, 0.0, 0.05, 2.0, 0.0, 2.0, kind="wall")]
    house = House([(-1.0, 5.0, -2.5, 2.5)], S, [], (0.0, 0.0, 0.0), {})
    sim = HouseSim(house, seed=0)
    pr = _params(0.5)
    pr["glass"]["lidar_hit_p0"] = 0.0  # all pass
    sim.material_fx = M.MaterialFx(sim, {"glass": "glass"}, pr, "wood", seed=0)
    dirs = np.array([[1.0, 0.0, 0.0], [math.cos(0.5), math.sin(0.5), 0.0]])
    n = len(dirs)
    gid, dist = np.zeros(n, np.int32), np.zeros(n)
    origin = np.array([0.0, 0.0, 0.3])
    sim.mj.mj_multiRay(sim.m, sim.d, origin, dirs.ravel().copy(), None, 1, -1, gid, dist, None, n, 12.0)
    assert dist[0] == pytest.approx(2.0 - 0.006, abs=1e-3)
    out = sim.apply_material({"origin": origin, "dirs": dirs, "dist": dist, "geomid": gid})
    assert out["dist"][0] == pytest.approx(4.0 - 0.05, abs=1e-3)  # through the glass to the wall behind
    # mirror: the back wall a mirror that never returns directly -> the phantom is farther than the wall
    pr2 = _params(0.5)
    pr2["mirror"].update(lidar_hit_p0=0.0, lidar_ghost=1.0)
    sim.material_fx = M.MaterialFx(sim, {"glass": "glass", "back": "mirror"}, pr2, "wood", seed=0)
    grp = np.ones(6, np.uint8)
    grp[M.GLASS_GROUP] = 0  # (cast past the glass: the mirror's own hit)
    sim.mj.mj_multiRay(sim.m, sim.d, origin, dirs.ravel().copy(), grp, 1, -1, gid, dist, None, n, 12.0)
    assert dist[0] == pytest.approx(3.95, abs=1e-3)
    out = sim.apply_material({"origin": origin, "dirs": dirs, "dist": dist, "geomid": gid})
    assert out["dist"][0] > 4.0 or out["dist"][0] < 0  # a ghost behind the mirror (or none if the bounce found nothing)
