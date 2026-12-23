"""sim2-realism (12-22): the nav sim bench's sensors, people, whole-body contact truth and the ping pong room."""

from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest

from roplay.runtime.navigation import sim_sensors as ss


# --- head depth -----------------------------------------------------------------------------------------------------------
def test_floor_card_render_unchanged_by_the_shared_noise_model():
    """floor_card.render's output pinned (taken before its noise moved to sim_sensors.depth_noise)."""
    from roplay.runtime.navigation import floor_card as fc

    want = {"floor": "b863b743bd8a6f38", "dark_floor": "6b405a497f4b4590", "glossy_floor": "24a9fe7edbe73af0",
            "table_beside": "c1d59178367d9729"}
    for name, h in want.items():
        d, _ = fc.render(fc.clear_scene(name), fc.joints_at(fc.CROUCH, 0.45, 0.1), (0.1, 0.2, 0.3),
                         rng=np.random.default_rng(7))
        assert hashlib.sha1(d.tobytes()).hexdigest()[:16] == h, name
    assert fc.NOISE_SD is ss.NOISE_SD and fc.FLYING_P == ss.FLYING_P and fc.LAG_S == ss.LAG_S  # (old names kept)


def test_measured_depth_noise_grows_with_range_and_has_holes():
    rng = np.random.default_rng(0)
    out = {}
    for z in (1.0, 3.0):
        d = ss.measured_depth(np.full((100, 160), z, np.float32), rng, 305.0, 80.0, 50.0)
        ok = d > 0
        out[z] = float(np.median(np.abs(d[ok] - np.median(d[ok]))))  # (robust: outliers are 5 % of range)
        assert 0.05 < 1 - ok.mean() < 0.2  # (10 % holes + range; measured 14 %)
    assert out[3.0] > 5 * out[1.0]  # (~z^2.3)
    far = ss.measured_depth(np.full((10, 10), 6.0, np.float32), rng, 305.0, 5.0, 5.0)
    assert not np.any(far > 0)  # (no reading past NOISE_RANGE)


# --- the LiDAR model ------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def house_sim():
    from roplay.runtime.navigation.house_twin import HouseSim

    s = HouseSim(seed=1)
    yield s
    s.close()


def test_lidar_without_a_model_is_as_before(house_sim):
    house_sim.lidar_model = None
    house_sim.rng = np.random.default_rng(3)
    a = house_sim.lidar((0.5, 0.0, 0.3), "lidar_front", 0.067)
    house_sim.rng = np.random.default_rng(3)
    b = house_sim.lidar((0.5, 0.0, 0.3), "lidar_front", 0.067)
    assert len(a) > 3000 and np.array_equal(a, b)


def test_material_hook_runs_before_the_lidar_model(house_sim):
    """sim2-world's hook (HouseSim.apply_material: hits {origin, dirs, dist, geomid}, a dropped ray dist < 0) feeds the
    LiDAR model: a material that drops every ray leaves no point but the robot's own body."""
    class DropAll:
        def lidar(self, sim, hits):
            assert set(hits) >= {"origin", "dirs", "dist", "geomid"}
            return dict(hits, dist=np.full(len(hits["dist"]), -1.0))
    house_sim.lidar_model = ss.LidarModel(self_occlusion=False)
    house_sim.material_fx = DropAll()
    try:
        assert len(house_sim.lidar((0.5, 0.0, 0.0), "lidar_front", 0.067)) == 0
    finally:
        house_sim.material_fx = None
    assert len(house_sim.lidar((0.5, 0.0, 0.0), "lidar_front", 0.067)) > 1000


def test_lidar_model_effects():
    rng = np.random.default_rng(0)
    # mixed points: a 1 m / 3 m edge on a 20 x 1 grid gives points in between
    dist = np.r_[np.full(10, 1.0), np.full(10, 3.0)]
    out = ss.edge_mixed(dist, (20, 1), rng, 1.0, 0.1)
    assert 1.0 < out[9] < 3.0 and out[5] == 1.0 and out[15] == 3.0
    # grazing incidence: noisier and often lost
    n = 4000
    d = np.c_[np.ones(n), np.zeros(n), np.zeros(n)]

    def hits(cos):
        nrm = np.c_[-np.full(n, cos), np.full(n, math.sqrt(1 - cos * cos)), np.zeros(n)]
        return ss.LidarHits(np.zeros(3), d, np.full(n, 2.0), np.zeros(n, np.int32), nrm, np.ones(n, bool), np.zeros(n))
    m = ss.LidarModel(dropout=0.0, mixed_p=0.0)
    head = ss.lidar_effects(hits(1.0), m, 0.02, rng)
    graze = ss.lidar_effects(hits(0.12), m, 0.02, rng)
    assert np.isfinite(head).all() and np.isfinite(graze).mean() < 0.7
    assert np.std(graze[np.isfinite(graze)]) > 2 * np.std(head)


def test_self_occlusion_from_the_body_model():
    from roplay.embodiment.profile import load_profile
    from roplay.perception.camera import quat_xyzw_to_mat

    P = load_profile("agibot_g2_omnipicker")
    xyz, part, names, vox = ss.body_voxels("hips_crouch")
    assert set(names) == {"torso", "head", "arm_l", "arm_r", "hand_l", "hand_r"} and len(xyz) > 1000
    for nm in P.lidars:
        lid = P.lidars[nm]
        tab = ss.self_table(lid.mount.t, quat_xyzw_to_mat(lid.mount.q))
        up = ss.self_range(np.array([[0.0, 0.0, 1.0]]), tab)  # (straight up from a corner: clear of the body? either way)
        assert up.shape == (1,)
        share = np.isfinite(tab[0]).mean()
        assert 0.0 <= share <= 1.0
    fwd = ss.self_range(np.array([[1.0, 0.0, 0.0]]), ss.self_table(P.lidars["lidar_front"].mount.t,
                                                                 quat_xyzw_to_mat(P.lidars["lidar_front"].mount.q)))
    assert not np.isfinite(fwd[0])  # (the front sensor's horizontal forward ray is never on the body)


# --- people ---------------------------------------------------------------------------------------------------------------
def _scene():
    from roplay.runtime.navigation.simbench_rooms import procedural

    return procedural(3)


def test_people_replace_boxes_and_walk():
    from roplay.runtime.navigation.simbench_people import People
    from roplay.runtime.navigation.simbench_rooms import WALKER

    sc = _scene()
    n_box = sum(1 for s in sc.house.solids if s.kind == "person")
    ppl = People(sc.house, 3)
    parts = [s for s in sc.house.solids if s.kind == "person"]
    assert len(parts) > n_box and all(not s.render for s in parts)
    assert ppl.xml.count("<geom") == len(parts)

    class FakeSim:  # (pose() only touches the model's geom arrays under the lock)
        import threading
        lock = threading.RLock()

        class mj:
            @staticmethod
            def mj_forward(m, d):
                pass

        class m:
            geom_pos = np.zeros((200, 3))
            geom_quat = np.zeros((200, 4))
        d = None
    ppl.gid = {g: list(range(len(st.names))) for g, st in ppl.state.items()}
    x0, y0 = ppl.centre(WALKER)
    t = 0.0
    legs = []
    for k in range(30):
        t += 0.05
        ppl.pose(FakeSim, WALKER, x0 + 0.05 * k, y0, t=t)
        legs.append(next(s for s in ppl.parts[WALKER] if s.name.endswith("l_knee_l_ank")).x - (x0 + 0.05 * k))
    st = ppl.state[WALKER]
    assert st.amount == 1.0 and st.phase > 2.0 and abs(st.heading) < 0.2
    assert max(legs) - min(legs) > 0.1  # (the shin swings back and forth relative to the body)


# --- whole-body contact ---------------------------------------------------------------------------------------------------
def test_body_contact_sees_an_arm_and_a_table_top():
    from roplay.runtime.navigation.house_twin import Solid
    from roplay.runtime.navigation.simbench_contact import BodyShell

    body = BodyShell("hips_crouch")
    pose = (0.0, 0.0, 0.0)
    clear = Solid("far", 3.0, 0.0, 0.2, 0.2, 0.0, 1.0)
    assert body.check(pose, [clear]).clear > 1.0
    left = Solid("post", 0.15, 0.40, 0.03, 0.03, 0.0, 1.5)  # a post just off the left arm (FK: arm_l out to y 0.37)
    hit = body.check(pose, [left])
    assert hit.clear <= 0.02 and hit.part in ("arm_l", "hand_l")
    top = Solid("top", 0.9, 0.0, 0.6, 0.6, 0.73, 0.76)  # a table top whose edge is over the base's front (x 0.30)
    hit = body.check(pose, [top])
    assert hit.clear <= 1e-6 and hit.part in ("torso", "arm_l", "arm_r", "hand_l", "hand_r")
    high = Solid("shelf", 0.9, 0.0, 0.6, 0.6, 1.80, 1.82)  # above the head (1.54 m): no contact
    assert body.check(pose, [high]).clear > 0.2


# --- the ping pong room ---------------------------------------------------------------------------------------------------
def test_pp_room_and_setup_stand():
    from roplay.runtime.navigation import simbench_tasks_pp as pp

    a, b = pp.pp_room(4), pp.pp_room(4)
    assert [s.name for s in a.house.solids] == [s.name for s in b.house.solids]  # (by seed)
    top = next(s for s in a.house.solids if s.name == pp.TOP_NAME)
    assert (round(2 * top.hx, 3), round(2 * top.hy, 3), top.z1) == (2.74, 1.525, 0.76)
    legs = [s for s in a.house.solids if s.name.startswith("pp_leg")]
    c, sn = math.cos(top.yaw), math.sin(top.yaw)
    along = [abs(c * (s.x - top.x) + sn * (s.y - top.y)) for s in legs]
    assert all(1.37 - 0.41 < u < 1.37 - 0.29 for u in along)  # (set in 0.30-0.40 m from the ends)
    assert len(a.doors) == 1 and 0.8 <= a.doors[0].width <= 0.95
    # the robot's spot: the end opposite the person, 0.764 m behind its end line, 0.30 m to its left, facing the table
    st = pp.setup_stand(0.0, 0.0, 0.0, (2.2, 0.1))
    assert st == pytest.approx((-(1.37 + 0.764), 0.30, 0.0))  # (facing +x: its left is +y)
    st = pp.setup_stand(0.0, 0.0, 0.0, (-2.2, 0.1))
    assert st[0] == pytest.approx(1.37 + 0.764) and st[1] == pytest.approx(-0.30) and abs(abs(st[2]) - math.pi) < 1e-9


def test_pp_top_is_above_the_lidar_obstacle_band():
    """The known risk (confirmed): the 0.76 m top is out of perception.lidar.OBSTACLE_BAND, only its legs are in it."""
    from roplay.perception.lidar import OBSTACLE_BAND
    from roplay.runtime.navigation import simbench_tasks_pp as pp

    sc = pp.pp_room(0)
    top = next(s for s in sc.house.solids if s.name == pp.TOP_NAME)
    assert top.z0 > OBSTACLE_BAND[1]
    assert all(s.z0 < OBSTACLE_BAND[1] for s in sc.house.solids if s.name.startswith("pp_leg"))


def test_pp_end_fix_is_off_by_default(monkeypatch):
    from roplay.runtime.navigation import table_eyes

    monkeypatch.delenv(table_eyes.END_FIX_ENV, raising=False)
    assert not table_eyes._end_fix_on()
    monkeypatch.setenv(table_eyes.END_FIX_ENV, "1")
    assert table_eyes._end_fix_on()


def test_emu_feed_sees_every_person_with_embeddings():
    """Follow's source with the detector emulated: the walker and the standing people, re-id embeddings beside them."""
    import types

    from roplay.runtime.navigation.simbench_people import EmuFeed
    from roplay.runtime.navigation.simbench_rooms import PersonSpec

    sc = _scene()
    rig = types.SimpleNamespace(sc=sc, people=None, w=types.SimpleNamespace(true=(sc.house.home[0], sc.house.home[1], 0.0)))
    feed = EmuFeed(rig, 0)
    assert feed.detect((0.0, 0.0, 0.0)) == ([], [], [])
    hx, hy = sc.house.home[:2]
    feed.walker = types.SimpleNamespace(xy=(hx + 1.5, hy), spec=PersonSpec("walker", hx + 1.5, hy))
    got = [feed.detect((0.0, 0.0, 0.0)) for _ in range(20)]
    assert all(len(p) == len(e) for p, _c, e in got)
    assert feed.stats["walker_dets"] >= 15  # (recall 0.94-0.99 in view)
