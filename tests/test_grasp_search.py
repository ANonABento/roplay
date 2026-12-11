"""The two-stage grasp search (roplay/motion/grasp_search.py, docs/research/grasp_search_1208.md): its batched
kinematics against MuJoCo, the sampler, the cheap filter, the time budget and the 'move closer' answer."""

import math
import time
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mink")
from roplay.sim.g2_model import G2_SRC, OUT_DIR  # noqa: E402

pytestmark = pytest.mark.skipif(not (G2_SRC.exists() or (OUT_DIR / "g2.xml").exists()), reason="no twin model")

ROOT = Path(__file__).resolve().parents[1]


def _scene(item_xy=(0.64, -0.12), bin_xy=(0.66, -0.55), shape="box", views=False):
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import BinMeas, ItemMeas, TableMeas, TabletopMeas, to_scene

    it = (ItemMeas(name="cube_0", kind="thing", shape="box", dims=[0.06, 0.06, 0.07], x=item_xy[0], y=item_xy[1],
                   yaw=0.3, mass=0.1) if shape == "box" else
          ItemMeas(name="can_0", kind="thing", shape="cylinder", dims=[0.03, 0.11], x=item_xy[0], y=item_xy[1], mass=0.2))
    meas = TabletopMeas(table=TableMeas(near_x=0.46, height=0.76, depth=0.9, length=1.6),
                        bin=BinMeas(x=bin_xy[0], y=bin_xy[1], size=(0.25, 0.2, 0.15), z=0.76), items=[it])
    r = SimRobot(scene=to_scene(meas), sensor_noise=False)
    sk = SimSkills(r, stationary=True, allow_torso=False)
    return r, sk, it.name


@pytest.fixture(scope="module")
def twin():
    return _scene()


def _propose(r, sk, item, arms=("right", "left"), spots=True, **kw):
    from roplay.motion.grasp_search import GraspSearch, bin_spots_of

    gs = GraspSearch(sk.gp)
    obj = next(o for o in sk.perceive("table") if o.object_id == item)
    yaw = None if obj.shape == "cylinder" else obj.pose[3]
    ex = obj.extents
    bx, by, byaw = r.base_pose()
    base_z = float(r.d.body(sk.P.base_frame).xpos[2])
    cb = np.array([obj.pose[0] - bx, obj.pose[1] - by, obj.pose[2] - base_z])  # (the base isn't turned here)

    def fit(opts):  # the finger fit, as GrabPlanner._plan hands it over
        return sk.gp.fit_fingers(opts, cb, ex, None if yaw is None else yaw - byaw, None)[0]

    t = time.perf_counter()
    prop = gs.propose(r.d.qpos.copy(), item, np.array(obj.pose[:3]), ex[2], min(ex[:2]), yaw, r.base_pose(), list(arms),
                      min(0.12, min(ex[:2]) + 0.03), footprint=None if yaw is None else ex[:2],
                      bin_spots=bin_spots_of(r) if spots else None, fit=fit, **kw)
    return prop, time.perf_counter() - t, gs


# --- kinematics ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("arm", ["right", "left"])
def test_batched_fk_is_mujocos(twin, arm):
    """The numpy chain (torso + arm, base_link frame) puts the TCP and every chain body exactly where MuJoCo does,
    the torso leaned too."""
    from roplay.motion.grasp_search import ArmChain

    r, sk, _ = twin
    m = sk.gp.m
    ch = ArmChain(m, sk.P, arm, r.d.qpos)
    rng = np.random.default_rng(0)
    d = mujoco.MjData(m)
    names = ch.names
    lo = np.array([sk.P.safe_range(j)[0] for j in names])
    hi = np.array([sk.P.safe_range(j)[1] for j in names])
    Q = rng.uniform(lo, hi, (12, len(names)))
    p, R, _ = ch.fk(Q)
    Rb, pb, _ = ch.frames(Q)
    base = m.body(sk.P.base_frame).id
    site = m.site(f"{sk.P.arms[arm].end_effector}_tcp").id
    for k in range(len(Q)):
        d.qpos[:] = r.d.qpos
        for n, v in zip(names, Q[k]):
            d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
        mujoco.mj_kinematics(m, d)
        Rw, tw = d.xmat[base].reshape(3, 3), d.xpos[base]
        np.testing.assert_allclose(p[k], Rw.T @ (d.site_xpos[site] - tw), atol=1e-9)
        np.testing.assert_allclose(R[k], Rw.T @ d.site_xmat[site].reshape(3, 3), atol=1e-9)
        for i, b in enumerate(ch.bodies):
            np.testing.assert_allclose(pb[k, i], Rw.T @ (d.xpos[b] - tw), atol=1e-9)


def test_batched_ik_reaches_reachable_poses_inside_the_safe_ranges(twin):
    """Targets made by FK from random safe arm poses: the batched IK (from the arm now, its warm starts) reaches
    nearly all of them to the arm IK's tolerances, and never leaves the safe ranges or breaks the |a|+|b| rules."""
    from roplay.motion.grasp_search import ArmChain, GraspSearch
    from roplay.motion.ik import POS_TOL, ROT_TOL

    r, sk, _ = twin
    ch = ArmChain(sk.gp.m, sk.P, "right", r.d.qpos)
    rng = np.random.default_rng(1)
    n = 200
    Qa = ch.project(rng.uniform(ch.lo, ch.hi, (n, 7)))
    T = np.repeat(ch.q_now[None, :ch.nt], n, 0)
    P, R, _ = ch.fk(ch.full(Qa, T))
    gs = GraspSearch(sk.gp)
    Q, pe, re = gs._solve(ch, P, R, T, ch.q_now[ch.nt:])
    ok = (pe <= POS_TOL) & (re <= ROT_TOL)
    assert ok.mean() > 0.8, ok.mean()
    assert (Q >= ch.lo - 1e-9).all() and (Q <= ch.hi + 1e-9).all()
    for ids, mx in ch.rules:
        assert (np.abs(Q[:, ids]).sum(1) <= mx + 1e-9).all()


# --- the sampler -----------------------------------------------------------------------------------------------
def test_sampler_covers_the_hand_made_families():
    """Every grip family the old planner offers (stance.pick_options) is among the sampled ones, same waypoints
    (round item and box), and every sampled frame is a rotation with the fingers level for a side grip."""
    from roplay.motion.grasp_search import PRE, sample
    from roplay.motion.stance import pick_options

    for yaw, h, fp in ((None, 0.12, None), (0.3, 0.07, (0.06, 0.06))):
        c = np.array([0.66, -0.15, 0.06])
        C = sample(c, h, 0.06, yaw, ["right"], {"right": np.array([0.09, -0.2])}, footprint=fp)
        assert len(set(C.names)) == len(C.names)
        old = pick_options(c, h, yaw, fp, face_mount=np.array([0.09, -0.2]))
        idx = {n: i for i, n in enumerate(C.names)}
        for o in old:
            n = o.name
            if n.startswith("top") and yaw is None:  # (round: top grips at 30-deg turns, the old 4 among them)
                continue
            assert n in idx, n
            i = idx[n]
            np.testing.assert_allclose(C.grasp[i], o.waypoints[1].pos, atol=1e-9)
            np.testing.assert_allclose(C.grasp[i] - PRE * C.R[i][:, 2], o.waypoints[0].pos, atol=1e-9)
            np.testing.assert_allclose(C.R[i], o.rotation(), atol=1e-9)
        for i in range(len(C)):
            np.testing.assert_allclose(C.R[i].T @ C.R[i], np.eye(3), atol=1e-9)
            assert np.linalg.det(C.R[i]) == pytest.approx(1.0)
            if not C.top[i]:
                assert abs(C.R[i][2, 1]) < 1e-9  # fingers close level across an upright item
            assert -1e-9 <= C.height[i] <= h / 2


def test_a_failed_grip_takes_its_neighbours_with_it():
    from roplay.motion.grasp_search import near_failed

    names = ["side10@+50^23~", "side10@+40^23", "side20@+50^23", "side10@+50^60", "top@30", "side30@+50"]
    got = near_failed(names, ["side10@+50^23"])
    assert got.tolist() == [True, True, False, False, False, False]
    assert near_failed(names, ["topf1"]).tolist() == [False, False, False, False, True, False]
    assert not near_failed(names, []).any()


def test_a_real_run_finds_the_rehearsed_grip_on_a_hair_taller_item():
    """The real pick asks for the rehearsal's grip by name; the grasp height in the name comes from the item's measured
    height, which a real run's look can give a hair different: the same grip at the nearest height (<= 6 mm) is it."""
    from roplay.motion.grasp_search import only_match, sample

    c = np.array([0.66, -0.15, 0.03])
    C1 = sample(c, 0.060, 0.06, 0.3, ["right"], {"right": np.array([0.09, -0.2])}, footprint=(0.06, 0.06))
    C2 = sample(c, 0.063, 0.06, 0.3, ["right"], {"right": np.array([0.09, -0.2])}, footprint=(0.06, 0.06))
    moved = [n for n in C1.names if n.startswith("side60@f0^") and not n.endswith("~") and n not in C2.names]
    assert moved  # the name moved with the height ...
    named = moved[0]
    got = only_match(C2, "r:" + named)
    assert len(got) == 1 and C2.names[got[0]].split("^")[0] == named.split("^")[0]  # ... the grip didn't
    assert only_match(C2, "r:side60@f0^60") == []  # (nothing near that height)


def test_distance_field_reads_the_scene_within_its_cell(twin):
    """The stage-1 field's distances against MuJoCo's own (a sphere probe), within one cell; the item is left out."""
    from roplay.motion.grasp_search import FIELD_RES, WorldField

    r, sk, item = twin
    m, d = sk.gp.m, r.d
    f = WorldField(m, d, (item,), (0.2, -0.8, 0.5), (1.3, 0.8, 1.2))
    rng = np.random.default_rng(2)
    P = np.column_stack([rng.uniform(0.4, 1.0, 300), rng.uniform(-0.6, 0.4, 300), rng.uniform(0.78, 1.0, 300)])
    got = f(P)
    skip = ("arm_", "gripper_", "body_", "head_", "base_link", "chassis", item)
    world = [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g])
             and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE and not m.body(m.geom_bodyid[g]).name.startswith(skip)]
    for k in range(0, 300, 10):
        best = min(_point_dist(m, d, g, P[k]) for g in world)
        if best < 0.1:
            assert abs(float(got[k]) - best) <= 1.5 * FIELD_RES, (P[k], got[k], best)


def _point_dist(m, d, g, p):
    """Distance from point p to a box geom (the scene's are boxes)."""
    R = d.geom_xmat[g].reshape(3, 3)
    q = np.abs(R.T @ (p - d.geom_xpos[g])) - m.geom_size[g]
    return float(np.linalg.norm(np.maximum(q, 0)) + min(q.max(), 0))


# --- the filter, the budget ------------------------------------------------------------------------------------
def test_kept_grips_are_reachable_clear_and_seeded(twin):
    """Every kept grip: its stage-1 seed puts the hand on its pre-grasp (the arm IK's tolerances), and the planner's
    own exact checks pass it (stage 2's _verify) -- the first one, in this open scene."""
    from roplay.motion.ik import POS_TOL

    r, sk, item = twin
    prop, dt, gs = _propose(r, sk, item)
    assert prop.options, prop.report
    assert prop.move_closer is None
    for o, seed in zip(prop.options, prop.seeds):
        ik = sk.gp.iks[o.arm]
        ik.sync(r.d.qpos)
        p, _ = ik.fk(seed, frame="base")
        assert np.linalg.norm(p - o.waypoints[0].pos) <= POS_TOL
    assert prop.scores == sorted(prop.scores, reverse=True) or prop.report.get("back_mm")


def test_stage1_budget():
    """Stage 1 for both arms on a round item (the most candidates), the scene's field already built (a look's later
    tries): well under the rehearsal it replaces (the old planner's plan step alone took 15-50 s on the 12-08 looks).
    The Mac's bound, generous for a loaded machine; docs/research/grasp_search_1208.md has the measured numbers and
    the Thor's."""
    from roplay.motion import grasp_search as G

    r, sk, item = _scene(shape="cylinder")
    _propose(r, sk, item)  # (the field, the surface points)
    w0 = G.IK_WORK[0]
    prop, dt, gs = _propose(r, sk, item)
    # the work, machine-independent (batched-IK row-iterations: ~1-2 s per 100 k on the Mac, unloaded), and a wall
    # bound loose enough for a shared, loaded machine
    assert G.IK_WORK[0] - w0 < 250_000, (G.IK_WORK[0] - w0, prop.report.get("ms"))
    assert dt < 60.0, (dt, prop.report.get("ms"))  # (a sanity bound only: the Mac is shared)
    assert prop.report["sampled"] >= 1000  # thousands of candidates across both arms


def test_the_planner_hook_is_switchable(monkeypatch):
    from roplay.motion import grasp_search

    monkeypatch.setenv("ROPLAY_GRASP_SEARCH", "0")
    assert grasp_search.attach(object()) is None
    monkeypatch.setenv("ROPLAY_GRASP_SEARCH", "1")
    assert grasp_search.attach(type("G", (), {})()) is not None


# --- move closer -----------------------------------------------------------------------------------------------
def test_an_item_out_of_reach_says_how_far_to_come():
    """An item well past the arms' reach: no grip, and 'move closer' by about what it lacks (the arms reach ~0.85 m
    of base_link from this crouch); fast (no rehearsal)."""
    from roplay.motion.grasp_search import MoveCloser

    r, sk, item = _scene(item_xy=(1.12, -0.10), bin_xy=(0.66, -0.55))
    prop, dt, _ = _propose(r, sk, item)
    assert not prop.options
    mc = prop.move_closer
    assert isinstance(mc, MoveCloser) and mc.what == "item"
    assert mc.by_m is not None and 0.1 <= mc.by_m <= 0.5, mc
    msg = mc.say()
    assert msg.startswith("too far") and f"~{int(math.ceil(mc.by_m * 100))} cm closer" in msg
    assert dt < 60.0  # (a sanity bound: the Mac is shared; ~1 s unloaded)


def test_a_bin_out_of_reach_says_how_far_it_must_come():
    r, sk, item = _scene(item_xy=(0.62, -0.10), bin_xy=(1.45, -0.10))
    prop, dt, _ = _propose(r, sk, item)
    assert not prop.options
    mc = prop.move_closer
    assert mc is not None and mc.what == "bin", prop.report
    assert mc.by_m is not None and mc.by_m > 0.2
    assert "the bin" in mc.say()


def test_a_plan_that_cant_reach_says_so_in_its_notes():
    """Through the planner (the hook in GrabPlanner._plan): the pick's 'why' is the move-closer line."""
    r, sk, item = _scene(item_xy=(1.12, -0.10), bin_xy=(0.66, -0.55))
    from roplay.motion.grasp_search import bin_spots_of

    if sk.gp.search is None:
        pytest.skip("grasp search switched off in this environment")
    sk.gp.search.bin_spots = bin_spots_of(r)
    obj = next(o for o in sk.perceive("table") if o.object_id == item)
    ex = obj.extents
    plan = sk.gp.plan(r.d.qpos.copy(), item, np.array(obj.pose[:3]), ex[2], min(ex[:2]), obj.pose[3], r.base_pose(),
                      r.venue, arm_q=sk._arm_q(), torso_now=sk._torso_q(), footprint=ex[:2], kind="thing")
    assert not plan.ok and plan.notes[-1].startswith("too far")
