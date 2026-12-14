"""Short items on the table (12-11 mat: 40 mm balls, a 47 mm sock, a 10 mm screw never planned; docs/research/
short_items_1211.md): the finger fit keeps the ghost check's gap from what the item stands on, a box closed across its
long side is fitted whole, and an item the arms reach is never called 'too far'."""

from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mink")
from roplay.sim.g2_model import G2_SRC, OUT_DIR  # noqa: E402

pytestmark = pytest.mark.skipif(not (G2_SRC.exists() or (OUT_DIR / "g2.xml").exists()), reason="no twin model")

ROOT = Path(__file__).resolve().parents[1]


def _scene(item):
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import BinMeas, TableMeas, TabletopMeas, to_scene

    meas = TabletopMeas(table=TableMeas(near_x=0.46, height=0.76, depth=0.9, length=1.6),
                        bin=BinMeas(x=0.66, y=-0.55, size=(0.25, 0.2, 0.15), z=0.76), items=[item])
    r = SimRobot(scene=to_scene(meas), sensor_noise=False)
    return r, SimSkills(r, stationary=True, allow_torso=False)


def _ball(x=0.64, y=-0.12):
    from roplay.sim.tabletop import ItemMeas

    return ItemMeas(name="ball_0", kind="thing", shape="cylinder", dims=[0.0225, 0.037], x=x, y=y, mass=0.03)


def _box(dims, x=0.64, y=-0.12, yaw=0.0, name="box_0"):
    from roplay.sim.tabletop import ItemMeas

    return ItemMeas(name=name, kind="thing", shape="box", dims=list(dims), x=x, y=y, yaw=yaw, mass=0.05)


def _base(r, sk, obj):
    bx, by, byaw = r.base_pose()
    base_z = float(r.d.body(sk.P.base_frame).xpos[2])
    return np.array([obj.pose[0] - bx, obj.pose[1] - by, obj.pose[2] - base_z]), base_z


def test_a_short_items_top_grips_keep_the_table_gap():
    """A 45 mm x 37 mm round item: every top grip the finger fit places keeps the ghost check's gap (the rehearsal
    gate's 20 mm) between the gripper's lowest point and the table, and so passes the ghost's sweep -- before the fix
    the fit held it as deep as the fingers allow, fingertips 6 mm over the table, and the ghost refused every one."""
    from roplay.motion import clearance
    from roplay.motion.clearance import Clearance, ghost_lowest
    from roplay.motion.stance import clear_options, floor_gap, pick_options

    r, sk = _scene(_ball())
    obj = next(o for o in sk.perceive("table") if o.object_id == "ball_0")
    cb, base_z = _base(r, sk, obj)
    ex = obj.extents
    bottom = cb[2] - ex[2] / 2
    gp = sk.gp
    tops = [o for o in pick_options(cb, ex[2], None, None) if o.name.startswith("top")]
    for o in tops:
        o.arm, o.width = "right", min(ex[:2])
    kept, why = gp.fit_fingers(tops, cb, ex, None)
    assert kept, why
    d = mujoco.MjData(gp.m)
    d.qpos[:] = r.d.qpos
    mujoco.mj_kinematics(gp.m, d)
    for o in kept:
        assert o.open_m is not None and o.back_m > 0.0  # (backed out of the hand for the table)
        Rb = o.rotation()
        ghost = gp.ghost("right", round(o.open_m, 4))
        low = float(o.waypoints[1].pos[2]) + ghost_lowest(ghost, Rb)
        assert low >= bottom + floor_gap() >= bottom + clearance.GAP, (o.name, low - bottom)
        cl = Clearance(gp.m, d, ghost, np.array(obj.pose[:3]))
        keep, notes = clear_options([o], cl, r.base_pose(), base_z, ("ball_0",))
        assert keep == [0], notes


def test_ghost_lowest_is_the_ghosts_own_lowest_point():
    """ghost_lowest against the ghost parts' own geometry placed in MuJoCo (meshes: their vertices; the wrist's
    spheres: centre - radius), for a few turns of the hand."""
    from roplay.motion.clearance import ghost_lowest
    from roplay.motion.grasp_search import _frame

    r, sk = _scene(_ball())
    parts = sk.gp.ghost("left", 0.07)
    for a, f in (((0, 0, -1.0), (1.0, 0, 0)), ((0.6, 0.2, -0.77), (0, 1.0, 0)), ((1.0, 0, 0), (0, 1.0, 0))):
        R = _frame(np.array(a, float) / np.linalg.norm(a), np.array(f, float))
        want = np.inf
        for p in parts:
            if p.vert is not None:
                want = min(want, float(((p.vert @ p.rot.T + p.pos) @ R.T)[:, 2].min()))
            else:  # (the wrist links: spheres)
                assert p.type == int(mujoco.mjtGeom.mjGEOM_SPHERE)
                want = min(want, float((R @ p.pos)[2] - p.size[0]))
        assert ghost_lowest(parts, R) == pytest.approx(want, abs=1e-12)


def test_a_box_closed_across_its_long_side_is_fitted_whole():
    """An 82 x 43 x 46 mm box (the sock): a grip closing across its 82 mm side fits between the open fingers and gets
    a finger fit (before: taken for a part pinch -- no fit, the ghost opened at 43 + 30 mm onto the 82 mm box). A 13 cm
    side doesn't fit the opening: still a part pinch, as before."""
    from roplay.motion.stance import pick_options

    for long_side, fitted in ((0.082, True), (0.13, False)):
        r, sk = _scene(_box((long_side, 0.043, 0.046)))
        obj = next(o for o in sk.perceive("table") if o.object_id == "box_0")
        cb, _ = _base(r, sk, obj)
        ex = obj.extents
        yaw = obj.pose[3] - r.base_pose()[2]
        opts = [o for o in pick_options(cb, ex[2], yaw, ex[:2]) if o.name.startswith("top")]
        for o in opts:
            o.arm, o.width = "right", min(ex[:2])
        kept, _ = sk.gp.fit_fingers(opts, cb, ex, yaw)
        # the grips whose fingers close along the box's x (its long side)
        across = [o for o in kept if abs(float(o.rotation()[:, 1] @ np.array([np.cos(yaw), np.sin(yaw), 0.0]))) > 0.9]
        if fitted:
            assert across and all(o.open_m is not None and o.open_m >= long_side for o in across), \
                [(o.name, o.open_m) for o in across]
        else:
            assert all(o.open_m is None for o in across)  # (kept unfitted: a part pinch)


def test_a_flat_item_within_reach_is_not_called_far():
    """A 10 mm screw 0.68 m out: no grip holds it with the fingers 20 mm over the table, and the plan says so -- not
    'too far: out of reach for every grip; move ~1 cm closer' (stage 1's clearance filter had dropped every grip, and
    that was read as the arms not reaching it)."""
    r, sk = _scene(_box((0.065, 0.014, 0.010), x=0.68, y=-0.13, name="screw_0"))
    from roplay.motion.grasp_search import bin_spots_of

    if sk.gp.search is None:
        pytest.skip("grasp search switched off in this environment")
    sk.gp.search.bin_spots = bin_spots_of(r)
    obj = next(o for o in sk.perceive("table") if o.object_id == "screw_0")
    ex = obj.extents
    plan = sk.gp.plan(r.d.qpos.copy(), "screw_0", np.array(obj.pose[:3]), ex[2], min(ex[:2]), obj.pose[3], r.base_pose(),
                      r.venue, arm_q=sk._arm_q(), torso_now=sk._torso_q(), footprint=ex[:2], kind="thing")
    assert not plan.ok
    text = " ".join(plan.notes)
    assert "out of reach" not in text and "closer" not in text, plan.notes
    assert sk.gp.search.last.get("move_closer") is None


def test_a_40mm_ball_plans():
    """The 12-11 mat's ping pong ball (45 x 37 mm as the eyes fit it) in the open: the planner finds a grip (0/24 on
    the mat before: 'no clear approach')."""
    from roplay.motion.grasp_search import bin_spots_of

    r, sk = _scene(_ball())
    if sk.gp.search is not None:
        sk.gp.search.bin_spots = bin_spots_of(r)
    obj = next(o for o in sk.perceive("table") if o.object_id == "ball_0")
    ex = obj.extents
    plan = sk.gp.plan(r.d.qpos.copy(), "ball_0", np.array(obj.pose[:3]), ex[2], min(ex[:2]), None, r.base_pose(),
                      r.venue, arm_q=sk._arm_q(), torso_now=sk._torso_q(), kind="thing")
    assert plan.ok, plan.notes[-6:]
