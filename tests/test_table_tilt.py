"""The twin's table top tilted as the eyes measured it (12-15: the real table reads 1.4-2.1 deg since the 12-10 table
change; a level twin put its near-right edge ~10 mm low), the eyes' tilt hand-over (objects.table_tilt: trusted
fit, else level and why), and the calibration check's split: the tilt is scene info, the floor check runs on a
large central floor patch only (scene.floor_check)."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from roplay.sim.tabletop import BinMeas, ItemMeas, TableMeas, TabletopMeas
from roplay.sim.venue import quat_z_to, tilt_from_normal, tilt_normal

PITCH, ROLL = math.radians(1.5), math.radians(0.65)  # about the real 12-15 table's


def _meas(pitch=PITCH, roll=ROLL, yaw=0.0):
    t = TableMeas(near_x=0.49, height=0.78, depth=0.61, length=1.25, y=0.01, yaw=yaw, pitch=pitch, roll=roll)
    items = [ItemMeas(name="can_0", kind="can", shape="cylinder", dims=[0.033, 0.122], x=0.70, y=-0.15),
             ItemMeas(name="cube_0", kind="cube", shape="box", dims=[0.055, 0.055, 0.055], x=0.75, y=0.12, yaw=0.4)]
    return TabletopMeas(table=t, bin=BinMeas(x=0.86, y=-0.41, size=(0.37, 0.28, 0.12), z=0.782), items=items)


def test_tilt_math_round_trips():
    for p, r in ((PITCH, ROLL), (-0.03, 0.02), (0.0, 0.0)):
        n = tilt_normal(p, r)
        assert np.isclose(np.linalg.norm(n), 1.0)
        assert np.allclose(tilt_from_normal(n), (p, r))
        assert np.allclose(tilt_from_normal(-n), (p, r))  # a downward normal is the same plane
        q = np.asarray(quat_z_to(n))
        w, v = q[0], q[1:]  # rotate +z by q
        z = np.array([0.0, 0.0, 1.0])
        rz = z + 2 * w * np.cross(v, z) + 2 * np.cross(v, np.cross(v, z))
        assert np.allclose(rz, n)


def test_level_table_dumps_as_before_and_tilt_round_trips():
    lv = TableMeas(near_x=0.5, height=0.76).model_dump()
    assert not {"pitch", "roll", "tilt_fit", "yaw"} & set(lv)
    t = TableMeas(near_x=0.5, height=0.76, pitch=PITCH, roll=ROLL, tilt_fit={"how": "x", "points": 5000})
    back = TableMeas.model_validate(t.model_dump())
    assert back.pitch == PITCH and back.roll == ROLL and back.tilt_fit["points"] == 5000
    assert TableMeas(near_x=0.5, height=0.76).tilt_receipt()["built"] == "level"
    r = t.tilt_receipt()
    assert r["built"] == "tilted" and abs(r["tilt_deg"] - 1.63) < 0.02


def test_top_at_is_the_plane():
    t = _meas().table
    cx, cy = t.centre()
    assert math.isclose(float(t.top_at(cx, cy)), t.height)
    # +pitch: the top falls away from the robot; +roll: it falls to the left -> the near right corner is highest
    near_r, far_l = float(t.top_at(t.near_x, -0.4)), float(t.top_at(t.near_x + t.depth, 0.4))
    assert near_r > t.height > far_l
    n = tilt_normal(t.pitch, t.roll)
    for x, y in ((0.5, -0.4), (1.0, 0.5)):  # every point on the top is on the plane through the centre
        p = np.array([x, y, float(t.top_at(x, y))]) - np.array([cx, cy, t.height])
        assert abs(p @ n) < 1e-9


mujoco = pytest.importorskip("mujoco")
from roplay.sim.g2_model import G2_SRC  # noqa: E402

needs_model = pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")


def _top_corners(m, d, geom):
    R = d.geom_xmat[geom].reshape(3, 3)
    hx, hy, hz = m.geom_size[geom]
    return [d.geom_xpos[geom] + R @ np.array([sx * hx, sy * hy, hz]) for sx in (-1, 1) for sy in (-1, 1)], R[:, 2]


@needs_model
@pytest.mark.parametrize("yaw", [0.0, 0.3])
def test_twin_builds_the_measured_top(yaw):
    from roplay.sim.scene import build_scene
    from roplay.sim.tabletop import to_scene

    meas = _meas(yaw=yaw)
    t = meas.table
    m, d = build_scene(to_scene(meas, 0, fail_safe=False))
    mujoco.mj_forward(m, d)
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_work_geom")
    corners, up = _top_corners(m, d, g)
    assert np.allclose(up, tilt_normal(t.pitch, t.roll), atol=1e-9)  # world frame, whatever the table's yaw
    for c in corners:  # the top face is the measured plane, corner by corner
        assert abs(c[2] - float(t.top_at(c[0], c[1]))) < 1e-6
    ex = {tuple(np.round(c[:2], 6)) for c in corners}
    exp = {tuple(np.round(c, 6)) for c in t.corners()}  # its outline where it was seen (to within the tilt's cosine)
    assert max(min(math.dist(a, b) for b in exp) for a in ex) < 1e-3
    # items start flat on the top 1 mm over it; build_scene settles them (0.5 s): they land flat, on the top, where
    # the eyes saw them (no slide, no rock)
    sc = to_scene(meas, 0, fail_safe=False)
    for it, si in zip(meas.items, sc.items):
        b = m.body(it.name)
        z_axis = d.xmat[b.id].reshape(3, 3)[:, 2]
        assert np.allclose(z_axis, up, atol=2e-4)  # (flat on it: within 0.01 deg)
        h = it.dims[1] if it.shape == "cylinder" else it.dims[2]
        foot = d.xpos[b.id] - up * h / 2
        assert abs(foot[2] - float(t.top_at(foot[0], foot[1]))) < 5e-4
        assert math.dist(d.xpos[b.id][:2], (it.x, it.y)) < 1e-3  # (x, y): its centre, as the eyes fit it


@needs_model
def test_planner_sees_the_item_the_eyes_measured():
    """One item model: what the planner is told of an item standing on the tilted top (SimSkills.perceive, the
    rehearsal's and the real pick's mirror) is the eyes' own numbers -- its size (not a box grown by the lean) and its
    centre -- while the twin stands that same item along the top's normal."""
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import to_scene

    meas = _meas()
    r = SimRobot(scene=to_scene(meas, 0, fail_safe=False), sensor_noise=False)
    seen = {o.object_id: o for o in SimSkills(r, stationary=True, allow_torso=False).perceive("table")}
    for it in meas.items:
        o = seen[it.name]
        size = [2 * it.dims[0]] * 2 + [it.dims[1]] if it.shape == "cylinder" else list(it.dims)
        assert np.allclose(o.extents, size, atol=1e-9)
        assert math.dist(o.pose[:2], (it.x, it.y)) < 1e-3


def test_eyes_fit_a_standing_item_in_the_tables_frame():
    """A tall box standing on a 3 deg top: fitted upright its footprint holds the lean (h sin(tilt) too wide: the
    twin, standing it tilted, would count the tilt twice); fit_seen fits it in the table's frame: its own size, its
    centre where it is."""
    from roplay.perception.eyes.objects import EDGE_PX, BOX_EDGE_PX, RIM_EDGE_PX, _depth_fx, fit_seen, fit_shape

    rng = np.random.default_rng(3)
    pitch, roll = math.radians(2.5), math.radians(1.5)
    n = tilt_normal(pitch, roll)
    q = np.asarray(quat_z_to(n))
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    top0 = 0.78
    d = -top0 * n[2]  # the plane through (0, 0, 0.78)
    surf = SimpleNamespace(normal=n, d=d, n_points=60000, residual_m=0.002,
                           height_at=lambda xy: float(-(d + n[0] * xy[0] + n[1] * xy[1]) / n[2]))
    eye = np.array([0.0, 0.0, 1.45])
    T = np.eye(4)
    T[:3, 3] = eye
    view = SimpleNamespace(T_color=T, work_surface=surf)
    sx, sy, h, fx, fy = 0.06, 0.06, 0.15, 0.75, -0.05
    foot = np.array([fx, fy, surf.height_at((fx, fy))])
    k = 1500
    top = np.c_[rng.uniform(-sx / 2, sx / 2, k), rng.uniform(-sy / 2, sy / 2, k), np.full(k, h)]
    front = np.c_[np.full(k, -sx / 2), rng.uniform(-sy / 2, sy / 2, k), rng.uniform(0.008, h, k)]
    side = np.c_[rng.uniform(-sx / 2, sx / 2, k), np.full(k, sy / 2), rng.uniform(0.008, h, k)]
    local = np.concatenate([top, front, side])
    p = local @ R.T + foot + rng.normal(0, 0.0008, (3 * k, 3))
    centre = foot + n * h / 2
    sz = surf.height_at(np.median(p[:, :2], 0))
    up = fit_shape(p, sz, eye, edge_px=EDGE_PX, depth_fx=_depth_fx(), box_edge_px=BOX_EDGE_PX, rim_edge_px=RIM_EDGE_PX,
                   superquadric=False)
    tf = fit_seen(view, p, sz)
    lean = h * math.sin(math.radians(3.0))  # ~7.6 mm at this tilt
    assert max(up["extents"][:2]) > max(tf["extents"][:2]) + 0.3 * lean  # upright: the lean is in its size
    assert tf["frame"]["table_tilt_deg"] == pytest.approx(math.degrees(math.acos(n[2])), abs=0.01)
    assert tf["shape"] == "box", tf
    assert sorted(tf["extents"][:2]) == pytest.approx([sx, sy], abs=0.004)
    assert tf["extents"][2] == pytest.approx(h, abs=0.003)
    assert np.linalg.norm(np.asarray(tf["pose"][:3]) - centre) < 0.004
    level = SimpleNamespace(T_color=T, work_surface=SimpleNamespace(normal=np.array([0, 0, 1.0]), d=-top0, n_points=60000,
                                                                     residual_m=0.002, height_at=lambda xy: top0))
    assert "frame" not in fit_seen(level, p, sz)  # a level top: fitted as always


@needs_model
def test_items_stay_put_on_the_tilted_top():
    from roplay.sim.scene import build_scene
    from roplay.sim.tabletop import to_scene

    meas = _meas()
    m, d = build_scene(to_scene(meas, 0, fail_safe=False))
    mujoco.mj_forward(m, d)
    p0 = {it.name: d.body(it.name).xpos.copy() for it in meas.items}
    free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    hinge_adr = [m.jnt_qposadr[j] for j in range(m.njnt) if j not in free]
    q_robot = d.qpos[hinge_adr].copy()
    for _ in range(int(0.5 / m.opt.timestep)):  # the robot held still: only the items move
        d.qpos[hinge_adr] = q_robot
        d.qvel[[m.jnt_dofadr[j] for j in range(m.njnt) if j not in free]] = 0
        mujoco.mj_step(m, d)
    for it in meas.items:
        moved = np.linalg.norm(d.body(it.name).xpos - p0[it.name])
        assert moved < 0.003, f"{it.name} moved {moved * 1e3:.1f} mm on a {meas.table.tilt_deg:.1f} deg top"


def test_level_scene_builds_as_before():
    """A scene without a measured tilt (a tape scene, every scene file before 12-15): the level box, items upright."""
    from roplay.sim.tabletop import to_scene

    sc = to_scene(_meas(0.0, 0.0), 0, fail_safe=False)
    tb = sc.venue.tables["work"]
    assert tb.pitch == 0.0 and tb.roll == 0.0
    assert all(i.tilt is None for i in sc.items)
    assert all(math.isclose(i.pos[2], 0.78 + (i.dims[1] if i.shape == "cylinder" else i.dims[2]) / 2 + 0.001)
               for i in sc.items)


# --- the eyes' hand-over ---------------------------------------------------------------------------------------
def _surface(n, points=60000, res=0.0024):
    n = np.asarray(n, float)
    return SimpleNamespace(normal=n / np.linalg.norm(n), n_points=points, residual_m=res)


def test_table_tilt_trusted_fit():
    from roplay.perception.eyes.objects import table_tilt

    p, r, fit = table_tilt(_surface([0.026, 0.011, 1.0]))
    assert math.isclose(p, math.atan2(0.026, 1.0)) and math.isclose(r, math.atan2(0.011, 1.0))
    assert fit["how"].startswith("the eyes' fitted") and fit["points"] == 60000


@pytest.mark.parametrize("surf,why", [(None, "no fitted table plane"),
                                      (_surface([0.02, 0.0, 1.0], points=500), "plane points"),
                                      (_surface([0.02, 0.0, 1.0], res=0.012), "residual"),
                                      (_surface([0.3, 0.0, 1.0]), "bad fit")])
def test_table_tilt_falls_back_level_and_says_why(surf, why):
    from roplay.perception.eyes.objects import table_tilt

    p, r, fit = table_tilt(surf if surf is not None else SimpleNamespace(normal=None))
    assert (p, r) == (0.0, 0.0)
    assert fit["why"].startswith("level") and why in fit["why"]


# --- the calibration check ---------------------------------------------------------------------------------------
def _floor_view(central: int, edge: int, z_central=0.0, z_edge=-0.05, H=400, W=640):
    rng = np.random.default_rng(0)
    pc = np.c_[rng.integers(150, W - 150, central), rng.integers(80, H - 80, central)]
    pe = np.c_[rng.integers(0, 40, edge), rng.integers(0, H, edge)]
    px = np.r_[pc, pe].astype(int)
    cloud = np.c_[rng.uniform(1, 2, len(px)), rng.uniform(-1, 1, len(px)),
                  np.r_[np.full(central, z_central), np.full(edge, z_edge)]]
    floor = SimpleNamespace(label="floor", inliers=np.arange(len(px)), n_points=len(px))
    return SimpleNamespace(surfaces=[floor], pixels=px, robot_mask=np.zeros((H, W), bool), cloud=cloud)


def test_floor_check_needs_a_large_central_patch():
    from roplay.perception.eyes.scene import FLOOR_CHECK_MIN_POINTS, floor_check

    small = floor_check(_floor_view(central=300, edge=9000))  # the real 12-14 / 12-15 looks: the floor at the edges
    assert "floor_check_skipped" in small and "floor_height_mm" not in small
    big = floor_check(_floor_view(central=FLOOR_CHECK_MIN_POINTS + 1000, edge=9000, z_central=-0.004))
    assert big["floor_height_mm"] == pytest.approx(-4.0) and big["floor_central_n"] >= FLOOR_CHECK_MIN_POINTS
    assert floor_check(SimpleNamespace(surfaces=[]))["floor_check_skipped"] == "no floor seen"


def test_cal_says_tilt_as_scene_info_not_drift():
    from roplay.perception.eyes.checks import cal

    lim = {"table_tilt_deg": 0.5, "floor_abs_mm": 30.0}
    h = dict(table_tilt_deg=1.63, table_pitch_deg=1.5, table_roll_deg=0.63, calib_limits=lim, calib_outside=[],
             floor_check_skipped="57 floor points in the image's central part")
    out = cal(SimpleNamespace(health=h))
    assert not [c for c in out if c["level"] in ("warn", "error")]
    assert [c for c in out if c["id"] == "TABLE" and c["level"] == "info" and "drift" not in c["what"].split(":")[0]]
    assert [c for c in out if c["id"] == "CAL" and c["level"] == "info" and "skipped" in c["what"]]
    h2 = dict(h, floor_height_mm=-45.0, floor_central_n=25000)
    h2.pop("floor_check_skipped")
    assert [c for c in cal(SimpleNamespace(health=h2)) if c["id"] == "CAL" and c["level"] == "warn"]


# --- the planner in the item's own frame (grips sampled, fitted and lifted along the top's normal) ----------------
def test_item_frame_is_none_on_a_level_top():
    """No tilt (or a level top): None -- every grip exactly as before. Tilted: a rotation standing z on the top's
    normal, in base_link (the base's yaw taken out)."""
    from roplay.motion.stance import item_tilt_base

    assert item_tilt_base(None, 0.3) is None
    assert item_tilt_base([0.0, 0.0, 1.0], 0.3) is None
    n = tilt_normal(PITCH, ROLL)
    for yaw in (0.0, 0.4):
        T = item_tilt_base(n, yaw)
        assert np.allclose(T.T @ T, np.eye(3), atol=1e-12) and np.linalg.det(T) == pytest.approx(1.0)
        c, s = math.cos(yaw), math.sin(yaw)
        assert np.allclose(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ T[:, 2], n, atol=1e-12)


@pytest.mark.parametrize("yaw", [None, 0.3])
def test_grips_are_sampled_in_the_items_frame(yaw):
    """The search's grips around an item on a tilted top are its level grips turned with it about its centre: the same
    names, a top grip straight down its axis, a side grip's tilt from the top's plane. Level: bit for bit as before."""
    from roplay.motion.grasp_search import sample
    from roplay.motion.stance import item_tilt_base

    c = np.array([0.62, -0.10, 0.06])
    sh = {"right": np.array([0.0, -0.2]), "left": np.array([0.0, 0.2])}
    fp = None if yaw is None else (0.06, 0.05)
    lv = sample(c, 0.11, 0.06, yaw, ["right", "left"], sh, fp)
    again = sample(c, 0.11, 0.06, yaw, ["right", "left"], sh, fp, item_tilt=None)
    assert again.names == lv.names and np.array_equal(again.R, lv.R) and np.array_equal(again.grasp, lv.grasp)
    T = item_tilt_base(tilt_normal(PITCH, ROLL), 0.0)
    tl = sample(c, 0.11, 0.06, yaw, ["right", "left"], sh, fp, item_tilt=T)
    assert tl.names == lv.names and np.array_equal(tl.tilt, lv.tilt) and np.array_equal(tl.height, lv.height)
    assert np.allclose(tl.R, np.einsum("ij,njk->nik", T, lv.R), atol=1e-12)
    assert np.allclose(tl.grasp - c, (lv.grasp - c) @ T.T, atol=1e-12)
    assert tl.top.any() and np.allclose(tl.R[tl.top][:, :, 2], -T[:, 2], atol=1e-12)  # down the item's own axis


def test_hand_made_grips_turn_with_the_item_and_lift_along_its_axis():
    """GrabPlanner's own families (and a skill's) on a tilted top: waypoints, approach and finger turned about the
    item's centre; the lift slides the item out along its own axis (beside a neighbour leaning the same way the gap
    stays the gap: a straight-up lift closes 2 mm in 6.4 cm at 1.8 deg)."""
    from roplay.motion.stance import item_tilt_base, pick_options, tilt_options

    c = np.array([0.55, -0.12, 0.10])
    lv = pick_options(c, 0.11, None, None)
    T = item_tilt_base(tilt_normal(PITCH, ROLL), 0.0)
    tl = tilt_options(pick_options(c, 0.11, None, None), c, T)
    assert [o.name for o in tl] == [o.name for o in lv]
    for a, b in zip(lv, tl):
        for wa, wb in zip(a.waypoints, b.waypoints):
            assert np.allclose(wb.pos, c + T @ (np.asarray(wa.pos) - c), atol=1e-12)
        assert np.allclose(b.rotation(), T @ a.rotation(), atol=1e-12)
        up = np.asarray(b.waypoints[2].pos) - np.asarray(b.waypoints[1].pos)
        assert np.allclose(up / np.linalg.norm(up), T[:, 2], atol=1e-12)
    assert tilt_options(lv, c, None) == lv


@needs_model
def test_finger_fit_is_the_same_in_the_items_frame():
    """The finger fit of an item on a tilted top, its grips turned with it, is its level fit turned: the same grips
    kept, the same opening, stall and back-out (what it stands on is its foot's plane, not a level floor)."""
    from roplay.motion.stance import GrabPlanner, item_tilt_base, pick_options, tilt_options
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import to_scene

    r = SimRobot(scene=to_scene(_meas(), 0, fail_safe=False), sensor_noise=False)
    gp = GrabPlanner(r.profile, r.m, allow_base=False, allow_torso=False, arms=["right"])
    c, ex, yaw = np.array([0.55, -0.12, 0.10]), (0.06, 0.05, 0.11), 0.3

    def opts():
        out = pick_options(c, ex[2], yaw, ex[:2])
        for o in out:
            o.arm, o.width = "right", 0.05
        return out

    lv, why_lv = gp.fit_fingers(opts(), c, ex, yaw)
    T = item_tilt_base(tilt_normal(math.radians(3.0), math.radians(-2.0)), 0.0)
    gp._tilt_b = T
    try:
        tl, why_tl = gp.fit_fingers(tilt_options(opts(), c, T), c, ex, yaw)
    finally:
        gp._tilt_b = None
    assert lv and [o.name for o in tl] == [o.name for o in lv], (why_lv, why_tl)
    for a, b in zip(lv, tl):
        assert (b.open_m, b.stall_m, b.back_m) == pytest.approx((a.open_m, a.stall_m, a.back_m), abs=1e-9)
        for wa, wb in zip(a.waypoints, b.waypoints):
            assert np.allclose(wb.pos, c + T @ (np.asarray(wa.pos) - c), atol=1e-9)


@needs_model
def test_held_item_bottom_along_its_own_axis():
    """The hold model (SimSkills.Held: the bottom centre in the hand) and the put-back spot of an item on the tilted
    top: half its height down its own axis; a level scene's items straight down, as before."""
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import to_scene

    for meas, up in ((_meas(), tilt_normal(PITCH, ROLL)), (_meas(0.0, 0.0), np.array([0.0, 0.0, 1.0]))):
        sk = SimSkills(SimRobot(scene=to_scene(meas, 0, fail_safe=False), sensor_noise=False), stationary=True,
                       allow_torso=False)
        assert (sk._item_up("can_0") is None) == (meas.table.pitch == 0.0)
        ctr = np.array([0.70, -0.15, 0.85])
        assert np.allclose(sk._bottom_of("can_0", ctr, (0.066, 0.066, 0.122)), ctr - up * 0.061, atol=1e-12)
