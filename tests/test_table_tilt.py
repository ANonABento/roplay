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
        assert math.dist(foot[:2], (it.x, it.y)) < 1e-3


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
