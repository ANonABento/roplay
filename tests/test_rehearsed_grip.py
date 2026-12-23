"""A real run replays the rehearsed grip's geometry, not its name (grasp_search.RehearsedGrip; open item 4 of
docs/research/grasp_search_1208.md), and the pick record carries stage 1's report (open item 5)."""

import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mink")
from roplay.sim.g2_model import G2_SRC, OUT_DIR  # noqa: E402

pytestmark = pytest.mark.skipif(not (G2_SRC.exists() or (OUT_DIR / "g2.xml").exists()), reason="no twin model")


@pytest.fixture(autouse=True)
def _search_on(monkeypatch):
    monkeypatch.setenv("ROPLAY_GRASP_SEARCH", "1")


def _scene(yaw=0.3):
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import BinMeas, ItemMeas, TableMeas, TabletopMeas, to_scene

    it = ItemMeas(name="cube_0", kind="thing", shape="box", dims=[0.06, 0.06, 0.07], x=0.64, y=-0.12, yaw=yaw, mass=0.1)
    meas = TabletopMeas(table=TableMeas(near_x=0.46, height=0.76, depth=0.9, length=1.6),
                        bin=BinMeas(x=0.66, y=-0.55, size=(0.25, 0.2, 0.15), z=0.76), items=[it])
    r = SimRobot(scene=to_scene(meas), sensor_noise=False)
    return r, SimSkills(r, stationary=True, allow_torso=False), it.name


@pytest.fixture(scope="module")
def twin():
    import os

    os.environ["ROPLAY_GRASP_SEARCH"] = "1"
    return _scene()


def _only(r, sk, item, only, yaw_reading):
    """Stage 1 for `only` with the item's yaw read as `yaw_reading` (a real run's look of the same box)."""
    from roplay.motion.grasp_search import GraspSearch

    gs = GraspSearch(sk.gp)
    obj = next(o for o in sk.perceive("table") if o.object_id == item)
    ex = obj.extents
    bx, by, _ = r.base_pose()
    base_z = float(r.d.body(sk.P.base_frame).xpos[2])
    cb = np.array([obj.pose[0] - bx, obj.pose[1] - by, obj.pose[2] - base_z])

    def fit(opts):
        return sk.gp.fit_fingers(opts, cb, ex, yaw_reading, None)[0]

    prop = gs.propose(r.d.qpos.copy(), item, np.array(obj.pose[:3]), ex[2], min(ex[:2]), yaw_reading, r.base_pose(),
                      ["right"], min(0.12, min(ex[:2]) + 0.03), footprint=ex[:2], fit=fit, only=only)
    return prop, cb


def test_a_real_run_replays_the_rehearsed_geometry_not_the_name(twin):
    """The 12-08 miss: a box's top grip re-planned by name on a look that reads the box's yaw 90 deg on (its faces
    swap: same footprint) comes out another hand rotation. By geometry it is the rehearsed grip exactly."""
    from roplay.motion.grasp_search import RehearsedGrip

    r, sk, item = twin
    y0 = 0.3
    prop, cb = _only(r, sk, item, "r:topa", y0)
    assert prop.options, prop.report
    rehearsed = prop.options[0]
    by_name, _ = _only(r, sk, item, "r:topa", y0 + math.pi / 2)
    assert by_name.options
    f0, f1 = np.asarray(rehearsed.finger), np.asarray(by_name.options[0].finger)
    assert abs(float(f0 @ f1)) < 0.5  # (the bug: the "same" name is the hand turned ~90 deg)
    g = RehearsedGrip.from_dict(RehearsedGrip.of(rehearsed, cb).to_dict())  # through the record (JSON-plain)
    by_geom, cb2 = _only(r, sk, item, g, y0 + math.pi / 2)
    o = by_geom.options[0]
    assert o.name == rehearsed.name and by_geom.report.get("only") == "rehearsed geometry"
    for a, b in zip(o.waypoints, rehearsed.waypoints):
        assert np.allclose(a.pos, b.pos, atol=1e-5) and np.allclose(a.approach, b.approach, atol=1e-5)
    assert np.allclose(o.finger, f0, atol=1e-5)
    assert (o.open_m, o.stall_m, o.back_m) == pytest.approx((rehearsed.open_m, rehearsed.stall_m, rehearsed.back_m),
                                                             abs=1e-6)
    assert (by_geom.seeds[0] is None) == (prop.seeds[0] is None)  # seeded as the rehearsed grip was
    # a grip stage 1 kept (reaches, seeded): replayed by geometry it is seeded too, on the same arm shape
    best, _ = _only(r, sk, item, None, y0)
    assert best.options and best.seeds[0] is not None, best.report
    g2 = RehearsedGrip.of(best.options[0], cb)
    again, _ = _only(r, sk, item, g2, y0 + math.pi / 2)
    assert again.seeds[0] is not None
    # (the same arm shape, up to the redundant arm's null space: solved from the parked arm, not stage 1's batch, it
    # lands 0.04-0.20 rad off on this box's side grips -- 12-15, both before and after the finger links joined the
    # fit, which only changed the top-ranked grip; another shape is a joint swung by > CHAIN_JUMP)
    assert max(abs(again.seeds[0][j] - v) for j, v in best.seeds[0].items()) < 0.25


def test_geometry_follows_the_item_centre():
    from roplay.motion.grasp_search import RehearsedGrip
    from roplay.motion.stance import GripOption, Waypoint

    a = np.array([0.0, 0.0, -1.0])
    o = GripOption([Waypoint(np.array([0.6, -0.1, 0.2]), a, 15.0), Waypoint(np.array([0.6, -0.1, 0.11]), a, 15.0),
                    Waypoint(np.array([0.6, -0.1, 0.23]), a, 15.0)], name="r:topa", arm="right",
                   finger=np.array([0.0, 1.0, 0.0]), width=0.06, open_m=0.09, stall_m=0.058, back_m=0.004)
    g = RehearsedGrip.of(o, np.array([0.6, -0.1, 0.1]))
    assert str(g) == "r:topa" and g.rel[1] == pytest.approx([0.0, 0.0, 0.01])
    o2 = g.option(np.array([0.61, -0.1, 0.1]))
    assert np.allclose(o2.waypoints[1].pos, [0.61, -0.1, 0.11])
    assert RehearsedGrip.of(GripOption([Waypoint(np.zeros(3), None, 15.0)] * 3, name="x", arm="right"), np.zeros(3)) \
        is None  # (no axes: the name is all there is)
    assert RehearsedGrip.from_dict({"name": "x"}) is None


def test_the_planner_filters_by_its_name():
    """The hand-made families (search off / its fall-back) keep asking by name."""
    from roplay.motion.grasp_search import RehearsedGrip, only_name

    g = RehearsedGrip(name="r:side25@+35~", arm="right", rel=[[0, 0, 0]] * 3, approach=[1, 0, 0], finger=[0, 1, 0])
    assert only_name(g) == "r:side25@+35~" and only_name("r:topa") == "r:topa" and only_name(None) is None
    assert f"grip {g} isn't available" == "grip r:side25@+35~ isn't available"


def test_report_brief_is_plain_and_short():
    from roplay.motion.grasp_search import REPORT_LIST_MAX, report_brief

    rep = {"sampled": np.int64(2100), "kept": [f"r:g{i}" for i in range(40)], "ms": {"total": np.float64(812.5)},
           "exact": {"fit_dropped": np.int32(3)}, "arms": ("right", "left")}
    b = report_brief(rep)
    import json

    json.dumps(b)
    assert b["sampled"] == 2100 and len(b["kept"]) == REPORT_LIST_MAX and b["ms"]["total"] == 812.5
    assert b["arms"] == ["right", "left"]


def test_the_pick_record_carries_the_search_and_the_grip_geometry():
    """SimSkills.pick: a twin pick's receipt has stage 1's report (`search`) and the grip as geometry (`grip_geom`):
    what the session's pick record and the console get, and what the real run replays."""
    from roplay.motion.grasp_search import RehearsedGrip

    r, sk, item = _scene()
    obj = next(o for o in sk.perceive("table") if o.object_id == item)
    rc = sk.pick(obj)
    d = rc.data or {}
    assert "search" in d and d["search"].get("sampled", 0) > 0, d.get("plan_notes")
    assert rc.status == "done", rc.say
    g = RehearsedGrip.from_dict(d["grip_geom"])
    assert g is not None and g.name == d["grip"] and len(g.rel) == 3
    assert np.allclose(g.rel[1], d["grasp_rel_item"], atol=1e-3)


def test_the_session_pick_record_shows_the_search(tmp_path, monkeypatch):
    """table_live.pick_rehearsed: the a4/picks record (the console's plan view) has the rehearsal's stage-1 report and
    the grip geometry the real run replays (RehearsedSkills.rehearse_pick puts both in its record)."""
    import json
    import types

    from roplay.voice import table_live
    from roplay.voice.table_live import TableLive

    monkeypatch.setattr(table_live, "DATA", tmp_path)
    sess = types.SimpleNamespace(labels={"obj_2": "can"}, _log_path=None, scene_path=None)
    search = {"sampled": 2100, "kept": ["r:side20@+35~"], "ms": {"total": 900.0}, "passed": "r:side20@+35~"}
    rec = {"item": "obj_2", "ok": True, "why": "done", "grip": "r:side20@+35~", "search": search,
           "grip_geom": {"name": "r:side20@+35~", "arm": "right"}}
    TableLive.pick_rehearsed(sess, "obj_2", {"ok": True}, rec, types.SimpleNamespace(model_dump=lambda: {}))
    log = json.loads(next((tmp_path / "a4" / "picks").glob("*_obj_2.json")).read_text())
    assert log["rehearsal"]["search"] == search and log["rehearsal"]["grip_geom"]["arm"] == "right"
