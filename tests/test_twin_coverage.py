"""Audit B2 (12-08): the twin takes the eyes' table yaw, covers the stances the real robot stands in, says when a
real stance is outside what it covers (S5), and refuses a drop into a bin the eyes didn't see.

Quick tests (no physics run): the TableMeas yaw contract with the eyes (B1), the turned twin table, the unseen-space
grid on a turned table, stance tables, the coverage file against the real looks, S5, the absent-bin refusals.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from roplay.sim.coverage import (Stance, coverage, draw_stance, real_stance, sweep_stances,  # noqa: F401
                                 untested_geometry)
from roplay.sim.tabletop import BinMeas, ItemMeas, TableMeas, TabletopMeas, ViewMeas, random_tabletop, to_scene

ROOT = Path(__file__).resolve().parents[1]
TURNS_DEG = (-8.0, 0.0, 8.0)


def _rect(yaw_deg: float, near=0.55, far=1.35, y0=-0.7, y1=0.9):
    """A table rectangle as the eyes hand it over (perception/eyes/obstacles.table_rect): table frame, turned."""
    return {"near_x": near, "far_x": far, "y0": y0, "y1": y1, "yaw": math.radians(yaw_deg), "height": 0.765,
            "near_edge_seen": True, "clipped": ""}


# --- SIM-19: the table yaw, end to end ----------------------------------------------------------------------
@pytest.mark.parametrize("yaw_deg", TURNS_DEG)
def test_table_yaw_contract_with_the_eyes(yaw_deg):
    """B1 hands the twin TableMeas(**table_meas_args(rect)); the twin's table (TableMeas.corners, the venue Table
    to_scene builds) is the eyes' rectangle (rect_corners), corner for corner, and the eyes' own in_table_meas
    agrees with TableMeas.contains point for point."""
    from roplay.perception.eyes.obstacles import in_table_meas, rect_corners, table_meas_args, twin_has_yaw

    assert twin_has_yaw()
    rect = _rect(yaw_deg)
    t = TableMeas(height=0.765, **table_meas_args(rect))
    assert t.yaw == pytest.approx(math.radians(yaw_deg))
    want = rect_corners(rect)
    assert np.allclose(t.corners(), want, atol=1e-9)
    meas = TabletopMeas(table=t, bin=BinMeas(x=0.9, y=-0.4, size=(0.3, 0.25, 0.1), z=0.765))
    tb = to_scene(meas).venue.tables["work"]
    assert tb.pose.yaw == pytest.approx(t.yaw)
    got = np.array([tb.to_world(u, v) for u, v in ((0, -t.length / 2), (0, t.length / 2), (t.depth, t.length / 2),
                                                   (t.depth, -t.length / 2))])
    assert np.allclose(got, want, atol=1e-9)
    P = np.random.default_rng(0).uniform([0.2, -1.2], [1.6, 1.2], (4000, 2))
    assert (in_table_meas(t, P) == t.contains(P[:, 0], P[:, 1])).all()
    for x, y in P[:200]:  # the venue's own test (what the skills / RealG2.check_scene read) agrees too
        assert tb.holds((x, y, t.height + 0.05), margin=0.0) == bool(t.contains(x, y))


def test_a_square_table_dumps_as_before_and_a_turned_one_keeps_its_yaw():
    sq = TableMeas(near_x=0.48, height=0.775, depth=0.8, length=1.6)
    assert "yaw" not in sq.model_dump()  # scene files of the older format stay byte for byte what they were
    tt = TableMeas(near_x=0.48, height=0.775, depth=0.8, length=1.6, yaw=0.14)
    back = TableMeas.model_validate(tt.model_dump())
    assert back.yaw == pytest.approx(0.14) and back == tt
    old = TableMeas.model_validate({"near_x": 0.48, "height": 0.775})  # an old scene file: square
    assert old.yaw == 0.0


@pytest.mark.parametrize("yaw_deg", (-8.0, 8.0))
def test_the_built_twin_table_is_turned(yaw_deg):
    """The MuJoCo table the rehearsal collides with stands where the eyes saw it: its top's corners."""
    pytest.importorskip("mujoco")
    from roplay.sim.g2_model import G2_SRC

    if not G2_SRC.exists():
        pytest.skip("third_party/genie_sim_robot_model not cloned")
    from roplay.sim.scene import build_scene

    t = TableMeas(height=0.765, near_x=0.55, depth=0.8, length=1.6, y=0.1, yaw=math.radians(yaw_deg))
    m, d = build_scene(to_scene(TabletopMeas(table=t, bin=BinMeas(x=0.9, y=-0.4, size=(0.3, 0.25, 0.1), z=0.765))))
    g = m.geom("table_work_geom")
    R = d.geom_xmat[g.id].reshape(3, 3)
    c = d.geom_xpos[g.id]
    hx, hy = m.geom_size[g.id][:2]
    corners = np.array([(c + R @ np.array([sx * hx, sy * hy, 0.0]))[:2] for sx, sy in ((-1, -1), (-1, 1), (1, 1), (1, -1))])
    assert np.allclose(corners, t.corners(), atol=1e-6)


@pytest.mark.parametrize("yaw_deg", (-8.0, 8.0))
def test_unseen_space_grid_follows_the_turned_table(yaw_deg):
    """keepout._solid (the twin's table is solid: not unseen space) and the under-the-table shadow use the turned
    top. Before: a square box at near_x..near_x+depth, so a turned table's corners were 'unseen' or 'solid' wrongly."""
    from roplay.sim.keepout import _over_table, _solid

    t = TableMeas(height=0.765, near_x=0.55, depth=0.8, length=1.6, yaw=math.radians(yaw_deg))
    meas = TabletopMeas(table=t, bin=BinMeas(x=-3.0, y=-3.0, size=(0.01, 0.01, 0.01)))
    P = np.random.default_rng(1).uniform([0.2, -1.2, 0.1], [1.6, 1.2, 0.7], (5000, 3))
    want = t.contains(P[:, 0], P[:, 1])
    assert (_solid(meas, P) == want).all()
    assert (_over_table(t, P[:, 0], P[:, 1]) == want).all()
    square = (P[:, 0] >= t.near_x) & (P[:, 0] <= t.near_x + t.depth) & (np.abs(P[:, 1] - t.y) <= t.length / 2)
    assert (square != want).sum() > 50  # the turn matters at this size: ~6-7 % of the box differs


# --- SIM-26 / EYE-74: the stances the twin covers --------------------------------------------------------------
def test_coverage_file_covers_every_real_look():
    """Every real stance logged (configs/twin_coverage.yaml `real`) is inside the sampled ranges, and each range and
    real value says where it comes from."""
    cov = coverage()
    rg, real = cov.ranges, cov.real
    for x in real["near_x_m"]:
        assert x in rg["near_x_m"]
    assert real["look_head_pitch_rad"] in rg["head_pitch_rad"]
    for h in real["table_height_m"]:
        assert h in rg["table_height_m"]
    for y in real["table_y_m"]:
        assert y in rg["table_y_m"] and -y in rg["table_y_m"]
    assert max(real["near_x_m"]) == pytest.approx(0.554)  # 12-08: the look the old twin (0.42-0.52) never covered
    assert rg["near_x_m"].lo < 0.42 and rg["near_x_m"].hi > 0.554  # wider than the old twin, both ways
    assert rg["table_yaw_deg"].lo <= -8 and rg["table_yaw_deg"].hi >= 8
    from roplay.runtime.g2.g2math import LIMIT_MARGIN

    assert rg["head_pitch_rad"].hi <= 0.5236 - LIMIT_MARGIN  # reachable: the joint's limit less the limit zone
    # ... and inside what the twin (and the vendor's command check) lets the head take: c7087398 capped it at 0.4712,
    # and a sweep stance past that was a look the twin never took (test_twin_coverage_eyes "head pitch hi")
    from roplay.embodiment.profile import load_profile

    lo, hi = load_profile("agibot_g2_omnipicker").safe_range("idx13_head_joint3")
    assert lo <= rg["head_pitch_rad"].lo and rg["head_pitch_rad"].hi <= hi
    assert (ROOT / real["torso_snapshot"]).exists()
    text = (ROOT / cov.source).read_text()
    for key in rg:  # every range has a comment line above it
        line = next(i for i, ln in enumerate(text.splitlines()) if ln.strip().startswith(f"{key}:"))
        assert text.splitlines()[line - 1].strip().startswith("#"), key


def test_the_real_look_head_pitch_matches_the_saved_looks():
    """real.look_head_pitch_rad is what the saved real looks have (12-08 and 12-05)."""
    import json

    cov = coverage()
    for d in (ROOT / "data/robot/eyes_1208_floor_past_edge", *sorted((ROOT / "data/robot/eyes/looks_1205").glob("*"))):
        f = d / "pose_tf.json"
        if f.exists():
            q = json.loads(f.read_text())["joints"]["idx13_head_joint3"]
            assert abs(q - cov.real["look_head_pitch_rad"]) < 0.005, d


def test_sweep_includes_the_real_stances_and_both_ends():
    sw = {s.name: s for s in sweep_stances()}
    cov = coverage()
    xs = [s.near_x for s in sw.values()]
    assert real_stance().near_x == pytest.approx(0.554)
    assert min(xs) == pytest.approx(cov.ranges["near_x_m"].lo) and max(xs) == pytest.approx(cov.ranges["near_x_m"].hi)
    assert any(abs(s.near_x - 0.392) < 1e-6 for s in sw.values())  # near edge at the chassis (12-01..12-05 looks)
    yaws = sorted(round(math.degrees(s.yaw)) for s in sw.values())
    assert -8 in yaws and 8 in yaws and 15 in yaws
    pitches = {round(s.head_pitch, 3) for s in sw.values()}
    assert {round(cov.real["look_head_pitch_rad"], 3), cov.ranges["head_pitch_rad"].lo, cov.ranges["head_pitch_rad"].hi} <= pitches
    assert all(s.source for s in sw.values())  # each says where its numbers come from
    for s in sw.values():  # inside the ranges (the sweep is what S5 calls covered)
        meas = random_tabletop(0, stance=s)
        assert untested_geometry(meas, {"idx13_head_joint3": s.head_pitch}) == [], s.name


@pytest.mark.parametrize("robot_yaw_deg", (-8.0, 8.0))
def test_robot_turned_on_the_spot(robot_yaw_deg):
    """Stance.turned: the robot turns, the table doesn't: the table's centre keeps its distance from the robot,
    swings the other way, and the table turns by minus the robot's turn."""
    s0 = real_stance()
    s1 = s0.turned(math.radians(robot_yaw_deg))
    c0 = np.array([s0.near_x + 0.4, s0.y])
    c1 = np.array([s1.near_x + 0.4, s1.y])
    assert np.linalg.norm(c1) == pytest.approx(np.linalg.norm(c0))
    assert math.degrees(s1.yaw) == pytest.approx(-robot_yaw_deg)
    assert np.sign(s1.y) == -np.sign(robot_yaw_deg)


@pytest.mark.parametrize("i", range(len(sweep_stances())))
def test_stance_tables_lay_everything_out_on_the_turned_table(i):
    """random_tabletop / demo_tabletop at every sweep stance: every item stands on the (turned) table top, a table
    bin stands on it too, and the robot's centre line meets the near edge inside the table."""
    from roplay.perception.eyes.twin import demo_tabletop

    st = sweep_stances()[i]
    for meas in (random_tabletop(i, stance=st), demo_tabletop(i, stance=st)):
        t = meas.table
        assert t.near_x == pytest.approx(st.near_x) and t.yaw == pytest.approx(st.yaw) and t.y == pytest.approx(st.y)
        assert meas.items, st.name
        for it in meas.items:
            r = it.dims[0] if it.shape == "cylinder" else 0.5 * math.hypot(*it.dims[:2])
            assert t.contains(it.x, it.y, margin=-r), (st.name, it.name)
        if meas.bin.z > 0:
            assert t.contains(meas.bin.x, meas.bin.y), st.name
        sc = to_scene(meas)
        tb = sc.venue.tables["work"]
        assert all(tb.holds(i_.pos) for i_ in sc.items)


def test_default_tables_are_unchanged_by_the_stance_parameter():
    """No stance: the A1 / demo draws exactly as before (every seed's table as it was: benches stay comparable)."""
    from roplay.perception.eyes.twin import demo_tabletop

    for seed in range(3):
        a, b = random_tabletop(seed), random_tabletop(seed, stance=None)
        assert a.model_dump() == b.model_dump() and a.table.yaw == 0.0
        assert 0.42 <= a.table.near_x <= 0.52
        d = demo_tabletop(seed)
        assert d.table.yaw == 0.0 and 0.44 <= d.table.near_x <= 0.52


def test_drawn_stances_stay_in_range():
    cov = coverage()
    rng = np.random.default_rng(5)
    for _ in range(50):
        s = draw_stance(rng, cov)
        assert untested_geometry(random_tabletop(0, stance=s), {"idx13_head_joint3": s.head_pitch}) == []


# --- S5: geometry outside the twin's coverage ------------------------------------------------------------------
def test_s5_names_what_is_outside_and_says_it():
    t = TableMeas(near_x=0.80, height=0.765, depth=0.8, length=1.6, yaw=math.radians(20))
    meas = TabletopMeas(table=t, bin=BinMeas(x=1.0, y=-0.4, size=(0.3, 0.25, 0.1), z=0.765),
                        views=[ViewMeas(T=np.eye(4).tolist(), intrinsics=(1, 1, 1, 1), size=(2, 2),
                                        joints={"idx13_head_joint3": 0.10})])
    got = {u["what"]: u for u in untested_geometry(meas)}
    assert set(got) == {"near_x_m", "table_yaw_deg", "head_pitch_rad"}
    assert "outside what the twin was tested on" in got["near_x_m"]["say"]
    assert got["near_x_m"]["source"].startswith("configs/twin_coverage.yaml")
    # the 12-08 real stance: covered (the old twin's 0.42-0.52 would have flagged it)
    ok = TabletopMeas(table=TableMeas(near_x=0.554, height=0.765, depth=0.8, length=1.6),
                      bin=BinMeas(x=1.0, y=-0.4, size=(0.3, 0.25, 0.1), z=0.765))
    assert untested_geometry(ok, {"idx13_head_joint3": 0.350}) == []


def test_s5_reads_a_scene_too_and_lands_in_the_summary():
    from roplay.sim.rehearse import geometry_note, summary

    t = TableMeas(near_x=0.75, height=0.765, depth=0.8, length=1.6)
    sc = to_scene(TabletopMeas(table=t, bin=BinMeas(x=1.0, y=-0.4, size=(0.3, 0.25, 0.1), z=0.765)))
    note = geometry_note(sc, {"idx13_head_joint3": 0.35})
    assert [u["what"] for u in note] == ["near_x_m"] and note[0]["value"] == pytest.approx(0.75)
    line = summary({"item": "can_0", "ok": True, "why": "done", "untested_geometry": note})
    assert "UNTESTED GEOMETRY" in line and "0.750" in line


# --- the absent bin: refused with a speakable reason, never a fake bin ----------------------------------------
def _absent_meas():
    """What eyes/objects.to_tabletop hands over when no bin was seen (EYE-39): a 1 cm placeholder marked absent."""
    t = TableMeas(near_x=0.554, height=0.765, depth=0.8, length=1.6)
    b = BinMeas(x=0.0, y=-1.5, size=(0.01, 0.01, 0.01),
                fit={"absent": True, "how": "no bin seen: a placeholder out of the way, not a drop target"})
    can = ItemMeas(name="can_0", kind="can", shape="cylinder", dims=[0.033, 0.122], x=0.75, y=-0.1)
    return TabletopMeas(table=t, bin=b, items=[can])


def test_absent_bin_reaches_the_twin_scene():
    meas = _absent_meas()
    assert meas.bin.absent and "no bin seen" in meas.bin.absent
    assert to_scene(meas).venue.bin.absent == meas.bin.absent
    real = BinMeas(x=0.9, y=-0.4, size=(0.3, 0.25, 0.1), z=0.765, fit={"walls": 4})
    assert real.absent is None and to_scene(meas.model_copy(update={"bin": real})).venue.bin.absent is None


def test_rehearsal_refuses_an_absent_bin_without_building_a_twin(monkeypatch):
    """rehearse / rehearse_grips: no bin seen -> not ok, a speakable reason, nothing built or moved (no fake bin)."""
    import roplay.sim.robot as robot_mod
    from roplay.sim.explain import plain_reason
    from roplay.sim.rehearse import rehearse, rehearse_grips

    def boom(*a, **k):
        raise AssertionError("a twin was built for an absent bin")

    monkeypatch.setattr(robot_mod, "SimRobot", boom)
    for fn in (rehearse, rehearse_grips):
        out = fn(_absent_meas(), "can_0", {})
        assert out["ok"] is False and out["bin_absent"] and out["refused"] == "bin_absent"
        assert out["say"].startswith("I can't see the bin") and "can_0" in out["say"]
        assert "?" in out["say"]  # it asks for what would help
        reason = plain_reason(out, "can_0")
        assert reason["near"] == "bin" and "can't see the bin" in reason["plain"]
    assert rehearse_grips(_absent_meas(), "can_0", {})["tries"][0]["grip"] is None


def test_plain_reason_never_hears_the_bin_as_the_item():
    """'I can't see the bin' used to match the 'can't see it on the table' kind (the item gone)."""
    from roplay.sim.explain import plain_reason

    r = plain_reason({"item": "obj_1", "why": "I can't see the bin (no bin seen)"})
    assert r["near"] == "bin" and "on the table any more" not in r["plain"]
    assert plain_reason({"item": "obj_1", "why": "obj_1 isn't standing on the table as far as I know"})["near"] is None


def test_discard_refuses_an_absent_bin_and_keeps_the_item():
    """SimSkills.discard (the twin's drop, RehearsedSkills' and the real arm's too) with no bin seen: refused before
    anything moves, still holding the item, the reason speakable -- not a drop at the placeholder."""
    from types import SimpleNamespace

    from roplay.sim.skills import SimSkills

    venue = to_scene(_absent_meas()).venue
    calls = []
    fake = SimpleNamespace(r=SimpleNamespace(venue=venue, now=lambda: 1.0),
                           held=SimpleNamespace(item="can_0", arm="right"),
                           _rc=lambda *a, **k: SimSkills._rc(fake, *a, **k),
                           _dropped_on_the_way=lambda *a: calls.append("checked hand") or None,
                           _release_at=lambda *a, **k: calls.append("released"))
    rc = SimSkills.discard.__wrapped__(fake, SimpleNamespace(object_id="can_0")) \
        if hasattr(SimSkills.discard, "__wrapped__") else SimSkills.discard(fake, SimpleNamespace(object_id="can_0"))
    assert rc.status == "refused" and not rc.ok
    assert rc.say.startswith("I can't see the bin") and "still holding it" in rc.say
    assert rc.data["bin_absent"] and rc.data["holding"] == "can_0"
    assert calls == []  # nothing else ran: no hand check that could open the fingers, no release
