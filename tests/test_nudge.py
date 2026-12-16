"""pp6-nudge (12-16): the short-range nudge near the table (roplay.runtime.navigation.nudge) and setup's closed loop
(roplay.rally.table_nudge): the speed derived from the 12-15 stop time, the bounds, the swept keepout refusal, the
vendor's overshoot closed by odometry, a person stepping in (held, then on / blocked), the table's own LiDAR points
left out only for the checked motion, the gate / dead-man, plain mode refused (smart fallback stalls near furniture),
a deadband; the twin: a table + the arm's FK with the paddle, and `setup --twin --nudge` end to end."""

from __future__ import annotations

import math
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from roplay.runtime.navigation import nudge as nd
from roplay.runtime.navigation.fake_vendor import Box, FakeWorld, fake_driver


def _world(**kw):
    w = FakeWorld(speedup=10.0)
    for k, v in kw.items():
        setattr(w, k, v)
    w.start()
    d, w, gate = fake_driver(w, localised=False)
    d.on_close.append(w.close)  # (a world handed in isn't closed by its driver)
    return d, w, gate


def _at(w, t: float, fn) -> threading.Thread:
    """Run fn once the fake's sim clock passes t (a test's event: a person stepping in, PAUSE)."""
    def run():
        while w.clock() < t:
            w.wait(threading.Event(), 0.02)
        fn()
    th = threading.Thread(target=run, daemon=True)
    th.start()
    return th


def _base_plan(move, keepout=None):
    pts = nd.footprint_points()
    return nd.plan_nudge(move, pts, ["base"] * len(pts), keepout)


def _box_keepout(cx: float, cy: float, hx: float, hy: float, top: float = 0.7) -> nd.Keepout:
    """A block centred (cx, cy) in the start base frame, axis-aligned (p_k = p_base - centre), top `top` m over base_link."""
    return nd.Keepout(np.eye(3), np.array([-cx, -cy, 0.0]), hx, hy, top, "the table")


# --- the derived numbers and the plan --------------------------------------------------------------------------------
def test_the_speed_comes_from_the_measured_stop_time():
    assert nd.STOP_TIME_S == pytest.approx(nd.LIDAR_SWEEP_S + nd.TICK_S + 0.60)  # 12-15: wheels still 0.60 s
    assert nd.NUDGE_SPEED * nd.STOP_TIME_S == pytest.approx(nd.NUDGE_STOP_M)
    assert nd.NUDGE_MIN_SPEED <= nd.NUDGE_SPEED < 0.03
    assert nd.NUDGE_RING_M > nd.NUDGE_STOP_M and nd.NUDGE_CLEAR_M > nd.NUDGE_STOP_M


def test_more_than_a_nudge_is_refused():
    assert not _base_plan((0.11, 0.0, 0.0)).ok
    assert not _base_plan((0.0, 0.0, math.radians(5.5))).ok
    p = _base_plan((0.06, -0.07, math.radians(-4.0)))
    assert p.ok and p.wz_cap <= nd.NUDGE_SPEED / math.hypot(nd.FOOTPRINT[0], nd.FOOTPRINT[2]) + 1e-9


def test_the_paddle_behind_the_end_edge_refuses_a_forward_nudge_but_not_a_sideways_one():
    # the paddle's box 0.6-0.7 m ahead of base_link, 0.2 m under the table's top; the table's end 8 cm past it
    xs, ys, zs = np.meshgrid(np.linspace(0.6, 0.7, 6), np.linspace(-0.3, -0.15, 6), np.linspace(0.5, 0.52, 2))
    paddle = np.c_[xs.ravel(), ys.ravel(), zs.ravel()]
    pts = np.vstack([nd.footprint_points(), paddle])
    labels = ["base"] * len(nd.footprint_points()) + ["paddle"] * len(paddle)
    ko = _box_keepout(0.78 + 1.37, 0.0, 1.37, 0.76, top=0.72)
    fwd = nd.plan_nudge((0.05, 0.0, 0.0), pts, labels, ko)
    assert not fwd.ok and fwd.nearest == "paddle" and "paddle" in fwd.why
    assert fwd.clearance < nd.NUDGE_CLEAR_M
    side = nd.plan_nudge((0.0, 0.05, 0.0), pts, labels, ko)
    assert side.ok and side.clearance == pytest.approx(0.08, abs=0.005)  # sideways along the edge keeps its 8 cm


def test_a_turn_sweeps_the_far_paddle_into_the_table():
    # a paddle 1 m out to the right; a table 8 cm ahead of it: a 5 deg turn left swings it 8.7 cm forward (+ overshoot)
    paddle = np.array([[0.2, -1.0, 0.5], [0.15, -1.0, 0.5]])
    pts = np.vstack([nd.footprint_points(), paddle])
    labels = ["base"] * len(nd.footprint_points()) + ["paddle"] * 2
    ko = _box_keepout(0.2 + 0.08 + 0.5, -1.0, 0.5, 0.5)
    assert nd.plan_nudge((0.0, 0.05, 0.0), pts, labels, ko).ok
    turn = nd.plan_nudge((0.0, 0.0, math.radians(5.0)), pts, labels, ko)
    assert not turn.ok and turn.nearest == "paddle"
    assert nd.plan_nudge((0.0, 0.0, math.radians(-5.0)), pts, labels, ko).ok  # turning away is fine


# --- the drive on the fake vendor -----------------------------------------------------------------------------------
def test_the_vendors_overshoot_is_closed_on_odometry():
    d, w, _ = _world(twist_gain=1.22)  # 12-15: the vendor's move overshot 22 %
    try:
        r = nd.drive_nudge(d, _base_plan((0.05, -0.03, math.radians(3.0))), threading.Event())
        assert r.status == "done" and r.mode == "plain", r
        assert r.off[0] <= nd.NUDGE_POS_TOL + 1e-3 and r.off[1] <= nd.NUDGE_YAW_TOL + 1e-3
        x, y, th = w.true
        assert math.hypot(x - 0.05, y + 0.03) < 0.01 and abs(math.degrees(th) - 3.0) < 0.5
        assert r.max_speed <= nd.NUDGE_SPEED * 1.22 * 1.1
        assert w.mode == nd.PLAIN_MODE
    finally:
        d.close()


def test_a_person_stepping_in_beside_the_path_holds_it_and_it_goes_on_when_they_leave():
    d, w, _ = _world()
    try:
        person = Box(0.1, -(0.33 + 0.08 + 0.15), 0.15, 0.15, 1.0)  # 8 cm off the right side: inside the ring
        _at(w, 0.8, lambda: setattr(w, "obstacles", [person]))
        _at(w, 2.5, lambda: setattr(w, "obstacles", []))
        r = nd.drive_nudge(d, _base_plan((0.06, 0.0, 0.0)), threading.Event())
        assert r.status == "done", r
        assert r.held_s >= 1.0 and any(e.startswith("held") for e in r.events)
        assert r.stop_ms is not None and r.stop_ms < 50.0
    finally:
        d.close()


def test_someone_staying_in_the_ring_blocks_it_after_the_hold():
    d, w, _ = _world()
    try:
        _at(w, 0.5, lambda: setattr(w, "obstacles", [Box(0.0, 0.33 + 0.05 + 0.15, 0.15, 0.15, 1.0)]))
        r = nd.drive_nudge(d, _base_plan((0.08, 0.0, 0.0)), threading.Event())
        assert r.status == "blocked" and "stayed beside my path" in r.why, r
        assert math.hypot(*r.moved[:2]) < 0.08
    finally:
        d.close()


def test_the_lidar_going_silent_mid_nudge_holds_then_blocks():
    """Plain mode has no vendor obstacle stop: no sweep at all is a hold (fail closed), never a clear path."""
    d, w, _ = _world()
    try:
        _at(w, 0.8, lambda: setattr(d.guard, "scans", lambda: []))
        r = nd.drive_nudge(d, _base_plan((0.08, 0.0, 0.0)), threading.Event())
        assert r.status == "blocked" and "no LiDAR sweep" in r.why, r
        assert any("no LiDAR sweep" in e for e in r.events)
        assert math.hypot(*r.moved[:2]) < 0.08
    finally:
        d.close()


def test_the_tables_own_points_are_left_out_only_for_the_checked_motion():
    # the table's legs / apron 10 cm ahead of the front: inside the ring; a sideways nudge along it
    table = Box(0.40 + 0.10 + 0.30, 0.0, 0.30, 0.76, 0.7)
    ko = _box_keepout(table.x, table.y, table.hx, table.hy)
    d, w, _ = _world(obstacles=[table])
    try:
        with_ko = nd.drive_nudge(d, _base_plan((0.0, 0.05, 0.0), ko), threading.Event())
        assert with_ko.status == "done" and with_ko.held_s == 0.0, with_ko
        nd.HOLD_S, hold = 1.0, nd.HOLD_S
        try:
            without = nd.drive_nudge(d, _base_plan((0.0, -0.05, 0.0)), threading.Event())
        finally:
            nd.HOLD_S = hold
        assert without.status == "blocked", without  # no keepout given: the table is just an obstacle in the ring
    finally:
        d.close()


def test_pause_holds_resume_finishes_stop_ends_and_no_deadman_never_starts():
    d, w, gate = _world()
    try:
        _at(w, 0.6, lambda: gate.pause("PAUSE"))
        _at(w, 2.0, gate.resume)
        r = nd.drive_nudge(d, _base_plan((0.05, 0.0, 0.0)), threading.Event())
        assert r.status == "done", r
        _at(w, w.clock() + 0.6, lambda: gate.stop("STOP"))
        r2 = nd.drive_nudge(d, _base_plan((0.05, 0.0, 0.0)), threading.Event())
        assert r2.status == "stopped" and "STOP" in r2.why and math.hypot(*r2.moved[:2]) < 0.04
        gate.resume()
        gate.deadman = False
        sent = w.twists
        r3 = nd.drive_nudge(d, _base_plan((0.05, 0.0, 0.0)), threading.Event())
        assert r3.status == "stopped" and "dead-man" in r3.why and w.twists == sent
    finally:
        d.close()


def test_the_stop_word_cancels_at_once():
    d, w, _ = _world()
    try:
        ev = threading.Event()
        _at(w, 0.8, ev.set)
        r = nd.drive_nudge(d, _base_plan((0.08, 0.0, 0.0)), ev)
        assert r.status == "stopped" and r.why == "cancelled" and r.stop_ms is not None and r.stop_ms < 20.0
    finally:
        d.close()


def test_plain_mode_refused_falls_back_to_smart_which_stalls_short_of_furniture():
    d, w, _ = _world(plain_ok=False, obstacles=[Box(0.40 + 0.15 + 0.3, 0.0, 0.3, 0.76, 0.7)])
    try:
        ko = _box_keepout(0.85, 0.0, 0.3, 0.76)
        r = nd.drive_nudge(d, _base_plan((0.05, 0.0, 0.0), ko), threading.Event())
        assert r.mode == "smart" and r.status == "blocked" and "smart mode" in r.why, r
    finally:
        d.close()


def test_a_deadband_is_reported_not_waited_out():
    d, w, _ = _world(twist_gain=0.0)  # the base ignores commands this small (unknown on the robot: runbook N1)
    try:
        r = nd.drive_nudge(d, _base_plan((0.05, 0.0, 0.0)), threading.Event())
        assert r.status == "blocked" and "didn't move" in r.why and r.t < nd.STALL_S + 2.5
    finally:
        d.close()


def test_charger_plugged_or_no_lidar_refuses_before_moving():
    d, w, _ = _world(charger=1)
    try:
        r = nd.drive_nudge(d, _base_plan((0.05, 0.0, 0.0)), threading.Event())
        assert r.status == "refused" and w.twists == 0
    finally:
        d.close()


# --- setup's closed loop ----------------------------------------------------------------------------------------------
def _look(fwd, left, turn, t=(-2.1, 0.3, -0.72)):
    from roplay.rally.geometry import TableFrame

    return SimpleNamespace(table=TableFrame(np.eye(3), np.array(t)), move={"fwd": fwd, "left": left, "turn_left_deg": turn})


def test_settle_averages_looks_nudges_and_stops_in_the_spot():
    from roplay.rally import table_nudge as tn

    seq = iter([_look(0.06, 0.03, 2.0), _look(0.08, 0.01, 4.0), _look(0.01, 0.0, 0.5), _look(0.0, 0.01, 0.0)])
    moves = []

    def nudge(mv, table):
        moves.append(dict(mv))
        return nd.NudgePlan(True, "ok", clearance=0.3), nd.NudgeResult("done", "ok")
    out = tn.settle(lambda: next(seq), nudge, rounds=3, looks=2, say=lambda s: None)
    assert out.ok and "good spot" in out.say and len(moves) == 1
    assert moves[0]["fwd"] == pytest.approx(0.07) and moves[0]["turn_left_deg"] == pytest.approx(3.0)
    assert out.rounds[0]["spread"]["fwd"] == pytest.approx(0.02)


def test_settle_says_why_when_the_nudge_is_refused_or_rounds_run_out():
    from roplay.rally import table_nudge as tn

    refused = tn.settle(lambda: _look(0.3, 0.0, 0.0), lambda mv, t: (nd.NudgePlan(False, "too far"),
                        nd.NudgeResult("refused", "too far")), say=lambda s: None)
    assert not refused.ok and "too far" in refused.say
    stuck = tn.settle(lambda: _look(0.06, 0.0, 0.0), lambda mv, t: (nd.NudgePlan(True, ""), nd.NudgeResult("done", "")),
                      rounds=2, looks=1, say=lambda s: None)
    assert not stuck.ok and "after 2 nudges" in stuck.say and len(stuck.rounds) == 3
    blind = tn.settle(lambda: SimpleNamespace(table=None, move={}), lambda mv, t: None, say=lambda s: None)
    assert not blind.ok and "can't see the table" in blind.say


# --- the twin: the table, the arm's FK with the paddle ---------------------------------------------------------------
@pytest.fixture(scope="module")
def ready_kin():
    """The arm's FK in run 8's ready pose (grip B sleeve) with the torso in setup's stance for a 0.76 m table."""
    import json

    from roplay.embodiment.profile import load_profile
    from roplay.rally.config import load_rally
    from roplay.rally.paddle import PaddleKin
    from roplay.rally.robot_play import READY_FILE
    from roplay.rally.table_setup import stance_for_table

    cfg, prof = load_rally(), load_profile("agibot_g2_omnipicker")
    q = json.loads(Path(READY_FILE).read_text())["q"]
    posture, _, _ = stance_for_table(prof, 0.76)
    return PaddleKin(prof, cfg, posture), cfg, q


def _table_at(standoff: float, top_over_base: float):
    from roplay.rally.geometry import TableFrame

    return TableFrame(np.eye(3), np.array([-(standoff + 1.37), -0.30, -top_over_base]))


def test_the_ready_paddle_at_the_spot_nudges_and_one_low_over_the_end_is_refused(ready_kin):
    from roplay.rally import table_nudge as tn
    from roplay.rally.geometry import paddle_corners

    kin, cfg, q = ready_kin
    pts, labels = tn.robot_points(kin, cfg, q)
    assert {"base", "paddle", "right hand", "torso"} <= set(labels)
    top = 0.76 - 0.041  # the top over base_link (the twin's base_link is 41 mm over the floor)
    spot = nd.plan_nudge((0.05, 0.03, math.radians(2.0)), pts, labels, tn.table_keepout(_table_at(0.764, top)))
    assert spot.ok and spot.clearance >= nd.NUDGE_CLEAR_M, spot.why
    assert spot.check_ms < 200.0
    pos, R = kin.fk(q)
    pc = paddle_corners(pos, R, cfg)
    # the end line 4 cm past the paddle's front, the top 3 cm under its lowest corner: forward runs it in over the top
    near = _table_at(float(pc[:, 0].max()) + 0.04, float(pc[:, 2].min()) - 0.03)
    lp = nd.plan_nudge((0.08, 0.0, 0.0), pts, labels, tn.table_keepout(near))
    assert not lp.ok and lp.nearest in ("paddle", "right hand", "right arm"), lp.why


def test_twin_table_base_moves_the_table_by_what_it_drove_and_a_person_holds_it():
    from roplay.rally import table_nudge as tn
    from roplay.rally.geometry import TableFrame

    t0 = TableFrame.behind_end(standoff=0.82, y=0.26, base_z=-0.719, yaw=math.radians(-3.0))
    tb = tn.TwinTableBase(t0, twist_gain=1.22)
    try:
        pts = nd.footprint_points()
        plan = nd.plan_nudge((0.05, 0.04, math.radians(3.0)), pts, ["base"] * len(pts), tn.table_keepout(t0))
        assert plan.ok
        _at(tb.world, 0.8, lambda: setattr(tb.scene, "person", (0.0, -0.55)))
        _at(tb.world, 2.0, lambda: setattr(tb.scene, "person", None))
        r = nd.drive_nudge(tb.driver, plan, threading.Event())
        assert r.status == "done" and r.held_s > 0.5, r
        now = tb.table_now()
        x, y, th = tb.world.true
        # the robot's base_link in the new table frame == the old frame's view of where it drove
        assert np.allclose(now.to_table(np.zeros(3)), t0.to_table(np.array([x, y, 0.0])), atol=1e-9)
    finally:
        tb.close()


def test_setup_twin_nudge_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("ROPLAY_DATA", str(tmp_path))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import importlib

    import play_rally_robot as prr

    importlib.reload(prr)  # (DATA read at import)
    rc = prr.main(["setup", "--twin", "--nudge", "--twin-standoff", "0.82", "--twin-y", "0.26", "--twin-yaw-deg", "-3"])
    import json

    run = sorted((tmp_path / "ping_pong").glob("*_setup"))[-1]
    s = json.loads((run / "summary.json").read_text())
    assert rc == 0, s
    nudges = [r for r in s["nudge"] if "nudge" in r]
    assert 1 <= len(nudges) <= 3 and all(r["nudge"]["status"] == "done" for r in nudges)
    # the default twin spot is ~30 cm off: more than a nudge, refused and said
    rc2 = prr.main(["setup", "--twin", "--nudge"])
    run2 = sorted((tmp_path / "ping_pong").glob("*_setup"))[-1]
    s2 = json.loads((run2 / "summary.json").read_text())
    assert rc2 != 0 and "more than a nudge" in json.dumps(s2)
