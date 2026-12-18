"""The rehearsal gate's gap by commanded speed (roplay.sim.gate, 12-14): each stretch of motion is held to the gap its
own commanded joint speed needs (the measured tracking fit, at the next measured speed at or above it), never wider
than the session cap's gap; a slow close keeps 20 mm, a transit move over 1.0 rad/s at the 1.5 cap keeps 25.6 mm."""

import pytest

from roplay.robot import speed_policy
from roplay.sim import gate as G
from roplay.sim.gate import REHEARSE_GAP, SPEED_HOLD_S, ClearanceGate, measured_speed_at, rehearsal_gap
from roplay.sim.robot import SimRobot
from roplay.sim.tabletop import to_scene

from tests.test_rehearsal_gate import J1, _lowered, _meas, _plate_under

CAP_GAP = rehearsal_gap(1.5)["gap_m"]  # 25.6 mm: the 1.5 rad/s session cap's (16 mrad x 0.8 m / 0.5)


def _gate(r, cap=1.5):
    g = rehearsal_gap(cap)
    return ClearanceGate(r, gap=g["gap_m"], cap_rad_s=cap, base_gap=g["base_m"], lever_m=g["lever_m"])


def _robot(obstacles=(), fast=False, monkeypatch=None):
    if fast:  # the operator-only session: class speeds up to 1.5 rad/s
        monkeypatch.setenv(speed_policy.OPERATOR_ENV, "1")
    return SimRobot(scene=to_scene(_meas(obstacles=list(obstacles))), sensor_noise=False)


@pytest.mark.parametrize("v, at", [(0.0, 0.3), (0.11, 0.3), (0.3, 0.3), (0.3005, 0.3), (0.31, 1.0), (1.0, 1.0),
                                   (1.02, 1.5), (1.43, 1.5), (1.5, 1.5), (1.6, None)])
def test_a_speed_is_held_to_the_next_measured_one(v, at):
    assert measured_speed_at(v) == at


def test_gap_at_follows_the_fit_never_above_the_cap():
    r = _robot()
    g = _gate(r)
    assert g.gap == pytest.approx(0.0256)
    assert g.gap_at(0.0) == g.gap_at(0.11) == g.gap_at(0.38) == g.gap_at(1.0) == pytest.approx(REHEARSE_GAP)
    assert g.gap_at(1.02) == g.gap_at(1.43) == g.gap_at(1.5) == pytest.approx(CAP_GAP)
    assert g.gap_at(3.0) == pytest.approx(CAP_GAP)  # (above the cap: a hold's snap, clipped to the cap)
    g1 = _gate(_robot(), cap=1.0)  # a 1.0 cap's session: never wider than its own gap
    assert g1.gap_at(1.0) == pytest.approx(REHEARSE_GAP)


def test_a_commanded_speed_sizes_the_gap_for_the_hold_window():
    r = _robot()
    g = _gate(r)
    g.note_speed(1.0, 1.5)
    g.note_speed(1.1, 0.2)
    assert g.speed_now(1.1) == 1.5
    assert g.speed_now(1.0 + SPEED_HOLD_S - 0.01) == 1.5
    assert g.speed_now(1.0 + SPEED_HOLD_S + 0.05) == 0.2  # the fast command aged out; the slow one still in
    assert g.speed_now(1.1 + SPEED_HOLD_S + 0.05) == 0.0


def test_without_a_cap_the_gate_is_as_ever():
    g = ClearanceGate(_robot(), gap=0.0256)
    assert g._cmd_ids is None
    g.attach()
    rep = g.report()
    assert rep["gap_by_stage"] is None and rep["gap_m"] == pytest.approx(0.0256)


def test_a_slow_pass_22mm_over_an_obstacle_passes_at_the_1_5_cap_a_fast_one_fails(monkeypatch):
    """test_rehearsal_gate's S9 pass (the hand down to ~22 mm over a seen plate): at the 1.5 rad/s session cap the old
    gate refused it whatever the speed (25.6 mm everywhere). Now the move at 0.3 rad/s is held to 20 mm and passes; the
    same move at 1.5 rad/s is held to the cap's 25.6 mm and is refused, as before."""
    p, low, q1 = _lowered()
    out = {}
    for vel in (0.3, 1.5):
        r = _robot([_plate_under(p, low - 0.024)], fast=True, monkeypatch=monkeypatch)
        gate = _gate(r).attach()
        r.move_joints([J1], [q1 - 0.3], vel=vel)
        r.advance(0.2)
        out[vel] = (gate.ok, gate.report())
    ok, rep = out[0.3]
    assert ok, rep["violations"]
    st = rep["gap_by_stage"]["start"]
    assert st["gap_m"] == pytest.approx(REHEARSE_GAP) and 0.29 <= st["cmd_rad_s"] <= 0.31, st
    ok, rep = out[1.5]
    assert not ok
    v = rep["violations"][0]
    assert "obstacle_seen_0" in v["pair"] and v["need_m"] == pytest.approx(CAP_GAP), v
    assert rep["gap_by_stage"]["start"]["gap_m"] == pytest.approx(CAP_GAP)


def test_after_a_fast_move_stops_the_gap_comes_down_only_after_the_hold(monkeypatch):
    r = _robot(fast=True, monkeypatch=monkeypatch)
    gate = _gate(r).attach()
    q = r.joint_positions([J1])[0]
    r.move_joints([J1], [q - 0.3], vel=1.5)
    t_end = r.now()
    r.advance(0.1)
    gate.check()
    assert gate.gap_now == pytest.approx(CAP_GAP)  # still in the window: the real arm may still be catching up
    r.advance(SPEED_HOLD_S)
    gate.check()
    assert gate.gap_now == pytest.approx(REHEARSE_GAP) and r.now() > t_end + SPEED_HOLD_S


def test_start_floors_are_set_against_the_cap_gap(monkeypatch):
    """A pair 22 mm apart at the start (closer than the cap's 25.6, wider than 20) gets its start floor as with the
    session gap everywhere: a fast move later can't fail it for being where it started."""
    p, low, q1 = _lowered()
    r = _robot([_plate_under(p, low - 0.022)], fast=True, monkeypatch=monkeypatch)
    r.move_joints([J1], [q1 - 0.3], vel=0.3)
    r.advance(0.5)
    gate = _gate(r).attach()
    assert gate.report()["start_exceptions"]
    r.move_joints([J1], [q1 - 0.25], vel=1.5)  # away from it, fast
    assert gate.ok, gate.report()["violations"]


def test_a_speed_the_fit_has_no_data_for_fails_closed(monkeypatch):
    r = _robot()
    gate = _gate(r).attach()
    monkeypatch.setattr(G, "TRACK_ERR_MEASURED", ((0.3, 0.005), (1.0, 0.007)))  # 1.5 unmeasured from here on
    gate._gap_memo.clear()
    gate.note_speed(r.now(), 1.2)
    gate.check()
    assert not gate.ok
    assert "faster than any measured tracking" in gate.why()
    assert gate.gap_now == pytest.approx(0.0256)


def test_a_planned_legs_samples_size_the_gap(monkeypatch):
    """A split rehearsal's free-space leg (TrajectoryGate.check_leg): the samples' own speeds size the gap."""
    from roplay.sim.gate_traj import TrajectoryGate

    r = _robot()
    gate = _gate(r).attach()
    tg = TrajectoryGate(gate=gate)
    q0 = r.joint_positions([J1])[0]
    t0 = r.now() + 1.0

    def leg(stage, vel, t):
        return [(t + k * 0.01, {J1: q0 - vel * k * 0.01, "idx71_gripper_r_inner_joint1": 5.0 * k}, stage)
                for k in range(20)]

    tg.check_leg(r.d.qpos.copy(), leg("pick:reach:x", 1.5, t0))
    tg.check_leg(r.d.qpos.copy(), leg("discard:lower:x", 0.2, t0 + 2.0))  # (the gripper's own speed doesn't count)
    by = gate.report()["gap_by_stage"]
    assert by["pick:reach"]["gap_m"] == pytest.approx(CAP_GAP)
    assert by["discard:lower"]["gap_m"] == pytest.approx(REHEARSE_GAP)
    assert by["discard:lower"]["cmd_rad_s"] == pytest.approx(0.2, abs=1e-6)


def test_the_receipt_and_summary_say_which_gap_each_phase_had():
    from roplay.sim.gate import gap_by_stage_line, min_clearance_line
    from roplay.sim.rehearse import gap_receipt, summary

    clear = {"gap_m": 0.0256, "min_world_m": {"pick:close": {"m": 0.022, "pair": "a|table", "need_m": 0.020}},
             "gap_by_stage": {"pick:reach": {"gap_m": 0.0256, "cmd_rad_s": 1.43, "checks": 9},
                              "pick:close": {"gap_m": 0.020, "cmd_rad_s": 0.11, "checks": 40}}}
    g = gap_receipt(dict(rehearsal_gap(1.5), source="session"), clear)
    assert g["gap_m"] == pytest.approx(0.0256) and g["by_stage"]["pick:close"]["gap_m"] == 0.020
    assert g["sized_by"] == "commanded joint speed"
    assert min_clearance_line(clear) == "pick:close 22/20"
    assert gap_by_stage_line(clear) == "pick:reach 25.6 mm @1.43, pick:close 20.0 mm @0.11"
    s = summary({"item": "x", "ok": True, "why": "done", "clearance": clear, "gap": g})
    assert "pick:close 22/20" in s and "gap by phase" in s and "pick:reach 25.6 mm @1.43" in s
    assert gap_receipt(rehearsal_gap(1.5), {"gap_by_stage": None})["sized_by"] == "session cap"


@pytest.mark.parametrize("raw, floor", [(None, None), ("", None), ("x", None), ("nan", None), ("12", 0.012),
                                        ("2", G.GAP_MIN), ("30", REHEARSE_GAP)])
def test_the_carry_floor_reads_its_env_clipped(raw, floor):
    env = {} if raw is None else {G.CARRY_GAP_ENV: raw}
    assert G.carry_gap_floor(env) == (None if floor is None else pytest.approx(floor))


def test_a_carry_floor_lowers_only_the_carry_never_under_the_measured_deviation(monkeypatch):
    """ROPLAY_CARRY_GAP_MM (12-17, robot trials of a candidate): the carry stage's floor in place of 20 mm; every other
    stage as before; the S9 deviation term of the carry's commanded speed still holds (1.0 rad/s: 7 mrad x 0.8 m / 0.5
    = 11.2 mm), and a carry over 1.0 rad/s keeps the 1.5 cap's 25.6 mm. Unset: every stage as before."""
    from roplay.sim.gate_traj import TrajectoryGate

    def run(carry_mm):
        if carry_mm is None:
            monkeypatch.delenv(G.CARRY_GAP_ENV, raising=False)
        else:
            monkeypatch.setenv(G.CARRY_GAP_ENV, str(carry_mm))
        r = _robot()
        gate = _gate(r).attach()
        tg = TrajectoryGate(gate=gate)
        q0 = r.joint_positions([J1])[0]
        t0 = r.now() + 1.0

        def leg(stage, vel, t):
            return [(t + k * 0.01, {J1: q0 - vel * k * 0.01}, stage) for k in range(20)]

        tg.check_leg(r.d.qpos.copy(), leg("discard:carry:x", 0.9, t0))
        tg.check_leg(r.d.qpos.copy(), leg("pick:reach:x", 0.9, t0 + 2.0))
        return gate.report()["gap_by_stage"]

    by = run(None)
    assert by["discard:carry"]["gap_m"] == by["pick:reach"]["gap_m"] == pytest.approx(REHEARSE_GAP)
    by = run(14)
    assert by["discard:carry"]["gap_m"] == pytest.approx(0.014)
    assert by["pick:reach"]["gap_m"] == pytest.approx(REHEARSE_GAP)
    by = run(5)  # under the measured deviation's term at 1.0 rad/s: held to it
    assert by["discard:carry"]["gap_m"] == pytest.approx(rehearsal_gap(1.0, base=0.0)["gap_m"]) == pytest.approx(0.0112)
