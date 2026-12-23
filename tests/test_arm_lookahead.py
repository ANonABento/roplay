"""Command lookahead (roplay/runtime/g2/arm_lookahead.py, docs/research/arm_lookahead.md): off = the streams
bit-identical to before; on = the arm closer to its plan, every limit held on what is sent, the goal never
overshot, gate holds as before, the tube on the plan too. RealG2 runs over tests/test_real_g2.py's FakeArm (the
fitted dead time + second-order joint); the stop test over test_stop_test_ramp.py's fake GDK."""

import glob
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from roplay.embodiment.profile import load_profile
from roplay.motion import timing
from roplay.runtime.g2 import arm_lookahead as LA
from tests.test_real_g2 import R1, R2, _robot, g2  # noqa: F401  (the fixture)
from tests.test_stop_test_ramp import _peak_step, _run, _sent, bench  # noqa: F401  (the fixture)

PROFILE = load_profile("agibot_g2_omnipicker")
NAMES = ["idx61_arm_r_joint1", "idx62_arm_r_joint2", "idx64_arm_r_joint4"]


def _move(cap=0.3, acc=0.5):
    lim = replace(timing.limits(PROFILE), vel=cap * 0.95, acc=acc, cap=cap)
    W = np.array([[0.0, 0.0, 0.0], [0.6, -0.3, 0.2], [0.9, 0.1, 0.5]])
    return np.vstack([W[:1], timing.time_path(W, lim)]), lim


# --- the switch ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("v, want", [("", None), ("0", None), ("off", None), ("1", "uniform"), ("on", "uniform"),
                                     ("joint", "joint"), ("0.05", "0.05"), ("0.0", None)])
def test_the_switch_is_off_by_default_and_parses(v, want):
    assert LA.setting(v) == want


def test_the_switch_refuses_nonsense_and_too_much(monkeypatch):
    for bad in ("yes please", "0.5", "-0.01"):
        with pytest.raises(ValueError):
            LA.setting(bad)
    monkeypatch.delenv(LA.ENV, raising=False)
    assert LA.setting() is None and LA.taus(NAMES) is None
    assert LA.taus(NAMES + ["idx01_body_joint1"], "1") == [LA.TAU_UNIFORM] * 3 + [0.0]  # no lead off the arms


# --- advance -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cap, acc", [(0.3, 0.5), (0.75, 1.5), (1.0, 2.0), (2.0, 4.0)])
@pytest.mark.parametrize("mode", ["1", "joint"])
def test_a_time_optimal_move_is_prerolled_inside_its_own_limits(cap, acc, mode):
    Q, lim = _move(cap, acc)
    tau = LA.taus(NAMES, mode)
    C, P, info = LA.advance(Q, lim.dt, tau, cap_step=cap * lim.dt, acc_step=acc * lim.dt ** 2)
    assert info["mode"] == "preroll", info  # a time-optimal plan has no room to warp the lead in
    k = info["preroll"]
    assert k == 8 and len(C) == len(P) == len(Q) + k
    assert np.array_equal(P[k:], Q) and np.all(P[:k] == Q[0])  # the plan, held at its start for the pre-roll
    step, step_plan = np.abs(np.diff(C, axis=0)).max(axis=0), np.abs(np.diff(Q, axis=0)).max(axis=0)
    assert np.all(step <= np.abs(np.diff(Q, axis=0)).max() + 1e-12) and step.max() <= cap * lim.dt + 1e-12
    assert np.all(step <= step_plan + 1e-12)  # per joint: never faster than that joint's own plan
    acc_c = np.abs(np.diff(C, 2, axis=0)).max()
    assert acc_c <= max(np.abs(np.diff(Q, 2, axis=0)).max(), acc * lim.dt ** 2) + 1e-12
    assert np.array_equal(C[-1], Q[-1]) and np.array_equal(C[0], Q[0])  # from where it stands, to the goal
    assert np.all(C >= Q.min(axis=0) - 1e-12) and np.all(C <= Q.max(axis=0) + 1e-12)  # never past the goal
    lead = [round(t / lim.dt) for t in tau]
    for j, n in enumerate(lead):  # joint j is its plan, n ticks early (to within the sub-tick interpolation)
        assert np.abs(C[k:len(C) - n, j] - P[k + n:, j]).max() <= np.abs(np.diff(Q[:, j])).max() + 1e-12


def test_a_plan_with_room_warps_the_lead_in_and_keeps_its_length():
    t = np.linspace(0, 6.0, 601)
    Q = np.stack([0.1 * (1 - np.cos(np.pi * t / 6.0))] * 2, axis=1)  # one slow half-cosine, rest to rest
    C, P, info = LA.advance(Q, 0.01, [LA.TAU_UNIFORM] * 2, cap_step=0.003, acc_step=0.5 * 1e-4)
    assert info["mode"] == "warp" and len(C) == len(Q) and np.array_equal(P, Q)
    assert np.abs(np.diff(C, axis=0)).max() <= np.abs(np.diff(Q, axis=0)).max() + 1e-12
    assert np.abs(np.diff(C, 2, axis=0)).max() <= 0.5 * 1e-4 + 1e-12  # within the accel limit given
    mid = len(Q) // 2
    assert abs(C[mid, 0] - np.interp((mid * 0.01) + LA.TAU_UNIFORM, t, Q[:, 0])) < 1e-9  # full lead mid-move
    assert np.array_equal(C[-1], Q[-1])


def test_a_move_ending_in_motion_without_room_is_sent_as_planned():
    Q = np.stack([np.arange(100) * 0.0029] * 2, axis=1)  # at the cap from the first tick to the last
    C, P, info = LA.advance(Q, 0.01, [0.078, 0.078], cap_step=0.003)
    assert info["mode"] is None and "not advanced" in info["why"]
    assert np.array_equal(C, Q) and np.array_equal(P, Q)


def test_the_link_limit_is_checked_on_the_advanced_stream():
    Q, lim = _move(0.75, 1.5)
    tau = [0.040, 0.080, 0.120]  # very different leads: the commanded poses leave the plan's path

    def steps(A):  # a stand-in link point: moves with the difference of joints 1 and 3 (m per rad)
        return np.abs(np.diff(A[:, 0] - A[:, 2]))

    plan_link = steps(Q).max()
    C, P, info = LA.advance(Q, lim.dt, tau, cap_step=0.75 * lim.dt, link=(steps, plan_link / lim.dt))
    if info["mode"] is not None:
        assert steps(C).max() <= plan_link + 1e-12
    else:
        assert "link" in info["why"] or "step" in info["why"] or "accel" in info["why"]
    C2, _, info2 = LA.advance(Q, lim.dt, [0.078] * 3, cap_step=0.75 * lim.dt, link=(steps, plan_link / lim.dt))
    assert info2["mode"] == "preroll" and steps(C2).max() <= plan_link + 1e-12  # one shared lead: the path's own


def test_the_stop_tests_swing_is_the_plan_shifted_and_under_its_cap():
    amp, cap = 0.15, 2.0
    period = 2 * np.pi * amp / (cap * 5 / 6)
    t = np.arange(0, 20.0, 0.001)
    pc = np.array([LA.sine_command(x, 0.3, amp, period, LA.TAU_UNIFORM) for x in t])
    assert np.abs(np.diff(pc[:, 1])).max() / 0.001 <= cap
    steady = t > 3.5
    assert np.allclose(pc[steady, 1], [LA.sine_command(x + LA.TAU_UNIFORM, 0.3, amp, period, 0.0)[0]
                                       for x in t[steady]])
    assert all(LA.sine_command(x, 0.3, amp, period, 0.0)[0] == LA.sine_command(x, 0.3, amp, period, 0.0)[1]
               for x in t[::997])


# --- the real streaming path (RealG2 over the fake arm) ---------------------------------------------------
def _stream(g2, monkeypatch, on, pause_at=None, tube=None):
    """timing.stream of one move on RealG2 (lookahead `on`); per tick: (sent, plan, the arm after it)."""
    arm, real_g2, gate = g2
    monkeypatch.setenv("ROPLAY_LOOKAHEAD", "1" if on else "0")
    r = _robot(real_g2, arm)
    q0 = dict(zip([R1, R2], r.commanded_positions([R1, R2])))
    path = np.array([[q0[R1], q0[R2]], [q0[R1] + 0.35, q0[R2] - 0.2], [q0[R1] + 0.5, q0[R2] + 0.05]])
    if tube is not None:
        r.set_tube({"names": [R1, R2], "q": tube(path).tolist(), "const": {}})
    log, held = [], {"n": 0}
    orig = r.servo

    def servo(names, q, plan=None):
        if pause_at is not None and len(log) == pause_at:
            gate.pause("console PAUSE")
        (orig(names, q) if plan is None else orig(names, q, plan=plan))
        log.append((list(q), list(plan if plan is not None else q), [arm.q[R1], arm.q[R2]]))

    def hook(a):
        if gate.state() is not None:
            held["n"] += 1
            if held["n"] >= 40:
                gate.rearm()

    arm.on_send = hook
    r.servo = servo
    timing.stream(r, [R1, R2], path, end=False)
    for _ in range(60):  # the arm settles on its last command
        r.servo([R1, R2], log[-1][0])
    r.end_servo()
    return r, path, log, arm


def test_lookahead_off_streams_exactly_what_was_streamed_before(g2, monkeypatch):
    """Off: what goes to the HAL is tick for tick the planned samples, as the plain loop sent them."""
    arm, real_g2, gate = g2
    monkeypatch.delenv("ROPLAY_LOOKAHEAD", raising=False)
    r = _robot(real_g2, arm)
    assert r.lookahead is None and "lookahead" not in r.receipt()
    q0 = dict(zip([R1, R2], r.commanded_positions([R1, R2])))
    path = np.array([[q0[R1], q0[R2]], [q0[R1] + 0.35, q0[R2] - 0.2], [q0[R1] + 0.5, q0[R2] + 0.05]])
    lim = timing.limits(r.profile)
    want = timing.time_path(path, lim, link=timing.link_for(r, [R1, R2]))
    lo = np.array([r.profile.safe_range(n)[0] + 1e-4 for n in (R1, R2)])
    hi = np.array([r.profile.safe_range(n)[1] - 1e-4 for n in (R1, R2)])
    want = np.minimum(np.maximum(want, lo), hi)
    n0 = len(arm.sent)
    timing.stream(r, [R1, R2], path)
    sent = [q for names, q in arm.sent[n0:] if names == [R1, R2]]
    assert sent == [[float(v) for v in q] for q in want]  # bit for bit
    assert not r.entries("lookahead")


def test_lookahead_on_tracks_the_plan_inside_every_limit(g2, monkeypatch):
    def err(log):  # arm vs plan at the same tick, worst joint
        return max(max(abs(a - p) for a, p in zip(q, pl)) for _, pl, q in log)

    r_off, path, log_off, _ = _stream(g2, monkeypatch, on=False)
    e_off = err(log_off)
    arm, real_g2, gate = g2
    arm.q.update(dict(zip([R1, R2], path[0])))  # back to the start, at rest
    arm.c.update(dict(zip([R1, R2], path[0])))
    arm.v.update({R1: 0.0, R2: 0.0})
    arm.pending.clear()
    dense = lambda p: np.vstack([a + (b - a) * s for a, b in zip(p, p[1:]) for s in np.linspace(0, 1, 60)])  # noqa: E731
    r, path2, log, arm = _stream(g2, monkeypatch, on=True, tube=dense)  # tube: the planned path, densely
    assert np.allclose(path2, path)
    e_on = err(log)
    assert r.lookahead == "uniform"
    la = r.entries("lookahead")
    assert la and la[0].data["mode"] == "preroll" and la[0].data["preroll"] == 8
    assert e_on < 0.35 * e_off, (e_on, e_off)  # the arm much closer to its plan (fake arm: ~78 ms of lag)
    rc = r.receipt()
    assert rc["ok"] and not rc["violations"], rc  # the speed rule on every requested / sent step, the tube
    assert rc["requested_top_speed_rad_s"] <= 0.3 * 1.01 and rc["top_speed_rad_s"] <= 0.3 + 1e-6
    assert rc["lookahead"]["ticks"] > 100 and rc["lookahead"]["lead_max_mrad"] > 5
    goal = path[-1]
    sent = np.array([c for c, _, _ in log])
    assert np.array_equal(sent[-1], goal)  # ends on the goal
    sgn = np.sign(goal - path[0])
    assert np.all((sent - goal) * sgn <= 1e-12)  # never commanded past it


def test_a_pause_during_lookahead_holds_where_the_arm_is_as_without_it(g2, monkeypatch):
    for on in (False, True):
        arm, real_g2, gate = g2
        r, path, log, arm = _stream(g2, monkeypatch, on=on, pause_at=120)
        rc = r.receipt()
        assert rc["ok"], rc
        holds = [s for s in rc["stops"] if s["kind"] == "pause"]
        assert len(holds) == 1 and rc["rejoins"]
        # while held, the HAL got the arm's own position at the hold, every tick (the Servo's hold, untouched)
        sent = [q for names, q in arm.sent if names == [R1, R2]]
        runs = [k for k in range(1, len(sent)) if sent[k] == sent[k - 1]]
        assert len(runs) >= 39
        assert rc["plan_gap_max_mrad"] < 3.0  # back onto the sent path, not across
        arm.q.update(dict(zip([R1, R2], path[0])))
        arm.c.update(dict(zip([R1, R2], path[0])))
        arm.v.update({R1: 0.0, R2: 0.0})
        arm.pending.clear()
        gate.rearm()


def test_the_tube_checks_the_plan_pose_too(g2, monkeypatch):
    arm, real_g2, gate = g2
    from roplay.robot.safety import SafetyViolation

    monkeypatch.setenv("ROPLAY_LOOKAHEAD", "1")
    r = _robot(real_g2, arm)
    q0 = r.commanded_positions([R1])[0]
    r.set_tube({"names": [R1], "q": [[q0 + 0.005 * k] for k in range(21)], "const": {}}, rad=0.02)
    r.servo([R1], [q0 + 0.002], plan=[q0 + 0.001])  # both inside
    with pytest.raises(SafetyViolation, match="left the rehearsed path"):
        r.servo([R1], [q0 + 0.004], plan=[q0 + 0.25])  # the command inside, its plan far outside


def test_stage_marks_go_by_the_plan_not_the_advanced_command(g2, monkeypatch):
    arm, real_g2, gate = g2
    monkeypatch.setenv("ROPLAY_LOOKAHEAD", "1")
    r = _robot(real_g2, arm)
    q0 = r.commanded_positions([R1])[0]
    path = np.array([[q0], [q0 + 0.2], [q0 + 0.4]])
    plans, at = [], {}
    orig = r.servo

    def servo(names, q, plan=None):
        orig(names, q, plan=plan)
        plans.append(plan[0])

    r.servo = servo
    lim = timing.limits(r.profile)
    _, ticks = timing.time_path(path, lim, at=[1], link=timing.link_for(r, [R1]))
    want = timing.time_path(path, lim, link=timing.link_for(r, [R1]))[ticks[0], 0]
    timing.stream(r, [R1], path, marks={1: lambda: at.setdefault("k", len(plans))})
    assert abs(plans[at["k"]] - want) < 1e-12  # the tick the mark fired on is the plan's waypoint tick


# --- the stop test's option (subprocess over the fake GDK) ----------------------------------------------------
def test_the_stop_test_sends_its_swing_ahead_with_lookahead_and_tracks(bench):
    env, tmp = bench
    code, out = _run(env, ["--joints", "4", "--amp", "0.05", "--pauses", "1", "--lookahead", "--track"], timeout=120)
    assert code == 0, out
    assert "LOOKAHEAD 1: leads [78] ms" in out
    res = json.loads(Path(sorted(glob.glob(str(tmp / "data" / "a1" / "stop_test_*[0-9].json")))[0]).read_text())
    assert res["lookahead"]["tau_s"] == [LA.TAU_UNIFORM] and "track" in res
    assert all("lag_plan" in s for s in res["stops"])
    assert _peak_step(_sent(tmp)) * 100 <= 0.3 + 1e-9  # the advanced swing under the cap
    tr = json.loads(Path(glob.glob(str(tmp / "data" / "a1" / "stop_test_*_trace.json"))[0]).read_text())
    assert tr["rows"] and len(tr["columns"]) == 2 + 3
    if res["track"]["samples"]:  # the fake arm is where it was sent: on the command, ahead of the plan
        assert res["track"]["cmd_max_mrad"] < 1.0 < res["track"]["plan_max_mrad"]


def test_the_stop_test_without_lookahead_writes_what_it_wrote(bench):
    env, tmp = bench
    code, out = _run(env, ["--joints", "4", "--amp", "0.05", "--pauses", "0"])
    assert code == 0, out
    res = json.loads(Path(glob.glob(str(tmp / "data" / "a1" / "stop_test_*.json"))[0]).read_text())
    assert "lookahead" not in res and "track" not in res
    assert all("lag_plan" not in s for s in res["stops"])
    assert not glob.glob(str(tmp / "data" / "a1" / "stop_test_*_trace.json"))


def test_the_ramp_checks_tube_rule_uses_the_plan_lag_only_when_asked():
    import importlib.util

    spec = importlib.util.spec_from_file_location("speed_ramp_check", Path(__file__).resolve().parents[1]
                                                  / "scripts" / "speed_ramp_check.py")
    src = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(src)
    s = PROFILE.speed_caps
    model = src.StopModel(s.envelope_decel_rad_s2, s.tracking_lag_s, s.lever_m_per_rad)
    stop = {"speed": 1.2, "travel_mrad": 100.0, "halt_ms": 120.0, "lag": 0.090, "lag_plan": 0.012, "kind": "pause"}
    bad, _ = src.check([stop], 1.5, model, 10.0, 1.0)
    assert any("trailed its command by 90 mrad" in b for b in bad)  # default: unchanged, on the command
    bad, _ = src.check([stop], 1.5, model, 10.0, 1.0, lag_vs_plan=True)
    assert not any("trailed" in b for b in bad), bad
    stop["lag_plan"] = 0.060
    bad, _ = src.check([stop], 1.5, model, 10.0, 1.0, lag_vs_plan=True)
    assert any("trailed its PLAN by 60 mrad" in b for b in bad)
