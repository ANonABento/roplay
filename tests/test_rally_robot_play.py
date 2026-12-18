"""The real-arm returns / rally path (12-14, step `robot`): the speed gate, the base's numbers, the twin's copy of the
robot's link limit, the per-point log and the shadow swings' software ball."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def prof():
    from roplay.embodiment.profile import load_profile

    return load_profile("agibot_g2_omnipicker")


def test_speed_gate_follows_the_stop_test_evidence(prof):
    from roplay.embodiment.profile import evidence_ceiling
    from roplay.rally.robot_play import MORNING_CAP_RAD_S, speed_refusal

    assert speed_refusal(prof, MORNING_CAP_RAD_S, operator_only=True) is None  # 1.5: inside the 12-08 stops
    assert "ROPLAY_OPERATOR_ONLY" in speed_refusal(prof, MORNING_CAP_RAD_S, operator_only=False)
    assert speed_refusal(prof, prof.control.max_joint_vel_rad_s, operator_only=False) is None  # NEAR: no flag needed
    above = evidence_ceiling(prof) + 0.5
    assert "stop-test evidence" in speed_refusal(prof, above, operator_only=True)  # never above a passing stop
    # inside the evidence (2.0 stopped in 0.168 s) and ping pong's own top (speed_caps.rally_top_rad_s, user 12-17)
    assert speed_refusal(prof, evidence_ceiling(prof), operator_only=True) is None
    assert speed_refusal(prof, 2.0, operator_only=True) is None
    assert "ROPLAY_OPERATOR_ONLY" in speed_refusal(prof, 2.0, operator_only=False)
    assert "stop-test evidence" in speed_refusal(prof, 2.01, operator_only=True)
    # a lower ping pong top refuses above it (RealG2 would clip it); unset: the transit class 1.5, as before
    low = prof.model_copy(update={"speed_caps": prof.speed_caps.model_copy(update={"rally_top_rad_s": 1.8})})
    assert "top speed" in speed_refusal(low, 1.9, operator_only=True)
    unset = prof.model_copy(update={"speed_caps": prof.speed_caps.model_copy(update={"rally_top_rad_s": None})})
    assert "top speed" in speed_refusal(unset, 2.0, operator_only=True)


def test_rally_top_is_ping_pongs_only(prof):
    """12-17: 2.0 for the rally path only; session_top (demo 1, gestures, the rehearsal gate's fast session) stays the
    transit class 1.5, and the rehearsal gap at it is what it was."""
    from roplay.embodiment.profile import HARD_CEILING_RAD_S, SpeedCapSpec, evidence_ceiling
    from roplay.robot import speed_policy
    from roplay.sim.gate import rehearsal_gap
    from roplay.sim.rehearse import session_cap_rad_s

    assert prof.speed_caps.rally_top_rad_s == 2.0
    assert speed_policy.rally_top(prof) == 2.0 <= min(HARD_CEILING_RAD_S, evidence_ceiling(prof))
    assert speed_policy.session_top(prof) == 1.5 and prof.control.clear_cap() == 1.5
    op = session_cap_rad_s(prof, env={"ROPLAY_OPERATOR_ONLY": "1"})
    assert op == 1.5 and rehearsal_gap(op)["ok"]  # demo-1 operator sessions still rehearse
    assert not rehearsal_gap(2.0)["ok"]  # (and why the global top can't move: no tracking data at 2.0)
    with pytest.raises(ValueError):  # never above the code's ceiling: the field itself refuses
        SpeedCapSpec.model_validate({**prof.speed_caps.model_dump(), "rally_top_rad_s": 2.01})
    # a twin copy whose simulated arm lifts the speed ceiling does not lift rally_top past the field
    tw = prof.model_copy(update={"control": prof.control.model_copy(update={"twin_vel_override": 3.6})})
    assert speed_policy.rally_top(tw) == 2.0
    # less evidence lowers it: never above the fastest passing stop
    ev = prof.model_copy(update={"speed_caps": prof.speed_caps.model_copy(
        update={"measured_stops": [s for s in prof.speed_caps.measured_stops if s[0] < 2.0]})})
    assert speed_policy.rally_top(ev) == 1.5


def test_new_stop_evidence_alone_does_not_pass_the_code_ceiling(prof):
    """The evidence is entered in the profile (speed_caps.measured_stops); the code's HARD_CEILING_RAD_S (2.0) still
    bounds it: lifting a cap above 2.0 needs the ramp's stop AND the code line raised in the same change."""
    from roplay.rally.robot_play import speed_refusal

    sc = prof.speed_caps.model_copy(update={"measured_stops": [*prof.speed_caps.measured_stops, [2.5, 0.5, 0.21]]})
    ctl = prof.control.model_copy(update={"max_joint_vel_clear_rad_s": 2.5}) if hasattr(prof.control, "max_joint_vel_clear_rad_s") else prof.control
    p2 = prof.model_copy(update={"speed_caps": sc, "control": ctl})
    assert speed_refusal(p2, 2.5, operator_only=True) is not None


def test_base_numbers_match_the_frozen_scorecard():
    """robot_play's planner numbers are the ones scripts/rally_scorecard_base.sh measures."""
    from roplay.rally import robot_play as P

    sh = (ROOT / "scripts" / "rally_scorecard_base.sh").read_text()
    assert f"--acc {P.ACC_RAD_S2:g}" in sh
    assert "--correct-partial " + " ".join(f"{x:g}" for x in P.CORRECT_PARTIAL) in sh
    assert f"--table-watch {P.TABLE_WATCH}" in sh and "--lag-comp lead" in sh
    assert P.READY_FILE.relative_to(ROOT).as_posix() in sh
    ev = (ROOT / "scripts" / "rally_eval.py").read_text()
    assert re.search(rf'"--lead-s", type=float, default={P.LEAD_S}\b', ev)
    assert re.search(rf'"--plan-frac", type=float, default={P.PLAN_FRAC}\b', ev)
    assert re.search(rf'"--push-use", type=float, default={P.PUSH_USE}\b', ev)
    m8 = (ROOT / "scripts" / "rally_run8_matrix.sh").read_text()
    assert f"--reach-margin {P.REACH_MARGIN_M:g}" in m8 and f"--spin-prior {P.SPIN_PRIOR}" in m8


def test_twin_gets_the_robots_link_limit():
    from roplay.rally.robot_play import MirrorLinkSpeed, use_robot_link_limit
    from roplay.rally.twin import RallyTwin
    from roplay.robot.speed_cap import current_link_limit, link_speed_for

    tw = RallyTwin(seed=0, vel_override=1.5)
    assert current_link_limit(tw.robot) is None  # the raised-cap twin drops it
    use_robot_link_limit(tw.robot, 1.0)
    assert current_link_limit(tw.robot) == 1.0
    ls = link_speed_for(tw.robot)
    assert isinstance(ls, MirrorLinkSpeed)
    names = [j for a in tw.robot.profile.arms.values() for j in a.joints][-7:]
    q0 = tw.robot.joint_positions(names)
    q1 = [v + 0.01 for v in q0]
    assert 0.0 < ls.step(names, q0, q1) < 0.05  # 10 mrad on every joint moves a link point mm, not cm


def test_virtual_ball_feeds_at_the_camera_rate():
    from roplay.rally.point_log import CAMERA_HZ, PIPELINE_S, SERVE_AFTER_S, VirtualBall

    vb = VirtualBall(np.random.default_rng(0))
    assert vb.poll(0.0) == []
    vb.arm(0.0)
    assert vb.poll(SERVE_AFTER_S + PIPELINE_S - 0.01) == []  # nothing before the feed leaves + the pipeline
    obs = vb.poll(SERVE_AFTER_S + PIPELINE_S + 0.5)
    assert len(obs) == pytest.approx(0.5 * CAMERA_HZ, abs=2)
    xs = [o.pos_table_m[0] for o in obs]
    assert xs[0] > xs[-1]  # toward the robot (its end is -x)
    late = vb.poll(SERVE_AFTER_S + 10.0)
    assert vb.flight is None and min(o.pos_table_m[2] for o in late) < 0.0  # the flight ends past our end


def test_point_log_and_lag_analysis(tmp_path):
    from roplay.rally.point_log import PointLog, analyse

    class T:  # a table frame
        R, t = np.eye(3), np.zeros(3)

    class Rally:
        names = ["j1", "j2"]
        table = T()
        phase = "ready"

        def __init__(self):
            self.q = {"j1": 0.0, "j2": 0.0}

        def _q_cmd(self):
            return dict(self.q)

    class Robot:
        t = 0.0

        def now(self):
            return self.t

    r, rob = Rally(), Robot()
    log = PointLog(r, rob, None, tmp_path)
    lag, dt = 0.08, 0.01
    cmd = lambda t: 0.6 * np.sin(4.0 * t)  # noqa: E731 -- ~2.4 rad/s peak
    for k in range(300):
        rob.t = k * dt
        r.q = {"j1": cmd(rob.t), "j2": 0.0}
        log.tick(rob.t, {"j1": cmd(rob.t - lag), "j2": 0.0})
    log.end(None, {"landed": True})
    out = analyse(tmp_path)
    assert out["points"] == 1
    assert out["arm_lag_median_s"]["j1"] == pytest.approx(lag, abs=0.006)
    assert (tmp_path / "points" / "p000.npz").exists() and (tmp_path / "points_analysis.json").exists()


def test_play_refuses_an_uncovered_cap_before_anything_moves(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import play_rally_robot as prr

    monkeypatch.setattr(prr, "DATA", tmp_path)
    built = []
    monkeypatch.setattr(prr, "build_motion_rig", lambda *a, **k: built.append(1))
    assert prr.main(["returns", "--twin", "--cap", "2.5"]) == 1
    assert not built  # refused before any rig (or arm) was made
    summ = next(tmp_path.glob("ping_pong/*_returns/summary.json"))
    assert "stop-test evidence" in summ.read_text()
    for s in tmp_path.glob("ping_pong/*_returns/summary.json"):
        s.unlink()
    assert prr.main(["returns", "--twin", "--cap", "2.01"]) == 1  # 12-17: 2.0 is the top, nothing above
    assert not built
