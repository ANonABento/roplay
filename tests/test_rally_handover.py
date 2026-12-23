"""The paddle handover (roplay.rally.handover, `play_rally_robot.py take`): the offer, the close only on confirm, the
width gate, the wrist camera's pose check, the hold check's wiggle, and the stage end to end on the twin."""

from __future__ import annotations

import json
import queue
import sys
from pathlib import Path

import pytest

from roplay.embodiment.end_effector import ParallelGripper
from roplay.embodiment.profile import load_profile
from roplay.rally import handover as H
from roplay.rally.config import load_rally

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.fixture(scope="module")
def prof_cfg():
    return load_profile("agibot_g2_omnipicker"), load_rally()


def close_on(prof, cfg, case: str, seed: int = 0):
    sh = H.SleeveHand(prof, prof.arms[cfg.arm].end_effector, H.section_extra(case), seed=seed, start_width=H.open_width())
    g = ParallelGripper(sh, sh.tool, sh.spec)
    angle, effort = H.close_sleeve(g)
    return angle, effort, sh


def test_the_close_walks_in_then_goes_past_contact(prof_cfg):
    """Walked in 1 mm at a time to just outside the sleeve, then one command at -0.07 rad (robot 12-15: holds at full
    effort; -0.147, just past contact, relaxed to ~7 and wiggled)."""
    prof, cfg = prof_cfg
    _, _, sh = close_on(prof, cfg, "seated")
    assert abs(sh.spec.command_for_width(sh.commands[-1]) - H.CLOSE_TARGET_RAD) < 1e-6
    ramp = sh.commands[:-1]
    assert len(ramp) > 5 and min(ramp) >= H.RAMP_TO_M - 0.0011


def test_width_gate_per_insertion(prof_cfg):
    """With the seated angle known (the twin's), seated passes; nothing, a bare handle, 1-2 cm out and a fingertip off
    its pocket are flagged. Grip A's T faces are only 1 mm wider than the W faces: the camera's case. Without it (the
    robot until T1 measures it) only "blocked + full effort" is gated."""
    prof, cfg = prof_cfg
    for case, want_ok in (("seated", True), ("empty", False), ("bare", False), ("out_1cm", False), ("out_2cm", False),
                          ("not_seated", False), ("grip_a", True)):
        angle, effort, sh = close_on(prof, cfg, case)
        v = H.width_verdict(angle, effort, H.TWIN_HELD_ANGLE_RAD)
        assert v.ok == want_ok, (case, v)
        assert H.width_verdict(angle, effort).ok == (case != "empty")
        assert sh.t < 5.0
    a, e, _ = close_on(prof, cfg, "empty")
    assert "nothing" in H.width_verdict(a, e).say
    assert not H.width_verdict(-0.143, 7.0).ok  # 12-15: the weak hold that wiggled


def test_offer_pose_solves_on_the_rally_arm(prof_cfg):
    from roplay.rally.paddle import PaddleKin

    prof, cfg = prof_cfg
    kin = PaddleKin(prof, cfg)
    ok, q, problems = H.offer_pose(kin, {n: 0.0 for n in kin.joints})
    assert ok, problems
    p, R = kin.fk(q)
    sh = H.shoulder_base(kin)
    assert p[2] < sh[2] and (p[1] < sh[1]) == (cfg.arm == "right")  # below the shoulder, out on the rally arm's side
    assert set(q) == set(kin.joints) and all(cfg.arm[0] in n.split("_")[2] for n in q)  # the rally arm's joints only


def test_wiggle_stays_inside_the_safe_range(prof_cfg):
    prof, cfg = prof_cfg
    arm = prof.arms[cfg.arm].joints
    j6, j7 = arm[-2], arm[-1]
    lo, hi = prof.safe_range(j7)
    q = {n: 0.0 for n in arm}
    q[arm[3]] = -1.0  # (the elbow's safe range excludes 0)
    q[j7] = hi - 0.01  # at the limit: j7 can't wiggle, j6 does
    path = H.wiggle_path(q, [j6, j7], prof)
    assert path and all(abs(p[j7] - q[j7]) < 1e-12 for p in path) and max(abs(p[j6]) for p in path) > 0.05
    assert path[-1] == q


def test_pose_verdict_words():
    seen = {"delta": {"out_m": 0.0, "twist_deg": 90.0, "tilt_deg": 0.0, "flap_deg": 0.0}}
    assert "grip A" in H.pose_verdict(seen).say
    seen["delta"].update(twist_deg=0.0, out_m=0.02)
    assert H.pose_verdict(seen).ok == (not H.CAMERA_GATES_OUT)  # along the handle: the width gate's, not the camera's
    seen["delta"].update(out_m=0.002, tilt_deg=1.0)
    assert H.pose_verdict(seen).ok
    assert not H.pose_verdict({"delta": None}).ok
    a = {"delta": {"out_m": 0.0, "twist_deg": 0.0, "tilt_deg": 0.0, "flap_deg": 0.0}}
    b = {"delta": {**a["delta"], "tilt_deg": 4.0}}
    assert H.pose_verdict({"delta": {**a["delta"], "twist_deg": 179.0}}).ok  # symmetric blade: half a turn looks alike
    assert H.hold_verdict(a, a).ok and not H.hold_verdict(a, b).ok


def test_the_camera_tells_grip_a_and_a_cocked_paddle_from_seated(prof_cfg):
    """Rendered wrist frames (the twin's lens): seated reads within the bars; grip A, a 30 deg twist and a 25 deg tilt are flagged (the edge-on view reads tilt at about half: 15 deg reads ~7)."""
    from roplay.sim.gl import RenderUnavailable

    prof, cfg = prof_cfg
    try:
        wr = H.WristRender(prof, cfg)
    except RenderUnavailable:
        pytest.skip("no offscreen rendering here")
    ok, q, _ = H.offer_pose(wr.kin, {n: 0.0 for n in wr.kin.joints})
    est = H.PoseEstimator(wr.kin, finger_mask=wr.finger_mask(q))
    for delta, want_ok in (({}, True), ({"twist_deg": 90.0}, False), ({"tilt_deg": 2.0}, True), ({"twist_deg": 30.0}, False),
                            ({"tilt_deg": 25.0}, False)):
        wr.set_paddle(delta)
        r = est.estimate(wr.render(q))
        assert H.pose_verdict(r).ok == want_ok, (delta, r)
    wr.show_paddle(False)
    assert est.estimate(wr.render(q))["delta"] is None


class _FakeStdin:
    def __init__(self, lines):
        self.q = queue.Queue()
        for ln in lines:
            self.q.put(ln)
        self.stop_t = None
        self.rally = None


class _Rig:
    def __init__(self, gate=None):
        self._gate = gate

    def gate_state(self):
        return self._gate


@pytest.mark.parametrize("lines,want", [([""], "ok"), (["ok"], "ok"), (["maybe", "n"], "no"), (["stop"], "stop"),
                                        (["please stop"], "stop")])
def test_confirm_needs_an_explicit_yes(monkeypatch, lines, want):
    import play_rally_robot as prr

    monkeypatch.setattr(prr, "_STDIN", _FakeStdin(lines))
    assert prr.confirm("close?", False, _Rig()) == want


def test_confirm_is_a_stop_when_the_gate_closes(monkeypatch):
    import play_rally_robot as prr

    monkeypatch.setattr(prr, "_STDIN", _FakeStdin([]))
    assert prr.confirm("close?", False, _Rig(gate=("STOP", "console"))) == "stop"


def test_take_stage_on_the_twin(tmp_path, monkeypatch):
    """`take --twin`: a grip-A insert is caught by the camera, the hand opens, the corrected grip passes, the hold check
    passes, all under the 30 s robot-time budget; `take --release` opens on the confirm."""
    import play_rally_robot as prr

    monkeypatch.setattr(prr, "DATA", tmp_path)
    assert prr.main(["take", "--twin", "--twin-case", "grip_a"]) == 0
    s = json.loads((sorted(tmp_path.glob("ping_pong/*_take"))[-1] / "summary.json").read_text())
    tries = [x for x in s["log"] if x[0] == "try"]
    assert len(tries) == 2 and abs(abs(tries[0][3]["delta"]["twist_deg"]) - 90) < 5
    assert s["lines"]["robot_time_s"]["value"]["total"] <= prr.TAKE_PASS["robot_time_s"]
    assert prr.main(["take", "--twin", "--release"]) == 0
