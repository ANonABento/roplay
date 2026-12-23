"""12-17 (pp9) morning rehearsal on the twin: the stages after `setup` are placed where the setup's twin was wheeled
(--twin-standoff / --twin-y / --twin-yaw-deg) and read its session as the robot does; no stage fits the table in the
stance (its head can't see the near edge: the fit takes the view's cut for the end line)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import play_rally_robot as P  # noqa: E402


def test_every_stage_after_setup_takes_the_rehearsal_placement():
    for argv in (["stance", "--twin"], ["shadow", "--twin"], ["returns", "--twin"], ["rally", "--twin"], ["take", "--twin"]):
        ap_args = None

        def grab(a, argv=argv):
            nonlocal ap_args
            ap_args = a
            return 0

        cmds = {"stance": "cmd_stance", "shadow": "cmd_play", "returns": "cmd_play", "rally": "cmd_play", "take": "cmd_take"}
        orig = getattr(P, cmds[argv[0]])
        setattr(P, cmds[argv[0]], grab)
        try:
            P.main(argv + ["--twin-standoff", "0.793", "--twin-y", "0.30", "--twin-yaw-deg", "0", "--twin-body", "real"])
        finally:
            setattr(P, cmds[argv[0]], orig)
        assert P.twin_place(ap_args) == pytest.approx((0.793, 0.30, 0.0)), argv
        assert P.twin_rehearsal(ap_args) and P.twin_body(ap_args) == P.REAL_BODY_1217
    plain = SimpleNamespace(twin=True, twin_standoff=None, twin_y=0.3, twin_yaw_deg=0.0)
    assert P.twin_place(plain) is None and not P.twin_rehearsal(plain)  # as before: each stage's venue stand


def test_the_twin_rig_stands_where_it_was_placed():
    rig = P.Rig(True, arm=False, twin_place=(0.793, 0.30, np.radians(2.0)))
    pose = rig.tw.table.to_table(np.zeros(3))
    assert pose[0] == pytest.approx(-1.37 - 0.793, abs=1e-6) and pose[1] == pytest.approx(0.30, abs=1e-6)


def _session(tmp_path, table, posture):
    from roplay.rally.table_setup import SESSION_VERSION

    f = tmp_path / "session_cal.json"
    f.write_text(json.dumps({"version": SESSION_VERSION, "table": {"R": table.R.tolist(), "t": table.t.tolist()},
                             "posture": posture}))
    return f


def test_no_table_fit_in_the_stance(tmp_path, monkeypatch):
    """The twin in the stance at the 12-17 spot: a head depth fit there put the near end line 24 cm into the table
    (both sides 'seen'). Without --session the stage refuses before anything moves; with it, the session's table is
    used as is (glide / zone / take, as the play stages)."""
    from roplay.embodiment.profile import load_profile

    monkeypatch.setattr(P, "DATA", tmp_path)
    stance = P.stance_target(load_profile("agibot_g2_omnipicker"), None)
    a = SimpleNamespace(twin=True, session=None, twin_standoff=0.793, twin_y=0.30, twin_yaw_deg=0.0, twin_body="twin")
    d, rig, rally, ws, src, lines, clear = P.build_motion_rig(a, "take", with_ball=False, twin_posture=stance)
    assert P.in_stance(rig.sensors.joints())
    assert rally is None and not lines["table_found"]["ok"], lines
    true = rig.tw.table
    sess = _session(tmp_path, true, {k: v for k, v in stance.items() if "_body_" in k})
    a.session = str(sess)
    d, rig, rally, ws, src, lines, clear = P.build_motion_rig(a, "take", with_ball=False, twin_posture=stance)
    try:
        assert rally is not None and "table" in lines and "session_held" not in lines, lines
        assert np.allclose(rally.table.t, true.t) and np.allclose(rally.table.R, true.R)
    finally:
        ws[1].stop()


def test_out_of_the_stance_the_stages_fit_as_before():
    from roplay.embodiment.profile import load_profile

    prof = load_profile("agibot_g2_omnipicker")
    stance = P.stance_target(prof, None)
    assert not P.in_stance({"idx01_body_joint1": -0.035, "idx02_body_joint2": 0.055, "idx03_body_joint3": 0.0})
    assert not P.in_stance(P.REAL_BODY_1217)  # the real robot before `stance`
    assert P.in_stance({n: v for n, v in stance.items()})


def test_the_stop_word_line_needs_the_arm_moving_at_the_word(tmp_path):
    """12-17: twin shadow at cap 1.0 -- the last feed wasn't swung at, the word came with the arm still, and the line
    passed on settle 0.0 s. The arm's speed at the word is now part of the line."""
    t = np.arange(0.0, 2.0, 0.01)
    still = np.zeros((len(t), 7))
    moving = np.zeros((len(t), 7))
    moving[:, 1] = np.where(t < 1.0, 1.2 * t, 1.2)  # 1.2 rad/s until the word at 1.0 s, then holding
    for name, m in (("still", still), ("moving", moving)):
        np.savez(tmp_path / f"{name}.npz", t=t, meas=m, cmd=m)
    assert P._speed_at(tmp_path / "still.npz", 1.0) == 0.0
    assert P._speed_at(tmp_path / "moving.npz", 1.0) > P.STOP_MOVING_RAD_S
    assert P._settle_time(tmp_path / "moving.npz", 1.0) <= 0.02


def test_the_stance_takes_the_head_the_setup_picked_for_it(tmp_path):
    """12-17: after `stance` the head sat at the stance's own pitch (-0.36), not the setup's pick for the stance body
    (twin, the 12-17 spot: -0.11): the contact window was out of both images. A head picked for another body (the
    measured one) is not applied."""
    from roplay.embodiment.profile import load_profile
    from roplay.rally.table_setup import SESSION_VERSION

    prof = load_profile("agibot_g2_omnipicker")
    head = {"idx11_head_joint1": -0.312, "idx13_head_joint3": -0.111}
    for body, applied in (("stance", True), ("measured", False)):
        f = tmp_path / f"{body}.json"
        f.write_text(json.dumps({"version": SESSION_VERSION, "table": {"R": np.eye(3).tolist(), "t": [0, 0, 0]},
                                 "posture": {"idx13_head_joint3": -0.36}, "head": head, "view_body": body}))
        q = P.stance_target(prof, f)
        assert (q["idx13_head_joint3"] == pytest.approx(-0.111)) is applied
        assert (q.get("idx11_head_joint1") == pytest.approx(-0.312)) is applied


def test_shadow_feeds_aim_at_the_ready_blade_where_the_robot_stands():
    """12-17: the shadow's software feeds crossed the table's centre line wherever the robot stood (the 12-17 spot is
    0.30 m left of it); --shadow-aim ready (default) aims them around the ready blade."""
    from roplay.rally import ball_physics as bp
    from roplay.rally.point_log import VirtualBall

    vb = VirtualBall(np.random.default_rng(0), spread=0.10, aim_xy=(-1.59, 0.09), aim_dx=(0.0, 0.10), aim_z=0.25,
                     speeds=(5.0, 6.5))
    for _ in range(5):
        vb.arm(0.0)
        tgt = np.array(vb.truth[-1]["target"])
        assert -1.59 <= tgt[0] <= -1.49 and abs(tgt[1] - 0.09) <= 0.10 and tgt[2] == pytest.approx(0.25)
        ts, ps, *_ = bp.fly(np.array(vb.truth[-1]["start"]), np.array(vb.truth[-1]["vel"]), np.zeros(3), 2.5, vb.prm)
        k = int(np.argmin(np.abs(ps[:, 0] - tgt[0])))  # the path passes the target's x near its y / height
        assert np.linalg.norm(ps[k, 1:] - tgt[1:]) < 0.1, (ps[k], tgt)
    old = VirtualBall(np.random.default_rng(0))  # the 12-14 feeds, unchanged
    old.arm(0.0)
    assert abs(old.truth[-1]["target"][1]) <= 0.15


def test_the_stop_point_counts_only_a_word_on_a_moving_arm():
    assert not P.stop_ok(None)
    assert not P.stop_ok({"abort": "voice_stop_word", "arm_rad_s_at_word": 0.0})
    assert not P.stop_ok({"abort": "none", "arm_rad_s_at_word": 1.0})
    assert P.stop_ok({"abort": "voice_stop_word", "arm_rad_s_at_word": 0.6})
    assert P.STOP_SAY_RAD_S > P.STOP_MOVING_RAD_S  # the twin's word comes when the line will count it


def test_the_twin_feeder_feeds_by_hand_at_the_forehand_window():
    """12-17: the twin's returns feeder aimed across the table's centre line (16 % returned at the 12-17 spot); --twin-feed
    hand (default) aims gentle feeds from behind the far end line around the ready blade (twin: ~40 %)."""
    from roplay.rally.geometry import TableFrame
    from roplay.rally.sim_launcher import SimHuman

    rng = np.random.default_rng(0)
    human = SimHuman(rng)
    tw = SimpleNamespace(rng=rng, human=human)
    table = TableFrame.behind_end(standoff=0.79, y=0.30)
    blade_base = table.to_base(np.array([-1.59, 0.09, 0.14]))
    rally = SimpleNamespace(kin=SimpleNamespace(fk=lambda q: (blade_base, np.eye(3))), table=table, _q_rally_ready={})
    a = SimpleNamespace(twin_feed_speeds=P.TWIN_FEED_SPEEDS, shadow_dx=P.SHADOW_DX, shadow_spread=P.SHADOW_SPREAD,
                        shadow_z=None)
    info = P.twin_hand_feeds(a, tw, rally)
    assert info["aim_xy"] == pytest.approx([-1.59, 0.09], abs=1e-3)
    for _ in range(5):
        t = tw._rally_target()
        assert abs(t[0] + 1.59) <= 0.05 + 1e-9 and abs(t[1] - 0.09) <= P.SHADOW_SPREAD + 1e-9
        s = tw.human.shot_at(t)
        assert s.start[0] > 1.37 and np.linalg.norm(s.vel) <= 6.5  # from behind the far end line, gently


def test_the_swing_library_key_follows_the_body():
    """12-17: play_rally_robot's rally (robot_rig.build_rally) left the body out of the swing library's cache key: a
    library built in another torso posture was loaded whenever the table and the ready pose matched."""
    from roplay.rally.robot_rig import build_rally
    from roplay.rally.swing_lib import SwingLibrary
    from roplay.rally.twin import RallyTwin

    keys = []
    for posture in (None, dict(P.REAL_BODY_1217)):
        tw = RallyTwin(seed=2, posture=posture)
        r = build_rally(tw.robot, tw.table, SimpleNamespace(poll=lambda now: []), None)
        keys.append(SwingLibrary._key(r, {"idx21_arm_l_joint1": 0.0}))
    assert keys[0] != keys[1]
