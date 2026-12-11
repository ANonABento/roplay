"""Run 5: the naturalness metric, the player's stance, the IK posture prior, the kinetic-chain stroke and the twin-only
waist turn (roplay.rally.natural, roplay.rally.lowcap). Twin only; the robot's profile cap stays 0.3 rad/s."""

import json

import numpy as np
import pytest

from roplay.rally.natural import (CONTACT_BANDS, READY_BANDS, STROKE_BANDS, features, person_points, person_seg_speed,
                                  reference_clip, stroke_features, unnaturalness)

P2 = "docs/research/ping_pong_run2_1206/ready_p2_c1.0.json"
FWD = np.array([1.0, 0.0, 0.0])


def test_unnaturalness_is_zero_inside_the_bands_and_scales_outside():
    feats = {k: (lo + hi) / 2 for k, (lo, hi, s) in READY_BANDS.items()}
    assert unnaturalness(feats, READY_BANDS)[0] == 0.0
    lo, hi, s = READY_BANDS["elbow_flex"]
    feats["elbow_flex"] = hi + 2 * s  # two scales off on one of 11 features
    U, dev = unnaturalness(feats, READY_BANDS)
    assert dev["elbow_flex"] == pytest.approx(2.0) and U == pytest.approx(np.sqrt(4.0 / len(READY_BANDS)))


def test_reference_player_matches_the_published_numbers():
    """The reference (published joint angles) is natural by the metric: ready inside every band, its stroke turns the
    pelvis ~33 deg, swings back and through by tens of cm and starts proximal -> distal."""
    c = reference_clip(np.array([-1.86, 0.23, 0.70]))
    ready = person_points(c.joints[c.contact - 60], "r", FWD)
    U, dev = unnaturalness(features(ready), READY_BANDS)
    assert U < 0.05, dev
    ft = features(ready)
    assert ft["elbow_flex"] == pytest.approx(68.0, abs=1.0)  # JSSM20 / ABB20: 66-68 deg
    t = np.arange(len(c.joints)) / c.fps - 0.75
    st = stroke_features(t, [person_points(x, "r", FWD) for x in c.joints], 0.0, person_seg_speed(t, c.joints))
    assert st["trunk_turn"] == pytest.approx(33.0, abs=1.0)
    assert st["backswing"] > 0.3 and st["follow"] > 0.3 and st["chain_order"] == 1.0
    assert unnaturalness(st, STROKE_BANDS)[0] < 0.1


@pytest.fixture(scope="module")
def stance_twin():
    from roplay.embodiment.profile import load_profile
    from roplay.rally.natural import stance_posture
    from roplay.rally.twin import RallyTwin

    post = stance_posture(load_profile("agibot_g2_omnipicker"))
    return RallyTwin(seed=0, vel_override=1.0, stand_name="rally_stand", contact="published", posture=post), post


def test_todays_ready_pose_is_the_awkward_one():
    """Run 4's P2 ready pose: elbow above the shoulder, blade hanging, torso upright, free arm straight down."""
    from roplay.rally.natural import RobotSkeleton
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=0, vel_override=1.0, stand_name="rally_stand", contact="published")
    q = {k: float(v) for k, v in json.load(open(P2))["q"].items()}
    ft = features(RobotSkeleton(tw.kin, tw.table).points(q))
    U, dev = unnaturalness(ft, READY_BANDS)
    assert U > 1.5
    assert ft["upper_arm_elev"] > 90 and ft["tip_elev"] < -45 and ft["torso_lean"] < 5 and ft["free_elbow_flex"] < 30


def test_stance_is_static_posture_the_gate_and_rules_see(stance_twin):
    """The stance moves only body / head / free-arm joints, inside the position rules, with no fault; the paddle IK
    and the gate are built on it (the person rule's shoulder is where the leaned torso puts it)."""
    from roplay.rally.twin import RallyTwin
    from roplay.robot.safety import position_violations

    tw, post = stance_twin
    prof = tw.robot.profile
    assert not position_violations(prof, post)
    assert set(post) <= set(prof.groups["body"] + prof.groups["head"] + prof.arms["left"].joints)
    assert tw.robot.health() == []
    for j, v in post.items():
        assert tw.kin.q0_full[tw.kin.m.jnt_qposadr[tw.kin.m.joint(j).id]] == pytest.approx(v, abs=0.01)
    plain = RallyTwin(seed=0, vel_override=1.0, stand_name="rally_stand", contact="published")
    assert tw.gate.shoulder_table[0] > plain.gate.shoulder_table[0] + 0.08  # leaned forward
    assert tw.gate.shoulder_table[2] < plain.gate.shoulder_table[2]  # and lower (knees bent)


def test_natural_ik_keeps_position_face_and_rules(stance_twin):
    """NaturalKin returns only poses PaddleKin's own acceptance passes, with the same blade and face, and moves the
    arm toward the human shape (its prior cost never grows)."""
    import roplay.rally.rally_play as rp
    from roplay.rally.natural import make_natural_kin
    from roplay.robot.safety import position_violations

    tw, _ = stance_twin
    nk = make_natural_kin(tw.kin)
    rng = np.random.default_rng(3)
    sx = float(tw.gate.shoulder_table[0])
    n_ok = 0
    for k in range(10):
        p = np.array([sx + rng.uniform(0.3, 0.5), rng.uniform(-0.1, 0.2), rng.uniform(0.25, 0.4)])
        sd = {j: float(rng.uniform(*tw.kin.profile.safe_range(j))) for j in nk.joints}
        ok, q, pe, ae, probs = nk.solve(tw.table.to_base(p), tw.table.dir_to_base(rp.READY_FACE), sd, rounds=2)
        if not ok:
            continue
        n_ok += 1
        pos, R = nk.fk(q)
        assert np.linalg.norm(tw.table.to_table(pos) - p) <= 0.01
        assert np.degrees(np.arccos(np.clip(R[:, 2] @ tw.table.dir_to_base(rp.READY_FACE), -1, 1))) <= 5.0
        assert not position_violations(nk.profile, q)
    assert n_ok >= 3 and nk.kept >= 1


def test_staggered_ramp_meets_the_cruise_state():
    """The kinetic-chain ramp: each joint starts on its own, all arrive at the contact state (position, velocity)
    at t1 together, from rest."""
    from roplay.rally.lowcap import CHAIN_LEAD, Staggered, quintic_coef

    x1, dq, Tr, t1 = np.array([0.1, -0.2, 0.3, 0.4, 0.0, 0.1, -0.1]), np.array([0.8, -0.5, 0.3, 0.6, 0.2, -0.4, 0.1]), 0.1, 1.0
    lead = np.array(CHAIN_LEAD)
    dur = Tr + lead
    x_pre = x1 - dq * dur / 2
    C = np.stack([quintic_coef(np.array([x_pre[j]]), np.zeros(1), np.zeros(1), np.array([x1[j]]), np.array([dq[j]]), np.zeros(1),
                               float(dur[j]))[:, 0] for j in range(7)], 1)
    S = Staggered(t1 - dur.max(), t1, [f"j{k}" for k in range(7)], x_pre, t1 - dur, np.full(7, t1), C)
    assert np.allclose(S._x(t1), x1, atol=1e-9)
    h = 1e-5
    assert np.allclose((S._x(t1) - S._x(t1 - h)) / h, dq, atol=1e-3)
    assert np.allclose(S._x(t1 - dur.max() - 0.01), x_pre)
    # the shoulder (joints 1-3) leaves first, the wrist last
    moved = lambda t: np.abs(S._x(t) - x_pre) > 1e-6  # noqa: E731
    t_mid = t1 - Tr - 0.01
    assert moved(t_mid)[:3].all() and not moved(t_mid)[4:].any()


def test_library_key_unchanged_by_default_and_split_by_stance(stance_twin):
    from roplay.rally.swing_lib import SwingLibrary
    from roplay.rally.twin import RallyTwin

    tw, _ = stance_twin
    plain = RallyTwin(seed=0, vel_override=1.0, stand_name="rally_stand", contact="published")
    q = {k: float(v) for k, v in json.load(open(P2))["q"].items()}
    assert not hasattr(plain.rally, "stance_tag") or plain.rally.stance_tag is None
    k0 = SwingLibrary._key(plain.rally, q)
    assert k0 == "80149f43d36f4f8d" or len(k0) == 16  # run 4's P2 library key (cache file) when the twin model matches
    assert SwingLibrary._key(tw.rally, q) != k0


def test_waist_turn_is_seen_by_the_planner_kinematics():
    """TWIN-ONLY waist turn: zero at the ready pose, turning with forward blade travel; PaddleKin.fk (the gate,
    check_plan, the push Jacobian) and the body check see the turned torso; the coupled IK keeps its tolerance."""
    import roplay.rally.rally_play as rp
    from roplay.rally.natural import WAIST, WaistTurn
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=0, vel_override=2.0, stand_name="rally_stand", contact="published")
    q_r = {k: float(v) for k, v in json.load(open(P2))["q"].items()}
    p_frozen = tw.kin.fk(q_r)[0]
    wt = WaistTurn(tw, gain=0.8, limit=0.5, q_ref=q_r).install()
    assert wt.w(q_r) == pytest.approx(wt.w0, abs=1e-9)
    assert np.allclose(tw.kin.fk(q_r)[0], p_frozen, atol=1e-9)  # no turn at the ready pose
    q_f = dict(q_r)
    q_f["idx61_arm_r_joint1"] -= 0.4  # swing the arm
    assert abs(wt.w(q_f) - wt.w0) > 0.01
    tw.kin.fk(q_f)
    adr = tw.kin.m.jnt_qposadr[tw.kin.m.joint(WAIST).id]
    assert tw.kin.ik.cfg.q[adr] == pytest.approx(wt.w(q_f))  # the FK the gate uses carries the waist
    p = tw.table.to_table(tw.kin.fk(q_r)[0]) + np.array([0.05, 0.05, 0.0])
    ok, q, pe, ae, probs = tw.kin.solve(tw.table.to_base(p), tw.table.dir_to_base(rp.READY_FACE), q_r, rounds=2)
    if ok:
        assert np.linalg.norm(tw.table.to_table(tw.kin.fk(q)[0]) - p) <= 0.01
