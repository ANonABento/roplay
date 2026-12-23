"""Run 3 (sim v2): human-shaped strokes keep the screened contact state and the limits and go through check_plan;
the swing-read early plan runs in the twin without faults; an animated capsule person reaching over the table
stops the arm (the person watch as it is), the hitter at their end doesn't."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _lowcap_args(extra):
    sys.path.insert(0, str(ROOT / "scripts"))
    import rally_eval

    argv = sys.argv
    sys.argv = ["rally_eval", "--mode", "lowcap", "--spread", "0.15", "--contact", "published", "--predictor", "spin",
                "--spin-prior", "dm", "--ready", str(ROOT / "docs/research/ping_pong_run2_1206/ready_p2_c1.0.json"),
                "--dm", str(ROOT / "data/pingpong/rallies.json"), "--cap", "1.0", "--shots", "gentle", "--seeds", "2",
                "--out", "/tmp/_simv2_test.json"] + extra
    cap = {}
    orig = rally_eval.main_lowcap
    rally_eval.main_lowcap = lambda a: cap.update(a=a)
    try:
        rally_eval.main()
    finally:
        rally_eval.main_lowcap = orig
        sys.argv = argv
    return rally_eval, cap["a"]


def test_shaped_strokes_keep_contact_and_limits():
    import roplay.rally.lowcap as L
    from roplay.rally.swing import check_plan

    rally_eval, a = _lowcap_args(["--balls", "4", "--shape", "human"])
    seen = []
    orig = L.LowCapStroke._build

    def build(self, ch, t_go, state, lim, pre=None, shaped=False):
        plan, why = orig(self, ch, t_go, state, lim, pre, shaped)
        if shaped and plan is not None and len(seen) < 6 and check_plan(plan, self.rally, lim).ok:  # one _plan keeps
            straight, _ = orig(self, ch, t_go, state, lim, pre, False)
            seen.append((self, plan, straight, ch, lim))
        return plan, why

    L.LowCapStroke._build = build
    try:
        res = rally_eval.one_seed_lowcap((2, a))
    finally:
        L.LowCapStroke._build = orig
    assert not res["faults"]
    assert seen, "no shaped stroke passed check_plan"
    for lc, plan, straight, ch, lim in seen:
        names = lc.rally.names
        tc = plan.t_contact
        q = np.array([plan.at(tc, names)[j] for j in names])
        v = (np.array([plan.at(tc + 1e-3, names)[j] for j in names]) - np.array([plan.at(tc - 1e-3, names)[j] for j in names])) / 2e-3
        assert np.allclose(q, [ch.q_hit[j] for j in names], atol=1e-6)  # the screened contact pose
        assert np.allclose(v, ch.dq, atol=1e-3)  # and push
        ts = np.arange(plan.t_start, plan.t_end, 0.002)
        X = np.array([[plan.at(t, names)[j] for j in names] for t in ts])
        assert np.abs(np.diff(X, axis=0) / 0.002).max() <= lim.vel * 1.01
        if straight is not None:  # the shape changes the backswing (else it isn't doing anything)
            t0 = tc - 0.12
            assert np.abs(np.array([plan.at(t0, names)[j] - straight.at(t0, names)[j] for j in names])).max() > 1e-3


def test_swing_read_oracle_early_plans_without_faults():
    rally_eval, a = _lowcap_args(["--balls", "4", "--swing-read", "oracle"])
    res = rally_eval.one_seed_lowcap((2, a))
    assert not res["faults"]
    assert res["read_stats"].get("early plan", 0) >= 1, res["read_stats"]


@pytest.fixture(scope="module")
def rig():
    import roplay.rally.rally_play as rp
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=2, vel_override=1.0, stand_name="rally_stand")
    names = list(tw.robot.profile.joints)
    joints = dict(zip(names, tw.robot.joint_positions(names)))
    joints.update(rp.ready_pose(tw.rally))
    p, R = tw.kin.fk(rp.ready_pose(tw.rally))
    return tw, joints, tw.table.to_table(p), tw.table.rot_to_table(R)


def test_an_animated_person_reaching_over_stops_the_arm_the_hitter_does_not(rig):
    from roplay.rally import ball_physics as bp
    from roplay.rally.head_depth import PersonWatch
    from roplay.rally.human import J, HumanMocap, Style, synth_stroke
    from roplay.rally.stereo_sim import HeadDepthRenderer
    from roplay.rally.swing_read import synth_shots

    tw, joints, blade, bR = rig
    rng = np.random.default_rng(1)
    s, v, w, _ = synth_shots(1, rng, bp.BallParams())[0]
    clip = synth_stroke(np.array([1.6, 0.0, 0.25]), v, w, Style(), rng)
    hm = HumanMocap(clip)
    try:
        ren = HeadDepthRenderer(tw.table, joints, extra_xml=hm.xml())
    except Exception as e:  # no offscreen GL here
        pytest.skip(f"no renderer: {e}")
    watch = PersonWatch(tw.gate.shoulder_table, tw.table, robot_mask=False)
    for t in (-0.3, 0.0, 0.2):  # the hitter at their end, mid-stroke: no stop
        hm.set(ren.m, ren.d, clip.at(t))
        assert tw.gate.person(watch.find(ren.render(None, paddle=blade, paddle_R=bR), joints, blade, blade_R=bR)).ok
    # the same person beside the robot's half, the right hand over the table near the paddle
    X = clip.at(-0.8).copy()
    hip = (X[J["l_hip"]] + X[J["r_hip"]]) / 2
    X += np.array([-0.9, -1.15, 0.0]) - [hip[0], hip[1], 0.0]
    d = np.array([blade[0] + 0.25, blade[1] - 0.1, 0.15]) - X[J["r_wri"]]
    X[J["r_elb"]] += d / 2
    for jn in ("r_wri", "r_index", "r_middle", "r_pinky"):
        X[J[jn]] += d
    hm.set(ren.m, ren.d, X)
    pts = watch.find(ren.render(None, paddle=blade, paddle_R=bR), joints, blade, blade_R=bR)
    assert not tw.gate.person(pts).ok
