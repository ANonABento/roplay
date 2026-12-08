"""Payload weighing from the arm's joint torques (roplay/motion/payload.py): the model's per-kg torques against a
real added mass, the estimate from synthetic and twin windows (accuracy, uncertainty, an offset cancelled by the
reference window), the robot-day calibration fit and pose plan, the width check."""

import math

import numpy as np
import pytest


@pytest.fixture(scope="module")
def model():
    from roplay.motion.payload import robot_model

    return robot_model()


ARM = [f"idx6{i}_arm_r_joint{i}" for i in range(1, 8)]
Q = [0.3, -1.0, -0.4, 1.4, 0.2, 0.3, 0.1]  # a reach-forward pose


def _with_point_mass(mass: float, offset=(0.0, 0.0, 0.0)):
    """The robot model with `mass` kg fixed at the right TCP (+ offset in its frame), not gravity-compensated."""
    from roplay.sim.g2_model import load_model

    spec = load_model()
    site = next(s for s in spec.sites if s.name == "right_tool_tcp")
    parent = site.parent
    b = parent.add_body()
    b.name = "payload_test"
    b.pos = np.asarray(site.pos, float) + np.asarray(offset, float)
    b.quat = site.quat
    b.mass = mass
    b.ipos = [0.0, 0.0, 0.0]
    b.inertia = [1e-6, 1e-6, 1e-6]
    b.gravcomp = 0.0
    return spec.compile()


def _gravity(m, q):
    import mujoco

    d = mujoco.MjData(m)
    for n, x in zip(ARM, q, strict=True):
        d.qpos[m.jnt_qposadr[m.joint(n).id]] = x
    mujoco.mj_forward(m, d)
    out = np.zeros(m.nv)
    mujoco.mj_rne(m, d, 0, out)
    return np.array([out[m.jnt_dofadr[m.joint(n).id]] for n in ARM])


def test_per_kg_is_the_torque_of_a_real_added_mass(model):
    from roplay.motion.payload import ArmGravity

    g = ArmGravity(model, ARM, "right_tool_tcp")
    assert np.allclose(g.tau(Q), _gravity(model, Q), atol=1e-9)  # the empty arm: MuJoCo's own gravity torque
    for mass, off in ((0.25, (0, 0, 0)), (0.4, (0.0, 0.0, 0.06))):
        loaded = _with_point_mass(mass, off)
        want = _gravity(loaded, Q) - _gravity(model, Q)
        got = mass * g.per_kg(Q, off)
        assert np.allclose(got, want, atol=1e-6), (got, want)
    # a vertical offset below the grasp point changes nothing when the TCP's z is vertical; a horizontal one does
    a0 = g.per_kg(Q)
    assert np.linalg.norm(g.per_kg(Q, (0.03, 0.0, 0.0)) - a0) > 1e-3


def _win(q, tau, std=0.02, n=6):
    from roplay.motion.payload import Window

    return Window(q=list(q), tau=list(tau), tau_std=[std] * len(tau), n=n, dur_s=0.25, q_span=0.0)


@pytest.mark.parametrize("mass", [0.05, 0.2, 0.5])
def test_estimate_recovers_a_mass_and_cancels_an_offset(model, mass):
    from roplay.motion.payload import ArmGravity, estimate

    g = ArmGravity(model, ARM, "right_tool_tcp")
    qR = np.array(Q)
    qL = qR + np.array([0.0, -0.02, 0.0, -0.01, 0, 0, 0])  # 1-2 cm up
    offset = np.array([0.4, -0.3, 0.2, 0.5, 0, 0, 0])  # what the model gets wrong: smooth in the pose, cancels
    ref = _win(qR, g.tau(qR) + offset)
    loaded = _win(qL, g.tau(qL) + offset + mass * g.per_kg(qL))
    zero = [0.0] * 7
    e = estimate(g, loaded, ref, friction=zero)
    assert e.ok and e.how == "ref" and abs(e.mass_kg - mass) < 0.002, e
    assert e.std_kg >= 0.010  # never surer than the floor
    raw = estimate(g, loaded, None, friction=zero)  # the raw model: the offset goes straight into the mass
    assert raw.how == "model" and abs(raw.mass_kg - mass) > 0.03


def test_friction_side_correction_and_band(model):
    """A joint that came to rest moving up holds ~alpha f more; the correction takes it out, an unknown side
    widens the band instead."""
    from roplay.motion.payload import FRICTION_ALPHA, ArmGravity, estimate

    g = ArmGravity(model, ARM, "right_tool_tcp")
    fr = g.fric
    qR = np.array(Q)
    qL = qR + np.array([0.01, -0.02, 0.005, -0.01, 0, 0, 0])
    sL = np.sign(qL - qR)
    sR = -sL
    mass = 0.15
    ref = _win(qR, g.tau(qR) + FRICTION_ALPHA * fr * sR)
    loaded = _win(qL, g.tau(qL) + mass * g.per_kg(qL) + FRICTION_ALPHA * fr * sL)
    good = estimate(g, loaded, ref, s_loaded=sL, s_ref=sR)
    blind = estimate(g, loaded, ref)
    assert abs(good.mass_kg - mass) < 0.005, good
    assert abs(blind.mass_kg - mass) > abs(good.mass_kg - mass) and blind.std_kg > good.std_kg


def test_not_still_is_not_ok(model):
    from roplay.motion.payload import ArmGravity, Window, estimate

    g = ArmGravity(model, ARM, "right_tool_tcp")
    w = Window(q=Q, tau=list(g.tau(Q)), tau_std=[0.02] * 7, n=5, dur_s=0.2, q_span=0.02)
    assert not estimate(g, w, _win(Q, g.tau(Q))).ok


def test_window_of_skips_the_settle():
    from roplay.motion.payload import window_of

    s = [(0.05 * k, [0.0, 0.1 * (k == 0)], [5.0 if k < 2 else 1.0, 2.0]) for k in range(8)]
    w = window_of(s, skip_s=0.1)
    assert w.n == 6 and w.tau[0] == pytest.approx(1.0) and w.q_span == 0.0


def test_fit_bias_recovers_offsets_scale_and_friction(model):
    from roplay.motion.payload import ArmGravity, fit_bias
    from roplay.runtime.g2.payload_calib import plan_poses

    g = ArmGravity(model, ARM, "right_tool_tcp")
    k = np.array([1.05, 0.97, 1.0, 1.02, 1, 1, 1])
    b = np.array([0.3, -0.2, 0.1, 0.0, 0.05, 0, 0])
    f = np.array([0.4, 0.6, 0.3, 0.5, 0.2, 0.3, 0.1])
    rng = np.random.default_rng(0)
    rows = []
    for q in plan_poses(Q, 0.15):
        for d in (+1, -1):
            tau = k * g.tau(q) + b + d * f + rng.normal(0, 0.01, 7)
            rows.append({"q": q, "tau": tau.tolist(), "dir": d})
    bm = fit_bias(rows, g)
    for i in range(4):
        assert abs(bm.b[i] - b[i]) < 0.05 and abs(bm.friction[i] - f[i]) < 0.02, (i, bm)
        if abs(g.tau(Q)[i]) > 1.0:  # the scale only shows on a joint that carries some gravity
            assert abs(bm.k[i] - k[i]) < 0.03, (i, bm.k[i])
    assert max(bm.resid_std[:4]) < 0.05


def test_calibration_poses_stay_close_and_leave_the_wrist():
    from roplay.runtime.g2.payload_calib import AMP_MAX, check_poses, plan_poses

    lim = [(-3.0, 3.0)] * 7
    poses = plan_poses(Q, 0.15)
    check_poses(Q, poses, lim)
    assert len(poses) == 13
    assert all(abs(p[i] - Q[i]) <= 0.15 + 1e-9 for p in poses for i in range(7))
    assert all(p[4:] == Q[4:] for p in poses)
    with pytest.raises(AssertionError):
        plan_poses(Q, AMP_MAX + 0.01)
    with pytest.raises(AssertionError):
        check_poses(Q, [Q[:4] + [Q[4] + 0.1] + Q[5:]], lim)  # a wrist joint
    with pytest.raises(AssertionError):
        check_poses(Q, [[Q[0] + 0.3] + Q[1:]], lim)  # too far
    with pytest.raises(AssertionError):
        check_poses(Q, poses, [(Q[0] - 0.16, 3.0)] + [(-3.0, 3.0)] * 6)  # past a limit with the approach margin


def test_width_check():
    from roplay.motion.payload import width_check

    w = width_check(0.072, 0.070, 0.068, 0.001)  # read 3 mm wider than the finger model says: 3 mm wider item
    assert w["width_m"] == pytest.approx(0.073) and w["off_m"] == pytest.approx(0.003)
    assert width_check(0.05, 0.05, None)["width_m"] == pytest.approx(0.05)


def test_weighing_switches(monkeypatch):
    import types

    from roplay.motion.payload import weigh_hold_s, weigh_on

    monkeypatch.delenv("ROPLAY_WEIGH", raising=False)
    monkeypatch.delenv("ROPLAY_WEIGH_HOLD_S", raising=False)
    real, twin = types.SimpleNamespace(sees_truth=False), types.SimpleNamespace(sees_truth=True)
    assert weigh_on(real) and not weigh_on(twin) and weigh_hold_s() == 0.0  # the robot only, no hold of its own
    monkeypatch.setenv("ROPLAY_WEIGH", "twin")
    assert weigh_on(real) and weigh_on(twin)
    monkeypatch.setenv("ROPLAY_WEIGH", "off")
    monkeypatch.setenv("ROPLAY_WEIGH_HOLD_S", "0.3")
    assert not weigh_on(real) and weigh_hold_s() == 0.3


@pytest.mark.slow
@pytest.mark.parametrize("look,mass,hold_s", [("cube_1205", 0.1, 0.0), ("can_live16", 0.35, 0.0), ("can_live16", 0.2, 0.3)])
def test_twin_weighs_a_held_item(look, mass, hold_s):
    """A full twin rehearsal with the lift probe: the close hold is the reference, the probe's hold the loaded
    window (or, probe off, the weighing's own hold at the top of the lift); the twin's joints have the fitted
    real-arm friction. Within 40 g and its own 3 std."""
    from roplay.sim.payload_bench import run_case

    row = run_case(look, mass, hold_s=hold_s)["row"]
    assert row["pick_ok"] and row["est_kg"] is not None, row
    assert abs(row["err_kg"]) < 0.04 and abs(row["z"]) <= 3.0, row
    assert row["how"] == "ref" and 0.01 <= row["std_kg"] < 0.1, row
    assert row["width_check"] and abs(row["width_check"]["off_m"]) < 0.01, row


@pytest.mark.slow
def test_twin_weighs_at_rest_before_the_drop(monkeypatch):
    """Lift probe off, no weigh hold (the robot's defaults today): the pick leaves its weighing pending, and the
    next still moment with the item in the hand (RehearsedSkills.discard's start) takes a few quick readings as the
    loaded window. No hold, no motion added to the pick."""
    from roplay.motion.grab import weigh_at_rest
    from roplay.sim.payload_bench import A1, LOOKS, _joints
    from roplay.sim.rehearse import run_pick_place
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import load, to_scene

    monkeypatch.setenv("ROPLAY_WEIGH", "twin")
    monkeypatch.setenv("ROPLAY_LIFT_PROBE", "off")
    monkeypatch.setenv("ROPLAY_WEIGH_HOLD_S", "0")
    sf, item, js = LOOKS["can_live16"]
    meas = load(A1 / sf)
    it = next(i for i in meas.items if i.name == item)
    it.mass, it.mass_std, it.friction, it.friction_std = 0.25, None, 1.0, None
    r = SimRobot(scene=to_scene(meas), start_joints=_joints(js, meas), sensor_noise=False)
    sk = SimSkills(r, stationary=True, allow_torso=False, arms=["right"])
    names = [j for a in r.profile.arms.values() for j in a.joints]
    home = dict(zip(names, r.joint_positions(names), strict=True))
    got = {}
    real_discard = sk.discard

    def discard(obj):
        assert getattr(r, "_weigh_pending", None) is not None and not r.entries("payload")  # nothing weighed yet
        r.advance(0.5)  # (the brain's turn between the two tools)
        got["rec"] = weigh_at_rest(r, obj.object_id)
        return real_discard(obj)

    monkeypatch.setattr(sk, "discard", discard)
    out = run_pick_place(r, sk, item, home, merge_lift=False)
    assert out["ok"], out.get("why")
    rec = got["rec"]
    assert rec and rec["ok"] and rec["at"] == "rest" and abs(rec["mass_kg"] - 0.25) < 0.04, rec
    assert r._weigh_pending is None and weigh_at_rest(r, item) is None  # once


def test_weigher_never_breaks_a_pick():
    """A robot whose effort read fails: no sample, no estimate, no exception."""
    import types

    from roplay.motion.payload import Weigher

    class R:
        m = None

        def now(self):
            return 0.0

        def joint_positions(self, names):
            return [0.0] * len(names)

        def joint_efforts(self, names):
            raise RuntimeError("no effort")

        def advance(self, dt):
            pass

    w = Weigher(R(), ARM, "right_tool_tcp")
    w.hold("ref", 0.2)
    w.sample("loaded")
    assert w.samples == {"ref": [], "loaded": []} and w.errors >= 1 and w.estimate() is None
    assert not Weigher.able(types.SimpleNamespace(joint_efforts=lambda n: n, m=None))
