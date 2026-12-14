"""Spin-aware ball physics (published parameters), the published-contact scene, the spin-aware
predictor, the calibration hook, the speed-cap analysis and per-ball metrics."""

import math

import numpy as np
import pytest

from roplay.rally import ball_physics as bp

PRM = bp.BallParams()
FLY_MINUS_X_TOP = np.array([0.0, -1.0, 0.0])  # topspin axis for a ball flying -x (z x -x = -y)


def test_ittf_drop_bounces_23_to_27_cm():
    ts, ps, vs, ws, b = bp.fly([0.3, 0, 0.305 + PRM.radius], [0, 0, 0], None, 1.2, PRM, max_bounces=2)
    rebound = ps[b[0]:b[1], 2].max() - PRM.radius
    assert 0.23 <= rebound <= 0.27


def test_table_bounce_spin_kick_and_rolling():
    v = np.array([4.0, 0.0, -2.5])
    v0, w0 = bp.table_bounce(v, np.zeros(3), PRM)
    vt, _ = bp.table_bounce(v, np.array([0.0, 150.0, 0.0]), PRM)  # flying +x: topspin is +y
    vb, _ = bp.table_bounce(v, np.array([0.0, -150.0, 0.0]), PRM)
    assert vt[0] > v0[0] >= vb[0]  # topspin kicks on, backspin checks
    assert v0[0] < 3.6 and w0[1] > 30  # a flat ball slides: loses speed, picks up topspin
    assert v0[2] == pytest.approx(2.5 * (PRM.table_e0 - PRM.table_e_slope * 2.5), rel=1e-6)
    # lots of grip: the contact point ends rolling (no slip)
    v2, w2 = bp.table_bounce(v, np.zeros(3), PRM.replace(table_mu=5.0))
    slip = v2 + np.cross(w2, [0, 0, -PRM.radius])
    assert abs(slip[0]) < 1e-9


def test_magnus_topspin_dips_backspin_floats():
    land = {}
    for name, w in (("top", 150.0), ("none", 0.0), ("back", -150.0)):
        ts, ps, *_ = bp.fly([-1.2, 0, 0.3], [5.0, 0, 1.5], [0, w, 0], 1.0, PRM, max_bounces=1)
        land[name] = ps[-1][0]
    assert land["top"] < land["none"] < land["back"]


def test_paddle_restitution_and_spin_response():
    n = np.array([1.0, 0.0, 0.0])  # a vertical face toward +x; the ball comes flying -x
    v = np.array([-5.0, 0.0, 0.0])
    v0, _ = bp.paddle_hit(v, np.zeros(3), n, 0.0, PRM)
    assert v0[0] / 5.0 == pytest.approx(0.878 - 0.02 * 5.0, abs=1e-6)
    vt, _ = bp.paddle_hit(v, 150 * FLY_MINUS_X_TOP, n, 0.0, PRM)
    vb, _ = bp.paddle_hit(v, -150 * FLY_MINUS_X_TOP, n, 0.0, PRM)
    assert vt[2] > 0.5 and vb[2] < -0.5  # blocked topspin jumps up, backspin drops into the net
    vp, _ = bp.paddle_hit(v, np.zeros(3), n, 1.0, PRM)
    assert vp[0] > v0[0] + 1.0  # a push adds (1 + e) x its speed


def _scene_table(sc, v, w):
    sc.launch([-0.6, 0, PRM.radius + 0.0005], v, w)
    sc.clear_touches()
    for _ in range(400):
        sc.step(0.0005)
        if sc.touches and sc.ball_vel()[2] > 0 and sc.ball_pos()[2] > PRM.radius + 0.003:
            break
    return sc.ball_vel()


def test_published_scene_follows_the_model_soft_scene_does_not():
    from roplay.sim.ping_pong_scene import PingPongScene

    v, w = np.array([4.0, 0, -2.5]), np.array([0, 150.0, 0])
    mv, _ = bp.table_bounce(v, w, PRM)
    m0, _ = bp.table_bounce(v, np.zeros(3), PRM)
    pub, soft = PingPongScene(contact="published"), PingPongScene()
    assert abs(_scene_table(pub, v, w)[0] - mv[0]) < 0.15
    assert abs(_scene_table(pub, v, np.zeros(3))[0] - m0[0]) < 0.15
    assert _scene_table(soft, v, np.zeros(3))[0] - m0[0] > 0.5  # soft friction barely slows a sliding ball


@pytest.mark.parametrize("push", [0.0, 1.5])
def test_published_blade_is_the_analytic_rubber(push):
    from roplay.sim.ping_pong_scene import PingPongScene

    a = math.radians(20)
    n = np.array([math.cos(a), 0, math.sin(a)])
    R = np.column_stack([[0, 1, 0], np.cross(n, [0, 1, 0]), n])
    sc = PingPongScene(contact="published")
    c = np.array([-1.6, 0, 0.3])
    sc.set_paddle(c, R)
    v, w = np.array([-4.0, 0, -0.5]), 120 * FLY_MINUS_X_TOP
    sc.launch(c + n * 0.045, v, w)
    for _ in range(200):  # the blade moves along n at `push`, posed every 2 ms
        c = c + n * push * 0.002
        sc.set_paddle(c, R)
        sc.step(0.002)
        if sc.touches:
            break
    assert [g for _, g in sc.touches] == ["blade"]
    mv, _ = bp.paddle_hit(v + bp.accel(v[None], w[None], sc.air)[0] * 0.0, w, n, push, PRM)
    assert np.linalg.norm(sc.ball_vel() - mv) < 0.15


def test_spin_fit_recovers_topspin_and_predicts():
    from roplay.rally.spin_fit import fit_track

    w_true = 140 * FLY_MINUS_X_TOP
    ts = np.arange(0, 0.5, 1 / 30)
    P = bp.fly_batch(np.array([[1.6, 0.1, 0.3]]), np.array([[-5.5, -0.2, 1.4]]), w_true[None], ts, PRM)[0]
    rng = np.random.default_rng(0)
    x, rms = fit_track(ts, P + rng.normal(0, 0.003, P.shape), np.full(len(ts), 0.003), PRM)
    from roplay.rally.spin_fit import _spin_basis

    w = x[6:8] @ _spin_basis(x[3:6])
    assert rms < 0.006
    assert np.dot(w, FLY_MINUS_X_TOP) == pytest.approx(140, rel=0.25)


def test_spin_aware_ekf_is_a_drop_in_for_the_planner():
    from roplay.rally.schemas import BallObservation
    from roplay.rally.spin_fit import MIN_OBS, SpinAwareEKF

    ekf = SpinAwareEKF(PRM)
    ts = np.arange(0, 0.3, 1 / 30)
    P = bp.fly_batch(np.array([[1.6, 0.0, 0.3]]), np.array([[-5.5, 0.0, 1.4]]), (100 * FLY_MINUS_X_TOP)[None], ts, PRM)[0]
    for t, p in zip(ts, P):
        ekf.update(BallObservation(stamp_s=float(t), pos_table_m=p, cov_m2=np.eye(3) * 1e-5, confidence=1.0, source="t"))
    assert len(ekf.obs) >= MIN_OBS and ekf.spin is not None
    pts, pps, pvs, bounces = ekf.path(1.0)
    assert pts[0] == 0.0 and len(pps) == len(pvs) == len(ekf.path_spin)
    assert bounces and pps[bounces[0]][0] < 0  # it bounces on the robot's half
    p, v = ekf.state_at(ekf.t + 0.1)
    assert np.allclose(p, pps[50], atol=0.01)


def test_calibration_recovers_the_table():
    from roplay.rally.ball_calib import calibrate_table, twin_tracks

    _, pub = calibrate_table(twin_tracks("published", 8, seed=1))
    _, soft = calibrate_table(twin_tracks("soft", 8, seed=1))
    assert abs(pub["table_mu"] - PRM.table_mu) < 0.06
    assert soft["table_mu"] < 0.12  # the soft scene's weak friction, found from its bounces


def test_cap_envelope_and_move_cap():
    from roplay.rally.cap_analysis import max_speed, move_cap, single_joint_speed, speed_along

    rng = np.random.default_rng(0)
    J = rng.normal(0, 0.3, (3, 7))
    n = np.array([1.0, 0, 0])
    assert speed_along(J, n, 0.3) == pytest.approx(0.3 * np.abs(J[0]).sum())
    assert max_speed(J, 0.3) >= speed_along(J, n, 0.3) - 1e-12
    assert max_speed(J, 0.3) >= single_joint_speed(J, 0.3)
    c = move_cap(0.5, 1.0, 25.0)
    assert c * 1.0 - c * c / 25.0 == pytest.approx(0.5)  # trapezoid covers exactly 0.5 rad in 1 s
    assert move_cap(0.5, 0.1, 25.0) == math.inf


def test_min_push_zero_for_a_blockable_ball():
    from roplay.rally.cap_analysis import min_push

    # a fast flat ball just behind the robot's end line, 30 cm up: a still face tilted up sends it back
    ns = np.array([[math.cos(math.radians(a)), 0, math.sin(math.radians(a))] for a in (0, 10, 20, 30)])
    need = min_push(np.array([-1.5, 0, 0.3]), np.array([-7.0, 0, -0.5]), np.zeros(3), ns, PRM)
    assert np.isfinite(need).any() and need.min() == 0.0
    slow = min_push(np.array([-1.7, 0, 0.3]), np.array([-2.5, 0, -0.5]), np.zeros(3), ns, PRM)
    assert slow.min() > 0.5  # a slow ball needs a real push


def test_metrics_breakdown():
    from roplay.rally.metrics import breakdown

    rows = [{"kind": "gentle", "speed": 5.2, "spin": 0.0, "target_y": 0.0, "touched": True, "returned": True},
            {"kind": "gentle", "speed": 5.2, "spin": 0.0, "target_y": 0.4, "touched": False, "returned": False},
            {"kind": "topspin_drive", "speed": 6.1, "spin": 100.0, "target_y": 0.0, "touched": True, "returned": False}]
    b = breakdown(rows)
    assert b["kind"]["gentle"] == [1, 2, 0.5]
    assert b["spin_rad_s"]["[60,120)"] == [0, 1, 0.0]


def test_dm_shots_convert_to_our_frame(tmp_path):
    import json

    from roplay.rally.shot_data import load_dm_shots

    rows = [{"id": 1, "pos_x": 0.1, "pos_y": 1.2, "pos_z": 0.4, "vel_x": 0.3, "vel_y": -5.0, "vel_z": 1.5,
             "w_vel_x": 60.0, "w_vel_y": 0.0, "w_vel_z": 0.0},  # the person's hit toward the robot (-y_dm)
            {"id": 2, "pos_x": 0.0, "pos_y": -1.4, "pos_z": 0.3, "vel_x": 0.0, "vel_y": 5.0, "vel_z": 2.0,
             "w_vel_x": 0.0, "w_vel_y": 0.0, "w_vel_z": 0.0}]  # the robot's own hit: dropped
    f = tmp_path / "rallies.json"
    f.write_text(json.dumps(rows))
    shots = load_dm_shots(f)
    assert len(shots) == 1
    s = shots[0]
    assert np.allclose(s.start, [1.2, -0.1, 0.4]) and np.allclose(s.vel, [-5.0, -0.3, 1.5])
    # spin about +x_dm (60 rad/s) is about -y ours: for a ball flying -x that is topspin (z x -x = -y)
    assert np.allclose(s.spin, [0.0, -60.0, 0.0])
    assert np.dot(s.spin, bp.topspin_axis(s.vel)) > 0
