"""Ball EKF + the twin's 30 Hz eyes: the prediction of where the ball meets the blade's plane."""

import numpy as np

from roplay.rally.ekf import BallEKF
from roplay.rally.routine import READY_X, Rally
from roplay.rally.schemas import BallObservation
from roplay.rally.sim_launcher import aim
from roplay.rally.tracker import SimBallTracker
from roplay.sim.ping_pong_scene import PingPongScene

HEAD = np.array([-1.65, -0.3, 0.88])


def _fly(seed, target):
    rng = np.random.default_rng(seed)
    sc = PingPongScene()
    sc.set_paddle([5, 5, 5])
    shot = aim(target, rng)
    assert shot is not None
    sc.launch(shot.start, shot.vel)
    tr = SimBallTracker(sc.ball_pos, HEAD, rate_hz=30, latency_s=0.05, seed=seed)
    return sc, tr


def test_prediction_after_the_bounce_meets_the_physics():
    for seed, target in ((0, [READY_X, 0.0, 0.30]), (1, [READY_X, -0.5, 0.30]), (2, [READY_X, 0.5, 0.32])):
        sc, tr = _fly(seed, target)
        ekf, preds, truth_cross, prev = BallEKF(), [], None, sc.ball_pos()
        while sc.now() < 1.2 and truth_cross is None:
            sc.step(0.002)
            tr.capture(sc.now())
            p = sc.ball_pos()
            if prev[0] > READY_X >= p[0]:
                truth_cross = p
            prev = p
            for o in tr.poll(sc.now()):
                ekf.update(o)
                if ekf.bounces and ekf.x[3] < 0 and ekf.x[0] > READY_X + 0.15:
                    c = Rally._crossing(ekf.x[:3], ekf.x[3:], READY_X)
                    if c is not None:
                        preds.append(c[0])
        assert truth_cross is not None and preds
        assert np.linalg.norm(preds[-1][1:] - truth_cross[1:]) < 0.05, (preds[-1], truth_cross)


def test_frames_arrive_late_and_at_30_hz():
    sc, tr = _fly(0, [READY_X, 0.0, 0.30])
    got = []
    while sc.now() < 0.5:
        sc.step(0.002)
        tr.capture(sc.now())
        got += [(o, sc.now()) for o in tr.poll(sc.now())]
    stamps = np.array([o.stamp_s for o, _ in got])
    assert np.allclose(np.diff(stamps), 1 / 30, atol=1e-6)
    assert all(t - o.stamp_s >= 0.05 - 1e-9 for o, t in got)


def test_an_out_of_order_frame_is_dropped():
    ekf = BallEKF()
    cov = np.eye(3) * 1e-4
    ekf.update(BallObservation(0.0, np.array([1.0, 0.0, 0.3]), cov, 1.0, "sim"))
    ekf.update(BallObservation(0.033, np.array([0.85, 0.0, 0.32]), cov, 1.0, "sim"))
    x = ekf.x.copy()
    ekf.update(BallObservation(0.010, np.array([5.0, 5.0, 5.0]), cov, 1.0, "sim"))
    assert np.allclose(ekf.x, x)


def test_a_fast_camera_does_not_read_noise_as_a_hit():
    """At 120 Hz the frames are 8 ms apart: 3 cm of stereo noise is ~4 m/s frame to frame. The
    reversal check (someone hit the ball) measures over >= REVERSE_BASE_S, so the track never restarts."""
    for seed in range(4):
        rng = np.random.default_rng(seed)
        sc = PingPongScene()
        sc.set_paddle([5, 5, 5])
        shot = aim([READY_X, 0.0, 0.30], rng)
        sc.launch(shot.start, shot.vel)
        tr = SimBallTracker(sc.ball_pos, HEAD, rate_hz=120, latency_s=0.05, seed=seed)
        ekf = BallEKF()
        while sc.now() < 0.5:
            sc.step(0.002)
            tr.capture(sc.now())
            for o in tr.poll(sc.now()):
                ekf.update(o)
        assert getattr(ekf, "reversals", 0) == 0
        assert ekf.n_updates > 30 and ekf.vel_sigma() < 0.3
