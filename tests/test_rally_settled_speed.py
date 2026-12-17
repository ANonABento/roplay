"""12-17 (pp9): the fast-ball rule reads a settled speed -- not the EKF's first noisy pairs (the twin's gentle 5.5 m/s
hand feeds were refused 3-5 in 20 as 'ball too fast' at 18-30 m/s), while a ball that is fast over several sightings
still is."""

import numpy as np

from roplay.rally.ekf import BallEKF
from roplay.rally.rally_play import SPEED_AGREE, SPEED_MIN_UPDATES, SettledSpeed
from roplay.rally.schemas import BallObservation

DT = 1 / 30.0
R = np.eye(3) * 1e-6  # near stereo: mm noise -- a reversal restart's velocity sigma comes out tiny


def _obs(t, p):
    return BallObservation(stamp_s=t, pos_table_m=np.asarray(p, float), cov_m2=R, confidence=0.9, source="stereo")


def _flight(v, n, p0=(1.0, 0.1, 0.3), t0=0.0):
    p0, v = np.asarray(p0, float), np.asarray(v, float)
    return [(t0 + k * DT, p0 + v * k * DT + 0.5 * np.array([0, 0, -9.81]) * (k * DT) ** 2) for k in range(n)]


def test_one_bad_pair_after_a_restart_does_not_make_a_gentle_ball_fast():
    ekf, sp = BallEKF(), SettledSpeed()
    obs = _flight((-5.5, 0.0, 0.5), 12)
    t, p = obs[3]
    obs[3] = (t, p + np.array([0.6, 0.0, 0.0]))  # a mismatched pair 0.6 m off: the EKF reads a reversal at ~20 m/s
    peaks = []
    for t, p in obs:
        ekf.update(_obs(t, p))
        peaks.append(sp.feed(ekf))
    assert max(peaks) < 6.5
    # the old rule: any estimate with vel sigma <= PLAN_VSIG counts -- it called this ball fast
    ekf2, old = BallEKF(), 0.0
    from roplay.rally.rally_play import PLAN_VSIG
    for t, p in obs:
        ekf2.update(_obs(t, p))
        if ekf2.vel_sigma() <= PLAN_VSIG:
            old = max(old, float(np.linalg.norm(ekf2.x[3:])))
    assert old > 6.5


def test_a_ball_fast_over_several_sightings_is_still_fast():
    ekf, sp = BallEKF(), SettledSpeed()
    for t, p in _flight((-9.0, 0.0, 0.5), SPEED_MIN_UPDATES + SPEED_AGREE + 2):
        ekf.update(_obs(t, p))
        sp.feed(ekf)
    assert sp.peak > 8.0
