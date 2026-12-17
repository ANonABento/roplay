"""12-18 (pp9-bounce): the session's bounces -> the table restitution (in the predictor's own physics) and the residual
ball height (roplay.rally.bounce_learn)."""

from types import SimpleNamespace

import numpy as np

from roplay.rally import ball_physics as bp
from roplay.rally.bounce_learn import DZ_MAX_M, KZ_BOUNDS, REF_VZ, BounceLearner, LearnedBall
from roplay.rally.schemas import BallObservation


def _flights(e0: float, dz: float, n: int = 6, seed: int = 0):
    """Hand-feed-like flights toward the robot (one bounce on its half), seen at 30 Hz with 3 mm noise, every sighting
    dz high; (stamp, position) in time order, 1 s between flights."""
    rng = np.random.default_rng(seed)
    prm = bp.BallParams(table_e0=e0)
    out, t0 = [], 0.0
    for k in range(n):
        p = np.array([1.2, rng.uniform(-0.3, 0.3), 0.35])
        v = np.array([-rng.uniform(4.0, 5.0), rng.uniform(-0.3, 0.3), rng.uniform(-0.5, 0.5)])
        w = bp.topspin_axis(v) * rng.uniform(0, 60) if hasattr(bp, "topspin_axis") else np.zeros(3)
        ts = np.arange(0.0, 0.75, 1 / 30) + rng.uniform(0, 1 / 30)
        P = bp.fly_batch(p[None], v[None], np.asarray(w, float)[None], ts, prm)[0]
        keep = P[:, 0] > -1.6
        for t, q in zip(ts[keep], P[keep]):
            out.append((t0 + t, q + rng.normal(0, 0.003, 3) + np.array([0, 0, dz])))
        t0 += 2.0
    return out


def test_the_residual_height_and_a_lower_restitution_are_learned_bounded_with_the_prior():
    L = BounceLearner(e0_prior=0.98)
    for t, p in _flights(0.86, 0.02):
        L.feed(t, p)
    assert len(L.bounces) >= 5
    assert abs(L.dz() - 0.02) < 0.01  # the robot-half bounces' centres read 2 cm high (the arcs: ~+0.8 cm with spin)
    while L.process(bp.BallParams()):
        pass
    e = L.e0()
    assert 0.86 - 0.02 < e < 0.98 - 0.02  # pulled from the prior toward the truth (prior worth 5 bounces)
    assert KZ_BOUNDS[0] <= L.kz_at() <= KZ_BOUNDS[1]
    far = BounceLearner()
    for t, p in _flights(0.98, 0.10):
        far.feed(t, p)
    assert abs(far.dz()) <= DZ_MAX_M + 1e-12  # bounded
    lo = BounceLearner(e0_prior=0.30)
    assert abs(lo.kz_at(REF_VZ) - KZ_BOUNDS[0]) < 1e-9  # the bounds hold the prior too


def test_the_tracker_wrapper_corrects_the_height_and_writes_the_restitution_when_idle():
    obs = [BallObservation(stamp_s=t, pos_table_m=p, cov_m2=np.eye(3) * 1e-4, confidence=0.9, source="stereo")
           for t, p in _flights(0.86, 0.02, n=8)]

    class Fake:
        seen = ["x"]

        def __init__(self):
            self.i = 0

        def poll(self, now):
            out = []
            while self.i < len(obs) and obs[self.i].stamp_s <= now:
                out.append(obs[self.i])
                self.i += 1
            return out

    prm = bp.BallParams()
    lb = LearnedBall(Fake())
    lb.attach(prm)
    assert lb.seen == ["x"] and lb.tracker is lb.inner  # passed through
    zs = []
    for now in np.arange(0.0, obs[-1].stamp_s + 2.0, 0.01):
        for o in lb.poll(float(now)):
            zs.append((o.pos_table_m[2], o.stamp_s))
    assert lb.learner.dz() > 0.01
    last = [z for z, s in zs if s > obs[-1].stamp_s - 0.7]
    raw = [o.pos_table_m[2] for o in obs if o.stamp_s > obs[-1].stamp_s - 0.7]
    assert np.allclose(np.array(raw) - np.array(last), lb.learner.dz(), atol=0.01)
    assert prm.table_e0 < 0.98 and lb.learner.report()["e0_measured"] >= 3


def test_ballcheck_and_the_bounce_residual_never_double_count():
    """A 3 cm stereo-vs-table error. The ballcheck's correction moves the tracker's own frame (ball_check.shifted, in
    Rig.stereo), so the bounce learner sees sightings already corrected: with the ballcheck's full 3 cm it learns ~0
    (net ~3 cm); with a ballcheck that caught only 2 cm it adds the rest (net ~3 cm); each bounded on its own
    (ballcheck +-5 cm, bounces +-3 cm)."""
    from roplay.rally import ball_check as bc

    T = np.eye(4)
    T[:3, 3] = [-1.9, 0.3, 0.6]
    flights = _flights(0.98, 0.03, n=8)
    for caught in (0.03, 0.02):
        Tb = bc.shifted(T, caught)  # the tracker's frame after the ballcheck
        L = BounceLearner()
        for t, p in flights:
            p_cam = np.linalg.inv(T) @ np.append(p, 1.0)  # what the camera saw (the error included)
            L.feed(t, (Tb @ p_cam)[:3])
        net = caught + L.dz()
        assert abs(net - 0.03) < 0.01, (caught, L.dz())
    assert bc.MAX_DZ_M == 0.05 and DZ_MAX_M == 0.03
