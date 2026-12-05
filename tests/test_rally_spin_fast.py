"""The compiled flight model (roplay.rally.flight_jit) against the numpy reference in ball_physics, on
random flights and on recorded twin tracks (tests/data/spin_tracks*.npz, scripts/rally_predict_bench.py),
plus the spin priors and a lenient timing check (doc section 6 R0.3)."""

import importlib.util
import time
from pathlib import Path

import numpy as np
import pytest

from roplay.rally import ball_physics as bp
from roplay.rally import flight_jit
from roplay.rally.spin_fit import SpinAwareEKF, prior_for

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "data" / "spin_tracks.npz"
needs_jit = pytest.mark.skipif(not flight_jit.AVAILABLE, reason="numba not installed (the numpy reference runs)")


def _bench():
    spec = importlib.util.spec_from_file_location("rally_predict_bench", ROOT / "scripts" / "rally_predict_bench.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def reference():
    """Run the body with the numpy reference, then restore the compiled path."""
    yield
    bp.USE_JIT = True


@needs_jit
def test_fly_and_fly_batch_bitwise_equal(reference):
    rng = np.random.default_rng(3)
    prm = bp.BallParams().replace(spin_decay=0.3)  # every term of the model in play
    nb = 0
    for _ in range(60):
        p = np.array([rng.uniform(-1.3, 1.3), rng.uniform(-0.7, 0.7), rng.uniform(0.05, 0.5)])
        v = np.array([rng.uniform(-8, 8), rng.uniform(-1, 1), rng.uniform(-2, 2)])
        w = rng.normal(0, 150, 3)
        ts = np.sort(rng.uniform(0, 0.9, 25))
        X = p + rng.normal(0, 0.01, (9, 3))
        bp.USE_JIT = True
        a, A = bp.fly(p, v, w, 1.2, prm, max_bounces=3), bp.fly_batch(X, np.tile(v, (9, 1)), np.tile(w, (9, 1)), ts, prm, dt=0.004)
        bp.USE_JIT = False
        b, B = bp.fly(p, v, w, 1.2, prm, max_bounces=3), bp.fly_batch(X, np.tile(v, (9, 1)), np.tile(w, (9, 1)), ts, prm, dt=0.004)
        assert a[4] == b[4]
        nb += len(a[4])
        for x, y in zip(a[:4], b[:4]):
            assert np.array_equal(x, y)
        assert np.array_equal(A, B)
    assert nb > 20  # bounces were exercised


@needs_jit
def test_predictor_identical_on_recorded_tracks(reference):
    """SpinAwareEKF frame by frame on recorded twin tracks: the fit (p0, v0, spin, rms) and the predicted
    contact point are the same numbers with the compiled model as with the numpy one."""
    b = _bench()
    tracks = b.load_tracks(FIX)[:6]
    prm = bp.BallParams()
    bp.USE_JIT = False
    _, ref = b.replay(tracks, prm, {})
    bp.USE_JIT = True
    _, jit = b.replay(tracks, prm, {})
    assert ref.shape == jit.shape and len(ref) > 100
    assert np.array_equal(np.isnan(ref), np.isnan(jit))
    assert np.nanmax(np.abs(ref - jit)) <= 1e-9


@needs_jit
def test_per_frame_cost_is_small():
    """Lenient (shared CI machines): the measured laptop number is ~1.1 ms median, ~2 ms max."""
    b = _bench()
    flight_jit.warm()
    tracks = b.load_tracks(FIX)[:8]
    ms, _ = b.replay(tracks, bp.BallParams(), {})
    ms2, _ = b.replay(tracks, bp.BallParams(), {})
    ms = np.minimum(ms, ms2)
    assert np.median(ms) < 5.0
    assert np.percentile(ms, 90) < 10.0


def test_numpy_fallback_still_works(reference):
    bp.USE_JIT = False
    ts, ps, vs, ws, b = bp.fly([1.2, 0.0, 0.3], [-5.0, 0.0, 1.0], [0, -80.0, 0], 1.0, bp.BallParams())
    assert len(b) >= 1 and ps[b[0], 2] == pytest.approx(0.02)


def test_spin_priors():
    ts = np.arange(6) / 30.0
    zs = np.column_stack([1.2 - 6.0 * ts, np.zeros(6), 0.3 + ts])
    m, s = prior_for("flat", ts, zs, 120.0, None)
    assert np.allclose(m, 0) and s == 120.0
    m, s = prior_for("dm", ts, zs, 120.0, None)
    assert m[0] == pytest.approx(-78.2 + 17.6 * 6.0, abs=0.5) and m[1] == 0 and np.allclose(s, [40, 30])
    m, s = prior_for("ramp", ts, zs, 120.0, None)  # a 0.17 s track: still near the narrow end
    assert 60.0 <= s < 70.0
    long_ts = np.arange(15) / 30.0
    m, s = prior_for("dm_ramp", long_ts, np.column_stack([1.2 - 6 * long_ts, 0 * long_ts, 0.3 + 0 * long_ts]), 120.0, None)
    assert np.allclose(s, 120.0)


def test_predictor_window_keeps_refitting():
    """Once MAX_OBS frames are in, the fit must still move with new frames (it froze before)."""
    from roplay.rally.schemas import BallObservation
    from roplay.rally.spin_fit import MAX_OBS

    prm = bp.BallParams()
    ts = np.arange(MAX_OBS + 6) / 60.0
    P = bp.fly_batch(np.array([[1.3, 0.0, 0.3]]), np.array([[-4.0, 0.0, 1.8]]), np.zeros((1, 3)), ts, prm)[0]
    ekf = SpinAwareEKF(prm)
    fits = []
    for t, p in zip(ts, P):
        ekf.update(BallObservation(stamp_s=float(t), pos_table_m=p, cov_m2=np.eye(3) * 1e-6, confidence=1.0, source="sim"))
        f = ekf.fit
        fits.append(None if f is None else f.t0)
    assert fits[-1] > fits[MAX_OBS]  # the window slid and the fit followed it


def test_spin_fit_kwargs_survive_reset():
    ekf = SpinAwareEKF(bp.BallParams(), prior="dm", warm_iters=4)
    ekf.reset()
    assert ekf.prior == "dm" and ekf.warm_iters == 4


def test_jit_warm_reports_time():
    assert flight_jit.warm() >= 0.0
    t0 = time.perf_counter()
    flight_jit.warm()
    assert time.perf_counter() - t0 < 1.0  # compiled once per process
