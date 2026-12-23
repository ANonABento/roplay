"""12-22 (pp-predict): launch segmentation + noise-aware reversals (ROPLAY_BALL_SEGMENT), the real-flight prior
(roplay.rally.flight_prior, ROPLAY_BALL_REAL_PRIOR), the "lin:" spin prior, twin noise model 3. All opt-in: the
defaults are pinned here too."""

import numpy as np
import pytest

from roplay.rally import ball_physics as bp
from roplay.rally import ekf as E
from roplay.rally import flight_prior as FP
from roplay.rally import spin_fit as SF
from roplay.rally.schemas import BallObservation

CAM = np.array([-1.88, 0.27, 0.61])  # a pp_1215 run's left camera, table frame
PLANE = -1.30


def _cov(P):
    """The live tracker's covariance (12-17 formula: 0.3 px lateral, 0.42 px of disparity)."""
    d = P - CAM
    r = float(np.linalg.norm(d))
    u = d / r
    s_lat, s_ray = r / 1014.0 * 0.3, r * r / (1014.0 * 0.0604) * 0.42
    return s_lat ** 2 * np.eye(3) + (s_ray ** 2 - s_lat ** 2) * np.outer(u, u)


def _obs(t, P):
    return BallObservation(stamp_s=float(t), pos_table_m=np.asarray(P, float), cov_m2=_cov(np.asarray(P, float)),
                           confidence=0.9, source="stereo")


def _flight(p0, v0, w0, t_end=1.2, prm=None):
    ts, ps, vs, ws, b = bp.fly(np.array(p0, float), np.array(v0, float), np.array(w0, float), t_end, prm or bp.BallParams(),
                               dt=0.002, max_bounces=2)
    return ts, ps


def _crossing(f):
    fit = f.fit
    p, v, w, _ = f._fly(fit, f.t)
    ts, ps, _, _, _ = bp.fly(p, v, w, 1.5, f.prm, dt=0.002, max_bounces=3)
    j = np.flatnonzero((ps[:-1, 0] > PLANE) & (ps[1:, 0] <= PLANE))
    return None if not len(j) else ps[int(j[0])]


def _serve_with_toss():
    """A toss falling straight down at x = 1.1 (vx = 0: the EKF's reversal check cannot see the hit), then the serve."""
    toss = [(0.033 * k, np.array([1.1, -0.05, 0.75 - 0.5 * 9.81 * (0.033 * k) ** 2 - 0.5 * 0.033 * k])) for k in range(6)]
    t_hit = 0.033 * 6
    ts, ps = _flight([1.1, -0.05, 0.45], [-4.2, 0.2, 1.0], [0.0, 60.0, 0.0])
    serve = [(t_hit + t, ps[int(round(t / 0.002))]) for t in np.arange(0.017, 0.55, 1 / 30.0)]
    j = np.flatnonzero((ps[:-1, 0] > PLANE) & (ps[1:, 0] <= PLANE))
    return toss + serve, ps[int(j[0])]


def test_defaults_are_off(monkeypatch):
    monkeypatch.delenv("ROPLAY_BALL_SEGMENT", raising=False)
    monkeypatch.delenv("ROPLAY_BALL_REAL_PRIOR", raising=False)
    f = SF.SpinAwareEKF(bp.BallParams(), prior="dm")
    assert f.segment is False and f.noise_scale is None
    assert E.BallEKF().noise_scale is None
    assert FP.from_env() is None


def test_segment_cuts_the_toss_and_finds_the_crossing():
    seq, truth = _serve_with_toss()
    out = {}
    for seg in (False, True):  # (reverse_noise: the EKF keeps the toss in the track, as on the real 12-16 serves)
        f = SF.SpinAwareEKF(bp.BallParams(), prior="dm", segment=seg, reverse_noise=True)
        for t, P in seq[:16]:
            f.update(_obs(t, P))
        out[seg] = (_crossing(f), f.seg_cuts)
    pc, cuts = out[True]
    assert cuts >= 1
    assert pc is not None and np.linalg.norm(pc - truth) < 0.06
    assert out[False][1] == 0  # off: the window is never cut


def test_noise_aware_reversal_keeps_a_far_noisy_track():
    """A far ball (3-3.5 m) with the measured depth noise (1.5 px of disparity along the ray): the 12-08 rule restarts
    the track on noise; with noise_scale the track keeps its frames."""
    rng = np.random.default_rng(3)
    ts, ps = _flight([1.6, 0.0, 0.35], [-5.0, 0.1, 0.8], [0.0, 0.0, 0.0], t_end=0.3)
    seq = []
    for t in np.arange(0.01, 0.3, 1 / 30.0):
        P = ps[int(round(t / 0.002))]
        d = P - CAM
        r = float(np.linalg.norm(d))
        seq.append((t, P + d / r * rng.normal() * r * r / (1014.0 * 0.0604) * 1.5))
    n = {}
    for ns in (None, SF.SEG_NOISE_SCALE):
        f = E.BallEKF()
        f.noise_scale = ns
        resets = 0
        for t, P in seq:
            before = f.n_updates
            f.update(_obs(t, P))
            resets += f.n_updates <= before
        n[ns] = resets
    assert n[SF.SEG_NOISE_SCALE] < n[None]
    assert n[SF.SEG_NOISE_SCALE] <= 1


def test_reset_keeps_noise_scale():
    f = SF.SpinAwareEKF(bp.BallParams(), segment=True, reverse_noise=True)
    f.reset()
    assert f.segment and f.noise_scale == SF.SEG_NOISE_SCALE
    g = SF.SpinAwareEKF(bp.BallParams(), segment=True)
    g.reset()
    assert g.segment and g.noise_scale is None


def test_segment_keys(monkeypatch):
    monkeypatch.setenv("ROPLAY_BALL_SEGMENT", "1")
    f = SF.SpinAwareEKF(bp.BallParams())
    assert f.segment and f.noise_scale is None  # "1": the launch cut alone
    monkeypatch.setenv("ROPLAY_BALL_SEGMENT", "1,reverse")
    f = SF.SpinAwareEKF(bp.BallParams())
    assert f.segment and f.noise_scale == SF.SEG_NOISE_SCALE
    monkeypatch.setenv("ROPLAY_BALL_SEGMENT", "0")
    assert not SF.segment_on() and SF.segment_keys() == set()


def test_segment_without_rays_uses_the_frames_sigma():
    """An isotropic covariance (the twin's eye) carries no ray: a frame may then keep SEG_SIGMAS of its own sigma, so
    noise alone does not cut the window."""
    rng = np.random.default_rng(5)
    ts, ps = _flight([1.2, 0.0, 0.35], [-4.5, 0.1, 0.8], [0.0, 0.0, 0.0], t_end=0.5)
    f = SF.SpinAwareEKF(bp.BallParams(), segment=True)
    s = 0.03
    for t in np.arange(0.01, 0.5, 1 / 30.0):
        P = ps[int(round(t / 0.002))] + rng.normal(size=3) * s
        f.update(BallObservation(stamp_s=float(t), pos_table_m=P, cov_m2=np.eye(3) * s * s, confidence=0.9, source="sim"))
        _ = f.fit
    assert f.seg_cuts == 0


def test_lin_prior():
    ts = np.arange(6) / 30.0
    zs = np.column_stack([1.0 - 4.0 * ts, 0.0 * ts, 0.3 + 0 * ts])
    m, s = SF.prior_for("lin:50,0,40,30", ts, zs, 120.0, None)
    assert m[0] == pytest.approx(50.0) and m[1] == 0.0
    assert list(s) == [40.0, 30.0]
    m2, _ = SF.prior_for("lin:10,5,40,30", ts, zs, 120.0, None)
    assert m2[0] == pytest.approx(10 + 5 * 4.0, abs=0.5)


def test_fit_flight_recovers_spin_and_real_prior_roundtrip(tmp_path, monkeypatch):
    prm = bp.BallParams()
    ts, ps = _flight([1.2, 0.1, 0.3], [-5.0, -0.3, 1.2], [0.0, 0.0, 0.0], t_end=0.7)
    v = np.array([-5.0, -0.3, 0.0])
    w = 70.0 * bp.topspin_axis(v)
    ts, ps = _flight([1.2, 0.1, 0.3], [-5.0, -0.3, 1.2], w, t_end=0.7)
    k = np.arange(0, len(ts), 17)
    fo = FP.FlightObs(ts[k], ps[k], CAM, name="a", group="g")
    f = FP.fit_flight(fo, prm)
    assert f["x"][6] == pytest.approx(70.0, abs=10.0)
    assert f["rms_lat"] < 0.002
    rp = FP.RealPrior(params={"cd": 0.4}, spin=FP.spin_prior({"a": f, "b": f, "c": f}), note="t")
    p = tmp_path / "rp.json"
    rp.save(p)
    back = FP.RealPrior.load(p)
    assert back.ball_params().cd == 0.4 and back.prior_kind().startswith("lin:")
    monkeypatch.setenv("ROPLAY_BALL_REAL_PRIOR", str(p))
    assert FP.from_env().params == {"cd": 0.4}

    class R:
        ball_prm = bp.BallParams()
        spin_prior_kind = "dm"

    note = FP.apply(R, back)
    assert R.ball_prm.cd == 0.4 and R.spin_prior_kind.startswith("lin:") and "cd" in note


def test_committed_prior_loads():
    rp = FP.RealPrior.load(FP.DEFAULT_FILE)
    assert set(rp.params) <= set(FP.SHARED) and rp.spin["n"] >= 20


def test_twin_noise_model_3(monkeypatch):
    from roplay.rally import stereo_sim as SS

    monkeypatch.setenv("ROPLAY_TWIN_REAL_NOISE", "3")
    assert SS.noise_model() == 3
    assert SS.D3_PX == 1.5 and SS.L3_PX == 1.7 and 0 < SS.OUTLIER3_P < 0.05
