"""pp-detect4 (12-18): the opt-in multi-ball tracker rules (ROPLAY_BALL_DETECT2 keys multi / still_span /
bounce_slack) and the honest sighting covariance (ROPLAY_BALL_HONEST_COV) with the spin fit weighing it in full."""

import numpy as np
import pytest

from roplay.rally import stereo as S
from roplay.rally.stereo_sim import sim_rig

D4 = "1,multi,still_span,bounce_slack"


def _head():
    T = np.eye(4)
    T[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)  # camera z along table +x, image down = -z
    T[:3, 3] = [-2.2, 0.0, 0.6]
    return T


def test_the_new_keys_are_off_by_default_and_parsed(monkeypatch):
    monkeypatch.delenv("ROPLAY_BALL_DETECT2", raising=False)
    monkeypatch.delenv("ROPLAY_BALL_HONEST_COV", raising=False)
    assert "multi" not in S.DETECT2_ON and "still_span" not in S.DETECT2_ON and "bounce_slack" not in S.DETECT2_ON
    d = S.detect2_options(D4)
    assert d["multi"] is True and d["still_span"] is True and d["bounce_slack"] == 0.12
    assert {"multi", "still_span", "bounce_slack"} <= S.D2_GPU_OK
    tr = S.StereoTracker(sim_rig(), _head(), gpu=False)
    assert not tr.honest_cov
    monkeypatch.setenv("ROPLAY_BALL_HONEST_COV", "1")
    assert S.StereoTracker(sim_rig(), _head(), gpu=False).honest_cov


def _two_ball_jpegs(n=16, start=5):
    """JPEG pairs: a ball at rest from the first frame, a second ball flying across from frame `start`."""
    import cv2

    rng = np.random.default_rng(3)
    base = rng.integers(30, 90, (1536, 1920, 3)).astype(np.uint8)
    out = []
    for k in range(n):
        pair = []
        for dx in (0, -40):
            im = base.copy()
            cv2.circle(im, (1250 + dx, 640), 9, (40, 120, 200), -1)  # BGR: the ball at rest
            if k >= start:
                j = k - start
                cv2.circle(im, (500 + 45 * j + dx, 560 + 6 * j), 9, (40, 120, 200), -1)  # the ball in play
            pair.append(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
        out.append(pair)
    return out


def _run(tr, pairs):
    return [(tr.submit(k / 30.0, l, r), tr.last_uv) for k, (l, r) in enumerate(pairs)]


def test_multi_leaves_a_ball_at_rest_for_the_one_in_play():
    """The 12-18 failure: the tracker holds a ball lying still while another is served. Without multi it stays on the
    resting ball until the still drop (10 sightings); with it, the flying ball is followed within a few frames."""
    rig = sim_rig()
    T = _head() @ np.linalg.inv(rig.left.T_head)
    pairs = _two_ball_jpegs()
    base = _run(S.StereoTracker(rig, T, gpu=False, detect2="1", sync_s=0.0), pairs)
    multi = _run(S.StereoTracker(rig, T, gpu=False, detect2=D4, sync_s=0.0), pairs)
    on_rest = lambda o_uv: o_uv[0] is not None and abs(o_uv[1][0] - 1250) < 20  # noqa: E731
    assert on_rest(base[1]) and on_rest(multi[1])  # one ball: both follow it
    assert all(on_rest(x) for x in base[5:9])  # base: still on the resting ball
    assert sum(not on_rest(x) and x[0] is not None for x in multi[5:12]) >= 4  # multi: on the ball in play


def test_multi_on_the_gpu_pass_tracker_half_matches_the_cpu_path():
    from roplay.rally.ball_verify import BallVerifier
    from roplay.rally.stereo_gpu import CpuPoints

    rig = sim_rig()
    T = _head() @ np.linalg.inv(rig.left.T_head)
    v = BallVerifier()
    d4 = dict(S.detect2_options(D4), verifier=v)
    a = S.StereoTracker(rig, T, gpu=False, detect2=d4, sync_s=0.0)
    b = S.StereoTracker(rig, T, gpu=CpuPoints(2, d2=True, verifier=v), detect2=d4, sync_s=0.0)
    for k, (l, r) in enumerate(_two_ball_jpegs()):
        oa, ob = a.submit(k / 30.0, l, r), b.submit(k / 30.0, l, r)
        assert (oa is None) == (ob is None)
        if oa is not None:
            assert np.allclose(oa.pos_table_m, ob.pos_table_m)


def test_honest_cov_lies_along_the_ray_and_grows_with_range():
    f, B = 1014.0, 0.0604
    for z in (1.0, 2.0, 4.0):
        p = np.array([0.3, -0.2, z])
        C = S.honest_cov_cam(p, f, B)
        w, V = np.linalg.eigh(C)
        ray = p / np.linalg.norm(p)
        assert abs(abs(V[:, 2] @ ray) - 1) < 1e-9  # the largest axis is the ray
        assert np.isclose(np.sqrt(w[2]), z * z / (f * B) * S.HONEST_DISP_PX)
        assert np.isclose(np.sqrt(w[0]), np.linalg.norm(p) / f * S.HONEST_LAT_PX)
    assert np.sqrt(np.linalg.eigvalsh(S.honest_cov_cam(np.array([0, 0, 4.0]), f, B))[2]) > 0.5


def test_spin_fit_full_covariance_matches_the_isotropic_fit_when_isotropic():
    from roplay.rally.ball_physics import BallParams
    from roplay.rally.schemas import BallObservation
    from roplay.rally.spin_fit import SpinAwareEKF

    rng = np.random.default_rng(0)
    a, b = SpinAwareEKF(BallParams(), prior="dm", aniso=False), SpinAwareEKF(BallParams(), prior="dm", aniso=True)
    p0, v0 = np.array([1.2, 0.1, 0.3]), np.array([-5.0, 0.2, 1.0])
    for k in range(12):
        t = k / 30.0
        p = p0 + v0 * t + 0.5 * np.array([0, 0, -9.81]) * t * t + rng.normal(0, 0.01, 3)
        o = BallObservation(stamp_s=t, pos_table_m=p, cov_m2=np.eye(3) * 0.01 ** 2, confidence=0.9, source="stereo")
        a.update(o)
        b.update(o)
    assert a.fit is not None and b.fit is not None
    assert np.allclose(a.fit.p0, b.fit.p0, atol=1e-6) and np.allclose(a.fit.v0, b.fit.v0, atol=1e-5)


def test_spin_fit_full_covariance_discounts_depth_noise():
    """Fixes noisy along the ray (sigma 6 cm; more resets the track by its reversal rule) and good across it:
    weighing the full covariance recovers the flight better than one isotropic sigma per fix."""
    from roplay.rally.ball_physics import BallParams
    from roplay.rally.schemas import BallObservation
    from roplay.rally.spin_fit import SpinAwareEKF

    errs = {False: [], True: []}
    cam = np.array([-2.2, 0.0, 0.6])
    for seed in range(16):
        rng = np.random.default_rng(seed)
        fs = {an: SpinAwareEKF(BallParams(), prior="dm", aniso=an) for an in (False, True)}
        p0, v0 = np.array([1.2, rng.uniform(-0.3, 0.3), 0.3]), np.array([-5.0, 0.2, 1.0])
        for k in range(10):  # (no bounce yet)
            t = k / 30.0
            p = p0 + v0 * t + 0.5 * np.array([0, 0, -9.81]) * t * t
            ray = (p - cam) / np.linalg.norm(p - cam)
            C = 0.06 ** 2 * np.outer(ray, ray) + 0.003 ** 2 * np.eye(3)
            z = p + ray * rng.normal(0, 0.06) + rng.normal(0, 0.003, 3)
            for an, f in fs.items():
                f.update(BallObservation(stamp_s=t, pos_table_m=z, cov_m2=C, confidence=0.9, source="stereo"))
        for an, f in fs.items():
            errs[an].append(np.linalg.norm(f.state_at(f.t)[0] - p))
    assert np.median(errs[True]) < 0.95 * np.median(errs[False])
