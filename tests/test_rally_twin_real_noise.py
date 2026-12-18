"""12-17 (pp9, cherry-picked from 28e8a0f): the twin's option to add the real head stereo's measured noise."""

import numpy as np

from roplay.rally.schemas import BallObservation
from roplay.rally.stereo_sim import sim_rig


def test_the_twin_can_add_the_real_stereo_noise():
    from types import SimpleNamespace

    from roplay.rally import stereo_sim as SS

    rig = sim_rig()
    fake = SimpleNamespace(tracker=SimpleNamespace(T_cam_table=np.eye(4)), rig=rig, noise_rng=np.random.default_rng(0))
    p = np.array([0.0, 0.0, 2.0])
    o = BallObservation(stamp_s=0.0, pos_table_m=p, cov_m2=np.eye(3), confidence=0.9, source="stereo")
    d = np.array([SS.RenderedStereo._noisy(fake, o).pos_table_m - p for _ in range(4000)])
    f, B = SS.REAL_NOISE_F_PX, SS.REAL_NOISE_B_M  # the real camera's pixels, not the twin rig's
    assert np.allclose(d.std(0), [2 / f * SS.REAL_NOISE_LAT_PX] * 2 + [4 / (f * B) * SS.REAL_NOISE_D_PX], rtol=0.08)
    assert np.all(np.abs(d.mean(0)) < 0.003)


def test_the_real_noise_is_the_pp9_stamp_measure_in_the_real_cameras_pixels():
    """pp9-stamp: re-measured against a reference with drag / spin (free acceleration per segment), 12-17 kept: 1.6 px
    disparity, 5.6 px across the ray, in robot 1's camera (fx 1014, baseline 6.04 cm) -- at 2 m: depth sd 10.4 cm,
    lateral 1.1 cm per axis, whatever the twin rig's own lens."""
    from types import SimpleNamespace

    from roplay.rally import stereo_sim as SS

    assert (SS.REAL_NOISE_D_PX, SS.REAL_NOISE_LAT_PX, SS.REAL_NOISE_F_PX, SS.REAL_NOISE_B_M) == (1.6, 5.6, 1014.0, 0.0604)
    rig = sim_rig()
    fake = SimpleNamespace(tracker=SimpleNamespace(T_cam_table=np.eye(4)), rig=rig, noise_rng=np.random.default_rng(1))
    p = np.array([0.0, 0.0, 2.0])
    o = BallObservation(stamp_s=0.0, pos_table_m=p, cov_m2=np.eye(3), confidence=0.9, source="stereo")
    d = np.array([SS.RenderedStereo._noisy(fake, o).pos_table_m - p for _ in range(4000)])
    assert np.allclose(d.std(0), [0.01105, 0.01105, 0.1045], rtol=0.08)


def test_the_twin_adds_no_noise_by_default(monkeypatch):
    """Opt-in only: without ROPLAY_TWIN_REAL_NOISE the twin's sightings are the tracker's own."""
    from roplay.rally import stereo_sim as SS

    monkeypatch.delenv("ROPLAY_TWIN_REAL_NOISE", raising=False)
    from types import SimpleNamespace
    o = BallObservation(stamp_s=0.0, pos_table_m=np.array([0.0, 0.0, 2.0]), cov_m2=np.eye(3), confidence=0.9,
                        source="stereo")
    fake = SimpleNamespace(tracker=SimpleNamespace(poll=lambda now: [o]))
    fake.real_noise = __import__("os").environ.get("ROPLAY_TWIN_REAL_NOISE") == "1"
    assert SS.RenderedStereo.poll(fake, 0.0) == [o]


def test_the_truth_matched_model_is_opt_in_with_its_lateral_and_range_drops(monkeypatch):
    """12-18 (pp10-detect): ROPLAY_TWIN_REAL_NOISE=2 -- lateral 1.7 px per axis, disparity 1.6 px, sightings dropped by
    range (docs/research/pp_detect_truth.md); =1 keeps the 12-17 model."""
    from types import SimpleNamespace

    from roplay.rally import stereo_sim as SS

    monkeypatch.setenv("ROPLAY_TWIN_REAL_NOISE", "2")
    assert SS.noise_model() == 2
    monkeypatch.setenv("ROPLAY_TWIN_REAL_NOISE", "1")
    assert SS.noise_model() == 1
    assert SS.truth_drop(1.0) == 0.13 and SS.truth_drop(3.0) == 0.13 and SS.truth_drop(5.0) == 0.34
    fake = SimpleNamespace(tracker=SimpleNamespace(T_cam_table=np.eye(4)), rig=sim_rig(),
                           noise_rng=np.random.default_rng(2), truth_noise=True)
    p = np.array([0.0, 0.0, 2.0])
    o = BallObservation(stamp_s=0.0, pos_table_m=p, cov_m2=np.eye(3), confidence=0.9, source="stereo")
    d = np.array([SS.RenderedStereo._noisy(fake, o).pos_table_m - p for _ in range(4000)])
    f, B = SS.REAL_NOISE_F_PX, SS.REAL_NOISE_B_M
    assert np.allclose(d.std(0), [2 / f * SS.TRUTH_LAT_PX] * 2 + [4 / (f * B) * SS.REAL_NOISE_D_PX], rtol=0.08)
    fake.real_noise = True
    fake._range = lambda ob: SS.RenderedStereo._range(fake, ob)
    fake._noisy = lambda ob: ob
    fake.tracker.poll = lambda now: [o] * 2000
    kept = len(SS.RenderedStereo.poll(fake, 0.0))
    assert abs(kept / 2000 - (1 - SS.truth_drop(2.0))) < 0.04
