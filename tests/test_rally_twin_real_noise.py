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
    f, B = rig.left.fx, rig.baseline
    assert np.allclose(d.std(0), [2 / f * SS.REAL_NOISE_LAT_PX] * 2 + [4 / (f * B) * SS.REAL_NOISE_D_PX], rtol=0.08)
    assert np.all(np.abs(d.mean(0)) < 0.003)
