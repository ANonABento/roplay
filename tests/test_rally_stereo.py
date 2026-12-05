"""The robot's stereo ball tracker (roplay.rally.stereo) on twin-rendered frames: the geometry, the
detector against the scene's distractors (red paddle, skin, blue table), and a rally run on it."""

import numpy as np
import pytest

from roplay.rally.stereo import Blob, PinholeCam, StereoRig, StereoTracker, triangulate
from roplay.rally.stereo_sim import EXTRINSICS, SIM_K, sim_rig


def test_a_lens_ray_and_its_projection_agree():
    cam = PinholeCam(1100.0, 1095.0, 950.0, 770.0, (1920, 1536), np.eye(4),
                     dist=np.array([-0.031, 0.036, -0.0002, -0.0001, -0.012]))
    for uv in ((100.0, 120.0), (960.0, 768.0), (1800.0, 1400.0)):
        p = cam.ray(uv) * 2.0
        assert np.allclose(cam.project(p)[0], uv, atol=0.02)


def test_the_factory_mounts_give_a_6cm_baseline_and_exact_triangulation():
    rig = sim_rig()
    assert abs(rig.baseline - 0.06) < 0.002
    for p in (np.array([0.1, -0.2, 1.0]), np.array([-0.3, 0.1, 3.5])):
        uvl = rig.left.project(p)[0]
        pr = np.linalg.inv(rig.T_lr) @ np.append(p, 1.0)
        uvr = rig.right.project(pr[:3])[0]
        q, gap = triangulate(rig, Blob(*uvl, 5.0, 1.0), Blob(*uvr, 5.0, 1.0))
        assert np.linalg.norm(q - p) < 1e-6 and gap < 1e-6


def test_a_point_under_the_floor_or_the_table_is_not_the_ball():
    v = StereoTracker.in_play_volume
    assert v(np.array([0.5, 0.1, 0.3])) and v(np.array([-1.6, 0.0, -0.5]))  # beyond the end line, low
    assert not v(np.array([0.5, 0.1, -1.5]))  # under the floor
    assert not v(np.array([0.2, 0.1, -0.3]))  # under the table top


@pytest.fixture(scope="module")
def eyes():
    from roplay.rally.stereo_sim import RenderedStereo
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=2, vel_override=3.6, stand_name="rally_stand")
    try:
        return tw, RenderedStereo(tw, seed=2)
    except Exception as e:  # no offscreen GL here
        pytest.skip(f"no renderer: {e}")


def test_the_ball_is_found_where_it_is_and_nothing_else_is(eyes):
    from roplay.rally.stereo_sim import jpeg

    tw, e = eyes
    head = tw.head_pose_table()[:3, 3]
    tr = StereoTracker(e.rig, tw.head_pose_table())
    for i, p in enumerate(([0.9, 0.1, 0.3], [-0.2, -0.4, 0.2], [-1.0, 0.3, 0.35], [1.0, -0.4, 0.35])):
        tw.scene.launch(p, [0, 0, 0])
        L, R = e.renderer.render((2.0, 0.2))
        tr.last = None  # each a fresh sighting (no track)
        r = tr.locate(float(i), jpeg(L), jpeg(R))
        assert r is not None, p
        rng = np.linalg.norm(np.array(p) - head)
        assert np.linalg.norm(r[0] - p) < 0.004 + 0.004 * rng**2, (p, r[0])  # ~ the twin's noise model
    tw.scene.park_ball()  # under the table: the person, paddle, table and net remain
    L, R = e.renderer.render((2.0, 0.2))
    tr.last = None
    assert tr.locate(10.0, jpeg(L), jpeg(R)) is None


def test_a_rally_runs_on_the_stereo_tracker(eyes):
    """End to end: rendered frames -> JPEG -> the robot's tracker -> EKF -> swings; observations
    arrive transport + measured processing after capture."""
    import roplay.rally.rally_play as rp
    from roplay.rally.stereo_sim import RenderedStereo
    from roplay.rally.swing import Limits
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=7, vel_override=3.6, stand_name="rally_stand")
    tw.rally_mode, tw.rally_spread = True, 0.15
    e = RenderedStereo(tw, seed=7)
    tw.tracker = tw.rally.tracker = e
    hits = [rp.play_rally(tw.rally, Limits(2.5, 25, 600), max_hits=3).rally_hits for _ in range(3)]
    assert sum(hits) >= 2, hits
    assert tw.robot.health() == [] and tw.min_table_clear >= tw.cfg.table_clearance_m
    seen = [o for _, p, o in e.truth if o is not None]
    assert len(seen) > 30 and np.median(e.tracker.proc_ms) < 30.0


def test_the_robot_source_pairs_frames_records_and_replays(eyes, tmp_path):
    """GdkStereoSource against a fake GDK serving rendered frames: pairs by stamp, maps wall-clock
    stamps to the robot clock, drops an unsynced pair, records, and the recording replays the same."""
    import time
    from types import SimpleNamespace

    from roplay.rally.stereo_robot import GdkStereoSource, replay
    from roplay.rally.stereo_sim import jpeg

    tw, e = eyes
    frames = []
    for i, x in enumerate((0.8, 0.6, 0.4)):
        tw.scene.launch([x, 0.1, 0.3], [0, 0, 0])
        L, R = e.renderer.render((2.0, 0.2))
        ns = time.time_ns() - 30_000_000 + i * 33_000_000
        frames.append((ns, jpeg(L), jpeg(R), ns if i != 1 else ns + 9_000_000))  # pair 1: 9 ms apart
    Ct = SimpleNamespace(kHeadStereoLeft="L", kHeadStereoRight="R")
    state = {"i": 0}

    class Cam:
        def get_latest_image(self, t, timeout):
            ns, lb, _, _ = frames[state["i"]]
            return SimpleNamespace(timestamp_ns=ns, data=lb, width=1920, height=1536)

        def get_nearest_image(self, t, ns, timeout_ms):
            _, _, rb, rns = frames[state["i"]]
            return SimpleNamespace(timestamp_ns=rns, data=rb, width=1920, height=1536)

    t0 = time.monotonic()
    tr = StereoTracker(e.rig, tw.head_pose_table(), transport_s=0.0)
    src = GdkStereoSource(tr, now=lambda: time.monotonic() - t0, gdk=SimpleNamespace(CameraType=Ct), cam=Cam(),
                          record_dir=str(tmp_path / "rec"))
    for i in range(3):
        state["i"] = i
        assert src.step() == (i != 1)
        assert not src.step()  # the same frame again: nothing new
    src.stop()
    assert src.pairs == 2 and src.unpaired == 1
    obs = tr.poll(1e9)
    assert len(obs) == 2 and all(abs(o.stamp_s - (time.monotonic() - t0)) < 0.2 for o in obs)
    rep = replay(str(tmp_path / "rec"), StereoTracker(e.rig, tw.head_pose_table()))
    assert [r[0] for r in rep] == [o.stamp_s for o in obs]
    assert all(np.allclose(r[1].pos_table_m, o.pos_table_m) for r, o in zip(rep, obs))
