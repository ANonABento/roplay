"""12-17 (pp9): the head stereo's cameras run free -- a pair's right view may be exposed up to half a frame before or
after the left. A fast ball's right blob is then off the left blob's epipolar line by its image speed x the gap: the
tracker moves each right candidate back along its own image motion, and learns the gap from its sightings."""

import numpy as np

from roplay.rally import stereo as S
from roplay.rally.stereo_sim import sim_rig

DT = 1 / 30.0


def _tracker(sync_s=None):
    rig = sim_rig()
    tr = S.StereoTracker(rig, np.eye(4), gpu=False, sync_s=sync_s)
    tr.T_cam_table = np.eye(4)  # table frame = left camera frame
    tr._frame_dt = DT
    return rig, tr


def _blob(cam, T_cam, p, r=14.0):
    q = np.linalg.inv(T_cam) @ np.append(p, 1.0)
    uv = cam.project(q[:3])[0]
    return S.Blob(float(uv[0]), float(uv[1]), r, 1.0)


P0, V = np.array([0.15, -0.3, 1.4]), np.array([0.3, 2.5, -2.0])  # 1.4 m ahead, dropping fast down the image
GAP = -0.015  # the right view exposed 15 ms before the left (the 12-17 session)


def _frame(rig, k, gap=GAP):
    """Frame k: the left blob at t_k, the right blob at t_k + gap, the true position at t_k."""
    t = k * DT
    pl, pr = P0 + V * t, P0 + V * (t + gap)
    return t, _blob(rig.left, np.eye(4), pl), _blob(rig.right, rig.T_lr, pr), pl


def test_a_fast_ball_pairs_across_the_exposure_gap_once_it_is_known():
    rig, tr = _tracker(sync_s=GAP)
    t0, _, br0, p0 = _frame(rig, 0)
    t1, bl, br, p1 = _frame(rig, 1)
    tr.last = (t0, p0, V)
    tr._prev_r = (t0, br0.u, br0.v)
    tr._stamp = t1
    # without the gap the rays miss by tens of px (the 12-17 near-end losses)
    plain = S.StereoTracker(rig, np.eye(4), gpu=False)
    plain.T_cam_table, plain.last, plain._stamp = np.eye(4), tr.last, t1
    assert plain._pair([bl], [br], p1) is None
    best = tr._pair([bl], [br], p1)
    assert best is not None and np.linalg.norm(best[1] - p1) < 0.02
    assert best[3] is br  # the blob as found is handed on (the next frame's motion is measured from it)


def test_the_gap_is_learned_from_the_sightings():
    rig, tr = _tracker()
    assert tr.sync_s == 0.0 and tr.sync_unc_s() > 0.4 * DT  # unknown: anything up to half a frame
    prev = None
    for k in range(15):
        t, bl, br, p = _frame(rig, k)
        if prev is not None:
            tr._prev_r = prev
            tr._learn_sync(bl, br, p, t)
        prev = (t, br.u, br.v)
    assert abs(tr.sync_s - GAP) < 0.002
    assert tr.sync_unc_s() < 0.3 * DT  # and narrowing


def test_a_tracked_sequence_converges_and_stays_on_the_ball():
    """From an unknown gap: the first fast frames pair inside the starting slack, the gap is learned, the track holds."""
    rig, tr = _tracker()
    t0, bl, br, p = _frame(rig, 0)
    tr.last = (t0 - DT, p - V * DT, V)
    tr._stamp = t0
    tr._accept(t0, (0.0, p, bl, br), None, None)
    errs = []
    for k in range(1, 9):
        t, bl, br, p = _frame(rig, k)
        tr._stamp = t
        best = tr._pair([bl], [br], tr._predict(t))
        assert best is not None, k
        errs.append(float(np.linalg.norm(best[1] - p)))
        tr._accept(t, best, None, None)
    assert abs(tr.sync_s - GAP) < 0.003
    assert errs[-1] < 0.02


def test_no_track_a_right_candidate_is_moved_along_its_own_motion_once_the_gap_is_known():
    """Lost track near the robot (12-17): the whole-frame search links each right candidate to the previous frame's."""
    rig, tr = _tracker(sync_s=GAP)
    tr.static = None  # no acquire box / scenery map: the pairing rule alone
    t0, _, br0, _ = _frame(rig, 0)
    t1, bl, br, p1 = _frame(rig, 1)
    tr._stamp = t0
    tr._pair([], [br0], None)  # the previous frame: its right candidates remembered
    tr._stamp = t1
    best = tr._pair([bl], [br], None)
    assert best is not None and np.linalg.norm(best[1] - p1) < 0.02
    # a gap not known to differ from 0: no linking (the 12-16 session)
    rig, tr = _tracker()
    tr.static = None
    tr._stamp = t0
    tr._pair([], [br0], None)
    tr._stamp = t1
    assert tr._pair([bl], [br], None) is None


def test_a_known_zero_gap_turns_it_all_off():
    """The twin (stereo_sim) renders both views from one state: sync_s=0.0 keeps the pre-pp9 pairing (no slack)."""
    rig, tr = _tracker(sync_s=0.0)
    t0, _, br0, p0 = _frame(rig, 0)
    t1, bl, br, p1 = _frame(rig, 1)
    tr.last, tr._prev_r, tr._stamp = (t0, p0, V), (t0, br0.u, br0.v), t1
    assert tr._right_motion(p1) is None and tr._pair([bl], [br], p1) is None
    tr._learn_sync(bl, br, p1, t1)
    assert tr.sync_s == 0.0
