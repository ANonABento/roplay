"""12-17 (pp8): the head stereo's left / right registration from the still scene (roplay.rally.stereo_refine)."""

import copy
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from roplay.rally import stereo_refine as sr
from roplay.rally.stereo import StereoRig, quat_xyzw_to_R

EX = json.loads((Path(__file__).resolve().parents[1] / "data/robot/g2_2026-11-28/sensor_extrinsics.json").read_text())


def _calib():
    K = {"intrinsic": [1014.0, 1014.0, 959.5, 767.5], "distortion": [4.14, 1.67, 1e-4, 3e-5, 0.057, 4.5, 3.2, 0.39],
         "size": [1920, 1536]}
    return {"intrinsics": {"left": K, "right": K}, "extrinsics": EX}


def _turned(calib, rot):
    c = copy.deepcopy(calib)
    m = c["extrinsics"][sr.RIGHT_KEY]
    R = quat_xyzw_to_R(m["q_xyzw"]) @ Rotation.from_rotvec(rot).as_matrix()
    c["extrinsics"] = dict(c["extrinsics"], **{sr.RIGHT_KEY: {"t": m["t"], "q_xyzw": Rotation.from_matrix(R).as_quat().tolist()}})
    return c


def test_a_turned_right_mount_is_measured_and_refined_back():
    truth = _calib()
    rig = StereoRig.from_robot(truth["intrinsics"], truth["extrinsics"])
    rng = np.random.default_rng(1)
    P = np.c_[rng.uniform(-1.5, 1.5, 1500), rng.uniform(-1.0, 1.0, 1500), rng.uniform(1.0, 5.0, 1500)]  # left camera
    ul = rig.left.project(P)
    Pr = (np.linalg.inv(rig.T_lr) @ np.c_[P, np.ones(len(P))].T).T[:, :3]
    ur = rig.right.project(Pr) + rng.normal(0, 0.3, (len(P), 2))
    k = (ul[:, 0] > 0) & (ul[:, 0] < 1920) & (ul[:, 1] > 0) & (ul[:, 1] < 1536) & (ur[:, 0] > 0) & (ur[:, 0] < 1920)
    ul, ur = ul[k], ur[k]
    off = _turned(truth, np.array([0.003, 0.0, -0.005]))  # the TF's mount off by 3 / 5 mrad (12-17: 2.8 / 5.3)
    assert sr.registration(off, ul, ur)["gap_px_p50"] > 2.0
    fixed, rep = sr.refine_right_mount(off, ul, ur)
    assert rep["refined"] and rep["after"]["gap_px_p50"] < 0.6
    assert abs(rep["after"]["depth_m_p50"] - sr.registration(truth, ul, ur)["depth_m_p50"]) < 0.05
    assert fixed["extrinsics_tf"] == off["extrinsics"]  # the TF's mounts kept beside the refined ones
    few, rep2 = sr.refine_right_mount(off, ul[:50], ur[:50])
    assert few is off and not rep2["refined"]


def test_the_baseline_is_measured_against_known_depths():
    """The TF says 6 cm; images made with a 10 cm baseline: points of known depth (the head depth camera's) give 10."""
    truth = _calib()
    m = truth["extrinsics"]
    tl, tr = np.array(m["kHeadLeftStereoToHeadLink3"]["t"]), np.array(m[sr.RIGHT_KEY]["t"])
    wide = copy.deepcopy(truth)
    wide["extrinsics"] = dict(m, **{sr.RIGHT_KEY: {"t": (tl + (tr - tl) * 0.10 / np.linalg.norm(tr - tl)).tolist(),
                                                   "q_xyzw": m[sr.RIGHT_KEY]["q_xyzw"]}})
    rig_w = StereoRig.from_robot(wide["intrinsics"], wide["extrinsics"])
    rng = np.random.default_rng(2)
    P = np.c_[rng.uniform(-1.5, 1.5, 1200), rng.uniform(-1.0, 1.0, 1200), rng.uniform(0.8, 4.0, 1200)]
    ul = rig_w.left.project(P)
    ur = rig_w.right.project((np.linalg.inv(rig_w.T_lr) @ np.c_[P, np.ones(len(P))].T).T[:, :3])
    k = (ul[:, 0] > 0) & (ul[:, 0] < 1920) & (ur[:, 0] > 0) & (ur[:, 0] < 1920) & (ul[:, 1] > 0) & (ul[:, 1] < 1536)
    fixed, rep = sr.fit_baseline(truth, ul[k], ur[k] + rng.normal(0, 0.3, (k.sum(), 2)), P[k, 2])
    assert rep["scaled"] and abs(rep["baseline_cm"] - 10.0) < 0.2 and abs(rep["baseline_tf_cm"] - 6.04) < 0.05
    assert abs(StereoRig.from_robot(fixed["intrinsics"], fixed["extrinsics"]).baseline - 0.10) < 0.002
    # metric_depths: a depth sensor's points (here: the true points, given in a base frame = the left camera's)
    T_left = np.eye(4)
    z = sr.metric_depths(truth, ul[k][:50], T_left, P[k][:50])
    assert np.nanmax(np.abs(z - P[k][:50, 2])) < 1e-6
    _, few = sr.fit_baseline(truth, ul[:10], ur[:10], P[:10, 2])
    assert not few["scaled"]
    # a narrow depth band with a yawed right camera: a baseline and a yaw explain it alike -> refused
    band = k & (P[:, 2] > 1.8) & (P[:, 2] < 2.1)
    yawed = (np.linalg.inv(rig_w.T_lr) @ np.c_[P, np.ones(len(P))].T).T[:, :3]
    c, s_ = np.cos(0.024), np.sin(0.024)
    yawed = yawed @ np.array([[c, 0, -s_], [0, 1, 0], [s_, 0, c]]).T  # the right camera turned 24 mrad about its y
    ur_y = StereoRig.from_robot(truth["intrinsics"], truth["extrinsics"]).right.project(yawed)
    same, amb = sr.fit_baseline(truth, ul[band], ur_y[band], P[band, 2])
    assert not amb["scaled"] and "ambiguous" in amb["why"] and same is truth


def test_the_stored_baseline_sets_true_metres_and_the_gates_follow_the_rig(monkeypatch, tmp_path):
    """A robot with a stored baseline only (no yaw): it goes into a calib (metric_baseline_m, true metres); a
    TF-baseline calib of the same robot gets metre_scale = TF / stored, and the tracker's metre gates shrink with it."""
    from roplay.rally import stereo as S

    bf = tmp_path / "b.yaml"
    bf.write_text("verify_tol_m: 0.005\nrobots:\n  old:\n    baseline_m: 0.1027\n")
    monkeypatch.setattr(sr, "BASELINE_FILE", bf)
    monkeypatch.setenv("ROPLAY_ROBOT", "old")
    st = sr.stored_baseline()
    assert st is not None and st["baseline_m"] == 0.1027 and st["yaw_rad"] is None and st["verify_tol_m"] == 0.005
    assert sr.stored_baseline("no_such_robot") is None
    tf = _calib()
    fixed = sr.apply_baseline(tf, st["baseline_m"])
    rig_true = StereoRig.from_calib(fixed)
    assert abs(rig_true.baseline - st["baseline_m"]) < 1e-9 and rig_true.metre_scale == 1.0
    rig_tf = StereoRig.from_calib(tf)
    assert abs(rig_tf.metre_scale - rig_tf.baseline / st["baseline_m"]) < 1e-9 and rig_tf.metre_scale < 0.7
    assert StereoRig.from_calib(dict(tf, source="twin")).metre_scale == 1.0
    tr = S.StereoTracker(rig_tf, np.eye(4), gpu=False)
    assert S.PRED_GATE_M * tr.rig.metre_scale < 0.8 < S.PRED_GATE_M


def _render(rig, P):
    ul = rig.left.project(P)
    ur = rig.right.project((np.linalg.inv(rig.T_lr) @ np.c_[P, np.ones(len(P))].T).T[:, :3])
    k = (ul[:, 0] > 0) & (ul[:, 0] < 1920) & (ur[:, 0] > 0) & (ur[:, 0] < 1920) & (ul[:, 1] > 0) & (ul[:, 1] < 1536)
    return ul[k], ur[k], P[k]


def test_robot1_is_the_tf_baseline_plus_a_right_yaw_and_every_calib_gets_both():
    """12-18 (pp9-bounce): robot 1's stored calibration is the TF's 6.04 cm + a 15.2 mrad right yaw (the table's
    centre line vs the head-depth plane). from_calib puts both into any calib not carrying them (an older check's 10.27
    cm one, a TF dump), in true metres: metre_scale 1.0, so no metre gate shrinks."""
    from roplay.rally import stereo as S

    st = sr.stored_baseline("robot1")
    assert abs(st["baseline_m"] - 0.0604) < 1e-9 and abs(st["yaw_rad"] - 0.0152) < 1e-9
    tf = _calib()
    old = sr.apply_baseline(tf, 0.1027)  # what the 12-17 check wrote
    for c in (tf, old):
        rig = StereoRig.from_calib(c)
        assert abs(rig.baseline - 0.0604) < 1e-4 and rig.metre_scale == 1.0
    new = sr.apply_stored(old, st)
    assert abs(new["right_yaw_rad"] - 0.0152) < 1e-12 and new["metric_baseline_m"] == 0.0604
    a, b = StereoRig.from_calib(new), StereoRig.from_calib(old)
    assert np.allclose(a.right.T_head, b.right.T_head) and np.allclose(a.left.T_head, b.left.T_head)
    assert np.allclose(StereoRig.from_calib(sr.apply_stored(new, st)).right.T_head, a.right.T_head)  # not twice
    tr = S.StereoTracker(a, np.eye(4), gpu=False)
    assert tr.rig.metre_scale == 1.0  # the gates at their true-metre sizes (PRED_GATE_M, STILL_V_MS, SIZE_GATE)


def test_a_right_yaw_is_a_constant_disparity_offset_and_is_measured_and_removed():
    """Images from a rig whose right camera is turned 15 mrad about its y axis; the calib without it: every point of
    known depth (1-3.5 m) is off by the same fx * 15 mrad disparity (yaw_residual reads it), a baseline can't explain
    that over a wide depth range; apply_yaw(15 mrad) takes it out."""
    truth = sr.apply_yaw(_calib(), 0.015)  # the real right mount: the nominal one turned 15 mrad
    rig_t = StereoRig.from_robot(truth["intrinsics"], truth["extrinsics"])
    rng = np.random.default_rng(3)
    P = np.c_[rng.uniform(-1.0, 1.0, 1500), rng.uniform(-0.6, 0.8, 1500), rng.uniform(1.0, 3.5, 1500)]
    ul, ur, P = _render(rig_t, P)
    nominal = _calib()
    res = sr.yaw_residual(nominal, ul, ur, P[:, 2])
    assert abs(res - 0.015) < 1.5e-3
    fixed = sr.apply_yaw(nominal, res)
    assert abs(sr.yaw_residual(fixed, ul, ur, P[:, 2])) < 1e-3
    exact = sr.apply_yaw(nominal, 0.015)  # the turn itself: the depths come back exactly
    rig_f = StereoRig.from_robot(exact["intrinsics"], exact["extrinsics"])
    from roplay.rally.stereo import Blob, triangulate

    err = [abs(triangulate(rig_f, Blob(*a, 3, 1), Blob(*b, 3, 1))[0][2] - p[2]) for a, b, p in zip(ul[:100], ur[:100], P[:100])]
    assert max(err) < 0.01
    assert sr.yaw_residual(nominal, ul[:5], ur[:5], P[:5, 2]) is None
