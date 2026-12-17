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


def test_the_stored_baseline_sets_true_metres_and_the_gates_follow_the_rig():
    """The robot's stored baseline goes into a calib (metric_baseline_m, true metres); a TF-baseline calib of the same
    robot gets metre_scale = TF / stored, and the tracker's metre gates shrink with it (same physical size)."""
    from roplay.rally import stereo as S

    st = sr.stored_baseline("robot1")
    assert st is not None and 0.09 < st["baseline_m"] < 0.12 and st["verify_tol_m"] == 0.005
    assert sr.stored_baseline("no_such_robot") is None
    tf = _calib()
    fixed = sr.apply_baseline(tf, st["baseline_m"])
    rig_true = StereoRig.from_calib(fixed)
    assert abs(rig_true.baseline - st["baseline_m"]) < 1e-9 and rig_true.metre_scale == 1.0
    rig_tf = StereoRig.from_calib(tf)  # no metric_baseline_m: robot1 assumed (ROPLAY_ROBOT default)
    assert abs(rig_tf.metre_scale - rig_tf.baseline / st["baseline_m"]) < 1e-9 and rig_tf.metre_scale < 0.7
    assert StereoRig.from_calib(dict(tf, source="twin")).metre_scale == 1.0
    # the prediction gate: a fix 0.8 m off the prediction passes in true metres, not in the TF rig's (0.8 > 1.0 x 0.59)
    tr = S.StereoTracker(rig_tf, np.eye(4), gpu=False)
    assert S.PRED_GATE_M * tr.rig.metre_scale < 0.8 < S.PRED_GATE_M
