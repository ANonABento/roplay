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
