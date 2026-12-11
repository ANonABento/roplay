"""The console's baked robot model: its joint tree, posed with the robot's joints, puts every link where
the robot's own TF tree says it is (snapshot 2026-11-28). The page does the same maths in three.js
(URDF rpy = fixed-axis roll, pitch, yaw = three.js Euler 'ZYX')."""

import glob
import json
import os

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
STATIC = os.path.join(ROOT, "roplay", "runtime", "g2", "console", "static")
SNAP = os.path.join(ROOT, "data", "robot", "g2_2026-11-28", "pose_tf.json")


def rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_angle(a, q):
    a = np.asarray(a, float) / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * K @ K


def T(R=np.eye(3), t=(0, 0, 0)):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, t
    return M


def fk(model, q):
    """Link name -> 4x4 pose in the root link, as the page computes it."""
    by_child = {j["child"]: j for j in model["joints"]}
    jmap = {j["name"]: j for j in model["joints"]}
    out = {}

    def angle(j):
        if "mimic" in j:
            m = j["mimic"]
            return m["mult"] * angle(jmap[m["joint"]]) + m["off"] if m["joint"] in jmap else m["off"]
        return q.get(j["name"], 0.0)

    def pose(link):
        if link in out:
            return out[link]
        j = by_child.get(link)
        if j is None:
            out[link] = np.eye(4)
            return out[link]
        M = pose(j["parent"]) @ T(rpy(*j["rpy"]), j["xyz"])
        if j["type"] in ("revolute", "continuous"):
            M = M @ T(axis_angle(j["axis"], angle(j)))
        elif j["type"] == "prismatic":
            M = M @ T(t=np.asarray(j["axis"]) * angle(j))
        out[link] = M
        return M

    for l in model["links"]:
        pose(l["name"])
    return out


def quat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def load_model():
    js = glob.glob(os.path.join(STATIC, "g2_model-*.json"))
    assert len(js) == 1, "bake it: .venv/bin/python scripts/console_model.py"
    return json.load(open(js[0])), js[0]


def test_bin_layout():
    model, path = load_model()
    blob = open(os.path.join(STATIC, model["bin"]), "rb").read()
    for m in model["meshes"]:
        assert m["pos"][0] % 4 == 0 and m["idx"][0] % 4 == 0  # typed-array views in the browser
        assert m["pos"][1] == m["nv"] * 6 and m["idx"][1] == m["nf"] * 3 * (4 if m["idx32"] else 2)
        assert m["idx"][0] + m["idx"][1] <= len(blob)
        idx = np.frombuffer(blob, "<u4" if m["idx32"] else "<u2", m["nf"] * 3, m["idx"][0])
        assert idx.max() < m["nv"]


@pytest.mark.skipif(not os.path.exists(SNAP), reason="robot snapshot not here")
def test_fk_matches_robot_tf():
    model, _ = load_model()
    snap = json.load(open(SNAP))
    poses = fk(model, snap["joints"])
    checked = worst_t = worst_r = 0
    for tf in snap["tf"]:
        if tf["parent"] != "base_link" or tf["child"] not in poses:
            continue
        M = poses[tf["child"]]
        dt = np.linalg.norm(M[:3, 3] - np.asarray(tf["t"]))
        R = M[:3, :3].T @ quat(tf["q_xyzw"])
        dr = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
        if "gripper" in tf["child"] and "base" not in tf["child"] and "center" not in tf["child"]:
            continue  # finger links: the URDF's mimic linkage is an approximation (g2math notes)
        worst_t, worst_r = max(worst_t, dt), max(worst_r, dr)
        checked += 1
    assert checked >= 30
    assert worst_t < 1e-3, f"worst link {worst_t * 1e3:.2f} mm off"
    assert worst_r < 2e-3, f"worst link {np.degrees(worst_r):.3f} deg off"
