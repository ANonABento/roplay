"""The twin against the real robot: a snapshot read off our G2 (data/robot/<date>/, taken with
roplay/runtime/g2/twin_snapshot.py). Point ROPLAY_ROBOT_SNAPSHOT at a newer one to re-check."""

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
from roplay.sim.g2_model import G2_SRC  # noqa: E402

pytestmark = pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")

from roplay.embodiment import load_profile  # noqa: E402
from roplay.perception.camera import quat_xyzw_to_mat  # noqa: E402
from roplay.perception.lidar import base_link_height, scan_to_base  # noqa: E402
from roplay.robot import LidarScan  # noqa: E402

P = load_profile("agibot_g2_omnipicker")
SNAP = Path(os.environ.get("ROPLAY_ROBOT_SNAPSHOT",
                           Path(__file__).resolve().parents[1] / "data" / "robot" / "g2_2026-11-28"))
GRIPPER_CENTER_Z = 0.14308  # identified URDF on the robot: gripper_*_center_joint, along the flange z
LIVOX = np.dtype({"names": ["x", "y", "z"], "formats": ["<f4"] * 3, "offsets": [0, 4, 8], "itemsize": 22})


def _load(name):
    return json.load(open(SNAP / name))


@pytest.fixture(scope="module")
def model():
    from roplay.sim.g2_model import load_model

    return load_model().compile()


def _angle(Ra, Rb):
    """Rotation between two frames, degrees (atan2 form: exact for small angles)."""
    R = Ra.T @ Rb
    s = np.linalg.norm([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    return math.degrees(math.atan2(s, (np.trace(R) - 1) / 2))


def test_twin_links_sit_where_the_robots_tf_tree_puts_them(model):
    """Same joint angles -> every link of the twin where the robot's own TF says (base_link frame)."""
    snap = _load("pose_tf.json")
    d = mujoco.MjData(model)
    for k, v in snap["joints"].items():
        try:
            d.joint(k).qpos[0] = v
        except KeyError:
            pass
    mujoco.mj_kinematics(model, d)
    b = d.body("base_link")
    Rb, pb = b.xmat.reshape(3, 3), b.xpos
    n = 0
    for t in snap["tf"]:
        try:
            body = d.body(t["child"])
        except KeyError:
            continue
        p = Rb.T @ (body.xpos - pb)
        R = Rb.T @ body.xmat.reshape(3, 3)
        assert np.linalg.norm(p - t["t"]) < 5e-4, t["child"]
        assert _angle(R, quat_xyzw_to_mat(t["q_xyzw"])) < 0.05, t["child"]
        n += 1
    assert n >= 50


def test_twin_tcp_is_the_vendors_gripper_center(model):
    d = mujoco.MjData(model)
    mujoco.mj_kinematics(model, d)
    for s, side in (("l", "left"), ("r", "right")):
        f = d.body(f"arm_{s}_end_link")
        tcp = f.xmat.reshape(3, 3).T @ (d.site(f"{side}_tool_tcp").xpos - f.xpos)
        assert np.linalg.norm(tcp - [0, 0, GRIPPER_CENTER_Z]) < 0.001, (side, tcp)


def test_twin_stands_on_its_wheels_like_the_robot(model):
    """base_link height = wheel radius (mesh) - wheel centre height above base_link (robot TF)."""
    wheel_z = {t["child"]: t["t"][2] for t in _load("pose_tf.json")["tf"]}["chassis_lwheel_front_link2"]
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    g = next(i for i in range(model.ngeom) if model.body(model.geom_bodyid[i]).name == "chassis_lwheel_front_link2"
             and model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH)
    mid = model.geom_dataid[g]
    v = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
    w = d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T
    radius = (w[:, 2].max() - w[:, 2].min()) / 2
    assert base_link_height(model, P) == pytest.approx(radius - wheel_z, abs=0.002)


def test_profile_mounts_are_the_factory_calibration():
    ext = _load("sensor_extrinsics.json")
    pairs = {"head_color": "kHeadRGBDToHeadLink3", "head_depth": "kHeadDepthToHeadColor",
             "left_wrist_color": "kLeftHandRGBDToArmLEndLink", "right_wrist_color": "kRightHandRGBDToArmREndLink"}
    mounts = {n: P.cameras[n].mount for n in pairs}
    pairs.update(lidar_front="kChassisFrontLidarToBaseLink", lidar_rear="kChassisBackLidarToBaseLink")
    mounts.update({n: P.lidars[n].mount for n in ("lidar_front", "lidar_rear")})
    for name, key in pairs.items():
        mt, f = mounts[name], ext[key]
        assert np.allclose(mt.t, f["t"], atol=1e-3), name
        assert _angle(quat_xyzw_to_mat(mt.q), quat_xyzw_to_mat(f["q_xyzw"])) < 0.05, name


def test_profile_intrinsics_and_lenses_are_the_robots():
    intr = _load("camera_intrinsics.json")
    for name, key in (("head_color", "CameraType.kHeadColor"), ("head_depth", "CameraType.kHeadDepth"),
                      ("left_wrist_color", "CameraType.kHandLeftColor"),
                      ("right_wrist_color", "CameraType.kHandRightColor")):
        cam, real = P.cameras[name], intr[key]
        assert np.allclose(cam.intrinsics, real["intrinsic"], atol=0.01), name
        k = list(cam.distortion or []) + [0.0] * 5
        assert np.allclose(k[:5], real["distortion"][:5], atol=1e-5), name


def test_real_lidar_floor_is_level_and_where_the_wheels_put_it(model):
    """Real sweeps moved into base_link with the profile's mounts: the floor comes out flat and
    at -(base_link height) -- checks mounts, the wheel/base height and scan_to_base together."""
    z = np.load(SNAP / "lidar_static.npz")
    floor_z = -base_link_height(model, P)
    for name, key in (("lidar_front", "front"), ("lidar_rear", "back")):
        pts = []
        for i in range(5):
            p = np.frombuffer(z[f"{key}_{i}"].tobytes(), dtype=LIVOX)
            xyz = np.c_[p["x"], p["y"], p["z"]].astype(np.float32)
            xyz = xyz[np.isfinite(xyz).all(1) & (np.linalg.norm(xyz, axis=1) > 0.05)]
            pts.append(scan_to_base(LidarScan(name, 0.0, xyz), P))
        b = np.vstack(pts)
        r = np.hypot(b[:, 0], b[:, 1])
        f = b[(r > 1.0) & (r < 3.0) & (np.abs(b[:, 2] - floor_z) < 0.06)]
        assert len(f) > 1000, name
        A = np.c_[f[:, 0], f[:, 1], np.ones(len(f))]
        c, *_ = np.linalg.lstsq(A, f[:, 2], rcond=None)
        assert math.degrees(math.atan(math.hypot(c[0], c[1]))) < 0.6, (name, c)
        assert abs(np.median(f[:, 2]) - floor_z) < 0.015, (name, np.median(f[:, 2]), floor_z)


ARM_SAMPLES = Path(__file__).resolve().parents[1] / "data" / "robot" / "g2_2026-11-28" / "arm_ident_samples.npz"


def _inverse_dynamics(m, side, q, qd, qdd):
    """Arm joint torques (no gravity) and the torque per unit gravity along world x, y, z."""
    s, base = side[0], 2 if side == "left" else 6
    jnt = [m.joint(f"idx{base}{j}_arm_{s}_joint{j}").id for j in range(1, 8)]
    dofs, qadr = m.jnt_dofadr[jnt], m.jnt_qposadr[jnt]
    d = mujoco.MjData(m)
    out = np.zeros((4, len(q), 7))
    for gi, g in enumerate(([0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1])):
        m.opt.gravity[:] = g
        for n in range(len(q)):
            d.qpos[:], d.qvel[:], d.qacc[:] = m.qpos0, 0, 0
            d.qpos[qadr], d.qvel[dofs], d.qacc[dofs] = q[n], qd[n], qdd[n]
            mujoco.mj_inverse(m, d)
            out[gi, n] = d.qfrc_inverse[dofs]
    return out[0], out[1:] - out[0]


@pytest.mark.parametrize("side,max_rms", [("left", 0.30), ("right", 0.42)])
def test_twin_arm_predicts_the_robots_measured_torques(model, side, max_rms):
    """AgiBot's identification recordings of this robot (80 s at 1 kHz, fast moves, no gripper on;
    here every 10th sample, filtered). The twin's arm (gripper removed, gravity compensation off)
    must explain the measured torques once we fit what the recordings don't tell: gravity's
    direction (torso pose not logged) and per-joint friction + sensor offset. The fitted gravity
    must come out at 9.81 -- with the public masses it was 11.45 (arm ~15 % too light)."""
    from roplay.sim.g2_model import load_model

    z = np.load(ARM_SAMPLES)
    q, qd, qdd, tau = (z[f"{side}_{k}"].astype(float) for k in ("q", "qd", "qdd", "tau"))
    m = load_model().compile()
    m.body_gravcomp[:] = 0
    m.dof_damping[:] = m.dof_armature[:] = m.dof_frictionloss[:] = 0
    for i in range(m.nbody):
        if m.body(i).name.startswith(f"gripper_{side[0]}"):
            m.body_mass[i], m.body_inertia[i] = 0.0, 1e-9
    tau0, G = _inverse_dynamics(m, side, q, qd, qdd)
    N, A, b = len(q), [], []
    for j in range(7):  # unknowns: gravity (3, shared), per joint Coulomb, viscous, offset
        Aj = np.zeros((N, 24))
        Aj[:, :3] = G[:, :, j].T
        Aj[:, 3 + 3 * j], Aj[:, 4 + 3 * j], Aj[:, 5 + 3 * j] = np.tanh(qd[:, j] / 0.02), qd[:, j], 1.0
        A.append(Aj)
        b.append(tau[:, j] - tau0[:, j])
    A, b = np.vstack(A), np.concatenate(b)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    rms = float(np.sqrt(((b - A @ x) ** 2).mean()))
    assert np.linalg.norm(x[:3]) == pytest.approx(9.81, abs=0.15)
    assert rms < max_rms and rms < 0.06 * float(np.sqrt((tau ** 2).mean()))


def test_twin_holds_its_arms_with_the_robots_torques():
    """Robot standing still with grippers on (efforts averaged over 1 s, +-0.02 N*m): the twin's
    gravity torques at the same pose match -- arms (identified) and OmniPickers (vendor meshes,
    0.62 kg; without them the shoulder / elbow would be ~3 N*m short)."""
    from roplay.sim.g2_model import load_model

    E = json.load(open(ARM_SAMPLES.parent / "efforts_static.json"))
    m = load_model().compile()
    m.body_gravcomp[:] = 0
    d = mujoco.MjData(m)
    for k, v in E.items():
        try:
            d.joint(k).qpos[0] = v["position"]
        except KeyError:
            pass
    mujoco.mj_forward(m, d)
    d.qacc[:] = 0
    mujoco.mj_inverse(m, d)
    for s, b in (("l", 2), ("r", 6)):
        for j in range(1, 8):
            n = f"idx{b}{j}_arm_{s}_joint{j}"
            twin = d.qfrc_inverse[m.jnt_dofadr[m.joint(n).id]]
            assert twin == pytest.approx(E[n]["effort"], abs=0.35), n  # stiction + sensor offset
