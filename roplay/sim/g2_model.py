"""Build the MuJoCo model of our AgiBot G2 + OmniPicker from the public xacro and our profile.

    python -m roplay.sim.g2_model            # writes data/twin/g2/mj<MuJoCo version>/g2.xml (+ meshes)

Sources and what we change:
- Geometry, masses, joint axes: AgibotTech/genie_sim_robot_model (`crs` arm, OmniPicker), cloned to
  third_party/. Arm and body limits match our robot exactly; the head limits in the public model are
  narrower than what our robot reports, so every limit is overwritten from the profile.
- OmniPicker: the official meshes and finger linkage. MuJoCo imports its <mimic> couplings as
  joint equalities, so the driven joint takes the robot's command as is
  (0 closed .. -0.785 open). The model's fingertip gap is close to our ruler (150 mm/rad;
  the model reads 6-8 mm wider from 60 mm up, just behind the tips);
  the fingertips also pull back ~14 mm toward the palm when fully open. The closed-loop joints
  (<loop_joint>) are not used: closed with them, the linkage jams in MuJoCo.
- Wheels are visual; the base moves as a planar x / y / yaw joint set (the real base has four
  steer+drive wheels, i.e. it can move in any direction; its API is not verified yet).
- Arm link masses / centres of mass / inertias: AgiBot's identification of this unit
  (`configs/robots/*_arm_dynamics.yaml`), not the public values (which predict ~15 % too little
  gravity torque against the robot's torque recordings; the identified ones fit at g = 9.81).
- Gravity compensation on the robot (the real controller compensates gravity in impedance mode),
  arm stiffness/damping from the measured joint impedance gains.
- Cameras at the measured intrinsics and the robot's factory-calibrated mounts (head color/depth,
  right wrist). Checked against the robot (2026-11-28): with the same joint angles, every link of
  the twin sits where the robot's own TF tree puts it (0.00 mm over 55 frames; the identified URDF
  on the robot has the same joint origins as the public model), and base_link is 40 mm above the
  floor as on the robot (wheel radius 71 mm, centres 30 mm above base_link).
"""

from __future__ import annotations

import hashlib
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Optional, Tuple
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from roplay.embodiment.profile import REPO_ROOT, EmbodimentProfile, ParallelGripperSpec, load_profile

MODEL_REPO = REPO_ROOT / "third_party" / "genie_sim_robot_model"
G2_SRC = MODEL_REPO / "robots" / "genie" / "g2"
OUT_ROOT = REPO_ROOT / "data" / "twin" / "g2"
# One build per MuJoCo version: venvs with different versions (the eyes venv runs 4.1.0, the main
# .venv and the Thor's brain-venv 4.0.1) each keep their own copy instead of rebuilding over each
# other's. The Thor needs the copy for its own version (docs/g2_robot.md).
OUT_DIR = OUT_ROOT / f"mj{mujoco.__version__}"
PKG = "package://genie_sim_robot_model/"

# Collision filtering: robot geoms touch objects, not each other or the floor.
ROBOT_CONTYPE, ROBOT_CONAFF = 2, 1
OBJECT_CONTYPE, OBJECT_CONAFF = 1, 3
OBJECT_SOLREF = (0.004, 1.0)  # scene objects: stiff contacts so grasps don't sink/creep
FLOOR_CONTYPE, FLOOR_CONAFF = 4, 1
COLLISION_GROUP = 3

# OmniPicker drive: torque on inner_joint1. The fingertip gap changes ~0.15 m per rad: ~6.7 N of squeeze
# per N*m (measured at the stall on the 12-05 grips: 4-8 N per N*m by finger pose). 3.75 N*m ~ 25 N, inside
# AgiBot's 30 N max; was 6 N*m (~40 N). Pad contact: mu 0.425, torsion 3 mm (was 1.5 / 20 mm). Both from the
# conservative edge of the contact region where the twin matches every real 12-05 cube grip (side25 lost,
# side50 and two top grips held: roplay.sim.calib.grip_grid, docs/research/landscape/grip_realism.md); robot
# day measures them (docs/robot_day_runbook.md section L).
GRIP_TORQUE_NM = 3.75
PAD_MU, PAD_TORSION, PAD_ROLL = 0.425, 0.003, 0.002
# The torso is a stiff geared joint chain. At kp 2000 the reaction from a 0.3 rad/s arm move
# tipped it ~0.012 rad (hands 1.2 cm lower) and it took ~3 s to come back.
TORSO_KP = 20000.0
TORSO_KV = 600.0
GRIP_KP = 100.0  # a 10 mm squeeze (~0.065 rad) saturates the torque
# Arm joints 1..7 (both arms): the twin's damping (N*m*s/rad) and Coulomb friction (N*m), fitted to
# the real arm's response on 2026-11-28 (scripts/analysis/arm_resp_1128.py: sine lag at 0.25 / 0.5 Hz,
# left and right agree). The vendor's impedance_kv in the profile is what the controller is set to;
# with the real arm's friction and actuator lag it behaves like these values in this model.
ARM_DAMPING_FIT = (25.5, 25.0, 24.0, 30.0, 18.0, 13.0, 12.0)
ARM_FRICTION_FIT = (0.51, 0.72, 0.36, 0.64, 0.21, 0.35, 0.18)
# The real arm's command -> joint response, per arm joint: (command dead time s, controller D term kv N*m*s/rad)
# that make this model replay the real arm's records closest (RMS of q). Opt-in (SimRobot.use_measured_arm_response:
# hardware twins of a bench), never the rehearsal twin's default. Fitted by scripts/analysis/arm_lag_fit.py --twin
# (docs/research/arm_lag_fit.md) on arm_resp_1128 (every arm joint, +-0.04 rad sines at 0.25 / 0.5 Hz and a
# 0.03 rad step, up to 0.30-0.35 rad/s) and checked on the held-out 11-30 joint-7 records (+-0.06 rad). The real
# arm is a ~15-45 ms dead time + a less damped joint (5-18 % step overshoot); ARM_DAMPING_FIT alone matched the
# low-speed lag with a pure first-order response. Measured ONLY at small amplitude and <= 0.35 rad/s.
# Twin RMS vs the real record (mrad), ARM_DAMPING_FIT alone -> this: right 0.56->0.44, 1.07->0.57, 0.89->0.26,
# 1.45->1.08, 0.97->0.39, 2.22->1.68, 1.36->0.83 (held-out 11-30: 1.55-1.62 -> 0.94-1.08); left 0.69->0.58,
# 1.15->0.71, 0.92->0.41, 1.26->0.71, 1.20->0.76, 1.93->1.31, 1.96->1.51. The wrists (5-7) land at kv 2-3 with
# 45-60 ms of delay (l6 at the search's 60 ms edge): a light-damped wrist, fitted at small amplitude only.
ARM_RESPONSE_MEASURED = {
    "idx61_arm_r_joint1": (0.015, 20.5), "idx62_arm_r_joint2": (0.035, 12.0), "idx63_arm_r_joint3": (0.030, 12.0),
    "idx64_arm_r_joint4": (0.035, 15.0), "idx65_arm_r_joint5": (0.050, 3.0), "idx66_arm_r_joint6": (0.055, 3.0),
    "idx67_arm_r_joint7": (0.045, 3.0),
    "idx21_arm_l_joint1": (0.010, 20.5), "idx22_arm_l_joint2": (0.015, 18.0), "idx23_arm_l_joint3": (0.030, 12.0),
    "idx24_arm_l_joint4": (0.040, 8.0), "idx25_arm_l_joint5": (0.055, 3.0), "idx26_arm_l_joint6": (0.060, 2.0),
    "idx27_arm_l_joint7": (0.055, 3.0),
}
TCP_BACK_FROM_TIP = 0.015  # grasp point: 1.5 cm behind the closed fingertips
# The real torso's and head's command -> joint response, per joint: (command dead time s, None: the D term as built), as
# ARM_RESPONSE_MEASURED; opt-in for hardware twins (SimRobot.use_measured_body_response), never the rehearsal twin's
# default. Torso: the vendor's own waist model gives control_delay 0.15 s
# (~/app/bin/motion-control/configuration/robot/G2_t2v2_crs/model/waist.yaml), and the 12-12 waist probes on our robot
# (/data/roplay/waist_servo_probe/20261212_0159*.json: joints 3, 4, 5, 0.05 rad out and back at 0.047 rad/s) are a
# pure dead time of 0.13 / 0.12 / 0.155 s (RMS 0.27-0.64 mrad left; scripts/analysis/body_probe_fit.py): the 0.15 s
# delay. Head: the 12-12 head probe (/data/roplay/head_servo_probe/20261212_013648.json, joint 1) is a dead time of
# 0.105 s (RMS 0.25 mrad); joints 2 and 3 take joint 1's (the same drive and command)
BODY_DELAY_VENDOR_S = 0.15
HEAD_DELAY_PROBE_S = 0.105
BODY_RESPONSE_MEASURED = {
    **{f"idx0{i}_body_joint{i}": (BODY_DELAY_VENDOR_S, None) for i in range(1, 6)},
    **{f"idx1{i}_head_joint{i}": (HEAD_DELAY_PROBE_S, None) for i in range(1, 4)},
}


class DamperFeedforward:
    """The servo's velocity feedforward for every commanded joint whose damping is a passive joint damper (the torso's
    TORSO_KV, the head's 80; `joints`: the robot's, the profile's): each physics step it applies the damper's force at the joint's COMMANDED velocity,
    d x qdot_cmd (qfrc_applied), so the damper acts on the error's velocity, d (qdot_cmd - qdot), as a servo's D term
    does. Holding still (no new command) it is the passive damper, exactly. Moving, it no longer brakes the joint:
    alone, a damper d against a motor limited to F capped the joint at F / d (the torso 50 / 600 = 0.083 rad/s, the
    head 50 / 80 = 0.63, 12-12), far under what the vendor's own motions run (torso 0.53 in its gestures and 1.1 in its
    dances, head 0.85 / 1.27; its model files rate them 1.21 and 2.5). The damper stays a joint damper -- integrated
    implicitly, with no force limit -- because the torso holds the whole upper body through a base move with it (59
    kg m^2 at idx01, far more than its 50 N*m motor carries). The commanded velocity is the position command's own rate
    of change (one servo period after a hold), 0 once no new command has come for STALE_PERIODS servo periods. Call
    `update(t)` before every physics step of a model built here (SimRobot does)."""

    STALE_PERIODS = 1.5  # a command older than this many servo periods: the joint is held

    def __init__(self, m: mujoco.MjModel, d: mujoco.MjData, period_s: float, joints):
        self.d, self.period = d, float(period_s)
        self.stale = self.STALE_PERIODS * self.period
        self.rows = self.select(m, joints)
        self.last = {i: (float(d.ctrl[i]), None) for i, _, _ in self.rows}  # actuator -> (command, time it changed)

    @staticmethod
    def select(m: mujoco.MjModel, joints) -> list:
        """[(position actuator, dof, damping)] of the `joints` fed forward: each with a passive damper and a position
        servo of its own name on it (the robot's own joints only: not the base's, nor the fingers' linkage)."""
        rows = []
        for i in range(m.nu):
            name = m.actuator(i).name
            if name not in joints:
                continue
            try:
                jid = m.joint(name).id
            except KeyError:
                continue
            dof = int(m.jnt_dofadr[jid])
            if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT and int(m.actuator_trnid[i, 0]) == jid \
                    and float(m.dof_damping[dof]) > 0.0 and m.actuator_biasprm[i, 1] != 0.0:  # (a position servo)
                rows.append((i, dof, float(m.dof_damping[dof])))
        return rows

    def update(self, t: float) -> None:
        for i, dof, damp in self.rows:
            q, t0 = self.last[i]
            now = float(self.d.ctrl[i])
            fresh = t0 is not None and 0.0 < t - t0 <= self.stale
            if now != q:
                self.d.qfrc_applied[dof] = damp * (now - q) / ((t - t0) if fresh else self.period)
                self.last[i] = (now, t)
            elif not fresh:
                self.d.qfrc_applied[dof] = 0.0

LINKAGE_JOINT = re.compile(r"gripper_[lr]_(inner|outer)_joint\d+$")


def _side_of(ee_joint: str) -> str:
    return "l" if "_l_" in ee_joint else "r"


def expand_xacro(work: Path, variant: str = "g2_crs_omnipicker") -> Path:
    """xacro -> URDF without ROS: point $(find ...) at a local copy."""
    if not G2_SRC.exists():
        raise FileNotFoundError(
            f"{G2_SRC} missing -- git clone --depth 1 "
            "https://github.com/AgibotTech/genie_sim_robot_model third_party/genie_sim_robot_model"
        )
    x = work / "xacro_src"
    if x.exists():
        shutil.rmtree(x)
    shutil.copytree(G2_SRC / "xacro", x / "xacro")
    shutil.copy(G2_SRC / f"{variant}.urdf.xacro", x)
    for f in x.rglob("*.xacro"):
        f.write_text(f.read_text().replace("$(find genie_sim_robot_model)/robots/genie/g2/", f"{x}/"))
    out = work / f"{variant}.urdf"
    xacro_bin = Path(sys.executable).with_name("xacro")
    subprocess.run([str(xacro_bin), str(x / f"{variant}.urdf.xacro"), "-o", str(out)], check=True)
    return out


def _convert_mesh(src: Path, dst: Path) -> None:
    import trimesh

    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return
    if src.suffix.lower() == ".dae":
        trimesh.load(src, force="mesh").export(dst)
    else:
        shutil.copy(src, dst)


def _physical_inertia(T: np.ndarray) -> np.ndarray:
    """Smallest change that makes an inertia tensor physical (principal moments A + B >= C):
    identified inertias are fitted numbers and one (right link 2) breaks that by a little."""
    w, V = np.linalg.eigh(T)
    w = np.maximum(w, 1e-7)
    short = w[2] * 1.001 - w[0] - w[1]  # w sorted: only the largest can exceed the other two
    if short > 0:  # (0.1 % margin: the saved model rounds the numbers)
        w[:2] += short / 2
    return V @ np.diag(w) @ V.T


def patch_urdf(urdf_in: Path, profile: EmbodimentProfile, out_dir: Path) -> Path:
    tree = ET.parse(urdf_in)
    robot = tree.getroot()

    # 1. wheels are visual; the base moves through planar joints added later
    for j in robot.findall("joint"):
        if "wheel" in j.get("name", ""):
            j.set("type", "fixed")

    # 2. limits come from our robot, not the public model
    for j in robot.findall("joint"):
        name = j.get("name")
        if name in profile.joints:
            lo, hi = profile.joints[name]
            lim = j.find("limit")
            lim.set("lower", repr(lo))
            lim.set("upper", repr(hi))

    # 3. arm links: this robot's identified masses / centres of mass / inertias (the public ones
    # predict ~15 % too little gravity torque against the robot's own torque recordings)
    if profile.urdf.arm_dynamics:
        import yaml

        dyn = yaml.safe_load(open(REPO_ROOT / profile.urdf.arm_dynamics))
        links = {link.get("name"): link for link in robot.findall("link")}
        for side, s in (("left", "l"), ("right", "r")):
            for i in range(1, 8):
                p = dyn[side][f"link{i}"]
                inert = links[f"arm_{s}_link{i}"].find("inertial")
                o, iz = p["origin"], p["inertia"]
                inert.find("origin").attrib.update(xyz=f"{o['x']!r} {o['y']!r} {o['z']!r}", rpy="0 0 0")
                inert.find("mass").set("value", repr(p["mass"]))
                T = _physical_inertia(np.array([[iz["xx"], iz["xy"], iz["xz"]],
                                                [iz["xy"], iz["yy"], iz["yz"]],
                                                [iz["xz"], iz["yz"], iz["zz"]]]))
                inert.find("inertia").attrib.update(ixx=repr(float(T[0, 0])), ixy=repr(float(T[0, 1])), ixz=repr(float(T[0, 2])),
                                                    iyy=repr(float(T[1, 1])), iyz=repr(float(T[1, 2])), izz=repr(float(T[2, 2])))

    # 4. meshes: local copies, .dae -> .obj
    for mesh in robot.iter("mesh"):
        fn = mesh.get("filename")
        rel = fn.replace(PKG, "")
        src = MODEL_REPO / rel
        rel_out = Path("meshes") / Path(rel).relative_to("robots/genie/g2/meshes")
        if src.suffix.lower() == ".dae":
            rel_out = rel_out.with_suffix(".obj")
        _convert_mesh(src, out_dir / rel_out)
        mesh.set("filename", str(rel_out))

    mj = ET.Element("mujoco")
    ET.SubElement(mj, "compiler", strippath="false", discardvisual="false",
                  balanceinertia="true", fusestatic="false")
    robot.insert(0, mj)
    out = out_dir / "g2.urdf"
    tree.write(out)
    return out


def _add_fingertip_sites(spec: mujoco.MjSpec, s: str, ee_name: str) -> None:
    """Sites on the inside face of each fingertip (closed pose), and the TCP between them."""
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    base = d.body(f"gripper_{s}_base_link")
    Rb = base.xmat.reshape(3, 3)
    tips = {}
    for side, sign in (("inner", 1), ("outer", -1)):  # inner finger sits at -y, its face points +y
        body = d.body(f"gripper_{s}_{side}_link4")
        pts = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == body.id and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[g] == 1:
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                pts.append(d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T)
        p = (np.vstack(pts) - base.xpos) @ Rb  # base frame
        zt = p[:, 2].max()
        tip = p[p[:, 2] > zt - 0.010]
        face = tip[np.abs(tip[:, 1] - (tip[:, 1].max() if sign > 0 else tip[:, 1].min())) < 0.002]
        pt_base = np.array([face[:, 0].mean(), face[:, 1].mean(), zt - 0.005])
        tips[side] = pt_base
        Rl = body.xmat.reshape(3, 3)
        site = spec.body(f"gripper_{s}_{side}_link4").add_site()
        site.name = f"gripper_{s}_tip_{side}_site"
        site.pos = Rl.T @ (base.xpos + Rb @ pt_base - body.xpos)
    tcp = spec.body(f"gripper_{s}_base_link").add_site()
    tcp.name = f"{ee_name}_tcp"
    mid = (tips["inner"] + tips["outer"]) / 2
    tcp.pos = [mid[0], mid[1], mid[2] + 0.005 - TCP_BACK_FROM_TIP]


def _quat_wxyz(q_xyzw):
    x, y, z, w = q_xyzw
    return np.array([w, x, y, z])


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def _add_camera(body, name, pos, quat_cv_wxyz, spec_cam):
    """Camera from an OpenCV-convention mount (+z forward, +y down) with exact pixel intrinsics."""
    cam = body.add_camera()
    cam.name = name
    cam.pos = pos
    # MuJoCo cameras look along -z with +y up: rotate the optical frame 180 deg about x.
    cam.quat = _quat_mul(quat_cv_wxyz, np.array([0.0, 1.0, 0.0, 0.0]))
    w, h = spec_cam.size
    fx, fy, cx, cy = spec_cam.intrinsics
    cam.resolution = [w, h]
    cam.sensor_size = [w * 1e-6, h * 1e-6]  # 1 um pixels; only the ratios matter
    cam.focal_pixel = [fx, fy]
    # MuJoCo's principal point is an offset from the image centre with both axes flipped vs
    # OpenCV pixels (checked by ray-casting rendered depth: this gives exactly cx, cy).
    # (-0.5: OpenCV puts pixel centres on integers, MuJoCo at +0.5)
    cam.principal_pixel = [w / 2 - cx - 0.5, h / 2 - cy - 0.5]
    return cam


def build_spec(profile: EmbodimentProfile, urdf: Path) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(urdf))
    spec.modelname = profile.embodiment_id
    spec.option.timestep = 0.002
    # Grasps creep with MuJoCo's default pyramidal friction cone; elliptic + high impratio holds.
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    # The OmniPicker's fingertips fan out slightly, so a squeezed object is pushed out along the
    # fingers; soft contacts let it creep ~1 mm/s. The no-slip pass stops that (cheap here).
    spec.option.noslip_iterations = 10

    for g in spec.geoms:
        if g.contype or g.conaffinity:  # collision geoms; URDF visuals come in as 0/0, group 1
            g.contype, g.conaffinity = ROBOT_CONTYPE, ROBOT_CONAFF
            g.group = COLLISION_GROUP  # hidden in the viewer by default (toggle with '3')
    for b in spec.bodies:
        if b.name != "world":
            b.gravcomp = 1.0

    # --- joint impedance -> position actuators ---------------------------------
    kp_of, kv_of = {}, {}
    for arm in profile.arms.values():
        for j, kp, kv in zip(arm.joints, arm.impedance_kp or [], arm.impedance_kv or [], strict=False):
            kp_of[j], kv_of[j] = kp, kv
    torso = set(profile.groups.get("body", []))
    arm_idx = {j: i for arm in profile.arms.values() for i, j in enumerate(arm.joints)}
    for name in profile.joints:
        j = spec.joint(name)
        j.damping = [kv_of.get(name, TORSO_KV if name in torso else 80.0), 0, 0]
        kv = 0.0
        if name in arm_idx:
            # The arm's damping is the joint controller's D term, tau = kp (q_cmd - q) - kv qdot,
            # and the motor's torque limit caps that sum. As a passive joint damper the limit capped
            # only kp (q_cmd - q) and kv qdot came on top, so joints 3-7 topped out at 1-1.5 rad/s
            # (wrist: 18 N*m / kv 18 = 1 rad/s; found by the ping pong session). Below the limit the
            # two are the same motion, so the 11-28 fit holds (arm_resp_1128 replay unchanged).
            kv = ARM_DAMPING_FIT[arm_idx[name]]
            j.damping = [0.0, 0, 0]
            j.frictionloss = ARM_FRICTION_FIT[arm_idx[name]]
        j.armature = 0.05
        act = spec.add_actuator()
        act.name = name
        act.target = name
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        kp = kp_of.get(name, TORSO_KP if name in torso else 2000.0)  # vendor gains not measured
        act.set_to_position(kp=kp, kv=kv)
        act.ctrlrange = list(profile.safe_range(name))
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE

    # --- OmniPicker: the official linkage, driven by the robot's own command -------
    # The URDF couples every finger link to inner_joint1 with <mimic> tags, which MuJoCo imports as
    # joint equalities. inner_joint1 then IS the robot's gripper command (0 closed .. -0.785 open). Fingertip gap in this model: ~154 mm/rad, our ruler:
    # 150 mm/rad (30/60/90 mm at -0.2/-0.4/-0.6; the model gives 31/62/91).
    for ee_name, ee in profile.end_effectors.items():
        if not isinstance(ee, ParallelGripperSpec):
            continue
        s = _side_of(ee.joint)
        driver = spec.joint(ee.joint)
        lo, hi = sorted((ee.open_command, ee.closed_command))
        driver.range = [lo, hi]
        for eq in spec.equalities:
            if eq.type == mujoco.mjtEq.mjEQ_JOINT and eq.name2 == ee.joint:
                eq.solref = [0.004, 1.0]  # stiff: the fingers don't bend under grip
        for j in spec.joints:
            if LINKAGE_JOINT.search(j.name) and f"gripper_{s}_" in j.name:
                j.damping = [0.2, 0, 0]
                j.armature = 0.002
                j.limited = mujoco.mjtLimited.mjLIMITED_FALSE if j.name != ee.joint else mujoco.mjtLimited.mjLIMITED_TRUE
        for side in ("inner", "outer"):  # rubber finger pads
            for g in spec.body(f"gripper_{s}_{side}_link4").geoms:
                if g.contype:
                    g.friction = [PAD_MU, PAD_TORSION, PAD_ROLL]
                    g.condim = 4
                    g.solref = list(OBJECT_SOLREF)
        act = spec.add_actuator()
        act.name = act.target = ee.joint
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.set_to_position(kp=GRIP_KP)
        act.ctrlrange = [lo, hi]
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.forcerange = [-GRIP_TORQUE_NM, GRIP_TORQUE_NM]
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        _add_fingertip_sites(spec, s, ee_name)

    # --- planar base -------------------------------------------------------------
    root = spec.body("base_link")
    root.gravcomp = 0.0
    for name, typ, axis in (("base_x", mujoco.mjtJoint.mjJNT_SLIDE, [1, 0, 0]),
                            ("base_y", mujoco.mjtJoint.mjJNT_SLIDE, [0, 1, 0]),
                            ("base_yaw", mujoco.mjtJoint.mjJNT_HINGE, [0, 0, 1])):
        jt = root.add_joint()
        jt.name, jt.type, jt.axis = name, typ, axis
        jt.damping = [2000.0, 0, 0]
        act = spec.add_actuator()
        act.name, act.target, act.trntype = name, name, mujoco.mjtTrn.mjTRN_JOINT
        act.set_to_position(kp=20000.0)

    # --- cameras ---------------------------------------------------------------------
    # every profile camera with a known mount; a camera mounted on another camera (head depth on
    # head color) is placed through it, on the same link
    for name, cam in profile.cameras.items():
        chain, link = [cam.mount], cam.mount.parent
        while link in profile.cameras:
            chain.append(profile.cameras[link].mount)
            link = profile.cameras[link].mount.parent
        if any(mt.q is None for mt in chain):
            continue  # rotation not known: leave it out
        R, pos = np.eye(3), np.zeros(3)
        for mt in reversed(chain):  # link -> ... -> this camera
            r = np.zeros(9)
            mujoco.mju_quat2Mat(r, _quat_wxyz(mt.q))
            pos = pos + R @ np.array(mt.t)
            R = R @ r.reshape(3, 3)
        q_cv = np.zeros(4)
        mujoco.mju_mat2Quat(q_cv, R.reshape(-1))
        _add_camera(spec.body(link), name, pos, q_cv, cam)

    # base height so the wheels touch z = 0
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    zmin = min(_geom_bottom_z(m, d, g) for g in range(m.ngeom))
    root.pos = [0, 0, -zmin]
    return spec


def fingertip_gap(m: mujoco.MjModel, d: mujoco.MjData, side: str) -> float:
    """Distance between the fingertip faces, across the gripper (its y axis), in metres."""
    R = d.body(f"gripper_{side}_base_link").xmat.reshape(3, 3)
    delta = d.site(f"gripper_{side}_tip_outer_site").xpos - d.site(f"gripper_{side}_tip_inner_site").xpos
    return float((R.T @ delta)[1])


def _geom_bottom_z(m, d, g) -> float:
    """Lowest world z of a geom: its vertices for a mesh (a rotated mesh's bounding box reaches
    lower than the mesh -- the wheels' did by 27 mm), else its bounding box."""
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        return float((d.geom_xpos[g][2] + v @ d.geom_xmat[g].reshape(3, 3)[2]).min())
    aabb = m.geom_aabb[g]  # centre[3], half-size[3] in the geom frame
    R = d.geom_xmat[g].reshape(3, 3)
    centre = d.geom_xpos[g] + R @ aabb[:3]
    return float(centre[2] - (np.abs(R) @ aabb[3:])[2])


def build(profile_name: str = "agibot_g2_omnipicker", out_dir: Path = OUT_DIR) -> Path:
    profile = load_profile(profile_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    urdf = patch_urdf(expand_xacro(out_dir), profile, out_dir)
    spec = build_spec(profile, urdf)
    spec.meshdir = str(out_dir)
    xml = out_dir / "g2.xml"
    tmp = xml.with_suffix(".xml.tmp")
    tmp.write_text(spec.to_xml())
    tmp.replace(xml)
    (out_dir / "g2.xml.source").write_text(source_hash(profile_name) + "\n")
    return xml


def source_hash(profile_name: str = "agibot_g2_omnipicker") -> str:
    """Hash of everything build() reads that lives in this repo, plus the MuJoCo version. The built
    g2.xml is gitignored and load_model() reuses it, so it carries this hash (g2.xml.source) and is
    rebuilt when it no longer matches: no checkout runs a model older than its code."""
    h = hashlib.sha256(mujoco.__version__.encode())
    files = [Path(__file__), REPO_ROOT / "roplay" / "embodiment" / "profile.py"]
    files += sorted((REPO_ROOT / "configs" / "robots").glob(f"{profile_name}*.yaml"))
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def _stale(out_dir: Path) -> bool:
    stamp = out_dir / "g2.xml.source"
    return not (out_dir / "g2.xml").exists() or not stamp.exists() or stamp.read_text().strip() != source_hash()


def ensure_built(out_dir: Path = OUT_DIR) -> Path:
    """Build g2.xml if it is missing or was built from other code / config (see source_hash).
    ROPLAY_TWIN_STALE_OK=1 keeps an existing stale file (with a warning) where a rebuild can't run."""
    xml = out_dir / "g2.xml"
    if not _stale(out_dir):
        return xml
    out_dir.mkdir(parents=True, exist_ok=True)
    import fcntl

    with open(out_dir / ".build.lock", "w") as lock:  # parallel workers: one builds, the rest wait
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not _stale(out_dir):
            return xml
        try:
            print(f"[g2_model] {xml} missing or built from other code/config: rebuilding", file=sys.stderr)
            return build(out_dir=out_dir)
        except Exception as e:
            if xml.exists() and os.environ.get("ROPLAY_TWIN_STALE_OK") == "1":
                print(f"[g2_model] WARNING: rebuild failed ({e}); using the stale {xml}", file=sys.stderr)
                return xml
            raise RuntimeError(
                f"{xml} is out of date with roplay/sim/g2_model.py or configs/robots and the rebuild failed "
                f"({e}). Rebuild on this host (python -m roplay.sim.g2_model), copy a fresh g2.xml + "
                f"g2.xml.source from a checkout at the same commit, or set ROPLAY_TWIN_STALE_OK=1."
            ) from e


@dataclass(frozen=True)
class GripContact:
    """The OmniPicker's contact and drive as the twin models them. The defaults are the built model's
    (since 12-05: fitted to the real 12-05 grips, see GRIP_TORQUE_NM); Track C (roplay/sim/calib) fits other values to the robot's logged grasps and
    tries them through use_grip_contact() without changing the built model."""
    pad_mesh: str = "hull"  # "hull": the vendor's one convex hull per fingertip; "cad": CoACD parts of the CAD mesh
    pad_mu: float = PAD_MU  # sliding friction of the fingertip pads (the rubber's ceiling: grip_mu)
    pad_torsion: float = PAD_TORSION  # m
    pad_roll: float = PAD_ROLL
    pad_solref: Tuple[float, float] = OBJECT_SOLREF  # (time constant s, damping ratio): larger = softer pads
    pad_solimp: Optional[Tuple[float, float, float]] = None  # None: MuJoCo's default
    pad_priority: int = 0  # 0: MuJoCo takes the larger of pad / item friction; 1: the pad's own value
    grip_torque_nm: float = GRIP_TORQUE_NM
    grip_kp: float = GRIP_KP
    finger_solref: Tuple[float, float] = (0.004, 1.0)  # the linkage couplings: larger = the fingers flex
    grip_damping: Optional[float] = None  # N*m*s/rad on the driven joint; top closing speed ~ torque / this
    # Fingertip compliance: a sprung hinge at each fingertip's knuckle (link3 -> link4, the axis the
    # fingers close about), so the tips can splay under the squeeze. None: rigid tips (as built).
    tip_stiffness: Optional[float] = None  # N*m/rad
    tip_damping: float = 0.05  # N*m*s/rad
    tip_range: float = 0.35  # rad either way
    tip_rest: float = 0.0  # rad: the tips' resting angle about the knuckle vs the CAD (+ = splayed apart)
    # Solver options (whole model). None: as built (elliptic cone, impratio 10, noslip_iterations 10).
    noslip_iterations: Optional[int] = None  # 0: no no-slip pass (squeezed items can creep)
    impratio: Optional[float] = None  # frictional-to-normal impedance ratio (MuJoCo's default 1)
    cone: Optional[str] = None  # "elliptic" | "pyramidal"
    # Pad x item contact pairs (add_grip_pairs): the grip's friction is grip_mu(item's own friction).
    # False: MuJoCo's own mixing (the larger of pad / item mu, or the pads' with pad_priority 1).
    item_pairs: bool = True


DEFAULT_GRIP = GripContact()
_grip: Optional[GripContact] = None


@contextmanager
def use_grip_contact(gc: Optional[GripContact]):
    """Every load_model() inside the block gets these gripper contact settings."""
    global _grip
    prev, _grip = _grip, gc
    try:
        yield
    finally:
        _grip = prev


def apply_grip_contact(spec: mujoco.MjSpec, gc: GripContact, out_dir: Path = OUT_DIR) -> None:
    if gc.noslip_iterations is not None:
        spec.option.noslip_iterations = gc.noslip_iterations
    if gc.impratio is not None:
        spec.option.impratio = gc.impratio
    if gc.cone is not None:
        spec.option.cone = {"elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC,
                            "pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL}[gc.cone]
    for s in ("l", "r"):
        for side in ("inner", "outer"):
            body = spec.body(f"gripper_{s}_{side}_link4")
            if body is None:
                continue
            if gc.tip_stiffness is not None:
                knuckle = body.joints[0]
                j = body.add_joint()
                j.name = f"gripper_{s}_{side}_tip_flex"
                j.type = mujoco.mjtJoint.mjJNT_HINGE
                j.pos, j.axis = list(knuckle.pos), list(knuckle.axis)
                j.stiffness = [gc.tip_stiffness, 0, 0]
                j.springref = gc.tip_rest * (1 if side == "inner" else -1)
                j.damping = [gc.tip_damping, 0, 0]
                j.armature = 1e-4
                j.range = [-gc.tip_range, gc.tip_range]
                j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
            pads = [g for g in body.geoms if g.contype]
            if gc.pad_mesh == "cad":
                from roplay.sim.calib.pads import pad_parts

                proto = pads[0]
                ct, ca, grp = proto.contype, proto.conaffinity, proto.group
                for g in pads:
                    spec.delete(g)
                pads = []
                for k, p in enumerate(pad_parts(out_dir)[f"{side}_link4"]):
                    mname = f"pad_{side}_{k:02d}"
                    if spec.mesh(mname) is None:
                        mesh = spec.add_mesh()
                        mesh.name, mesh.file = mname, str(p)
                    g = body.add_geom()
                    g.name, g.type, g.meshname = f"gripper_{s}_{side}_pad{k:02d}", mujoco.mjtGeom.mjGEOM_MESH, mname
                    g.contype, g.conaffinity, g.group, g.density = ct, ca, grp, 0.0
                    pads.append(g)
            for g in pads:
                g.friction = [gc.pad_mu, gc.pad_torsion, gc.pad_roll]
                g.condim = 4
                g.solref = list(gc.pad_solref)
                if gc.pad_solimp is not None:
                    g.solimp = list(gc.pad_solimp) + [0.5, 2.0]
                g.priority = gc.pad_priority
    drivers = set()
    for a in spec.actuators:
        if LINKAGE_JOINT.search(a.target or "") and "gripper_" in a.target:
            drivers.add(a.target)
            a.set_to_position(kp=gc.grip_kp)
            a.forcerange = [-gc.grip_torque_nm, gc.grip_torque_nm]
    for eq in spec.equalities:
        if eq.type == mujoco.mjtEq.mjEQ_JOINT and eq.name2 in drivers:
            eq.solref = list(gc.finger_solref)
    if gc.grip_damping is not None:
        for name in drivers:
            spec.joint(name).damping = [gc.grip_damping, 0, 0]


def current_grip() -> GripContact:
    """The gripper contact load_model() applies now (use_grip_contact's, else the default)."""
    return _grip if _grip is not None else DEFAULT_GRIP


def grip_mu(item_mu: Optional[float], gc: Optional[GripContact] = None) -> float:
    """Sliding friction between the finger pads and an item whose own friction is `item_mu` (the eyes'
    band, fail-safe low end in a rehearsal): the item's, never above the pads' (`pad_mu`, the rubber's
    ceiling). None (no item value): the pads' own."""
    gc = gc or current_grip()
    return float(gc.pad_mu if item_mu is None else min(gc.pad_mu, item_mu))


def add_grip_pairs(spec: mujoco.MjSpec, items: dict, gc: Optional[GripContact] = None) -> int:
    """Make each item's own friction reach the grip. MuJoCo mixes two geoms' friction by priority, else
    by taking the larger, so with the pads at mu 1.5 every item was gripped at 1.5 whatever its band
    said. Here every finger pad x item geom gets an explicit contact pair (pad-item friction
    `grip_mu(item mu)`, the pads' torsion / roll / solref / solimp, condim 4) and the dynamic contacts
    between the fingertip links and the item are excluded (explicit pairs are not). items: {item body
    name: its friction}. Returns the number of pairs (0 when gc.item_pairs is off)."""
    gc = gc or current_grip()
    if not gc.item_pairs or not items:
        return 0
    pads = []  # (fingertip body name, pad geom)
    for s in ("l", "r"):
        for side in ("inner", "outer"):
            body = spec.body(f"gripper_{s}_{side}_link4")
            if body is None:
                continue
            for k, g in enumerate(body.geoms):
                if g.contype or g.conaffinity:
                    if not g.name:
                        g.name = f"gripper_{s}_{side}_pad{k:02d}"
                    pads.append((body.name, g))
    n = 0
    for name, mu_item in items.items():
        body = spec.body(name)
        if body is None:
            continue
        geoms = []
        stack = [body]
        while stack:  # the item's geoms, its child bodies' too
            b = stack.pop()
            for k, g in enumerate(b.geoms):
                if g.contype or g.conaffinity:
                    if not g.name:
                        g.name = f"{b.name}_collide{k:02d}"
                    geoms.append(g)
            stack.extend(b.bodies)
        if not geoms:
            continue
        mu = grip_mu(mu_item, gc)
        for pad_body in sorted({pb for pb, _ in pads}):
            ex = spec.add_exclude()
            ex.bodyname1, ex.bodyname2 = pad_body, name
        for _, pg in pads:
            for ig in geoms:
                p = spec.add_pair()
                p.geomname1, p.geomname2 = pg.name, ig.name
                p.condim = 4
                p.friction = [mu, mu, gc.pad_torsion, gc.pad_roll, gc.pad_roll]
                p.solref = list(gc.pad_solref)
                if gc.pad_solimp is not None:
                    p.solimp = list(gc.pad_solimp) + [0.5, 2.0]
                n += 1
    return n


def load_model(out_dir: Path = OUT_DIR) -> mujoco.MjSpec:
    """MjSpec of the built robot (build() first), with use_grip_contact()'s settings if any."""
    xml = ensure_built(out_dir)
    spec = mujoco.MjSpec.from_file(str(xml))
    spec.meshdir = str(out_dir)  # the file holds the folder it was built in; the copy may live elsewhere (the Thor)
    if _grip is not None and _grip != DEFAULT_GRIP:
        apply_grip_contact(spec, _grip, out_dir)
    return spec


if __name__ == "__main__":
    print(build())
