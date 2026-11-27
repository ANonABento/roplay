"""Build the MuJoCo model of our AgiBot G2 + OmniPicker from the public xacro and our profile.

    python -m roplay.sim.g2_model            # writes data/twin/g2/g2.xml (+ meshes)

Sources and what we change:
- Geometry, masses, joint axes: AgibotTech/genie_sim_robot_model (`crs` arm, OmniPicker), cloned to
  third_party/. Arm and body limits match our robot exactly; the head limits in the public model are
  narrower than what our robot reports, so every limit is overwritten from the profile.
- OmniPicker: the public linkage (closed loop + mimic joints, which MuJoCo's URDF import drops)
  only opens ~85 mm. Ours opens 120 mm, linear at 150 mm/rad. We replace the linkage with two
  sliding pads at the measured fingertip location (10.0-15.3 cm past the gripper base) driven by one
  actuator; the robot command (rad) maps to pad gap through the profile.
- Wheels are visual; the base moves as a planar x / y / yaw joint set (the real base has four
  steer+drive wheels, i.e. it can move in any direction; its API is not verified yet).
- Gravity compensation on the robot (the real controller compensates gravity in impedance mode),
  arm stiffness/damping from the measured joint impedance gains.
- Head color/depth cameras at the measured mounts and intrinsics. The wrist camera is left out until
  its rotation is measured.
"""

from __future__ import annotations

import re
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
OUT_DIR = REPO_ROOT / "data" / "twin" / "g2"
PKG = "package://genie_sim_robot_model/"

# Collision filtering: robot geoms touch objects, not each other or the floor.
ROBOT_CONTYPE, ROBOT_CONAFF = 2, 1
OBJECT_CONTYPE, OBJECT_CONAFF = 1, 3
OBJECT_SOLREF = (0.004, 1.0)  # scene objects: stiff contacts so grasps don't sink/creep
FLOOR_CONTYPE, FLOOR_CONAFF = 4, 1
COLLISION_GROUP = 3

# OmniPicker pad geometry, gripper-base frame (+z = approach, fingers move along y).
PAD_Z_MIN, PAD_Z_MAX = 0.1004, 0.1531  # measured from the public mesh at closed
PAD_HALF_X, PAD_HALF_Y = 0.013, 0.004
PAD_MASS = 0.05
FINGER_Z0 = 0.075  # visual finger starts inside the gripper base mesh
GRIP_FORCE_N = 40.0  # placeholder until the grip calibration (closing effort on a cup)

LINKAGE = re.compile(r"gripper_[lr]_(inner|outer)_link\d+$")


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


def patch_urdf(urdf_in: Path, profile: EmbodimentProfile, out_dir: Path) -> Path:
    tree = ET.parse(urdf_in)
    robot = tree.getroot()

    # 1. drop the OmniPicker linkage (replaced by sliding pads in the MJCF step)
    for link in [l for l in robot.findall("link") if LINKAGE.search(l.get("name", ""))]:
        robot.remove(link)
    for j in [j for j in robot.findall("joint") if LINKAGE.search(j.find("child").get("link"))]:
        robot.remove(j)

    # 2. wheels are visual; the base moves through planar joints added later
    for j in robot.findall("joint"):
        if "wheel" in j.get("name", ""):
            j.set("type", "fixed")

    # 3. limits come from our robot, not the public model
    for j in robot.findall("joint"):
        name = j.get("name")
        if name in profile.joints:
            lo, hi = profile.joints[name]
            lim = j.find("limit")
            lim.set("lower", repr(lo))
            lim.set("upper", repr(hi))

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
    # MuJoCo's principal point is an offset from the image centre, +y up.
    cam.principal_pixel = [cx - w / 2, -(cy - h / 2)]
    return cam


def build_spec(profile: EmbodimentProfile, urdf: Path) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(urdf))
    spec.modelname = profile.embodiment_id
    spec.option.timestep = 0.002
    # Grasps creep with MuJoCo's default pyramidal friction cone; elliptic + high impratio holds.
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0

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
    for name in profile.joints:
        j = spec.joint(name)
        j.damping = [kv_of.get(name, 80.0), 0, 0]
        j.armature = 0.05
        act = spec.add_actuator()
        act.name = name
        act.target = name
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        kp = kp_of.get(name, 2000.0)  # body/head: stiff (vendor gains not measured)
        act.set_to_position(kp=kp)
        act.ctrlrange = list(profile.safe_range(name))
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE

    # --- OmniPicker as two sliding pads ---------------------------------------
    pad_z = (PAD_Z_MIN + PAD_Z_MAX) / 2
    pad_half_z = (PAD_Z_MAX - PAD_Z_MIN) / 2
    for ee_name, ee in profile.end_effectors.items():
        if not isinstance(ee, ParallelGripperSpec):
            continue
        s = _side_of(ee.joint)
        base = spec.body(f"gripper_{s}_base_link")
        half_max = ee.max_width_m / 2
        joints = []
        for k, sign in (("a", -1.0), ("b", 1.0)):
            pad = base.add_body()
            pad.name = f"gripper_{s}_pad_{k}"
            pad.gravcomp = 1.0
            jt = pad.add_joint()
            jt.name = ee.joint if k == "a" else f"{ee.joint}_mirror"
            jt.type = mujoco.mjtJoint.mjJNT_SLIDE
            jt.axis = [0, sign, 0]
            jt.range = [0.0, half_max]
            jt.limited = mujoco.mjtLimited.mjLIMITED_TRUE
            jt.damping = [20.0, 0, 0]
            jt.armature = 0.01
            geom = pad.add_geom()
            geom.name = f"gripper_{s}_pad_{k}_geom"
            geom.type = mujoco.mjtGeom.mjGEOM_BOX
            geom.size = [PAD_HALF_X, PAD_HALF_Y, pad_half_z]
            geom.pos = [0, sign * PAD_HALF_Y, pad_z]
            geom.mass = PAD_MASS
            geom.friction = [1.5, 0.02, 0.002]
            geom.condim = 4
            geom.solref = list(OBJECT_SOLREF)  # stiff pads (default 0.02 sinks ~2.6 mm into a cup)
            geom.rgba = [0.15, 0.15, 0.15, 1]
            geom.contype, geom.conaffinity = ROBOT_CONTYPE, ROBOT_CONAFF
            # visual-only finger bridging the gripper base (ends ~8 cm) and the pad
            fin = pad.add_geom()
            fin.type = mujoco.mjtGeom.mjGEOM_BOX
            fin.size = [PAD_HALF_X * 0.8, PAD_HALF_Y * 0.8, (PAD_Z_MIN - FINGER_Z0) / 2 + 0.002]
            fin.pos = [0, sign * PAD_HALF_Y, (PAD_Z_MIN + FINGER_Z0) / 2]
            fin.contype = fin.conaffinity = 0
            fin.group = 1
            fin.mass = 0.0
            fin.rgba = [0.55, 0.55, 0.55, 1]
            joints.append(jt.name)
            site = pad.add_site()
            site.name = f"gripper_{s}_pad_{k}_site"
            site.pos = [0, 0, pad_z]
        eq = spec.add_equality()
        eq.type = mujoco.mjtEq.mjEQ_JOINT
        eq.objtype = mujoco.mjtObj.mjOBJ_JOINT
        eq.name1, eq.name2 = joints[1], joints[0]
        eq.data[:5] = [0, 1, 0, 0, 0]
        tcp = base.add_site()
        tcp.name = f"{ee_name}_tcp"
        tcp.pos = [0, 0, pad_z]
        act = spec.add_actuator()
        act.name = ee.joint
        act.target = ee.joint
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.set_to_position(kp=4000.0)
        act.ctrlrange = [0.0, half_max]
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.forcerange = [-GRIP_FORCE_N, GRIP_FORCE_N]
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE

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

    # --- cameras -------------------------------------------------------------------
    if "head_color" in profile.cameras:
        hc = profile.cameras["head_color"]
        head = spec.body(hc.mount.parent)
        q_cv = _quat_wxyz(hc.mount.q)
        _add_camera(head, "head_color", np.array(hc.mount.t), q_cv, hc)
        if "head_depth" in profile.cameras:
            hd = profile.cameras["head_depth"]
            r = np.zeros(9)
            mujoco.mju_quat2Mat(r, q_cv)
            pos = np.array(hc.mount.t) + r.reshape(3, 3) @ np.array(hd.mount.t)
            _add_camera(head, "head_depth", pos, q_cv, hd)

    # base height so the wheels touch z = 0
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    zmin = min(_geom_bottom_z(m, d, g) for g in range(m.ngeom))
    root.pos = [0, 0, -zmin]
    return spec


def _geom_bottom_z(m, d, g) -> float:
    """Lowest world z of a geom's bounding box."""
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
    xml.write_text(spec.to_xml())
    return xml


def load_model(out_dir: Path = OUT_DIR) -> mujoco.MjSpec:
    """MjSpec of the built robot (build() first)."""
    xml = out_dir / "g2.xml"
    if not xml.exists():
        build(out_dir=out_dir)
    return mujoco.MjSpec.from_file(str(xml))


if __name__ == "__main__":
    print(build())
