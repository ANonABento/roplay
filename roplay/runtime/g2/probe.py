"""Read-only probe for the RoPlay bring-up: frames, camera intrinsics/extrinsics, EE poses,
enum names, interaction status, and what GPU tooling exists. Commands nothing.

    source ~/app/env.sh && python3 probe.py
"""

import shutil
import subprocess

from g2common import ARM_R, BODY, HEAD, gdk, positions


def enum_names(e):
    return [n for n in dir(e) if n.startswith("k")]


def show_tf(label, t):
    tr, r = t.translation, t.rotation
    print(f"  {label}: t=({tr.x:+.4f}, {tr.y:+.4f}, {tr.z:+.4f}) q=({r.x:+.4f}, {r.y:+.4f}, {r.z:+.4f}, {r.w:+.4f})")


with gdk() as g:
    robot, tf, cam = g.Robot(), g.TF(), g.Camera()

    print("== enums")
    for e in ("EndEffectorControlGroup", "Language", "LedStripMode", "LedStripId", "SensorExtrinsicType"):
        print(f"  {e}: {enum_names(getattr(g, e)) if hasattr(g, e) else 'MISSING'}")

    print("== tf frames")
    try:
        names = tf.get_all_frame_names()
        print(f"  {len(names)}: {sorted(names)}")
    except Exception as ex:
        print("  get_all_frame_names failed:", ex)
    for f in ("head_link3", "head_camera_link", "arm_l_end_link", "arm_r_end_link"):
        try:
            t = tf.get_tf_from_base_link(f)
            show_tf(f"base_link->{f}", getattr(t, "transform", t))
        except Exception as ex:
            print(f"  base_link->{f}: {ex}")
    for s in ("kHeadRGBDToHeadLink3", "kHeadDepthToHeadColor", "kRightHandRGBDToArmREndLink"):
        try:
            t = tf.get_tf_from_sensor(getattr(g.SensorExtrinsicType, s))
            show_tf(s, getattr(t, "transform", t))
        except Exception as ex:
            print(f"  {s}: {ex}")

    print("== camera intrinsics")
    for c in ("kHeadColor", "kHeadDepth", "kHandRightColor"):
        try:
            ci = cam.get_camera_intrinsic(getattr(g.CameraType, c))
            print(f"  {c}: K={list(ci.intrinsic)} dist={list(ci.distortion)} shape={cam.get_image_shape(getattr(g.CameraType, c))}")
        except Exception as ex:
            print(f"  {c}: {ex}")

    print("== end-effector poses (get_motion_control_status)")
    m = robot.get_motion_control_status()
    print(f"  mode={m.mode} control_mode={m.control_mode} frames={list(m.frame_names)}")
    for n, p in zip(m.frame_names, m.frame_poses, strict=False):
        print(f"  {n}: p=({p.position.x:+.4f}, {p.position.y:+.4f}, {p.position.z:+.4f}) "
              f"q=({p.orientation.x:+.4f}, {p.orientation.y:+.4f}, {p.orientation.z:+.4f}, {p.orientation.w:+.4f})")
    for fn in ("get_end_pose_control_frame", "get_tcp_transform", "get_payload", "get_joint_impedance"):
        try:
            print(f"  {fn}: {getattr(robot, fn)()}")
        except Exception as ex:
            print(f"  {fn}: {ex}")

    print("== joints")
    for grp, names in (("body", BODY), ("head", HEAD), ("arm_r", ARM_R)):
        print(f"  {grp}: {[round(x, 4) for x in positions(robot, names)]}")

    print("== interaction")
    try:
        print("  func_status:", g.Interaction().get_func_status())
    except Exception as ex:
        print("  func_status:", ex)

print("== GPU tooling")
for tool in ("nvcc", "/usr/local/cuda/bin/nvcc", "tegrastats", "nvpmodel"):
    print(f"  {tool}: {shutil.which(tool) or 'absent'}")
for mod in ("torch", "cupy", "numpy"):
    r = subprocess.run(["python3", "-c", f"import {mod}; print({mod}.__version__)"], capture_output=True, text=True)
    print(f"  python {mod}: {r.stdout.strip() or 'absent'}")
