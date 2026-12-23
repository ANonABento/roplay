"""Head-camera pose in base_link by forward kinematics (the robot's TF tree is empty). Read-only.

URDF + measured body/head joints -> head_link3, then the vendor's kHeadRGBDToHeadLink3
extrinsic -> camera. Checks itself two ways:
  1. URDF FK of arm_*_end_link vs the controller's reported flange poses (validates the URDF chain);
  2. projects both flanges into a fresh head color frame and draws them, for each extrinsic
     convention (T or T^-1), so a person can see which lands on the grippers.

    python3 cam_fk.py ~/roplay_data/snaps/fk1
"""

import argparse
import os
import xml.etree.ElementTree as ET

import numpy as np
from g2common import gdk, joints

URDF = os.path.expanduser(
    "~/app/share/genie_robot_description/urdf/G2_t2v2_crs/G2_t2v2_crs_omnipicker.urdf")


def rpy_mat(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_angle(a, q):
    a = np.asarray(a, float) / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * K @ K


class Urdf:
    def __init__(self, path):
        self.by_child = {}
        for j in ET.parse(path).getroot().findall("joint"):
            o = j.find("origin")
            xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
            rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            ax = j.find("axis")
            self.by_child[j.find("child").get("link")] = dict(
                name=j.get("name"), type=j.get("type"), parent=j.find("parent").get("link"),
                xyz=np.array(xyz), R=rpy_mat(*rpy),
                axis=[float(v) for v in ax.get("xyz").split()] if ax is not None else [0, 0, 1])

    def fk(self, link, q):
        """4x4 pose of `link` in base_link; q maps joint name -> rad (missing = 0)."""
        T = np.eye(4)
        while link in self.by_child:
            j = self.by_child[link]
            M = np.eye(4)
            M[:3, :3], M[:3, 3] = j["R"], j["xyz"]
            if j["type"] in ("revolute", "continuous"):
                J = np.eye(4)
                J[:3, :3] = axis_angle(j["axis"], q.get(j["name"], 0.0))
                M = M @ J
            T = M @ T
            link = j["parent"]
        return T


def quat_to_mat(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def tf_mat(t):
    M = np.eye(4)
    M[:3, :3] = quat_to_mat(t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w)
    M[:3, 3] = [t.translation.x, t.translation.y, t.translation.z]
    return M


ap = argparse.ArgumentParser()
ap.add_argument("prefix")
args = ap.parse_args()
os.makedirs(os.path.dirname(os.path.abspath(args.prefix)), exist_ok=True)

with gdk() as g:
    import cv2

    robot, cam, tf = g.Robot(), g.Camera(), g.TF()
    q = {n: s["position"] for n, s in joints(robot).items()}
    urdf = Urdf(URDF)

    m = robot.get_motion_control_status()
    reported = {n: np.array([p.position.x, p.position.y, p.position.z])
                for n, p in zip(m.frame_names, m.frame_poses, strict=False)}
    for link in ("arm_l_end_link", "arm_r_end_link"):
        fk = urdf.fk(link, q)[:3, 3]
        rep = reported.get(link)
        err = f"{np.linalg.norm(fk - rep) * 1e3:.1f} mm" if rep is not None else "n/a"
        print(f"{link}: urdf fk {np.round(fk, 4)}  reported {np.round(rep, 4) if rep is not None else None}"
              f"  diff {err}", flush=True)

    H = urdf.fk("head_link3", q)
    t = tf.get_tf_from_sensor(g.SensorExtrinsicType.kHeadRGBDToHeadLink3)
    E = tf_mat(getattr(t, "transform", t))
    fx, fy, cx, cy = [float(v) for v in cam.get_camera_intrinsic(g.CameraType.kHeadColor).intrinsic][:4]
    img = cam.get_latest_image(g.CameraType.kHeadColor, 2000)
    bgr = cv2.imdecode(np.frombuffer(bytes(img.data), np.uint8), cv2.IMREAD_COLOR)

    flanges = [reported.get("arm_l_end_link", urdf.fk("arm_l_end_link", q)[:3, 3]),
               reported.get("arm_r_end_link", urdf.fk("arm_r_end_link", q)[:3, 3])]
    for label, C, colour in (("E", H @ E, (0, 255, 0)), ("Einv", H @ np.linalg.inv(E), (0, 0, 255))):
        print(f"camera[{label}] in base_link: t={np.round(C[:3, 3], 4)}  z-axis={np.round(C[:3, 2], 3)}")
        for side, p in zip(("L", "R"), flanges, strict=True):
            pc = np.linalg.inv(C) @ np.append(p, 1.0)
            if pc[2] <= 0:
                print(f"   {side} flange behind camera (z={pc[2]:+.3f})")
                continue
            u, v = fx * pc[0] / pc[2] + cx, fy * pc[1] / pc[2] + cy
            print(f"   {side} flange -> pixel ({u:.0f}, {v:.0f}) at {pc[2]:.3f} m", flush=True)
            if -1000 < u < 2000 and -1000 < v < 2000:
                cv2.circle(bgr, (int(u), int(v)), 8, colour, 2)
                cv2.putText(bgr, f"{label}:{side}", (int(u) + 10, int(v)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)
    cv2.imwrite(args.prefix + "_proj.jpg", bgr)
    print("saved", args.prefix + "_proj.jpg")
