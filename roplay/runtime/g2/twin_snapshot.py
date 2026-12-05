"""Everything the digital twin is checked against, in one read-only pass (nothing moves).

    source ~/app/env.sh ~/app
    python3 twin_snapshot.py /data/roplay/snap_<date>

Writes into the folder:
  pose_tf.json             joint positions + the robot's TF tree from base_link, same instant
  efforts_static.json      joint torques at rest, averaged over 1 s (gravity check)
  sensor_extrinsics.json   factory sensor mounts (TF.get_tf_from_sensor; "XToY" = pose of X in Y)
  camera_intrinsics.json   fx fy cx cy + lens distortion per camera
  lidar_static.npz         5 sweeps per LiDAR (raw bytes) + lidar_meta.json (fields, size, rate)
  <camera>.jpg / .npy      one frame per head / wrist camera + views_meta.json (joints at capture)
Copy it to the Mac (scp -r) and compare: tests/test_twin_vs_robot.py reads the same files
(point it at the new folder with ROPLAY_ROBOT_SNAPSHOT=...).
"""

import argparse
import json
import os
import time

import cv2
import numpy as np
from g2common import gdk


def _tf(t):
    return dict(t=[t.translation.x, t.translation.y, t.translation.z],
                q_xyzw=[t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w])


def _joints(robot):
    return {s["name"]: s.get("position") for s in robot.get_joint_states()["states"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--sweeps", type=int, default=5)
    args = ap.parse_args()
    out = args.out
    os.makedirs(out, exist_ok=True)
    w = lambda name, obj: json.dump(obj, open(os.path.join(out, name), "w"), indent=1)  # noqa: E731

    with gdk() as g:
        robot, tf, cam, lidar = g.Robot(), g.TF(), g.Camera(), g.Lidar()
        for _ in range(50):  # the TF buffer fills a moment after TF() is made
            if len(tf.get_all_tf_from_base_link()) > 10:
                break
            time.sleep(0.1)

        reads = []  # 1 s of joint states: torques at rest (gravity) -> efforts_static.json
        for _ in range(50):
            reads.append({st["name"]: st for st in robot.get_joint_states()["states"]})
            time.sleep(0.02)
        w("efforts_static.json", {n: {"position": float(np.mean([r[n]["position"] for r in reads])),
                                      "effort": float(np.mean([r[n]["effort"] for r in reads])),
                                      "effort_std": float(np.std([r[n]["effort"] for r in reads]))}
                                  for n in reads[0]})

        q0 = _joints(robot)
        tfs = [dict(parent=s.frame_id, child=s.child_frame_id, **_tf(s.transform))
               for s in tf.get_all_tf_from_base_link()]
        q1 = _joints(robot)
        moved = max(abs((q0[k] or 0) - (q1.get(k) or 0)) for k in q0)
        w("pose_tf.json", dict(joints=q0, joints_after=q1, tf=tfs, t=time.time()))
        print(f"pose + TF: {len(q0)} joints, {len(tfs)} frames (moved {moved:.2e} rad meanwhile)")

        E = g.SensorExtrinsicType
        ext = {}
        for name in [n for n in dir(E) if n.startswith("k") and n != "kUnknown"]:
            try:
                ext[name] = _tf(tf.get_tf_from_sensor(getattr(E, name)))
            except Exception as e:  # noqa: BLE001 -- record and go on
                ext[name] = f"ERR {e}"[:100]
        w("sensor_extrinsics.json", ext)
        print(f"extrinsics: {sum(isinstance(v, dict) for v in ext.values())} sensors")

        C = g.CameraType
        cams = {"head_color": C.kHeadColor, "head_depth": C.kHeadDepth,
                "left_wrist_color": C.kHandLeftColor, "right_wrist_color": C.kHandRightColor}
        intr, views = {}, {"joints": _joints(robot)}
        for key, t in cams.items():
            try:
                k = cam.get_camera_intrinsic(t)
                intr[str(t)] = {"intrinsic": [float(x) for x in k.intrinsic],
                                "distortion": [float(x) for x in k.distortion]}
            except Exception as e:  # noqa: BLE001
                intr[str(t)] = f"ERR {e}"[:100]
            im = cam.get_latest_image(t, 2000)
            if im is None:
                views[key] = "no image"
                continue
            buf = np.frombuffer(bytes(im.data), np.uint8)
            h, wd = im.height, im.width
            views[key] = dict(w=wd, h=h, ts=int(im.timestamp_ns), enc=str(getattr(im, "encoding", "")))
            if "depth" in key:
                d = np.frombuffer(bytes(im.data), np.uint16)
                d = d.reshape(h, wd) if d.size == h * wd else cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
                np.save(os.path.join(out, key + ".npy"), d)
            elif buf.size == h * wd * 3:
                cv2.imwrite(os.path.join(out, key + ".jpg"), cv2.cvtColor(buf.reshape(h, wd, 3), cv2.COLOR_RGB2BGR))
            else:
                open(os.path.join(out, key + ".jpg"), "wb").write(buf.tobytes())
        views["joints_after"] = _joints(robot)
        w("camera_intrinsics.json", intr)
        w("views_meta.json", views)
        print("cameras:", {k: (v if isinstance(v, str) else f"{v['w']}x{v['h']}")
                           for k, v in views.items() if not k.startswith("joints")})

        L = g.LidarType
        arrays, meta = {}, {}
        for name, t in (("front", L.kLidarFront), ("back", L.kLidarBack)):
            try:
                meta[name + "_fps"] = float(lidar.get_lidar_fps(t))
            except Exception as e:  # noqa: BLE001
                meta[name + "_fps"] = str(e)
            for i in range(args.sweeps):
                pc = lidar.get_latest_pointcloud(t, 1000.0)
                if pc is None:
                    continue
                arrays[f"{name}_{i}"] = np.asarray(pc.data, dtype=np.uint8)
                arrays[f"{name}_{i}_ts"] = np.int64(pc.timestamp_ns)
                meta[name] = dict(w=pc.width, h=pc.height, point_step=pc.point_step,
                                  fields=[(f.name, f.offset, f.datatype, f.count) for f in pc.fields])
                time.sleep(0.25)
        np.savez_compressed(os.path.join(out, "lidar_static.npz"), **arrays)
        w("lidar_meta.json", meta)
        print(f"lidar: {len(arrays) // 2} sweeps")
    print("saved to", out)


if __name__ == "__main__":
    main()
