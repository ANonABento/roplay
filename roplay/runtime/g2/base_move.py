"""First base moves from our code: one small Pnc.relative_move (base_link frame; vendor docs:
"small translation, simple obstacle stop, no avoidance"), measured by odometry and LiDAR.

    source ~/app/env.sh ~/app && python3 base_move.py /data/roplay/base_<date> back10 --dx -0.10

Records odom->base_link (TF) and 3 sweeps per LiDAR before and after (scan matching offline
gives the true move), polls get_task_state until the move ends, prints everything raw --
the response formats are not documented yet.
"""

import argparse
import json
import os
import time

import numpy as np
import motion_gate
from g2common import gdk, health

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("label")
ap.add_argument("--dx", type=float, default=0.0)
ap.add_argument("--dy", type=float, default=0.0)
ap.add_argument("--timeout", type=float, default=20.0)
args = ap.parse_args()
assert abs(args.dx) <= 0.3 and abs(args.dy) <= 0.3, "small moves only"
os.makedirs(args.out, exist_ok=True)


def tf_all(tf):
    return {s.child_frame_id: dict(parent=s.frame_id, t=[s.transform.translation.x, s.transform.translation.y,
                                                        s.transform.translation.z],
                                   q=[s.transform.rotation.x, s.transform.rotation.y, s.transform.rotation.z,
                                      s.transform.rotation.w])
            for s in tf.get_all_tf_from_base_link()}


def sweeps(g, lidar, tag, arrays):
    for name, t in (("front", g.LidarType.kLidarFront), ("back", g.LidarType.kLidarBack)):
        for i in range(3):
            pc = lidar.get_latest_pointcloud(t, 1000.0)
            if pc is not None:
                arrays[f"{tag}_{name}_{i}"] = np.asarray(pc.data, dtype=np.uint8)
            time.sleep(0.15)


with gdk() as g:
    robot, tf, lidar, pnc = g.Robot(), g.TF(), g.Lidar(), g.Pnc()
    bad = health(robot)
    assert not bad, bad
    for _ in range(50):
        if len(tf.get_all_tf_from_base_link()) > 10:
            break
        time.sleep(0.1)
    rec, arrays = {"label": args.label, "dx": args.dx, "dy": args.dy}, {}
    rec["tf_before"] = tf_all(tf)
    print("odom-ish frames:", [k for k in rec["tf_before"] if "odom" in k or "map" in k],
          "| odom:", rec["tf_before"].get("odom"), flush=True)
    sweeps(g, lidar, "before", arrays)
    try:
        rec["state_before"] = str(pnc.get_task_state())
    except Exception as e:  # noqa: BLE001
        rec["state_before"] = f"ERR {e}"
    print("task state before:", rec["state_before"], flush=True)

    req = g.NaviReq()
    req.target.position.x, req.target.position.y, req.target.position.z = args.dx, args.dy, 0.0
    req.target.orientation.x = req.target.orientation.y = req.target.orientation.z = 0.0
    req.target.orientation.w = 1.0
    if (gate := motion_gate.state()):
        raise SystemExit(f"motion gate closed ({gate[0]}: {gate[1]}); not moving")
    t0 = time.time()
    pnc.relative_move(req)
    states, trace = [], []  # trace: (t, odom x, odom y in base_link frame) at ~20 Hz
    while time.time() - t0 < args.timeout:
        try:
            o = next(x for x in tf.get_all_tf_from_base_link() if x.child_frame_id == "odom").transform
            trace.append((round(time.time() - t0, 3), o.translation.x, o.translation.y))
        except Exception:  # noqa: BLE001
            pass
        try:
            s = str(pnc.get_task_state())
        except Exception as e:  # noqa: BLE001
            s = f"ERR {e}"
        if not states or s != states[-1][1]:
            states.append((round(time.time() - t0, 2), s))
            print(f"  t={time.time()-t0:5.2f}s state: {s}", flush=True)
        if (bad := health(robot)):
            print("health:", bad, flush=True)
            break
        if (gate := motion_gate.state()):  # a relative move can't pause: cancel (below)
            print(f"[gate] {gate[0]}: {gate[1]} -- cancelling the move", flush=True)
            rec["gate"] = list(gate)
            break
        time.sleep(0.05)
        if time.time() - t0 > 3 and len(states) > 1 and states[-1][0] < time.time() - t0 - 2:
            break  # state settled for 2 s after it changed
    try:
        tid = int(states[-1][1].split("id=")[1].split(",")[0]) if states else None
        if tid is not None:
            pnc.cancel_task(tid)
    except Exception as e:  # noqa: BLE001
        print("cancel_task:", e)
    time.sleep(0.5)
    rec["states"] = states
    rec["odom_trace"] = trace
    rec["tf_after"] = tf_all(tf)
    sweeps(g, lidar, "after", arrays)
    o0, o1 = rec["tf_before"].get("odom"), rec["tf_after"].get("odom")
    if o0 and o1:
        print("odom frame (in base_link) before", np.round(o0["t"], 4), "after", np.round(o1["t"], 4))
    json.dump(rec, open(os.path.join(args.out, args.label + ".json"), "w"), indent=1)
    np.savez_compressed(os.path.join(args.out, args.label + "_lidar.npz"), **arrays)
    print("health:", health(robot) or "OK", "| saved", args.label)
