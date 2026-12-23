"""First base moves from our code: one small Pnc.relative_move (base_link frame; vendor docs:
"small translation, simple obstacle stop, no avoidance"), measured by odometry and LiDAR.

    source ~/app/env.sh ~/app && python3 base_move.py /data/roplay/base_<date> back10 --dx -0.10

Records odom->base_link (TF) and 3 sweeps per LiDAR before and after (scan matching offline
gives the true move), polls get_task_state until the move ends, prints everything raw --
the response formats are not documented yet.
"""

import argparse
import json
import logging
import os
import time

import numpy as np
import motion_gate
from g2base import readiness, task_line
from g2common import gdk, health
from g2math import base_pose_in_odom, goal_in_odom, remaining_move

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

    def base_why():
        """g2base.readiness from the read-only getters: None = the base can take a move."""
        got, errs = {}, {}
        for k, f in (("task", pnc.get_task_state), ("whole_body", robot.get_whole_body_status),
                     ("power", robot.get_chassis_power_state)):
            try:
                got[k] = f()
            except Exception as e:  # noqa: BLE001
                got[k], errs[k] = None, repr(e)[:120]
        r = readiness(got["task"], got["whole_body"], got["power"], errs)
        if r["pedal_fault"]:
            print(f"info: emergency_stop_pedal_fault_state={r['pedal_fault']} (every boot; not blocking)", flush=True)
        return None if r["ready"] else "base not ready: " + "; ".join(r["why"])

    def issue(dx, dy):
        if (why := base_why()):  # no command into dead wheels / a stuck task
            raise SystemExit(f"not moving: {why}")
        req = g.NaviReq()
        req.target.position.x, req.target.position.y, req.target.position.z = dx, dy, 0.0
        req.target.orientation.x = req.target.orientation.y = req.target.orientation.z = 0.0
        req.target.orientation.w = 1.0
        pnc.relative_move(req)

    def odom_pose():
        o = next(x for x in tf.get_all_tf_from_base_link() if x.child_frame_id == "odom").transform
        return base_pose_in_odom((o.translation.x, o.translation.y),
                                 (o.rotation.x, o.rotation.y, o.rotation.z, o.rotation.w))

    def cancel_current():
        try:
            tid = int(states[-1][1].split("id=")[1].split(",")[0]) if states else None
            if tid is not None:
                pnc.cancel_task(tid)
        except Exception as e:  # noqa: BLE001
            print("cancel_task:", e, flush=True)

    if (gate := motion_gate.state()):
        raise SystemExit(f"motion gate closed ({gate[0]}: {gate[1]}); not moving")
    try:  # the dead-man (a console driving, or ROPLAY_NO_DEADMAN=1) and one mover at a time
        motion_gate.require_deadman()
        motion_gate.own_motion("base_move.py")
    except motion_gate.MotionStopped as e:
        raise SystemExit(f"not moving: {e}")
    try:
        goal = goal_in_odom(odom_pose(), args.dx, args.dy)
    except StopIteration:
        goal = None  # no odom: a PAUSE then cancels the move for good (nothing to resume to)
    asked = (args.dx ** 2 + args.dy ** 2) ** 0.5
    t0 = time.time()
    issue(args.dx, args.dy)
    t_issue, paused_s, rec["resumes"] = t0, 0.0, []
    states, trace = [], []  # trace: (t, odom x, odom y in base_link frame) at ~20 Hz
    odom_err = None  # the kind of the last odom read failure (one log line per kind, not one per tick)
    while time.time() - t0 - paused_s < args.timeout:
        try:
            o = next(x for x in tf.get_all_tf_from_base_link() if x.child_frame_id == "odom").transform
            trace.append((round(time.time() - t0, 3), o.translation.x, o.translation.y))
        except Exception as swx:  # noqa: BLE001
            if type(swx) is not odom_err:
                odom_err = type(swx)
                logging.getLogger("roplay.g2").warning("base_move: odom read for the trace failed (carried on): %r", swx)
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
        motion_gate.active("base_move.py")
        if (gate := motion_gate.state()) and gate[0] == "pause" and goal is not None:
            # a relative move can't pause: cancel now (the base brakes), wait, then drive what's left
            cancel_current()
            print(f"[gate] HOLD pause: {gate[1]} -- move cancelled, waiting to drive the rest", flush=True)
            tp = time.time()
            while (gate := motion_gate.state()) and gate[0] == "pause":
                motion_gate.active("base_move.py")
                time.sleep(0.05)
            paused_s += time.time() - tp
            if gate:  # became a STOP while paused
                print(f"[gate] {gate[0]}: {gate[1]} -- not resuming", flush=True)
                rec["gate"] = list(gate)
                break
            try:
                rem = remaining_move(goal, odom_pose(), max_len=asked)
            except StopIteration:
                motion_gate.stop("base: no odometry to resume from")
                print("[gate] no odometry: not resuming", flush=True)
                break
            n = (rem[0] ** 2 + rem[1] ** 2) ** 0.5
            rec["resumes"].append({"t": round(time.time() - t0, 2), "dx": rem[0], "dy": rem[1]})
            if n < 0.01:
                print(f"[gate] open again: {n * 100:.1f} cm left, done", flush=True)
                break
            print(f"[gate] open again after {time.time() - tp:.1f} s: driving the rest, "
                  f"dx {rem[0]:+.3f} dy {rem[1]:+.3f}", flush=True)
            issue(*rem)
            t_issue = time.time()
            continue
        if gate:  # STOP (or a pause without odometry): cancel for good
            print(f"[gate] {gate[0]}: {gate[1]} -- cancelling the move", flush=True)
            rec["gate"] = list(gate)
            if gate[0] == "pause":
                motion_gate.stop(f"base move cancelled by {gate[1]} (no odometry to resume from)")
            break
        time.sleep(0.05)
        now = time.time()
        if now - t_issue > 3 and len(states) > 1 and states[-1][0] > t_issue - t0 and states[-1][0] < now - t0 - 2:
            break  # state changed after the (last) move was issued, then settled for 2 s
    try:
        tid = int(states[-1][1].split("id=")[1].split(",")[0]) if states else None
        if tid is not None:
            pnc.cancel_task(tid)
    except Exception as e:  # noqa: BLE001
        print("cancel_task:", e)
    time.sleep(0.5)
    try:  # one move, never retried: what the task manager says after it (6 = stuck cancelling)
        rec["state_after"] = task_line(pnc.get_task_state())
    except Exception as e:  # noqa: BLE001
        rec["state_after"] = f"ERR {e}"
    print("task state after:", rec["state_after"], flush=True)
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
