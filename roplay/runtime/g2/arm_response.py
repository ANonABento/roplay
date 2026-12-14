"""How the real arm follows small commands -- data to tune the twin's joint friction and the
impedance controller (calibration item 5). One joint at a time, small and slow, back to start.

    source ~/app/env.sh ~/app && python3 arm_response.py right /data/roplay/arm_resp_<date>.npz

Per joint: hold 1 s, sine +-AMP at 4 s period (2 cycles), at 2 s period (2 cycles), step +STEP
(hold 1.5 s), step back (hold 1.5 s). 100 Hz joint_servo_control (the path our runtime uses),
joint states read every 2nd tick. Stops on the first health problem. Saves per joint:
t, commanded target, measured q / qd / effort of all 7 arm joints.
"""

import argparse
import json
import math
import time

import numpy as np
from g2common import ARM_L, ARM_R, BODY, NEAR_VEL, Servo, gdk, health, joints, positions

ap = argparse.ArgumentParser()
ap.add_argument("side", choices=["left", "right"])
ap.add_argument("out")
ap.add_argument("--amp", type=float, default=0.04, help="rad")
ap.add_argument("--step", type=float, default=0.03, help="rad")
ap.add_argument("--joints", default="1,2,3,4,5,6,7")
args = ap.parse_args()
assert args.amp <= 0.06 and args.step <= 0.05, "keep it small"

ARM = ARM_R if args.side == "right" else ARM_L


def plan(q0):
    """(duration, target(t)) segments for one joint."""
    a, s = args.amp, args.step
    return [(1.0, lambda t: q0),
            (8.0, lambda t: q0 + a * math.sin(2 * math.pi * t / 4.0)),
            (4.0, lambda t: q0 + a * math.sin(2 * math.pi * t / 2.0)),
            (1.5, lambda t: q0 + s),
            (1.5, lambda t: q0)]


with gdk() as g:
    robot = g.Robot()
    bad = health(robot)
    assert not bad, bad
    assert robot.get_motion_control_status().control_mode in (1, 3)
    body0 = positions(robot, BODY)
    out, aborted, stops = {}, None, []
    for j in [int(x) for x in args.joints.split(",")]:
        name = ARM[j - 1]
        servo = Servo(robot, [name], max_vel=NEAR_VEL)  # (the profile's NEAR cap, g2math)
        q0 = servo.cmd[0]
        rows, k, t_all = [], 0, time.perf_counter()
        print(f"{name}: start {q0:+.4f}", flush=True)
        try:
            for dur, f in plan(q0):
                t0 = servo.clock()  # stops while paused: RESUME carries on from where it held
                while (t := servo.clock() - t0) < dur:
                    servo.send([f(t)])
                    k += 1
                    if k % 2 == 0:
                        js = joints(robot)
                        rows.append([time.perf_counter() - t_all, servo.cmd[0]]
                                    + [js[n]["position"] for n in ARM] + [js[n]["velocity"] for n in ARM]
                                    + [js[n]["effort"] for n in ARM])
                    if k % 20 == 0 and (bad := health(robot)):
                        raise RuntimeError(f"{name}: {bad}")
            while abs(servo.cmd[0] - q0) > 1e-4:
                servo.send([q0])
            for _ in range(30):
                servo.send([q0])
        except Exception as ex:  # noqa: BLE001
            aborted = repr(ex)
            print("ABORT:", aborted, flush=True)
        r = np.array(rows)
        out[name] = r
        stops += [dict(s, joint=name) for s in servo.stops]
        if len(r):
            err = np.abs(r[:, 1] - r[:, 2 + j - 1])
            print(f"  {len(r)} samples, track err p50 {np.median(err)*1e3:.1f} / max {err.max()*1e3:.1f} mrad, "
                  f"lateness p99 {np.percentile(servo.late, 99)*1e3:.1f} ms, end {positions(robot, [name])[0]:+.4f}",
                  flush=True)
        if aborted:
            break
    np.savez_compressed(args.out, columns=np.array(["t", "cmd"] + [f"q_{n}" for n in ARM] + [f"qd_{n}" for n in ARM]
                                                  + [f"eff_{n}" for n in ARM]), stops=np.array(json.dumps(stops)), **out)
    for s in stops:
        print(f"stop: {s['kind']:5s} at {s['speed']:.2f} rad/s: seen {s['seen_ms']:.0f} ms late, "
              f"then {s['travel_mrad']:.1f} mrad / {s['settle_ms']:.0f} ms", flush=True)
    drift = max(abs(a - b) for a, b in zip(positions(robot, BODY), body0, strict=False))
    print(f"body drift {drift*1e3:.1f} mrad; health: {health(robot) or 'OK'}")
    print("RESULT:", "ABORTED -- " + aborted if aborted else "completed", "->", args.out)
