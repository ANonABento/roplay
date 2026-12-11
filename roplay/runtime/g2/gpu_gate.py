"""Watchdog gate: does GPU load on the Thor disturb arm control?

GPU/NVMe interrupts on cores 1-2 can outrank the motion controller's IPC threads, so heavy
GPU/camera load can starve controller->HAL commands past the HAL's hard-coded 15 ms watchdog and force-stop the arms. Before any model runs
onboard, this streams a small sine on ONE wrist joint and compares a no-load phase with a
GPU-load phase.

    source ~/app/env.sh && python3 gpu_gate.py --load-cmd "/tmp/gpu_burn {secs} 64"

Phases: hold 2 s, sine without load, sine with load, sine after load, ramp back to the start
pose. Stops commanding on the first health problem (error code, e-stop, joint error).
"""

import argparse
import math
import shlex
import subprocess
import time

from g2common import ARM_R, BODY, NEAR_VEL, Servo, gdk, health, pct, positions

ap = argparse.ArgumentParser()
ap.add_argument("--joint", default="idx67_arm_r_joint7")
ap.add_argument("--amp", type=float, default=0.08, help="rad")
ap.add_argument("--period", type=float, default=4.0, help="s")
ap.add_argument("--base", type=float, default=20.0, help="s without load")
ap.add_argument("--load", type=float, default=60.0, help="s with load")
ap.add_argument("--after", type=float, default=10.0, help="s after load")
ap.add_argument("--load-cmd", required=True, help="command; {secs} is replaced by the load duration")
args = ap.parse_args()
assert args.amp <= 0.15, "keep the gate motion small"

with gdk() as g:
    robot = g.Robot()
    bad = health(robot)
    assert not bad, bad
    assert robot.get_motion_control_status().control_mode in (1, 3)
    body0 = positions(robot, BODY)
    others = [n for n in ARM_R if n != args.joint]
    others0 = positions(robot, others)
    servo = Servo(robot, [args.joint], max_vel=NEAR_VEL)  # (the profile's NEAR cap, g2math)
    q0 = servo.cmd[0]
    print(f"start {args.joint}={q0:+.4f}", flush=True)

    phases = [("hold", 2.0), ("base", args.base), ("load", args.load), ("after", args.after)]
    stats = {p: {"late": [], "track": []} for p, _ in phases}
    load = None
    t_phase, k, aborted = 0.0, 0, None
    try:
        for name, dur in phases:
            if name == "load":
                cmd = args.load_cmd.format(secs=int(dur))
                print(f"-- load: {cmd}", flush=True)
                load = subprocess.Popen(shlex.split(cmd))
            if name == "after" and load:
                # never block here: a blocking wait stalls the servo stream (cost one 255 ms gap)
                print(f"-- load returncode so far: {load.poll()}", flush=True)
            servo.late.clear()
            t0 = servo.clock()  # stops while paused: RESUME carries on from where it held
            while (t := servo.clock() - t0) < dur:
                if name == "hold":
                    target = q0
                else:
                    ramp = min(1.0, t_phase / 2.0)  # 2 s amplitude ramp-in on the first sine phase
                    target = q0 + ramp * args.amp * math.sin(2 * math.pi * t_phase / args.period)
                    t_phase += 1.0 / servo.rate
                servo.send([target])
                k += 1
                if k % 10 == 0:
                    meas = positions(robot, [args.joint])[0]
                    stats[name]["track"].append(abs(meas - servo.cmd[0]))
                if k % 20 == 0:
                    bad = health(robot)
                    if bad:
                        aborted = f"{name} t={t:.2f}s: {bad}"
                        raise RuntimeError(aborted)
            stats[name]["late"] = list(servo.late)
        # ramp back: finish at the start pose
        while abs(servo.cmd[0] - q0) > 1e-4:
            servo.send([q0])
        for _ in range(50):
            servo.send([q0])
    except Exception as ex:
        aborted = aborted or repr(ex)
        print("ABORT:", aborted, flush=True)
    finally:
        if load:
            try:
                load.wait(timeout=10)  # arm is back at start and still; safe to block now
            except subprocess.TimeoutExpired:
                load.terminate()
            print(f"-- load exited {load.returncode}", flush=True)

    print("\nphase   ticks  late p50/p99/max (ms)   track p50/p99/max (mrad)")
    for name, _ in phases:
        late, track = stats[name]["late"], stats[name]["track"]
        if late:
            print(f"{name:6s} {len(late):6d}   {pct(late,50)*1e3:5.2f}/{pct(late,99)*1e3:5.2f}/{max(late)*1e3:6.2f}"
                  f"        {pct(track,50)*1e3:5.1f}/{pct(track,99)*1e3:5.1f}/{max(track)*1e3:5.1f}")
    body_drift = max(abs(a - b) for a, b in zip(positions(robot, BODY), body0, strict=False))
    arm_drift = max(abs(a - b) for a, b in zip(positions(robot, others), others0, strict=False))
    print(f"end {args.joint}={positions(robot, [args.joint])[0]:+.4f} (start {q0:+.4f}); "
          f"body drift {body_drift*1e3:.1f} mrad, other right-arm joints {arm_drift*1e3:.1f} mrad")
    print("health:", health(robot) or "OK")
    print("RESULT:", "ABORTED -- " + aborted if aborted else "completed")
