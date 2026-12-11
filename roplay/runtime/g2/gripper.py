"""OmniPicker gripper: set an angle, or log a close (for width<->angle calibration and grasp effort).

0.0 = closed (and squeezing), -0.785 = fully open. Units: rad.

    python3 gripper.py right set -0.4          # move, print readback for 2 s
    python3 gripper.py right close-log --width 0.066  # grab a 66 mm item (closes to width - 1 cm), log 4 s
    python3 gripper.py right close-log --to -0.40     # or an explicit angle

close-log never defaults to fully closed: 0.0 squeezes at full effort and crushes a can.
"""

import argparse
import time

import motion_gate
from g2common import GRIPPER_CLOSED, GRIPPER_OPEN, gdk, gripper_angle_for_width, health

CLOSE_UNDER_M = 0.010  # close-log --width: the target is this much under the item's width (a bench squeeze)

ap = argparse.ArgumentParser()
ap.add_argument("side", choices=["left", "right"])
ap.add_argument("action", choices=["set", "close-log"])
ap.add_argument("angle", type=float, nargs="?", default=None)
ap.add_argument("--to", type=float, default=None, help="target angle (rad)")
ap.add_argument("--width", type=float, default=None, help="item width (m): closes to width - 1 cm")
ap.add_argument("--secs", type=float, default=None)
args = ap.parse_args()
if args.action == "close-log":
    if args.width is not None:
        args.to = gripper_angle_for_width(max(0.0, args.width - CLOSE_UNDER_M))  # (g2math: one width map)
    if args.to is None:
        ap.error("close-log needs --width or --to (fully closed squeezes at full effort)")


def clamp(a):
    return min(max(a, GRIPPER_OPEN), GRIPPER_CLOSED)


with gdk() as g:
    robot = g.Robot()
    bad = health(robot)
    assert not bad, bad
    key = f"{args.side}_end_state"
    group = f"{args.side}_tool"

    def read():
        e = robot.get_end_state()[key]["end_states"][0]
        return e["position"], e["effort"], e["status"], e["err_code"]

    target = clamp(args.angle if args.action == "set" else args.to)
    secs = args.secs or (2.0 if args.action == "set" else 4.0)
    p0 = read()
    print(f"{args.side} before: pos={p0[0]:+.3f} effort={p0[1]:.2f}  -> target {target:+.3f}", flush=True)
    motion_gate.check()
    robot.move_end_effector_joint([target], [0.0], group)
    t0 = time.perf_counter()
    while (t := time.perf_counter() - t0) < secs:
        p, eff, st, err = read()
        print(f"  t={t:4.1f}s pos={p:+.3f} effort={eff:6.2f} status={st} err={err}", flush=True)
        if err:
            break
        time.sleep(0.1 if args.action == "close-log" else 0.5)
    print("health:", health(robot) or "OK")
