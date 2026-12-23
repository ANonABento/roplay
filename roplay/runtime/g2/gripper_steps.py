"""Close the OmniPicker in small steps and log where it meets the item (grasp calibration).

    python3 gripper_steps.py right -0.50 -0.47 -0.45 -0.43 -0.40 --dwell 0.5

Each step: command the angle (at --vel), log pos/effort at 20 Hz for --dwell s. An item stops the fingers
short of the target (pos lags) and the effort stays up. Width = 150 mm/rad x |angle|.
"""

import argparse
import time

import motion_gate
from g2common import GRIPPER_CLOSED, GRIPPER_OPEN, gdk, gripper_width_for_angle, health

ap = argparse.ArgumentParser()
ap.add_argument("side", choices=["left", "right"])
ap.add_argument("angles", type=float, nargs="+")
ap.add_argument("--dwell", type=float, default=0.5)
ap.add_argument("--vel", type=float, default=0.0, help="rad/s passed to the gripper (0 = vendor default)")
args = ap.parse_args()

with gdk() as g:
    robot = g.Robot()
    bad = health(robot)
    assert not bad, bad
    key, group = f"{args.side}_end_state", f"{args.side}_tool"

    def read():
        e = robot.get_end_state()[key]["end_states"][0]
        return e["position"], e["effort"], e["err_code"]

    t0 = time.perf_counter()
    for a in args.angles:
        a = min(max(a, GRIPPER_OPEN), GRIPPER_CLOSED)
        motion_gate.check()
        robot.move_end_effector_joint([a], [args.vel], group)
        ts = time.perf_counter()
        while time.perf_counter() - ts < args.dwell:
            p, eff, err = read()
            print(f"t={time.perf_counter()-t0:5.2f} target {a:+.3f} ({gripper_width_for_angle(a)*1e3:3.0f} mm) "
                  f"pos {p:+.3f} ({gripper_width_for_angle(p)*1e3:5.1f} mm) effort {eff:6.2f} err {err}", flush=True)
            if err:
                raise SystemExit(f"gripper error {err}")
            time.sleep(0.05)
    print("health:", health(robot) or "OK")
