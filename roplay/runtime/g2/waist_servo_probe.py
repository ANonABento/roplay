"""Probe: does a torso joint follow a named servo stream (joint_servo_control, the arms' path)? (robot 12-12)

    bash roplay/runtime/g2/waist_servo_probe.sh [--joint 5] [--amp 0.05] [--secs 2.0]

Why: gestures that move the torso (bow, gangnam_full) are refused on the robot (robot_play.yaml torso: false): torso
streaming was never run on the real robot. The arms stream through g2common.Servo (joint_servo_control with joint
NAMES, so no joint-order guess); the same request takes any joint name. This sends one body joint through it.

What it does: one body joint (default 5, the waist turn) out by --amp and back on a min-jerk curve over --secs each
way, from its measured pose, through g2common.Servo: the dead-man and the one-mover lock first, the gate every tick
(PAUSE holds, STOP freezes and ends it), the step cap (the NEAR cap), the vendor's refusal raised. Every tick it reads
every body and arm joint: it stops if another body joint moves more than OTHER_STILL_RAD or the probed joint trails
its command by more than LAG_STOP_RAD. Then it holds the start for HOLD_S and writes the record.
"""

import argparse
import json
import os
import time

from g2common import ARM_L, ARM_R, BODY, Servo, gdk, health, joints, positions, safe_limits
from g2math import NEAR_VEL

LAG_STOP_RAD = 0.03  # the probed joint farther than this from its command: stop (it does not follow)
ARM = ARM_L + ARM_R
OTHER_STILL_RAD = 0.005  # another body joint moving more than this: stop (the request moved what it should not)
HOLD_S = 1.0  # at the start before and after: does it hold?
AMP_MAX_RAD = 0.1  # small by construction
SECS_MIN = 1.0


def min_jerk(s: float) -> float:
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--joint", type=int, choices=[1, 2, 3, 4, 5], default=5)
    ap.add_argument("--amp", type=float, default=0.05)
    ap.add_argument("--secs", type=float, default=2.0)
    ap.add_argument("--out", default=os.path.join(os.environ.get("ROPLAY_DATA", "/data/roplay"), "waist_servo_probe"))
    a = ap.parse_args()
    assert 0 < abs(a.amp) <= AMP_MAX_RAD, f"--amp must be within {AMP_MAX_RAD} rad"
    assert a.secs >= SECS_MIN, f"--secs must be at least {SECS_MIN}"
    peak = 1.875 * abs(a.amp) / a.secs
    assert peak <= NEAR_VEL, f"peak {peak:.3f} rad/s over the NEAR cap {NEAR_VEL}"
    name = BODY[a.joint - 1]
    others = [n for n in BODY if n != name]
    rec = {"joint": name, "amp": a.amp, "secs": a.secs, "peak_rad_s": round(peak, 4), "ticks": [], "ok": False}
    why = "done"
    with gdk() as g:
        robot = g.Robot()
        bad = health(robot)
        assert not bad, bad
        lo, hi = safe_limits(robot)[name]
        body0, arm0 = positions(robot, BODY), positions(robot, ARM)
        q0 = body0[BODY.index(name)]
        assert lo <= q0 + a.amp <= hi, f"{name} {q0:+.4f} + {a.amp} leaves [{lo:+.4f}, {hi:+.4f}]"
        rec.update(body_start=body0, arm_start=arm0)
        servo = Servo(robot, [name], max_vel=NEAR_VEL)  # dead-man, one-mover lock, gate every tick, step cap
        segs = [(HOLD_S, lambda s: q0), (a.secs, lambda s: q0 + a.amp * min_jerk(s)),
                (a.secs, lambda s: q0 + a.amp * (1 - min_jerk(s))), (HOLD_S, lambda s: q0)]
        try:
            for dur, f in segs:
                t0 = servo.clock()
                while (t := servo.clock() - t0) < dur:
                    servo.send([f(min(1.0, t / dur))])
                    js = joints(robot)
                    meas = js[name]["position"]
                    other = max(abs(js[n]["position"] - body0[BODY.index(n)]) for n in others)
                    arms = max(abs(js[n]["position"] - q) for n, q in zip(ARM, arm0))
                    rec["ticks"].append({"t": round(time.perf_counter(), 4), "cmd": round(servo.cmd[0], 5),
                                         "meas": round(meas, 5), "other_max": round(other, 5),
                                         "arms_max": round(arms, 5)})
                    if other > OTHER_STILL_RAD:
                        raise RuntimeError(f"another body joint moved {other * 1e3:.1f} mrad")
                    if abs(meas - servo.cmd[0]) > LAG_STOP_RAD:
                        raise RuntimeError(f"{name} {abs(meas - servo.cmd[0]) * 1e3:.0f} mrad behind its command")
        except Exception as e:  # noqa: BLE001 -- the record says why; the Servo has frozen where it is
            why = f"{type(e).__name__}: {e}"
        T = rec["ticks"]
        rec.update(ok=why == "done", why=why, end_body=positions(robot, BODY), health_after=health(robot),
                   moved_max_rad=round(max((abs(t["meas"] - q0) for t in T), default=0.0), 4),
                   lag_max_rad=round(max((abs(t["meas"] - t["cmd"]) for t in T), default=0.0), 4),
                   other_body_max_rad=round(max((t["other_max"] for t in T), default=0.0), 4),
                   arms_max_rad=round(max((t["arms_max"] for t in T), default=0.0), 4),
                   late_p99_ms=round(1e3 * sorted(servo.late)[int(0.99 * (len(servo.late) - 1))], 2) if servo.late else None,
                   stops=servo.stops)
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, time.strftime("%Y%m%d_%H%M%S") + ".json")
    with open(out, "w") as f:
        json.dump(rec, f, default=str)
    print(json.dumps({k: rec[k] for k in ("ok", "why", "joint", "amp", "peak_rad_s", "moved_max_rad", "lag_max_rad",
                                          "other_body_max_rad", "arms_max_rad", "late_p99_ms", "health_after")}))
    print("record:", out)


if __name__ == "__main__":
    main()
