"""Probe: does the vendor's head servo stream (Robot.move_head_joint_servo) move the head smoothly? (robot 12-12)

    bash roplay/runtime/g2/head_servo_probe.sh [--amp 0.05] [--secs 2.0] [--joint 1]

Why: the one-shot head move (move_head_joint) blocks for its whole move, >= ~1.4 s however short (12-12 nod record:
31 moves, mean 1.36 s, max 2.3 s), so head gestures play in stop-go chunks, and from a second thread beside the arm
stream it broke the GDK (uuid mismatch, SIGSEGV, a hang). The GDK also has move_head_joint_servo(positions,
control_period): if it tracks a stream, the head can stream in the arm's own loop.

What it does: one head joint (default 1, the turn) out by --amp and back on a min-jerk curve over --secs each way, at
CONTROL_PERIOD_S, from the head's measured pose; the other two head joints held where they are. Every tick: the gate
(a STOP or PAUSE ends it), the dead-man, a per-tick step cap (NEAR cap), the safe range. It stops at once if the
vendor call returns non-zero or the head lags its command by more than LAG_STOP_RAD. Then it waits SETTLE_S and
writes the record: per-tick commanded / measured, the call's time, return codes, the lag.
Nothing else moves; the arms are not commanded.
"""

import argparse
import json
import os
import time

import motion_gate
from g2common import HEAD, gdk, health, positions, safe_limits
from g2math import NEAR_VEL

CONTROL_PERIOD_S = 0.01  # 100 Hz, the arm stream's rate
LAG_STOP_RAD = 0.03  # measured farther than this from the command: stop (a stream that is not tracked)
SETTLE_S = 1.0  # after the last tick: does the head hold, drift or snap?
AMP_MAX_RAD = 0.1  # the probe is small by construction
SECS_MIN = 1.0


def min_jerk(s: float) -> float:
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--amp", type=float, default=0.05)
    ap.add_argument("--secs", type=float, default=2.0)
    ap.add_argument("--joint", type=int, choices=[1, 2, 3], default=1)
    ap.add_argument("--out", default=os.path.join(os.environ.get("ROPLAY_DATA", "/data/roplay"), "head_servo_probe"))
    a = ap.parse_args()
    assert 0 < abs(a.amp) <= AMP_MAX_RAD, f"--amp must be within {AMP_MAX_RAD} rad"
    assert a.secs >= SECS_MIN, f"--secs must be at least {SECS_MIN}"
    peak = 1.875 * abs(a.amp) / a.secs  # min-jerk peak speed
    assert peak <= NEAR_VEL, f"peak {peak:.3f} rad/s over the NEAR cap {NEAR_VEL}"
    step_cap = NEAR_VEL * CONTROL_PERIOD_S

    rec = {"amp": a.amp, "secs": a.secs, "joint": HEAD[a.joint - 1], "period_s": CONTROL_PERIOD_S,
           "peak_rad_s": round(peak, 4), "ticks": [], "ok": False}
    with gdk() as g:
        robot = g.Robot()
        bad = health(robot)
        assert not bad, bad
        h0 = positions(robot, HEAD)
        lo, hi = safe_limits(robot)[HEAD[a.joint - 1]]
        j = a.joint - 1
        assert lo <= h0[j] + a.amp <= hi, f"{HEAD[j]} {h0[j]:+.4f} + {a.amp} leaves [{lo:+.4f}, {hi:+.4f}]"
        rec["start"] = h0
        n = int(round(a.secs / CONTROL_PERIOD_S))
        path = [min_jerk(k / n) for k in range(n + 1)] + [1 - min_jerk(k / n) for k in range(1, n + 1)]
        motion_gate.check()
        motion_gate.require_deadman()
        motion_gate.wait_head()
        motion_gate.own_motion("head_servo_probe")
        motion_gate.head_moving("head_servo_probe", time.time() + 2 * a.secs + 5)
        prev = list(h0)
        t0 = time.monotonic()
        why = "done"
        try:
            for k, s in enumerate(path):
                motion_gate.check()
                if d := motion_gate.deadman():
                    why = f"dead-man: {d}"
                    break
                cmd = list(h0)
                cmd[j] = h0[j] + a.amp * s
                assert max(abs(x - y) for x, y in zip(cmd, prev)) <= step_cap + 1e-9, "step over the cap"
                c0 = time.monotonic()
                rc = robot.move_head_joint_servo(cmd, CONTROL_PERIOD_S)
                call_ms = (time.monotonic() - c0) * 1e3
                meas = positions(robot, HEAD)
                rec["ticks"].append({"t": round(time.monotonic() - t0, 4), "cmd": [round(x, 5) for x in cmd],
                                     "meas": [round(x, 5) for x in meas], "rc": rc, "call_ms": round(call_ms, 2)})
                if rc not in (0, None):
                    why = f"vendor returned {rc} at tick {k}"
                    break
                if abs(meas[j] - cmd[j]) > LAG_STOP_RAD:
                    why = f"head {abs(meas[j] - cmd[j]):.3f} rad behind its command at tick {k}"
                    break
                prev = cmd
                time.sleep(max(0.0, t0 + (k + 1) * CONTROL_PERIOD_S - time.monotonic()))
            settle = []
            t1 = time.monotonic()
            while time.monotonic() - t1 < SETTLE_S:
                settle.append([round(x, 5) for x in positions(robot, HEAD)])
                time.sleep(CONTROL_PERIOD_S)
            rec["settle"] = settle
        except motion_gate.MotionStopped as e:
            why = f"gate: {e}"
        finally:
            motion_gate.head_still()
            motion_gate.release_motion()
        ticks = rec["ticks"]
        moved = max((abs(t["meas"][j] - h0[j]) for t in ticks), default=0.0)
        lag = max((abs(t["meas"][j] - t["cmd"][j]) for t in ticks), default=0.0)
        calls = sorted(t["call_ms"] for t in ticks)
        rec.update(ok=why == "done", why=why, moved_max_rad=round(moved, 4), lag_max_rad=round(lag, 4),
                   call_ms={"p50": calls[len(calls) // 2] if calls else None, "max": calls[-1] if calls else None},
                   end=positions(robot, HEAD), health_after=health(robot))
    os.makedirs(a.out, exist_ok=True)
    path_out = os.path.join(a.out, time.strftime("%Y%m%d_%H%M%S") + ".json")
    with open(path_out, "w") as f:
        json.dump(rec, f)
    print(json.dumps({k: rec[k] for k in ("ok", "why", "joint", "amp", "peak_rad_s", "moved_max_rad", "lag_max_rad",
                                          "call_ms", "start", "end", "health_after")}))
    print("record:", path_out)


if __name__ == "__main__":
    main()
