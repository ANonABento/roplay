"""A1 stop test: does a stop halt the arm in < 400 ms? (runs ON the Thor; the arm moves a little)

    source ~/app/env.sh ~/app && python3 stop_test.py            # right arm, elbow + wrist, 5 pauses + 1 STOP

One or two right-arm joints swing slowly in place (+-AMP rad around where they are now, up to
~0.25 rad/s: the arm's own speed range, the hand stays within a few cm). A helper thread closes the
motion gate at random moments, the way the console's PAUSE / STOP buttons do (same files, same
path). Each hold is timed by the Servo: from the moment the gate closed to the arm's last
movement (seen_ms + settle_ms), and how far it went after the hold was seen. PAUSEs are reopened
by the test itself (only its own: an operator's pause stays); the last one is a real STOP, which
latches: press START (or RESET) on the console afterwards.

Pass: every stop under 400 ms. Saved to $ROPLAY_DATA/a1/stop_test_<time>.json.
"""

import argparse
import json
import math
import os
import random
import threading
import time

import motion_gate
from g2common import ARM_L, ARM_R, Servo, gdk, health, positions
from motion_gate import MotionStopped

LIMIT_MS = 400.0
REASON = "stop test"

ap = argparse.ArgumentParser()
ap.add_argument("--side", choices=["left", "right"], default="right")
ap.add_argument("--joints", default="4,7", help="arm joint numbers (1-7) to swing")
ap.add_argument("--amp", type=float, default=0.10, help="rad, each side of where the joint is")
ap.add_argument("--period", type=float, default=2.5, help="s per swing (peak speed = 2 pi amp / period)")
ap.add_argument("--pauses", type=int, default=5)
args = ap.parse_args()
assert args.amp <= 0.15, "keep it small"
assert 2 * math.pi * args.amp / args.period <= 0.3, "faster than the 0.3 rad/s cap"

ARM = ARM_R if args.side == "right" else ARM_L
names = [ARM[int(k) - 1] for k in args.joints.split(",")]
done = threading.Event()


def closer():
    """Close the gate at random moments mid-swing: pauses (reopened after 1 s), then one STOP."""
    time.sleep(2.0)
    for k in range(args.pauses + 1):
        if done.is_set():
            return
        time.sleep(random.uniform(0.8, 2.2))  # lands anywhere in the swing, fast or slow part
        if k == args.pauses:
            motion_gate.stop(REASON)
            return
        motion_gate.pause(REASON)
        time.sleep(1.2)  # longer than Servo.PROBE_S, so the stop is fully measured
        st = motion_gate.state()
        if st is None or st != ("pause", REASON):
            print(f"[stop test] gate is {st}: not mine to open; ending", flush=True)
            done.set()
            return
        motion_gate.rearm()


with gdk() as g:
    robot = g.Robot()
    if bad := health(robot):
        raise SystemExit(f"robot not healthy: {bad}")
    if (st := motion_gate.state()) is not None:
        raise SystemExit(f"the motion gate is closed ({st[0]}: {st[1]}): open it (console START) first")
    q0 = positions(robot, names)
    servo = Servo(robot, names, max_vel=0.3)
    print(f"[stop test] swinging {', '.join(names)} +-{args.amp} rad at up to "
          f"{2 * math.pi * args.amp / args.period:.2f} rad/s; {args.pauses} pauses then a STOP", flush=True)
    threading.Thread(target=closer, daemon=True).start()
    t0, ended = servo.clock(), "timeout"
    try:
        while servo.clock() - t0 < 60:
            t = servo.clock() - t0
            ease = min(1.0, t / 1.0)  # first second: grow the swing in from zero
            servo.send([q + ease * args.amp * math.sin(2 * math.pi * t / args.period) for q in q0])
            if done.is_set():
                ended = "gate taken by someone else"
                break
    except MotionStopped as e:
        ended = f"STOP: {e}"
    done.set()
    after = health(robot)

stops = servo.stops
for s in stops:
    s["halt_ms"] = s["seen_ms"] + s["settle_ms"]
ok = len(stops) == args.pauses + 1 and all(s["halt_ms"] < LIMIT_MS for s in stops) and not after
late = sorted(servo.late)
res = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "joints": names, "amp": args.amp, "period": args.period,
       "ended": ended, "stops": stops, "limit_ms": LIMIT_MS, "ok": ok, "health_after": after,
       "tick_late_p99_ms": round(late[int(0.99 * (len(late) - 1))] * 1e3, 2) if late else None}
for s in stops:
    print(f"  {s['kind']:5s} at {s['speed']:.2f} rad/s: seen {s['seen_ms']:.0f} ms after the gate closed, "
          f"arm still {s['settle_ms']:.0f} ms after that -> halted in {s['halt_ms']:.0f} ms, "
          f"{s['travel_mrad']:.1f} mrad of travel", flush=True)
worst = max((s["halt_ms"] for s in stops), default=float("nan"))
print(f"[stop test] {'PASS' if ok else 'FAIL'}: {len(stops)} stops, worst {worst:.0f} ms (limit {LIMIT_MS:.0f}); "
      f"ended by {ended}; health {after or 'OK'}", flush=True)
out = os.path.join(os.environ.get("ROPLAY_DATA", "/data/roplay"), "a1", time.strftime("stop_test_%Y%m%d_%H%M%S.json"))
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w") as f:
    json.dump(res, f, indent=1)
print(f"[log] {out}", flush=True)
