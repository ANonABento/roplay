"""A1 stop test: does a stop halt the arm in < 400 ms? (runs ON the Thor; the arm moves a little)

    source ~/app/env.sh ~/app && python3 stop_test.py            # right arm, elbow + wrist, 5 pauses + 1 STOP

One or two right-arm joints swing slowly in place (+-AMP rad around where they are now, up to
~0.25 rad/s: the arm's own speed range, the hand stays within a few cm). A helper thread closes the
motion gate at random moments, the way the console's PAUSE / STOP buttons do (same files, same
path). Each hold is timed by the Servo: from the moment the gate closed to the arm's last
movement (seen_ms + settle_ms), and how far it went after the hold was seen. PAUSEs are reopened
by the test itself (only its own: an operator's pause stays); the last one is a real STOP, which
latches: press START (or RESET) on the console afterwards.

Pass: every stop under 400 ms. Saved to $ROPLAY_DATA/a1/stop_test_<time>.json, with the cap it ran at
(`speed_cap_rad_s`: the console's Ramp page reads it).

The robot-day speed ramp (docs/robot_day_runbook.md section M) runs this test above 0.3 rad/s:

    python3 stop_test.py --ramp --cap 0.5 --joints 1,2,4      # then type "RAMP 0.50 EMPTY" at the prompt

This script is the only one that may: `g2common.Servo.allow_ramp` refuses any other program, any cap above
Servo.RAMP_MAX_VEL (2.0 rad/s, a code constant) and any confirmation but the one typed here (stdin must be
a terminal). A ramp run needs the console's dead-man (no ROPLAY_NO_DEADMAN opt-out), checked on every tick;
the motion gate is checked on every tick as always. The workspace must be empty (nobody near the arm,
nothing it can reach): the operator confirms it by typing the phrase. Without --ramp the cap stays <= 0.3.
"""

import argparse
import json
import math
import os
import random
import sys
import threading
import time

import motion_gate
from g2common import ARM_L, ARM_R, Servo, gdk, health, positions, ramp_phrase
from motion_gate import MotionStopped

LIMIT_MS = 400.0
REASON = "stop test"

ap = argparse.ArgumentParser()
ap.add_argument("--side", choices=["left", "right"], default="right")
ap.add_argument("--joints", default="4,7", help="arm joint numbers (1-7) to swing")
ap.add_argument("--amp", type=float, default=0.10, help="rad, each side of where the joint is")
ap.add_argument("--period", type=float, default=None,
                help="s per swing (peak speed = 2 pi amp / period); default: a peak of 5/6 of the cap (2.5 s at 0.3)")
ap.add_argument("--pauses", type=int, default=5)
ap.add_argument("--cap", type=float, default=0.3, help="rad/s, the step cap this test runs at (above 0.3: --ramp)")
ap.add_argument("--ramp", action="store_true",
                help="the robot-day speed ramp: allow --cap above 0.3 (up to 2.0), after a typed confirmation")
args = ap.parse_args()
if args.period is None:
    args.period = 2 * math.pi * args.amp / (args.cap * 5 / 6)
assert args.amp <= 0.15, "keep it small"
assert 0 < args.cap, "a cap is a speed"
assert 2 * math.pi * args.amp / args.period <= args.cap + 1e-9, f"faster than the {args.cap} rad/s cap"
RAMP = args.cap > Servo.MAX_VEL
if RAMP and not args.ramp:
    raise SystemExit(f"--cap {args.cap} is above the {Servo.MAX_VEL} rad/s rule: only the speed ramp runs there (--ramp)")
if RAMP and args.cap > Servo.RAMP_MAX_VEL:
    raise SystemExit(f"--cap {args.cap}: the ramp's ceiling is {Servo.RAMP_MAX_VEL} rad/s")
assert 2 * math.pi * args.amp / args.period <= 0.3 or RAMP, "faster than the 0.3 rad/s cap"

ARM = ARM_R if args.side == "right" else ARM_L
names = [ARM[int(k) - 1] for k in args.joints.split(",")]
done = threading.Event()


def confirm_ramp() -> str:
    """The operator's typed confirmation (a terminal only: nothing piped or scripted)."""
    if not sys.stdin.isatty():
        raise SystemExit("the ramp needs the confirmation typed at the console (stdin is not a terminal)")
    phrase = ramp_phrase(args.cap)
    print(f"[stop test] SPEED RAMP at {args.cap:.2f} rad/s (the rule is {Servo.MAX_VEL}). Before typing:\n"
          f"  - the workspace is EMPTY: nobody within the clear radius of the step (runbook M), nothing the arm reaches;\n"
          f"  - the hardware E-stop is in someone's hand, the console STOP within reach, the console driving (dead-man).\n"
          f"Type exactly '{phrase}' to run it, anything else to quit:", flush=True)
    typed = input("> ").strip()
    if typed != phrase:
        raise SystemExit(f"not confirmed ({typed!r}): nothing moved")
    return typed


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
    typed = confirm_ramp() if RAMP else None
    servo = Servo(robot, names, max_vel=min(args.cap, Servo.MAX_VEL))
    if RAMP:
        servo.allow_ramp(args.cap, typed)  # refuses anything but this script, a cap <= 2.0, the phrase, a dead-man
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
       "speed_cap_rad_s": round(servo.ceiling() if RAMP else min(args.cap, Servo.MAX_VEL), 3), "ramp": RAMP,
       "peak_rad_s": round(2 * math.pi * args.amp / args.period, 3),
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
