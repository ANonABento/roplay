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

Command lookahead A/B (docs/research/arm_lookahead.md; default off, the swing exactly as before):

    python3 stop_test.py --ramp --cap 1.0 --joints 1,4 --amp 0.15 --track                 # A: as planned
    python3 stop_test.py --ramp --cap 1.0 --joints 1,4 --amp 0.15 --track --lookahead     # B: sent ~78 ms early

--lookahead [1 | joint | seconds] sends each joint its swing that much early (arm_lookahead.py: the fitted delay;
the lead fades in over 2 s after the swing's 1 s ease-in, and the command's peak speed is checked under the cap
before anything moves). Each hold then also records `lag_plan` (the arm behind the swing as planned) next to
`lag` (behind what was sent). --track reads the joints every 2nd tick in the tick's slack and saves the
tracking error against the plan and against the command (`track` in the JSON, the samples in *_trace.json); each
hold's own tick is always a row (its reading: the one the hold was taken at), since scripts/speed_ramp_check.py
rolls the stop out from it.

Each hold's speed (12-08): `speed` is the COMMAND's speed on the tick the hold was seen (kept for older readers;
the same number is also saved as `cmd_speed`). With --lookahead the command runs ~78 ms ahead of the arm, so near
a swing's turnaround the command is already slow while the arm still moves fast (12-08: 0.02 rad/s recorded, the
arm at ~1.5). `arm_speed` is the arm's MEASURED speed as the hold was seen (fastest joint): with --track a short
least-squares finite difference over the joint readings of the last ARM_SPEED_WINDOW_S (45 ms) plus the reading
the hold was taken at (g2math.arm_speed_fit; `arm_speed_src` "fd"); without --track the joints are read once at
the hold and the HAL's own joint velocity is used ("hal"). `arm_speed_hal` (the HAL's velocity, read in the hold
tick's slack) is saved either way. scripts/speed_ramp_check.py uses `arm_speed` for its speed rules when present.

This script is the only one that may: `g2common.Servo.allow_ramp` refuses any other program, any cap above
Servo.RAMP_MAX_VEL (g2math.RAMP_CEILING: the vendor's fastest rated arm joint, 4.7 rad/s, a code constant) and any
confirmation but the one typed here (stdin must be a terminal). The ramp may go above HARD_CEILING (2.0) on purpose:
its passing stops, recorded in the profile (speed_caps.measured_stops), are the evidence that lifts it
(docs/research/vendor_envelope_1212.md, robot-day steps). Each swung joint runs at most its own rated speed
(g2math.ramp_joint_cap), and the swing's acceleration stays inside the joint's rated one (g2math.VENDOR_ARM_ACC):
without --amp the swing is the smallest that does (at least AMP_DEFAULT); a given --amp may be larger than AMP_SMALL
only as far as that acceleration needs. The whole swing must sit inside the joints' safe range. A ramp run needs the console's dead-man (no ROPLAY_NO_DEADMAN opt-out), checked on every tick;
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

import arm_lookahead
import motion_gate
from g2common import ARM_L, ARM_R, Servo, gdk, health, joints, positions, ramp_phrase
from g2math import VENDOR_ARM_ACC, arm_speed_fit, ramp_joint_cap, swing_amp_for
from motion_gate import MotionStopped

LIMIT_MS = 400.0  # = the profile's speed_caps.stop_pass_s (a test pins them)
REASON = "stop test"
AMP_DEFAULT = 0.10  # rad: the swing's default size (each side of where the joint is)
AMP_SMALL = 0.15  # rad: "keep it small" -- a larger swing only where the rated acceleration needs it (module doc)
PEAK_SHARE = 5 / 6  # the default swing peaks at this share of the cap (2.5 s period at 0.3 and AMP_DEFAULT)

ap = argparse.ArgumentParser()
ap.add_argument("--side", choices=["left", "right"], default="right")
ap.add_argument("--joints", default="4,7", help="arm joint numbers (1-7) to swing")
ap.add_argument("--amp", type=float, default=None,
                help=f"rad, each side of where the joint is (default: {AMP_DEFAULT}, or the smallest swing whose "
                     f"acceleration stays inside the joints' rated one)")
ap.add_argument("--period", type=float, default=None,
                help="s per swing (peak speed = 2 pi amp / period); default: a peak of 5/6 of the cap (2.5 s at 0.3)")
ap.add_argument("--pauses", type=int, default=5)
ap.add_argument("--cap", type=float, default=0.3, help="rad/s, the step cap this test runs at (above 0.3: --ramp)")
ap.add_argument("--ramp", action="store_true",
                help="the robot-day speed ramp: allow --cap above 0.3 (up to each swung joint's rated speed, "
                     "Servo.RAMP_MAX_VEL at most), after a typed confirmation")
ap.add_argument("--lookahead", nargs="?", const="1", default=None,
                help="send the swing ahead of its plan by the arm's fitted lag (1 = shared 78 ms, joint = per joint, "
                     "or seconds); default off")
ap.add_argument("--track", action="store_true", help="read the joints every 2nd tick: tracking error vs plan / command")
args = ap.parse_args()
KS = [int(k) for k in args.joints.split(",")]
assert 0 < args.cap, "a cap is a speed"
RAMP = args.cap > Servo.MAX_VEL
if RAMP and not args.ramp:
    raise SystemExit(f"--cap {args.cap} is above the {Servo.MAX_VEL} rad/s rule: only the speed ramp runs there (--ramp)")
if RAMP and args.cap > Servo.RAMP_MAX_VEL:
    raise SystemExit(f"--cap {args.cap}: the ramp's ceiling is {Servo.RAMP_MAX_VEL} rad/s")
if RAMP and args.cap > min(ramp_joint_cap(k) for k in KS):
    raise SystemExit(f"--cap {args.cap}: joint(s) {args.joints} are rated to "
                     f"{min(ramp_joint_cap(k) for k in KS)} rad/s (g2math.VENDOR_ARM_VEL)")
ACC = min(VENDOR_ARM_ACC[k - 1] for k in KS)  # rad/s^2: the swung joints' rated acceleration (the smallest)
# the swing the rated acceleration needs at the default peak (a sine of amplitude A peaking at v accelerates v^2 / A)
NEED = swing_amp_for(args.cap * PEAK_SHARE, ACC)
if args.amp is None:
    args.amp = max(AMP_DEFAULT, NEED)
if args.period is None:
    args.period = 2 * math.pi * args.amp / (args.cap * PEAK_SHARE)
assert args.amp <= max(AMP_SMALL, NEED) + 1e-9, (
    f"keep it small: {args.amp} rad is more than {AMP_SMALL} and more than the {NEED:.3f} rad the joints' rated "
    f"acceleration needs at this cap")
_acc = args.amp * (2 * math.pi / args.period) ** 2
assert _acc <= ACC + 1e-9, (f"the swing accelerates at {_acc:.1f} rad/s^2, over the joints' rated {ACC} "
                            f"(g2math.VENDOR_ARM_ACC): a larger --amp or a longer --period")
assert 2 * math.pi * args.amp / args.period <= args.cap + 1e-9, f"faster than the {args.cap} rad/s cap"
assert 2 * math.pi * args.amp / args.period <= 0.3 or RAMP, "faster than the 0.3 rad/s cap"

ARM = ARM_R if args.side == "right" else ARM_L
names = [ARM[k - 1] for k in KS]
done = threading.Event()
EASE_S, LEAD_RAMP_S = 1.0, 2.0  # the swing grows in over 1 s; the lookahead's lead fades in over the next 2 s
TAUS = arm_lookahead.taus(names, args.lookahead) if args.lookahead is not None else None
if TAUS is not None:  # the command's peak speed (1 ms grid over the whole run) must stay under the cap
    def _peak(tau, h=1e-3):
        c = [arm_lookahead.sine_command(k * h, 0.0, args.amp, args.period, tau, EASE_S, LEAD_RAMP_S)[1]
             for k in range(int(62.0 / h))]
        return max(abs(b - a) for a, b in zip(c, c[1:])) / h
    peak = max(_peak(t) for t in set(TAUS))
    assert peak <= args.cap + 1e-9, f"the advanced swing peaks at {peak:.3f} rad/s, over the {args.cap} cap"
    print(f"[stop test] LOOKAHEAD {args.lookahead}: leads {[round(t * 1e3) for t in TAUS]} ms; command peak "
          f"{peak:.3f} rad/s (cap {args.cap})", flush=True)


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
    if out := [n for n, q, (lo, hi) in zip(names, q0, servo.lim) if not (lo <= q - args.amp and q + args.amp <= hi)]:
        raise SystemExit(f"the +-{args.amp:.3f} rad swing leaves the safe range of {', '.join(out)}: move the arm "
                         f"first or swing less; nothing moved")
    if RAMP:
        servo.allow_ramp(args.cap, typed)  # refuses anything but this script, a cap <= 2.0, the phrase, a dead-man
    print(f"[stop test] swinging {', '.join(names)} +-{args.amp} rad at up to "
          f"{2 * math.pi * args.amp / args.period:.2f} rad/s; {args.pauses} pauses then a STOP", flush=True)
    trace, tick, now_t = [], [0], [0.0]
    recent, at_hold, seen = [], [], [None]  # (perf_counter, q) of the --track reads; per hold: the arm's speed

    def on_slack(slack_s):  # logging only, in this tick's slack: never delays a command
        p = servo.probe
        new_hold = p is not None and p is not seen[0]
        if new_hold:  # a hold was taken this tick: how fast was the ARM going?
            seen[0] = p
            js = joints(robot)
            hal = max(abs(float(js[n].get("velocity", 0.0))) for n in names)
            fd = arm_speed_fit(recent + [(p["t0"], p["q0"])], p["t0"]) if args.track else None
            at_hold.append({"arm_speed": fd if fd is not None else hal,
                            "arm_speed_src": "fd" if fd is not None else "hal", "arm_speed_hal": hal})
        if not args.track:
            return
        tick[0] += 1  # --track: the joints every 2nd tick
        if new_hold and (tick[0] % 2 or slack_s < 0.004):
            # the hold's own row always (speed_ramp_check's rollout starts from it; a STOP's trace ends here): its
            # reading is the one the hold was taken at (no extra read in a short slack)
            trace.append([round(now_t[0], 4), True] + list(servo.plan or servo.cmd) + list(servo.cmd) + list(p["q0"]))
            return
        if tick[0] % 2 or slack_s < 0.004:
            return
        ta = time.perf_counter()
        q = positions(robot, names)
        if servo.held is None:
            recent.append(((ta + time.perf_counter()) / 2, q))
            del recent[:-8]
        trace.append([round(now_t[0], 4), servo.held is not None] + list(servo.plan or servo.cmd)
                     + list(servo.cmd) + q)
    servo.on_slack = on_slack
    threading.Thread(target=closer, daemon=True).start()
    t0, ended = servo.clock(), "timeout"
    try:
        while servo.clock() - t0 < 60:
            t = servo.clock() - t0
            now_t[0] = t
            if TAUS is None:
                ease = min(1.0, t / 1.0)  # first second: grow the swing in from zero
                servo.send([q + ease * args.amp * math.sin(2 * math.pi * t / args.period) for q in q0])
            else:  # the same swing as the plan; each joint sent its lead early
                pc = [arm_lookahead.sine_command(t, q, args.amp, args.period, tau, EASE_S, LEAD_RAMP_S)
                      for q, tau in zip(q0, TAUS)]
                servo.plan = [p for p, _ in pc]
                servo.send([c for _, c in pc])
            if done.is_set():
                ended = "gate taken by someone else"
                break
    except MotionStopped as e:
        ended = f"STOP: {e}"
    done.set()
    after = health(robot)

stops = servo.stops
for s, a in zip(stops, at_hold):  # one probe per hold, in order
    s.update(a)
for s in stops:
    s["halt_ms"] = s["seen_ms"] + s["settle_ms"]
    s["cmd_speed"] = s["speed"]  # `speed`: the command's (compatibility); `arm_speed`: the arm's, measured
ok = len(stops) == args.pauses + 1 and all(s["halt_ms"] < LIMIT_MS for s in stops) and not after
late = sorted(servo.late)
res = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "vel_ff": Servo.vel_ff, "joints": names, "amp": args.amp, "period": args.period,
       "speed_cap_rad_s": round(servo.ceiling() if RAMP else min(args.cap, Servo.MAX_VEL), 3), "ramp": RAMP,
       "peak_rad_s": round(2 * math.pi * args.amp / args.period, 3),
       "ended": ended, "stops": stops, "limit_ms": LIMIT_MS, "ok": ok, "health_after": after,
       "tick_late_p99_ms": round(late[int(0.99 * (len(late) - 1))] * 1e3, 2) if late else None}
if TAUS is not None:
    res["lookahead"] = {"mode": args.lookahead, "tau_s": TAUS, "ramp_s": LEAD_RAMP_S}
if args.track:
    J = len(names)
    # steady swing only: after the ease-in and the lead's fade-in, not in a hold nor the second after one
    hold_t = [r[0] for r in trace if r[1]]
    keep = [r for r in trace if r[0] > EASE_S + LEAD_RAMP_S + 0.5 and not r[1]
            and not any(0.0 <= r[0] - h < 1.0 for h in hold_t)]

    def _err(rows, a):
        e = [max(abs(r[a + j] - r[2 + 2 * J + j]) for j in range(J)) for r in rows]
        return (round(max(e) * 1e3, 1), round(math.sqrt(sum(x * x for x in e) / len(e)) * 1e3, 1)) if e else (None, None)

    (pm, pr), (cm, cr) = _err(keep, 2), _err(keep, 2 + J)
    res["track"] = {"samples": len(keep), "plan_max_mrad": pm, "plan_rms_mrad": pr, "cmd_max_mrad": cm,
                    "cmd_rms_mrad": cr}
    print(f"[stop test] tracking (steady swing, {len(keep)} samples, worst joint): arm vs PLAN max {pm} / rms {pr} "
          f"mrad; arm vs COMMAND max {cm} / rms {cr} mrad", flush=True)
for s in stops:
    print(f"  {s['kind']:5s} at {s.get('arm_speed', s['speed']):.2f} rad/s (arm; command {s['speed']:.2f}): seen {s['seen_ms']:.0f} ms after the gate closed, "
          f"arm still {s['settle_ms']:.0f} ms after that -> halted in {s['halt_ms']:.0f} ms, "
          f"{s['travel_mrad']:.1f} mrad of travel"
          + (f"; behind the plan {s['lag_plan'] * 1e3:.1f} mrad (the command {s['lag'] * 1e3:.1f})" if "lag_plan" in s else ""),
          flush=True)
worst = max((s["halt_ms"] for s in stops), default=float("nan"))
print(f"[stop test] {'PASS' if ok else 'FAIL'}: {len(stops)} stops, worst {worst:.0f} ms (limit {LIMIT_MS:.0f}); "
      f"ended by {ended}; health {after or 'OK'}", flush=True)
out = os.path.join(os.environ.get("ROPLAY_DATA", "/data/roplay"), "a1", time.strftime("stop_test_%Y%m%d_%H%M%S.json"))
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w") as f:
    json.dump(res, f, indent=1)
print(f"[log] {out}", flush=True)
if args.track:
    with open(out[:-5] + "_trace.json", "w") as f:
        json.dump({"joints": names, "columns": ["t", "held"] + [f"plan_{n}" for n in names] + [f"cmd_{n}" for n in names]
                   + [f"q_{n}" for n in names], "rows": trace}, f)
