"""Character-layer checks for RoPlay: TTS, LED strips, and a small head motion.

    python3 character.py tts "Hi, I'm ready to take your order"
    python3 character.py led head 255 120 0 [--mode <LedStripMode name>] [--secs 3]
    python3 character.py nod --joint 2 --amp 0.1      # head joint idx1<j>, there and back

Does not change the robot's language, volume, wake-up or display settings (those persist).
"""

import argparse
import time

import motion_gate
from g2common import HEAD, gdk, health, positions, safe_limits

ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
p_tts = sub.add_parser("tts")
p_tts.add_argument("text")
p_led = sub.add_parser("led")
p_led.add_argument("strip")
p_led.add_argument("rgb", type=int, nargs=3)
p_led.add_argument("--mode", default=None)
p_led.add_argument("--secs", type=float, default=3.0)
p_nod = sub.add_parser("nod")
p_nod.add_argument("--joint", type=int, choices=[1, 2, 3], default=2)
p_nod.add_argument("--amp", type=float, default=0.1)
p_nod.add_argument("--vel", type=float, default=0.3)
args = ap.parse_args()

with gdk() as g:
    if args.cmd == "tts":
        g.Interaction().play_tts(args.text)
        time.sleep(max(2.0, 0.08 * len(args.text)))
        print("played")

    elif args.cmd == "led":
        ia = g.Interaction()
        ids = {n.lower(): n for n in dir(g.LedStripId) if n.startswith("k")}
        modes = [n for n in dir(g.LedStripMode) if n.startswith("k")]
        sid = next((ids[k] for k in ids if args.strip.lower() in k), None)
        assert sid, f"strip must match one of {list(ids.values())}"
        mode = args.mode or ("kHold" if "kHold" in modes else modes[0])  # kHold = steady colour
        print(f"strip={sid} mode={mode} (modes: {modes})")
        ia.init_led_strip_control()
        try:
            c = g.LedStripControl()
            c.strip_id, c.mode = getattr(g.LedStripId, sid), getattr(g.LedStripMode, mode)
            c.red, c.green, c.blue, c.speed = *args.rgb, 20
            print("set_led_strips ->", ia.set_led_strips([c]))
            time.sleep(args.secs)
        finally:
            ia.release_led_strip_control()

    elif args.cmd == "nod":
        robot = g.Robot()
        bad = health(robot)
        assert not bad, bad
        assert abs(args.amp) <= 0.2
        assert args.vel <= 0.5
        h0 = positions(robot, HEAD)
        name = HEAD[args.joint - 1]
        lo, hi = safe_limits(robot)[name]
        tgt = list(h0)
        tgt[args.joint - 1] = min(max(h0[args.joint - 1] + args.amp, lo), hi)
        print(f"{name}: {h0[args.joint - 1]:+.4f} -> {tgt[args.joint - 1]:+.4f}")
        from g2math import head_command_vel  # args.vel is the real peak (12-10: the vendor's speed is ~a mean)

        motion_gate.check()
        motion_gate.require_deadman()
        motion_gate.wait_head()  # (12-11) another process's head move (an eyes sweep coming back) first
        robot.move_head_joint(tgt, [head_command_vel(args.vel)] * 3)
        print("  at:", [round(x, 4) for x in positions(robot, HEAD)])
        motion_gate.check()
        robot.move_head_joint(h0, [head_command_vel(args.vel)] * 3)
        print("  back:", [round(x, 4) for x in positions(robot, HEAD)], "health:", health(robot) or "OK")
