"""The G2's 7 RGB LED strips through the vendor GDK (Interaction.set_led_strips). Run on the Thor:

    source ~/app/env.sh ~/app && python3 leds.py identify          # light each strip in turn, 6 s each
    source ~/app/env.sh ~/app && python3 leds.py show head 0 200 255 --mode sine --seconds 30

Strips (GDK 4.1.5 LedStripId): chassis_front, chassis_left, chassis_right, chest_left,
chest_right, back, head. Modes: hold, sync (solid), sequence, reverse, triangle, flash, sine.
Speed is the animation period in 25 ms units (0-255).

While we hold LED control the robot does NOT show its own fault / e-stop / low-battery warnings
on the strips or the screen (GDK docs), so every command here releases control when it ends.
"""

from __future__ import annotations

import argparse
import time

STRIPS = ["chassis_front", "chassis_left", "chassis_right", "chest_left", "chest_right", "back", "head"]
MODES = {"hold": "kHold", "sync": "kSync", "sequence": "kSequence", "reverse": "kReverseSequence",
         "triangle": "kTriangleBreath", "flash": "kFlash", "sine": "kSineBreath"}
_ID = {"chassis_front": "kChassisFront", "chassis_left": "kChassisLeft", "chassis_right": "kChassisRight",
       "chest_left": "kChestLeft", "chest_right": "kChestRight", "back": "kBack", "head": "kHead"}


class Leds:
    def __init__(self):
        import agibot_gdk as g

        self.g = g
        if g.gdk_init() != g.GDKRes.kSuccess:
            raise RuntimeError("gdk_init failed")
        time.sleep(1.0)
        self.ia = g.Interaction()
        self.ia.init_led_strip_control()

    def set(self, strip: str, rgb, mode: str = "sync", speed: int = 40) -> None:
        g = self.g
        c = g.LedStripControl()
        c.strip_id = getattr(g.LedStripId, _ID[strip])
        c.mode = getattr(g.LedStripMode, MODES[mode])
        c.red, c.green, c.blue = (int(v) for v in rgb)
        c.speed = int(speed)
        self.ia.set_led_strips([c])

    def close(self) -> None:
        try:
            self.ia.release_led_strip_control()
        finally:
            self.g.gdk_release()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("identify")
    i.add_argument("--seconds", type=float, default=6)
    s = sub.add_parser("show")
    s.add_argument("strip", choices=STRIPS)
    s.add_argument("rgb", nargs=3, type=int)
    s.add_argument("--mode", choices=list(MODES), default="sync")
    s.add_argument("--speed", type=int, default=40)
    s.add_argument("--seconds", type=float, default=20)
    a = ap.parse_args(argv)
    leds = Leds()
    try:
        if a.cmd == "identify":
            colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255), (255, 0, 0), (0, 255, 0), (0, 200, 255)]
            for name, rgb in zip(STRIPS, colors):
                print(f"{name:14s} {rgb} flashing", flush=True)
                for other in STRIPS:
                    leds.set(other, (0, 0, 0))
                leds.set(name, rgb, "flash", 12)
                time.sleep(a.seconds)
            for other in STRIPS:
                leds.set(other, (0, 0, 0))
        else:
            leds.set(a.strip, a.rgb, a.mode, a.speed)
            time.sleep(a.seconds)
    finally:
        leds.close()  # hand the strips back: the robot's own warnings need them


if __name__ == "__main__":
    main()
