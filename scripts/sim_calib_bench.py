"""Gripper bench tests for the twin's contact calibration (Track C). Runs ON THE THOR; only the
gripper moves -- the arm stays where it is. Every reading is logged as fast as the GDK gives it.

    cd ~/roplay_src && source ~/app/env.sh ~/app
    python3 scripts/sim_calib_bench.py right free                         # closing speed, no item
    python3 scripts/sim_calib_bench.py right open --width 0.066           # open to item + 15 mm (place the item)
    python3 scripts/sim_calib_bench.py right open                         # fully open (snap tests)
    python3 scripts/sim_calib_bench.py right close --width 0.066 --label can_full_d15 --mode ramp
    python3 scripts/sim_calib_bench.py right close --width 0.066 --label can_full_d15 --mode snap
    python3 scripts/sim_calib_bench.py right note --label can_full_d15 --text "pull 1.9 kg; moved 0 mm"

close mirrors roplay/embodiment/end_effector.py ParallelGripper.grasp: "snap" sends item - 2 mm
in one command (the robot before 2026-12-01 12:56 PST), "ramp" walks in 1 mm per 40 ms first (the
robot after). Then 2 mm steps until the fingers stall (> 1.5 mm wider than commanded) or 12 mm
inside the item. The gripper stays closed afterwards (for the pull test); `open` releases.
Logs: $ROPLAY_DATA/calib/bench_<time>_<label>.json (time, position rad, width m, effort, status).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "roplay" / "runtime" / "g2"))

import motion_gate  # noqa: E402
from g2common import GRIPPER_CLOSED, GRIPPER_M_PER_RAD, GRIPPER_OPEN, gdk, health  # noqa: E402

START_INSIDE_M, STEP_M, MAX_SQUEEZE_M, CONTACT_LAG_M = 0.002, 0.002, 0.012, 0.0015
SETTLE_S, STABLE_M, STABLE_MAX_S = 0.3, 0.0005, 1.5
PRESHAPE_M, RAMP_STEP_M, RAMP_DT_S = 0.015, 0.001, 0.04
OUT = Path(os.environ.get("ROPLAY_DATA", "/data/roplay")) / "calib"


def angle_for(width_m: float) -> float:
    return min(max(-width_m / GRIPPER_M_PER_RAD, GRIPPER_OPEN), GRIPPER_CLOSED)


def width_of(angle: float) -> float:
    return -angle * GRIPPER_M_PER_RAD


class Bench:
    def __init__(self, robot, side: str):
        self.robot, self.side = robot, side
        self.key, self.group = f"{side}_end_state", f"{side}_tool"
        self.t0 = time.perf_counter()
        self.trace: list = []  # [t, pos, width, effort, status]
        self.cmds: list = []  # [t, angle]

    def read(self):
        e = self.robot.get_end_state()[self.key]["end_states"][0]
        if e.get("err_code"):
            raise RuntimeError(f"gripper error {e['err_code']}")
        p = float(e["position"])
        row = [round(time.perf_counter() - self.t0, 4), round(p, 4), round(width_of(p), 5),
               round(float(e["effort"]), 2), int(e["status"])]
        if not self.trace or row[1:] != self.trace[-1][1:]:  # the GDK updates at 100 Hz; keep changes only
            self.trace.append(row)
        time.sleep(0.001)
        return p

    def send(self, width_m: float) -> None:
        a = angle_for(width_m)
        motion_gate.check()
        self.robot.move_end_effector_joint([a], [0.0], self.group)
        self.cmds.append([round(time.perf_counter() - self.t0, 4), round(a, 4)])

    def watch(self, secs: float) -> float:
        end = time.perf_counter() + secs
        p = self.read()
        while time.perf_counter() < end:
            p = self.read()
        return width_of(p)

    def settled(self) -> float:
        w, t = self.watch(SETTLE_S), SETTLE_S
        while t < STABLE_MAX_S:
            w2 = self.watch(0.1)
            t += 0.1
            if abs(w2 - w) < STABLE_M:
                return w2
            w = w2
        return w


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("side", choices=["left", "right"])
    ap.add_argument("action", choices=["free", "open", "close", "note"])
    ap.add_argument("--width", type=float, help="item width across the fingers (m)")
    ap.add_argument("--mode", choices=["snap", "ramp"], default="ramp")
    ap.add_argument("--label", default="")
    ap.add_argument("--text", default="")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    if a.action == "note":
        (OUT / f"note_{stamp}_{a.label}.json").write_text(json.dumps(dict(t=stamp, label=a.label, text=a.text)))
        print("noted")
        return 0
    if a.action == "close" and not a.width:
        ap.error("close needs --width (the item's width)")
    with gdk() as g:
        robot = g.Robot()
        bad = health(robot)
        if bad:
            print("health:", bad)
            return 1
        b = Bench(robot, a.side)
        rec = dict(t=stamp, side=a.side, action=a.action, label=a.label, mode=a.mode, width=a.width)
        if a.action == "open":
            b.send(min(0.120, a.width + PRESHAPE_M) if a.width else width_of(GRIPPER_OPEN))
            rec["settled"] = b.settled()
        elif a.action == "free":  # snaps from fully open to each width, back open in between
            rec["moves"] = []
            for w in (0.090, 0.075, 0.060, 0.045, 0.030):
                b.send(width_of(GRIPPER_OPEN))
                b.settled()
                t = time.perf_counter() - b.t0
                b.send(w)
                rec["moves"].append(dict(to=w, t=round(t, 4), settled=round(b.settled(), 5)))
                print(f"open -> {w * 1e3:.0f} mm: settled {rec['moves'][-1]['settled'] * 1e3:.1f} mm")
            b.send(width_of(GRIPPER_OPEN))
            b.settled()
        else:  # close on an item, as the robot's grasp does
            floor = max(0.0, a.width - MAX_SQUEEZE_M)
            target = max(floor, a.width - START_INSIDE_M)
            b.read()
            if a.mode == "ramp":
                w = width_of(b.read())
                while w - target > RAMP_STEP_M:
                    w -= RAMP_STEP_M
                    b.send(w)
                    b.watch(RAMP_DT_S)
            steps = []
            while True:
                b.send(target)
                got = b.settled()
                steps.append([round(target, 4), round(got, 4)])
                print(f"  commanded {target * 1e3:.1f} mm -> settled {got * 1e3:.1f} mm")
                if got > target + CONTACT_LAG_M or target <= floor:
                    break
                target = max(floor, target - STEP_M)
            b.watch(1.0)  # holding: the effort as it relaxes
            rec.update(steps=steps, stalled=steps[-1][1] > steps[-1][0] + CONTACT_LAG_M)
            print("STALLED on the item" if rec["stalled"] else "never stalled: the item is not between the fingers")
        rec.update(trace=b.trace, cmds=b.cmds)
        path = OUT / f"bench_{stamp}_{a.action}_{a.label or 'x'}.json"
        path.write_text(json.dumps(rec))
        print(f"{len(b.trace)} readings ({len(b.trace) / max(1e-3, b.trace[-1][0] - b.trace[0][0]):.0f}/s) -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
