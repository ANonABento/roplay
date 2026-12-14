"""B2: drive the G2 between stations with the brain's own trip (leave, carry pose, route, dock).

    # rehearse anywhere: RealG2's whole code path on the twin (fake GDK, odometry with its own origin)
    python -m roplay.runtime.g2.go_station --twin --start counter drinks fries
    python -m roplay.runtime.g2.go_station --twin --overshoot 0.05 drinks       # the real drive's 4-6 cm
    # on the Thor: robot put down at the --start station's stand spot, charger out, gate open (console START)
    python -m roplay.runtime.g2.go_station --real --venue configs/venues/<measured>.yaml --start counter drinks

Each station: the trip (runtime.navigation.trip, as in the twin) through RealG2, which drives with
g2base (drive.py's loop: gate pause/resume, the base's own obstacle stop, 2 m per drive and per
route) and never moves arms and wheels together. Docking is on odometry (DOCK_SHORT short of the
stand spot) until RealG2 has LiDAR. Prints each trip (posture, back-off, notes, where it docked),
the safety receipt, and logs to $ROPLAY_DATA/b2/<time>.json. A PAUSE holds; STOP / a robot error
/ a blocked base ends the run where it is.

The venue on the robot must be measured: stand spots and tables in a frame whose origin doesn't
matter, as long as the robot really is at --start's stand spot when this starts.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

DATA = Path(os.environ.get("ROPLAY_DATA", "/data/roplay"))


def scene_for(venue, start: str, seed: int = 0):
    """The venue as measured (not the twin's jittered copy), no items (the eyes add them), the
    robot at `start`'s stand spot."""
    from roplay.sim.scene import generate
    from roplay.sim.venue import load_venue

    v = load_venue(venue)
    sc = generate(seed, v, start)
    return sc.model_copy(update={"venue": v, "items": [], "events": [],
                                 "robot_start": v.stations[start].stand.model_copy()})


def _trip_line(name, rep, robot) -> str:
    st = robot.venue.stations[name]
    dock = [e for e in robot.log if e.kind == "dock"]
    where = dock[-1].data["notes"][0] if st.table and dock and dock[-1].data.get("notes") else ""
    x, y, yaw = robot.base_pose()
    return (f"  {name}: {rep.posture}, backed {rep.back_m:.2f} m; at ({x:.2f}, {y:.2f}, {math.degrees(yaw):.0f} deg)"
            + (f"; {where}" if where else "") + "".join(f"\n      {n}" for n in rep.notes))


def run(robot, stations, gate, log) -> dict:
    from roplay.robot.interface import PathBlocked
    from roplay.robot.safety import SafetyViolation

    out = {"trips": [], "ok": True}
    for name in stations:
        try:
            rep = robot.go_to_station(name)
        except (gate.MotionStopped, SafetyViolation, PathBlocked) as e:
            out.update(ok=False, why=f"{name}: {type(e).__name__}: {e}")
            print(f"  {name}: stopped -- {type(e).__name__}: {e}", flush=True)
            break
        out["trips"].append(dict(**rep.__dict__, at=list(robot.base_pose())))
        print(_trip_line(name, rep, robot), flush=True)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--twin", action="store_true", help="rehearse on the twin (anywhere)")
    mode.add_argument("--real", action="store_true", help="the robot (on the Thor)")
    ap.add_argument("stations", nargs="+")
    ap.add_argument("--venue", default="demo_booth")
    ap.add_argument("--start", default="counter")
    ap.add_argument("--seed", type=int, default=0, help="twin: the world's seed")
    ap.add_argument("--overshoot", type=float, default=0.0, help="twin: m every translation goes too far")
    a = ap.parse_args(argv)

    from roplay.runtime.navigation.twin_hw import load_g2_modules

    g2common, gate, g2base, real_g2 = load_g2_modules()
    t0 = time.time()
    log = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "real": a.real, "venue": str(a.venue), "start": a.start,
           "stations": a.stations}
    say = lambda s: print(s, flush=True)  # noqa: E731
    if a.twin:
        import tempfile

        from roplay.runtime.navigation.twin_hw import twin_base
        from roplay.sim.robot import SimRobot

        gate.DIR = tempfile.mkdtemp(prefix="gate_")  # the twin's own gate, never the robot's
        hw = SimRobot(a.seed, a.venue, start=a.start, sensor_noise=False)
        gdk, base = twin_base(hw, g2base, gate, g2common.health, overshoot=a.overshoot)
        g2common.time.sleep = lambda s: None  # Servo's pacing: the physics keeps the time
        real_g2.time.sleep = gdk.sleep
        robot = real_g2.RealG2(gdk, hw.scene, base=base, log=lambda s: None)
        print(f"[twin] {a.venue} seed {a.seed}, at {a.start}" + (f", overshoot {a.overshoot:.2f} m" if a.overshoot else ""))
        out = run(robot, a.stations, gate, log)
        out["touched"] = sorted(hw.bumps())
        out["twin_faults"] = list(hw.faults)
        print(f"[twin] touched {out['touched'] or 'nothing'}; faults {out['twin_faults'] or 'none'}")
    else:
        from g2common import gdk  # the vendor GDK: only on the Thor

        with gdk() as g:
            rb = g.Robot()
            base = g2base.Base(g, rb, g.TF(), g.Pnc(), gate, g2common.health, log=say, who="go_station")
            if why := base.not_ready():
                print(f"[real] can't drive: {why}")
                return 1
            if (st := gate.state()) is not None:
                print(f"[real] the motion gate is closed ({st[0]}: {st[1]}): open it (console START) first")
                return 1
            robot = real_g2.RealG2(rb, scene_for(a.venue, a.start), base=base, log=say)
            print(f"[real] {a.venue}, put down at {a.start}: {' -> '.join(a.stations)}", flush=True)
            out = run(robot, a.stations, gate, log)
    out["safety"] = robot.receipt()
    out["wall_s"] = round(time.time() - t0, 1)
    log.update(out=out, robot_log=[dict(t=round(e.t, 2), kind=e.kind, **e.data) for e in robot.log
                                    if e.kind in ("drive", "dock", "trip", "safety_violation", "interrupted")])
    s = out["safety"]
    if a.twin:  # physics runs slower than the wall clock: late servo ticks there mean nothing
        s["ok"] = not s["violations"] and s["top_speed_rad_s"] <= s["speed_cap_rad_s"] + 1e-6 and not s["health_after"]
    print(f"[safety] ok {s['ok']}: {s['commands_checked']} commands checked, {len(s['violations'])} refused, "
          f"top {s['top_speed_rad_s']} rad/s (cap {s['speed_cap_rad_s']}), "
          f"{s['ticks_near_watchdog']} ticks near the watchdog{' (twin: not counted)' if a.twin else ''}, "
          f"health after {s['health_after'] or 'ok'}")
    try:
        d = DATA / "b2"
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{time.strftime('%Y%m%d_%H%M%S')}_{'real' if a.real else 'twin'}.json"
        p.write_text(json.dumps(log, indent=1, default=str))
        print(f"[log] {p}")
    except OSError as e:
        print(f"[log] not saved: {e}")
    ok = out["ok"] and s["ok"] and not out.get("touched") and not out.get("twin_faults")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
