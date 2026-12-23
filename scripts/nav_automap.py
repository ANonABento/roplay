"""Map one room with the vendor SLAM, the robot moving itself (run ON the Thor, the console open: the dead-man).

    source ~/app/env.sh ~/app && python3 scripts/nav_automap.py status   # read-only: SLAM state, pose, readiness
    source ~/app/env.sh ~/app && python3 scripts/nav_automap.py map      # start_mapping, spin + out-and-back, stop_mapping

`map` (12-14, user: "this room only first", "it should be automatic"): the vendor SLAM maps while the robot turns a
full circle in TURN_DEG steps at the home spot (its two Mid-360 LiDARs see all round), drives OUT_M out in OUT_STEP_M
legs, turns a circle there, and drives back. Every move is `drive.py move` (the vendor's relative_move under our motion
gate: dead-man, PAUSE / STOP, charger check, the vendor's own obstacle stop), so this adds no new way to move. Any failed
leg cancels the mapping (nothing saved) unless the legs so far already cover the circle at home, then it saves.
Not exploration: autonomous frontier exploration waits for the base braking test (N4) and the nav driver.
Writes $ROPLAY_DATA/nav/<time>_automap/summary.json.
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
G2 = os.path.join(HERE, "..", "roplay", "runtime", "g2")
sys.path.insert(0, G2)

TURN_DEG = 90.0  # one leg's turn (g2base.MAX_TURN)
TURNS_PER_CIRCLE = 4
OUT_M = 1.0  # out-and-back distance from home (one room, 12-14 first map)
OUT_STEP_M = 0.5  # one leg (g2base.MAX_STEP)
SETTLE_S = 3.0  # stand still after start_mapping / before stop_mapping (vendor: start still)
LEG_TIMEOUT_S = 60.0  # one drive.py leg, the gate's own pauses included
DATA = os.environ.get("ROPLAY_DATA", "/data/roplay")


def leg(dx: float, dy: float, dyaw_deg: float) -> dict:
    """One drive.py move; its last line is RESULT {json}."""
    p = subprocess.run([sys.executable, os.path.join(G2, "drive.py"), "move", str(dx), str(dy), str(dyaw_deg)],
                       capture_output=True, text=True, timeout=LEG_TIMEOUT_S)
    res = next((json.loads(ln[7:]) for ln in reversed(p.stdout.splitlines()) if ln.startswith("RESULT ")),
               {"ok": False, "why": (p.stderr or p.stdout)[-300:]})
    print(f"  move {dx:+.2f} {dy:+.2f} {dyaw_deg:+.0f}deg -> {res}", flush=True)
    return res


def slam_read(s) -> dict:
    out = {"slam_state": s.get_slam_state()}
    for k, fn in (("pose", s.get_curr_pose), ("odom_info", s.get_odom_info)):
        try:
            v = fn()
            out[k] = {a: getattr(v, a) for a in dir(v) if not a.startswith("_") and not callable(getattr(v, a))} \
                if hasattr(v, "__dict__") or not isinstance(v, (int, float, str, list, tuple)) else v
        except Exception as e:  # noqa: BLE001 -- not localised: "Slam odom is null"
            out[k] = f"ERR {e}"
    return out


def main(argv) -> int:
    if len(argv) < 2 or argv[1] not in ("status", "map"):
        print(__doc__)
        return 2
    from g2common import gdk

    out_dir = os.path.join(DATA, "nav", time.strftime("%Y%m%d_%H%M%S") + "_automap")
    os.makedirs(out_dir, exist_ok=True)
    summary = {"cmd": argv[1], "legs": []}
    with gdk() as g:
        s = g.Slam()
        summary["before"] = slam_read(s)
        print("before:", summary["before"], flush=True)
        if argv[1] == "status":
            check = subprocess.run([sys.executable, os.path.join(G2, "drive.py"), "check"], capture_output=True, text=True)
            summary["drive_check"] = check.stdout.strip().splitlines()[-1:]
            print(summary["drive_check"])
            ok = True
        else:
            ready = subprocess.run([sys.executable, os.path.join(G2, "drive.py"), "check"], capture_output=True, text=True)
            last = ready.stdout.strip().splitlines()[-1] if ready.stdout.strip() else ""
            if '"ok": true' not in last:
                print("not ready to drive:", last)
                summary["refused"] = last
                ok = False
            else:
                print("start_mapping:", s.start_mapping(), flush=True)
                time.sleep(SETTLE_S)
                plan = [(0.0, 0.0, TURN_DEG)] * TURNS_PER_CIRCLE
                n_out = int(round(OUT_M / OUT_STEP_M))
                plan += [(OUT_STEP_M, 0.0, 0.0)] * n_out + [(0.0, 0.0, TURN_DEG)] * TURNS_PER_CIRCLE
                plan += [(-OUT_STEP_M, 0.0, 0.0)] * n_out
                done = 0
                for dx, dy, dyaw in plan:
                    r = leg(dx, dy, dyaw)
                    summary["legs"].append({"cmd": [dx, dy, dyaw], **r})
                    if not r.get("ok"):
                        break
                    done += 1
                circle_done = done >= TURNS_PER_CIRCLE
                time.sleep(SETTLE_S)
                if circle_done:
                    print("stop_mapping (saves):", s.stop_mapping(), flush=True)
                else:
                    print("cancel_mapping (nothing saved):", s.cancel_mapping(), flush=True)
                summary.update(legs_done=done, legs_planned=len(plan), saved=circle_done)
                time.sleep(SETTLE_S)
                ok = circle_done and done == len(plan)
        summary["after"] = slam_read(s)
        print("after:", summary["after"], flush=True)
    summary["ok"] = ok
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=str)
    print(("PASS" if ok else "NOT PASSED") + " -> " + out_dir)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
