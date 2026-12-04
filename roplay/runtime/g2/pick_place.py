"""A1: pick one item and drop it in the bin, from a measured scene (runs ON the Thor; rehearses anywhere).

    # rehearse only (Mac: robot pose from a snapshot; Thor: the robot's joints now, nothing moves)
    python -m roplay.runtime.g2.pick_place data/robot/a1/scene.yaml can_0
    # on the Thor, for real: rehearse first, then run it on the robot if the rehearsal passed
    python -m roplay.runtime.g2.pick_place data/robot/a1/scene.yaml can_0 --real
    # bring the arm home from wherever it stopped (straight up 6 cm, then the usual way home)
    python -m roplay.runtime.g2.pick_place data/robot/a1/scene.yaml can_0 --recover

The scene file (roplay.sim.tabletop) says where the table, the bin and the items are, measured with
a tape for now (the eyes replace it in A2). The real run is the same skill code as the rehearsal,
on RealG2: right arm only by default, torso still (`--torso` lets it lean: not cleared on the robot
yet), base still. The motion gate holds it (PAUSE / RESUME) or ends it (STOP) on any tick; the
physical E-stop stays the real one. Every run is logged to $ROPLAY_DATA/a1/<time>_<item>.json, with the rehearsed twin trajectory and the
real run's measured joints (~20 Hz) beside it in <time>_<item>.traj.json (for the console's plan view).

When the run goes wrong in software (a bug, a GDK error), the arm retreats on its own: straight up,
then home. An operator stop (PAUSE/STOP, MotionStopped) or a safety violation leaves it where it is:
the human is in charge then, and `--recover` brings it home when they say so.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

DATA = Path(os.environ.get("ROPLAY_DATA", "/data/roplay"))
HOME_FILE = DATA / "a1" / "last_home.json"  # the last real run's start pose (arm joints), for --recover
SNAPSHOT = Path(__file__).resolve().parents[3] / "data" / "robot" / "snap_1130" / "pose_tf.json"


def _snapshot_joints(path: Path):
    j = json.loads(path.read_text())["joints"]
    return {k: v for k, v in j.items() if "_arm_" in k or "_body_" in k or "_head_" in k}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene")
    ap.add_argument("item")
    ap.add_argument("--real", action="store_true", help="after a passing rehearsal, do it on the robot")
    ap.add_argument("--recover", action="store_true", help="only bring the arm home (last run's start pose)")
    ap.add_argument("--arms", default="right", help="right, left or both")
    ap.add_argument("--torso", action="store_true", help="let the torso lean (not cleared on the robot yet)")
    ap.add_argument("--joints", default=None, help="rehearse from these joints (snapshot json) instead of the robot's")
    args = ap.parse_args(argv)

    from roplay.sim.rehearse import recover, rehearse, run_pick_place, summary
    from roplay.sim.tabletop import conservative_meas, load, to_scene

    meas = load(args.scene)
    scene = to_scene(meas)  # fail-safe physics for banded items (the eyes' scenes): heavy, slippery end
    for line in conservative_meas(meas)[1]:
        print(f"[physics] fail-safe {line}", flush=True)
    arms = ["left", "right"] if args.arms == "both" else [args.arms]
    on_robot = args.real or (args.joints is None and _have_gdk())
    log = {"scene": meas.model_dump(), "item": args.item, "arms": arms, "torso": args.torso,
           "t": time.strftime("%Y-%m-%d %H:%M:%S"), "scene_file": str(Path(args.scene).resolve())}

    if not on_robot:
        joints = _snapshot_joints(Path(args.joints) if args.joints else SNAPSHOT)
        t0 = time.time()
        log["start_joints"] = joints
        reh = rehearse(meas, args.item, joints, torso=args.torso, arms=arms, record=True)
        print(f"[rehearse] {summary(reh)}  ({time.time() - t0:.1f} s)", flush=True)
        log["rehearsal"] = reh
        _save(log)
        return 0 if reh["ok"] else 1

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from g2common import gdk  # noqa: E402  (needs the vendor GDK: only on the Thor)
    from real_g2 import RealG2  # noqa: E402

    from roplay.sim.skills import SimSkills

    from motion_gate import MotionStopped  # noqa: E402

    from roplay.robot.safety import SafetyViolation

    with gdk() as g:
        robot = RealG2(g.Robot(), scene, torso=args.torso)
        names = list(robot.profile.joints)
        now = dict(zip(names, robot.joint_positions(names), strict=True))
        if args.recover:
            if (st := robot.gate.state()) is not None:
                print(f"[recover] the motion gate is closed ({st[0]}: {st[1]}): open it first", flush=True)
                return 1
            home = json.loads(HOME_FILE.read_text())
            body = set(robot.profile.groups.get("body", []))
            if not args.torso:  # the torso stays where it is (torso motion off): arms only
                home = {j: v for j, v in home.items() if j not in body}
            elif any(j in body for j in home):
                # the torso back to the start crouch too: rehearsed first in a twin of the robot now
                from roplay.sim.rehearse import rehearse_recover

                reh = rehearse_recover(meas, now, home)
                print(f"[recover] rehearsal: {reh}", flush=True)
                if not reh.get("ok"):
                    print("[recover] the rehearsal didn't get home cleanly: nothing moves; bring it home by hand",
                          flush=True)
                    log["recover_rehearsal"] = reh
                    _save(log)
                    return 1
            out: dict = {}
            recover(robot, SimSkills(robot, stationary=True, allow_torso=args.torso, arms=arms), home, out)
            out["safety"] = robot.receipt()
            print(f"[recover] {out['recover']}", flush=True)
            print(f"[safety] {_receipt_line(out['safety'])}", flush=True)
            log["recover"] = out
            _save(log)
            return 0 if out["recover"].get("home_ok") else 1
        t0 = time.time()
        log["start_joints"] = now
        reh = rehearse(meas, args.item, now, torso=args.torso, arms=arms, record=True)
        log["rehearsal"] = reh
        print(f"[rehearse] {summary(reh)}  ({time.time() - t0:.1f} s)", flush=True)
        if not (reh["ok"] and args.real):
            _save(log)
            return 0 if reh["ok"] else 1
        if (st := robot.gate.state()) is not None:
            print(f"[real] the motion gate is closed ({st[0]}: {st[1]}): open it (console START, or "
                  f"motion_gate.py rearm), then run again", flush=True)
            _save(log)
            return 1
        print("[real] rehearsal passed: running it on the robot", flush=True)
        sk = SimSkills(robot, stationary=True, allow_torso=args.torso, arms=arms)
        home = {j: now[j] for j in robot.arm_joints}
        if args.torso:  # a leaning run: --recover --torso can bring the torso back to this crouch too
            home.update({j: now[j] for j in robot.profile.groups.get("body", [])})
        sk.rest = home  # as in the rehearsal: after the drop the empty hand goes back here
        try:
            HOME_FILE.parent.mkdir(parents=True, exist_ok=True)
            HOME_FILE.write_text(json.dumps(home))  # for --recover
        except OSError:
            pass
        t0 = time.time()
        from roplay.sim.trajrec import MeasuredRecorder

        def read_all(gr=robot.robot):  # as the console's feed reads them: every joint + both grippers
            rows, es = gr.get_joint_states()["states"], gr.get_end_state()
            ends = ("left_end_state", "right_end_state")
            return ([r["name"] for r in rows] + [n for e in ends for n in es[e]["names"]],
                    [r["position"] for r in rows] + [x["position"] for e in ends for x in es[e]["end_states"]])

        meas_rec = MeasuredRecorder(robot, read_all, sk)  # logging only: samples after each command goes out
        try:
            out = run_pick_place(robot, sk, args.item, home)
        except (MotionStopped, SafetyViolation) as e:  # the operator or a safety check stopped it: hold
            out = {"item": args.item, "ok": False, "why": f"{type(e).__name__}: {e}",
                   "held_for_operator": True}
            print("[real] stopped: the arm holds where it is; --recover brings it home", flush=True)
        except Exception as e:  # noqa: BLE001 -- a bug or a GDK error: retreat up, then home
            out = {"item": args.item, "ok": False, "why": f"{type(e).__name__}: {e}"}
            print(f"[real] error ({type(e).__name__}): retreating up, then home", flush=True)
            recover(robot, sk, home, out)
        meas_rec.detach()
        out["traj"] = meas_rec.to_dict()
        out["wall_s"] = round(time.time() - t0, 1)
        out["safety"] = robot.receipt()
        out["health_after"] = out["safety"]["health_after"]
        log["real"] = out
        print(f"[real] {summary(out)}  ({out['wall_s']} s; health {out['health_after'] or 'OK'})", flush=True)
        print(f"[safety] {_receipt_line(out['safety'])}", flush=True)
        _save(log)
        return 0 if out.get("ok") else 1


def _receipt_line(r) -> str:
    s = (f"{'OK' if r['ok'] else 'NOT OK'}: {r['commands_checked']} commands checked, "
         f"{len(r['violations'])} refused, top speed {r['top_speed_rad_s']} / {r['speed_cap_rad_s']} rad/s, "
         f"{r['ticks_near_watchdog']} of {r['ticks']} ticks near the watchdog (late p99 {r['tick_late_p99_ms']} ms, "
         f"max {r['tick_late_max_ms']} ms), {len(r['stops'])} stops, health {r['health_after'] or 'OK'}")
    return s + "".join(f"\n  refused: {v}" for v in r["violations"])


def _have_gdk() -> bool:
    try:
        import agibot_gdk  # noqa: F401
        return True
    except ImportError:
        return False


def _save(log) -> None:
    """The run log, and beside it <same name>.traj.json (compact): the rehearsal's twin trajectory
    and the real run's measured joints (roplay.sim.trajrec), for the console's plan view."""
    out = DATA / "a1"
    try:
        out.mkdir(parents=True, exist_ok=True)
        p = out / f"{time.strftime('%Y%m%d_%H%M%S')}_{log['item']}.json"
        traj = {k: log[k].pop("traj") for k in ("rehearsal", "real") if isinstance(log.get(k), dict) and "traj" in log[k]}
        if traj:
            tp = p.with_suffix(".traj.json")
            tp.write_text(json.dumps({"item": log["item"], **traj}, separators=(",", ":"), default=str))
            log["traj_file"] = tp.name
        p.write_text(json.dumps(log, indent=1, default=str))
        print(f"[log] {p}", flush=True)
    except OSError as e:
        print(f"[log] not saved: {e}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
