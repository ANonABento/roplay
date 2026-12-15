"""B2 robot-day check: the arms to the drive's carry pose and back, base still (runs ON the Thor; rehearses anywhere).

    # rehearse only (Mac: the robot from the snapshot; Thor: the robot's joints now, nothing moves)
    python -m roplay.runtime.g2.carry_pose_test
    # on the Thor, the robot in open floor (>= 1 m from any furniture): rehearse, then rest -> carry
    # pose -> hold -> back to rest, slowly
    python -m roplay.runtime.g2.carry_pose_test --real
    # at a measured table instead (the twin shows whether the move clears it; in the crouch at the demo
    # table it does not: the carry pose's hands go 19 cm into the table -- navigation backs away first)
    python -m roplay.runtime.g2.carry_pose_test --scene data/robot/a4/demo_table.yaml

The carry pose (`runtime.navigation.posture.carry_pose`: hands low in front of the hips) was solved
with the torso upright; the robot rests in its crouch, so the check is made in the crouch as it is:
- the straight joint move rest -> carry keeps every arm part >= MIN_GAP from the body, the other
  arm and the world (the scene's table and bin) all the way;
- in the carry pose, no arm part below the furniture + 20 cm sticks out past the base footprint
  (navigation's own measure);
- in the twin the move runs (rest -> carry -> hold -> rest) and touches nothing.
Only then, with --real, the same joint moves stream through RealG2 (the motion gate and every
servo safety check apply; torso and base never move) at half the speed cap. Logged to
$ROPLAY_DATA/b2/carry_test_<time>.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

DATA = Path(os.environ.get("ROPLAY_DATA", "/data/roplay"))
MIN_GAP = 0.03  # m every arm part keeps from the body, the other arm and the world on the way
HOLD_S = 2.0
FRAC_VMAX = 0.5  # of the joint speed cap


def plan(robot_like_joints, meas) -> dict:
    """Rehearse rest -> carry -> rest in a twin of the scene with the robot at these joints."""
    import numpy as np

    from roplay.motion.grab import REACH_STEP
    from roplay.motion.ik import ArmIK
    from roplay.motion.jointplan import stream_joint_path
    from roplay.runtime.navigation.posture import arm_reach, carry_pose, footprint_radius
    from roplay.runtime.navigation.trip import ITEM_HEADROOM, OVERHANG_OK
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import to_scene

    r = SimRobot(scene=to_scene(meas), start_joints=robot_like_joints, sensor_noise=False)
    P = r.profile
    arm_names = [j for a in P.arms.values() for j in a.joints]
    rest = dict(zip(arm_names, r.joint_positions(arm_names), strict=True))
    carry = {j: v for j, v in carry_pose(P).q.items() if j in rest}
    iks = {a: ArmIK(P, r.m, a) for a in P.arms}
    span = max(abs(carry[j] - rest[j]) for j in carry)
    worst = 1.0
    for f in np.linspace(0.0, 1.0, max(16, int(span / REACH_STEP) + 1)):
        q = {j: rest[j] + f * (carry[j] - rest[j]) for j in carry}
        for ik in iks.values():
            ik.sync(r.d.qpos)
            ik.set_joints(q)
            worst = min(worst, ik.min_gap())
    top = max((t.height for t in r.venue.tables.values()), default=0.0) + ITEM_HEADROOM - r.base_z
    reach = arm_reach(r.m, P, r.d.qpos.copy(), carry, below=top)
    limit = footprint_radius(P) + OVERHANG_OK
    hits: set = set()

    def watch(_t):
        hits.update(r.bumps())
        return None

    r.reflex = watch
    stream_joint_path(r, [rest, carry], frac_vmax=FRAC_VMAX)
    r.advance(HOLD_S)
    stream_joint_path(r, [carry, rest], frac_vmax=FRAC_VMAX)
    back = max(abs(v - rest[j]) for j, v in zip(arm_names, r.joint_positions(arm_names)))
    ok = worst >= MIN_GAP and reach <= limit and not hits and back < 0.02
    return {"ok": bool(ok), "min_gap_m": round(float(worst), 4), "carry_reach_m": round(float(reach), 3),
            "footprint_limit_m": round(float(limit), 3), "hits": sorted(hits), "back_off_rad": round(float(back), 4),
            "rest": rest, "carry": carry}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", default=None, help="a measured tabletop scene (default: open floor, no furniture)")
    ap.add_argument("--real", action="store_true", help="after a passing rehearsal, do it on the robot")
    ap.add_argument("--joints", default=None, help="rehearse from these joints (snapshot json) instead of the robot's")
    ap.add_argument("--stay", action="store_true", help="with --real: rest -> carry and stay there (for driving); the "
                    "rest pose is saved for --back")
    ap.add_argument("--back", action="store_true", help="with --real: carry -> the rest pose --stay saved (the same "
                    "checked straight joint path, reversed)")
    args = ap.parse_args(argv)
    if args.back:
        return _back()

    from roplay.runtime.g2.pick_place import SNAPSHOT, _have_gdk, _receipt_line, _snapshot_joints
    from roplay.sim.tabletop import load, to_scene

    meas = load(args.scene) if args.scene else _open_floor(load(DEMO_TABLE))
    log = {"scene": args.scene, "t": time.strftime("%Y-%m-%d %H:%M:%S")}
    on_robot = args.real or (args.joints is None and _have_gdk())
    if not on_robot:
        reh = plan(_snapshot_joints(Path(args.joints) if args.joints else SNAPSHOT), meas)
        print(f"[rehearse] {_line(reh)}", flush=True)
        return 0 if reh["ok"] else 1

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from g2common import gdk  # noqa: E402  (the vendor GDK: only on the Thor)
    from real_g2 import RealG2  # noqa: E402

    from roplay.motion.jointplan import stream_joint_path

    with gdk() as g:
        robot = RealG2(g.Robot(), to_scene(meas), torso=False)
        names = list(robot.profile.joints)
        now = dict(zip(names, robot.joint_positions(names), strict=True))
        reh = plan(now, meas)
        log["rehearsal"] = {k: v for k, v in reh.items()}
        print(f"[rehearse] {_line(reh)}", flush=True)
        if not (reh["ok"] and args.real):
            _save(log)
            return 0 if reh["ok"] else 1
        if (st := robot.gate.state()) is not None:
            print(f"[real] the motion gate is closed ({st[0]}: {st[1]}): open it first", flush=True)
            _save(log)
            return 1
        rest, carry = reh["rest"], reh["carry"]
        try:
            print("[real] rest -> carry pose", flush=True)
            stream_joint_path(robot, [rest, carry], frac_vmax=FRAC_VMAX)
            if args.stay:
                STAY_FILE.parent.mkdir(parents=True, exist_ok=True)
                STAY_FILE.write_text(json.dumps({"rest": rest, "carry": carry, "t": log["t"]}))
                print(f"[real] holding the carry pose (rest saved to {STAY_FILE}; --real --back returns)", flush=True)
            else:
                time.sleep(HOLD_S)
                print("[real] carry pose -> rest", flush=True)
                stream_joint_path(robot, [carry, rest], frac_vmax=FRAC_VMAX)
            log["real"] = {"ok": True, "stay": args.stay}
        except Exception as e:  # noqa: BLE001 -- a stop or a refusal: the arm holds where it is
            log["real"] = {"ok": False, "why": f"{type(e).__name__}: {e}"}
            print(f"[real] stopped: {log['real']['why']} -- the arm holds where it is", flush=True)
        log["safety"] = robot.receipt()
        print(f"[safety] {_receipt_line(log['safety'])}", flush=True)
        _save(log)
        return 0 if log["real"]["ok"] and log["safety"]["ok"] else 1


DEMO_TABLE = Path(__file__).resolve().parents[3] / "data" / "robot" / "a4" / "demo_table.yaml"
STAY_FILE = Path(os.environ.get("ROPLAY_DATA", "/data/roplay")) / "b2" / "carry_stay.json"
BACK_TOL_RAD = 0.05  # --back runs only if the arms are still where --stay left them (per joint)


def _back() -> int:
    """carry -> the saved rest, only if the arms still sit in the saved carry pose (then the path is the one --stay's
    rehearsal checked, reversed)."""
    if not STAY_FILE.exists():
        print(f"[back] no {STAY_FILE}: run --real --stay first", flush=True)
        return 1
    saved = json.loads(STAY_FILE.read_text())
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from g2common import gdk  # noqa: E402
    from real_g2 import RealG2  # noqa: E402

    from roplay.motion.jointplan import stream_joint_path
    from roplay.runtime.g2.pick_place import _receipt_line
    from roplay.sim.tabletop import load, to_scene

    with gdk() as g:
        robot = RealG2(g.Robot(), to_scene(_open_floor(load(DEMO_TABLE))), torso=False)
        names = list(saved["carry"])
        now = dict(zip(names, robot.joint_positions(names), strict=True))
        off = max(abs(now[n] - saved["carry"][n]) for n in names)
        if off > BACK_TOL_RAD:
            print(f"[back] the arms moved since --stay ({off:.3f} rad > {BACK_TOL_RAD}): not reversing blind", flush=True)
            return 1
        if (st := robot.gate.state()) is not None:
            print(f"[back] the motion gate is closed ({st[0]}: {st[1]}): open it first", flush=True)
            return 1
        try:
            print("[back] carry pose -> rest", flush=True)
            stream_joint_path(robot, [now, saved["rest"]], frac_vmax=FRAC_VMAX)
            ok = True
        except Exception as e:  # noqa: BLE001 -- a stop or a refusal: the arm holds where it is
            print(f"[back] stopped: {type(e).__name__}: {e} -- the arm holds where it is", flush=True)
            ok = False
        rec = robot.receipt()
        print(f"[safety] {_receipt_line(rec)}", flush=True)
        if ok:
            STAY_FILE.unlink()
        return 0 if ok and rec["ok"] else 1


def _open_floor(meas):
    """The scene with nothing near the robot: the table and bin 3 m away, no items."""
    t = meas.table.model_copy(update={"near_x": 3.0})
    b = meas.bin.model_copy(update={"x": 3.2, "z": t.height})
    return meas.model_copy(update={"table": t, "bin": b, "items": []})


def _line(reh: dict) -> str:
    return (f"{'PASS' if reh['ok'] else 'FAIL'}: closest {reh['min_gap_m'] * 100:.1f} cm (>= {MIN_GAP * 100:.0f}), "
            f"carry pose reaches {reh['carry_reach_m']:.2f} m (<= {reh['footprint_limit_m']:.2f}), "
            f"twin touches {reh['hits'] or 'nothing'}, back within {reh['back_off_rad']:.3f} rad")


def _save(log) -> None:
    out = DATA / "b2"
    try:
        out.mkdir(parents=True, exist_ok=True)
        p = out / f"carry_test_{time.strftime('%Y%m%d_%H%M%S')}.json"
        p.write_text(json.dumps(log, indent=1, default=str))
        print(f"[log] {p}", flush=True)
    except OSError as e:
        print(f"[log] not saved: {e}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
