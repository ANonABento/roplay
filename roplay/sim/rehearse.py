"""Rehearse a pick-and-place in the twin before the real robot does it.

The twin is built from the same scene the real robot believes in, with the robot at its real joint
angles right now; the same skill code runs start to finish: look -> pick -> drop in the bin -> back
to where it started. It passes only if every step succeeds and no part of the robot touches
anything but the item between its fingers (the table, the bin, other items). Only then does the
real arm move (`roplay.runtime.g2.pick_place`).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from roplay.robot.interface import Interrupted


def run_pick_place(robot, skills, item: str, home: Optional[Dict[str, float]] = None) -> Dict:
    """look -> pick `item` -> drop it in the bin -> arms back to `home` (joint move). Works on any
    backend the skills run on (twin or real). Returns the receipts."""
    out: Dict = {"item": item}
    skills.at = "table"
    look, objs = skills.look("table")
    out["look"] = look.model_dump()
    obj = next((o for o in objs if o.object_id == item), None)
    if obj is None:
        out.update(ok=False, why=f"{item} not on the table")
        return out
    pick = skills.pick(obj)
    out["pick"] = pick.model_dump()
    if hasattr(robot, "entries"):
        out["grasp_log"] = [dict(kind=e.kind, **e.data) for e in robot.log if e.kind in ("grasp_pose", "grasp_steps")]
    if not pick.ok:
        out.update(ok=False, why=f"pick {pick.status}: {pick.say}")
        _home(robot, skills, home, out)
        return out
    drop = skills.discard(obj)
    out["drop"] = drop.model_dump()
    if not drop.ok:
        out.update(ok=False, why=f"drop {drop.status}: {drop.say}")
        return out  # still holding it: don't swing the arm home with the item
    _home(robot, skills, home, out)
    out["ok"] = out.get("home_ok", True)
    out.setdefault("why", "done" if out["ok"] else "couldn't get back to the start pose")
    return out


RETREAT_UP_M = 0.06  # recovery: the hand first goes this far straight up, clear of the table and items


def recover(robot, skills, home: Optional[Dict[str, float]], out: Dict) -> None:
    """After a run went wrong in software (not an operator stop): every arm away from home goes
    straight up RETREAT_UP_M (clear of whatever it was reaching for), then home the usual way
    (straight hand move + joint glide). Never raises: what happened goes in out["recover"]."""
    from roplay.motion.cartesian import move_tcp

    rec: Dict = {}
    try:
        robot.end_servo()
        for arm, ik in skills.gp.iks.items():
            now = dict(zip(ik.joints, robot.joint_positions(ik.joints), strict=True))
            if home and max(abs(now[j] - home[j]) for j in ik.joints if j in home) < 0.01:
                continue
            ik.sync(robot.d.qpos)
            ik.set_joints(now)
            p, q = ik.fk(frame="world")
            up = [p[0], p[1], p[2] + RETREAT_UP_M]
            rec[f"{arm}_up_err_m"] = round(float(move_tcp(robot, ik, up, q, frame="world", speed=0.05,
                                                          sync_qpos=robot.d.qpos, start_q=now)), 4)
        _home(robot, skills, home, rec)
    except Exception as e:  # noqa: BLE001 -- recovery must not crash; the arm holds where it is
        rec["error"] = f"{type(e).__name__}: {e}"
    out["recover"] = rec


def _home(robot, skills, home: Optional[Dict[str, float]], out: Dict) -> None:
    """Arms back to `home`: the hand in a straight line (collision-aware IK, like every other move)
    to where it is at the home pose, then a short joint glide onto the exact home angles. A plain
    joint move from a retreat pose can swing the forearm through whatever is beside it (the bin)."""
    if not home:
        return
    from roplay.motion.cartesian import move_tcp
    from roplay.motion.grab import joint_glide

    try:
        for arm, ik in skills.gp.iks.items():
            goal = {j: home[j] for j in ik.joints if j in home}
            now = dict(zip(ik.joints, robot.commanded_positions(ik.joints), strict=True))
            if len(goal) < len(ik.joints) or max(abs(now[j] - goal[j]) for j in goal) < 0.01:
                continue
            ik.sync(robot.d.qpos)
            p, q = ik.fk(goal, frame="world")
            ik.set_joints(now)
            move_tcp(robot, ik, p, q, frame="world", speed=0.10, sync_qpos=robot.d.qpos, start_q=now)
            last = dict(zip(ik.joints, robot.commanded_positions(ik.joints), strict=True))
            if joint_glide(robot, ik.joints, last, goal) is None:
                out["home_ok"] = False
                out["home_why"] = f"{arm} arm ended on another arm shape; left it there"
                return
        out["home_ok"] = True
    except Interrupted as e:
        out["home_ok"] = False
        out["home_stopped"] = e.reason


def rehearse(meas_or_scene, item: str, start_joints: Optional[Dict[str, float]] = None, torso: bool = False,
             arms: Optional[Sequence[str]] = None) -> Dict:
    """Run the pick-and-place in a fresh twin of the scene, robot at `start_joints`. Returns the
    receipts plus `hits` (robot part | thing it touched) and `ok`."""
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import TabletopMeas, to_scene

    scene = to_scene(meas_or_scene) if isinstance(meas_or_scene, TabletopMeas) else meas_or_scene
    r = SimRobot(scene=scene, start_joints=start_joints, sensor_noise=False)
    hits: set = set()

    def watch(_t):
        for b in r.bumps():
            part, thing = b.split("|")
            if thing == item and part.startswith("gripper_"):
                continue  # fingers on the item it's picking
            hits.add(b)
        return None

    r.reflex = watch
    sk = SimSkills(r, stationary=True, allow_torso=torso, arms=arms)
    arm_names = [j for a in r.profile.arms.values() for j in a.joints]
    home = dict(zip(arm_names, r.joint_positions(arm_names), strict=True))
    out = run_pick_place(r, sk, item, home)
    out["hits"] = sorted(hits)
    out["t_sim_s"] = round(r.now(), 1)
    if hits:
        out["ok"] = False
        out["why"] = f"touched {', '.join(sorted(hits))}" + ("" if out.get("why") in (None, "done") else f"; {out['why']}")
    return out


def summary(out: Dict) -> str:
    def rc(k):
        r = out.get(k)
        return f"{k}: {r['status']} ({r['say']})" if r else ""

    parts = [p for p in (rc("pick"), rc("drop")) if p]
    return f"{'PASS' if out.get('ok') else 'FAIL'} {out['item']}: {out.get('why')} | " + " | ".join(parts)
