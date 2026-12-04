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


def rehearse_recover(meas_or_scene, joints_now: Dict[str, float], home: Dict[str, float]) -> Dict:
    """Run `recover` in a fresh twin of the scene with the robot at `joints_now` (torso included):
    ok if every arm and torso joint got home and nothing but the robot's own parts touched anything."""
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import TabletopMeas, to_scene

    scene = to_scene(meas_or_scene) if isinstance(meas_or_scene, TabletopMeas) else meas_or_scene
    r = SimRobot(scene=scene, start_joints=joints_now, sensor_noise=False)
    hits: set = set()

    def watch(_t):
        hits.update(r.bumps())
        return None

    r.reflex = watch
    out: Dict = {}
    recover(r, SimSkills(r, stationary=True, allow_torso=True), home, out)
    names = [j for j in home]
    off = max((abs(v - home[j]) for j, v in zip(names, r.joint_positions(names))), default=0.0)
    rec = out.get("recover", {})
    return {"ok": bool(rec.get("home_ok")) and not hits and off < 0.02, "home_ok": rec.get("home_ok"),
            "worst_joint_off_rad": round(float(off), 4), "hits": sorted(hits), "error": rec.get("error")}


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
            if home and max((abs(now[j] - home[j]) for j in ik.joints if j in home), default=0.0) < 0.01:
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
        torso = {j: home[j] for j in robot.profile.groups.get("body", []) if j in home}
        if hasattr(robot, "d") and _home_in_joints(robot, skills, home, torso, out):
            return
        if torso and max(abs(v - home[j]) for j, v in zip(torso, robot.commanded_positions(list(torso)))) > 0.01:
            # a pick leaned the torso: it straightens back to the start crouch while the arm that's
            # furthest from home carries its hand in a straight line to where home puts it (one
            # move, as a person sits back while pulling the hand in); the other hand stays still in
            # the room. Then the usual straight move + glide below finishes each arm.
            from roplay.motion.grab import reach_while_leaning

            far, worst = None, 0.01
            for arm, ik in skills.gp.iks.items():
                now = dict(zip(ik.joints, robot.commanded_positions(ik.joints), strict=True))
                dq = max((abs(now[j] - home[j]) for j in ik.joints if j in home), default=0.0)
                if dq > worst:
                    far, worst = arm, dq
            if far is not None:
                ik = skills.gp.iks[far]
                ik.sync(robot.d.qpos)
                ik.set_joints(torso)
                p, q = ik.fk({j: home[j] for j in ik.joints if j in home}, frame="world")
            else:
                ik = next(iter(skills.gp.iks.values()))
                ik.sync(robot.d.qpos)
                p, q = ik.fk(dict(zip(ik.joints, robot.commanded_positions(ik.joints), strict=True)), frame="world")
                far = next(iter(skills.gp.iks))
            reach_while_leaning(robot, skills.gp.iks, torso, far, p, q, speed=0.10, sync_qpos=robot.d.qpos)
            out["home_how"] = "torso back with the hand"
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
                # the straight hand move ended on another arm shape (after several moves in a row):
                # a plain joint move home, if every pose along it keeps the arm clear of the world
                gap = joint_path_gap(robot, ik.joints, last, goal)
                out[f"{arm}_joint_home_gap_m"] = round(gap, 3)
                if gap < _home_gap(robot, ik.joints, last, goal):
                    out["home_ok"] = False
                    out["home_why"] = (f"{arm} arm ended on another arm shape and the joint move home passes "
                                       f"{gap * 1e3:.0f} mm from something; left it there")
                    return
                robot.move_joints(list(ik.joints), [goal[j] for j in ik.joints], vel=0.2)
        out["home_ok"] = True
    except Interrupted as e:
        out["home_ok"] = False
        out["home_stopped"] = e.reason


def _home_in_joints(robot, skills, home: Dict[str, float], torso: Dict[str, float], out: Dict) -> bool:
    """Home in joint space (as a person lets the arm fall back to rest), if some order of these moves
    keeps every arm clear all the way -- torso and arms together; the arms first, then the torso;
    the torso first, then the arms; else a planned joint path around what's in the way. True if it
    went home that way."""
    from roplay.motion.grab import joint_move, joint_reach_clear

    iks = skills.gp.iks
    arms = [j for ik in iks.values() for j in ik.joints if j in home]
    names = list(torso) + arms
    now = dict(zip(names, robot.commanded_positions(names), strict=True))
    goal = {j: home[j] for j in names}
    if max(abs(now[j] - goal[j]) for j in names) < 0.01:
        out["home_ok"] = True
        return True
    mid_arms = {**now, **{j: home[j] for j in arms}}  # arms home, torso still leaning
    mid_torso = {**now, **torso}  # torso home, arms as they are
    for tag, legs in (("together", [(now, goal)]), ("arms first", [(now, mid_arms), (mid_arms, goal)]),
                      ("torso first", [(now, mid_torso), (mid_torso, goal)])):
        if all(joint_reach_clear(iks, a, b, robot.d.qpos) for a, b in legs):
            for a, b in legs:
                joint_move(robot, a, b, frac_vmax=0.5)
            out.update(home_ok=True, home_how=tag)
            return True
    from roplay.motion.jointplan import plan_joint_path, stream_joint_path

    path = plan_joint_path(iks, now, goal, sync_qpos=robot.d.qpos, profile=robot.profile)
    if path is not None:
        stream_joint_path(robot, path)
        out.update(home_ok=True, home_how=f"planned ({len(path) - 1} legs)")
        return True
    return False


HOME_PATH_GAP_M = 0.015  # a joint move home must keep every arm / finger part this far from the world
HOME_GAP_SLACK = 0.003  # m: ... or, when it starts or ends closer than that (an arm parked by the table edge),
HOME_GAP_MIN = 0.005  # never this much closer than its ends, and never under HOME_GAP_MIN


def _home_gap(robot, joints, q0, q1) -> float:
    """The gap a joint move home must keep: HOME_PATH_GAP_M, less where the start or the home pose
    itself is closer (the real crouch parks the left hand 15 mm from the table edge)."""
    ends = min(joint_path_gap(robot, joints, q0, q0, n=1), joint_path_gap(robot, joints, q1, q1, n=1))
    return max(HOME_GAP_MIN, min(HOME_PATH_GAP_M, ends - HOME_GAP_SLACK))


ROBOT_PREFIXES = ("arm_", "gripper_", "body_", "head_", "base_link", "chassis")


def joint_path_gap(robot, joints, q0: Dict[str, float], q1: Dict[str, float], n: int = 40) -> float:
    """Smallest distance between the arm (links and fingers) and anything not the robot (table, bin,
    items) over a straight joint move q0 -> q1, sampled at n poses, in the robot's model (the twin's
    physics or the real robot's mirror). Capped at 0.1 m."""
    import mujoco
    import numpy as np

    m = robot.m if hasattr(robot, "m") else robot.model
    d = mujoco.MjData(m)
    d.qpos[:] = robot.d.qpos
    name = lambda g: m.body(m.geom_bodyid[g]).name  # noqa: E731
    coll = [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g])
            and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE]
    arm = [g for g in coll if name(g).startswith(("arm_", "gripper_"))]
    world = [g for g in coll if not name(g).startswith(ROBOT_PREFIXES)]
    adr = {j: int(m.jnt_qposadr[m.joint(j).id]) for j in joints}
    best, ft = 0.1, np.zeros(6)
    for k in range(n + 1):
        a = k / n
        for j in joints:
            d.qpos[adr[j]] = q0[j] + a * (q1[j] - q0[j])
        mujoco.mj_kinematics(m, d)
        for ga in arm:
            for gb in world:
                best = min(best, mujoco.mj_geomDistance(m, d, ga, gb, 0.1, ft))
    return float(best)


def rehearse(meas_or_scene, item: str, start_joints: Optional[Dict[str, float]] = None, torso: bool = False,
             arms: Optional[Sequence[str]] = None, avoid: Sequence[str] = (), prior=None,
             record: bool = False, viewer=None) -> Dict:
    """Run the pick-and-place in a fresh twin of the scene, robot at `start_joints`. Returns the
    receipts plus `hits` (robot part | thing it touched) and `ok`. avoid: grip families not to use
    (they missed this item on the robot, or keep failing on its kind); the grip it used is in
    out["pick"]["data"]["grip"]. record: also return the twin's joint trajectory, stages and the
    item's path as out["traj"] (roplay.sim.trajrec; logging only). viewer: anything with sync()
    (and optionally attach(robot, skills)), synced after every physics chunk (a video renderer)."""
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
    sk.gp.prior = prior  # optional grip ranking from data (grasp_bench --prior)
    if avoid:
        sk.missed[item] = set(avoid)
    arm_names = [j for a in r.profile.arms.values() for j in a.joints] + list(r.profile.groups.get("body", []))
    home = dict(zip(arm_names, r.joint_positions(arm_names), strict=True))
    sk.rest = home  # after the drop the empty hand goes back to where it started
    rec = None
    if record or viewer is not None:
        from roplay.sim.trajrec import TrajRecorder

        rec = TrajRecorder(item=item, then=viewer).attach(r, sk)
    out = run_pick_place(r, sk, item, home)
    if record and rec is not None:
        out["traj"] = rec.to_dict()
    out["hits"] = sorted(hits)
    out["grips"] = list(sk.grip_log.records)  # every grip tried, as data (grip_log.py)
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
    lean = max_lean(out)
    lean_s = ("torso lean (rad, largest planned change per joint in a move): " + ", ".join(f"{j} {v:+.2f}" for j, v in lean.items())
              + f" | largest {max((abs(v) for v in lean.values()), default=0.0):.2f}") if lean else "torso: no lean"
    return f"{'PASS' if out.get('ok') else 'FAIL'} {out['item']}: {out.get('why')} | " + " | ".join(parts) + \
        f" | {lean_s}"


def max_lean(out: Dict) -> Dict[str, float]:
    """The largest planned torso change per joint over the run's pick and drop (rad, signed), from
    their receipts; joints that don't move are left out."""
    lean: Dict[str, float] = {}
    for k in ("pick", "drop"):
        for j, v in (((out.get(k) or {}).get("data") or {}).get("torso_lean") or {}).items():
            if abs(v) > 1e-3 and abs(v) > abs(lean.get(j, 0.0)):
                lean[j] = float(v)
    return lean
