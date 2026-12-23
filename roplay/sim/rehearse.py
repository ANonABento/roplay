"""Rehearse a pick-and-place in the twin before the real robot does it.

The twin is built from the same scene the real robot believes in, with the robot at its real joint
angles right now; the same skill code runs start to finish: look -> pick -> drop in the bin -> back
to where it started. It passes only if every step succeeds and the clearance gate (roplay.sim.gate)
held on every physics step: every robot part at least REHEARSE_GAP from the world (the table, the
bin, other items, the eyes' obstacles and unseen space) but for the finger pads on the item they
pick, the arms clear of the torso, head and each other, and the held item touching nothing on the
way. Only then does the real arm move (`roplay.runtime.g2.pick_place`). A recovery (up, then home)
is rehearsed the same way before the real arm does it (`rehearse_recover`).
"""

from __future__ import annotations

import os
import re

from typing import Callable, Dict, List, Mapping, Optional, Sequence

from roplay.robot.interface import Interrupted


def run_pick_place(robot, skills, item: str, home: Optional[Dict[str, float]] = None, merge_lift: bool = True) -> Dict:
    """look -> pick `item` -> drop it in the bin -> arms back to `home` (joint move). Works on any
    backend the skills run on (twin or real). Returns the receipts. `merge_lift`: the pick stops with the
    fingers closed and the drop lifts, carries and lowers in one motion (SimSkills.lift_into_transport);
    the rehearsal and the real run must agree on it (both run this)."""
    out: Dict = {"item": item}
    if pick_then() == "put_back":
        out["then"] = "put_back"
        merge_lift = False  # the pick lifts on its own, so the hold is read at the top, before the put-back
    with _span(robot, "pick_place"):
        skills.lift_into_transport = merge_lift
        try:
            res = _run_pick_place(robot, skills, item, home, out)
        finally:
            skills.lift_into_transport = False  # (a stop or a crash: nothing more moves from here)
        if getattr(skills, "_lift_pending", None) is not None and getattr(skills, "held", None) is not None:
            skills._finish_lift()  # the drop never got to it: the item up off the table, as it always was
    return res


PICK_THEN_ENV = "ROPLAY_PICK_THEN"


def pick_then() -> str:
    """What a pick_place does with the item once it is up: "bin" (the default: drop it in the bin) or "put_back"
    (env ROPLAY_PICK_THEN=put_back: set it down where it was picked from, open, home). The put-back is the grip
    trials' self-reset (scripts/grip_trials.py): the item stays on the table, so the robot can try it again with
    no one resetting it. The rehearsal and the real run read the same switch (same process), so the real run
    replays what was rehearsed."""
    import os

    v = os.environ.get(PICK_THEN_ENV, "").strip().lower().replace("-", "_")
    return "put_back" if v in ("put_back", "putback", "table") else "bin"


def _span(robot, what: str):
    """The real robot's pick span (RealG2.pick_span, roplay.runtime.g2.pick_guard: the vendor's contact detection read
    on every tick, a trip stops and latches); nothing on the twin (no pick_span)."""
    import contextlib

    fn = getattr(robot, "pick_span", None)
    return fn(what) if fn is not None else contextlib.nullcontext()


def _is_trip(e: BaseException) -> bool:
    """The vendor's contact detection stopped the arm (roplay.runtime.g2.vendor_safety.ContactTrip, by name: this
    module never imports the robot's)."""
    return "ContactTrip" in {c.__name__ for c in type(e).__mro__}


def _held_reading(robot, skills, obj) -> Optional[Dict]:
    """The hold label at the top of the lift (grip trials): the finger reading vs the held item's width, after a
    short wait so a slow slip shows. None when nothing is held (the pick's own checks already said so)."""
    h = getattr(skills, "held", None)
    if h is None or h.item != obj.object_id:
        return None
    try:
        from roplay.embodiment import make_end_effector

        ee = skills.P.arms[h.arm].end_effector
        w0 = float(make_end_effector(robot, ee).width())
        robot.wait(HOLD_LABEL_S)
        w1 = float(make_end_effector(robot, ee).width())
    except Exception as e:  # noqa: BLE001 -- a label, never a reason to stop the run
        return {"error": f"{type(e).__name__}: {e}"}
    out = {"width_m": round(float(h.width), 4), "reading_m": round(w0, 4), "reading_after_m": round(w1, 4),
           "wait_s": HOLD_LABEL_S, "arm": h.arm}
    snap = getattr(robot, "snap_head_color", None)  # the real robot: a picture of the hand up there (the label to check)
    if callable(snap):
        out["head_jpg"] = snap(f"hold_{obj.object_id}")
    return out


HOLD_LABEL_S = 1.0  # s held at the top of the lift before the put-back (grip trials: a slow slip shows)


def _run_pick_place(robot, skills, item: str, home, out: Dict) -> Dict:
    skills.at = "table"
    skills.rest_used = None  # (this run's retreat sets it)
    look, objs = skills.look("table")
    out["look"] = look.model_dump()
    obj = next((o for o in objs if o.object_id == item), None)
    if obj is None:
        out.update(ok=False, why=f"{item} not on the table")
        return out
    pick = skills.pick(obj)
    out["pick"] = pick.model_dump()
    if hasattr(robot, "entries"):
        out["grasp_log"] = [dict(kind=e.kind, **e.data) for e in robot.log if e.kind in ("grasp_pose", "grasp_steps", "hold_reading")]
    if not pick.ok:
        out.update(ok=False, why=f"pick {pick.status}: {pick.say}")
        _home(robot, skills, home, out)
        return out
    if out.get("then") == "put_back":
        out["held_at_top"] = _held_reading(robot, skills, obj)
        skills.put_back_only = True
        try:
            drop = skills.place(obj, "table", "quick_place")
        finally:
            skills.put_back_only = False
    else:
        drop = skills.discard(obj)
    out["drop"] = drop.model_dump()
    if not drop.ok:
        out.update(ok=False, why=f"drop {drop.status}: {drop.say}")
        if getattr(skills, "held", None) is None and drop.status == "failed":
            # the hand is empty (it slipped out at the lift: a miss): home, as a failed pick does (12-12)
            _home(robot, skills, home, out)
        return out  # still holding it: don't swing the arm home with the item
    used = getattr(skills, "rest_used", None)
    if used:  # where the retreat took the hand (the start pose, or the ready pose: it stays there)
        out["rest"] = dict(used)
        if home and getattr(skills, "wait_ready", False):
            home = {**home, **used}
    _home(robot, skills, home, out)
    out["ok"] = out.get("home_ok", True)
    out.setdefault("why", "done" if out["ok"] else "couldn't get back to the start pose")
    return out


def rehearse_recover(meas_or_scene, joints_now: Dict[str, float], home: Dict[str, float], torso: bool = False,
                     arms: Optional[Sequence[str]] = None, drop_items: Sequence[str] = (),
                     cap_rad_s: Optional[float] = None) -> Dict:
    """Run `recover` (each arm up RETREAT_UP_M, then home) in a fresh twin of the scene with the robot
    at `joints_now` (every joint the robot reads: arms, torso, head), under the clearance gate. Call it
    before ANY real recover -- the software-error retreat and `--recover`, with or without the torso.

    home: the joints to go back to (arm joints; torso joints too when `torso`). torso False: the torso
    stays where it is (its joints in `home` are ignored). arms: the arms the run used (default: every
    arm in home). drop_items: items not to put in the twin (the one that was being picked: it may be in
    the hand or anywhere by now). A pair already touching at the start may separate, not get deeper.

    Returns {"ok", "home_ok", "worst_joint_off_rad", "hits", "clearance" (gate report), "why", "error",
    "t_sim_s", "wall_s"}; ok only if every arm (and the torso, when asked) got home and the gate held."""
    import time as _time

    from roplay.sim.gate import ClearanceGate
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import TabletopMeas, to_scene

    t0 = _time.time()
    if isinstance(meas_or_scene, TabletopMeas):
        meas = meas_or_scene
        if drop_items:
            meas = meas.model_copy(update={"items": [i for i in meas.items if i.name not in set(drop_items)]})
        scene = to_scene(meas)
    else:
        scene = meas_or_scene
        if drop_items:
            scene = scene.model_copy(update={"items": [i for i in scene.items if i.name not in set(drop_items)]})
    r = SimRobot(scene=scene, start_joints=joints_now, sensor_noise=False)
    body = set(r.profile.groups.get("body", []))
    home = {j: v for j, v in home.items() if torso or j not in body}
    if arms is None:
        arms = [a for a, sp in r.profile.arms.items() if any(j in home for j in sp.joints)]
    gap = gap_for_session(r.profile, cap_rad_s)  # S9: as rehearse(); an unmeasured cap fails closed
    if not gap["ok"]:
        return {"ok": False, "why": gap["why"], "home_ok": None, "worst_joint_off_rad": None, "hits": [],
                "clearance": None, "error": None, "torso": torso, "arms": list(arms), "dropped_items": list(drop_items),
                "t_sim_s": 0.0, "wall_s": round(_time.time() - t0, 1), "gap": gap, "refused": "speed_gap"}
    gate = ClearanceGate(r, start_contact_ok=True, keepout=_keepout(meas_or_scene, r), **gate_gap(gap)).attach()
    out: Dict = {}
    recover(r, SimSkills(r, stationary=True, allow_torso=torso, arms=list(arms)), home, out)
    gate.detach()
    names = [j for j in home]
    off = max((abs(v - home[j]) for j, v in zip(names, r.joint_positions(names))), default=0.0)
    rec = out.get("recover", {})
    rep = gate.report()
    ok = bool(rec.get("home_ok")) and gate.ok and off < HOME_TOL_RAD
    why = "home, clear all the way" if ok else "; ".join(w for w in (
        gate.why(), "" if rec.get("home_ok") else f"didn't get home ({rec.get('home_why') or rec.get('error') or '?'})",
        "" if off < HOME_TOL_RAD else f"a joint ended {off:.3f} rad off home") if w)
    return {"ok": ok, "why": why, "home_ok": rec.get("home_ok"), "worst_joint_off_rad": round(float(off), 4),
            "hits": sorted(gate.hits), "clearance": rep, "error": rec.get("error"), "torso": torso,
            "arms": list(arms), "dropped_items": list(drop_items), "t_sim_s": round(r.now(), 1),
            "wall_s": round(_time.time() - t0, 1), "gap": gap_receipt(gap, rep)}


RETREAT_UP_M = 0.06  # recovery: the hand first goes this far straight up, clear of the table and items
HOME_TOL_RAD = 0.02  # a rehearsed recovery counts as home with every joint this close (SIM-36: was a literal)
AT_HOME_RAD = 0.01  # a joint this close to its goal is already there: no move planned for it (SIM-36)
SETTLE_AFTER_S = 0.3  # s the twin runs on after the pick-and-place, still watched by the gate (SIM-40: was a literal)


def recover(robot, skills, home: Optional[Dict[str, float]], out: Dict) -> None:
    """After a run went wrong in software (not an operator stop): every arm away from home goes
    straight up RETREAT_UP_M (clear of whatever it was reaching for), then home the usual way
    (straight hand move + joint glide). Never raises: what happened goes in out["recover"]."""
    from roplay.motion.cartesian import move_tcp

    rec: Dict = {}
    try:
        with _span(robot, "recover"):  # (the real robot: the vendor's contact detection read on every tick)
            robot.end_servo()
            for arm, ik in skills.gp.iks.items():
                now = dict(zip(ik.joints, robot.joint_positions(ik.joints), strict=True))
                if home and max((abs(now[j] - home[j]) for j in ik.joints if j in home), default=0.0) < AT_HOME_RAD:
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
        if _is_trip(e):  # the vendor stopped it on the way home: latched, a person looks (pick_guard)
            rec["trip"] = getattr(e, "trip", None)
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
        if torso and max(abs(v - home[j]) for j, v in zip(torso, robot.commanded_positions(list(torso)))) > AT_HOME_RAD:
            # a pick leaned the torso: it straightens back to the start crouch while the arm that's
            # furthest from home carries its hand in a straight line to where home puts it (one
            # move, as a person sits back while pulling the hand in); the other hand stays still in
            # the room. Then the usual straight move + glide below finishes each arm.
            from roplay.motion.grab import reach_while_leaning

            far, worst = None, AT_HOME_RAD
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
            if len(goal) < len(ik.joints) or max(abs(now[j] - goal[j]) for j in goal) < AT_HOME_RAD:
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
    if max(abs(now[j] - goal[j]) for j in names) < AT_HOME_RAD:
        out["home_ok"] = True
        return True
    mid_arms = {**now, **{j: home[j] for j in arms}}  # arms home, torso still leaning
    mid_torso = {**now, **torso}  # torso home, arms as they are
    for tag, legs in (("together", [(now, goal)]), ("arms first", [(now, mid_arms), (mid_arms, goal)]),
                      ("torso first", [(now, mid_torso), (mid_torso, goal)])):
        if all(joint_reach_clear(iks, a, b, robot.d.qpos) for a, b in legs):
            for a, b in legs:
                joint_move(robot, a, b)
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


def _item_prior(meas_or_scene, item: str):
    """The item's own grasp outcomes from the item memory (learn.real_grips.ItemGripPrior), when the look matched
    it to a memory (ItemMeas.memory_id) and it has some; else None (the ranking as before)."""
    try:
        it = next((i for i in getattr(meas_or_scene, "items", []) if getattr(i, "name", None) == item), None)
        mid = getattr(it, "memory_id", None)
        if not mid:
            return None
        from roplay.learn.real_grips import ItemGripPrior
        from roplay.storage.item_memory import ItemMemory

        return ItemGripPrior.for_item(ItemMemory.default(), mid, kind=getattr(it, "kind", ""),
                                      shape=None)
    except Exception:  # noqa: BLE001 -- a broken memory never fails a rehearsal
        return None


def bin_absent_refusal(meas_or_scene, item: str) -> Optional[Dict]:
    """The rehearsal's answer when the scene's bin is a placeholder (the eyes saw no bin: BinMeas.fit.absent ->
    venue Bin.absent, EYE-39 / audit B2): every rehearsal drops into the bin, so there is nothing to rehearse and the
    real arm must not move. A refusal with a speakable reason (`say`, `why`), the arm in service; None: a real bin.
    Never a fallback bin."""
    b = getattr(meas_or_scene, "bin", None)
    if b is None:
        b = getattr(getattr(meas_or_scene, "venue", None), "bin", None)
    absent = getattr(b, "absent", None)
    if not absent:
        return None
    from roplay.sim.skills import bin_absent_line

    say = bin_absent_line(item)
    return {"item": item, "ok": False, "why": f"I can't see the bin ({absent})", "say": say, "bin_absent": absent,
            "refused": "bin_absent", "hits": [], "clearance": None, "grips": [], "t_sim_s": 0.0}


def session_cap_rad_s(profile, robot=None, env=None) -> float:
    """The fastest the real arm may run in this session (rad/s): the cap the rehearsal's gap must cover (S9). The
    profile's top class speed (speed_policy.session_top) when the session may run fast -- a robot with a person watch
    (`speed_cap` governor: it may reach CLEAR) or the operator-only flag (`robot.operator_only`, or
    ROPLAY_OPERATOR_ONLY set in `env` / the environment when no robot is given) -- else the NEAR cap. The session's
    worst case, not the cap of this tick: the rehearsal can't know which ticks will run fast."""
    import os

    from roplay.robot import speed_policy

    if robot is not None:
        fast = getattr(robot, "speed_cap", None) is not None or bool(getattr(robot, "operator_only", False))
    else:
        fast = speed_policy._on((os.environ if env is None else env).get(speed_policy.OPERATOR_ENV))
    return speed_policy.session_top(profile) if fast else speed_policy.near_cap(profile)


_GAP_SAID: set = set()


def gap_for_session(profile, cap_rad_s: Optional[float] = None, robot=None) -> Dict:
    """roplay.sim.gate.rehearsal_gap for this session's cap (`cap_rad_s`, default session_cap_rad_s), with `source`
    saying where the cap came from. Logs one line (once per cap per process) when the gap is widened."""
    import sys

    from roplay.sim.gate import rehearsal_gap

    src = "given" if cap_rad_s is not None else "session"
    cap = float(cap_rad_s) if cap_rad_s is not None else session_cap_rad_s(profile, robot=robot)
    g = dict(rehearsal_gap(cap), source=src)
    if g["ok"] and g["widened"] and round(cap, 6) not in _GAP_SAID:
        _GAP_SAID.add(round(cap, 6))
        print(f"[rehearse] gap up to {g['gap_m'] * 1e3:.1f} mm (from {g['base_m'] * 1e3:.0f}) for the "
              f"{cap:g} rad/s session cap: the real arm strays up to {g['deviation_m'] * 1e3:.1f} mm "
              f"({g['track_err_rad'] * 1e3:.0f} mrad at {g['lever_m']:g} m); each phase is held to the gap of the "
              f"speed it is commanded to run", file=sys.stderr, flush=True)
    return g


def gate_gap(g: Dict) -> Dict:
    """ClearanceGate's gap arguments for a session gap (gap_for_session, ok): the cap's gap as the ceiling, and the
    gap of each check sized by the joints' commanded speed (gate.SPEED_HOLD_S) from the same measured fit."""
    return {"gap": g["gap_m"], "cap_rad_s": g["cap_rad_s"], "base_gap": g["base_m"], "lever_m": g["lever_m"]}


def gap_receipt(g: Dict, clearance: Optional[Dict]) -> Dict:
    """The receipt's gap: the session's (gap_m: the widest any check could need) and `by_stage`, the gap each phase
    was held to by its commanded speed ({stage: {gap_m, cmd_rad_s, checks}}; gate.ClearanceGate.report)."""
    from roplay.sim.gate import carry_gap_floor

    by = (clearance or {}).get("gap_by_stage")
    out = dict(g, by_stage=by, sized_by="commanded joint speed" if by is not None else "session cap")
    floor = carry_gap_floor() if by is not None else None
    if floor is not None:  # (a carry floor under trial, ROPLAY_CARRY_GAP_MM: said; unset, the receipt is as before)
        out["carry_floor_m"] = round(floor, 4)
    return out


def gap_refusal(item: str, g: Dict) -> Dict:
    """The rehearsal's answer when the session cap has no measured gap (gate.rehearsal_gap failed closed): nothing is
    rehearsed, the real arm must not move."""
    return {"item": item, "ok": False, "why": g["why"], "say": g["why"][:1].upper() + g["why"][1:] + ".",
            "refused": "speed_gap", "gap": g, "hits": [], "clearance": None, "grips": [], "t_sim_s": 0.0}


def rehearse(meas_or_scene, item: str, start_joints: Optional[Dict[str, float]] = None, torso: bool = False,
             arms: Optional[Sequence[str]] = None, avoid: Sequence[str] = (), prior=None,
             record: bool = False, viewer=None, pose_std: Optional[Mapping[str, float]] = None,
             stop_early: bool = False, merge_lift: bool = True, draws: Optional[Sequence] = None,
             split=None, planner=None,
             rest: Optional[Mapping[str, float]] = None, ready: bool = False, memo: Optional[Dict] = None,
             on_plan: Optional[Callable[[str], None]] = None, cap_rad_s: Optional[float] = None,
             bin_low: bool = True, draws_score: bool = False) -> Dict:
    """Run the pick-and-place in a fresh twin of the scene, robot at `start_joints`. Returns the
    receipts plus `hits` (robot part | thing it touched) and `ok`. avoid: grip families not to use
    (they missed this item on the robot, or keep failing on its kind); the grip it used is in
    out["pick"]["data"]["grip"]. record: also return the twin's joint trajectory, stages and the
    item's path as out["traj"] (roplay.sim.trajrec; logging only), and the unseen space the gate kept
    out of as out["keepout"] (KeepOut.to_view; when the scene has views). viewer: anything with sync()
    (and optionally attach(robot, skills)), synced after every physics chunk (a video renderer).
    prior: grip ranking from data (anything with weight(option_name, kind)); None (default): the real robot's
    own grip outcomes (roplay.learn.real_grips, ROPLAY_DATA/a3/grips.jsonl) if there are any; False: none.
    pose_std: item -> the eyes' position spread (1 sigma xy, m) for the pick's finger fit (SimSkills.pose_std);
    default: the TabletopMeas's own (ItemMeas.pose_std), none for a Scene. The real run uses the same.
    merge_lift: the pick leaves the lift to the drop, which lifts, carries and lowers in one motion
    (run_pick_place); the real run must match (pick_place --real runs run_pick_place too; the voice
    path's separate pick and drop rehearse with False).
    draws: contact draws the held grip must also hold under (its close -> lift -> carry re-run per draw,
    roplay.sim.grip_draws); None (default): PESSIMISTIC_DRAWS only when grip_draws_on() (OFF by default:
    with them the twin refused the 12-05 side50 / top grips that held on the robot), else none; () for
    none. A draw that loses the item fails the rehearsal (out["grip_draws"] says which and where).
    split: free-space legs (reach, retreat, home; "carry": the carry too) kinematic and checked at their
    samples, contact windows physics (roplay.sim.split); None (default): env ROPLAY_REHEARSAL_SPLIT, off
    unless set: today's rehearsal exactly. planner: with split, supplies the free-space legs' paths (SplitRun's `planner`);
    out["split"] lists the legs and their checks.
    rest: where the empty hand ends after the drop (arm joints; default: where it started). A ready pose
    by the table between the items of a request (roplay.motion.ready) instead of the way back to the
    start: rehearsed and gated like every other move, the real run replays it. ready: more items of the
    request come next: after the drop the hand goes to a ready pose by the table (roplay.motion.ready,
    solved from the arm after the drop) when one passes, else to `rest` / the start; out["rest"] says where.
    memo: a dict kept between rehearsals of the same look (rehearse_grips' tries: the same scene, start and item;
    `look_memo`): the finger fits and the unseen space (and its view) are worked out once and reused. Both are pure
    functions of their inputs, so a hit is the very answer computing it again gives (the split planner's memo,
    curobo_legs, does the same). None: nothing kept.
    on_plan: told the pick's first planned grip (its name) as soon as the planner has it (observation only).
    cap_rad_s: the fastest the real arm may run in this session (S9: the gate's world gap widens to cover its measured
    tracking error, gate.rehearsal_gap); None: session_cap_rad_s (the NEAR cap unless the operator-only flag is set).
    A cap faster than anything measured refuses (out["refused"] = "speed_gap"). out["gap"] says which gap and why.
    bin_low: the drop tries spots just above the bin's floor first (SimSkills.discard, 12-12); False: at the opening
    only (rehearse_grips' second go at a grip whose low drop the gate stopped). out["drop_spot"]: the drop it planned.
    draws_score: the draws only score the grip (the grip library's dreaming, roplay.learn.dream): every draw is run and
    out["grip_draws"] says how many held; a loss doesn't fail the rehearsal. Default False: as above."""
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import TabletopMeas, pose_stds, to_scene

    from roplay.sim.gate import ClearanceGate

    from roplay.sim.split import split_mode

    import time as _time

    t_wall = _time.perf_counter()
    scene = to_scene(meas_or_scene) if isinstance(meas_or_scene, TabletopMeas) else meas_or_scene
    refused = bin_absent_refusal(scene, item)
    if refused is not None:  # no bin seen: nothing to rehearse a drop into (never a fake bin)
        return refused
    r = SimRobot(scene=scene, start_joints=start_joints, sensor_noise=False)
    gap = gap_for_session(r.profile, cap_rad_s)  # S9: the world gap this session's real cap needs (never under 20 mm)
    if not gap["ok"]:  # faster than anything measured: fail closed, nothing rehearsed, nothing moves
        return gap_refusal(item, gap)
    sk = SimSkills(r, stationary=True, allow_torso=torso, arms=arms)
    sk.bin_low = bin_low
    plan_t = _time_plans(sk.gp, on_plan)  # (observation only: how long the grip planner took, for the console's timing)
    # (a split rehearsal's planner that keeps the look's unseen space between its tries: the same scene, the same
    # grid; else built here, as ever)
    ko_of = getattr(planner, "keepout_for", None) if planner is not None and split_mode(split) else None
    if ko_of is None and memo is not None:
        ko_of = lambda meas, r_, build: _memo_keepout(memo, meas, r_, build)  # noqa: E731
    if memo is not None:  # (a split planner's own memo, when it has one, replaces this at SplitRun.attach)
        sk.gp.fit_memo = memo.setdefault("fit", {})
        from roplay.motion.ik import ik_memo_on

        if ik_memo_on():  # the arm IK's solves too (ArmIK.solve: keyed by the whole scene state and the solver's
            # make-up): a try that checks a grip or drop spot an earlier try of this look checked gets its very answer
            shared = memo.setdefault("ik", {})
            for ik in sk.gp.iks.values():
                ik._solve_memo, ik._memo_shared = shared, True
            if getattr(sk.gp, "search", None) is not None:  # ... and the grasp search's batched IK, row by row
                sk.gp.search.row_memo = memo.setdefault("chain_ik", {})
    gate = ClearanceGate(r, item=item, stage=lambda: getattr(sk, "activity", "") or "",
                         # (a lift the pick left to the drop is still the pick's: the item counts as held from the top of
                         # it, as when the pick lifted it itself)
                         held=lambda: sk.held.item if sk.held is not None and not (sk.activity or "").startswith("pick:")
                         else None, **gate_gap(gap),
                         keepout=ko_of(meas_or_scene, r, _keepout) if ko_of is not None else _keepout(meas_or_scene, r))
    sk.gp.keepout = gate.keepout  # the planner checks the gate's unseen-space rule on each grip's reach
    if getattr(sk.gp, "search", None) is not None:  # (hook) the grasp search also checks the drop over the bin
        from roplay.motion.grasp_search import bin_spots_of

        sk.gp.search.bin_spots = bin_spots_of(r)
    if prior is None:  # the real robot's own grip outcomes (grip_log, source 'robot'), when there are any
        from roplay.learn.real_grips import RealGripPrior

        prior = RealGripPrior.load()
        mine = _item_prior(meas_or_scene, item)  # ... and this very item's (item memory), when it has some
        if mine is not None:
            from roplay.learn.real_grips import Priors

            prior = Priors(prior, mine)
        from roplay.learn import grip_library

        if grip_library.enabled():  # ... and the grip library's evidence for this item's shape class (ranking only;
            # $ROPLAY_GRIP_LIBRARY=1, default off: off, nothing here runs)
            lib = grip_library.prior_for_scene(scene, item)
            if lib is not None:
                from roplay.learn.real_grips import Priors

                prior = Priors(prior, lib)
    sk.gp.prior = prior or None  # optional grip ranking from data (grasp_bench --prior); False: none
    if pose_std is None and isinstance(meas_or_scene, TabletopMeas):
        pose_std = pose_stds(meas_or_scene)
    sk.pose_std = dict(pose_std or {})
    if avoid:
        sk.missed[item] = set(avoid)
    arm_names = [j for a in r.profile.arms.values() for j in a.joints] + list(r.profile.groups.get("body", []))
    home = dict(zip(arm_names, r.joint_positions(arm_names), strict=True))
    if rest:  # the ready pose (only the joints it names; the rest of the body as it started)
        home.update({j: float(v) for j, v in rest.items() if j in home})
    sk.rest = home  # after the drop the empty hand goes back to where it started (or to the ready pose)
    sk.wait_ready = bool(ready)
    rec = None
    if record or viewer is not None:
        from roplay.sim.trajrec import TrajRecorder

        rec = TrajRecorder(item=item, then=viewer).attach(r, sk)
    gate.stop_early = stop_early
    gate.attach()
    from roplay.sim.split import SplitRun, split_mode

    free = split_mode(split)
    sp = SplitRun(r, sk, gate, planner=planner, free=free).attach() if free else None
    from roplay.sim.grip_draws import SegmentRecorder

    if draws is None:
        draws = PESSIMISTIC_DRAWS if grip_draws_on() else ()
    draws = tuple(draws)
    seg_rec = SegmentRecorder(r, sk, item).attach() if draws else None
    from roplay.robot.interface import Interrupted

    from roplay.robot.safety import SafetyViolation

    try:
        out = run_pick_place(r, sk, item, home, merge_lift=merge_lift)
    except Interrupted as e:  # the early stop outside a skill's own handling (the look, the way home)
        out = {"item": item, "ok": False, "why": f"stopped: {e}"}
        grip = getattr(sk, "planned_grip", None)
        if grip:  # (the grip it ran with: rehearse_grips tries the drop at the opening / the next grip, 12-12 scorecard:
            # a gate stop at a low drop's release named no grip, so neither was tried)
            out["pick"] = {"status": "stopped", "say": f"stopped: {e}", "data": {"grip": grip}}
    except SafetyViolation as e:
        # the twin's own safety check refused a command this plan would send: a refusal of this grip (the
        # real arm never runs it), not a crash -- rehearse_grips plans again without it
        grip = getattr(sk, "planned_grip", None)
        out = {"item": item, "ok": False, "why": f"the twin's safety check refused a planned command ({e})",
               "safety_refused": str(e), "pick": {"status": "failed", "say": f"refused by the safety check: {e}",
                                                  "data": {"grip": grip}} if grip else None}
        if out["pick"] is None:
            out.pop("pick")
    gate.stop_early = False  # the verdict is in: no more early stops
    if seg_rec is not None:
        seg_rec.detach()
    r._step(int(round(SETTLE_AFTER_S / r.m.opt.timestep)))  # after the run: the arm comes to rest, still watched
    if sp is not None:
        sp.detach()  # (the last free-space leg checked)
    gate.detach()
    if record and rec is not None:
        out["traj"] = rec.to_dict()
    if record and gate.keepout is not None:  # what the gate kept out of, for the console's plan view
        out["keepout"] = _keepout_view(memo, gate.keepout)
    out["hits"] = sorted(gate.hits)
    out["drop_spot"] = getattr(sk, "last_drop", None)
    out["clearance"] = gate.report()
    out["gap"] = gap_receipt(gap, out["clearance"])  # S9: gap_m (the cap's), its source, and the gap by phase
    out["grips"] = list(sk.grip_log.records)  # every grip tried, as data (grip_log.py)
    out["t_sim_s"] = round(r.now(), 1)
    out["physics"] = _physics_note(meas_or_scene)
    out["untested_geometry"] = geometry_note(meas_or_scene, start_joints)  # S5: [] when the twin covers this stance
    if sp is not None:
        out["split"] = sp.report()
    if not gate.ok:
        out["ok"] = False
        out["why"] = gate.why() + ("" if out.get("why") in (None, "done") else f"; {out['why']}")
    if seg_rec is not None and out.get("ok"):
        _check_draws(out, seg_rec, draws, score_only=draws_score)
    wall = _time.perf_counter() - t_wall
    out["timing"] = {"wall_s": round(wall, 3), "plan_s": round(plan_t["s"], 3), "plan_n": plan_t["n"],
                     "rehearse_s": round(max(0.0, wall - plan_t["s"]), 3)}
    return out


def _time_plans(gp, on_plan: Optional[Callable[[str], None]] = None) -> Dict:
    """Time every gp.plan call (the grip planner: stance, grip, IK) into the returned {"n", "s"}; the calls and
    their answers are untouched (an instance attribute over the method: nothing else on gp changes).
    on_plan: told the grip of the first plan that found one (observation only: rehearse_grips' speculative
    next try, roplay.sim.rehearse_par)."""
    import time as _time

    acc = {"n": 0, "s": 0.0, "told": on_plan is None}
    plan = getattr(gp, "plan", None)
    if plan is None:
        return acc

    def timed(*a, **kw):
        t0 = _time.perf_counter()
        try:
            got = plan(*a, **kw)
        finally:
            acc["n"] += 1
            acc["s"] += _time.perf_counter() - t0
        if not acc["told"] and getattr(got, "ok", False) and getattr(got, "option", None) is not None:
            acc["told"] = True
            try:
                on_plan(got.option.name)
            except Exception:  # noqa: BLE001 -- an observer's failure never touches the rehearsal
                pass
        return got

    gp.plan = timed
    return acc


def _draws():
    """The grip must also hold under each of these, not only in the nominal twin
    (docs/research/landscape/grip_realism.md; roplay.sim.calib.grip_grid): contact draws spanning the
    region where the twin matches every real 12-04/12-05 grip. mu None = the item's own pad-item
    friction (its band's slippery end in a fail-safe rehearsal) times mu_scale."""
    from roplay.sim.grip_draws import ContactDraw

    # region (grip_grid, 12-05): mu 0.40-0.45, 20-40 N, torsion 3-20 mm, multiccd either; the default
    # (0.425, 25 N, 3 mm) is its conservative middle, these push to its weak edges one at a time
    return (ContactDraw(None, 25.0, 0.003, mu_scale=0.94, label="low mu (x0.94)"),
            ContactDraw(None, 20.0, 0.003, multiccd=False, label="weak squeeze 20 N, one-point contacts"),
            ContactDraw(None, 25.0, 0.002, label="low torsion 2 mm"),
            ContactDraw(None, 25.0, 0.003, mass_scale=1.25, label="heavier x1.25"))


PESSIMISTIC_DRAWS = _draws()


def grip_draws_on() -> bool:
    """The pessimistic contact draws' switch (rehearse(draws=None)): env ROPLAY_GRIP_DRAWS (on/off, 1/0,
    true/false) over configs/motion_timing.yaml `grip_draws`. Default OFF: with the 4 draws the twin
    refused the 12-05 side50 and top grips that held on the real robot (false refusals); turn on once the
    gripper protocol (docs/robot_day_runbook.md section L) has measured the contact spread."""
    import os

    v = os.environ.get("ROPLAY_GRIP_DRAWS")
    if v is None or not v.strip():
        from roplay.motion import timing

        v = timing._config().get("grip_draws", False)
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("on", "1", "true", "yes")


def default_draw(seg=None):
    """The twin's default contact as a draw (what the nominal rehearsal runs)."""
    from roplay.sim.g2_model import DEFAULT_GRIP
    from roplay.sim.grip_draws import SQUEEZE_N_PER_NM, ContactDraw

    return ContactDraw(None, DEFAULT_GRIP.grip_torque_nm * SQUEEZE_N_PER_NM, DEFAULT_GRIP.pad_torsion, label="default")


def _check_draws(out: Dict, rec, draws, score_only: bool = False) -> None:
    """Re-run the held grip's close -> lift -> carry under each draw; a loss fails the rehearsal (score_only: every
    draw runs, the count goes in out["grip_draws"], nothing fails)."""
    import time as _time

    from roplay.sim.grip_draws import run_draw

    t0 = _time.perf_counter()
    seg = rec.segment()
    if seg is None:
        return
    res = []
    for dr in draws:
        res.append(run_draw(seg, dr))
        if not res[-1].held and not score_only:
            break  # the verdict is in
    lost = [x for x in res if not x.held]
    out["grip_draws"] = {"ok": not lost, "segment_s": round(seg.secs, 1), "wall_s": round(_time.perf_counter() - t0, 2),
                         "draws": [x.to_dict() for x in res]}
    if score_only:
        out["grip_draws"].update(n=len(res), held=len(res) - len(lost))
        return
    if lost:
        x = lost[0]
        out["ok"] = False
        out["why"] = (f"grip holds only in the nominal twin: lost at the {x.lost_at} under contact draw "
                      f"'{x.draw.short()}' ({x.why}; item moved {x.shift_mm:.0f} mm, turned {x.turn_deg:.0f} deg in the hand)")


def _keepout(meas_or_scene, r):
    """The space within reach the scene's views didn't see (roplay.sim.keepout), or None (no views)."""
    from roplay.sim.keepout import KeepOut
    from roplay.sim.tabletop import TabletopMeas

    return KeepOut.from_meas(meas_or_scene, r.m) if isinstance(meas_or_scene, TabletopMeas) else None


def _memo_keepout(memo: Dict, meas, r, build):
    """The look's unseen space from `memo` (rehearse's), built on the first rehearsal of the look. Keyed by the
    scene object itself (and the model's geometry: the robot's own space at each view comes from it)."""
    key = _model_key(r.m)
    hit = memo.get("keepout")
    if hit is None or hit[1] != key or not _same_scene(hit[0], meas):
        hit = memo["keepout"] = (meas, key, build(meas, r))
    return hit[2]


def _same_scene(a, b) -> bool:
    """The same scene object, or an equal one (a RehearsedSkills look rehearsed again: rebuilt, same content)."""
    if a is b:
        return True
    try:
        return type(a) is type(b) and bool(a == b)
    except Exception:  # noqa: BLE001 -- (fields that don't compare plainly: not the same, build it again)
        return False


def _model_key(m) -> bytes:
    import hashlib

    import numpy as np

    h = hashlib.sha1()
    for a in (m.qpos0, m.body_pos, m.body_quat, m.geom_pos, m.geom_quat, m.geom_size, m.geom_type, m.geom_bodyid,
              m.jnt_qposadr):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.digest()


def _keepout_view(memo: Optional[Dict], ko) -> Dict:
    """ko.to_view(), once per unseen space in `memo` (a copy each time: the caller owns its dict)."""
    if memo is None:
        return ko.to_view()
    hit = memo.get("keepout_view")
    if hit is None or hit[0] is not ko:
        hit = memo["keepout_view"] = (ko, ko.to_view())
    v = hit[1]
    return dict(v, lo=list(v["lo"]), shape=list(v["shape"]), boxes=[list(b) for b in v["boxes"]], note=dict(v["note"]))


def geometry_note(meas_or_scene, joints: Optional[Mapping[str, float]] = None) -> List[Dict]:
    """S5 (audit 12-08): what of this scene's stance (the table's near edge, turn, height, side offset; the head
    pitch it was seen at) lies outside what the twin's coverage sweeps test (sim/coverage.py,
    configs/twin_coverage.yaml). Logged loudly and carried in the receipt; never a refusal by itself (the refusing
    checks are RealG2.check_scene's). [] = covered. Never raises (a note can't fail a rehearsal)."""
    try:
        from roplay.sim.coverage import untested_geometry

        out = untested_geometry(meas_or_scene, joints)
    except Exception as e:  # noqa: BLE001
        return [{"what": "unchecked", "say": f"the stance wasn't checked against the twin's coverage ({type(e).__name__}: {e})"}]
    if out:
        import logging

        logging.getLogger("roplay.sim.rehearse").warning("S5 untested geometry: %s", "; ".join(u["say"] for u in out))
    return out


def _physics_note(meas_or_scene) -> Dict:
    """What the rehearsal's physics took (for the receipt): the fail-safe shifts and what the item's
    friction does in the grip; the eyes' obstacles and unseen space."""
    from roplay.sim.tabletop import TabletopMeas, conservative_meas, fail_safe_on, grip_friction_note, resolve_overlaps

    out: Dict = {"grip": grip_friction_note()}
    if isinstance(meas_or_scene, TabletopMeas):
        out["fail_safe"] = conservative_meas(meas_or_scene)[1] if fail_safe_on() else "off: the best guess"
        out["overlaps"] = resolve_overlaps(meas_or_scene)[1]  # items the eyes put into the bin / each other
        obs = meas_or_scene.obstacles
        out["obstacles"] = {"seen_boxes": len(obs), "views": [v.source for v in meas_or_scene.views],
                            "unseen_checked": bool(meas_or_scene.views), "note": meas_or_scene.obstacle_note}
        out["table_near_edge_seen"] = meas_or_scene.table.near_edge_seen
        out["table_top"] = meas_or_scene.table.tilt_receipt()  # built tilted as measured, or level and why
    return out


def summary(out: Dict) -> str:
    def rc(k):
        r = out.get(k)
        return f"{k}: {r['status']} ({r['say']})" if r else ""

    parts = [p for p in (rc("pick"), rc("drop")) if p]
    c = out.get("clearance") or {}
    if c.get("min_world_m"):
        from roplay.sim.gate import min_clearance_line

        g = out.get("gap") or {}
        if c.get("gap_by_stage"):  # the gap of each phase by its commanded speed: the clearance / the gap it needed
            parts.append(f"min clearance/gap mm (gap by commanded speed, up to {c['gap_m'] * 1e3:.1f} at the "
                         f"{g.get('cap_rad_s', 0):g} rad/s cap): {min_clearance_line(c)}")
            from roplay.sim.gate import gap_by_stage_line

            parts.append(f"gap by phase (widest mm @ commanded rad/s): {gap_by_stage_line(c)}")
        else:
            wide = f", widened for {g['cap_rad_s']:g} rad/s" if g.get("widened") else ""
            parts.append(f"min clearance mm (gap {c['gap_m'] * 1e3:.0f}{wide}): {min_clearance_line(c)}")
    lean = max_lean(out)
    lean_s = ("torso lean (rad, largest planned change per joint in a move): " + ", ".join(f"{j} {v:+.2f}" for j, v in lean.items())
              + f" | largest {max((abs(v) for v in lean.values()), default=0.0):.2f}") if lean else "torso: no lean"
    ug = out.get("untested_geometry") or []
    if ug:  # S5: the receipt (rec["summary"], the rehearsal log) says the stance is outside the twin's coverage
        parts.append("UNTESTED GEOMETRY: " + "; ".join(str(u.get("say")) for u in ug))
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


def memo_on() -> bool:
    """rehearse_grips' tries share a look memo (default on; $ROPLAY_REHEARSAL_MEMO=0: off, each try from scratch)."""
    import os

    return os.environ.get("ROPLAY_REHEARSAL_MEMO", "1") != "0"


REHEARSE_TRIES = 3  # grips a rehearsal tries before it says no (each failing try ends at its first violation)


def rehearse_grips(meas_or_scene, item: str, start_joints: Optional[Dict[str, float]] = None,
                   tries: int = REHEARSE_TRIES, avoid: Sequence[str] = (), log=None, **kw) -> Dict:
    """rehearse(), and when the gate says no to the grip it planned, again without that grip family (the
    next-best one), up to `tries`. Robot day 12-05: two looks of the same cube a few mm apart ranked a
    top grip first, whose reach went through space the camera couldn't see; the side grip the hour
    before passed. A failing try stops at its first violation (stop_early). Returns the last
    rehearsal, with out["tries"] = [{grip, ok, why}] for every try.
    The tries share a look memo (rehearse's `memo`: finger fits, unseen space; $ROPLAY_REHEARSAL_MEMO=0: none)
    -- the same answers, worked out once."""
    import time

    from roplay.motion.grip_log import grip_key

    refused = bin_absent_refusal(meas_or_scene, item)
    if refused is not None:  # (before any worker is forked: nothing to try)
        return {**refused, "tries": [{"grip": None, "ok": False, "why": refused["why"]}]}
    if "memo" not in kw:
        kw["memo"] = {} if memo_on() else None
    avoid = list(avoid)
    tried = []
    times: List[Dict] = []
    out: Dict = {}
    n = max(1, tries)
    from roplay.sim import rehearse_par

    t_wall = time.perf_counter()
    par0 = dict(rehearse_par.STATS)
    spec = rehearse_par.Speculation.start(meas_or_scene, item, start_joints, n, kw)  # None: one try after another
    try:
        for k in range(n):
            last = k == n - 1
            if spec is not None:
                out = spec.run(k, avoid)
            else:
                out = rehearse(meas_or_scene, item, start_joints, avoid=avoid, stop_early=not last, **kw)
            if isinstance(out.get("timing"), dict):
                times.append(out["timing"])
            grip = ((out.get("pick") or {}).get("data") or {}).get("grip")
            tried.append({"grip": grip, "ok": bool(out.get("ok")), "why": out.get("why")})
            if log is not None:
                log(f"[rehearse] try {k + 1}: {'PASS' if out.get('ok') else 'FAIL'} grip {grip}"
                    + ("" if out.get("ok") else f" ({str(out.get('why'))[:160]})"))
            if not out.get("ok") and grip and _low_drop_failed(out) and kw.get("bin_low", True):
                # the gate stopped the drop low in the bin (the hand or the held item too near its walls down there):
                # the same grip once more, let go at the opening as before 12-12 (the drop's own fallback to the
                # opening only sees the planner's checks, not the gate's)
                again = rehearse(meas_or_scene, item, start_joints, avoid=avoid, stop_early=not last,
                                 **{**kw, "bin_low": False})
                g2 = ((again.get("pick") or {}).get("data") or {}).get("grip")
                tried.append({"grip": g2, "ok": bool(again.get("ok")), "why": again.get("why"), "bin_low": False})
                if log is not None:
                    log(f"[rehearse] try {k + 1} at the bin's opening: {'PASS' if again.get('ok') else 'FAIL'} grip {g2}"
                        + ("" if again.get("ok") else f" ({str(again.get('why'))[:160]})"))
                if again.get("ok") or g2 == grip:
                    out = again
            if out.get("ok") or not grip or grip_key(grip) in avoid:
                break  # passed; or no grip was even planned (another grip won't help the plan) or it repeats
            avoid.append(grip_key(grip))
    finally:
        if spec is not None:
            spec.close()
    slipped = [t for t in tried if not t["ok"] and t.get("grip") and _is_slip(t.get("why"))]
    if not out.get("ok") and slipped and not slip_veto_on():
        firm = _slip_risk_rehearsal(meas_or_scene, item, start_joints, slipped[0], avoid, kw, log)
        if firm is not None:
            out = firm
            if isinstance(out.get("timing"), dict):
                times.append(out["timing"])
            tried.append({"grip": ((out.get("pick") or {}).get("data") or {}).get("grip"), "ok": bool(out.get("ok")),
                          "why": out.get("why") if not out.get("ok") else "held firm in the twin: the path is checked, "
                                 "the grip may slip for real (slip risk)"})
    out["tries"] = tried
    if times:  # every try's wall time added up (what the person waited), the last try's alone in `last`
        out["timing"] = {k: round(sum(float(t.get(k) or 0.0) for t in times), 3)
                         for k in ("wall_s", "plan_s", "rehearse_s")}
        out["timing"].update(plan_n=sum(int(t.get("plan_n") or 0) for t in times), tries=len(times), last=times[-1])
        if spec is not None:  # the tries overlapped: what the person waited is the wall time, not their sum
            out["timing"]["tries_wall_s"] = out["timing"]["wall_s"]
            out["timing"]["wall_s"] = round(time.perf_counter() - t_wall, 3)
            out["timing"]["par"] = spec.report()
        if rehearse_par.STATS != par0:  # (what the workers did: forked, used, run here, dropped, lost)
            out["timing"]["workers"] = {k: v - par0.get(k, 0) for k, v in rehearse_par.STATS.items()}
    return out


# A twin slip is not a veto (12-10 safety review D2, user: "we shouldn't care if real life fails"): the grip that
# slipped at the best-guess physics is rehearsed again in a world where the item can't slip -- the arm's whole path
# (reach, lift, carry, drop, home) is still checked against everything, only whether the fingers hold is left to the
# real try -- and the result carries `slip_risk`. A real slip is logged per grip and kind (roplay.motion.grip_log)
# and feeds the grip choice. $ROPLAY_SLIP_VETO=1: the twin's slip vetoes the pick again (before 12-10).
SLIP_WHY = re.compile(r"slipped out|rose -?\d+ mm of the hand", re.I)
HOLD_FRICTION = 1.5  # the "held firm" world: the item's friction (table and grip; the pads' too: held_firm_grip) ...
HOLD_MASS_X = 0.5  # ... and its mass x this, so it stays in the fingers whatever the guess was


def _low_drop_failed(out: Dict) -> bool:
    """A rehearsal that planned a drop inside the bin ("...:low<i>", "...:mid<i>") and failed in the drop's lower / release / rise
    (the gate: the hand or the held item too near the bin's walls down there)."""
    spot = str(out.get("drop_spot") or "")
    why = str(out.get("why") or "")
    return (":low" in spot or ":mid" in spot) and any(f"discard:{st}" in why for st in ("lower", "release", "rise", "retreat"))


def slip_veto_on() -> bool:
    return os.environ.get("ROPLAY_SLIP_VETO", "0").strip().lower() in ("1", "on", "true", "yes")


def _is_slip(why) -> bool:
    return bool(why) and bool(SLIP_WHY.search(str(why)))


def held_firm(meas, item: str):
    """`meas` with `item` grippy and light enough that it can't slip in the twin (the path check of a slip-risk
    grip). Only a TabletopMeas can be changed; anything else: None."""
    from roplay.sim.tabletop import TabletopMeas

    if not isinstance(meas, TabletopMeas):
        return None
    out = meas.model_copy(deep=True)
    for it in out.items:
        if it.name == item:
            it.friction = max(float(it.friction), HOLD_FRICTION)
            it.mass = float(it.mass) * HOLD_MASS_X
            it.mass_std = it.friction_std = None
            return out
    return None


def held_firm_grip():
    """The gripper contact of the "held firm" world: the pads' friction raised to HOLD_FRICTION too. The grip's
    friction is min(pad mu, item mu) (g2_model.grip_mu: the pads are the rubber's ceiling), so the item's 1.5 alone
    never reached the fingers -- held firm gripped at the pads' 0.425, the best guess (twin 12-11,
    docs/research/can_slip_1211.md)."""
    from dataclasses import replace

    from roplay.sim.g2_model import current_grip

    gc = current_grip()
    return replace(gc, pad_mu=max(float(gc.pad_mu), HOLD_FRICTION))


def _slip_risk_rehearsal(meas, item, start_joints, slip: Dict, avoid: Sequence[str], kw: Dict, log) -> Optional[Dict]:
    """The grip that slipped (`slip`: its try), rehearsed again with the item held firm: the path checked, the
    hold left to the real try. Returns that rehearsal with `slip_risk` (passed or not), or None (can't be built)."""
    from roplay.motion.grip_log import grip_key

    firm_meas = held_firm(meas, item)
    if firm_meas is None:
        return None
    from roplay.sim.g2_model import use_grip_contact

    key = grip_key(slip["grip"])
    with use_grip_contact(held_firm_grip()):
        out = rehearse(firm_meas, item, start_joints, avoid=[a for a in avoid if a != key], **kw)
    grip = ((out.get("pick") or {}).get("data") or {}).get("grip")
    out["slip_risk"] = {"grip": slip["grip"], "best_guess": str(slip.get("why"))[:300], "firm_grip": grip,
                        "note": "slipped in the twin at the best-guess physics; " + (
                            "the path passed with the item held firm" if out.get("ok") else
                            "held firm it failed too: not the physics (the grip or the path)")}
    if log is not None:
        log(f"[rehearse] slip risk: {slip['grip']} slipped in the twin; held firm: "
            f"{'PASS' if out.get('ok') else 'FAIL'} grip {grip}" + ("" if out.get("ok") else f" ({str(out.get('why'))[:160]})"))
    return out


def _last_run(names: Sequence[str], prefix: str) -> Optional[int]:
    """Where the last run of stages starting with `prefix` begins (an index into `names`), or None."""
    i = None
    for k, n in enumerate(names):
        if n.startswith(prefix) and (k == 0 or not names[k - 1].startswith(prefix)):
            i = k
    return i


REST_STEP = 2e-5  # rad per tick: a commanded step this small (or a pause between ticks) = the arm at rest there
# a pause: two ticks further apart than this many of the recording's own median tick period (SIM-43: was a fixed
# 0.015 s, 1.5 x the 100 Hz servo's 10 ms; a 50 Hz stream would have been all pauses and replayed nothing)
REST_GAP_X = 1.5


def rehearsed_segment(traj: Optional[Dict], prefix: str, step_rad: float = 0.01,
                      to_end: bool = False) -> Optional[List[Dict[str, float]]]:
    """What a recorded rehearsal (`record=True`'s traj) commanded in the one continuous motion that
    passes the stage whose name starts with `prefix`: from where that motion started at rest (an
    earlier stage, when the stages were blended into one motion) to where it next comes to rest (`to_end`:
    to the end of the recording, e.g. the retreat and the way home). From the command log (traj["cmd"],
    every servo tick): each sample is the full commanded pose plus its time "_t" (s), and "_stage" (the
    activity) where a stage begins: SimSkills._replay streams them tick for tick, the same path at the
    same timing. An older recording without commands: its measured joints (25 Hz) through that stage
    only, thinned to ~step_rad of the largest joint change (no "_t": replayed along the same waypoints,
    timed again). None if it isn't there.

    A stage the rehearsal ran more than once (the lift probe saw a slip: the item put back, the hand home,
    the pick again with the next grip family) gives its last run, the attempt the rehearsal ended with --
    the grip the real arm is told to use (only_grip). The first run's reach led to the grip that slipped."""
    cmd = (traj or {}).get("cmd")
    if cmd and cmd.get("marks") is not None and (cmd.get("q") or cmd.get("const")):
        marks, T, Qc = cmd["marks"], cmd["t"], cmd["q"]
        i = _last_run([n for _, n in marks], prefix)
        if i is None:
            return None

        dts = [t1 - t0 for t0, t1 in zip(T[:-1], T[1:]) if t1 > t0]
        pause = REST_GAP_X * (sorted(dts)[len(dts) // 2] if dts else 0.010)

        def rest(m: int) -> bool:  # is the arm at rest where command m starts?
            if m <= 0 or m >= len(T):
                return True
            if T[m] - T[m - 1] > pause:
                return True
            return max((abs(a - b) for a, b in zip(Qc[m], Qc[m - 1])), default=0.0) < REST_STEP

        k = i
        while k > 0 and not rest(marks[k][0]):
            k -= 1  # blended into the motion before it: start where that motion started
        a = marks[k][0]
        b = len(T) if to_end else next((m for m, _ in marks[i + 1:] if m > marks[i][0] and rest(m)), len(T))
        if b - a < 2:
            return None
        names, const = list(cmd["names"]), dict(cmd.get("const") or {})
        stage_at = {}
        for m, n in marks[k:]:
            if a <= m < b:
                stage_at[m] = n  # (the last activity set before that tick)
        out = []
        for m in range(a, b):
            w = {**const, **dict(zip(names, Qc[m])), "_t": T[m]}
            if m in stage_at:
                w["_stage"] = stage_at[m]
            out.append(w)
        return out
    if not traj or not traj.get("stages"):
        return None
    st = traj["stages"]
    i = _last_run([n for _, n in st], prefix)
    if i is None:
        return None
    t0 = st[i][0]
    t1 = float("inf") if to_end else next((a for a, _ in st[i + 1:] if a > t0), float("inf"))
    names = list(traj["names"])
    rows = [q for t, q in zip(traj["t"], traj["q"]) if t0 <= t <= t1]
    if len(rows) < 2:
        return None
    keep = [rows[0]]
    for q in rows[1:-1]:
        if max(abs(a - b) for a, b in zip(q, keep[-1])) >= step_rad:
            keep.append(q)
    keep.append(rows[-1])
    return [dict(zip(names, q)) for q in keep]
