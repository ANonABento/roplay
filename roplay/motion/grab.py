"""Doing a grab at a chosen stance, on any Robot backend (the twin today, the G2 later):

1. base shift (if the stance has one; a short re-dock, when the backend can do it),
2. lean the torso while both hands stay where they are in the room (the arm IK follows the torso
   every tick, so nothing in front of the hands gets swept),
3. straight-line gripper moves: pre-grasp -> grasp (may touch the item) -> close -> lift.

Every tick goes through robot.servo, so the usual safety checks (limits, speed, watchdog) apply.

The file was split on 12-22 (no behaviour change). `grab`, the stall rules, `line_reach` and `bring_in` are here; the
rest is in sibling modules, and every name this module had is still importable from it:
  grab_common    the grab's numbers, the env switches, _in_range
  grab_lean      the torso lean with the hands held / one hand reaching
  grab_reach     joint-space reach: glide, clearance along a move, rounded corners, the turn on the way, planned path
  grab_approach  the hand's straight lines in, a rehearsed reach replayed, the rehearsed line backwards
  grab_measure   the measured hand pose, the settle allowance, effort, weighing
  grab_probe     the lift probe
  grab_open      how far the fingers can open where the hand is
  grab_base      where the base really ended after its move
New code goes in the part it belongs to (or a new one), not here. Tests and scripts set `grab.measured_tcp`,
`grab.lift_probe`, `grab.joint_reach_clear`, `grab._line_reach`, `grab.weigh_at_rest`, `grab.STALL_MISS_TOL_M` and
`grab.grab` itself: whatever reads one of those must read it in this module (so its readers stayed here).
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Sequence

import numpy as np

from roplay.motion.cartesian import move_tcp
from roplay.motion.ik import ArmIK
from roplay.motion.shared import GRAB_SPEED_M_S, GRASP_TOL_M, REACH_SPEED_X, max_opening
from roplay.motion.stance import Check, GripOption, Stance, world_waypoints
from roplay.robot.interface import Robot
from roplay.motion.grab_approach import BACK_LINE_TOL, BACK_START_TOL, _approach, _call_replay, reversed_line
from roplay.motion.grab_base import after_base_move, base_moved, base_off
from roplay.motion.grab_common import (
    BASE_OFF_TOL, HOLD_AFTER_CLOSE_S, LAND_RETRIES, LAND_SHORT_M, LEAN_VEL, LIFT_PROBE_AT_CMD_M, LIFT_PROBE_FALL_M,
    LIFT_PROBE_HOLD_S, LIFT_PROBE_SAMPLE_S, LIFT_PROBE_SPEED, LIFT_PROBE_UP_M, MEAS_GRASP_TOL, REACH_TOL,
    REAL_MISS_SQUASH_M, RETRY_GRASP_ERR, SETTLE_ALLOW_MAX_M, SETTLE_BEFORE_CLOSE_S, SHIFT_MIN, STAGING_BACK,
    STALL_DRIFT_MIN_N, STALL_DRIFT_WARN_M, STALL_K, STALL_MISS_K, STALL_MISS_TOL_M, _in_range, hold_check_log_only,
    stall_miss_log_only,
)
from roplay.motion.grab_lean import (
    ARM_FRAC_VMAX, TORSO_HOLD, _stream_rows, lean_holding_hands, reach_while_leaning, torso_targets,
)
from roplay.motion.grab_measure import (
    _effort_now, _free_air_err, _weigh_out, measured_tcp, settle_allowance, static_sag, weigh_at_rest,
)
from roplay.motion.grab_open import OPEN_STEP, finger_geoms, open_here
from roplay.motion.grab_probe import _peak_accel, _timed_line, lift_probe, lift_probe_on
from roplay.motion.grab_reach import (
    BODY_GAP, CORNER_DU, CORNER_N, CORNER_RHO, LINE_MEMO, LINE_REUSE_TOL, REACH_GAP, REACH_PLAN_ITERS, REACH_SAMPLES,
    REACH_STEP, REHEARSED_MAX, _line_key, _line_reach, blend_corners, body_gap, corners_of, joint_glide, joint_move,
    joint_reach, joint_reach_clear, reach_path, turn_on_the_way,
)

__all__ = [
    "line_reach", "bring_in", "grab", "stall_gate_sigma", "miss_allowance", "stall_expected", "_stall_drift",
    "move_tcp", "ArmIK", "GRAB_SPEED_M_S", "GRASP_TOL_M", "REACH_SPEED_X", "max_opening", "Check", "GripOption",
    "Stance", "world_waypoints", "Robot", "ARM_FRAC_VMAX", "BACK_LINE_TOL", "BACK_START_TOL", "BASE_OFF_TOL",
    "BODY_GAP", "CORNER_DU", "CORNER_N", "CORNER_RHO", "HOLD_AFTER_CLOSE_S", "LAND_RETRIES", "LAND_SHORT_M",
    "LEAN_VEL", "LIFT_PROBE_AT_CMD_M", "LIFT_PROBE_FALL_M", "LIFT_PROBE_HOLD_S", "LIFT_PROBE_SAMPLE_S",
    "LIFT_PROBE_SPEED", "LIFT_PROBE_UP_M", "LINE_MEMO", "LINE_REUSE_TOL", "MEAS_GRASP_TOL", "OPEN_STEP", "REACH_GAP",
    "REACH_PLAN_ITERS", "REACH_SAMPLES", "REACH_STEP", "REACH_TOL", "REAL_MISS_SQUASH_M", "REHEARSED_MAX",
    "RETRY_GRASP_ERR", "SETTLE_ALLOW_MAX_M", "SETTLE_BEFORE_CLOSE_S", "SHIFT_MIN", "STAGING_BACK",
    "STALL_DRIFT_MIN_N", "STALL_DRIFT_WARN_M", "STALL_K", "STALL_MISS_K", "STALL_MISS_TOL_M", "TORSO_HOLD",
    "_approach", "_call_replay", "_effort_now", "_free_air_err", "_in_range", "_line_key", "_line_reach",
    "_peak_accel", "_stream_rows", "_timed_line", "_weigh_out", "after_base_move", "base_moved", "base_off",
    "blend_corners", "body_gap", "corners_of", "finger_geoms", "hold_check_log_only", "joint_glide", "joint_move",
    "joint_reach", "joint_reach_clear", "lean_holding_hands", "lift_probe", "lift_probe_on", "measured_tcp",
    "open_here", "reach_path", "reach_while_leaning", "reversed_line", "settle_allowance", "stall_miss_log_only",
    "static_sag", "torso_targets", "turn_on_the_way", "weigh_at_rest",
]


def line_reach(ik: ArmIK, q_from: Mapping[str, float], staging, quat_wxyz, q_pre: Mapping[str, float],
               sync_qpos=None) -> Optional[list]:
    """The hand in a (rehearsed) straight line from where it is to the staging point, turning to the
    grasp's rotation on the way, the IK keeping the elbow low -- the way a person reaches -- ending
    close enough in joints to glide onto the planned pre-grasp shape. The joint path (or None).
    Only for a reach without a lean (the line is solved with the torso as it is).

    The hand's rotation along the line: first as a joint-space blend from here to the planned
    pre-grasp would turn it (FK of the blend: the wrist unwinds the way the plan's arm shape has it,
    never past a limit), then the shortest rotation (from the hanging rest that one wound joint 7
    to its -1.50 limit and the line failed, so the reach fell back to an RRT with the elbow high)."""
    import mink

    from roplay.motion.cartesian import PATH_TOL, rehearse_poses

    # the planner's dry run of this reach (stance._reach_miss) solved this very line a moment ago: the grab takes
    # its answer (a reach its planner rehearsed from where the arm reads; the grab starts from where it was
    # commanded, LINE_REUSE_TOL away at most), not a second solve of the same ~50 IK points
    memo = ik.__dict__.setdefault("_line_memo", {})
    key = _line_key(ik, q_from, staging, quat_wxyz, q_pre, sync_qpos)
    got = memo.get(key[0])
    if got is not None and all(abs(float(q_from[j]) - got[0][j]) <= LINE_REUSE_TOL for j in got[0]):
        return None if got[1] is None else [dict(w) for w in got[1]]
    saved = ik.cfg.q.copy()
    try:
        path = _line_reach(ik, q_from, staging, quat_wxyz, q_pre, sync_qpos, mink, PATH_TOL, rehearse_poses)
    finally:
        ik.cfg.update(saved)
    if len(memo) >= LINE_MEMO:
        memo.clear()
    memo[key[0]] = (key[1], None if path is None else [dict(w) for w in path])
    return path


def bring_in(robot: Robot, iks: Mapping[str, ArmIK], tuck: Mapping[str, Mapping[str, float]],
             sync_qpos: Optional[np.ndarray] = None) -> bool:
    """Bring the free arms the plan marked (`Check.tuck`: arm -> joints) in before the base shifts or
    the torso leans under them: straight in joint space, or around what's in the way. False if one
    has no clear way (nothing else moved)."""
    from roplay.motion.jointplan import plan_joint_path, stream_joint_path

    for other, q_in in tuck.items():
        oik = iks[other]
        now = dict(zip(oik.joints, robot.commanded_positions(oik.joints), strict=True))
        path = [now, dict(q_in)] if joint_reach_clear(iks, now, q_in, sync_qpos) else \
            plan_joint_path(iks, now, q_in, sync_qpos=sync_qpos, profile=robot.profile)
        if path is None:
            return False
        stream_joint_path(robot, path, classes="transit")  # (the free arm out of the way: free space)
    return True


def grab(robot: Robot, iks: Mapping[str, ArmIK], stance: Stance, option: GripOption, check: Check,
         base_pose_then, base_z: float, object_width_m: float, item: Sequence[str] = (),
         gripper_open_m: Optional[float] = None,
         sync=None, speed: float = GRAB_SPEED_M_S, on_stage=None, max_grasp_err: Optional[float] = None,
         stall_m: Optional[float] = None, stall_sigma_m: Optional[float] = None,
         replay_reach=None, lift: bool = True, replay_line=None, replay_back=None,
         squeeze_m: Optional[float] = None, squeeze_effort: Optional[float] = None,
         recheck=None) -> Dict[str, float]:
    """Run the grab. `base_pose_then` / `base_z`: where the base was when the waypoints were
    written (they're turned into fixed room positions, so docking error after the shift doesn't
    matter). `sync()`: returns the full model state for the IK (the twin's d.qpos), or None.
    `on_stage(name)`: told as each stage starts (reach, pre, grasp, close, lift) -- for receipts
    and for anything that reacts to what the robot is doing (an interruption mid-lift).
    `max_grasp_err`: if the commanded hand ends further than this from the grasp point (the line in
    couldn't be rehearsed), don't close -- back off to the pre-grasp and return with
    errs["aborted"] = 1 (a staged check: closing off-centre is how a cup gets knocked or slips).
    Then, after SETTLE_BEFORE_CLOSE_S, the *measured* hand: stopped more than LAND_SHORT_M short
    along the approach (a finger on the item or a neighbour) or more than MEAS_GRASP_TOL off ->
    back off and come in again (LAND_RETRIES), then abort (errs["landed_short"] / ["grasp_meas"]).
    `gripper_open_m`: the opening the plan verified (the finger fit's); the fingers stay at it until
    they close (no narrower pre-shape than what was checked).
    `stall_m` / `stall_sigma_m`: the reading the fingers should stall at with the pads on the item
    (the finger fit's) and its spread: a stall wider than stall_m + STALL_K sigma is an edge or the
    finger roots, not the pads -> open, back off, abort (errs["off_pads"]); narrower than stall_m - (STALL_MISS_K
    sigma + STALL_MISS_TOL_M): the pads aren't on it where the plan put them -> open, back off, abort
    (errs["stall_miss"]). `squeeze_m`: how far past the stall the fingers keep closing (roplay.motion.squeeze, from
    the item's weight and rigidity; ParallelGripper.grasp); None: stop at the stall. `squeeze_effort`: instead, close
    on past the stall until the gripper's settled effort reads this (squeeze effort mode, roplay.motion.squeeze).
    `replay_reach()`: the real run's reach -- streams the rehearsal's own reach and returns its last
    joints, or None (nothing moved: then the reach is planned here as usual). `replay_line(label)`: the same for
    the rehearsal's own line to the pre-grasp / into the grasp ("pre" / "grasp") when it was a move of its own (a
    reach streamed alone while the fingers opened on the way), else None. `replay_back(samples)`: the real run's
    back-off -- streams the given rehearsed samples (the rehearsed motion that ended at the grasp, `replay_back.seg`,
    reversed back to its pre-grasp: `reversed_line`) and returns the last joints, or None (nothing moved: the back-off
    is planned as before). `lift` False: stop after
    the close (the fingers on it, checked), the lift left to the caller. `recheck(moved)`: after a base move that ended
    off the plan (after_base_move), the plan's checks again from where the base is (GrabPlanner.recheck): the new
    Check or None; None given: such a grab stops there (errs["base_off"]).
    Returns the TCP error (m) at each step and whether the gripper ends up holding something."""
    from roplay.embodiment import make_end_effector

    ik = iks[stance.arm]
    if gripper_open_m is None:  # (callers pass the plan's verified opening; else the widest it can really open)
        gripper_open_m = max_opening(robot.profile, robot.profile.arms[stance.arm].end_effector)
    if not bring_in(robot, iks, check.tuck, sync() if sync else None):
        return {"reach": 1.0, "aborted": 1.0, "holding": 0.0, "grasp": 1.0, "tuck_blocked": 1.0}
    dx, dy, dyaw = stance.shift
    if (math.hypot(dx, dy) > SHIFT_MIN or abs(dyaw) > SHIFT_MIN) and hasattr(robot, "shift_base"):
        robot.shift_base(dx, dy, dyaw)
        stance, check, off = after_base_move(robot, stance, option, check, base_pose_then, recheck,
                                             replaying=replay_reach is not None)
        if check is None:  # the base ended elsewhere and the plan doesn't hold from there: nothing else moved
            return {"base_off": off, "aborted": 1.0, "holding": 0.0}
    tool = make_end_effector(robot, robot.profile.arms[stance.arm].end_effector)
    from roplay.motion import payload

    # weighing what it lifts (read-only: the joints' efforts in the holds below; roplay.motion.payload)
    weigher = payload.Weigher(robot, ik.joints, ik.site, item=item[0] if item else None) \
        if payload.weigh_on(robot) and payload.Weigher.able(robot) and hasattr(robot, "advance") else None
    if getattr(robot, "_weigh_pending", None) is not None:
        robot._weigh_pending = None  # (an earlier pick's: never weighed now)
    s = sync() if sync else None
    # opens while the arm moves: all the way, unless that would put the fingers by something where the hand rests
    # (open_here); then the rest of the way as the hand gets to the pre-grasp (the "pre" mark: a gripper command
    # between two servo ticks of the reach's stream, as the stage marks are)
    w_first = open_here(iks, stance.arm, s, robot.profile, gripper_open_m, tool.width()) if s is not None else None
    tool.open_to(gripper_open_m if w_first is None else w_first)
    opened = {"full": w_first is None}

    def open_full() -> None:
        if not opened["full"]:
            opened["full"] = True
            tool.open_to(gripper_open_m)
            if hasattr(robot, "_record"):
                robot._record("open_on_the_way", first_m=round(float(w_first), 4), full_m=round(gripper_open_m, 4))

    wps = world_waypoints(option.waypoints, base_pose_then, base_z)
    errs = {}
    # lean + reach in one fast move to a staging point a little behind the pre-grasp (the real arm
    # lags the command by a cm or two while moving fast), then the slow straight move to it
    import mink

    told = on_stage or (lambda name: None)

    def stage(name: str) -> None:
        if name in ("pre", "grasp", "back_off", "close"):
            open_full()  # (the fingers all the way open before anything goes near the item)
        if name == "grasp" and weigher is not None:  # the line into the grasp starts here: which way each joint
            weigher.mark("ref")  # comes to rest at the grasp (its friction's side, for the weighing)
        told(name)

    approach = mink.SO3(np.asarray(check.quat, float)).as_matrix()[:, 2]
    staging = wps[0][0] - STAGING_BACK * approach
    stage("reach")
    q_from, q_to = joint_reach(robot, ik, stance, check)
    how = None
    done_moves: set = set()  # the stages the approach already did, in one motion with the reach
    if replay_reach is not None and (done := _call_replay(replay_reach, stage)) is not None:
        last = {j: done[j] for j in ik.joints}
        ik.set_joints(last)
        at = float(np.linalg.norm(ik.fk(frame="world")[0] - np.asarray(wps[1][0], float)))
        if at <= RETRY_GRASP_ERR:  # the rehearsal's approach ran on into the grasp in one motion: so did this
            errs.update(pre=0.0, grasp=at)
            done_moves = {"pre", "grasp"}
        # else onto the plan's exact pre-grasp, as the rehearsal's reach ended: the recording is sampled (25 Hz)
        # and its last sample can be the arm still gliding in -- robot day 12-05 the next move started
        # 17 mrad away in one tick and the 0.3 rad/s rule stopped the arm
        elif check.q and replay_line is None:
            last = joint_glide(robot, ik.joints, last, check.q[0]) or last
        # (with the rehearsal's own lines in to replay, no glide onto the real plan's pre-grasp shape: planned again
        # from the real arm it can be another wrist roll -- twin 12-07, the left arm 100 mrad out of the tube on j7)
        how = "replay"
    # first choice when the torso stays: the hand along a straight line to the staging point, onto the
    # planned shape (as a person reaches: from a tucked arm, a joint-space move arcs the hand up over a
    # shelf's deck), else straight to the planned pre-grasp in joint space, or around whatever that would
    # sweep by a planned joint path -- and, when the lines in can be rehearsed from there, on to the
    # pre-grasp and into the grasp in the same motion (no stop until the hand is at the grasp point)
    if how is None and q_to is not None and all(abs(q_to[j] - q_from[j]) < 1e-9 for j in stance.torso):
        pre_q = {j: check.q[0][j] for j in ik.joints}
        reach = None  # (how, arm waypoints ending on pre_q, index where the line ends / the glide begins)
        lp = getattr(robot, "leg_planner", None)  # (a split rehearsal's cuRobo service, step 4; else None: today's)
        if lp is not None:
            cur = lp.reach(iks, stance.arm, q_from, q_to, s, gripper_open_m, "grab")
            why = lp.trial(cur) if cur is not None else None
            if cur is not None and why is None:
                reach = ("curobo", cur, None)
                lp.used("grab", "curobo")
            elif cur is not None and lp.asks:
                lp.asks[-1]["gate"] = why
        if reach is None:  # today's reach
            line = line_reach(ik, q_from, staging, check.quat, check.q[0], s)
            glide_ok = line is not None and joint_reach_clear(iks, line[-1], pre_q, s, (stance.arm, gripper_open_m),
                                                              robot.profile)
            if glide_ok and getattr(ik, "reach_unseen", None) is not None and \
                    ik.reach_unseen(list(line) + [pre_q], s, q_from) is not None:
                glide_ok = False  # (hook, grasp_search) the line passes through space the eyes didn't see: the joint move
            if hasattr(robot, "_record"):
                robot._record("line_reach", solved=line is not None, glide_clear=bool(glide_ok))
            if glide_ok:
                turned = turn_on_the_way(iks, line, pre_q, s, (stance.arm, gripper_open_m), robot.profile)
                if hasattr(robot, "_record"):
                    robot._record("reach_turn", on_the_way=turned is not None)
                reach = ("line_turn", turned, len(turned) - 1) if turned is not None else \
                    ("line", [dict(w) for w in line] + [pre_q], len(line) - 1)
            else:
                path = [q_from, q_to] if joint_reach_clear(iks, q_from, q_to, s, (stance.arm, gripper_open_m),
                                                           robot.profile) \
                    else reach_path(iks, q_from, q_to, s, robot.profile, stance.arm, gripper_open_m)
                if path is not None:
                    reach = ("joints", [{j: w[j] for j in ik.joints} for w in path], None)
        if reach is not None:
            how = reach[0]
            if hasattr(tool, "pre_shape"):  # the opening the plan verified, before anything moves (never narrower)
                tool.pre_shape(object_width_m, open_m=gripper_open_m)
            # (fingers still opening on the way: the rest of the opening at the "pre" mark, in the same motion)
            last, done_moves = _approach(robot, ik, reach, wps, check.quat, tuple(item), sync, speed, stage, errs,
                                         blend=(iks, s, (stance.arm, gripper_open_m), robot.profile))
    # a lean: torso and arm straight to the planned pre-grasp in joint space when that's clear all the way,
    # or around whatever it would sweep by a planned joint path -- what the planner's dry run
    # (StanceChooser._reach_miss) accepts a lean stance for. (Motion step 2 had folded this into the
    # torso-stays branch, leaving a lean only the streamed reach below: demo-2 hothead's tray push slid
    # onto another arm shape 114 mm off the rim, a stance the dry run had passed for its joint reach.)
    if how is None and q_to is not None and any(abs(q_to[j] - q_from[j]) >= 1e-9 for j in stance.torso):
        path = [q_from, q_to] if joint_reach_clear(iks, q_from, q_to, s, (stance.arm, gripper_open_m), robot.profile) \
            else reach_path(iks, q_from, q_to, s, robot.profile, stance.arm, gripper_open_m)
        if path is not None:
            from roplay.motion.jointplan import stream_joint_path

            stream_joint_path(robot, path, classes="reach", ik=ik)  # (transit, then approach into the pre-grasp)
            last = dict(check.q[0])
            how = "joints"
    if how is None:
        last = reach_while_leaning(robot, iks, stance.torso, stance.arm, staging, check.quat, speed=speed * REACH_SPEED_X,
                                   sync_qpos=s, grip_width=gripper_open_m)[stance.arm]
        # onto the rehearsed solution: the streamed reach can end on another arm shape (or stuck a few
        # cm short beside the neighbours) where the straight moves that follow can't track; the plan's
        # IK found this pre-grasp joint set at this stance, so go there in joint space (short move)
        if check.q:
            last = joint_glide(robot, ik.joints, last, check.q[0]) or last
    open_full()  # (a reach that didn't pass a "pre" mark: before the lines in)
    if hasattr(robot, "_record"):
        robot._record("reach_how", how=how or "lean")
    # staged check: the hand must be at the staging point before anything goes near the item. A
    # streamed reach can slide onto another arm shape and end far off (behind a table edge, low)
    # (an approach that ran on into the grasp: where its reach part ended, on the plan's pre-grasp joints)
    # (the IK's model of the rest of the robot synced first: a joint-space lean -- "joints" -- moves the torso without
    # it, and the hand read from the torso before the lean: a 0.42 rad lean onto the tray's rim measured 269 mm off a
    # reach that had arrived 41 mm from staging, as planned; demo-2 tray slide from a lean, 12-17)
    if sync is not None:
        ik.sync(sync())
    ik.set_joints(dict(check.q[0]) if done_moves and check.q else last)
    off = float(np.linalg.norm(ik.fk(frame="world")[0] - staging))
    ik.set_joints(last)
    if off > REACH_TOL + STAGING_BACK:
        errs["reach"] = off
        errs["aborted"] = 1.0
        errs["holding"] = 0.0
        errs["grasp"] = off
        return errs
    rec = getattr(robot, "_record", lambda kind, **data: None)

    def back_off() -> None:
        nonlocal last
        stage("back_off")
        # the real run: back out along the rehearsal's own line in, reversed (the same joints, so inside the tube).
        # A line planned again from the grasp can take another arm shape for the same hand line: twin 12-08, forced
        # off-pads back-offs 6-53 mrad off the rehearsed path, every other stage <= 10; the realistic bench's
        # cube_right 6 stop (102 mrad, 12-07) was one
        if replay_back is not None:
            back = reversed_line(getattr(replay_back, "seg", None), ik, wps[0][0],
                                 dict(zip(ik.joints, robot.commanded_positions(ik.joints), strict=True)))
            done = replay_back(back) if back else None
            if done is not None:
                last = {j: done[j] for j in ik.joints}
                ik.set_joints(last)
                return
        move_tcp(robot, ik, wps[0][0], check.quat, frame="world", speed=speed, ignore=tuple(item),
                 sync_qpos=sync() if sync else None, start_q=last)
        last = ik.arm_q()

    for i, ((p, _), label) in enumerate(zip(wps, ("pre", "grasp", "lift"), strict=False)):
        if label in done_moves:
            pass  # moved there already, in the approach's one motion: only its checks below
        elif label == "lift":
            stage("close")
            real = not getattr(robot, "sees_truth", True)
            want = off = None
            if stall_m is not None:
                from roplay.motion.fingers import calib_value

                # the reading the pads on the item should stall at, as THIS backend reads it: the finger model's
                # (twin) reading + the real gripper's reading offset (+4.7 mm, fitted 12-05, applied 12-08: MOT-01).
                # The close's fast phase stops short of the same number
                want = stall_expected(robot.profile, stall_m, real)
                off = want - stall_m
            kw = {"expect_m": want} if want is not None else {}
            if squeeze_m:
                kw["squeeze_m"] = float(squeeze_m)
            if squeeze_effort is not None:
                kw["squeeze_effort"] = float(squeeze_effort)
            tool.grasp(object_width_m, **kw)
            rec("grasp_steps", item_width_m=round(object_width_m, 4), steps=list(getattr(tool, "steps", [])),
                efforts=list(getattr(tool, "efforts", [])), effort_now=_effort_now(tool),
                **({"squeeze_m": round(float(squeeze_m), 4)} if squeeze_m else {}),
                **({"squeeze_effort": round(float(squeeze_effort), 3)} if squeeze_effort is not None else {}))
            if stall_m is not None:
                # the pads on the item stall where the finger model says; much wider = an edge or the
                # finger roots (real 12:59: 92.7 mm on a 75 mm cube), which a lift drops or tips.
                # sigma: the caller's (exactly), else the item's width spread the plan carries (from the eyes:
                # GrabPlanner.fit_fingers) or the calibration's model error, on the real robot with the applied
                # offset's own spread in quadrature (fingers.stall_sigma)
                wstd = getattr(option, "width_std", None)
                sig = stall_gate_sigma(robot.profile, real, wstd, stall_sigma_m)
                got = getattr(tool, "contact_m", None) or tool.width()  # (where it stalled, before any squeeze)
                rec("stall_check", expected_m=round(want, 4), got_m=round(got, 4), sigma_m=round(sig, 4),
                    ok=bool(got <= want + STALL_K * sig), off_m=round(got - want, 4), reading_offset_m=round(off, 4),
                    reading_offset_src=calib_value(robot.profile, "reading_offset_real_m")[1] if real else "twin",
                    width_std_m=None if wstd is None else round(float(wstd), 4))
                errs["stall_off"] = got - want
                _stall_drift(robot, got - want, real, rec)
                miss = miss_allowance(want, object_width_m, sig, real)
                if got < want - miss and stall_miss_log_only():
                    # robot-day probe (ROPLAY_STALL_MISS=log, one run, owner's OK): the can stall model reads ~10 mm
                    # wide on real cans (12-12/12-14: 65.8-66.3 mm got vs ~76 mm wanted at three depths) -- log it
                    # and carry on, so the lift shows whether the grip holds
                    rec("stall_miss_logged", expected_m=round(want, 4), got_m=round(got, 4),
                        narrow_by_m=round(want - got, 4), allowed_m=round(miss, 4),
                        note="ROPLAY_STALL_MISS=log: not letting go")
                elif got < want - miss:  # the pads aren't on it where the plan put them: a miss, not a hold to carry
                    rec("stall_miss", expected_m=round(want, 4), got_m=round(got, 4), narrow_by_m=round(want - got, 4),
                        allowed_m=round(miss, 4), note="fingers stalled much narrower than the pads on the item would")
                    tool.open_to(gripper_open_m)
                    robot.wait(0.4)
                    back_off()
                    errs.update(aborted=1.0, holding=0.0, stall_miss=want - got)
                    return errs
                if got > want + STALL_K * sig:
                    tool.open_to(gripper_open_m)
                    robot.wait(0.4)
                    back_off()
                    errs.update(aborted=1.0, holding=0.0, off_pads=got - want)
                    return errs
            if weigher is not None:  # the same hold, read as it passes: the reference (the table carries the item)
                weigher.note_item()
                weigher.hold("ref", HOLD_AFTER_CLOSE_S)
            else:
                robot.advance(HOLD_AFTER_CLOSE_S) if hasattr(robot, "advance") else None
            if lift_probe_on():  # where the item first leaves the table, in both flows (lift here, or the caller's)
                probe, last = lift_probe(robot, iks, stance.arm, tool, last, check.quat, p, wps[0][0], item,
                                         gripper_open_m, sync=sync, stage=stage, weigher=weigher)
                if "skipped" not in probe:
                    errs["probe_fall"] = probe["fall_m"]  # (the trace: the robot log's "lift_probe")
                if not probe["ok"]:  # put back down, open, backed off to the pre-grasp: a slip, not a hold
                    errs.update(holding=0.0, probe_slip=1.0)
                    return errs
                _weigh_out(robot, weigher)
            if not lift:  # the caller lifts it, in one motion with what it does next (SimSkills._transport)
                stage("lift")
                errs["lift"] = 0.0
                continue
        if label not in done_moves:
            if label == "grasp" and hasattr(tool, "pre_shape"):
                # at the pre-grasp, away from the item: the opening the plan verified, never narrower
                tool.pre_shape(object_width_m, open_m=gripper_open_m)
            s = sync() if sync else None
            stage(label)
            done_line = replay_line(label) if replay_line is not None and label in ("pre", "grasp") else None
            if done_line is not None:  # the real run: the rehearsal's own line, sample for sample
                last = {j: done_line[j] for j in ik.joints}
                ik.set_joints(last)
                errs[label] = float(np.linalg.norm(ik.fk(frame="world")[0] - np.asarray(p, float)))
            else:
                # in to the item only along a rehearsed line (a blind stream can sweep a neighbour over); the
                # few cm from the staging point to the pre-grasp are in the clear
                errs[label] = move_tcp(robot, ik, p, check.quat, frame="world", speed=speed,
                                       ignore=tuple(item) if i else (), sync_qpos=s, start_q=last,
                                       strict=label == "grasp")
                last = ik.arm_q()
        if label == "grasp" and errs[label] > RETRY_GRASP_ERR:  # once more, from where it ended
            errs[label] = move_tcp(robot, ik, p, check.quat, frame="world", speed=speed / 2, ignore=tuple(item),
                                   sync_qpos=sync() if sync else None, start_q=last, strict=True)
            last = ik.arm_q()
        if label == "grasp" and max_grasp_err is not None and errs[label] > max_grasp_err:
            back_off()
            errs["aborted"] = 1.0
            errs["holding"] = 0.0
            return errs
        if label == "grasp":
            # the gate on where the hand really is (measured joints), after a short settle
            approach_v = np.asarray(approach, float)
            allow, allow_src, sag_model = settle_allowance(robot, ik, last)
            for attempt in range(LAND_RETRIES + 1):
                robot.wait(SETTLE_BEFORE_CLOSE_S)
                meas = measured_tcp(robot, ik, last)
                e = meas - np.asarray(p, float)
                short = -float(e @ approach_v)  # > 0: stopped short of the grasp point along the approach
                total = float(np.linalg.norm(e))
                ok = short <= LAND_SHORT_M + allow and total <= MEAS_GRASP_TOL + allow
                rec("grasp_pose", target=[round(float(v), 4) for v in p], measured=[round(float(v), 4) for v in meas],
                    err_m=round(total, 4), short_m=round(short, 4), attempt=attempt, ok=ok,
                    allow_m=round(allow, 4), allow_src=allow_src,
                    sag_model_m=None if sag_model is None else round(sag_model, 4),
                    side_m=None if getattr(option, "side_m", None) is None else round(option.side_m, 4))
                errs["grasp_meas"], errs["landed_short"] = total, short
                if ok:
                    break
                back_off()  # off whatever it landed on, before anything else moves
                if attempt == LAND_RETRIES:
                    errs["aborted"] = 1.0
                    errs["holding"] = 0.0
                    return errs
                # once more along the same rehearsed line, slower (a transient: the arm still
                # settling, a nudged item that has since rocked back); a second landing aborts and
                # the skill looks again before choosing a grip (a fresh look re-centres it)
                stage("grasp")
                errs[label] = move_tcp(robot, ik, p, check.quat, frame="world", speed=speed / 2, ignore=tuple(item),
                                       sync_qpos=sync() if sync else None, start_q=last, strict=True)
                last = ik.arm_q()
                if max_grasp_err is not None and errs[label] > max_grasp_err:
                    back_off()
                    errs["aborted"] = 1.0
                    errs["holding"] = 0.0
                    return errs
    hold_s = payload.weigh_hold_s()  # (0 by default: no hold of its own; the probe's is the loaded window)
    if hold_s > 0 and lift and errs.get("lift") is not None and not lift_probe_on() and hasattr(robot, "advance") \
            and tool.is_holding():  # (the rehearsal holds too: the real run does what was rehearsed)
        if weigher is not None:
            weigher.hold("loaded", hold_s)
            _weigh_out(robot, weigher)
        else:
            robot.advance(hold_s)
    errs["holding"] = float(tool.is_holding())
    try:  # the hold's reading and effort at the top of the lift, every pick (12-14: we'd never logged the effort)
        rec("hold_reading", reading_m=round(float(tool.width()), 4), effort=_effort_now(tool),
            holding=bool(errs["holding"]),
            close_cmd_m=None if getattr(tool, "_grasp_target", None) is None else round(float(tool._grasp_target), 4))
    except Exception:  # noqa: BLE001 -- a receipt
        pass
    if not errs["holding"] and hold_check_log_only() and float(tool.width()) >= 0.005:
        rec("holding_logged", reading_m=round(float(tool.width()), 4),
            close_cmd_m=None if getattr(tool, "_grasp_target", None) is None else round(float(tool._grasp_target), 4),
            note="ROPLAY_HOLD_CHECK=log: the reading is at the close command, not shut: carrying on")
        errs["holding"] = 1.0
        errs["holding_logged"] = 1.0
    if weigher is not None and weigher.samples["ref"] and not weigher.samples["loaded"] and lift and errs["holding"]:
        robot._weigh_pending = weigher  # no loaded window yet: the next still moment with it in the hand (weigh_at_rest)
    return errs


def stall_gate_sigma(profile, real: bool, width_std: Optional[float] = None,
                     override: Optional[float] = None) -> float:
    """The stall gate's sigma: the caller's `override` exactly, else fingers.stall_sigma (the item's width spread
    from the eyes or the calibration's model error, the real robot's reading-offset spread in quadrature)."""
    if override is not None:
        return float(override)
    from roplay.motion.fingers import stall_sigma

    return stall_sigma(profile, width_std, real=real)


def miss_allowance(want_m: float, object_width_m: float, sigma_m: float, real: bool) -> float:
    """How much narrower than `want_m` (the expected stall reading) the fingers may stall before it's a miss. The
    twin: STALL_MISS_K sigma + STALL_MISS_TOL_M. The real robot (12-14 refit): at least down to the item's own width
    less REAL_MISS_SQUASH_M and the same sigma + tol (its stall sits at the item's width, not at the model's)."""
    miss = STALL_MISS_K * sigma_m + STALL_MISS_TOL_M
    if real:
        miss = max(miss, want_m - (object_width_m - REAL_MISS_SQUASH_M - STALL_MISS_K * sigma_m - STALL_MISS_TOL_M))
    return miss


def stall_expected(profile, stall_m: float, real: bool) -> float:
    """The reading the pads on the item should stall at on this backend: the finger model's + the reading offset."""
    from roplay.motion.fingers import reading_offset

    return float(stall_m) + reading_offset(profile, real=real)


def _stall_drift(robot: Robot, off: float, real: bool, rec) -> None:
    """Self-check S6, per pick: keep the session's stall residuals (got - want) on the robot and log their running
    mean (`stall_drift`); past STALL_DRIFT_WARN_M after STALL_DRIFT_MIN_N picks = the applied reading offset or the
    finger model is off (a warning: logged, nothing refused). A later gauge-block test reads the same records."""
    hist = getattr(robot, "_stall_residuals", None)
    if hist is None:
        hist = []
        try:
            robot._stall_residuals = hist
        except AttributeError:
            return
    hist.append(float(off))
    mean = float(np.mean(hist))
    warn = bool(real and len(hist) >= STALL_DRIFT_MIN_N and abs(mean) > STALL_DRIFT_WARN_M)
    rec("stall_drift", n=len(hist), mean_m=round(mean, 4), last_m=round(float(off), 4), real=real, warn=warn)
    if warn:
        import logging

        logging.getLogger(__name__).warning(
            "stall drift: the last %d stalls read %+.1f mm off the finger model + reading offset on average (> %.0f mm):"
            " check the gripper calib reading_offset_real_m (gauge-block test)", len(hist), mean * 1e3,
            STALL_DRIFT_WARN_M * 1e3)
