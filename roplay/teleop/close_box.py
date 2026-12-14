"""A scripted operator's HAND for the close_box task: the twin's stand-in for a person holding a controller.

Where `roplay.factory.teleop.twin.push_lid_closed` moves the arm itself (IK + blocking joint moves), this moves a
hand: it yields controller poses, clutch, trigger and episode signals, and the teleop controller turns them into
the arm's motion. It plans the same push (`lid_push`: by reading the box's pose, as a person reads it by eye) and
then behaves as a person does through a slow arm: the hand moves at its own pace toward the next way point, waits
when the gripper has fallen behind, and goes on to the next way point when the gripper has arrived (or will
plainly not get there).

    src = ScriptedSource(close_box_hand(rig, layouts=3, rng=np.random.default_rng(0), facing_rad=0.6))
    TeleopSession(rig, src, out=folder).run(until=lambda s: s.source_done)

`facing_rad`: the script's operator stands turned by this much in the device's frame (its head and every hand
motion are turned with it), so a run only works if the controller's clutch-time calibration does.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from roplay.teleop import pose as P

HAND = "right"
HAND_START = (0.35, -0.20, 1.05)  # where the script's hand is when it first clutches (device frame, m): any place does
HEAD_POS = (0.0, 0.0, 1.60)


@dataclass(frozen=True)
class HandStyle:
    """How the script's operator moves. Stated choices for a careful person, not fitted to one."""

    speed_m_s: float = 0.10  # the hand's pace between way points
    turn_rad_s: float = 0.8  # ... and its turning pace
    wait_lead_m: float = 0.05  # the hand stops while the gripper is further than this behind it
    wait_lead_rad: float = 0.3  # ... or turned this much less than the hand
    stuck_s: float = 1.5  # the gripper has not followed for this long: let go of the clutch and take it again
    stuck_m: float = 0.003  # "not followed": it moved less than this in that time
    max_episode_s: float = 45.0  # a try that takes longer is given up, marked not ok (collection day: 20-45 s a try)
    grip_s: float = 0.6  # the trigger is held this long before the episode starts (the twin's fingers close in ~0.2 s)
    arrive_m: float = 0.012  # the gripper has arrived within this of a way point
    arrive_rad: float = 0.15
    # the hand has been at a way point this long and the gripper is not coming: go on. Under the intake's longest
    # allowed pause (2 s): a person who waits longer loses the episode
    give_up_s: float = 1.0
    lead_in_s: float = 0.5  # still time at both ends of an episode (docs/teleop_collection_day.md)
    release_s: float = 0.1  # the clutch is let go this long between episodes
    # True: the hand turns the gripper to the scripted arm operator's push orientation (fingers straight down, a
    # turn of about 120 deg from the demo crouch). False: the gripper keeps the orientation it starts with and the
    # hand only moves (what a person does first: the wrist's limits make that turn slow to follow)
    turn: bool = False


def close_box_hand(rig, layouts: int = 1, rng: Optional[np.random.Generator] = None, facing_rad: float = 0.0,
                   style: HandStyle = HandStyle(), on_plan: Optional[Callable[[Dict], None]] = None) -> P.Program:
    """The program for ScriptedSource: `layouts` episodes, one per layout from the rig's current one upward.
    The verdict it signals is the task's own check (a person would say ok / not ok by looking)."""
    from roplay.factory.teleop.twin import ARM, lid_push

    rng = rng or np.random.default_rng(0)
    turn = P.quat_yaw(facing_rad)  # robot-frame motion -> the device frame the script's operator stands in
    head = P.Pose.of(HEAD_POS, turn)
    seq = 0

    def sample(now: float, pos, quat, clutch: bool, trigger: float, signals: Tuple[str, ...] = ()) -> P.PoseSample:
        nonlocal seq
        seq += 1
        return P.PoseSample(now, {HAND: P.ControllerState(P.Pose.of(pos, quat), clutch, trigger)}, head, signals, seq)

    now = yield None
    for k in range(layouts):
        robot = rig.robot
        dt = 1.0 / robot.profile.control.joint_servo_rate_hz
        site = robot.d.site(f"{robot.profile.arms[ARM].end_effector}_tcp")
        yaw = robot.base_pose()[2]
        to_base = P.quat_yaw(-yaw)  # world -> the robot's base frame (rotation only: the script works in deltas)

        def tcp() -> Tuple[np.ndarray, np.ndarray]:
            import mujoco

            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, site.xmat)
            return site.xpos.copy(), q

        plan = lid_push(robot, rig.task.item, rng)
        if on_plan is not None:
            on_plan({"layout": rig.layout, "way_points": len(plan.approach) + len(plan.arc) + 1})
        tp0, tq0 = tcp()
        hp = np.array(HAND_START, float)
        hq = np.array(P.IDENTITY)
        hp0, hq0 = hp.copy(), hq.copy()

        want_q = plan.quat if style.turn else tq0  # the gripper's orientation for the push
        ahead = plan.tcp(np.zeros(3))[2]  # the fingertips are this far past the TCP along the gripper's approach axis

        def tcp_for(tip: np.ndarray) -> np.ndarray:
            return np.asarray(tip, float) - ahead * P.quat_rotate(want_q, [0.0, 0.0, 1.0])

        def hand_for(tip: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            """The hand pose that asks for the gripper's fingertips at `tip` in the push orientation."""
            d_pos = P.quat_rotate(to_base, tcp_for(tip) - tp0)
            d_rot = P.quat_mul(P.quat_mul(to_base, P.quat_mul(want_q, P.quat_conj(tq0))), P.quat_conj(to_base))
            return (hp0 + P.quat_rotate(turn, d_pos),
                    P.quat_unit(P.quat_mul(P.quat_mul(P.quat_mul(turn, d_rot), P.quat_conj(turn)), hq0)))

        # the clutch released first (a reset latches the controller until it is); the gripper closed BEFORE the
        # episode starts (fingers that close inside it move the image while no arm joint moves, which the intake's
        # camera check reads as early camera stamps); then start
        t_end = now + style.release_s
        while now < t_end:
            now = yield sample(now, hp, hq, False, 0.0)
        t_end = now + style.grip_s
        while now < t_end:
            now = yield sample(now, hp, hq, False, 1.0)
        now = yield sample(now, hp, hq, False, 1.0, (P.START,))
        t_end = now + style.lead_in_s
        while now < t_end:
            now = yield sample(now, hp, hq, False, 1.0)

        t_start = now

        def behind() -> Tuple[float, float]:
            """How far the gripper is behind what the hand asks for now: (m, rad)."""
            p, q = tcp()
            d_pos = (hp - hp0) - P.quat_rotate(turn, P.quat_rotate(to_base, p - tp0))
            d_dev = P.quat_mul(hq, P.quat_conj(hq0))  # the hand's turn since the clutch, device frame
            d_world = P.quat_mul(P.quat_mul(P.quat_conj(P.quat_mul(turn, to_base)), d_dev), P.quat_mul(turn, to_base))
            return float(np.linalg.norm(d_pos)), P.quat_angle(q, P.quat_mul(d_world, tq0))

        def reach(tip: np.ndarray):
            """Move the hand to the way point at the hand's pace, waiting for the gripper; then wait for it to
            arrive or give up. A gripper that stopped following: release the clutch, take it again."""
            nonlocal hp, hq, hp0, hq0, tp0, tq0, now
            want_p, at_since = tcp_for(tip), None
            goal_p, goal_q = hand_for(tip)
            seen_p, seen_t = tcp()[0], now
            while now - t_start < style.max_episode_s:
                p, q = tcp()
                if float(np.linalg.norm(p - seen_p)) > style.stuck_m:
                    seen_p, seen_t = p, now
                lead_m, lead_rad = behind()
                waiting = lead_m > style.wait_lead_m or lead_rad > style.wait_lead_rad
                if waiting and now - seen_t >= style.stuck_s:
                    t_end = now + style.release_s
                    while now < t_end:
                        now = yield sample(now, hp, hq, False, 1.0)
                    (tp0, tq0), hp0, hq0 = tcp(), hp.copy(), hq.copy()  # the new clutch's anchors
                    goal_p, goal_q = hand_for(tip)
                    seen_p, seen_t = tp0, now
                    continue
                if not waiting:
                    d = goal_p - hp
                    dist = float(np.linalg.norm(d))
                    hp = goal_p.copy() if dist <= style.speed_m_s * dt else hp + d * (style.speed_m_s * dt / dist)
                    ang = P.quat_angle(hq, goal_q)
                    hq = goal_q.copy() if ang <= style.turn_rad_s * dt else P.quat_slerp(hq, goal_q, style.turn_rad_s * dt / ang)
                if np.allclose(hp, goal_p) and P.quat_angle(hq, goal_q) < 1e-6:
                    at_since = now if at_since is None else at_since
                    there = (float(np.linalg.norm(p - want_p)) <= style.arrive_m
                             and P.quat_angle(q, want_q) <= style.arrive_rad)
                    if there or now - at_since >= style.give_up_s:
                        return
                now = yield sample(now, hp, hq, True, 1.0)

        for tip in plan.approach:
            yield from reach(tip)
        t_end = now + plan.dwell[0]
        while now < t_end:
            now = yield sample(now, hp, hq, True, 1.0)
        for tip in plan.arc:
            yield from reach(tip)
            if rig.verdict()["closed"]:  # (a person stops pushing when the lid is seen to be shut)
                break
        t_end = now + plan.dwell[1]
        while now < t_end:
            now = yield sample(now, hp, hq, True, 1.0)
        yield from reach(plan.retreat)
        t_end = now + style.lead_in_s
        while now < t_end:
            now = yield sample(now, hp, hq, False, 1.0)
        now = yield sample(now, hp, hq, False, 1.0, (P.STOP,))
        verdict = rig.verdict()
        now = yield sample(now, hp, hq, False, 0.0, (P.OK if verdict["ok"] else P.NOT_OK,))
        if k + 1 < layouts:
            now = yield sample(now, hp, hq, False, 0.0, (P.NEXT_LAYOUT,))
