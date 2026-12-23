"""The lift probe: after the close, lift a little, hold and watch the width reading (moved from
roplay/motion/grab.py, which still offers every name; its numbers are in grab_common).
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from roplay.motion.grab_common import (
    LIFT_PROBE_AT_CMD_M, LIFT_PROBE_FALL_M, LIFT_PROBE_HOLD_S, LIFT_PROBE_SAMPLE_S, LIFT_PROBE_SPEED, LIFT_PROBE_UP_M,
)
from roplay.motion.ik import ArmIK
from roplay.robot.interface import Robot


def lift_probe_on() -> bool:
    """The lift probe's switch: env ROPLAY_LIFT_PROBE (on/off, 1/0, true/false) over
    configs/motion_timing.yaml `lift_probe` (default off until the robot day has checked it)."""
    import os

    v = os.environ.get("ROPLAY_LIFT_PROBE")
    if v is None or not v.strip():
        from roplay.motion import timing

        v = timing._config().get("lift_probe", False)
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("on", "1", "true", "yes")


def _timed_line(robot: Robot, ik: ArmIK, path, speed: float):
    """A rehearsed joint line's waypoints, per-segment caps and the samples the stream will send (one per
    servo tick), as servo_path times it: (Q, caps, samples)."""
    from roplay.motion import timing
    from roplay.motion.cartesian import PEAK, TCP_TURN

    poses = [ik.fk(q, frame="world") for q in path]
    Q = np.array([[q[j] for j in ik.joints] for q in path], float)
    caps = timing.tcp_caps(poses, speed=PEAK * speed, turn=PEAK * TCP_TURN, Q=Q)
    return Q, caps, timing.time_path(Q, timing.limits_for(robot), caps, link=timing.link_for(robot, ik.joints),
                                     classes="contact")  # (the fingers on the item: the lift probe's lines)


def _peak_accel(ik: ArmIK, samples: np.ndarray, q0: np.ndarray, dt: float) -> float:
    """The hand's peak acceleration (m/s^2) over a timed line's commanded samples (from rest, to rest)."""
    if len(samples) < 1:
        return 0.0
    rows = [q0] + list(samples) + [samples[-1], samples[-1]]
    P = np.array([ik.fk(dict(zip(ik.joints, map(float, q))), frame="world")[0] for q in rows], float)
    a = np.diff(P, n=2, axis=0) / (dt * dt)
    return float(np.linalg.norm(a, axis=1).max()) if len(a) else 0.0


def lift_probe(robot: Robot, iks: Mapping[str, ArmIK], arm: str, tool, last: Mapping[str, float], quat, lift_to,
               pre_grasp, item: Sequence[str], gripper_open_m: float, sync=None, stage=None, weigher=None):
    """The lift probe (LIFT_PROBE_*), from the grasp: fingers closed on the item, the arm at `last` (the
    grasp joints, commanded). Plans first, moves nothing unless all of it plans: the probe line (the grasp
    point -> LIFT_PROBE_UP_M toward `lift_to`) and the put-back's way out (the grasp point -> `pre_grasp`,
    the line the hand came in on, the fingers at the opening they came in with, `gripper_open_m`), both
    rehearsed straight lines clear of everything but the item (straight_path's check), and, on a robot
    with a tube (RealG2.set_tube), every pose of both within it. Then: lift, hold, watch the reading.
    A slip: the probe line in reverse (joint for joint: the poses just commanded), open, the way out.
    Returns (info, last commanded arm joints): info["ok"] False = slipped (put back, open, backed off);
    info["skipped"] = why it didn't run (nothing moved). `weigher` (roplay.motion.payload.Weigher): the hold's
    joint efforts are its loaded window (a read in each sample; nothing else changes)."""
    from roplay.motion import timing
    from roplay.motion.cartesian import straight_path

    stage = stage or (lambda name: None)
    rec = getattr(robot, "_record", lambda kind, **data: None)
    ik = iks[arm]
    last = {j: float(last[j]) for j in ik.joints}

    def skip(why: str):
        rec("lift_probe", skipped=why)
        return {"ok": True, "skipped": why}, last

    qpos = sync() if sync else None
    if qpos is not None:
        ik.sync(qpos)
    ik.set_joints(dict(last))
    p0, r0 = ik.fk(frame="world")
    p0 = np.asarray(p0, float)
    d = np.asarray(lift_to, float) - p0
    dist = float(np.linalg.norm(d))
    if dist < 1e-3:
        return skip("no lift to probe")
    top = p0 + d / dist * min(LIFT_PROBE_UP_M, dist)
    up = straight_path(ik, dict(last), p0, r0, top, np.asarray(quat, float), "world", ignore=tuple(item))
    if up is None:
        ik.set_joints(dict(last))
        return skip("the probe line doesn't plan")
    # the way out after a put-back: planned with the fingers open as they came in
    saved = ik.cfg.q.copy()
    try:
        if robot.profile is not None:
            from roplay.motion.stance import set_gripper

            q = ik.cfg.q.copy()
            set_gripper(ik.m, q, robot.profile, robot.profile.arms[arm].end_effector, gripper_open_m)
            ik.cfg.update(q)
        ik.set_joints(dict(last))
        away = straight_path(ik, dict(last), p0, r0, np.asarray(pre_grasp, float), np.asarray(quat, float), "world",
                             ignore=tuple(item))
    finally:
        ik.cfg.update(saved)
        ik.set_joints(dict(last))
    if away is None:
        return skip("the put-back's way out doesn't plan")
    tube_off = getattr(robot, "tube_off", None)
    if callable(tube_off) and getattr(robot, "tube", None) is not None:
        worst = max((tube_off({j: w[j] for j in ik.joints}) or 0.0) for w in list(up) + list(away))
        if worst > robot.tube["rad"]:
            return skip(f"the put-back would leave the rehearsed tube ({worst * 1e3:.0f} mrad)")
    lim = timing.limits_for(robot)
    Q, caps, samples = _timed_line(robot, ik, up, LIFT_PROBE_SPEED)
    accel = _peak_accel(ik, samples, Q[0], lim.dt)
    target = getattr(tool, "_grasp_target", None)
    w0 = float(tool.width())
    t0 = robot.now()
    stage("probe")
    timing.stream(robot, ik.joints, Q, sd_max=caps, classes="contact")
    last = {j: float(up[-1][j]) for j in ik.joints}
    ik.set_joints(dict(last))
    trace = [(0.0, round(w0, 5)), (round(robot.now() - t0, 3), round(float(tool.width()), 5))]
    hold = [trace[-1][1]]
    for _ in range(max(1, int(round(LIFT_PROBE_HOLD_S / LIFT_PROBE_SAMPLE_S)))):
        robot.wait(LIFT_PROBE_SAMPLE_S)
        w = float(tool.width())
        trace.append((round(robot.now() - t0, 3), round(w, 5)))
        hold.append(w)
        if weigher is not None:
            weigher.sample("loaded")
    lo = min(hold)
    fall = w0 - lo
    at_cmd = target is not None and lo <= target + LIFT_PROBE_AT_CMD_M
    slipped = fall > LIFT_PROBE_FALL_M or at_cmd
    info = {"ok": not slipped, "fall_m": round(fall, 5), "width_before_m": round(w0, 5), "width_min_m": round(lo, 5),
            "close_cmd_m": None if target is None else round(float(target), 5), "at_cmd": bool(at_cmd),
            "up_m": round(float(np.linalg.norm(top - p0)), 4), "lift_accel_m_s2": round(accel, 3),
            "lift_s": round(len(samples) * lim.dt, 3), "trace": trace}
    rec("lift_probe", **info)
    if not slipped:
        return info, last
    # slipped: down the same line (the poses just commanded, reversed), open, out the way the hand came in
    stage("put_back")
    timing.stream(robot, ik.joints, Q[::-1], sd_max=caps[::-1], classes="contact")
    last = {j: float(up[0][j]) for j in ik.joints}
    stage("open")  # (down at the grasp point: from here the hand lets go; "put_back" still holds it)
    tool.open_to(gripper_open_m)
    robot.wait(0.4)
    stage("back_off")
    Qa, caps_a, _ = _timed_line(robot, ik, away, LIFT_PROBE_SPEED)
    timing.stream(robot, ik.joints, Qa, sd_max=caps_a, classes="approach")  # (empty-handed, out the way it came in)
    last = {j: float(away[-1][j]) for j in ik.joints}
    ik.set_joints(dict(last))
    info["put_back_s"] = round(robot.now() - t0, 3)
    rec("lift_probe_put_back", out_m=round(float(np.linalg.norm(np.asarray(pre_grasp, float) - p0)), 4),
        took_s=info["put_back_s"])
    return info, last
