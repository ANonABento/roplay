"""The grab's straight lines by the hand: the approach to the pre-grasp and the grasp point, a rehearsed reach
replayed, and the rehearsed line run backwards for the back-off (moved from roplay/motion/grab.py, which still
offers every name).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from roplay.motion.grab_common import RETRY_GRASP_ERR
from roplay.motion.grab_reach import blend_corners, corners_of
from roplay.motion.ik import ArmIK
from roplay.robot.interface import Robot


def _approach(robot: Robot, ik: ArmIK, reach, wps, quat, item: Tuple[str, ...], sync, speed: float, stage,
              errs: Dict[str, float], blend=None):
    """Stream the reach (`reach`: (how, arm waypoints ending on the plan's pre-grasp joints, index where a
    hand line ends)) and, when they can be rehearsed from its end, the straight lines to the pre-grasp and
    into the grasp, as ONE motion: no stop until the hand is at the grasp point. The hand keeps its line
    speeds (reach line 1.5x `speed`, the lines near the item `speed`; peaks x PEAK as before) and slows
    into the grasp; the stage names change as it passes each start ("pre", "grasp"). Lines that can't be
    rehearsed (or a grasp line that ends further than RETRY_GRASP_ERR off) stay separate moves after it,
    as before. `blend`: (iks, qpos, (arm, open width), profile) -> the corner where the reach meets the
    lines is rounded where that keeps the arm as clear (blend_corners). Returns (last commanded arm
    joints, the stages it covered)."""
    from roplay.motion import timing
    from roplay.motion.cartesian import PEAK, TCP_TURN, straight_path
    from roplay.robot import speed_policy

    how, Q, line_end = reach
    covered: set = set()
    parts = [list(Q)]
    labels = {}
    qsync = sync() if sync else None
    if qsync is not None:
        ik.sync(qsync)
    if blend is not None and qsync is not None:
        # the lines in run with the fingers open (all the way by the "pre" mark, before they start), as the planner
        # rehearsed them (GrabPlanner._lines): not as the fingers are now, still opening or shut at rest
        from roplay.motion.stance import set_gripper

        _, _, (g_arm, g_w), g_profile = blend
        q = ik.cfg.q.copy()
        set_gripper(ik.m, q, g_profile, g_profile.arms[g_arm].end_effector, g_w)
        ik.cfg.update(q)
    for label, (p, _) in zip(("pre", "grasp"), wps[:2]):
        ik.set_joints(dict(parts[-1][-1]))
        p0, r0 = ik.fk(frame="world")
        line = straight_path(ik, ik.arm_q(), p0, r0, np.asarray(p, float), np.asarray(quat, float), "world",
                             ignore=item if label == "grasp" else ())
        if line is None:
            break
        ik.set_joints(dict(line[-1]))
        err = float(np.linalg.norm(ik.fk(frame="world")[0] - np.asarray(p, float)))
        if label == "grasp" and err > RETRY_GRASP_ERR:
            break
        labels[sum(len(x) - 1 for x in parts)] = label
        parts.append(line)
        errs[label] = err
        covered.add(label)
    W = [dict(w) for w in parts[0]] + [dict(w) for part in parts[1:] for w in part[1:]]
    k0 = len(parts[0]) - 1  # where the reach ends and the lines in begin
    src = np.arange(len(W), dtype=float)
    rounded = 0
    if blend is not None and len(W) - 1 > k0 and k0 in corners_of(W):
        # the reach flows into the line in (rounded where clear; the line's last 70 % stays straight)
        iks, qpos, grip, profile = blend
        rest = float(sum(max(abs(b[j] - a[j]) for j in ik.joints) for a, b in zip(W[k0:], W[k0 + 1:])))
        W, rounded, src = blend_corners(iks, W, [k0], qpos, grip, profile, after_max={k0: 0.3 * rest})
    A = np.array([[w[j] for j in ik.joints] for w in W], float)
    poses = [ik.fk(w, frame="world") for w in W]
    caps = np.full(len(W) - 1, np.inf)
    for i in range(len(W) - 1):
        if src[i] >= k0:  # the lines near the item (and the rounding into them)
            caps[i] = timing.tcp_caps(poses[i:i + 2], PEAK * speed, PEAK * TCP_TURN, A[i:i + 2])[0]
        elif line_end is not None and src[i + 1] <= line_end:  # the reach's hand line, at its own speed
            caps[i] = timing.tcp_caps(poses[i:i + 2], PEAK * 1.5 * speed, PEAK * TCP_TURN, A[i:i + 2])[0]
    # speed classes: the reach is transit until the hand is within approach_dist_m of where the lines in begin
    # (the pre-grasp's staging point), then approach; the lines in to the pre-grasp and the grasp are approach
    i0 = int(np.argmax(src >= k0)) if np.any(src >= k0) else len(W) - 1
    head = timing.tail_classes(poses[:i0 + 1], speed_policy.approach_dist(robot.profile)) if i0 > 0 else []
    classes = head + ["approach"] * (len(W) - 1 - len(head))
    marks = {int(np.argmax(src >= k)): (lambda lb=lb: stage(lb)) for k, lb in labels.items()}
    timing.stream(robot, ik.joints, A, sd_max=caps, marks=marks, classes=classes)
    last = dict(W[-1])
    ik.set_joints(last)
    if hasattr(robot, "_record"):
        robot._record("approach", how=how, merged=sorted(covered), waypoints=len(W), rounded=rounded)
    return {j: last[j] for j in ik.joints}, covered


def _call_replay(replay_reach, stage):
    """replay_reach(on_stage=stage) when it takes the stage hook (SimSkills' replays: the rehearsal's stage marks
    reach the grab as they pass), else replay_reach()."""
    import inspect

    try:
        takes = "on_stage" in inspect.signature(replay_reach).parameters
    except (TypeError, ValueError):
        takes = False
    return replay_reach(on_stage=stage) if takes else replay_reach()


BACK_LINE_TOL = 0.02  # m: the reversed rehearsed line must pass this close to the pre-grasp point (a blended
# approach cuts the corner there by ~1 cm)
BACK_START_TOL = 0.03  # rad: ... and start at the arm's commanded joints (as SimSkills._replay's REPLAY_START_TOL)


def reversed_line(seg, ik: ArmIK, pos, now: Optional[Dict[str, float]] = None, tol: float = BACK_LINE_TOL):
    """The rehearsed motion the arm came in on (`seg`: rehearse.rehearsed_segment samples), walked backwards from the
    sample the arm is at (`now`, its commanded joints; default the segment's end) to the earlier sample where the
    hand is nearest `pos` (the pre-grasp point): the back-off along the very joints the rehearsal went in on.
    Untimed (no "_t" / "_stage": timed again as a path). None when the arm isn't on the segment or the line never
    comes within `tol` of `pos` (another kind of approach): the caller plans the back-off as before."""
    if not seg or len(seg) < 2 or not all(j in seg[0] for j in ik.joints):
        return None
    Q = np.array([[w[j] for j in ik.joints] for w in seg], float)
    k1 = len(seg) - 1
    if now is not None:
        off = np.abs(Q - np.array([now[j] for j in ik.joints], float)).max(axis=1)
        k1 = int(np.argmin(off))
        if off[k1] > BACK_START_TOL:
            return None
    saved = ik.arm_q()
    try:
        d = [float(np.linalg.norm(ik.fk({j: w[j] for j in ik.joints}, frame="world")[0] - np.asarray(pos, float)))
             for w in seg[:k1 + 1]]
    finally:
        ik.set_joints(saved)
    k0 = int(np.argmin(d))
    if d[k0] > tol or k0 >= k1:
        return None
    return [{j: v for j, v in w.items() if not j.startswith("_")} for w in reversed(seg[k0:k1 + 1])]
