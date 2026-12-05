"""A look to the side: the head turns, takes more views, and they join the scene.

    side = look_around(robot, grab=twin_grab)          # head yawed to each of SIDE_YAWS, then back
    sv = [build_scene(f) for f in side]                 # each side look's cloud, in the floor frame
    meas = to_tabletop(ov, side=sv)                     # their obstacles join the scene, `views` grows

Why: the rehearsal keeps out of space the head camera didn't see (sim/keepout.py). One look straight
ahead leaves the space beside the table unseen, and a left-arm reach swings the elbow ~0.39 m left,
15 cm over the table, out of that picture (robot day 12-05: data/robot/a1/cube_left_1305). A view to
the left sees it, so the unseen space shrinks -- and what that view sees becomes seen obstacles. Both
or neither: a view in `views` without its obstacles would declare space free that holds something
(`to_tabletop(side=...)` always adds both).

The items come from the look straight ahead (the object layer runs on it alone); a side look adds
geometry only: obstacles and seen space.

The head joint turned is the profile's head yaw (HEAD_YAW, + = to the robot's left), kept inside the
profile's safe range. On the real robot the head moves with the vendor's head command
(`capture_view.py --sweep`, on the Thor: run by the operator with permission); in the twin with
`SimRobot.move_joints` (look_around below).
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from roplay.perception.eyes.scene import HeadFrames

HEAD_YAW = "idx11_head_joint1"  # + = the head turns to the robot's left
SIDE_YAWS = (0.6, -0.6)  # rad: left, then right. The head camera sees ~92 deg across, so 0.6 rad (34 deg)
#                         still overlaps the look ahead by ~58 deg and reaches ~80 deg to the side
HEAD_VEL = 0.3  # rad/s (character.py's nod speed)
SETTLE_S = 0.3  # s after the head stops before the frame (the twin; the real head: capture_view.py)


def side_joints(joints: Dict[str, float], yaw: float, profile=None) -> Dict[str, float]:
    """`joints` with the head yawed to `yaw`, clamped into the profile's safe range."""
    if profile is None:
        from roplay.perception.eyes.scene import _Robot

        profile = _Robot.get().P
    lo, hi = profile.safe_range(HEAD_YAW)
    return {**joints, HEAD_YAW: float(min(max(yaw, lo), hi))}


def twin_grab(robot, name: str = "side") -> HeadFrames:
    """The twin robot's head colour + depth frame now, with every joint (as `twin.twin_look`)."""
    c, d = robot.camera_frame("head_color"), robot.camera_frame("head_depth")
    names = list(robot.profile.joints)
    return HeadFrames(c.image, [d.image], dict(zip(names, robot.joint_positions(names), strict=True)), name, twin=True)


def look_around(robot, grab: Callable[..., HeadFrames] = twin_grab, yaws: Sequence[float] = SIDE_YAWS,
                vel: float = HEAD_VEL, settle_s: float = SETTLE_S) -> List[HeadFrames]:
    """Turn the head to each yaw, take a frame there, and turn it back to where it was. `robot`: the
    twin (SimRobot: move_joints, wait, joint_positions); `grab(robot, name)` -> HeadFrames. The head
    alone moves. Returns one HeadFrames per yaw, in order."""
    q0 = float(robot.joint_positions([HEAD_YAW])[0])
    out: List[HeadFrames] = []
    try:
        for y in yaws:
            y = side_joints({}, y, robot.profile)[HEAD_YAW]
            robot.move_joints([HEAD_YAW], [y], vel)
            robot.wait(settle_s)
            out.append(grab(robot, f"head_yaw{y:+.2f}"))
    finally:
        robot.move_joints([HEAD_YAW], [q0], vel)
        robot.wait(settle_s)
    return out


def view_source(frames: HeadFrames) -> str:
    """The name a side look's view gets in `TabletopMeas.views` (the look ahead is "head")."""
    return f"head_yaw{float(frames.joints.get(HEAD_YAW, 0.0)):+.2f}"


def view_at(joints: Dict[str, float], source: Optional[str] = None, twin: bool = False):
    """The head colour camera's `ViewMeas` at `joints` by FK alone (no frame): what a side look there would
    see, for planning a sweep and for reports. The robot's head calibration is applied unless `twin`."""
    from roplay.perception.eyes.scene import PROFILE, _Robot
    from roplay.perception.eyes.selfcal import HeadCalib, head_cameras
    from roplay.sim.tabletop import ViewMeas

    R = _Robot.get()
    calib = None if twin else HeadCalib.for_robot(PROFILE)[0]
    _, T_c = head_cameras(R, joints, calib)
    cc = R.P.cameras["head_color"]
    return ViewMeas(T=np.asarray(T_c, float).round(6).tolist(), intrinsics=tuple(float(x) for x in cc.intrinsics),
                    size=tuple(int(x) for x in cc.size), joints={k: round(float(v), 5) for k, v in joints.items()},
                    source=source or f"head_yaw{float(joints.get(HEAD_YAW, 0.0)):+.2f}")


def unseen_report(meas, model=None, side_views: Optional[Sequence] = None) -> Dict:
    """Unseen space (m^3, sim/keepout.py) with the views one by one: [first view, + each next ...]."""
    from roplay.sim.keepout import KeepOut

    if model is None:
        from roplay.perception.eyes.scene import _Robot

        model = _Robot.get().m
    views = list(meas.views) + [v for v in (side_views or [])]
    out = []
    for k in range(1, len(views) + 1):
        ko = KeepOut.from_meas(meas.model_copy(update={"views": views[:k]}), model)
        out.append({"views": [v.source for v in views[:k]], "unseen_m3": ko.note["unseen_m3"],
                    "unseen_cells": int(ko.unseen.sum())})
    return {"steps": out}


__all__ = ["HEAD_YAW", "SIDE_YAWS", "side_joints", "twin_grab", "look_around", "view_source", "view_at",
           "unseen_report"]
