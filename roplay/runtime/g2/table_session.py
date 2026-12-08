"""G2 tabletop session composition. The generic session receives ready-to-use backends."""

from __future__ import annotations

import logging

log = logging.getLogger("roplay.voice")


def open_table(session_type, scene_path, persona, decider, *, arm, arms, eyes, real_robot, save_home, torso):
    """Wire the existing G2 simulator or Thor launch to a common tabletop session."""
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import load, to_scene

    meas = load(scene_path)
    if arm == "real" and eyes is None:
        from roplay.runtime.g2.freshlook import check_look

        fl = check_look(scene_path)
        if not fl["ok"]:
            raise RuntimeError(f"the real arm needs a fresh eyes look of the table: {fl['why']}")
    if arm == "real":
        robot = real_robot(to_scene(meas))
        from roplay.runtime.g2.rehearsed import RehearsedSkills

        sk = RehearsedSkills(robot, stationary=True, allow_torso=torso, arms=list(arms))
        from roplay.runtime.g2.arm_status import skills_extra

        robot.status_extra = skills_extra(sk)  # the hand as the skills believe it, in the console's live status
    elif arm == "twin":
        from roplay.runtime.g2.pick_place import SNAPSHOT, _snapshot_joints
        from roplay.sim.robot import SimRobot

        robot = SimRobot(seed=0, scene=to_scene(meas, 0), sensor_noise=False,
                         start_joints=_snapshot_joints(SNAPSHOT))
        sk = SimSkills(robot, stationary=True, allow_torso=False, arms=list(arms))
    else:
        raise ValueError(f"arm is twin or real, not {arm!r}")
    from roplay.sim.tabletop import pose_stds

    sk.pose_std = pose_stds(meas)  # the eyes' position spreads (the rehearsal reads the same)
    names = [j for a in robot.profile.arms.values() for j in a.joints] if arm == "twin" else robot.arm_joints
    home = dict(zip(names, robot.joint_positions(names), strict=True))
    if arm == "real":
        save_home(home)
        sk.rest = dict(home)  # as in every rehearsal: after the drop the empty hand goes back here
        sk.home_pose = dict(home)  # ... the order's last item; the ones before wait at a ready pose by the table
    t = session_type.from_backend(meas, persona, decider, robot=robot, skills=sk, scene_path=scene_path, home=home,
                                  real=arm == "real", discover_items=arm == "real" and eyes is not None)
    log.info("[voice] arm     %s, table %s: %s%s", arm, scene_path,
             ", ".join(it.kind.replace("_", " ") for it in meas.items) or "nothing on it",
             f"; eyes {eyes if isinstance(eyes, str) else type(eyes).__name__}" if eyes is not None else "")
    if arm == "real":  # the drop check's frames: capture_view.py, as the looks take theirs
        from roplay.runtime.g2.eyes_look import capture_frame

        t.capture, t.capture_async = capture_frame, True
    else:  # the twin's own head camera
        t.capture = t.twin_frame
    t.wrap_drop_check()
    if arm == "real":  # each real pick's rehearsal, for the console's plan view (a4/picks: logging only)
        sk.on_rehearsed, sk.on_real = t.pick_rehearsed, t.pick_real
    if eyes is not None:
        from roplay.runtime.g2.eyes_look import make_eyes

        t._use_eyes(make_eyes(eyes, world=t.twin_table) if isinstance(eyes, str) else eyes)
    return t
