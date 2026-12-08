"""A ready pose between the items of a request: the empty hand waits by the table, not back at the start.

After a drop the rehearsal took the arm all the way back to the session's start pose (the folded
'default' arm the console's START leaves it in), and the next pick reached out from there again.
On the 12-05 robot run the way back was 46 s of the drop's 76 s: the hand moved only ~20 cm (the
start pose already holds the hand over the table's near right corner), but the arm refolded joint by
joint at the 0.3 rad/s rule. Between items the hand needn't refold: it waits near where the start
pose holds it -- so the next look sees the table much as the looks always have -- in the arm shape it
already has (the IK seeded from the arm after the drop, elbow low: the arm resting at the table
the way it just worked, not a refold), and the next reach starts from there.

The pose is chosen by rules, not looked up: `ready_pose(...)` solves a few hand spots around the start
pose's (as it is, a little lower and closer, its hand turn kept or free) from the arm as it is right
after the drop (the rehearsal calls it at the retreat, so the real run replays exactly what was
gated), and keeps the quickest one that

- the IK reaches cleanly and naturally (the profile's safe ranges, the model's own clearances, elbow low);
- is quicker to get to than the start pose (the biggest joint change, the one the speed rule times, at
  least READY_GAIN_MIN smaller);
- hides no more of the bin and of the items from the head camera than the start pose does
  (`hidden_px`, a segmentation render of the head colour camera: at most READY_HIDDEN_SLACK pixels more)
  -- the drop check and the next item's fresh look both look from there. (The bare table behind the
  hand doesn't count: it is reported, and the start pose already covers 10k of its pixels.)

None passes: None, and the hand goes back to the start pose as before. The rehearsal's clearance gate
checks the way there like every other move (roplay.sim.rehearse, ready=); the last item of a request
goes back to the start pose, and so does the arm when the session ends.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional

import numpy as np

READY_HIDDEN_SLACK = 150  # px (of 640 x 400): how much more of the bin and the items the arm may cover than
#                           the start pose does (a sliver of a rim: the drop check counts voxels, not pixels)
# hand spots tried, m from the start pose's TCP (world x ahead, y left, z up): as it is, lower, closer, inward
SPOTS = ((0.0, 0.0, 0.0), (0.0, 0.0, -0.06), (-0.06, 0.0, -0.06), (0.0, 0.06, -0.06), (-0.06, 0.06, -0.06),
         (-0.12, 0.06, -0.06), (0.0, 0.06, 0.0))
READY_GAIN_MIN = 0.15  # rad: the ready pose must save at least this much of the biggest joint change


def _arm_bodies(m, prefixes=("arm_", "gripper_")) -> np.ndarray:
    import mujoco

    return np.array([b for b in range(m.nbody)
                     if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(prefixes)], int)


def _bodies(m, scene, table: bool) -> np.ndarray:
    """The bodies a look must see: the bin and the items (`table`: the table tops instead)."""
    import mujoco

    names = {it.name for it in getattr(scene, "items", [])} | {"bin"}
    ids = []
    for b in range(m.nbody):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if (n.startswith("table") if table else (n in names or n.startswith("bin"))):
            ids.append(b)
    return np.array(ids, int)


def hidden_px(robot, arm_q: Mapping[str, float], camera: str = "head_color") -> Dict[str, int]:
    """How many pixels of the bin and the items ("keep") and of the bare table ("table") the arms cover in
    the head camera's view with the arm at `arm_q` (the rest of the robot as it is now). Nothing moves:
    rendered from a copy of the state."""
    import mujoco

    m = robot.m
    w, h = (int(x) for x in m.cam_resolution[m.camera(camera).id])

    def render(q):
        d = mujoco.MjData(m)
        d.qpos[:] = robot.d.qpos
        for j, v in q.items():
            d.qpos[int(m.joint(j).qposadr[0])] = v
        mujoco.mj_forward(m, d)
        rd.update_scene(d, camera=camera)
        return rd.render()

    from roplay.sim.view import TRAVEL

    from roplay.sim import gl

    rd = gl.renderer(m, h, w)  # RenderUnavailable (no GL here): ready_pose says so and keeps the start pose
    try:
        rd.enable_segmentation_rendering()
        seg = render(arm_q)
        bare = render({j: v for j, v in TRAVEL.items() if j in arm_q})  # the same view, that arm folded away
    finally:
        rd.close()
    arm_b = _arm_bodies(m)

    def bodies(s):
        g = np.where(s[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), s[..., 0], -1)
        return np.where(g >= 0, m.geom_bodyid[np.clip(g, 0, None)], -1)

    under, arm = bodies(bare), np.isin(bodies(seg), arm_b)
    scene = getattr(robot, "scene", None)
    return {"keep": int((np.isin(under, _bodies(m, scene, False)) & arm).sum()),
            "table": int((np.isin(under, _bodies(m, scene, True)) & arm).sum())}


def ready_pose(skills, arm: str, now: Mapping[str, float], home: Mapping[str, float],
               why: Optional[Dict] = None) -> Optional[Dict[str, float]]:
    """The arm's ready pose from where it is (`now`: its joints right after the drop), or None (go
    back to `home`, the start pose). The module doc says what it must pass. Nothing moves. `why`: filled
    with what was tried (for the log)."""
    r = skills.r
    ik = skills.gp.iks[arm]
    why = why if why is not None else {}
    if not all(j in home for j in ik.joints):
        why["no"] = "no start pose for this arm"
        return None
    goal = {j: float(home[j]) for j in ik.joints}
    now = {j: float(now[j]) for j in ik.joints}
    far_home = max(abs(goal[j] - now[j]) for j in ik.joints)
    try:
        h_home = hidden_px(r, goal)
    except Exception as e:  # noqa: BLE001 -- no render (no GL): the view can't be checked, so no ready pose
        why["no"] = f"no render of the head camera ({type(e).__name__})"
        return None
    ik.sync(r.d.qpos)
    saved = ik.arm_q()
    best, tried = None, []
    try:
        p_home, q_home = ik.fk(goal, frame="world")
        for quat in (None, q_home):
            for off in SPOTS:
                res = ik.solve(np.asarray(p_home) + np.asarray(off), quat, frame="world", seed=now, natural=True)
                if res is None or not res.ok or not res.natural:
                    continue
                q = {j: float(res.q[j]) for j in ik.joints}
                far = max(abs(q[j] - now[j]) for j in ik.joints)
                if far > far_home - READY_GAIN_MIN or (best is not None and far >= best[0]):
                    continue
                h = hidden_px(r, q)
                tried.append({"off": list(off), "turn": "kept" if quat is not None else "free",
                              "far_rad": round(far, 2), **h})
                if h["keep"] > h_home["keep"] + READY_HIDDEN_SLACK:
                    continue  # it would hide part of the bin or an item from the next look / the drop check
                best = (far, q, tried[-1])
    finally:
        ik.set_joints(saved)
    why.update(far_home_rad=round(far_home, 2), home_hidden=h_home, tried=tried)
    if best is None:
        why["no"] = "no hand spot by the table is quicker and keeps the view"
        return None
    why["chose"] = best[2]
    return best[1]
