"""Is RESET's straight way home clear? Checked in the twin before home.py drives it (the console's RESET).

RESET (home.py go) drives the arms to the start pose in a straight joint-space line, min-jerk timed: no plan, no
rehearsal (a recovery move, run after anything: a stopped pick, an arm moved by hand). Nothing checked that line
(12-10 safety review, B14), so from an arm low over the table it could pass through the table, an item, the
robot's own body or the other arm. This walks the line in the robot model (`STEPS` poses) and finds the smallest
gap from

- the robot's own body (torso, head, base) and the other arm: `SELF_GAP`, with the rehearsal gate's rule for a pair
  already close at the start (no closer than it starts less `GAP_SLACK`, never under `GAP_MIN`: an arm resting
  against its own shoulder mount is not a collision);
- the last look's table and items (a `scene.yaml` given: the newest look the console has), as boxes:
  `WORLD_GAP`, the same start rule.

`check(now, pose, scene)` -> {ok, gap_m, what, at, why}. The joints `now` are every joint the robot reports (the
torso places the arms over the table); `pose`: the start pose's arm joints. Runs in the robot's main venv (MuJoCo),
not the GDK python home.py runs under. Nothing moves.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from roplay.sim.gate import GAP_MIN, GAP_SLACK, REHEARSE_GAP, SELF_GAP

STEPS = 41  # poses along the line (ends included): ~2 cm of hand travel apart on a full RESET
WORLD_GAP = REHEARSE_GAP  # m from the table and the items (the rehearsal's)
SURFACE_STEP = 0.02  # m between the robot's surface points checked against the table and items
ARM = ("arm_", "gripper_")
BODY = ("body_", "head_", "base_link", "chassis")
MOUNT_HOPS = 2  # an arm link this many joints (or fewer) from a body link is mounted on it (arm_x_link1 -> arm_base_link
#                 -> body_link5): touching by construction, as MuJoCo's own parent filter skips a link and its parent


def _model():
    from roplay.perception.eyes.scene import PROFILE, _Robot

    return _Robot.get(PROFILE).m


def _set(m, d, joints: Mapping[str, float]) -> None:
    import mujoco

    for n, v in joints.items():
        try:
            d.qpos[m.jnt_qposadr[m.joint(n).id]] = float(v)
        except KeyError:
            pass
    mujoco.mj_kinematics(m, d)


def _boxes(scene: Optional[Mapping[str, Any]]) -> List[Tuple[str, np.ndarray, np.ndarray, float]]:
    """(name, centre, half sizes, yaw) of the table top slab and each item, from a scene.yaml dict."""
    if not scene:
        return []
    out = []
    t = scene.get("table") or {}
    if t:
        depth, length, h = float(t["depth"]), float(t["length"]), float(t["height"])
        out.append(("table", np.array([float(t["near_x"]) + depth / 2, float(t.get("y", 0.0)), h - 0.02]),
                    np.array([depth / 2, length / 2, 0.02]), float(t.get("yaw", 0.0) or 0.0)))
    base = float(t.get("height", 0.0)) if t else 0.0
    for it in scene.get("items") or []:
        dims = [float(v) for v in it.get("dims") or []]
        if not dims:
            continue
        if it.get("shape") == "cylinder" and len(dims) >= 2:
            half = np.array([dims[0], dims[0], dims[1] / 2])
        else:
            half = np.array([d / 2 for d in (dims + dims[-1:] * 3)[:3]])
        out.append((str(it.get("name", "item")), np.array([float(it["x"]), float(it["y"]), base + half[2]]), half,
                    float(it.get("yaw", 0.0) or 0.0)))
    return out


def _box_dist(P: np.ndarray, c: np.ndarray, half: np.ndarray, yaw: float) -> np.ndarray:
    """Distance from each point to a yawed box (0 inside)."""
    ca, sa = np.cos(yaw), np.sin(yaw)
    q = P - c
    u = np.stack([ca * q[:, 0] + sa * q[:, 1], -sa * q[:, 0] + ca * q[:, 1], q[:, 2]], 1)
    return np.linalg.norm(np.maximum(np.abs(u) - half, 0.0), axis=1)


def check(now: Mapping[str, float], pose: Mapping[str, float], scene: Optional[Mapping[str, Any]] = None,
          steps: int = STEPS) -> Dict[str, Any]:
    """The straight joint line from `now` to `pose` (arm joints; the rest stay as `now`). {ok, gap_m (the smallest
    margin over what each pair needs, m: < 0 fails), what (the pair), at (0..1 along the line), why}."""
    import mujoco

    from roplay.sim.keepout import robot_surface, world_points

    m = _model()
    d = mujoco.MjData(m)
    moving = [j for j in pose if j in now]
    if not moving:
        return {"ok": False, "gap_m": None, "what": None, "at": None, "why": "no arm joints to check"}
    name = lambda g: m.body(int(m.geom_bodyid[g])).name  # noqa: E731
    coll = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    arm = {s: [g for g in coll if name(g).startswith((f"arm_{s}", f"gripper_{s}"))] for s in "lr"}
    body = [g for g in coll if name(g).startswith(BODY)]
    def mounted(a: int, b: int) -> bool:
        """b's body carries a's within MOUNT_HOPS joints (the shoulder on its mount on the chest): never a pair."""
        x, target = int(m.geom_bodyid[a]), int(m.geom_bodyid[b])
        for _ in range(MOUNT_HOPS):
            x = int(m.body_parentid[x])
            if x == target:
                return True
        return False

    pairs = [(a, b) for s in "lr" for a in arm[s] for b in body if not mounted(a, b)]
    pairs += [(a, b) for a in arm["l"] for b in arm["r"]]
    gids, local = robot_surface(m, step=SURFACE_STEP, prefixes=ARM)
    boxes = _boxes(scene)
    fromto = np.zeros(6)
    def gaps(s: float) -> Dict[Any, Tuple[float, int]]:
        """Every pair's gap at fraction `s` of the way: (gap, the arm geom)."""
        _set(m, d, {**now, **{j: now[j] + s * (pose[j] - now[j]) for j in moving}})
        out = {(a, b): (mujoco.mj_geomDistance(m, d, a, b, 0.1, fromto), a) for a, b in pairs}
        if boxes:
            P = world_points(d, gids, local)
            for bn, c, half, yaw in boxes:
                dist = _box_dist(P, c, half, yaw)
                i = int(np.argmin(dist))
                out[bn] = (float(dist[i]), int(gids[i]))
        return out

    # a pair already close at either end (where the arm is, the start pose it goes to: both real poses) may stay
    # that close, less GAP_SLACK, never under GAP_MIN -- the rehearsal gate's rule
    ends = gaps(0.0), gaps(1.0)
    need = {k: min(WORLD_GAP if isinstance(k, str) else SELF_GAP,
                   max(GAP_MIN, min(ends[0][k][0], ends[1][k][0]) - GAP_SLACK)) for k in ends[0]}
    worst = (np.inf, None, None)
    for s in np.linspace(0.0, 1.0, steps):
        for k, (g, a) in (ends[0] if s == 0.0 else ends[1] if s == 1.0 else gaps(s)).items():
            if g - need[k] < worst[0]:
                other = k if isinstance(k, str) else name(k[1])
                worst = (g - need[k], f"{name(a)} / {other}", s)
    gap, what, at = worst
    ok = bool(gap >= 0.0)
    why = (f"clear: {what} keeps {gap * 1e3:+.0f} mm over its gap" if ok else
           f"the straight way home takes {what} {-gap * 1e3:.0f} mm inside its gap at {at:.0%} of the way")
    return {"ok": ok, "gap_m": round(float(gap), 4), "what": what, "at": round(float(at), 3), "why": why}


__all__ = ["check", "STEPS", "WORLD_GAP"]
