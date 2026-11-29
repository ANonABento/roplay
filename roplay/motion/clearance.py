"""Is a grip's approach clear? A ghost gripper swept through the grab waypoints in a tiny model of
the nearby world.

A grip's last part -- pre-grasp -> grasp -> lift -- only depends on where the gripper is in the
room, not on the stance or the arm shape. So it can be checked once per grip, before searching for
a stance: if the open gripper would hit the table or a neighbouring item on the way in, no stance
can save that grip.

The ghost is the real gripper (+ wrist) from the robot model -- the same convex meshes the
robot collides with -- placed in the TCP frame, opened to the grab width. The world is the scene's non-robot geoms near the item,
copied as they are. Only the finger pads may touch the item being picked; everything else keeps
`gap` from everything.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from roplay.embodiment.profile import EmbodimentProfile

GAP = 0.01  # m from anything for the gripper body during the approach
TOUCH_GAP = 0.004  # m from the item for non-pad gripper parts
ROBOT_PREFIXES = ("arm_", "gripper_", "body_", "head_", "base_link", "chassis")
PRIMITIVES = {int(t) for t in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_SPHERE,
                               mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_ELLIPSOID)}


@dataclass
class GhostPart:
    pos: np.ndarray  # geom frame origin, TCP frame
    rot: np.ndarray  # 3x3, TCP frame
    type: int  # mjtGeom
    size: np.ndarray
    pad: bool
    name: str
    vert: Optional[np.ndarray] = None  # mesh vertices (geom frame) for mesh parts


def ghost_gripper(profile: EmbodimentProfile, model: mujoco.MjModel, arm: str, width: float,
                  wrist_links: int = 2) -> List[GhostPart]:
    """The gripper's collision parts (and the last `wrist_links` arm links) as boxes in the TCP
    frame, gripper open to `width`. Pads = bodies carrying the fingertip sites."""
    from roplay.motion.stance import set_gripper

    s = "r" if arm == "right" else "l"
    d = mujoco.MjData(model)
    set_gripper(model, d.qpos, profile, profile.arms[arm].end_effector, width)
    mujoco.mj_kinematics(model, d)
    site = model.site(f"{profile.arms[arm].end_effector}_tcp").id
    p, R = d.site_xpos[site], d.site_xmat[site].reshape(3, 3)
    joints = profile.arms[arm].joints
    wrist = {int(model.jnt_bodyid[model.joint(j).id]) for j in joints[len(joints) - wrist_links:]}
    pads = {int(model.site_bodyid[i]) for i in range(model.nsite) if model.site(i).name.startswith(f"gripper_{s}_tip")}
    out = []
    for g in range(model.ngeom):
        b = int(model.geom_bodyid[g])
        if not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        if not (model.body(b).name.startswith(f"gripper_{s}_") or b in wrist):
            continue
        Rg = d.geom_xmat[g].reshape(3, 3)
        vert = None
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            k = model.geom_dataid[g]
            a, n = model.mesh_vertadr[k], model.mesh_vertnum[k]
            vert = model.mesh_vert[a:a + n].copy()
        out.append(GhostPart(pos=R.T @ (d.geom_xpos[g] - p), rot=R.T @ Rg, type=int(model.geom_type[g]),
                             size=model.geom_size[g].copy(), pad=b in pads, name=model.body(b).name, vert=vert))
    return out


def _quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).reshape(-1))
    return q


class Clearance:
    """Tiny world near one item + a free-floating ghost gripper."""

    def __init__(self, scene_model: mujoco.MjModel, scene_data: mujoco.MjData, ghost: Sequence[GhostPart],
                 centre, radius: float = 0.6, robot_prefixes: Sequence[str] = ROBOT_PREFIXES):
        m, d = scene_model, scene_data
        spec = mujoco.MjSpec()
        spec.option.timestep = 0.002
        c = np.asarray(centre, float)
        self.world_names: List[str] = []
        for g in range(m.ngeom):
            if int(m.geom_type[g]) not in PRIMITIVES or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            body = m.body(m.geom_bodyid[g]).name
            if body.startswith(tuple(robot_prefixes)):
                continue
            if np.linalg.norm(d.geom_xpos[g] - c) - m.geom_rbound[g] > radius:
                continue
            geo = spec.worldbody.add_geom()
            geo.name = f"w{len(self.world_names)}"
            geo.type = mujoco.mjtGeom(int(m.geom_type[g]))
            geo.size = m.geom_size[g].copy()
            geo.pos = d.geom_xpos[g].copy()
            geo.quat = _quat(d.geom_xmat[g].reshape(3, 3))
            geo.contype, geo.conaffinity = 0, 1
            self.world_names.append(body)
        b = spec.worldbody.add_body()
        b.name = "ghost"  # free body, not mocap: MuJoCo skips contacts between two fixed bodies
        b.add_freejoint()
        self.pad: List[bool] = []
        self.part_names = [p.name for p in ghost]
        for i, part in enumerate(ghost):
            geo = b.add_geom()
            geo.name = f"g{i}"
            if part.vert is not None:
                mesh = spec.add_mesh()
                mesh.name = f"ghost_mesh{i}"
                mesh.uservert = part.vert.reshape(-1)
                geo.type, geo.meshname = mujoco.mjtGeom.mjGEOM_MESH, mesh.name
            else:
                geo.type = mujoco.mjtGeom(part.type)
                geo.size = part.size
            geo.pos = part.pos
            geo.quat = _quat(part.rot)
            geo.contype, geo.conaffinity = 1, 0
            geo.margin = max(GAP, TOUCH_GAP)
            self.pad.append(part.pad)
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        self.n_world = len(self.world_names)

    def at(self, pos, R, item: Sequence[str] = (), pads_free: bool = True,
           skip: Sequence[str] = (), any_part: bool = False) -> Tuple[float, Optional[str]]:
        """Worst violation (m, < 0 = too close by that much; >= 0 fine) with the TCP at (pos, R),
        and what it was. `item`: body-name prefixes of the item being picked -- the gripper keeps
        only TOUCH_GAP from it, and the pads may touch it if `pads_free` (any gripper part if
        `any_part`: pushing with the closed fingers). `skip`: ignored."""
        d = self.d
        d.qpos[:3] = pos
        d.qpos[3:7] = _quat(R)
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_collision(self.m, d)
        worst, what = 1.0, None
        for k in range(d.ncon):
            con = d.contact[k]
            gw, gg = (con.geom1, con.geom2) if con.geom1 < self.n_world else (con.geom2, con.geom1)
            body = self.world_names[gw]
            if any(body.startswith(k) for k in skip):
                continue
            part = gg - self.n_world
            is_item = any(body.startswith(i) for i in item)
            if is_item and (self.pad[part] or any_part) and pads_free:
                continue
            need = TOUCH_GAP if is_item else GAP
            v = con.dist - need
            if v < worst:
                worst, what = v, f"{body} ({self.part_names[part]})"
        return worst, what

    def sweep(self, poses: Sequence[Tuple[np.ndarray, np.ndarray]], item: Sequence[str] = (),
              grasp_index: int = 1, steps: int = 4, ride: Sequence[str] = (),
              any_part: bool = False) -> Tuple[float, Optional[str]]:
        """Check along straight lines between consecutive TCP poses (same rotation). The item may
        be touched by the pads from the grasp waypoint's leg on. `ride`: things that move with the
        item once it's in hand / being pushed (cups on a pushed tray) -- kept clear on the way in,
        ignored after contact."""
        worst, what = 1.0, None
        for i in range(len(poses)):
            ts = [1.0] if i == 0 else np.linspace(0, 1, steps + 1)[1:]
            for t in ts:
                p = poses[i][0] if i == 0 else poses[i - 1][0] + t * (poses[i][0] - poses[i - 1][0])
                # sliding in, the open fingers must not push the item; at the grasp and while
                # lifting the pads hold it
                free = i > grasp_index or (i == grasp_index and t == 1.0)
                v, w = self.at(p, poses[i][1], item if i >= grasp_index else (), pads_free=free,
                               skip=ride if i > grasp_index else (), any_part=any_part)
                if v < worst:
                    worst, what = v, w
        return worst, what

