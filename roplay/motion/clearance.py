"""Is a grip's approach clear? A ghost gripper swept through the grab waypoints in a tiny model of
the nearby world.

A grip's last part -- pre-grasp -> grasp -> lift -- only depends on where the gripper is in the
room, not on the stance or the arm shape. So it can be checked once per grip, before searching for
a stance: if the open gripper would hit the table or a neighbouring item on the way in, no stance
can save that grip.

The ghost is the real gripper (+ wrist) from the robot model -- the same convex meshes the
robot collides with -- placed in the TCP frame, opened to the grab width. The world is the scene's non-robot geoms near the item,
copied as they are. Only the finger pads (the distal ~15 mm of each finger: `fingers.calibration`)
may touch the item being picked; everything else -- the finger roots included -- keeps TOUCH_GAP
from it and `gap` from everything else.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from roplay.embodiment.profile import EmbodimentProfile
from roplay.motion.shared import GHOST_TOUCH_GAP_M

from roplay.sim.gate import REHEARSE_GAP as GAP  # noqa: E402 -- m from anything for the gripper during the approach (the gate's)
TOUCH_GAP = GHOST_TOUCH_GAP_M  # m from the item for non-pad gripper parts (shared; the IK keeps 1 mm more)
# A part that may touch the item touches it on the faces it closes on, never end-on: a contact whose normal is within
# ~45 deg of the approach is the finger running into a surface of the item ahead of it (a tray rim pinched so deep the
# fingertips stand on the tray's floor: twin 12-13, the rider-loaded tray jammed on the counter, stick-slipped and
# tipped the can). With `Clearance.tips` such a contact keeps TIP_GAP.
TIP_COS = 0.7
# m an end-on contact keeps: the touch gap plus what a hand dips under a push's load before the item gives (twin 12-13
# tray slide: ~5 mm, the arm swung back and down about the shoulder; with 4 mm the tips came down on the tray's floor)
TIP_GAP = 2.0 * TOUCH_GAP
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
                  wrist_links: int = 2, pad_len: Optional[float] = None) -> List[GhostPart]:
    """The gripper's collision parts (and the last `wrist_links` arm links) in the TCP frame, gripper
    open to `width`. Pads = the distal `pad_len` (default: the gripper calibration's) of the bodies
    carrying the fingertip sites; the rest of those fingers is an ordinary part."""
    from roplay.motion.fingers import calibration
    from roplay.motion.stance import set_gripper

    if pad_len is None:
        pad_len = float(calibration(profile.embodiment_id)["pad_len_m"])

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
        part = GhostPart(pos=R.T @ (d.geom_xpos[g] - p), rot=R.T @ Rg, type=int(model.geom_type[g]),
                         size=model.geom_size[g].copy(), pad=b in pads, name=model.body(b).name, vert=vert)
        out += _split_pad(part, pad_len) if part.pad and vert is not None else [part]
    return out


def _split_pad(part: GhostPart, pad_len: float) -> List[GhostPart]:
    """A finger's convex collision mesh cut across the approach `pad_len` in from its tip: the distal
    piece is the pad (may touch the item), the rest of the finger is not (keeps TOUCH_GAP like the
    palm and the linkage). The OmniPicker's fingers splay into a V when open: treating the whole
    finger as a pad let a plan put the finger's root on the item's top edge (real pick 2026-12-04)."""
    v_tcp = part.vert @ part.rot.T + part.pos  # vertices in the TCP frame (z = approach)
    z = v_tcp[:, 2]
    cut = float(z.max()) - pad_len
    if not np.isfinite(cut) or z.min() >= cut - 1e-6:
        return [part]
    # the cut polytope's vertices: each side's own vertices + where every vertex pair crosses the cut
    # (exact for a convex hull: its edges are among the pairs; interior pairs add interior points)
    i, j = np.triu_indices(len(v_tcp), 1)
    cross = (z[i] - cut) * (z[j] - cut) < 0
    t = (cut - z[i][cross]) / (z[j][cross] - z[i][cross])
    mid = v_tcp[i][cross] + t[:, None] * (v_tcp[j][cross] - v_tcp[i][cross])
    out = []
    for keep, is_pad in ((z >= cut, True), (z <= cut, False)):
        pts = np.vstack([v_tcp[keep], mid])
        if len(pts) < 4 or np.ptp(pts, axis=0).min() < 1e-4:
            continue
        out.append(GhostPart(pos=part.pos, rot=part.rot, type=part.type, size=part.size, pad=is_pad,
                             name=part.name + ("" if is_pad else ":root"), vert=(pts - part.pos) @ part.rot))
    return out or [part]


def ghost_lowest(parts: Sequence[GhostPart], R: np.ndarray) -> float:
    """How far below the TCP (m, along the frame's z: up) the ghost gripper's lowest point is with the gripper
    turned by R (TCP frame -> base_link / world). Exact for the convex meshes (a hull's lowest point is a vertex) and
    the spheres; a box / capsule / cylinder / ellipsoid by its bounding box (a hair low: the safe side). Negative =
    below the TCP."""
    low = np.inf
    for p in parts:
        if p.vert is not None:
            v = p.vert @ p.rot.T + p.pos
            low = min(low, float((v @ R[2]).min()))
            continue
        c = float(R[2] @ p.pos)
        if p.type == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            low = min(low, c - float(p.size[0]))
            continue
        s = np.asarray(p.size, float)
        if p.type in (int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_CAPSULE)):
            h = np.array([s[0], s[0], s[1] + (s[0] if p.type == int(mujoco.mjtGeom.mjGEOM_CAPSULE) else 0.0)])
        else:
            h = s[:3]
        low = min(low, c - float(np.abs(R[2] @ p.rot) @ h))
    return float(low)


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
        self.skipped: List[str] = []  # nearby collision geoms the ghost world can't hold (a plane, a height field)
        for g in range(m.ngeom):
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            body = m.body(m.geom_bodyid[g]).name
            if body.startswith(tuple(robot_prefixes)):
                continue
            gtype = int(m.geom_type[g])
            if gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
                continue  # (the floor: the ghost never goes near it; its rbound is infinite)
            if np.linalg.norm(d.geom_xpos[g] - c) - m.geom_rbound[g] > radius:
                continue
            if gtype not in PRIMITIVES and gtype != int(mujoco.mjtGeom.mjGEOM_MESH):
                self.skipped.append(f"{body} (geom type {gtype})")
                continue
            geo = spec.worldbody.add_geom()
            geo.name = f"w{len(self.world_names)}"
            if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
                # the eyes' superquadric items and mesh cans / bins are convex meshes: copied as they are (their
                # vertices are in the geom frame), not left out of the sweep (MOT-04, audit 12-08: a neighbour,
                # and the picked item's own non-pad check, were silently skipped)
                k = m.geom_dataid[g]
                a, n = m.mesh_vertadr[k], m.mesh_vertnum[k]
                mesh = spec.add_mesh()
                mesh.name = f"world_mesh{len(self.world_names)}"
                mesh.uservert = m.mesh_vert[a:a + n].copy().reshape(-1)
                geo.type, geo.meshname = mujoco.mjtGeom.mjGEOM_MESH, mesh.name
            else:
                geo.type = mujoco.mjtGeom(gtype)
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
        self.tips = False  # True: the parts free to touch the item keep TOUCH_GAP from it end-on (TIP_COS)
        self.held: Tuple[str, ...] = ()  # body-name prefixes of what the hand holds (a place): never an obstacle to it

    def at(self, pos, R, item: Sequence[str] = (), pads_free: bool = True,
           skip: Sequence[str] = (), any_part: bool = False) -> Tuple[float, Optional[str]]:
        """Worst violation (m, < 0 = too close by that much; >= 0 fine) with the TCP at (pos, R),
        and what it was. `item`: body-name prefixes of the item being picked -- the gripper keeps
        only TOUCH_GAP from it, and the pads may touch it if `pads_free` (any gripper part if
        `any_part`: pushing with the closed fingers) -- with `self.tips`, not end-on (TIP_COS: a fingertip on a
        surface of the item ahead of it keeps TIP_GAP; such a violation's `what` ends in "tip)"). `skip`: ignored."""
        d = self.d
        d.qpos[:3] = pos
        d.qpos[3:7] = _quat(R)
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_collision(self.m, d)
        worst, what = 1.0, None
        approach = np.asarray(R, float)[:, 2]
        for k in range(d.ncon):
            con = d.contact[k]
            gw, gg = (con.geom1, con.geom2) if con.geom1 < self.n_world else (con.geom2, con.geom1)
            body = self.world_names[gw]
            if any(body.startswith(k) for k in skip) or any(body.startswith(k) for k in self.held):
                continue
            part = gg - self.n_world
            is_item = any(body.startswith(i) for i in item)
            tip = False
            if is_item and (self.pad[part] or any_part) and pads_free:
                if not (self.tips and not any_part and abs(float(np.dot(con.frame[:3], approach))) > TIP_COS):
                    continue
                tip = True
            need = (TIP_GAP if tip else TOUCH_GAP) if is_item else GAP
            v = con.dist - need
            if v < worst:
                worst, what = v, f"{body} ({self.part_names[part]}{' tip' if tip else ''})"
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

