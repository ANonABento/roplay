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
  (`ViewCheck`: rays cast from the head colour camera's optical centre through its pixel grid -- no
  rendering, so a real run never needs GL for it -- at most READY_HIDDEN_SLACK pixels more)
  -- the drop check and the next item's fresh look both look from there. (The bare table behind the
  hand doesn't count: it is reported, and the start pose already covers 10k of its pixels.)

None passes: None, and the hand goes back to the start pose as before. The rehearsal's clearance gate
checks the way there like every other move (roplay.sim.rehearse, ready=); the last item of a request
goes back to the start pose, and so does the arm when the session ends.

Until 12-08 the view check was two segmentation renders per pose (the arm there, the arm folded away),
~115 ms a pose and GL needed. The rays: ~2.4 ms a pose (Mac, median; ~200-300 rays cast of ~1.5k kept), a ray
per pixel agrees with the render to <=11 px of ~11k (tests/test_ready_view.py). Two differences, both edges:
the KEEP_STRIDE grid counts in 16 px steps (p95 88 px off the render over 346 poses), and an arm part nearer
the camera than the render's near plane (0.37 m: 1% of the scene's 37 m extent) was invisible to the render but
blocks a ray -- as it blocks the real camera.
"""

from __future__ import annotations

from typing import Dict, Iterable, Mapping, Optional

import numpy as np

READY_HIDDEN_SLACK = 150  # px (of 640 x 400): how much more of the bin and the items the arm may cover than
#                           the start pose does (a sliver of a rim: the drop check counts voxels, not pixels)
# hand spots tried, m from the start pose's TCP (world x ahead, y left, z up): as it is, lower, closer, inward
SPOTS = ((0.0, 0.0, 0.0), (0.0, 0.0, -0.06), (-0.06, 0.0, -0.06), (0.0, 0.06, -0.06), (-0.06, 0.06, -0.06),
         (-0.12, 0.06, -0.06), (0.0, 0.06, 0.0))
READY_GAIN_MIN = 0.15  # rad: the ready pose must save at least this much of the biggest joint change

VISIBLE = np.array([1, 1, 1, 0, 0, 0], np.uint8)  # the geom groups a camera image shows (mujoco's default view)
KEEP_STRIDE = 4  # px between the rays on the bin and the items (each ray stands for KEEP_STRIDE^2 pixels) ...
KEEP_RAYS_MAX = 1500  # ... coarser when the bin and the items take more rays than this
TABLE_STRIDE = 12  # px between the rays on the bare table (only reported)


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


class ViewCheck:
    """How much of the bin and the items (and of the bare table) an arm pose hides from the head camera, by ray
    casting -- no rendering (a real run never renders; roplay.sim.gl is for the twin's camera images).

    Rays go from the camera's optical centre through a grid of its pixel centres (the pinhole camera the twin's
    render uses: the model's resolution, sensor size and intrinsics, or its fovy), against the geoms an image
    shows (groups 0-2). Made once per robot state and arm: with that arm folded away (sim.view.TRAVEL; the rest
    of the robot as it is now) the rays whose first hit is the bin or an item (every KEEP_STRIDE px over those
    bodies' image boxes) or a table top (every TABLE_STRIDE px) are kept, each with its body. `hidden(q)`: with
    the arm at `q`, the kept rays whose first hit is an arm or a gripper (either arm, as the render counted them),
    times the pixels each ray stands for. Only the rays inside the arms' image boxes are cast. The camera's own
    body (its housing, in front of the lens) is left out. Nothing moves: a copy of the state."""

    def __init__(self, robot, arm_joints: Iterable[str], camera: str = "head_color",
                 keep_stride: int = KEEP_STRIDE, table_stride: int = TABLE_STRIDE):
        import mujoco

        from roplay.sim.view import TRAVEL

        m = self.m = robot.m
        cid = self.cid = m.camera(camera).id
        self.W, self.H = (int(x) for x in m.cam_resolution[cid])
        self.cam_body = int(m.cam_bodyid[cid])
        self.joints = list(arm_joints)
        self.d = mujoco.MjData(m)
        self.qpos0 = np.array(robot.d.qpos)
        self.mocap = (np.array(robot.d.mocap_pos), np.array(robot.d.mocap_quat))
        self.arm_body = np.zeros(m.nbody, bool)
        self.arm_body[_arm_bodies(m)] = True
        vis = VISIBLE[np.clip(m.geom_group, 0, 5)].astype(bool)
        self.arm_geoms = np.where(vis & self.arm_body[m.geom_bodyid])[0]
        scene = getattr(robot, "scene", None)
        keep_b, table_b = _bodies(m, scene, False), _bodies(m, scene, True)
        self._set({j: TRAVEL[j] for j in self.joints if j in TRAVEL})  # that arm folded away
        self.pos = np.array(self.d.cam_xpos[cid])
        self.rot = np.array(self.d.cam_xmat[cid]).reshape(3, 3)
        box = self._boxes(np.where(vis & np.isin(m.geom_bodyid, keep_b))[0])
        stride = keep_stride
        uv = self._grid(stride, box)
        while len(uv) > KEEP_RAYS_MAX:  # the bin and the items fill much of the image: coarser
            stride += 1
            uv = self._grid(stride, box)
        self.keep_stride, self.table_stride = stride, table_stride
        uv, body = self._first(uv, keep_b)
        tuv, tbody = self._first(self._grid(table_stride), table_b)
        self.uv = np.concatenate([uv, tuv])
        self.dirs = self.dirs_of(self.uv)
        self.body = np.concatenate([body, tbody])
        self.weight = np.concatenate([np.full(len(uv), stride ** 2), np.full(len(tuv), table_stride ** 2)])
        self.is_keep = np.arange(len(self.uv)) < len(uv)
        self.names = {int(b): mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(b)) for b in np.unique(self.body)}
        self.rays_cast = 0  # how many rays the last `hidden` cast (the ones inside the arms' image boxes)

    # -- geometry ---------------------------------------------------------------------------------------------
    def _set(self, q: Mapping[str, float]) -> None:
        import mujoco

        d = self.d
        d.qpos[:] = self.qpos0
        d.mocap_pos[:], d.mocap_quat[:] = self.mocap
        for j, v in q.items():
            d.qpos[int(self.m.joint(j).qposadr[0])] = v
        mujoco.mj_kinematics(self.m, d)  # the poses only: all a ray needs ...
        mujoco.mj_camlight(self.m, d)  # ... and the camera's

    def _pinhole(self):
        """(x, y) at unit depth <-> pixel coordinates: scale and offset per axis, as mujoco's frustum has them."""
        m, cid, W, H = self.m, self.cid, self.W, self.H
        if m.cam_sensorsize[cid][1] > 0:
            fx, fy, px, py = (float(v) for v in m.cam_intrinsic[cid])
            sx, sy = (float(v) for v in m.cam_sensorsize[cid])
            return (sx / W / fx, (px - sx / 2) / fx), (-sy / H / fy, (sy / 2 - py) / fy)
        t = np.tan(np.radians(float(m.cam_fovy[cid])) / 2)
        return (2 * t / H, -t * W / H), (-2 * t / H, t)

    def dirs_of(self, uv: np.ndarray) -> np.ndarray:
        """World directions (unit) of the rays through pixel coordinates `uv` (x right, y down, 0 at the image's
        top left corner: pixel centres at +0.5)."""
        (ax, bx), (ay, by) = self._pinhole()
        x, y = ax * uv[:, 0] + bx, ay * uv[:, 1] + by
        v = np.stack([x, y, -np.ones_like(x)], axis=-1) @ self.rot.T  # camera frame: x right, y up, looking down -z
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def _project(self, pts: np.ndarray) -> np.ndarray:
        """World points -> pixel coordinates (nan behind the camera)."""
        (ax, bx), (ay, by) = self._pinhole()
        c = (pts - self.pos) @ self.rot
        z = -c[:, 2]
        ok = z > 1e-6
        uv = np.full((len(pts), 2), np.nan)
        uv[ok, 0] = (c[ok, 0] / z[ok] - bx) / ax
        uv[ok, 1] = (c[ok, 1] / z[ok] - by) / ay
        return uv

    _CORNERS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)

    def _boxes(self, geoms: np.ndarray) -> np.ndarray:
        """Image boxes (u0, v0, u1, v1) of `geoms` as posed now (their bounding boxes' corners projected; the whole
        image for one reaching behind the camera), those that overlap the image."""
        if not len(geoms):
            return np.zeros((0, 4))
        aabb = self.m.geom_aabb[geoms]  # (centre xyz, half sizes xyz), geom frame
        local = aabb[:, None, :3] + aabb[:, None, 3:] * self._CORNERS[None]
        R = self.d.geom_xmat[geoms].reshape(-1, 3, 3)
        world = np.einsum("gij,gkj->gki", R, local) + self.d.geom_xpos[geoms][:, None]
        uv = self._project(world.reshape(-1, 3)).reshape(len(geoms), 8, 2)
        behind = np.isnan(uv).any(axis=(1, 2))
        box = np.tile(np.array([0.0, 0.0, self.W, self.H]), (len(geoms), 1))
        if (~behind).any():
            box[~behind] = np.concatenate([uv[~behind].min(axis=1), uv[~behind].max(axis=1)], axis=1)
        on = (box[:, 2] >= 0) & (box[:, 0] <= self.W) & (box[:, 3] >= 0) & (box[:, 1] <= self.H)
        return box[on]

    def _grid(self, stride: int, boxes: Optional[np.ndarray] = None) -> np.ndarray:
        """Pixel centres every `stride` px (the whole image, or those inside any of `boxes`)."""
        o = stride // 2 + 0.5
        u, v = np.meshgrid(np.arange(o, self.W, stride), np.arange(o, self.H, stride))
        uv = np.stack([u.ravel(), v.ravel()], axis=-1)
        return uv if boxes is None else uv[self._inside(uv, boxes)]

    @staticmethod
    def _inside(uv: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        if not len(boxes) or not len(uv):
            return np.zeros(len(uv), bool)
        return ((uv[:, None, 0] >= boxes[None, :, 0]) & (uv[:, None, 0] <= boxes[None, :, 2])
                & (uv[:, None, 1] >= boxes[None, :, 1]) & (uv[:, None, 1] <= boxes[None, :, 3])).any(axis=1)

    def _cast(self, dirs: np.ndarray) -> np.ndarray:
        """The body each ray (from the camera, the state as set) first hits (-1: none)."""
        import mujoco

        n = len(dirs)
        if not n:
            return np.zeros(0, int)
        gid, dist = np.zeros(n, np.int32), np.zeros(n)
        mujoco.mj_multiRay(self.m, self.d, np.array(self.d.cam_xpos[self.cid]), np.ascontiguousarray(dirs).ravel(),
                           VISIBLE, 1, self.cam_body, gid, dist, None, n, 1e6)
        return np.where(gid >= 0, self.m.geom_bodyid[np.clip(gid, 0, None)], -1)

    def _first(self, uv: np.ndarray, bodies: np.ndarray):
        """The rays through `uv` whose first hit (the state as set) is one of `bodies`, and that body."""
        b = self._cast(self.dirs_of(uv))
        k = np.isin(b, bodies)
        return uv[k], b[k]

    # -- the check --------------------------------------------------------------------------------------------
    def hidden(self, arm_q: Mapping[str, float], per_body: bool = False) -> Dict:
        """Pixels (rays x the pixels each stands for) of the bin and the items ("keep") and of the bare table
        ("table") the arms cover with the arm at `arm_q`; `per_body`: also "bodies" {body name: px}."""
        self._set(arm_q)
        sel = np.where(self._inside(self.uv, self._boxes(self.arm_geoms)))[0]
        hit = np.zeros(len(self.uv), bool)
        b = self._cast(self.dirs[sel])
        hit[sel] = (b >= 0) & self.arm_body[np.clip(b, 0, None)]
        self.rays_cast = len(sel)
        px = self.weight * hit
        out: Dict = {"keep": int(px[self.is_keep].sum()), "table": int(px[~self.is_keep].sum())}
        if per_body:
            out["bodies"] = {n: int(px[self.body == b].sum()) for b, n in self.names.items()}
        return out

    def rays(self) -> Dict[str, int]:
        """How many rays sample each body (the bin, the items, the table tops)."""
        return {n: int((self.body == b).sum()) for b, n in self.names.items()}


def hidden_px(robot, arm_q: Mapping[str, float], camera: str = "head_color") -> Dict[str, int]:
    """How many pixels of the bin and the items ("keep") and of the bare table ("table") the arms cover in
    the head camera's view with the arm at `arm_q` (the rest of the robot as it is now), by ray casting
    (ViewCheck: no rendering, no GL). Nothing moves. For several poses of one arm, make one ViewCheck."""
    return ViewCheck(robot, arm_q, camera).hidden(arm_q)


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
        view = ViewCheck(r, ik.joints)
        h_home = view.hidden(goal)
    except Exception as e:  # noqa: BLE001 -- the view can't be checked (no head camera?): no ready pose
        why["no"] = f"no view check of the head camera ({type(e).__name__}: {e})"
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
                h = view.hidden(q)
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
