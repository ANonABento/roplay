"""Where the paddle is for a set of arm joints (FK), and arm joints that put it somewhere (IK).

Built on the repo's ArmIK (roplay.motion.ik): its safety limits (limit margin, elbow cap, wrist
sum rule) and collision gaps hold for every solution. The paddle is a site added to a private copy
of the twin's G2 model; positions are in the robot's base frame. Torso / head / other arm are
frozen at the pose given (`body_q`), as during a rally.
"""

from __future__ import annotations

import math
import threading
from typing import Dict, Optional, Tuple

import mink
import mujoco
import numpy as np

from roplay.embodiment.profile import EmbodimentProfile
from roplay.motion.ik import ArmIK
from roplay.rally.config import RallyConfig
from roplay.rally.geometry import blade_rotation
from roplay.robot.safety import position_violations

POS_TOL, ANGLE_TOL_DEG = 0.01, 5.0


class PaddleKin:
    def __init__(self, profile: EmbodimentProfile, cfg: RallyConfig, body_q: Optional[Dict[str, float]] = None):
        from roplay.sim.g2_model import load_model

        self.profile, self.cfg = profile, cfg
        spec = load_model()
        tool = profile.arms[cfg.arm].end_effector
        tcp = spec.site(f"{tool}_tcp")
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, np.array(tcp.quat, float))
        side = "r" if cfg.arm == "right" else "l"
        # the mount: tool axes x = face normal, y = across the blade, z = the handle toward the blade's
        # tip; tilt turns the paddle about the tool's y, twist about its z (both at the grip point)
        tilt, twist = (math.radians(a) for a in cfg.paddle_mount_deg)
        ct, st, cw, sw = math.cos(tilt), math.sin(tilt), math.cos(twist), math.sin(twist)
        mount = np.array([[ct, 0, st], [0, 1, 0], [-st, 0, ct]]) @ np.array([[cw, -sw, 0], [sw, cw, 0], [0, 0, 1]])
        Rt = R.reshape(3, 3) @ mount
        q_site = np.zeros(4)
        mujoco.mju_mat2Quat(q_site, Rt.flatten())
        off = float(getattr(cfg, "paddle_mount_offset_m", 0.0) or 0.0)
        site_pos = np.array(tcp.pos) + Rt[:, 2] * cfg.paddle_out_m
        if off:  # run 6: the mount's bend past the TCP along the gripper's approach axis (roplay.rally.mount)
            site_pos = site_pos + R.reshape(3, 3)[:, 2] * off
        spec.body(f"gripper_{side}_base_link").add_site(name="paddle", pos=site_pos, quat=q_site)
        self.paddle_geoms: list = []
        if getattr(cfg, "paddle_model", "site") == "body":  # run 6: the rigid paddle (+ adapter) in the self-body check
            from roplay.rally.mount import add_geoms

            self.paddle_geoms = add_geoms(spec, f"gripper_{side}_base_link", site_pos, Rt, cfg)
        self.m = spec.compile()
        self.ik = ArmIK(profile, self.m, cfg.arm)
        d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, d)
        self.ik.sync(d.qpos)
        if body_q:
            self.ik.set_joints(body_q)
        self.q0_full = self.ik.cfg.q.copy()
        self.joints = list(self.ik.joints)
        self._fk_local = threading.local()  # fk's private MjData per thread (made on first use)
        self._fk_adr: Dict[str, int] = {}
        self._fk_dof: Dict[str, int] = {}
        self._fk_site = self.m.site("paddle").id
        self._fk_base = self.m.body(profile.base_frame).id
        self._pos = mink.FrameTask("paddle", "site", position_cost=1.0, orientation_cost=0.0, lm_damping=1.0)
        self._align = mink.AxisAlignTask("paddle", "site", axis=(1.0, 0.0, 0.0), cost=0.5)
        self.natural = False  # True: the repo's natural-elbow pull in the null space. It can't move the elbow
        # out of the family of the IK's starting guess (an arm-shape flip), and it cost returns (56 vs 67%)

    def set_body(self, body_q: Dict[str, float]) -> None:
        """The frozen joints (torso, head, other arm) as the robot has them now."""
        self.ik.cfg.update(self.q0_full)
        self.ik.set_joints(body_q)
        self.q0_full = self.ik.cfg.q.copy()

    # --- FK --------------------------------------------------------------------------
    def fk(self, q: Dict[str, float]) -> Tuple[np.ndarray, np.ndarray]:
        """Blade centre and blade rotation (columns x, y, normal) in the base frame.
        12-14: a private MjData and mj_kinematics alone (the frame poses need nothing more), in matrix form. Before,
        two mink Configuration.update calls (kinematics + com + constraints each) and quaternion SE3 algebra: 21 vs
        5.9 us a call on the 5090 desktop, positions bit-identical, rotations within 3e-15 (2000 random poses,
        out/ping_pong/returns_step/tools/fk_check.py). The planner's screen, gate and per-tick watch are FK-bound.
        Unlike before, it leaves the IK model's state alone (every other method here sets its own).
        A hooked `ik.set_joints` (natural.WaistTurn couples the waist to the arm that way) takes the IK model's path,
        which runs the hook."""
        if not self.fast_ok:
            self.ik.cfg.update(self.q0_full)
            self.ik.set_joints(q)
            T = self.ik.cfg.get_transform_frame_to_world("paddle", "site")
            Tb = self.ik._base().inverse() @ T
            return Tb.translation().copy(), blade_rotation(Tb.rotation().as_matrix())
        d = getattr(self._fk_local, "d", None)
        if d is None:  # one per thread: the async planner (roplay.rally.plan_async) and the control loop both call fk
            d = self._fk_local.d = mujoco.MjData(self.m)
        qp = d.qpos
        qp[:] = self.q0_full
        adr = self._fk_adr
        for n, v in q.items():
            a = adr.get(n)
            if a is None:
                a = adr[n] = int(self.m.jnt_qposadr[self.m.joint(n).id])
            qp[a] = v
        mujoco.mj_kinematics(self.m, d)
        Rb = d.xmat[self._fk_base].reshape(3, 3)
        Rs = d.site_xmat[self._fk_site].reshape(3, 3)
        return Rb.T @ (d.site_xpos[self._fk_site] - d.xpos[self._fk_base]), blade_rotation(Rb.T @ Rs)

    @property
    def fast_ok(self) -> bool:
        """The private-MjData paths (fk, jacobian) give the IK model's numbers: nothing hooks ik.set_joints."""
        return "set_joints" not in vars(self.ik)

    def jacobian(self, q: Dict[str, float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """12-14: (blade centre, blade rotation, d centre / dq, d normal / dq), base frame, columns in q's joint order:
        MuJoCo's analytic site Jacobian (one kinematics pass) in place of block.task_jacobian's central differences
        (15 FK). Agrees with them to their own truncation error (tests/test_rally_plan_async.py)."""
        d = getattr(self._fk_local, "d", None)
        if d is None:
            d = self._fk_local.d = mujoco.MjData(self.m)
        names = list(q)
        self.fk(q)  # sets the thread's data at q (mj_kinematics)
        mujoco.mj_comPos(self.m, d)  # mj_jac reads cdof / subtree_com
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, d, jp, jr, self._fk_site)
        dof = self._fk_dof
        cols = []
        for n in names:
            a = dof.get(n)
            if a is None:
                a = dof[n] = int(self.m.jnt_dofadr[self.m.joint(n).id])
            cols.append(a)
        Rb = d.xmat[self._fk_base].reshape(3, 3)
        Rs = d.site_xmat[self._fk_site].reshape(3, 3)
        n_w = Rs[:, 0]  # the face normal: the paddle site's x (blade_rotation's third column)
        Jp = Rb.T @ jp[:, cols]
        Jn = Rb.T @ np.cross(jr[:, cols].T, n_w).T
        return Rb.T @ (d.site_xpos[self._fk_site] - d.xpos[self._fk_base]), blade_rotation(Rb.T @ Rs), Jp, Jn

    def jacobian_pos(self, q: Dict[str, float]) -> np.ndarray:
        """pp7: jacobian()'s Jp alone (base frame, columns in q's order), the same numbers: the planner's screen reads
        only Jp (~250 a plan), so the normal's Jacobian, the blade pose and fk's own outputs aren't computed."""
        d = getattr(self._fk_local, "d", None)
        if d is None:
            d = self._fk_local.d = mujoco.MjData(self.m)
        qp = d.qpos
        qp[:] = self.q0_full
        adr = self._fk_adr
        for n, v in q.items():
            a = adr.get(n)
            if a is None:
                a = adr[n] = int(self.m.jnt_qposadr[self.m.joint(n).id])
            qp[a] = v
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        jp = np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, d, jp, None, self._fk_site)
        key = tuple(q)
        cols = self._jp_cols.get(key) if hasattr(self, "_jp_cols") else None
        if cols is None:
            dof = self._fk_dof
            cols = []
            for n in q:
                a = dof.get(n)
                if a is None:
                    a = dof[n] = int(self.m.jnt_dofadr[self.m.joint(n).id])
                cols.append(a)
            self.__dict__.setdefault("_jp_cols", {})[key] = cols
        return d.xmat[self._fk_base].reshape(3, 3).T @ jp[:, cols]

    # --- IK --------------------------------------------------------------------------
    def solve(self, pos_base, normal_base, seed: Dict[str, float], iters: int = 300, rounds: int = 4,
              align_cost: float = 0.5, angle_tol: float = ANGLE_TOL_DEG, pos_tol: float = POS_TOL,
              posture: Optional[Dict[str, float]] = None):
        """Arm joints putting the blade centre at pos_base with its face normal along normal_base
        (roll about the normal free). Returns (ok, q, pos_err_m, angle_err_deg, problems).
        A far seed (the tucked arm) may stall short of the target: up to `rounds` tries, each from
        the last one's answer. Waypoints on the way somewhere pass a small align_cost and a loose
        angle_tol: only where the paddle ends up needs its face exactly right."""
        best = None
        q = dict(seed)
        for _ in range(rounds):
            r = self._solve_once(pos_base, normal_base, q, iters, align_cost, angle_tol, pos_tol, posture)
            if best is None or (r[0], -r[2] - r[3] * 1e-3) > (best[0], -best[2] - best[3] * 1e-3):
                best = r
            if r[0]:
                break
            q = r[1]
        return best

    def elbow_drop(self, q: Dict[str, float]) -> float:
        """How far the elbow is below the shoulder (m) for arm joints q (natural: well below)."""
        ik = self.ik
        ik.cfg.update(self.q0_full)
        ik.set_joints(q)
        el = ik.cfg.get_transform_frame_to_world(ik.elbow_body, "body").translation()
        sh = ik.cfg.get_transform_frame_to_world(ik.shoulder_body, "body").translation()
        return float(sh[2] - el[2])

    def _natural(self, base) -> list:
        """The repo's natural arm (roplay.motion.ik, as every pick uses): the elbow pulled low and a
        little out from the shoulder, and the posture held -- both only in the motion that leaves the
        blade where it is (null space of the paddle position). Without it the elbow stays wherever
        the seed had it (high, chopping down)."""
        from roplay.motion.ik import ELBOW_COST, ELBOW_DROP, ELBOW_OUT, _NullSpace

        ik = self.ik
        out = [_NullSpace(ik.posture, self._pos, ik.free)]
        if not self.natural:
            return out
        sh = ik.cfg.get_transform_frame_to_world(ik.shoulder_body, "body").translation()
        sh_b = base.inverse().apply(sh)
        side = math.copysign(ELBOW_OUT, sh_b[1]) if abs(sh_b[1]) > 1e-3 else 0.0
        want = base.apply(sh_b + np.array([0.0, side, -ELBOW_DROP]))
        ik.elbow_task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.identity(), want))
        side_axis = np.abs(base.rotation().as_matrix()[:, 1])
        ik.elbow_task.set_position_cost(ELBOW_COST * np.maximum(side_axis, np.array([0, 0, 1.0])))
        return [_NullSpace(ik.elbow_task, self._pos, ik.free)] + out

    def _solve_once(self, pos_base, normal_base, seed: Dict[str, float], iters: int, align_cost: float,
                    angle_tol: float, pos_tol: float = POS_TOL, posture: Optional[Dict[str, float]] = None):
        ik = self.ik
        self._align.set_cost(align_cost)
        ik.cfg.update(self.q0_full)
        ik.set_joints(seed)
        base = ik._base()
        pos_w = base.apply(np.asarray(pos_base, float))
        n_w = base.rotation().apply(np.asarray(normal_base, float))
        self._pos.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.identity(), pos_w))
        self._align.set_target(n_w)
        if posture is None:
            ik.posture.set_target(ik.cfg.q.copy())  # stay near the seed
        else:  # settle near this pose instead (e.g. the ready pose: shortest swings), from the seed
            ik.set_joints(posture)
            ik.posture.set_target(ik.cfg.q.copy())
            ik.set_joints(seed)
        tasks = [self._pos, self._align] + self._natural(base)
        limits = ik.limits + ik._collision_limit(())
        cons = [ik.freeze] if ik.freeze else []
        dt = 0.05
        for _ in range(iters):
            v = mink.solve_ik(ik.cfg, tasks, dt, "daqp", damping=1e-3, limits=limits, constraints=cons)
            step = v * dt
            big = float(np.abs(step).max())
            if big > 0.2:
                step *= 0.2 / big
            ik.cfg.integrate_inplace(step / dt, dt)
            if big < 1e-4:
                break
        T = ik.cfg.get_transform_frame_to_world("paddle", "site")
        pe = float(np.linalg.norm(T.translation() - pos_w))
        n_now = T.rotation().as_matrix()[:, 0]
        ae = math.degrees(math.acos(float(np.clip(np.dot(n_now, n_w / np.linalg.norm(n_w)), -1, 1))))
        q = ik.arm_q()
        problems = list(position_violations(self.profile, q))
        if pe > pos_tol:
            problems.append(f"paddle misses by {pe * 1e3:.0f} mm")
        if ae > angle_tol:
            problems.append(f"paddle face {ae:.0f} deg off")
        gap = ik.min_gap(())
        if self.paddle_geoms:  # run 6: the paddle against its own arm's upper links (never in min_gap's pairs)
            gap = min(gap, self.paddle_arm_gap())
        if gap < 0.01:
            problems.append(f"arm {gap * 1e3:.0f} mm from the body")
        return not problems, q, pe, ae, problems

    # --- run 6: the rigid paddle vs its own arm -------------------------------------------------
    def _paddle_arm_pairs(self):
        if not hasattr(self, "_pa_pairs"):
            m = self.ik.m
            side = "r" if self.cfg.arm == "right" else "l"
            pg = [m.geom(n).id for n in self.paddle_geoms]
            # the playing arm's links the paddle can swing into: everything up to (not incl.) the last wrist link,
            # whose motion relative to the gripper is a joint (link7 / end link / gripper are rigid with it)
            arm = [g for g in range(m.ngeom) if m.geom_contype[g] and
                   m.body(m.geom_bodyid[g]).name in {f"arm_{side}_link{i}" for i in range(1, 7)}]
            self._pa_pairs = (np.array(pg, int), np.array(arm, int))
        return self._pa_pairs

    def posed(self, q: Dict[str, float]):
        """This thread's private MjData posed at arm joints q (fk's): geoms placed by mj_kinematics."""
        self.fk(q)
        return self._fk_local.d

    def paddle_arm_gap(self, data=None) -> float:
        """Smallest distance (in min_gap's scaled units: a robot-self distance x SELF_SCALE) from the paddle's parts
        to the playing arm's links 1-6, at the IK model's current state. inf without the rigid paddle model."""
        from roplay.motion.ik import COLLISION_LOOK, SELF_SCALE

        if not self.paddle_geoms:
            return float("inf")
        m, d = self.ik.m, self.ik.cfg.data if data is None else data
        pg, ag = self._paddle_arm_pairs()
        best = float(COLLISION_LOOK)
        far = np.linalg.norm(d.geom_xpos[pg][:, None] - d.geom_xpos[ag][None], axis=2) - m.geom_rbound[pg][:, None] \
            - m.geom_rbound[ag][None]
        ft = np.zeros(6)
        for i, j in zip(*np.nonzero(far * SELF_SCALE < best)):
            dist = mujoco.mj_geomDistance(m, d, int(pg[i]), int(ag[j]), best / SELF_SCALE, ft)
            best = min(best, dist * SELF_SCALE)
        return float(best)
